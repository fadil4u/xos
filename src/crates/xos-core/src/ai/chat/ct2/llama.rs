//! CTranslate2 LLaMA (`ct2rs`): per-model background workers loaded from `auth_data_dir()`
//! under `models/chat/llama/{size}-ct2/`. Model set is dynamic — add entries to
//! `llama_ct2_download_links.json` without touching this file.
//!
//! Prompt templating is handled entirely by the Python layer before the string arrives here.
//!
//! ## Multi-model
//! Each unique canonical key gets one background thread. Two Python handles with the same size
//! share one `Arc<LlamaWorker>` — model loaded once, jobs serialized. Different sizes run on
//! independent threads with independent model caches.
#![cfg(all(feature = "llama_ct2", not(target_arch = "wasm32")))]

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};

use ct2rs::tokenizers::auto::Tokenizer as AutoTokenizer;
use ct2rs::{Config, GenerationOptions, GenerationStepResult, Generator};

type Ct2Generator = Generator<AutoTokenizer>;

// ── thread-local model cache (one slot per thread) ────────────────────────────

struct CachedLlamaModel {
    key: String,
    generator: Ct2Generator,
}

thread_local! {
    static LLAMA_MODEL_CACHE: RefCell<Option<CachedLlamaModel>> = const { RefCell::new(None) };
}

// ── key normalisation (dynamic — no hardcoded model list) ─────────────────────

/// Normalise any user-supplied size string to the canonical `{name}-ct2` manifest key.
/// "1b-instruct" → "1b-instruct-ct2", "7b-chat-ct2" → "7b-chat-ct2".
fn ct2_canonical_key(size: &str) -> String {
    let s = size.trim().to_ascii_lowercase();
    if s.ends_with("-ct2") { s } else { format!("{s}-ct2") }
}

fn resolve_model_dir(size: &str) -> Result<PathBuf, String> {
    let key = ct2_canonical_key(size);
    let cache = xos_auth::auth_data_dir()
        .map_err(|e| e.to_string())?
        .join("models")
        .join("chat")
        .join("llama")
        .join(&key);
    if super::llama_ensure::model_ready(&cache) {
        return Ok(cache);
    }
    super::llama_ensure::ensure_llama_artifacts(&key, &cache)?;
    if super::llama_ensure::model_ready(&cache) {
        return Ok(cache);
    }
    Err(format!(
        "LLaMA CT2 setup failed for '{key}' under {}. \
         Check llama_ct2_download_links.json or your network connection.",
        cache.display()
    ))
}

// ── inference helpers ─────────────────────────────────────────────────────────

fn with_cached_generator<T>(
    model_dir: &std::path::Path,
    f: impl FnOnce(&Ct2Generator) -> Result<T, String>,
) -> Result<T, String> {
    let key = model_dir.display().to_string();
    LLAMA_MODEL_CACHE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let needs_load = slot.as_ref().map(|m| m.key != key).unwrap_or(true);
        if needs_load {
            let mut cfg = Config::default();
            cfg.num_threads_per_replica = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8);
            cfg.tensor_parallel = false;
            let generator = Ct2Generator::new(model_dir, &cfg)
                .map_err(|e| format!("LLaMA CT2 load {}: {e}", model_dir.display()))?;
            *slot = Some(CachedLlamaModel { key, generator });
        }
        f(&slot.as_ref().expect("LLaMA CT2 cache populated").generator)
    })
}

/// Prompt arrives pre-formatted from the Python layer — no template logic here.
fn run_generation(dir: &std::path::Path, prompt: &str) -> Result<String, String> {
    with_cached_generator(dir, |gen| {
        let opts = GenerationOptions {
            include_prompt_in_result: false,
            max_length: 512,
            end_token: vec!["<|eot_id|>".to_string()],
            ..GenerationOptions::default()
        };
        let results = gen
            .generate_batch(&[prompt], &opts, None)
            .map_err(|e| format!("LLaMA CT2 generate: {e}"))?;
        Ok(results.into_iter().next().map(|(s, _)| s.join("")).unwrap_or_default())
    })
}

fn run_generation_streaming(
    dir: &std::path::Path,
    prompt: &str,
    token_tx: SyncSender<Option<String>>,
) -> Result<(), String> {
    with_cached_generator(dir, |gen| {
        let opts = GenerationOptions {
            beam_size: 1,
            include_prompt_in_result: false,
            max_length: 512,
            end_token: vec!["<|eot_id|>".to_string()],
            ..GenerationOptions::default()
        };
        let tx = token_tx.clone();
        let mut cb = |step: GenerationStepResult| {
            if step.text != "<|eot_id|>" {
                let _ = tx.send(Some(step.text));
            }
            Ok(())
        };
        gen.generate_batch(&[prompt], &opts, Some(&mut cb))
            .map_err(|e| format!("LLaMA CT2 generate: {e}"))?;
        Ok(())
    })
}

// ── per-model worker registry ─────────────────────────────────────────────────

/// How the worker should return its result.
enum JobReply {
    /// Blocking forward: result arrives on this channel; caller blocks on recv().
    Blocking(SyncSender<Result<String, String>>),
    /// Streaming forward: tokens arrive here; `None` signals completion.
    Streaming(SyncSender<Option<String>>),
}

struct InferenceJob {
    size: String,
    prompt: String,
    reply: JobReply,
}

struct LlamaWorker {
    tx: mpsc::Sender<InferenceJob>,
    busy: Arc<AtomicBool>,
    /// Receiver end of the active streaming channel; None when no stream is running.
    stream_rx: Arc<Mutex<Option<Receiver<Option<String>>>>>,
}

static MODEL_REGISTRY: OnceLock<Mutex<HashMap<String, Arc<LlamaWorker>>>> = OnceLock::new();

fn registry() -> &'static Mutex<HashMap<String, Arc<LlamaWorker>>> {
    MODEL_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns the shared worker for `size`, spawning one on first use.
/// The registry lock is held through thread spawn so two callers never race to create the same key.
fn get_worker(size: &str) -> Result<Arc<LlamaWorker>, String> {
    let key = ct2_canonical_key(size);
    let mut reg = registry().lock().unwrap();
    if let Some(w) = reg.get(&key) {
        return Ok(w.clone());
    }

    let (tx, rx) = mpsc::channel::<InferenceJob>();
    let busy = Arc::new(AtomicBool::new(false));
    let stream_rx: Arc<Mutex<Option<Receiver<Option<String>>>>> = Arc::new(Mutex::new(None));

    let busy2 = busy.clone();
    let thread_key = key.clone();

    std::thread::Builder::new()
        .name(format!("xos-llama-{key}"))
        .spawn(move || {
            while let Ok(job) = rx.recv() {
                let dir = match resolve_model_dir(&job.size) {
                    Ok(d) => d,
                    Err(e) => {
                        match job.reply {
                            JobReply::Blocking(tx) => { let _ = tx.send(Err(e)); }
                            JobReply::Streaming(tx) => { let _ = tx.send(None); }
                        }
                        busy2.store(false, Ordering::Release);
                        continue;
                    }
                };

                match job.reply {
                    JobReply::Blocking(result_tx) => {
                        let r = run_generation(&dir, &job.prompt);
                        let _ = result_tx.send(r);
                    }
                    JobReply::Streaming(token_tx) => {
                        let r = run_generation_streaming(&dir, &job.prompt, token_tx.clone());
                        if let Err(e) = r {
                            eprintln!("xos-llama-{thread_key} stream error: {e}");
                        }
                        let _ = token_tx.send(None); // sentinel — generation done
                    }
                }

                busy2.store(false, Ordering::Release);
            }
        })
        .map_err(|e| format!("xos-llama-{key} spawn: {e}"))?;

    let worker = Arc::new(LlamaWorker { tx, busy, stream_rx });
    reg.insert(key, worker.clone());
    Ok(worker)
}

// ── public API ────────────────────────────────────────────────────────────────

/// Blocking generation — submits to the model's worker and waits for the result.
/// The prompt must already be formatted (template applied by the Python layer).
pub fn forward(size: &str, prompt: &str) -> Result<String, String> {
    let w = get_worker(size)?;
    if w.busy.swap(true, Ordering::AcqRel) {
        return Err(format!("LLaMA '{size}': another inference is already running on this model"));
    }
    let (result_tx, result_rx) = mpsc::sync_channel(1);
    w.tx.send(InferenceJob {
        size: size.to_string(),
        prompt: prompt.to_string(),
        reply: JobReply::Blocking(result_tx),
    })
    .map_err(|e| format!("LLaMA worker channel: {e}"))?;
    result_rx.recv().unwrap_or_else(|_| Err("LLaMA: worker thread disconnected".to_string()))
}

/// Start streaming generation — returns immediately. Poll with `stream_next(size)` each tick.
/// The prompt must already be formatted (template applied by the Python layer).
pub fn stream_start(size: &str, prompt: &str) -> Result<(), String> {
    let w = get_worker(size)?;
    if w.busy.swap(true, Ordering::AcqRel) {
        return Err(format!("LLaMA '{size}': another inference is already running on this model"));
    }
    let (token_tx, token_rx) = mpsc::sync_channel(64);
    *w.stream_rx.lock().unwrap() = Some(token_rx);
    w.tx.send(InferenceJob {
        size: size.to_string(),
        prompt: prompt.to_string(),
        reply: JobReply::Streaming(token_tx),
    })
    .map_err(|e| format!("LLaMA worker channel: {e}"))
}

/// Result of a non-blocking stream poll.
pub enum StreamNextResult {
    Token(String),
    NotReady,
    Done,
}

/// Non-blocking token poll for `size`. Call once per tick while streaming.
pub fn stream_next(size: &str) -> StreamNextResult {
    let w = match get_worker(size) {
        Ok(w) => w,
        Err(_) => return StreamNextResult::Done,
    };
    let mut guard = w.stream_rx.lock().unwrap();
    let rx = match guard.as_ref() {
        None => return StreamNextResult::Done,
        Some(rx) => rx,
    };
    match rx.try_recv() {
        Ok(Some(token)) => StreamNextResult::Token(token),
        Ok(None) => {
            *guard = None;
            StreamNextResult::Done
        }
        Err(TryRecvError::Empty) => StreamNextResult::NotReady,
        Err(TryRecvError::Disconnected) => {
            *guard = None;
            StreamNextResult::Done
        }
    }
}
