//! CTranslate2 LLaMA (`ct2rs`): per-model background workers loaded from `auth_data_dir()`
//! under `models/chat/llama/{size}-ct2/`. Model set is dynamic — add entries to
//! `llama_ct2_download_links.json` without touching this file.
//!
//! ## Memory management
//! The registry stores `Weak<LlamaWorker>`. Each Python `LlamaModel` object holds a handle ID
//! that maps to a strong `Arc<LlamaWorker>` in the HANDLES table. When all Python handles for a
//! model are GC'd, the Arc count reaches zero: the worker thread's channel closes, the thread
//! exits, and the thread-local model cache drops — freeing the model from RAM automatically.
//!
//! ## Multi-model
//! Each unique canonical key gets one background thread. Two handles with the same size share
//! one `Arc<LlamaWorker>` — model loaded once, jobs serialized. Different sizes run on
//! independent threads.
#![cfg(all(feature = "llama_ct2", not(target_arch = "wasm32")))]

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock, Weak};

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

// ── key normalisation ─────────────────────────────────────────────────────────

fn ct2_canonical_key(size: &str) -> String {
    let s = size.trim().to_ascii_lowercase();
    if s.ends_with("-ct2") { s } else { format!("{s}-ct2") }
}

fn resolve_model_dir(key: &str) -> Result<PathBuf, String> {
    let cache = xos_auth::auth_data_dir()
        .map_err(|e| e.to_string())?
        .join("models")
        .join("chat")
        .join("llama")
        .join(key);
    if super::llama_ensure::model_ready(&cache) {
        return Ok(cache);
    }
    super::llama_ensure::ensure_llama_artifacts(key, &cache)?;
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

// ── worker ────────────────────────────────────────────────────────────────────

enum JobReply {
    Blocking(SyncSender<Result<String, String>>),
    Streaming(SyncSender<Option<String>>),
}

struct InferenceJob {
    prompt: String,
    reply: JobReply,
}

struct LlamaWorker {
    tx: mpsc::Sender<InferenceJob>,
    busy: Arc<AtomicBool>,
    stream_rx: Arc<Mutex<Option<Receiver<Option<String>>>>>,
}

// ── weak registry ─────────────────────────────────────────────────────────────

static MODEL_REGISTRY: OnceLock<Mutex<HashMap<String, Weak<LlamaWorker>>>> = OnceLock::new();

fn registry() -> &'static Mutex<HashMap<String, Weak<LlamaWorker>>> {
    MODEL_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns a strong Arc for `key`, creating a new worker if none exists or the previous one died.
fn get_or_create_worker(key: &str) -> Result<Arc<LlamaWorker>, String> {
    let mut reg = registry().lock().unwrap();

    // Fast path: existing worker still alive.
    if let Some(weak) = reg.get(key) {
        if let Some(arc) = weak.upgrade() {
            return Ok(arc);
        }
        reg.remove(key);
    }

    let (tx, rx) = mpsc::channel::<InferenceJob>();
    let busy = Arc::new(AtomicBool::new(false));
    let stream_rx: Arc<Mutex<Option<Receiver<Option<String>>>>> = Arc::new(Mutex::new(None));

    let busy2 = busy.clone();
    let thread_key = key.to_string();

    std::thread::Builder::new()
        .name(format!("xos-llama-{key}"))
        .spawn(move || {
            // rx.recv() returns Err when the Sender (inside LlamaWorker.tx) is dropped,
            // which happens when the last Arc<LlamaWorker> drops. The thread then exits
            // naturally, dropping the thread-local LLAMA_MODEL_CACHE and freeing the model.
            while let Ok(job) = rx.recv() {
                let dir = match resolve_model_dir(&thread_key) {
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
                        let _ = token_tx.send(None);
                    }
                }
                busy2.store(false, Ordering::Release);
            }
        })
        .map_err(|e| format!("xos-llama-{key} spawn: {e}"))?;

    let worker = Arc::new(LlamaWorker { tx, busy, stream_rx });
    reg.insert(key.to_string(), Arc::downgrade(&worker));
    Ok(worker)
}

// ── handle table ──────────────────────────────────────────────────────────────
// Each Python LlamaModel owns one entry here. When __del__ fires, the entry is
// removed. When the last handle for a given model key is removed, the Arc count
// drops to zero and the worker thread exits.

static HANDLES: OnceLock<Mutex<HashMap<u64, Arc<LlamaWorker>>>> = OnceLock::new();
static NEXT_HANDLE_ID: AtomicU64 = AtomicU64::new(1);

fn handles() -> &'static Mutex<HashMap<u64, Arc<LlamaWorker>>> {
    HANDLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_handle(id: u64) -> Option<Arc<LlamaWorker>> {
    handles().lock().unwrap().get(&id).cloned()
}

// ── public API ────────────────────────────────────────────────────────────────

/// Called by Python `load()`. Returns a handle ID that keeps the worker alive.
pub fn create_handle(size: &str) -> Result<u64, String> {
    let key = ct2_canonical_key(size);
    let worker = get_or_create_worker(&key)?;
    let id = NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
    handles().lock().unwrap().insert(id, worker);
    Ok(id)
}

/// Called by Python `LlamaModel.__del__()`. Releases the strong Arc for this handle.
/// When the last handle for a model is released, the worker exits and RAM is freed.
pub fn release_handle(id: u64) {
    handles().lock().unwrap().remove(&id);
}

/// Blocking generation. The prompt must already be formatted by the Python layer.
pub fn forward(handle_id: u64, prompt: &str) -> Result<String, String> {
    let w = get_handle(handle_id)
        .ok_or_else(|| "LLaMA: handle no longer valid (model was unloaded)".to_string())?;
    if w.busy.swap(true, Ordering::AcqRel) {
        return Err("LLaMA: another inference is already running on this model".to_string());
    }
    let (result_tx, result_rx) = mpsc::sync_channel(1);
    w.tx.send(InferenceJob {
        prompt: prompt.to_string(),
        reply: JobReply::Blocking(result_tx),
    })
    .map_err(|e| format!("LLaMA worker channel: {e}"))?;
    result_rx.recv().unwrap_or_else(|_| Err("LLaMA: worker thread disconnected".to_string()))
}

/// Start streaming generation. Poll with `stream_next(handle_id)` each tick.
pub fn stream_start(handle_id: u64, prompt: &str) -> Result<(), String> {
    let w = get_handle(handle_id)
        .ok_or_else(|| "LLaMA: handle no longer valid (model was unloaded)".to_string())?;
    if w.busy.swap(true, Ordering::AcqRel) {
        return Err("LLaMA: another inference is already running on this model".to_string());
    }
    let (token_tx, token_rx) = mpsc::sync_channel(64);
    *w.stream_rx.lock().unwrap() = Some(token_rx);
    w.tx.send(InferenceJob {
        prompt: prompt.to_string(),
        reply: JobReply::Streaming(token_tx),
    })
    .map_err(|e| format!("LLaMA worker channel: {e}"))
}

pub enum StreamNextResult {
    Token(String),
    NotReady,
    Done,
}

/// Non-blocking token poll. Call once per tick while streaming.
pub fn stream_next(handle_id: u64) -> StreamNextResult {
    let w = match get_handle(handle_id) {
        Some(w) => w,
        None => return StreamNextResult::Done,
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
