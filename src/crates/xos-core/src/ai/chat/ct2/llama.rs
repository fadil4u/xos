//! CTranslate2 LLaMA (`ct2rs`): load CT2 decoder-only model folders from `auth_data_dir()`
//! under `models/chat/llama/{size}/` — one-shot and async generation for Python `xos.ai.chat.llama`.
#![cfg(all(feature = "llama_ct2", not(target_arch = "wasm32")))]

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, OnceLock};

use ct2rs::tokenizers::auto::Tokenizer as AutoTokenizer;
use ct2rs::{Config, GenerationOptions, Generator};

type Ct2Generator = Generator<AutoTokenizer>;

struct CachedLlamaModel {
    key: String,
    generator: Ct2Generator,
}

thread_local! {
    static LLAMA_MODEL_CACHE: RefCell<Option<CachedLlamaModel>> = const { RefCell::new(None) };
}

/// Canonical manifest key for a given size string.
fn ct2_manifest_key(size: &str) -> Result<&'static str, String> {
    match size.trim().to_ascii_lowercase().as_str() {
        "1b-instruct" | "1b-instruct-ct2" => Ok("1b-instruct-ct2"),
        "3b-instruct" | "3b-instruct-ct2" => Ok("3b-instruct-ct2"),
        other => Err(format!(
            "LLaMA CT2 supports '1b-instruct' and '3b-instruct' (got '{other}')."
        )),
    }
}

fn resolve_model_dir(size: &str) -> Result<PathBuf, String> {
    let key = ct2_manifest_key(size)?;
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
        let model = slot.as_ref().expect("LLaMA CT2 cache populated");
        f(&model.generator)
    })
}

fn run_generation(dir: &std::path::Path, prompt: &str, wrap_template: bool) -> Result<String, String> {
    let owned;
    let final_prompt: &str = if wrap_template {
        owned = format!(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        &owned
    } else {
        prompt
    };
    with_cached_generator(dir, |gen| {
        let opts = GenerationOptions {
            include_prompt_in_result: false,
            max_length: 512,
            end_token: vec!["<|eot_id|>".to_string()],
            ..GenerationOptions::default()
        };
        let results = gen
            .generate_batch(&[final_prompt], &opts, None)
            .map_err(|e| format!("LLaMA CT2 generate: {e}"))?;
        Ok(results
            .into_iter()
            .next()
            .map(|(seqs, _)| seqs.join(""))
            .unwrap_or_default())
    })
}

/// Synchronous generation — blocks until complete. Use in scripts.
pub fn generate_once(size: &str, prompt: &str, wrap_template: bool) -> Result<String, String> {
    let dir = resolve_model_dir(size)?;
    run_generation(&dir, prompt, wrap_template)
}

// ── async worker (same pattern as whisper's spawn_decode_thread) ─────────────

struct InferenceJob {
    size: String,
    prompt: String,
    wrap_template: bool,
}

struct LlamaWorker {
    tx: Sender<InferenceJob>,
    result: Arc<Mutex<Option<Result<String, String>>>>,
    busy: Arc<AtomicBool>,
}

static LLAMA_WORKER: OnceLock<LlamaWorker> = OnceLock::new();

fn get_worker() -> &'static LlamaWorker {
    LLAMA_WORKER.get_or_init(|| {
        let (tx, rx) = channel::<InferenceJob>();
        let result = Arc::new(Mutex::new(None::<Result<String, String>>));
        let busy = Arc::new(AtomicBool::new(false));

        let result2 = result.clone();
        let busy2 = busy.clone();
        std::thread::Builder::new()
            .name("xos-llama-worker".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let dir = match resolve_model_dir(&job.size) {
                        Ok(d) => d,
                        Err(e) => {
                            *result2.lock().unwrap() = Some(Err(e));
                            busy2.store(false, Ordering::Release);
                            continue;
                        }
                    };
                    let r = run_generation(&dir, &job.prompt, job.wrap_template);
                    *result2.lock().unwrap() = Some(r);
                    busy2.store(false, Ordering::Release);
                }
            })
            .expect("xos-llama-worker spawn");

        LlamaWorker { tx, result, busy }
    })
}

/// Submit a job to the background worker — returns immediately.
pub fn submit_async(size: &str, prompt: &str, wrap_template: bool) -> Result<(), String> {
    let w = get_worker();
    if w.busy.load(Ordering::Acquire) {
        return Err("LLaMA: previous inference still running".to_string());
    }
    *w.result.lock().unwrap() = None;
    w.busy.store(true, Ordering::Release);
    w.tx.send(InferenceJob {
        size: size.to_string(),
        prompt: prompt.to_string(),
        wrap_template,
    })
    .map_err(|e| format!("LLaMA worker channel: {e}"))
}

/// Poll for result — `None` if still running, `Some(Ok(text))` or `Some(Err(msg))` when done.
pub fn poll_result() -> Option<Result<String, String>> {
    let w = get_worker();
    if w.busy.load(Ordering::Acquire) {
        return None;
    }
    w.result.lock().unwrap().take()
}
