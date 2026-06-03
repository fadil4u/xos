//! LLaMA via **Burn** (WGPU). Per-model background workers loaded from
//! `auth_data_dir()/models/chat/llama/{key}/`. Model set is dynamic — add
//! entries to `llama_burn_download_links.json` without touching this file.

#![cfg(all(feature = "llama_burn", not(target_arch = "wasm32"), not(target_os = "ios")))]

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};

use burn::backend::Wgpu;
use burn::config::Config;
use burn::tensor::backend::Backend;
use burn_store::{BurnpackStore, ModuleSnapshot};

use super::llama_burn::generate::{generate, generate_streaming};
use super::llama_burn::model::{LlamaConfig, LlamaModel, precompute_rope};
use super::llama_burn::token::LlamaTokenizer;

type WgpuF32 = Wgpu<f32>;

// ── thread-local model cache ──────────────────────────────────────────────────

struct CachedModel {
    key: String,
    config: LlamaConfig,
    model: LlamaModel<WgpuF32>,
    tokenizer: LlamaTokenizer,
    rope_cos: burn::tensor::Tensor<WgpuF32, 2>,
    rope_sin: burn::tensor::Tensor<WgpuF32, 2>,
}

thread_local! {
    static MODEL_CACHE: RefCell<Option<CachedModel>> = const { RefCell::new(None) };
}

// ── key / path helpers ────────────────────────────────────────────────────────

/// Normalises a user-facing size string to the manifest key ("1b-instruct-burn")
/// and the file stem ("1b-instruct").
fn canonical(size: &str) -> (String, String) {
    let s = size.trim().to_ascii_lowercase();
    let key = if s.ends_with("-burn") {
        s.clone()
    } else {
        format!("{s}-burn")
    };
    let stem = key.strip_suffix("-burn").unwrap_or(&key).to_string();
    (key, stem)
}

fn model_dir(key: &str) -> Result<PathBuf, String> {
    Ok(xos_auth::auth_data_dir()
        .map_err(|e| e.to_string())?
        .join("models")
        .join("chat")
        .join("llama")
        .join(key))
}

// ── model loading ─────────────────────────────────────────────────────────────

fn load_model(key: &str, stem: &str) -> Result<CachedModel, String> {
    let dir = model_dir(key)?;
    if !super::llama_ensure::model_ready(&dir, stem) {
        super::llama_ensure::ensure_llama_burn_artifacts(key, stem, &dir)?;
    }

    let cfg_path = dir.join(format!("{stem}.cfg"));
    let tok_path = dir.join(format!("{stem}-tokenizer.json"));
    let f32_bpk = dir.join(format!("{stem}.bpk"));
    let f16_bpk = dir.join(format!("{stem}-f16.bpk"));

    // Prefer f16 weights (lower VRAM usage for large models).
    let bpk_path = if f16_bpk.is_file() {
        f16_bpk
    } else if f32_bpk.is_file() {
        f32_bpk
    } else {
        return Err(format!(
            "LLaMA Burn: no .bpk weights found under {}",
            dir.display()
        ));
    };

    let config = LlamaConfig::load(&cfg_path)
        .map_err(|e| format!("config load {}: {e}", cfg_path.display()))?;

    let tok_s = tok_path
        .to_str()
        .ok_or_else(|| format!("non-utf8 tokenizer path: {}", tok_path.display()))?;
    let tokenizer = LlamaTokenizer::from_file(tok_s)?;

    let device = <WgpuF32 as Backend>::Device::default();
    let mut model = config.init::<WgpuF32>(&device);

    let bpk_s = bpk_path
        .to_str()
        .ok_or_else(|| format!("non-utf8 bpk path: {}", bpk_path.display()))?;
    let mut store = BurnpackStore::from_file(bpk_s);
    model
        .load_from(&mut store)
        .map_err(|e| format!("weights load {}: {e}", bpk_path.display()))?;

    let (rope_cos, rope_sin) =
        precompute_rope::<WgpuF32>(config.head_dim(), config.max_seq_len, config.rope_theta, &device);

    Ok(CachedModel { key: key.to_string(), config, model, tokenizer, rope_cos, rope_sin })
}

fn with_cached_model<T>(
    key: &str,
    stem: &str,
    f: impl FnOnce(&CachedModel) -> Result<T, String>,
) -> Result<T, String> {
    MODEL_CACHE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let needs_load = slot.as_ref().map(|m| m.key != key).unwrap_or(true);
        if needs_load {
            *slot = Some(load_model(key, stem)?);
        }
        f(slot.as_ref().expect("cache populated"))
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

// ── worker spawn ──────────────────────────────────────────────────────────────

fn spawn_worker(key: &str, stem: &str) -> Result<Arc<LlamaWorker>, String> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    let busy = Arc::new(AtomicBool::new(false));
    let stream_rx: Arc<Mutex<Option<Receiver<Option<String>>>>> = Arc::new(Mutex::new(None));
    let busy2 = busy.clone();
    let thread_key = key.to_string();
    let thread_stem = stem.to_string();

    std::thread::Builder::new()
        .name(format!("xos-llama-burn-{key}"))
        .spawn(move || {
            while let Ok(job) = rx.recv() {
                let result = with_cached_model(&thread_key, &thread_stem, |m| {
                    match job.reply {
                        JobReply::Blocking(result_tx) => {
                            let r = generate(
                                &m.model,
                                &m.config,
                                &m.rope_cos,
                                &m.rope_sin,
                                &m.tokenizer,
                                &job.prompt,
                            );
                            let _ = result_tx.send(r);
                            Ok(())
                        }
                        JobReply::Streaming(token_tx) => {
                            let r = generate_streaming(
                                &m.model,
                                &m.config,
                                &m.rope_cos,
                                &m.rope_sin,
                                &m.tokenizer,
                                &job.prompt,
                                token_tx.clone(),
                            );
                            if let Err(e) = r {
                                eprintln!("xos-llama-burn-{thread_key} stream error: {e}");
                                let _ = token_tx.send(None);
                            }
                            Ok(())
                        }
                    }
                });
                if let Err(e) = result {
                    eprintln!("xos-llama-burn-{thread_key} model error: {e}");
                }
                busy2.store(false, Ordering::Release);
            }
        })
        .map_err(|e| format!("xos-llama-burn-{key} spawn: {e}"))?;

    Ok(Arc::new(LlamaWorker { tx, busy, stream_rx }))
}

// ── handle table ──────────────────────────────────────────────────────────────

static HANDLES: OnceLock<Mutex<HashMap<u64, Arc<LlamaWorker>>>> = OnceLock::new();
static NEXT_HANDLE_ID: AtomicU64 = AtomicU64::new(1);

fn handles() -> &'static Mutex<HashMap<u64, Arc<LlamaWorker>>> {
    HANDLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_handle(id: u64) -> Option<Arc<LlamaWorker>> {
    handles().lock().unwrap().get(&id).cloned()
}

// ── public API (mirrors ct2::llama) ───────────────────────────────────────────

pub fn create_handle(size: &str) -> Result<u64, String> {
    let (key, stem) = canonical(size);
    let worker = spawn_worker(&key, &stem)?;
    let id = NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
    handles().lock().unwrap().insert(id, worker);
    Ok(id)
}

pub fn release_handle(id: u64) {
    handles().lock().unwrap().remove(&id);
}

pub fn forward(handle_id: u64, prompt: &str) -> Result<String, String> {
    let w = get_handle(handle_id)
        .ok_or_else(|| "LLaMA Burn: handle no longer valid".to_string())?;
    if w.busy.swap(true, Ordering::AcqRel) {
        return Err("LLaMA Burn: another inference is already running on this model".to_string());
    }
    let (result_tx, result_rx) = mpsc::sync_channel(1);
    w.tx.send(InferenceJob {
        prompt: prompt.to_string(),
        reply: JobReply::Blocking(result_tx),
    })
    .map_err(|e| format!("LLaMA Burn worker channel: {e}"))?;
    result_rx
        .recv()
        .unwrap_or_else(|_| Err("LLaMA Burn: worker thread disconnected".to_string()))
}

pub fn stream_start(handle_id: u64, prompt: &str) -> Result<(), String> {
    let w = get_handle(handle_id)
        .ok_or_else(|| "LLaMA Burn: handle no longer valid".to_string())?;
    if w.busy.swap(true, Ordering::AcqRel) {
        return Err("LLaMA Burn: another inference is already running on this model".to_string());
    }
    let (token_tx, token_rx) = mpsc::sync_channel(64);
    *w.stream_rx.lock().unwrap() = Some(token_rx);
    w.tx.send(InferenceJob {
        prompt: prompt.to_string(),
        reply: JobReply::Streaming(token_tx),
    })
    .map_err(|e| format!("LLaMA Burn worker channel: {e}"))
}

pub enum StreamNextResult {
    Token(String),
    NotReady,
    Done,
}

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
