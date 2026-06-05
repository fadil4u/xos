//! Chat inference: LLaMA via **CT2** (`ct2rs`) and **Burn** (WGPU).

#[cfg(all(feature = "llama_ct2", not(target_arch = "wasm32")))]
pub mod ct2;

#[cfg(all(feature = "llama_burn", not(target_arch = "wasm32"), not(target_os = "ios")))]
pub mod burn;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Which LLaMA backend to use (`xos.ai.chat.llama.load(..., backend=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaBackend {
    Ct2,
    Burn,
}

impl LlamaBackend {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ct2" | "ctranslate2" => Some(Self::Ct2),
            "burn" | "wgpu"       => Some(Self::Burn),
            _ => None,
        }
    }
}

pub enum StreamNextResult {
    Token(String),
    NotReady,
    Done,
}

// ── handle registry ───────────────────────────────────────────────────────────

#[derive(Copy, Clone)]
enum BackendHandle {
    Ct2(u64),
    Burn(u64),
    #[cfg(target_arch = "wasm32")]
    Wasm(u64),
}

static HANDLES: OnceLock<Mutex<HashMap<u64, BackendHandle>>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn handles() -> &'static Mutex<HashMap<u64, BackendHandle>> {
    HANDLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_handle(id: u64) -> Option<BackendHandle> {
    handles().lock().unwrap().get(&id).copied()
}

fn register(handle: BackendHandle) -> u64 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    handles().lock().unwrap().insert(id, handle);
    id
}

// ── public API ────────────────────────────────────────────────────────────────

pub fn create_handle(size: &str, backend: LlamaBackend) -> Result<u64, String> {
    match backend {
        LlamaBackend::Ct2 => {
            #[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
            { return ct2::llama::create_handle(size).map(|inner| register(BackendHandle::Ct2(inner))); }
            #[cfg(not(all(not(target_arch = "wasm32"), feature = "llama_ct2")))]
            { let _ = size; Err("LLaMA CT2 is unavailable in this build (enable llama_ct2 feature)".to_string()) }
        }
        LlamaBackend::Burn => {
            #[cfg(target_arch = "wasm32")]
            { return wasm::create_handle(size).map(|inner| register(BackendHandle::Wasm(inner))); }
            #[cfg(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn"))]
            { return burn::llama::create_handle(size).map(|inner| register(BackendHandle::Burn(inner))); }
            #[cfg(all(
                not(target_arch = "wasm32"),
                not(all(not(target_os = "ios"), feature = "llama_burn"))
            ))]
            { let _ = size; Err("LLaMA Burn is unavailable in this build (enable llama_burn feature)".to_string()) }
        }
    }
}

pub fn release_handle(id: u64) {
    if let Some(handle) = handles().lock().unwrap().remove(&id) {
        match handle {
            BackendHandle::Ct2(inner) => {
                #[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
                ct2::llama::release_handle(inner);
                #[cfg(not(all(not(target_arch = "wasm32"), feature = "llama_ct2")))]
                { let _ = inner; unreachable!() }
            }
            BackendHandle::Burn(inner) => {
                #[cfg(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn"))]
                burn::llama::release_handle(inner);
                #[cfg(not(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn")))]
                { let _ = inner; unreachable!() }
            }
            #[cfg(target_arch = "wasm32")]
            BackendHandle::Wasm(inner) => {
                wasm::release_handle(inner);
            }
        }
    }
}

pub fn forward(id: u64, prompt: &str) -> Result<String, String> {
    let handle = get_handle(id).ok_or_else(|| "LLaMA: handle no longer valid".to_string())?;
    match handle {
        BackendHandle::Ct2(inner) => {
            #[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
            { return ct2::llama::forward(inner, prompt); }
            #[cfg(not(all(not(target_arch = "wasm32"), feature = "llama_ct2")))]
            { let _ = (inner, prompt); unreachable!() }
        }
        BackendHandle::Burn(inner) => {
            #[cfg(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn"))]
            { return burn::llama::forward(inner, prompt); }
            #[cfg(not(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn")))]
            { let _ = (inner, prompt); unreachable!() }
        }
        #[cfg(target_arch = "wasm32")]
        BackendHandle::Wasm(inner) => {
            return wasm::forward(inner, prompt);
        }
    }
}

pub fn stream_start(id: u64, prompt: &str) -> Result<(), String> {
    let handle = get_handle(id).ok_or_else(|| "LLaMA: handle no longer valid".to_string())?;
    match handle {
        BackendHandle::Ct2(inner) => {
            #[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
            { return ct2::llama::stream_start(inner, prompt); }
            #[cfg(not(all(not(target_arch = "wasm32"), feature = "llama_ct2")))]
            { let _ = (inner, prompt); unreachable!() }
        }
        BackendHandle::Burn(inner) => {
            #[cfg(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn"))]
            { return burn::llama::stream_start(inner, prompt); }
            #[cfg(not(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn")))]
            { let _ = (inner, prompt); unreachable!() }
        }
        #[cfg(target_arch = "wasm32")]
        BackendHandle::Wasm(inner) => {
            return wasm::stream_start(inner, prompt);
        }
    }
}

pub fn stream_next(id: u64) -> StreamNextResult {
    let handle = match get_handle(id) {
        Some(h) => h,
        None    => return StreamNextResult::Done,
    };
    match handle {
        BackendHandle::Ct2(inner) => {
            #[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
            {
                use ct2::llama::StreamNextResult as R;
                return match ct2::llama::stream_next(inner) {
                    R::Token(t) => StreamNextResult::Token(t),
                    R::NotReady => StreamNextResult::NotReady,
                    R::Done     => StreamNextResult::Done,
                };
            }
            #[cfg(not(all(not(target_arch = "wasm32"), feature = "llama_ct2")))]
            { let _ = inner; unreachable!() }
        }
        BackendHandle::Burn(inner) => {
            #[cfg(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn"))]
            {
                use burn::llama::StreamNextResult as R;
                return match burn::llama::stream_next(inner) {
                    R::Token(t) => StreamNextResult::Token(t),
                    R::NotReady => StreamNextResult::NotReady,
                    R::Done     => StreamNextResult::Done,
                };
            }
            #[cfg(not(all(not(target_arch = "wasm32"), not(target_os = "ios"), feature = "llama_burn")))]
            { let _ = inner; unreachable!() }
        }
        #[cfg(target_arch = "wasm32")]
        BackendHandle::Wasm(inner) => {
            return wasm::stream_next(inner);
        }
    }
}
