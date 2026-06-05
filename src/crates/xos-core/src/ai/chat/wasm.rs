#![cfg(target_arch = "wasm32")]

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use js_sys::Promise;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{spawn_local, JsFuture};

use super::StreamNextResult;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(catch, js_name = __xos_wasm_llama_generate, js_namespace = globalThis)]
    fn js_xos_wasm_llama_generate(prompt: &str) -> Result<Promise, JsValue>;
}

#[derive(Default)]
struct WasmLlamaState {
    pending: bool,
    out: VecDeque<String>,
}

static HANDLES: OnceLock<Mutex<HashMap<u64, Arc<Mutex<WasmLlamaState>>>>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn handles() -> &'static Mutex<HashMap<u64, Arc<Mutex<WasmLlamaState>>>> {
    HANDLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_handle(id: u64) -> Option<Arc<Mutex<WasmLlamaState>>> {
    handles().lock().unwrap().get(&id).cloned()
}

fn chunk_text(text: &str) -> VecDeque<String> {
    // Keep polling overhead reasonable while still feeling streamed in UI.
    let mut out = VecDeque::new();
    if text.is_empty() {
        return out;
    }
    let mut buf = String::new();
    let mut chars = 0usize;
    for ch in text.chars() {
        buf.push(ch);
        chars += 1;
        if chars >= 8 {
            out.push_back(std::mem::take(&mut buf));
            chars = 0;
        }
    }
    if !buf.is_empty() {
        out.push_back(buf);
    }
    out
}

pub fn create_handle(_size: &str) -> Result<u64, String> {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    handles()
        .lock()
        .unwrap()
        .insert(id, Arc::new(Mutex::new(WasmLlamaState::default())));
    Ok(id)
}

pub fn release_handle(id: u64) {
    handles().lock().unwrap().remove(&id);
}

pub fn forward(_id: u64, _prompt: &str) -> Result<String, String> {
    Err("WASM LLaMA backend only supports streaming (`forward(..., streaming=True)`)".to_string())
}

pub fn stream_start(id: u64, prompt: &str) -> Result<(), String> {
    let state = get_handle(id).ok_or_else(|| "WASM LLaMA: handle no longer valid".to_string())?;
    {
        let mut s = state.lock().unwrap();
        if s.pending {
            return Err("WASM LLaMA: another inference is already running on this model".to_string());
        }
        s.pending = true;
        s.out.clear();
    }

    let prompt_owned = prompt.to_string();
    spawn_local(async move {
        let result_text = async {
            let promise = js_xos_wasm_llama_generate(&prompt_owned)
                .map_err(|e| format!("wasm llama bridge call failed: {e:?}"))?;
            let value = JsFuture::from(promise)
                .await
                .map_err(|e| format!("wasm llama generation failed: {e:?}"))?;
            value
                .as_string()
                .ok_or_else(|| "wasm llama bridge returned non-string result".to_string())
        }
        .await;

        let mut s = state.lock().unwrap();
        match result_text {
            Ok(text) => {
                s.out = chunk_text(&text);
            }
            Err(err) => {
                s.out = chunk_text(&format!("[wasm llama error] {err}"));
            }
        }
        s.pending = false;
    });

    Ok(())
}

pub fn stream_next(id: u64) -> StreamNextResult {
    let state = match get_handle(id) {
        Some(v) => v,
        None => return StreamNextResult::Done,
    };
    let mut s = state.lock().unwrap();
    if let Some(tok) = s.out.pop_front() {
        return StreamNextResult::Token(tok);
    }
    if s.pending {
        return StreamNextResult::NotReady;
    }
    StreamNextResult::Done
}
