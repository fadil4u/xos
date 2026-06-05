use rustpython_vm::{builtins::PyModule, function::FuncArgs, PyRef, PyResult, VirtualMachine};

fn to_py_err(
    vm: &VirtualMachine,
    msg: impl Into<String>,
) -> rustpython_vm::builtins::PyBaseExceptionRef {
    vm.new_runtime_error(msg.into())
}

// ── create_handle ─────────────────────────────────────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
fn llama_create_handle_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let size: String = match args.args.first() {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_create_handle_native(size) requires size".to_string())),
    };
    let id = xos_core::ai::chat::ct2::llama::create_handle(&size)
        .map_err(|e| to_py_err(vm, e))?;
    Ok(vm.ctx.new_int(id).into())
}

#[cfg(any(target_arch = "wasm32", not(feature = "llama_ct2")))]
fn llama_create_handle_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    Err(to_py_err(vm, "LLaMA CT2 is unavailable in this build (enable llama_ct2 feature)"))
}

// ── release_handle ────────────────────────────────────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
fn llama_release_handle_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let id: u64 = match args.args.first() {
        Some(v) => v.clone().try_into_value::<i64>(vm)? as u64,
        None => return Err(vm.new_type_error("_release_handle_native(id) requires id".to_string())),
    };
    xos_core::ai::chat::ct2::llama::release_handle(id);
    Ok(vm.ctx.none())
}

#[cfg(any(target_arch = "wasm32", not(feature = "llama_ct2")))]
fn llama_release_handle_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    Ok(vm.ctx.none())
}

// ── forward (blocking) ────────────────────────────────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
fn llama_forward_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let av = args.args;
    let id: u64 = match av.first() {
        Some(v) => v.clone().try_into_value::<i64>(vm)? as u64,
        None => return Err(vm.new_type_error("_forward_native(id, prompt) requires id".to_string())),
    };
    let prompt: String = match av.get(1) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_forward_native(id, prompt) requires prompt".to_string())),
    };
    let text = xos_core::ai::chat::ct2::llama::forward(id, &prompt)
        .map_err(|e| to_py_err(vm, e))?;
    Ok(vm.ctx.new_str(text).into())
}

#[cfg(any(target_arch = "wasm32", not(feature = "llama_ct2")))]
fn llama_forward_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    Err(to_py_err(vm, "LLaMA CT2 is unavailable in this build (enable llama_ct2 feature)"))
}

// ── stream_start ──────────────────────────────────────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
fn llama_stream_start_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let av = args.args;
    let id: u64 = match av.first() {
        Some(v) => v.clone().try_into_value::<i64>(vm)? as u64,
        None => return Err(vm.new_type_error("_stream_start_native(id, prompt) requires id".to_string())),
    };
    let prompt: String = match av.get(1) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_stream_start_native(id, prompt) requires prompt".to_string())),
    };
    xos_core::ai::chat::ct2::llama::stream_start(id, &prompt)
        .map_err(|e| to_py_err(vm, e))?;
    Ok(vm.ctx.none())
}

#[cfg(any(target_arch = "wasm32", not(feature = "llama_ct2")))]
fn llama_stream_start_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    Err(to_py_err(vm, "LLaMA CT2 is unavailable in this build (enable llama_ct2 feature)"))
}

// ── stream_next ───────────────────────────────────────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
fn llama_stream_next_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    use xos_core::ai::chat::ct2::llama::StreamNextResult;
    let id: u64 = match args.args.first() {
        Some(v) => v.clone().try_into_value::<i64>(vm)? as u64,
        None => return Err(vm.new_type_error("_stream_next_native(id) requires id".to_string())),
    };
    match xos_core::ai::chat::ct2::llama::stream_next(id) {
        StreamNextResult::Token(t) => Ok(vm.ctx.new_str(t).into()),
        StreamNextResult::NotReady  => Ok(vm.ctx.new_str("").into()),
        StreamNextResult::Done      => Ok(vm.ctx.none()),
    }
}

#[cfg(any(target_arch = "wasm32", not(feature = "llama_ct2")))]
fn llama_stream_next_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    Err(to_py_err(vm, "LLaMA CT2 is unavailable in this build (enable llama_ct2 feature)"))
}

// ── module assembly ───────────────────────────────────────────────────────────

pub fn make_chat_module(vm: &VirtualMachine) -> PyRef<PyModule> {
    let chat = vm.new_module("xos.ai.chat", vm.ctx.new_dict(), None);
    let llama = vm.new_module("xos.ai.chat.llama", vm.ctx.new_dict(), None);

    llama.set_attr("_create_handle_native",  vm.new_function("_create_handle_native",  llama_create_handle_native),  vm).ok();
    llama.set_attr("_release_handle_native", vm.new_function("_release_handle_native", llama_release_handle_native), vm).ok();
    llama.set_attr("_forward_native",        vm.new_function("_forward_native",        llama_forward_native),        vm).ok();
    llama.set_attr("_stream_start_native",   vm.new_function("_stream_start_native",   llama_stream_start_native),   vm).ok();
    llama.set_attr("_stream_next_native",    vm.new_function("_stream_next_native",    llama_stream_next_native),    vm).ok();

    let scope = vm.new_scope_with_builtins();
    for name in ["_create_handle_native", "_release_handle_native",
                 "_forward_native", "_stream_start_native", "_stream_next_native"] {
        if let Ok(f) = llama.get_attr(name, vm) {
            scope.globals.set_item(name, f, vm).ok();
        }
    }

    let glue = r#"
_TEMPLATES = {
    "llama3": lambda p: (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        + p
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    ),
    "llama2": lambda p: f"<s>[INST] {p} [/INST]",
}

def _infer_template(size):
    s = size.lower()
    if "llama-2" in s or "llama2" in s:
        return "llama2"
    if "instruct" in s or "chat" in s:
        return "llama3"
    return None


class StreamHandle:
    """
    Returned by LlamaModel.forward(streaming=True).

    Non-blocking poll for UI tick loops:
        handle = model.forward(prompt, streaming=True)
        token = handle.poll()  # "" = not ready, str = token, None = done

    Blocking iteration for scripts:
        for token in model.forward(prompt, streaming=True):
            print(token, end="")
    """
    def __init__(self, handle_id, model):
        self._handle_id = handle_id
        self._model = model  # keeps model alive so __del__ can't fire mid-stream

    def poll(self):
        """Non-blocking. Returns a token str, '' if not ready, or None when done."""
        return _stream_next_native(self._handle_id)

    def __iter__(self):
        return self

    def __next__(self):
        import time
        while True:
            token = self.poll()
            if token is None:
                raise StopIteration
            if token != "":
                return token
            time.sleep(0.001)


class LlamaModel:
    def __init__(self, size, template):
        self._handle_id = None
        self._handle_id = _create_handle_native(size)
        self._template_fn = _TEMPLATES.get(template) if template else None

    def __del__(self):
        # Releases the strong Arc. When the last handle for this model is
        # released the worker thread exits and the model is freed from RAM.
        try:
            hid = getattr(self, "_handle_id", None)
            if hid is not None:
                _release_handle_native(hid)
        except Exception:
            pass

    def _apply_template(self, prompt):
        if self._template_fn is not None:
            return self._template_fn(str(prompt))
        return str(prompt)

    def forward(self, prompt, streaming=False):
        """
        Generate a reply for prompt. Template is applied automatically.

        streaming=False (default): blocks and returns the complete reply string.
        streaming=True: starts generation immediately and returns a StreamHandle.
          Iterate it to block token-by-token, or call .poll() each UI tick.
        """
        wrapped = self._apply_template(prompt)
        if not streaming:
            return _forward_native(self._handle_id, wrapped)
        _stream_start_native(self._handle_id, wrapped)
        return StreamHandle(self._handle_id, self)


def load(size="1b-instruct", template="auto"):
    """
    Load a LLaMA CT2 model by size name (e.g. "1b-instruct", "3b-instruct").
    Downloaded on first use. Two load() calls with the same size share one
    background thread and one loaded model. The model is freed from RAM when
    all handles returned by load() are garbage collected.

    template: "auto" (infer from name), a family key ("llama3", "llama2"),
              or None (no wrapping — pass raw prompts yourself).
    """
    resolved = _infer_template(size) if template == "auto" else template
    return LlamaModel(size, resolved)
"#;
    if vm.run_code_string(scope.clone(), glue, "<xos.ai.chat.llama>".to_string()).is_ok() {
        for name in ["load", "LlamaModel", "StreamHandle"] {
            if let Ok(obj) = scope.globals.get_item(name, vm) {
                llama.set_attr(name, obj, vm).ok();
            }
        }
    }

    chat.set_attr("llama", llama, vm).ok();
    chat
}
