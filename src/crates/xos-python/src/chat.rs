use rustpython_vm::{builtins::PyModule, function::FuncArgs, PyRef, PyResult, VirtualMachine};

fn to_py_err(
    vm: &VirtualMachine,
    msg: impl Into<String>,
) -> rustpython_vm::builtins::PyBaseExceptionRef {
    vm.new_runtime_error(msg.into())
}

fn llama_create_handle_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let av = &args.args;
    let size: String = match av.first() {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_create_handle_native(size, backend) requires size".to_string())),
    };
    let backend_s: String = match av.get(1) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_create_handle_native(size, backend) requires backend".to_string())),
    };
    let backend = xos_core::ai::chat::LlamaBackend::from_str(&backend_s)
        .ok_or_else(|| to_py_err(vm, format!("unknown backend '{backend_s}' (use 'ct2' or 'burn')")))?;
    let id = xos_core::ai::chat::create_handle(&size, backend)
        .map_err(|e| to_py_err(vm, e))?;
    Ok(vm.ctx.new_int(id).into())
}

fn llama_release_handle_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let id: u64 = match args.args.first() {
        Some(v) => v.clone().try_into_value::<i64>(vm)? as u64,
        None => return Err(vm.new_type_error("_release_handle_native(id) requires id".to_string())),
    };
    xos_core::ai::chat::release_handle(id);
    Ok(vm.ctx.none())
}

fn llama_forward_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let av = &args.args;
    let id: u64 = match av.first() {
        Some(v) => v.clone().try_into_value::<i64>(vm)? as u64,
        None => return Err(vm.new_type_error("_forward_native(id, prompt) requires id".to_string())),
    };
    let prompt: String = match av.get(1) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_forward_native(id, prompt) requires prompt".to_string())),
    };
    let text = xos_core::ai::chat::forward(id, &prompt)
        .map_err(|e| to_py_err(vm, e))?;
    Ok(vm.ctx.new_str(text).into())
}

fn llama_stream_start_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let av = &args.args;
    let id: u64 = match av.first() {
        Some(v) => v.clone().try_into_value::<i64>(vm)? as u64,
        None => return Err(vm.new_type_error("_stream_start_native(id, prompt) requires id".to_string())),
    };
    let prompt: String = match av.get(1) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_stream_start_native(id, prompt) requires prompt".to_string())),
    };
    xos_core::ai::chat::stream_start(id, &prompt)
        .map_err(|e| to_py_err(vm, e))?;
    Ok(vm.ctx.none())
}

fn llama_stream_next_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let id: u64 = match args.args.first() {
        Some(v) => v.clone().try_into_value::<i64>(vm)? as u64,
        None => return Err(vm.new_type_error("_stream_next_native(id) requires id".to_string())),
    };
    match xos_core::ai::chat::stream_next(id) {
        xos_core::ai::chat::StreamNextResult::Token(t) => Ok(vm.ctx.new_str(t).into()),
        xos_core::ai::chat::StreamNextResult::NotReady  => Ok(vm.ctx.new_str("").into()),
        xos_core::ai::chat::StreamNextResult::Done      => Ok(vm.ctx.none()),
    }
}

// ── module assembly ───────────────────────────────────────────────────────────

pub fn make_chat_module(vm: &VirtualMachine) -> PyRef<PyModule> {
    let chat  = vm.new_module("xos.ai.chat", vm.ctx.new_dict(), None);
    let llama = vm.new_module("xos.ai.chat.llama", vm.ctx.new_dict(), None);

    llama.set_attr("_create_handle_native",  vm.new_function("_create_handle_native",  llama_create_handle_native),  vm).ok();
    llama.set_attr("_release_handle_native", vm.new_function("_release_handle_native", llama_release_handle_native), vm).ok();
    llama.set_attr("_forward_native",        vm.new_function("_forward_native",        llama_forward_native),        vm).ok();
    llama.set_attr("_stream_start_native",   vm.new_function("_stream_start_native",   llama_stream_start_native),   vm).ok();
    llama.set_attr("_stream_next_native",    vm.new_function("_stream_next_native",    llama_stream_next_native),    vm).ok();

    let scope = vm.new_scope_with_builtins();
    for name in ["_create_handle_native", "_release_handle_native", "_forward_native", "_stream_start_native", "_stream_next_native"] {
        if let Ok(f) = llama.get_attr(name, vm) {
            scope.globals.set_item(name, f, vm).ok();
        }
    }

    let glue = r#"
CT2  = "ct2"
BURN = "burn"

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


class StreamResult:
    """Returned by StreamHandle.poll(). Check .ready and .done before reading .token."""
    def __init__(self, ready, done, token=""):
        self.ready = ready
        self.done  = done
        self.token = token


class StreamHandle:
    """
    Returned by LlamaModel.forward(streaming=True).

    Non-blocking poll for UI tick loops:
        handle = model.forward(prompt, streaming=True)
        result = handle.poll()
        # result.ready → token available, read result.token
        # result.done  → generation finished, clean up
        # neither      → not ready yet, call again next tick

    Blocking iteration for scripts:
        for token in model.forward(prompt, streaming=True):
            print(token, end="")
    """
    def __init__(self, handle_id, model):
        self._handle_id = handle_id
        self._model = model  # keeps model alive so __del__ can't fire mid-stream

    def poll(self):
        """Non-blocking. Returns a StreamResult with .ready, .done, and .token."""
        result = _stream_next_native(self._handle_id)
        if result is None:
            return StreamResult(ready=False, done=True)
        if result == "":
            return StreamResult(ready=False, done=False)
        return StreamResult(ready=True, done=False, token=result)

    def __iter__(self):
        return self

    def __next__(self):
        import time
        while True:
            result = self.poll()
            if result.done:
                raise StopIteration
            if result.ready:
                return result.token
            time.sleep(0.001)


class LlamaModel:
    def __init__(self, size, template, backend):
        self._handle_id = _create_handle_native(size, backend)
        self._template_fn = _TEMPLATES.get(template) if template else None

    def __del__(self):
        try:
            _release_handle_native(self._handle_id)
        except Exception:
            # Avoid destructor-time exceptions in minimal wasm stdlib environments.
            pass

    def _apply_template(self, prompt):
        if self._template_fn is not None:
            return self._template_fn(str(prompt))
        return str(prompt)

    def forward(self, prompt, streaming=False):
        wrapped = self._apply_template(prompt)
        if not streaming:
            return _forward_native(self._handle_id, wrapped)
        _stream_start_native(self._handle_id, wrapped)
        return StreamHandle(self._handle_id, self)


def load(size="1b-instruct", template="auto", backend=BURN):
    """
    Load a LLaMA model by size name (e.g. "1b-instruct", "3b-instruct").
    backend: BURN (default) or CT2.
    template: "auto" infers from size, or "llama3"/"llama2"/None.
    """
    resolved = _infer_template(size) if template == "auto" else template
    return LlamaModel(size, resolved, backend)
"#;
    if vm.run_code_string(scope.clone(), glue, "<xos.ai.chat.llama>".to_string()).is_ok() {
        for name in ["load", "LlamaModel", "StreamHandle", "StreamResult", "CT2", "BURN"] {
            if let Ok(obj) = scope.globals.get_item(name, vm) {
                llama.set_attr(name, obj, vm).ok();
            }
        }
    }

    chat.set_attr("llama", llama, vm).ok();
    chat
}
