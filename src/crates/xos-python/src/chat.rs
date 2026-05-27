use rustpython_vm::{builtins::PyModule, function::FuncArgs, PyRef, PyResult, VirtualMachine};

fn to_py_err(
    vm: &VirtualMachine,
    msg: impl Into<String>,
) -> rustpython_vm::builtins::PyBaseExceptionRef {
    vm.new_runtime_error(msg.into())
}

// ── forward (synchronous) ────────────────────────────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
fn llama_forward_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let av = args.args;
    let size: String = match av.first() {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_forward_native(size, prompt, wrap) requires size".to_string())),
    };
    let prompt: String = match av.get(1) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_forward_native(size, prompt, wrap) requires prompt".to_string())),
    };
    let wrap: bool = match av.get(2) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => true,
    };
    let text = xos_core::ai::chat::ct2::llama::generate_once(&size, &prompt, wrap)
        .map_err(|e| to_py_err(vm, e))?;
    Ok(vm.ctx.new_str(text).into())
}

#[cfg(any(target_arch = "wasm32", not(feature = "llama_ct2")))]
fn llama_forward_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    Err(to_py_err(vm, "LLaMA CT2 is unavailable in this build (enable llama_ct2 feature)"))
}

// ── submit (async) ───────────────────────────────────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
fn llama_submit_native(args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    let av = args.args;
    let size: String = match av.first() {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_submit_native(size, prompt, wrap) requires size".to_string())),
    };
    let prompt: String = match av.get(1) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => return Err(vm.new_type_error("_submit_native(size, prompt, wrap) requires prompt".to_string())),
    };
    let wrap: bool = match av.get(2) {
        Some(v) => v.clone().try_into_value(vm)?,
        None => true,
    };
    xos_core::ai::chat::ct2::llama::submit_async(&size, &prompt, wrap)
        .map_err(|e| to_py_err(vm, e))?;
    Ok(vm.ctx.none())
}

#[cfg(any(target_arch = "wasm32", not(feature = "llama_ct2")))]
fn llama_submit_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    Err(to_py_err(vm, "LLaMA CT2 is unavailable in this build (enable llama_ct2 feature)"))
}

// ── poll ─────────────────────────────────────────────────────────────────────

#[cfg(all(not(target_arch = "wasm32"), feature = "llama_ct2"))]
fn llama_poll_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    match xos_core::ai::chat::ct2::llama::poll_result() {
        None => Ok(vm.ctx.none()),
        Some(Ok(text)) => Ok(vm.ctx.new_str(text).into()),
        Some(Err(e)) => Err(to_py_err(vm, e)),
    }
}

#[cfg(any(target_arch = "wasm32", not(feature = "llama_ct2")))]
fn llama_poll_native(_args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    Err(to_py_err(vm, "LLaMA CT2 is unavailable in this build (enable llama_ct2 feature)"))
}

// ── module assembly ──────────────────────────────────────────────────────────

pub fn make_chat_module(vm: &VirtualMachine) -> PyRef<PyModule> {
    let chat = vm.new_module("xos.ai.chat", vm.ctx.new_dict(), None);
    let llama = vm.new_module("xos.ai.chat.llama", vm.ctx.new_dict(), None);

    llama.set_attr("_forward_native", vm.new_function("_forward_native", llama_forward_native), vm).ok();
    llama.set_attr("_submit_native",  vm.new_function("_submit_native",  llama_submit_native),  vm).ok();
    llama.set_attr("_poll_native",    vm.new_function("_poll_native",    llama_poll_native),    vm).ok();

    let scope = vm.new_scope_with_builtins();
    for name in ["_forward_native", "_submit_native", "_poll_native"] {
        if let Ok(f) = llama.get_attr(name, vm) {
            scope.globals.set_item(name, f, vm).ok();
        }
    }

    let glue = r#"
class _LlamaModel:
    """CTranslate2 LLaMA — forward() for scripts, submit()/poll() for UI apps."""
    def __init__(self, size):
        self._size = size

    def forward(self, prompt, template=True):
        """Synchronous. Returns the reply string. Pass template=False to send raw prompt."""
        return _forward_native(self._size, str(prompt), bool(template))

    def submit(self, prompt, template=True):
        """Non-blocking. Kicks off inference on the background worker. Pass template=False to send raw prompt."""
        _submit_native(self._size, str(prompt), bool(template))

    def poll(self):
        """Non-blocking. Returns None while running, reply string when done."""
        return _poll_native()

def load(size="1b-instruct"):
    return _LlamaModel(size)
"#;
    if vm.run_code_string(scope.clone(), glue, "<xos.ai.chat.llama>".to_string()).is_ok() {
        if let Ok(f) = scope.globals.get_item("load", vm) {
            llama.set_attr("load", f, vm).ok();
        }
        if let Ok(c) = scope.globals.get_item("_LlamaModel", vm) {
            llama.set_attr("LlamaModel", c, vm).ok();
        }
    }

    chat.set_attr("llama", llama, vm).ok();
    chat
}
