//! Runtime setup hooks for tensor backend initialization.

#[cfg(target_arch = "wasm32")]
pub async fn ensure_initialized() {
    // wasm uses ndarray backend; no GPU runtime bootstrap required.
}

#[cfg(target_arch = "wasm32")]
#[inline]
pub fn is_initialized() -> bool {
    true
}

#[cfg(not(target_arch = "wasm32"))]
pub fn ensure_initialized() {
    use burn_wgpu::{graphics::AutoGraphicsApi, init_setup, RuntimeOptions, WgpuDevice};
    use std::sync::OnceLock;
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        let device = WgpuDevice::default();
        let _setup = init_setup::<AutoGraphicsApi>(&device, RuntimeOptions::default());
    });
}
