//! Burn-backed tensors for xos.
//!
//! Search-friendly layout:
//! - **`BurnTensor`** — `burn::tensor::Tensor` on [`XosBackend`] (ML ops, conv, GPU math).
//! - Python-facing CPU [`Tensor`] lives in `xos-python` (`tensor_buf`); frame RGBA uses [`xos_core::engine::FrameState`].

pub mod conv;
pub mod wgpu_init;

pub use burn::tensor::backend::Backend;
pub use burn::tensor::{ElementConversion, Int, Shape, TensorData};

/// Native default backend: Burn WGPU.
#[cfg(any(all(not(target_os = "ios"), not(target_arch = "wasm32")), target_os = "ios"))]
pub use burn_wgpu::{Wgpu, WgpuDevice};
/// Wasm default backend: Burn NdArray (CPU) for broad compatibility in headless browsers.
#[cfg(target_arch = "wasm32")]
pub use burn_ndarray::{NdArray as Wgpu, NdArrayDevice as WgpuDevice};

pub use conv::{conv2d, depthwise_conv2d};

/// Default backend and device for xos tensor ops.
pub type XosBackend = Wgpu;
pub type XosDevice = WgpuDevice;

/// Label for Python `tensor.device` after GPU-backed ops.
pub fn compute_device_label() -> &'static str {
    #[cfg(target_arch = "wasm32")]
    {
        return "cpu";
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
    "gpu"
    }
}

use burn::tensor::Float;

/// Burn float tensor on the default xos backend (use this name in Rust for file search).
pub type BurnTensor<const D: usize> = burn::tensor::Tensor<XosBackend, D, Float>;
/// Alias for float tensors using the default backend
pub type FloatTensor<const D: usize> = BurnTensor<D>;
/// Alias for int tensors using the default backend
pub type IntTensor<const D: usize> = burn::tensor::Tensor<XosBackend, D, Int>;
