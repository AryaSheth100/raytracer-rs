mod cpu_viewer;
mod gpu_viewer;
mod input;
mod scenes;

pub use cpu_viewer::{CpuCoordinator, CpuWorker, CpuWorkerResult};
pub use gpu_viewer::WebGpuViewer;

use wasm_bindgen::prelude::*;

#[wasm_bindgen(getter_with_clone)]
pub struct FrameStats {
    pub fps: f64,
    pub ms_per_frame: f64,
    pub spp: u32,
    /// Samples traced in this frame.
    pub spp_this_frame: u32,
    /// Measured GPU time of this image's stages in ms, 0 if the browser gives no timings:
    /// path tracing (one sample per pixel) and denoising.
    pub gpu_sample_ms: f64,
    pub gpu_denoise_ms: f64,
    pub mrays_per_sec: f64,
    /// Rays traced since the last accumulation reset (as f64 for JS; exact below 2^53).
    pub total_rays: f64,
    pub denoiser_enabled: bool,
    pub temporal_enabled: bool,
    pub restir_enabled: bool,
    pub integrator: String,
    pub orbit_mode: bool,
    pub exposure_ev: f32,
    pub screenshot_requested: bool,
}

#[wasm_bindgen]
pub fn init_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&JsValue::from_str(&info.to_string()));
    }));
}

/// Diagnostics: choose the path-tracing kernel variant for viewers created afterwards.
/// `ray_count_mode`: 0 = workgroup reduction (uses workgroupBarrier), 1 = per-thread
/// atomics (default, barrier-free), 2 = no ray counting. `trace_in_kernel = false`
/// skips the path tracing itself while keeping bindings, accumulation and counting.
/// `debug_stage`: 0 = normal, 1 = sky only, 2 = brute-force primary hit, 3 = BVH primary
/// hit, 4 = full tracing with brute-force intersection (see `gpu::set_kernel_variant`).
#[wasm_bindgen]
pub fn set_gpu_kernel_variant(ray_count_mode: u32, trace_in_kernel: bool, debug_stage: u32) {
    use raytracer_rs::gpu::{set_kernel_variant, RayCountMode};
    let mode = match ray_count_mode {
        0 => RayCountMode::WorkgroupReduce,
        2 => RayCountMode::Off,
        _ => RayCountMode::PerThreadAtomic,
    };
    set_kernel_variant(mode, trace_in_kernel, debug_stage);
}

/// GPU BVH traversal for viewers created afterwards: 0 = stack (original), 1 = flat,
/// 2 = threaded (stackless). The web build defaults to threaded (see `WebGpuViewer::create`
/// callers in app.js): the stack traversal hangs AMD RDNA4 under Chrome's D3D12 backend.
#[wasm_bindgen]
pub fn set_gpu_traversal(mode: u32) {
    raytracer_rs::gpu::set_traversal_mode(raytracer_rs::gpu::TraversalMode::from_u32(mode));
}
