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
    pub mrays_per_sec: f64,
    pub denoiser_enabled: bool,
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
