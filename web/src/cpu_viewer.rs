use crate::input::{map_dom_key, map_dom_mouse_button};
use crate::scenes::{build_scene, integrator_name, parse_integrator};
use crate::FrameStats;
use raytracer_rs::denoise::{
    compute_spatial_variance_cpu, denoise_cpu, luminance, AovBuffers, DenoiseConfig,
};
use raytracer_rs::image::tonemap_aces_srgb;
use raytracer_rs::rng::Rng;
use raytracer_rs::scene::{AccelMode, Camera, Integrator, Scene};
use raytracer_rs::vec3::{Color, Point, Vec3};
use raytracer_rs::viewer::camera::{CameraController, ViewerAction};
use raytracer_rs::viewer::pacer::{FramePacer, TonemapMode, ViewerLogic};
use wasm_bindgen::prelude::*;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Main-thread coordinator for the multi-worker CPU path tracer fallback.
/// Reuses `ViewerLogic` / `CameraController` / `tonemap_aces_srgb` / `denoise_cpu`.
#[wasm_bindgen]
pub struct CpuCoordinator {
    logic: ViewerLogic,
    width: u32,
    height: u32,
    generation: u32,
    pass_idx: u32,
    color_sum: Vec<Color>,
    albedo_sum: Vec<Color>,
    normal_sum: Vec<Vec3>,
    depth_sum: Vec<f64>,
    luma_mean: Vec<f64>,
    luma_m2: Vec<f64>,
    row_samples: Vec<u32>,
    denoised_cache: Option<Vec<Color>>,
    rgba_out: Vec<u8>,
    total_rays: u64,
    prev_pass_rays: u64,
    ema_fps: f64,
    ema_mrays: f64,
    /// Maximum path length sent to the workers (camera_params[9]).
    max_depth: u32,
    /// Fog optical depth and anisotropy sent to the workers (camera_params[11..13]).
    fog: (f64, f64),
}

#[wasm_bindgen]
impl CpuCoordinator {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scene_id: &str,
        width: u32,
        height: u32,
        hdr_bytes: Option<Vec<u8>>,
        bunny_bytes: Option<Vec<u8>>,
        rtscene_bytes: Option<Vec<u8>>,
        env_override: Option<String>,
    ) -> Result<CpuCoordinator, JsValue> {
        let w = width.max(1);
        let h = height.max(1);
        let aspect = w as f64 / h as f64;
        let built = build_scene(
            scene_id,
            aspect,
            AccelMode::Bvh4,
            hdr_bytes.as_deref(),
            bunny_bytes.as_deref(),
            rtscene_bytes.as_deref(),
            env_override.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))?;

        let logic = ViewerLogic::new(
            CameraController::from_camera(&built.camera),
            Integrator::Mis,
            false,
            built.default_exposure_ev,
            TonemapMode::Aces,
            FramePacer::new(Some(1), 1),
        );

        let n_px = (w as usize) * (h as usize);
        Ok(Self {
            logic,
            width: w,
            height: h,
            generation: 1,
            pass_idx: 0,
            color_sum: vec![Color::default(); n_px],
            albedo_sum: vec![Color::default(); n_px],
            normal_sum: vec![Vec3::default(); n_px],
            depth_sum: vec![0.0; n_px],
            luma_mean: vec![0.0; n_px],
            luma_m2: vec![0.0; n_px],
            row_samples: vec![0; h as usize],
            denoised_cache: None,
            rgba_out: vec![0; n_px * 4],
            total_rays: 0,
            prev_pass_rays: 0,
            ema_fps: 0.0,
            ema_mrays: 0.0,
            max_depth: 30,
            fog: (0.0, 0.3),
        })
    }

    pub fn switch_scene(
        &mut self,
        scene_id: &str,
        hdr_bytes: Option<Vec<u8>>,
        bunny_bytes: Option<Vec<u8>>,
        rtscene_bytes: Option<Vec<u8>>,
        env_override: Option<String>,
        keep_exposure: Option<bool>,
    ) -> Result<(), JsValue> {
        let aspect = self.width as f64 / self.height as f64;
        let built = build_scene(
            scene_id,
            aspect,
            AccelMode::Bvh4,
            hdr_bytes.as_deref(),
            bunny_bytes.as_deref(),
            rtscene_bytes.as_deref(),
            env_override.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))?;

        self.logic.camera = CameraController::from_camera(&built.camera);
        if !keep_exposure.unwrap_or(false) {
            self.logic.exposure_ev = built.default_exposure_ev;
        }
        self.logic.input.clear();
        self.clear_accum();
        Ok(())
    }

    fn clear_accum(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.pass_idx = 0;
        self.color_sum.fill(Color::default());
        self.albedo_sum.fill(Color::default());
        self.normal_sum.fill(Vec3::default());
        self.depth_sum.fill(0.0);
        self.luma_mean.fill(0.0);
        self.luma_m2.fill(0.0);
        self.row_samples.fill(0);
        self.denoised_cache = None;
        self.total_rays = 0;
        self.prev_pass_rays = 0;
        self.logic.needs_reset = false;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if (w, h) == (self.width, self.height) {
            return;
        }
        self.width = w;
        self.height = h;
        self.logic.camera.set_aspect(w as f64 / h as f64);
        let n_px = (w as usize) * (h as usize);
        self.color_sum.resize(n_px, Color::default());
        self.albedo_sum.resize(n_px, Color::default());
        self.normal_sum.resize(n_px, Vec3::default());
        self.depth_sum.resize(n_px, 0.0);
        self.luma_mean.resize(n_px, 0.0);
        self.luma_m2.resize(n_px, 0.0);
        self.row_samples.resize(h as usize, 0);
        self.rgba_out.resize(n_px * 4, 0);
        self.clear_accum();
    }

    pub fn step_inputs(&mut self, dt_ms: f64) -> bool {
        let dt_secs = (dt_ms * 1e-3).clamp(0.0001, 0.25);
        self.logic.step_movement(dt_secs);
        self.logic.needs_reset
    }

    pub fn consume_reset(&mut self) -> bool {
        if self.logic.needs_reset {
            self.clear_accum();
            true
        } else {
            false
        }
    }

    pub fn generation(&self) -> u32 {
        self.generation
    }

    pub fn pass_idx(&self) -> u32 {
        self.pass_idx
    }

    pub fn integrator_id(&self) -> u32 {
        match self.logic.integrator {
            Integrator::Naive => 0,
            Integrator::Nee => 1,
            Integrator::Mis => 2,
        }
    }

    pub fn camera_params(&self) -> Vec<f64> {
        let cam = self.logic.camera.to_camera();
        vec![
            cam.origin.x,
            cam.origin.y,
            cam.origin.z,
            cam.at.x,
            cam.at.y,
            cam.at.z,
            cam.vfov_deg,
            cam.aspect,
            cam.aperture,
            self.max_depth as f64,
            if self.logic.restir_enabled { 1.0 } else { 0.0 },
            self.fog.0,
            self.fog.1,
        ]
    }

    /// Fog by optical depth across the scene box (0 = off) and anisotropy g.
    pub fn set_fog(&mut self, tau: f64, g: f64) {
        let f = (tau.max(0.0), g.clamp(-0.95, 0.95));
        if f != self.fog {
            self.fog = f;
            self.logic.needs_reset = true;
        }
    }

    /// Maximum bounces per path (1..=64). Restarts accumulation.
    pub fn set_max_depth(&mut self, depth: u32) {
        let d = depth.clamp(1, 64);
        if d != self.max_depth {
            self.max_depth = d;
            self.logic.needs_reset = true;
        }
    }

    /// `[pos.xyz, yaw, pitch, focus_distance, vfov, aperture, orbit]` (shareable links).
    pub fn camera_state(&self) -> Vec<f64> {
        self.logic.camera.state().to_vec()
    }

    pub fn set_camera_state(&mut self, state: &[f64]) -> bool {
        let ok = self.logic.camera.set_state(state);
        if ok {
            self.logic.needs_reset = true;
        }
        ok
    }

    pub fn set_aperture(&mut self, aperture: f64) {
        if self.logic.camera.set_aperture(aperture) {
            self.logic.needs_reset = true;
        }
    }

    pub fn set_focus_distance(&mut self, distance: f64) {
        if self.logic.camera.set_focus_distance(distance) {
            self.logic.needs_reset = true;
        }
    }

    /// Click-to-focus: use the accumulated primary-hit depth at pixel `(x, y)`.
    /// Returns the new focus distance, or 0 if nothing is there yet (or sky).
    pub fn focus_at(&mut self, x: u32, y: u32) -> f64 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        let n = self.row_samples[y as usize];
        if n == 0 {
            return 0.0;
        }
        let ray_depth = self.depth_sum[(y * self.width + x) as usize] / n as f64;
        let depth = self
            .logic
            .camera
            .ray_distance_to_focus_depth(ray_depth, x, y, self.width, self.height);
        if depth > 1e-6 {
            self.set_focus_distance(depth);
            depth
        } else {
            0.0
        }
    }

    /// Ingest one worker's interleaved row results (`j = start_row, start_row + stride, ...`).
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_worker_rows(
        &mut self,
        generation: u32,
        start_row: u32,
        stride: u32,
        spp: u32,
        rgb_sums: &[f32],
        aov_flat: &[f32],
        rays: f64,
    ) -> bool {
        if generation != self.generation {
            return false;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let stride = stride.max(1) as usize;
        let has_aov = !aov_flat.is_empty();

        let mut row_idx = 0usize;
        let mut j = start_row as usize;
        while j < h {
            let prev_n = self.row_samples[j];
            let next_n = prev_n + spp;
            self.row_samples[j] = next_n;

            let dst_off = j * w;
            let src_rgb_off = row_idx * w * 3;
            let src_aov_off = row_idx * w * 8;
            for i in 0..w {
                let p_idx = dst_off + i;
                let s3 = src_rgb_off + i * 3;
                let c = Color::new(
                    rgb_sums[s3] as f64,
                    rgb_sums[s3 + 1] as f64,
                    rgb_sums[s3 + 2] as f64,
                );
                self.color_sum[p_idx] += c;

                if has_aov {
                    let s8 = src_aov_off + i * 8;
                    self.albedo_sum[p_idx] += Color::new(
                        aov_flat[s8] as f64,
                        aov_flat[s8 + 1] as f64,
                        aov_flat[s8 + 2] as f64,
                    );
                    self.normal_sum[p_idx] += Vec3::new(
                        aov_flat[s8 + 3] as f64,
                        aov_flat[s8 + 4] as f64,
                        aov_flat[s8 + 5] as f64,
                    );
                    self.depth_sum[p_idx] += aov_flat[s8 + 6] as f64;

                    // Combine worker sample luminance into running Welford mean/M2 for spp=1 per pass
                    let y = luminance(c / spp.max(1) as f64);
                    let n = next_n as f64;
                    let delta = y - self.luma_mean[p_idx];
                    self.luma_mean[p_idx] += delta / n;
                    let delta2 = y - self.luma_mean[p_idx];
                    // If spp > 1, worker provides m2 in s8+7; for spp==1, single sample M2 is 0
                    self.luma_m2[p_idx] += delta * delta2 + aov_flat[s8 + 7] as f64;
                }
            }
            row_idx += 1;
            j += stride;
        }
        self.total_rays += rays as u64;
        self.denoised_cache = None;
        true
    }

    pub fn finish_pass(&mut self, pass_dt_ms: f64) {
        self.pass_idx += 1;
        let dt_secs = (pass_dt_ms * 1e-3).max(1e-4);
        let inst_fps = 1.0 / dt_secs;
        self.ema_fps = if self.ema_fps > 0.0 {
            self.ema_fps * 0.7 + inst_fps * 0.3
        } else {
            inst_fps
        };

        let delta_rays = self.total_rays.saturating_sub(self.prev_pass_rays);
        self.prev_pass_rays = self.total_rays;
        let inst_mrays = delta_rays as f64 / (dt_secs * 1e6);
        self.ema_mrays = if self.ema_mrays > 0.0 {
            self.ema_mrays * 0.7 + inst_mrays * 0.3
        } else {
            inst_mrays
        };

        if self.logic.denoiser_enabled {
            self.run_denoiser();
        }
    }

    fn run_denoiser(&mut self) {
        let w = self.width as usize;
        let h = self.height as usize;
        let min_spp = self.row_samples.iter().copied().min().unwrap_or(0);
        if min_spp == 0 {
            return;
        }
        let n_px = w * h;
        let mut color = vec![Color::default(); n_px];
        let mut albedo = vec![Color::default(); n_px];
        let mut normal = vec![Vec3::default(); n_px];
        let mut depth = vec![0.0f64; n_px];
        let mut variance = vec![0.0f64; n_px];

        for j in 0..h {
            let n = self.row_samples[j].max(1) as f64;
            let inv = 1.0 / n;
            for i in 0..w {
                let idx = j * w + i;
                color[idx] = self.color_sum[idx] * inv;
                albedo[idx] = self.albedo_sum[idx] * inv;
                normal[idx] = self.normal_sum[idx] * inv;
                depth[idx] = self.depth_sum[idx] * inv;
                variance[idx] = if n >= 2.0 {
                    (self.luma_m2[idx] / (n * (n - 1.0))).max(0.0)
                } else {
                    0.0
                };
            }
        }
        let cfg = DenoiseConfig::default().viewer(min_spp);
        let mut aovs = AovBuffers {
            width: w,
            height: h,
            color,
            albedo,
            normal,
            depth,
            variance,
        };
        if min_spp < 2 {
            aovs.variance = compute_spatial_variance_cpu(&aovs, &cfg, 1);
        }
        self.denoised_cache = Some(denoise_cpu(&aovs, &cfg, 1));
    }

    pub fn tonemap_rgba(&mut self) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let exp = self.logic.exposure_ev as f64;

        if self.logic.denoiser_enabled {
            if self.denoised_cache.is_none() {
                self.run_denoiser();
            }
            if let Some(ref denoised) = self.denoised_cache {
                for (idx, &c) in denoised.iter().enumerate() {
                    let rgb = tonemap_aces_srgb(c, exp);
                    let o = idx * 4;
                    self.rgba_out[o] = rgb[0];
                    self.rgba_out[o + 1] = rgb[1];
                    self.rgba_out[o + 2] = rgb[2];
                    self.rgba_out[o + 3] = 255;
                }
                return self.rgba_out.clone();
            }
        }

        for j in 0..h {
            let n = self.row_samples[j];
            for i in 0..w {
                let idx = j * w + i;
                let o = idx * 4;
                if n == 0 {
                    self.rgba_out[o] = 0;
                    self.rgba_out[o + 1] = 0;
                    self.rgba_out[o + 2] = 0;
                    self.rgba_out[o + 3] = 255;
                } else {
                    let c = self.color_sum[idx] / (n as f64);
                    let rgb = tonemap_aces_srgb(c, exp);
                    self.rgba_out[o] = rgb[0];
                    self.rgba_out[o + 1] = rgb[1];
                    self.rgba_out[o + 2] = rgb[2];
                    self.rgba_out[o + 3] = 255;
                }
            }
        }
        self.rgba_out.clone()
    }

    pub fn stats(&mut self) -> FrameStats {
        let spp = self.row_samples.iter().copied().min().unwrap_or(0);
        let screenshot_requested = self.logic.pending_screenshot;
        self.logic.pending_screenshot = false;
        let ms = if self.ema_fps > 0.0 {
            1000.0 / self.ema_fps
        } else {
            0.0
        };
        FrameStats {
            fps: self.ema_fps,
            ms_per_frame: ms,
            spp,
            spp_this_frame: 1,
            gpu_sample_ms: 0.0,
            gpu_denoise_ms: 0.0,
            mrays_per_sec: self.ema_mrays,
            total_rays: self.total_rays as f64,
            denoiser_enabled: self.logic.denoiser_enabled,
            temporal_enabled: self.logic.temporal_enabled,
            restir_enabled: self.logic.restir_enabled,
            integrator: integrator_name(self.logic.integrator).to_string(),
            orbit_mode: self.logic.camera.orbit_mode,
            exposure_ev: self.logic.exposure_ev,
            screenshot_requested,
        }
    }

    pub fn on_key(&mut self, code: &str, pressed: bool) -> bool {
        if let Some(k) = map_dom_key(code) {
            if let Some(action) = self.logic.input.on_key(k, pressed) {
                self.logic.apply_action(action);
            }
            true
        } else {
            false
        }
    }

    pub fn on_mouse_button(&mut self, button: i16, pressed: bool) {
        if let Some(b) = map_dom_mouse_button(button) {
            self.logic.input.on_mouse_button(b, pressed);
        }
    }

    pub fn on_pointer_move(&mut self, x: f64, y: f64) {
        if let Some(action) = self.logic.input.on_cursor_moved(x, y) {
            self.logic.apply_action(action);
        }
    }

    pub fn on_wheel(&mut self, delta_lines: f64) {
        if let Some(action) = self.logic.input.on_scroll(delta_lines) {
            self.logic.apply_action(action);
        }
    }

    pub fn on_touch_drag(&mut self, dx: f64, dy: f64) {
        self.logic.apply_action(ViewerAction::MouseDrag { dx, dy });
    }

    pub fn set_denoiser(&mut self, enabled: bool) {
        self.logic.denoiser_enabled = enabled;
        if !enabled {
            self.denoised_cache = None;
        }
    }

    pub fn set_temporal(&mut self, enabled: bool) {
        self.logic.temporal_enabled = enabled;
    }

    pub fn set_restir(&mut self, enabled: bool) {
        if self.logic.restir_enabled != enabled {
            self.logic.restir_enabled = enabled;
            self.logic.needs_reset = true;
            self.logic.hard_reset = true;
        }
    }

    pub fn set_integrator(&mut self, name: &str) -> Result<(), JsValue> {
        let integ = parse_integrator(name).map_err(|e| JsValue::from_str(&e))?;
        self.logic.apply_action(ViewerAction::SetIntegrator(integ));
        Ok(())
    }

    pub fn set_exposure_ev(&mut self, ev: f32) {
        self.logic.exposure_ev = ev.clamp(-10.0, 10.0);
    }

    pub fn reset(&mut self) {
        self.logic.apply_action(ViewerAction::Reset);
    }
}

#[wasm_bindgen]
pub struct CpuWorkerResult {
    rgb_sums: Vec<f32>,
    aov_flat: Vec<f32>,
    rays: f64,
}

#[wasm_bindgen]
impl CpuWorkerResult {
    pub fn take_rgb(&self) -> js_sys::Float32Array {
        js_sys::Float32Array::from(&self.rgb_sums[..])
    }

    pub fn take_aov(&self) -> js_sys::Float32Array {
        js_sys::Float32Array::from(&self.aov_flat[..])
    }

    pub fn rays(&self) -> f64 {
        self.rays
    }
}

#[wasm_bindgen]
pub struct CpuWorker {
    scene: Option<Scene>,
    /// Default fog box of the current scene (computed once per scene).
    fog_bounds: Option<(raytracer_rs::vec3::Point, raytracer_rs::vec3::Point)>,
}

#[wasm_bindgen]
impl CpuWorker {
    #[wasm_bindgen(constructor)]
    pub fn new() -> CpuWorker {
        Self { scene: None, fog_bounds: None }
    }

    pub fn set_scene(
        &mut self,
        scene_id: &str,
        aspect: f64,
        hdr_bytes: Option<Vec<u8>>,
        bunny_bytes: Option<Vec<u8>>,
        rtscene_bytes: Option<Vec<u8>>,
        env_override: Option<String>,
    ) -> Result<(), JsValue> {
        let built = build_scene(
            scene_id,
            aspect,
            AccelMode::Bvh4,
            hdr_bytes.as_deref(),
            bunny_bytes.as_deref(),
            rtscene_bytes.as_deref(),
            env_override.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))?;
        self.fog_bounds = Some(built.scene.default_fog_bounds());
        self.scene = Some(built.scene);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_rows(
        &mut self,
        worker_id: u32,
        num_workers: u32,
        width: u32,
        height: u32,
        pass_idx: u32,
        spp: u32,
        integrator_id: u32,
        cam_params: &[f64],
    ) -> Result<CpuWorkerResult, JsValue> {
        let scene = self
            .scene
            .as_mut()
            .ok_or_else(|| JsValue::from_str("worker scene not initialized"))?;

        scene.integrator = match integrator_id {
            0 => Integrator::Naive,
            1 => Integrator::Nee,
            _ => Integrator::Mis,
        };

        if cam_params.len() < 9 {
            return Err(JsValue::from_str("invalid camera params"));
        }
        let cam = Camera::new(
            Point::new(cam_params[0], cam_params[1], cam_params[2]),
            Point::new(cam_params[3], cam_params[4], cam_params[5]),
            cam_params[6],
            cam_params[7],
            cam_params[8],
        );

        let w = width as usize;
        let h = height as usize;
        let stride = num_workers.max(1) as usize;
        let start = worker_id as usize;
        let row_count = if start < h {
            (h - start).div_ceil(stride)
        } else {
            0
        };

        let mut rgb_sums = vec![0.0f32; row_count * w * 3];
        let mut aov_flat = vec![0.0f32; row_count * w * 8];
        let mut local_rays = 0u64;
        // Optional 10th camera parameter: max bounces (older callers send 9).
        let depth = cam_params
            .get(9)
            .copied()
            .filter(|d| d.is_finite() && *d >= 1.0)
            .map_or(30, |d| (d as u32).min(64));
        let use_restir = cam_params.get(10).copied().is_some_and(|v| v > 0.5);
        // Optional fog (optical depth, g) in camera params 11 and 12.
        let tau = cam_params.get(11).copied().filter(|v| v.is_finite()).unwrap_or(0.0);
        let fog_g = cam_params.get(12).copied().filter(|v| v.is_finite()).unwrap_or(0.3);
        scene.fog = match self.fog_bounds {
            Some(b) => Scene::fog_from_optical_depth(
                tau,
                raytracer_rs::vec3::Color::new(0.95, 0.95, 0.95),
                fog_g,
                b,
            ),
            None => None,
        };
        let spp = spp.max(1);

        let mut out_row = 0usize;
        let mut j = start;
        while j < h {
            let seed = splitmix64(
                ((j as u64) + 1) ^ ((pass_idx as u64).wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95)),
            );
            let mut rng = Rng::new(seed);
            for i in 0..w {
                let mut c_sum = Color::default();
                let mut a_sum = Color::default();
                let mut n_sum = Vec3::default();
                let mut d_sum = 0.0;
                let mut luma_mean = 0.0;
                let mut luma_m2 = 0.0;

                for s in 0..spp {
                    let u = (i as f64 + rng.next_f64()) / w as f64;
                    let v = ((h - 1 - j) as f64 + rng.next_f64()) / h as f64;
                    let ray = cam.ray(u, v, &mut rng);
                    let (c, aov) = if use_restir {
                        raytracer_rs::restir::trace_pixel_ris_restir(
                            scene,
                            &ray,
                            depth,
                            &mut rng,
                            &mut local_rays,
                        )
                    } else {
                        scene.trace_counted_with_aov(&ray, depth, &mut rng, &mut local_rays)
                    };
                    c_sum += c;
                    a_sum += aov.albedo;
                    n_sum += aov.normal;
                    d_sum += aov.depth;
                    if spp > 1 {
                        let y = luminance(c);
                        let n = (s + 1) as f64;
                        let delta = y - luma_mean;
                        luma_mean += delta / n;
                        let delta2 = y - luma_mean;
                        luma_m2 += delta * delta2;
                    }
                }

                let dst3 = (out_row * w + i) * 3;
                rgb_sums[dst3] = c_sum.x as f32;
                rgb_sums[dst3 + 1] = c_sum.y as f32;
                rgb_sums[dst3 + 2] = c_sum.z as f32;

                let dst8 = (out_row * w + i) * 8;
                aov_flat[dst8] = a_sum.x as f32;
                aov_flat[dst8 + 1] = a_sum.y as f32;
                aov_flat[dst8 + 2] = a_sum.z as f32;
                aov_flat[dst8 + 3] = n_sum.x as f32;
                aov_flat[dst8 + 4] = n_sum.y as f32;
                aov_flat[dst8 + 5] = n_sum.z as f32;
                aov_flat[dst8 + 6] = d_sum as f32;
                aov_flat[dst8 + 7] = luma_m2 as f32;
            }
            out_row += 1;
            j += stride;
        }

        Ok(CpuWorkerResult {
            rgb_sums,
            aov_flat,
            rays: local_rays as f64,
        })
    }
}

impl Default for CpuWorker {
    fn default() -> Self {
        Self::new()
    }
}
