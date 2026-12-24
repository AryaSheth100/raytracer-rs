//! Platform-independent interactive viewer application (`ViewerApp`).
//!
//! Contains zero OS/filesystem/windowing/blocking-poll dependencies in its shared
//! path so both native (`winit` / headless) and WebGPU (`wasm32`) can reuse it.

use crate::denoise::DenoiseConfig;
use crate::gpu::LightCacheUse;
use crate::gpu::{DenoiseTarget, GpuDenoiser, GpuRenderer, GpuTemporal, TemporalConfig};
use crate::scene::{Camera, Integrator, Scene};
use crate::viewer::camera::{CameraController, Key, MouseButton, ViewerAction};
use crate::viewer::display::DisplayPipeline;
use crate::viewer::pacer::{FramePacer, TonemapMode, ViewerLogic};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct ViewerConfig {
    pub scene_name: String,
    pub integrator: Integrator,
    pub denoiser: bool,
    pub temporal: bool,
    pub restir: bool,
    pub exposure_ev: f32,
    pub tonemap_mode: TonemapMode,
    pub max_depth: u32,
    pub fixed_spp: Option<u32>,
    pub max_spp_per_frame: u32,
}

impl Default for ViewerConfig {
    fn default() -> Self {
        Self {
            scene_name: "scene".to_string(),
            integrator: Integrator::Mis,
            denoiser: false,
            temporal: true,
            restir: false,
            exposure_ev: 0.0,
            tonemap_mode: TonemapMode::Aces,
            max_depth: 30,
            fixed_spp: None,
            max_spp_per_frame: 16,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FrameReport {
    pub fps: f64,
    pub ms_per_frame: f64,
    pub gpu_restir_ms: Option<f64>,
    pub gpu_trace_ms: Option<f64>,
    pub gpu_temporal_ms: Option<f64>,
    pub gpu_denoise_ms: Option<f64>,
    pub spp_this_frame: u32,
    pub spp_accumulated: u32,
    pub mrays_per_sec: f64,
    pub total_rays: u64,
    pub denoiser_enabled: bool,
    pub temporal_enabled: bool,
    pub restir_enabled: bool,
    pub integrator: Integrator,
    pub orbit_mode: bool,
    pub window_title: String,
}

struct ReadbackSlot {
    buf: wgpu::Buffer,
    in_flight: bool,
    ready: Arc<AtomicBool>,
    restir_pair: Option<usize>,
    trace_pair: Option<usize>,
    /// Samples traced in the frame this slot timed.
    trace_spp: u32,
    temporal_pair: Option<usize>,
    denoise_pair: Option<usize>,
    dt_secs: f64,
    generation: u64,
    /// Submission order of the snapshot in this slot (stats slots only).
    seq: u64,
}

impl ReadbackSlot {
    fn new(device: &wgpu::Device, label: &str, size: u64) -> Self {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buf,
            in_flight: false,
            ready: Arc::new(AtomicBool::new(false)),
            restir_pair: None,
            trace_pair: None,
            trace_spp: 1,
            temporal_pair: None,
            denoise_pair: None,
            dt_secs: 0.0,
            generation: 0,
            seq: 0,
        }
    }

    fn arm_map(&mut self) {
        self.ready.store(false, Ordering::Release);
        self.in_flight = true;
        let flag = self.ready.clone();
        self.buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            if res.is_ok() {
                flag.store(true, Ordering::Release);
            }
        });
    }
}

struct TimestampProfiler {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    slots: [ReadbackSlot; 2],
    period_ns: f64,
}

impl TimestampProfiler {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("viewer-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 8,
        });
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewer-ts-resolve"),
            size: 64,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = [
            ReadbackSlot::new(device, "viewer-ts-readback-0", 64),
            ReadbackSlot::new(device, "viewer-ts-readback-1", 64),
        ];
        Some(Self {
            query_set,
            resolve_buf,
            slots,
            period_ns: queue.get_timestamp_period() as f64,
        })
    }
}

pub struct ViewerApp {
    renderer: GpuRenderer,
    temporal: GpuTemporal,
    temporal_cfg: TemporalConfig,
    temporal_denoise_target: DenoiseTarget,
    denoiser: GpuDenoiser,
    denoise_target: DenoiseTarget,
    denoise_cfg: DenoiseConfig,
    display: DisplayPipeline,
    logic: ViewerLogic,
    scene_name: String,
    width: u32,
    height: u32,
    prev_camera: Camera,
    history_valid: bool,
    in_temporal_motion: bool,
    /// The denoiser's output holds the previous frame.
    denoised_last_frame: bool,
    timestamps: Option<TimestampProfiler>,
    stats_slots: [ReadbackSlot; 2],
    frame_index: usize,
    generation: u64,
    prev_total_rays: u64,
    last_total_rays: u64,
    ema_mrays: f64,
    last_gpu_restir_ms: Option<f64>,
    last_gpu_trace_ms: Option<f64>,
    last_trace_ms_per_sample: Option<f64>,
    last_gpu_temporal_ms: Option<f64>,
    last_gpu_denoise_ms: Option<f64>,
    /// Frames submitted to the GPU whose work has not completed yet (decremented by
    /// `Queue::on_submitted_work_done`). Used for backpressure so a slow GPU never
    /// accumulates an ever-growing queue of path-tracing work.
    frames_in_flight: Arc<AtomicU32>,
    /// When false, frames skip the path-tracing dispatches (display/denoise only).
    /// Used by the web diagnostics to isolate which GPU stage misbehaves.
    trace_enabled: bool,
    /// Wall time since the last ray-counter snapshot. A snapshot can't be taken every frame
    /// (its readback slot may still be in flight), so the ray delta between two snapshots
    /// spans several frames and must be divided by all of their time, not one frame's.
    stats_dt_pending_ms: f64,
    /// Sequence number of the last ray-counter snapshot (orders the readback slots).
    stats_seq: u64,
    /// Throughput window: rays and seconds accumulated since the last Mrays/s update. The
    /// copy of the counter is recorded when a frame is encoded but executes later, so single
    /// snapshot deltas are noisy (especially at low frame rates); a >= 0.5 s window is stable.
    win_rays: u64,
    win_secs: f64,
    /// True when the caller waits for the GPU every frame (headless/benchmark): then each
    /// snapshot is exact and no window is needed.
    sync_timing: bool,
    /// Render-to-target: stop tracing once this many samples per pixel are accumulated.
    target_spp: Option<u32>,
    /// Before/after comparison and the divider's position (0..1).
    split: Option<(Split, f64)>,
    /// Spheres moved since the last frame: use the shorter, clamped temporal history.
    scene_moved: bool,
    /// The scene's default fog box (fog is set later by optical depth).
    fog_bounds: (crate::vec3::Point, crate::vec3::Point),
    /// Click-to-focus: pixel whose primary-hit depth should become the focus distance.
    focus_pick: Option<(u32, u32)>,
    /// 16-byte readback of one pixel's (albedo_sum, depth_sum) accumulation entry.
    focus_slot: ReadbackSlot,
    /// Samples accumulated when the focus readback was encoded (to turn sums into means).
    focus_slot_spp: u32,
    /// Generation of the focus readback (a reset in between invalidates it).
    focus_slot_generation: u64,
    /// Pixel of the pending focus readback (for the ray-to-axial depth conversion).
    focus_slot_pixel: (u32, u32),
}

/// Largest user-selectable fixed samples (camera rays) per pixel per frame. Every sample is
/// its own short dispatch (and large frames are split into bands), so this only trades frame
/// rate for convergence speed; it cannot create one long GPU job.
pub const MAX_FIXED_SPP: u32 = 32;

/// Frames allowed in flight before the viewer stops submitting new path-tracing work.
pub const MAX_FRAMES_IN_FLIGHT: u32 = 2;

/// Luminance cap for bounced light while the denoiser is on (see `set_indirect_clamp`).
const INDIRECT_CLAMP: f32 = 6.0;

/// Stationary samples before temporal transition finishes and hands over to
/// direct unbiased progressive accumulation.
const TEMPORAL_TRANSITION_SPP: u32 = 16;

fn cameras_equal(a: &Camera, b: &Camera) -> bool {
    (a.origin - b.origin).length() < 1e-9
        && (a.at - b.at).length() < 1e-9
        && (a.vfov_deg - b.vfov_deg).abs() < 1e-9
        && (a.aspect - b.aspect).abs() < 1e-9
        && (a.aperture - b.aperture).abs() < 1e-9
}

/// What the two halves of a before/after comparison show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// Left: the plain image. Right: denoised.
    Denoiser,
    /// Left: at most this many bounces. Right: the normal limit.
    Bounces(u32),
}

fn split_column(x: f64, width: u32) -> u32 {
    (x.clamp(0.0, 1.0) * width as f64).round() as u32
}

impl ViewerApp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        target_format: wgpu::TextureFormat,
        scene: &Scene,
        initial_camera: &Camera,
        width: u32,
        height: u32,
        config: ViewerConfig,
    ) -> Result<Self, String> {
        let mut renderer = crate::gpu::for_interactive_view(|| {
            GpuRenderer::from_device(device, queue, adapter_name, scene, initial_camera, width, height)
        })?;
        renderer.set_depth(config.max_depth);
        renderer.set_integrator(config.integrator);
        renderer.set_restir(config.restir);
        // Per-frame sample cap: the adaptive maximum, or a larger fixed rays-per-pixel value.
        renderer.set_batch_size(
            config
                .max_spp_per_frame
                .max(config.fixed_spp.unwrap_or(1))
                .clamp(1, MAX_FIXED_SPP),
        );

        let denoiser = GpuDenoiser::new(renderer.device(), width, height);
        let denoise_target = denoiser.create_target(renderer.device(), renderer.accum_buffer());
        let mut temporal = GpuTemporal::new(renderer.device(), width, height, renderer.accum_buffer());
        temporal.attach_image(renderer.device(), renderer.accum_buffer(), denoiser.output_buffer());
        let temporal_denoise_target =
            denoiser.create_target(renderer.device(), temporal.temporal_accum_buffer());
        let display = DisplayPipeline::new(
            renderer.device(),
            target_format,
            renderer.accum_buffer(),
            denoiser.output_buffer(),
        );

        let timestamps = TimestampProfiler::new(renderer.device(), renderer.queue());
        let renderer_device_for_focus = &renderer.device().clone();
        let stats_slots = [
            ReadbackSlot::new(renderer.device(), "viewer-stats-0", 8),
            ReadbackSlot::new(renderer.device(), "viewer-stats-1", 8),
        ];

        let cam_ctrl = CameraController::from_camera(initial_camera);
        let pacer = FramePacer::new(config.fixed_spp, config.max_spp_per_frame);
        let mut logic = ViewerLogic::new(
            cam_ctrl,
            config.integrator,
            config.denoiser,
            config.exposure_ev,
            config.tonemap_mode,
            pacer,
        );
        logic.temporal_enabled = config.temporal;
        logic.restir_enabled = config.restir;

        Ok(Self {
            renderer,
            temporal,
            temporal_cfg: TemporalConfig::default(),
            temporal_denoise_target,
            denoiser,
            denoise_target,
            denoise_cfg: DenoiseConfig::default(),
            display,
            logic,
            scene_name: config.scene_name,
            width,
            height,
            prev_camera: *initial_camera,
            history_valid: false,
            in_temporal_motion: false,
            denoised_last_frame: false,
            timestamps,
            stats_slots,
            frame_index: 0,
            generation: 0,
            prev_total_rays: 0,
            last_total_rays: 0,
            ema_mrays: 0.0,
            frames_in_flight: Arc::new(AtomicU32::new(0)),
            trace_enabled: true,
            stats_dt_pending_ms: 0.0,
            stats_seq: 0,
            win_rays: 0,
            win_secs: 0.0,
            sync_timing: false,
            target_spp: None,
            split: None,
            scene_moved: false,
            fog_bounds: scene.default_fog_bounds(),
            focus_pick: None,
            focus_slot: ReadbackSlot::new(renderer_device_for_focus, "viewer-focus", 16),
            focus_slot_spp: 0,
            focus_slot_generation: 0,
            focus_slot_pixel: (0, 0),
            last_gpu_restir_ms: None,
            last_gpu_trace_ms: None,
            last_trace_ms_per_sample: None,
            last_gpu_temporal_ms: None,
            last_gpu_denoise_ms: None,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn adapter_name(&self) -> &str {
        self.renderer.adapter_name()
    }

    pub fn has_timestamp_queries(&self) -> bool {
        self.timestamps.is_some()
    }

    /// Number of submitted frames the GPU has not finished yet.
    pub fn gpu_frames_in_flight(&self) -> u32 {
        self.frames_in_flight.load(Ordering::Acquire)
    }

    /// True when the host should skip this frame (GPU still busy with earlier frames).
    pub fn gpu_busy(&self) -> bool {
        self.gpu_frames_in_flight() >= MAX_FRAMES_IN_FLIGHT
    }

    /// Camera pose and lens as `[pos.xyz, yaw, pitch, focus_distance, vfov, aperture, orbit]`.
    pub fn camera_state(&self) -> [f64; 9] {
        self.logic.camera.state()
    }

    /// Restore a camera state (e.g. from a shareable link). Restarts accumulation.
    pub fn set_camera_state(&mut self, state: &[f64]) -> bool {
        let ok = self.logic.camera.set_state(state);
        if ok {
            self.logic.needs_reset = true;
        }
        ok
    }

    /// Lens diameter in world units (0 = no depth of field). Restarts accumulation.
    pub fn set_aperture(&mut self, aperture: f64) {
        if self.logic.camera.set_aperture(aperture) {
            self.logic.needs_reset = true;
        }
    }

    /// Distance of the focal plane. Restarts accumulation.
    pub fn set_focus_distance(&mut self, distance: f64) {
        if self.logic.camera.set_focus_distance(distance) {
            self.logic.needs_reset = true;
        }
    }

    /// Focus on whatever is visible at pixel `(x, y)`: its primary-hit depth is read back
    /// from the accumulation buffer on a following frame and becomes the focus distance.
    pub fn request_focus_at(&mut self, x: u32, y: u32) {
        if x < self.width && y < self.height {
            self.focus_pick = Some((x, y));
        }
    }

    /// Fog by optical depth across the scene box (0 = off), anisotropy `g`, grey albedo.
    /// Restarts accumulation. ReSTIR is bypassed while fog is on.
    pub fn set_fog(&mut self, tau: f64, g: f64, albedo: f64) {
        let a = albedo.clamp(0.0, 1.0);
        let fog = Scene::fog_from_optical_depth(tau, crate::vec3::Color::new(a, a, a), g, self.fog_bounds);
        self.renderer.set_fog(fog);
        self.logic.needs_reset = true;
    }

    /// Render-to-target: stop tracing at `spp` accumulated samples per pixel (`None` = never).
    pub fn set_target_spp(&mut self, spp: Option<u32>) {
        self.target_spp = spp.filter(|&n| n > 0);
    }

    /// True when a render target is set and has been reached.
    pub fn target_reached(&self) -> bool {
        self.target_spp
            .is_some_and(|t| self.renderer.total_samples() >= t)
    }

    /// Fixed samples (camera rays) per pixel per frame, or `None` for adaptive pacing.
    /// Values are clamped to `1..=MAX_FIXED_SPP`. Accumulation continues (the image is the
    /// same estimator either way; this only changes how fast it converges per frame).
    pub fn set_fixed_spp(&mut self, spp: Option<u32>) {
        let spp = spp.map(|n| n.clamp(1, MAX_FIXED_SPP));
        self.logic.pacer.fixed_spp = spp;
        let batch = self.logic.pacer.max_spp_per_frame.max(spp.unwrap_or(1));
        self.renderer.set_batch_size(batch);
    }

    /// Current fixed samples per frame (`None` = adaptive).
    pub fn fixed_spp(&self) -> Option<u32> {
        self.logic.pacer.fixed_spp
    }

    /// GPU time of one sample per pixel. Timings arrive a frame or two late, so this divides
    /// by the sample count of the frame that was timed.
    pub fn trace_ms_per_sample(&self) -> Option<f64> {
        self.last_trace_ms_per_sample
    }

    /// Frame time to aim for when choosing samples per frame (the display's refresh interval).
    pub fn set_target_frame_ms(&mut self, ms: f64) {
        self.logic.pacer.target_frame_ms = ms.clamp(4.0, 50.0);
    }

    /// Cap the adaptive samples-per-frame (e.g. lower on the web or in safe mode).
    pub fn set_max_spp_per_frame(&mut self, max_spp: u32) {
        let max_spp = max_spp.max(1);
        self.logic.pacer.max_spp_per_frame = max_spp;
        if let Some(fixed) = self.logic.pacer.fixed_spp {
            self.logic.pacer.fixed_spp = Some(fixed.min(max_spp));
        }
    }

    /// Show a before/after comparison with the divider at `x` (0..1), or none.
    pub fn set_split(&mut self, split: Option<(Split, f64)>) {
        let restart = matches!(split, Some((Split::Bounces(_), _))) || matches!(self.split, Some((Split::Bounces(_), _)));
        if restart && split != self.split {
            self.logic.needs_reset = true;
        }
        self.split = split;
        match split {
            Some((Split::Bounces(depth), x)) => self.renderer.set_depth_split(split_column(x, self.width), depth),
            _ => self.renderer.set_depth_split(0, 1),
        }
    }

    /// Upload moved spheres. `motion[i]` is sphere i's previous minus its current centre.
    /// Restarts accumulation; the temporal denoiser keeps history along the motion.
    pub fn move_spheres(&mut self, scene: &Scene, motion: &[crate::vec3::Vec3]) {
        self.renderer.update_spheres(scene);
        let m: Vec<[f32; 4]> = motion.iter().map(|v| [v.x as f32, v.y as f32, v.z as f32, 0.0]).collect();
        self.temporal.set_sphere_motion(&self.renderer.queue().clone(), &m);
        self.scene_moved = true;
        self.logic.needs_reset = true;
    }

    /// Upload moved meshes: index, pose now and pose at the last frame. Like `move_spheres`.
    pub fn move_props(&mut self, scene: &Scene, moved: &[(usize, crate::rigid::Pose, crate::rigid::Pose)]) {
        let indices: Vec<usize> = moved.iter().map(|m| m.0).collect();
        self.renderer.update_props(scene, &indices);
        let motion: Vec<_> =
            moved.iter().filter_map(|&(i, now, before)| Some((self.renderer.prop_materials(i)?, now, before))).collect();
        self.temporal.set_prop_motion(&self.renderer.queue().clone(), &motion);
        self.scene_moved = true;
        self.logic.needs_reset = true;
    }

    /// Upload a scene in which any spheres and props are elsewhere, without a trace of before.
    pub fn replace_things(&mut self, scene: &Scene) {
        self.renderer.update_props(scene, &(0..scene.props.len()).collect::<Vec<_>>());
        self.apply_scene_edit(scene, None);
    }

    /// Upload a scene with added spheres (and possibly lights) without dropping history.
    pub fn add_sphere(&mut self, scene: &Scene) {
        self.renderer.update_lights(scene);
        self.renderer.update_spheres(scene);
        self.logic.needs_reset = true;
    }

    /// Upload edited materials, lights and spheres. Old history shows the old materials, so
    /// it is dropped.
    pub fn apply_scene_edit(&mut self, scene: &Scene, triangle_material: Option<(usize, crate::bsdf::Material)>) {
        if let Some((tri, m)) = triangle_material {
            self.renderer.set_triangle_material(tri, m);
        }
        self.renderer.update_lights(scene);
        self.renderer.update_spheres(scene);
        self.logic.needs_reset = true;
        self.logic.hard_reset = true;
    }

    /// Replace the environment's contents (same size). Restarts accumulation.
    pub fn update_env(&mut self, env: &crate::hdr::EnvMap, intensity: f64) -> bool {
        let ok = self.renderer.update_env(env, intensity);
        self.scene_moved |= ok;
        self.logic.needs_reset |= ok;
        ok
    }

    #[cfg(test)]
    pub fn renderer_mut_for_test(&mut self) -> &mut GpuRenderer {
        &mut self.renderer
    }

    pub fn renderer(&self) -> &GpuRenderer {
        &self.renderer
    }

    pub fn denoiser(&self) -> &GpuDenoiser {
        &self.denoiser
    }

    pub fn denoiser_enabled(&self) -> bool {
        self.logic.denoiser_enabled
    }

    pub fn set_denoiser(&mut self, enabled: bool) {
        // The denoised view caps rare bright paths, the plain one is unbiased: start over.
        self.logic.needs_reset |= enabled != self.logic.denoiser_enabled;
        self.logic.denoiser_enabled = enabled;
        if !enabled {
            self.history_valid = false;
            self.in_temporal_motion = false;
        }
    }

    pub fn temporal_enabled(&self) -> bool {
        self.logic.temporal_enabled
    }

    pub fn set_temporal(&mut self, enabled: bool) {
        self.logic.temporal_enabled = enabled;
        if !enabled {
            self.history_valid = false;
            self.in_temporal_motion = false;
        }
    }

    pub fn restir_enabled(&self) -> bool {
        self.logic.restir_enabled
    }

    pub fn set_restir(&mut self, enabled: bool) {
        if self.logic.restir_enabled != enabled {
            self.logic.restir_enabled = enabled;
            self.logic.needs_reset = true;
            self.logic.hard_reset = true;
        }
    }

    #[allow(dead_code)]
    pub fn temporal_config_mut(&mut self) -> &mut TemporalConfig {
        &mut self.temporal_cfg
    }

    #[allow(dead_code)]
    pub fn temporal(&self) -> &GpuTemporal {
        &self.temporal
    }

    pub fn exposure_ev(&self) -> f32 {
        self.logic.exposure_ev
    }

    pub fn set_exposure_ev(&mut self, ev: f32) {
        self.logic.exposure_ev = ev.clamp(-10.0, 10.0);
    }

    pub fn integrator(&self) -> Integrator {
        self.logic.integrator
    }

    pub fn set_integrator(&mut self, integrator: Integrator) {
        self.logic.apply_action(ViewerAction::SetIntegrator(integrator));
    }

    /// Enable/disable the path-tracing dispatches (diagnostics).
    pub fn set_trace_enabled(&mut self, enabled: bool) {
        self.trace_enabled = enabled;
    }

    /// Change the maximum path depth; restarts accumulation.
    pub fn set_max_depth(&mut self, max_depth: u32) {
        self.renderer.set_depth(max_depth.max(1));
        self.logic.needs_reset = true;
        self.logic.hard_reset = true;
    }

    pub fn orbit_mode(&self) -> bool {
        self.logic.camera.orbit_mode
    }

    pub fn camera(&self) -> Camera {
        self.logic.camera.to_camera()
    }

    pub fn camera_mut(&mut self) -> &mut CameraController {
        &mut self.logic.camera
    }

    pub fn mark_reset(&mut self) {
        self.logic.needs_reset = true;
    }

    pub fn take_screenshot_request(&mut self) -> bool {
        let req = self.logic.pending_screenshot;
        self.logic.pending_screenshot = false;
        req
    }

    pub fn handle_key(&mut self, key: Key, pressed: bool) {
        if let Some(action) = self.logic.input.on_key(key, pressed) {
            self.logic.apply_action(action);
        }
    }

    pub fn handle_mouse_button(&mut self, button: MouseButton, pressed: bool) {
        self.logic.input.on_mouse_button(button, pressed);
    }

    pub fn handle_cursor_moved(&mut self, x: f64, y: f64) {
        if let Some(action) = self.logic.input.on_cursor_moved(x, y) {
            self.logic.apply_action(action);
        }
    }

    pub fn handle_scroll(&mut self, delta_lines: f64) {
        if let Some(action) = self.logic.input.on_scroll(delta_lines) {
            self.logic.apply_action(action);
        }
    }

    pub fn apply_action(&mut self, action: ViewerAction) {
        self.logic.apply_action(action);
    }

    pub fn step_inputs(&mut self, dt_secs: f64) {
        self.logic.step_movement(dt_secs);
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if (width, height) == (self.width, self.height) {
            return;
        }
        // The same view at another resolution: keep the picture and sharpen it from there.
        let (old_w, old_h) = (self.width, self.height);
        let same_shape = (old_w as f64 * height as f64 / (old_h as f64 * width as f64) - 1.0).abs() < 0.01;
        let samples = self.renderer.total_samples();
        let keep = same_shape
            && samples > 0
            && self.denoised_last_frame
            && self.logic.temporal_enabled
            && !self.logic.hard_reset;
        let old_accum = self.renderer.accum_buffer().clone();
        let old_image = self.denoiser.output_buffer().clone();

        self.width = width;
        self.height = height;
        let moved = !cameras_equal(&self.logic.camera.to_camera(), &self.prev_camera);
        self.logic.camera.set_aspect(width as f64 / height as f64);
        if !moved {
            self.prev_camera = self.logic.camera.to_camera();
        }
        self.renderer.resize(width, height);
        self.set_split(self.split);
        self.denoiser = self.denoiser.resized(self.renderer.device(), width, height);
        self.denoise_target = self
            .denoiser
            .create_target(self.renderer.device(), self.renderer.accum_buffer());
        self.temporal = self.temporal.resized(
            self.renderer.device(),
            width,
            height,
            self.renderer.accum_buffer(),
        );
        self.temporal.attach_image(
            self.renderer.device(),
            self.renderer.accum_buffer(),
            self.denoiser.output_buffer(),
        );
        self.temporal_denoise_target = self
            .denoiser
            .create_target(self.renderer.device(), self.temporal.temporal_accum_buffer());
        self.display.rebind(
            self.renderer.device(),
            self.renderer.accum_buffer(),
            self.denoiser.output_buffer(),
        );
        if keep {
            let (device, queue) = (self.renderer.device().clone(), self.renderer.queue().clone());
            let old_size = (old_w, old_h);
            let (cam, cfg) = (&self.prev_camera, &self.temporal_cfg);
            self.temporal.carry_over(&device, &queue, old_size, &old_accum, &old_image, samples, cam, cfg);
        }
        self.history_valid = keep;
        self.in_temporal_motion = keep;
        self.logic.needs_reset = true;
        self.logic.hard_reset = !keep;
    }

    fn harvest_ready_readbacks(&mut self) {
        let _ = self.renderer.device().poll(wgpu::PollType::Poll);

        if self.focus_slot.in_flight && self.focus_slot.ready.load(Ordering::Acquire) {
            self.focus_slot.in_flight = false;
            self.focus_slot.ready.store(false, Ordering::Release);
            if let Ok(view) = self.focus_slot.buf.slice(..).get_mapped_range() {
                let words: &[f32] = bytemuck::cast_slice(&view);
                let depth_sum = words[3] as f64;
                drop(view);
                self.focus_slot.buf.unmap();
                let spp = self.focus_slot_spp.max(1) as f64;
                let ray_depth = depth_sum / spp;
                // depth 0 = sky / nothing hit: keep the current focus.
                if self.focus_slot_generation == self.generation && ray_depth > 1e-6 {
                    let (px, py) = self.focus_slot_pixel;
                    let depth = self.logic.camera.ray_distance_to_focus_depth(
                        ray_depth,
                        px,
                        py,
                        self.width,
                        self.height,
                    );
                    self.set_focus_distance(depth);
                }
            }
        }

        if let Some(ref mut ts) = self.timestamps {
            for slot in &mut ts.slots {
                if slot.in_flight && slot.ready.load(Ordering::Acquire) {
                    slot.in_flight = false;
                    slot.ready.store(false, Ordering::Release);
                    // The mapping can fail even after `map_async` reported success if the
                    // device is lost in between (e.g. a driver reset). Never panic here:
                    // on wasm a panic aborts the whole module before the page can react.
                    let Ok(view) = slot.buf.slice(..).get_mapped_range() else {
                        continue;
                    };
                    {
                        let words: &[u64] = bytemuck::cast_slice(&view);
                        if let Some(p) = slot.restir_pair {
                            if words[p + 1] >= words[p] {
                                let ns = (words[p + 1] - words[p]) as f64 * ts.period_ns;
                                self.last_gpu_restir_ms = Some(ns * 1e-6);
                            }
                        } else {
                            self.last_gpu_restir_ms = None;
                        }
                        if let Some(p) = slot.trace_pair {
                            if words[p + 1] >= words[p] {
                                let ns = (words[p + 1] - words[p]) as f64 * ts.period_ns;
                                self.last_gpu_trace_ms = Some(ns * 1e-6);
                                self.last_trace_ms_per_sample = Some(ns * 1e-6 / slot.trace_spp.max(1) as f64);
                            }
                        } else {
                            self.last_gpu_trace_ms = None;
                        }
                        if let Some(p) = slot.temporal_pair {
                            if words[p + 1] >= words[p] {
                                let ns = (words[p + 1] - words[p]) as f64 * ts.period_ns;
                                self.last_gpu_temporal_ms = Some(ns * 1e-6);
                            }
                        } else {
                            self.last_gpu_temporal_ms = None;
                        }
                        if let Some(p) = slot.denoise_pair {
                            if words[p + 1] >= words[p] {
                                let ns = (words[p + 1] - words[p]) as f64 * ts.period_ns;
                                self.last_gpu_denoise_ms = Some(ns * 1e-6);
                            }
                        } else {
                            self.last_gpu_denoise_ms = None;
                        }
                    }
                    drop(view);
                    slot.buf.unmap();
                }
            }
        }

        // Process ray-counter snapshots oldest first. When frames are slow, both slots can
        // complete within one poll; taking the newer one first would divide two frames of
        // rays by one frame's time (and then drop the older one), inflating Mrays/s.
        let mut ready: Vec<usize> = (0..self.stats_slots.len())
            .filter(|&i| {
                let s = &self.stats_slots[i];
                s.in_flight && s.ready.load(Ordering::Acquire)
            })
            .collect();
        ready.sort_by_key(|&i| self.stats_slots[i].seq);
        for i in ready {
            let (total, slot_gen, slot_dt) = {
                let slot = &mut self.stats_slots[i];
                slot.in_flight = false;
                slot.ready.store(false, Ordering::Release);
                let Ok(view) = slot.buf.slice(..).get_mapped_range() else {
                    continue; // device lost between map_async and now; skip stats
                };
                let total = {
                    let words: &[u32] = bytemuck::cast_slice(&view);
                    ((words[1] as u64) << 32) | (words[0] as u64)
                };
                drop(view);
                slot.buf.unmap();
                (total, slot.generation, slot.dt_secs)
            };
            {
                if slot_gen == self.generation {
                    if total >= self.prev_total_rays && slot_dt > 1e-5 {
                        self.win_rays += total - self.prev_total_rays;
                        self.win_secs += slot_dt;
                        // Synchronous timing: every snapshot is exact (per-frame smoothing).
                        // Asynchronous: >= 0.5 s windows only (a first-frame stall would
                        // otherwise publish a wildly inflated first estimate).
                        let (min_window, keep) = if self.sync_timing { (0.0, 0.75) } else { (0.5, 0.5) };
                        if self.win_secs >= min_window {
                            let window_mrays = self.win_rays as f64 / (self.win_secs * 1e6);
                            self.ema_mrays = if self.ema_mrays > 0.0 {
                                self.ema_mrays * keep + window_mrays * (1.0 - keep)
                            } else {
                                window_mrays
                            };
                            self.win_rays = 0;
                            self.win_secs = 0.0;
                        }
                    }
                    self.prev_total_rays = total;
                    self.last_total_rays = total;
                }
            }
        }
    }

    pub fn render_frame(
        &mut self,
        target_view: &wgpu::TextureView,
        frame_dt_ms: f64,
        wait_for_gpu: bool,
    ) -> FrameReport {
        self.sync_timing = wait_for_gpu && cfg!(not(target_arch = "wasm32"));
        self.harvest_ready_readbacks();

        let slot_idx = self.frame_index % 2;
        let curr_cam = self.logic.camera.to_camera();
        let cam_changed = !cameras_equal(&curr_cam, &self.prev_camera);
        let hard_reset = self.logic.hard_reset;
        let just_reset = self.logic.needs_reset || cam_changed;
        let denoiser_on = self.logic.denoiser_enabled;
        let temporal_active = denoiser_on && self.logic.temporal_enabled;

        if !temporal_active {
            self.history_valid = false;
            self.in_temporal_motion = false;
        }

        // Moving objects: shadows and reflections of them change too, which motion vectors
        // can't follow, so history is kept short (they lag by a few frames). Clamping it to
        // the current neighbourhood instead lets the 1-sample noise back in.
        let scene_moved = std::mem::take(&mut self.scene_moved);
        let temporal_cfg = if scene_moved {
            TemporalConfig { alpha_min: 0.16, max_history_len: 8.0, ..self.temporal_cfg }
        } else {
            let queue = self.renderer.queue().clone();
            self.temporal.set_sphere_motion(&queue, &[]);
            self.temporal.set_prop_motion(&queue, &[]);
            self.temporal_cfg
        };

        let mut encoder =
            self.renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("viewer-frame-encoder"),
                });

        let prev_samples = self.renderer.total_samples();
        if hard_reset {
            self.history_valid = false;
            self.in_temporal_motion = false;
            self.temporal.encode_clear(&mut encoder);
            self.renderer.encode_clear_light_cache(&mut encoder);
            self.renderer.set_restir(self.logic.restir_enabled);
            self.renderer.set_camera(&curr_cam);
            self.renderer.set_integrator(self.logic.integrator);
            self.renderer.reset_restir_history();
            self.renderer.encode_reset(&mut encoder);
            self.generation += 1;
            self.stats_dt_pending_ms = 0.0;
            self.prev_total_rays = 0;
            self.win_rays = 0;
            self.win_secs = 0.0;
            self.last_total_rays = 0;
        } else if just_reset {
            if temporal_active && (self.history_valid || prev_samples > 0) {
                if !self.in_temporal_motion && self.denoised_last_frame {
                    self.temporal.encode_taa_seed(&mut encoder);
                }
                if !self.history_valid || (!self.in_temporal_motion && prev_samples >= 8) {
                    self.temporal.encode_seed(
                        &mut encoder,
                        self.renderer.queue(),
                        &self.prev_camera,
                        prev_samples,
                        &self.temporal_cfg,
                    );
                    self.history_valid = true;
                }
                self.in_temporal_motion = true;
            } else {
                self.history_valid = false;
                self.in_temporal_motion = false;
            }
            self.renderer.set_restir(self.logic.restir_enabled);
            self.renderer.set_prev_camera(&self.prev_camera);
            self.renderer.set_camera(&curr_cam);
            self.renderer.set_integrator(self.logic.integrator);
            self.renderer.encode_reset(&mut encoder);
            self.generation += 1;
            self.stats_dt_pending_ms = 0.0;
            self.prev_total_rays = 0;
            self.win_rays = 0;
            self.win_secs = 0.0;
            self.last_total_rays = 0;
        }
        if hard_reset || just_reset {
            // In motion, repeating the same random numbers every frame would leave the same
            // noise in place no matter how many frames the history averages.
            let seed = if scene_moved || self.in_temporal_motion { (self.generation as u32).wrapping_mul(4096) } else { 0 };
            self.renderer.set_frame_seed(seed);
            self.renderer.set_indirect_clamp(denoiser_on.then_some(INDIRECT_CLAMP));
            // Only in motion: at rest the picture should converge to the truth.
            let cached = temporal_active && self.in_temporal_motion;
            self.renderer.set_light_cache(cached.then_some(if scene_moved { LightCacheUse::CHANGING } else { LightCacheUse::STEADY }));
        } else {
            self.renderer.set_light_cache(None);
        }
        self.logic.needs_reset = false;
        self.logic.hard_reset = false;

        let requested_spp = self.logic.pacer.next_spp(just_reset);
        let planned_spp = if self.trace_enabled {
            requested_spp
                .clamp(1, self.renderer.max_batch_size().max(1))
                .min(64)
        } else {
            0
        };
        let expected_acc_spp = self.renderer.total_samples() + planned_spp;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum TemporalAction {
            None,
            Reproject,
            Transition,
        }
        let temporal_action = if !temporal_active || hard_reset {
            TemporalAction::None
        } else if just_reset {
            if self.in_temporal_motion {
                TemporalAction::Reproject
            } else {
                TemporalAction::None
            }
        } else if self.in_temporal_motion && expected_acc_spp < TEMPORAL_TRANSITION_SPP {
            TemporalAction::Transition
        } else {
            self.in_temporal_motion = false;
            TemporalAction::None
        };

        let ts_can_write = self
            .timestamps
            .as_ref()
            .is_some_and(|ts| !ts.slots[slot_idx].in_flight);
        let mut next_q = 0u32;
        let remaining = self
            .target_spp
            .map(|t| t.saturating_sub(self.renderer.total_samples()))
            .unwrap_or(u32::MAX);
        let requested_spp = requested_spp.min(remaining);
        let effective_spp = if self.trace_enabled && requested_spp > 0 {
            requested_spp
                .clamp(1, self.renderer.max_batch_size().max(1))
                .min(64)
        } else {
            0
        };
        let restir_pair = (ts_can_write
            && self.trace_enabled
            && requested_spp > 0
            && self.renderer.restir_active()
            && effective_spp == 1)
            .then(|| {
                let p = next_q as usize;
                next_q += 2;
                p
            });
        let trace_pair = (ts_can_write && self.trace_enabled && requested_spp > 0).then(|| {
            let p = next_q as usize;
            next_q += 2;
            p
        });
        let temporal_pair = (ts_can_write && temporal_action != TemporalAction::None).then(|| {
            let p = next_q as usize;
            next_q += 2;
            p
        });
        let denoise_pair = (ts_can_write && denoiser_on).then(|| {
            let p = next_q as usize;
            next_q += 2;
            p
        });

        let ts_restir_writes = self.timestamps.as_ref().zip(restir_pair).map(|(ts, p)| {
            wgpu::ComputePassTimestampWrites {
                query_set: &ts.query_set,
                beginning_of_pass_write_index: Some(p as u32),
                end_of_pass_write_index: Some((p + 1) as u32),
            }
        });
        let ts_trace_writes = self.timestamps.as_ref().zip(trace_pair).map(|(ts, p)| {
            wgpu::ComputePassTimestampWrites {
                query_set: &ts.query_set,
                beginning_of_pass_write_index: Some(p as u32),
                end_of_pass_write_index: Some((p + 1) as u32),
            }
        });
        let spp_this_frame = if self.trace_enabled && requested_spp > 0 {
            self.renderer.encode_samples_ex(
                &mut encoder,
                requested_spp,
                ts_restir_writes,
                ts_trace_writes,
            )
        } else {
            0
        };

        let ts_temporal_writes = self.timestamps.as_ref().zip(temporal_pair).map(|(ts, p)| {
            wgpu::ComputePassTimestampWrites {
                query_set: &ts.query_set,
                beginning_of_pass_write_index: Some(p as u32),
                end_of_pass_write_index: Some((p + 1) as u32),
            }
        });
        let temporal_ran = match temporal_action {
            TemporalAction::Reproject => {
                self.temporal.encode_reproject(
                    &mut encoder,
                    self.renderer.queue(),
                    &curr_cam,
                    &self.prev_camera,
                    self.renderer.total_samples(),
                    &temporal_cfg,
                    ts_temporal_writes,
                );
                self.history_valid = true;
                true
            }
            TemporalAction::Transition => {
                let acc = self.renderer.total_samples();
                let t = ((acc.saturating_sub(1)) as f32 / (TEMPORAL_TRANSITION_SPP - 1) as f32)
                    .clamp(0.0, 1.0);
                self.temporal.encode_transition(
                    &mut encoder,
                    self.renderer.queue(),
                    &curr_cam,
                    acc,
                    t,
                    &self.temporal_cfg,
                    ts_temporal_writes,
                );
                true
            }
            TemporalAction::None => false,
        };

        if denoiser_on {
            let ts_denoise_writes = self.timestamps.as_ref().zip(denoise_pair).map(|(ts, p)| {
                wgpu::ComputePassTimestampWrites {
                    query_set: &ts.query_set,
                    beginning_of_pass_write_index: Some(p as u32),
                    end_of_pass_write_index: Some((p + 1) as u32),
                }
            });
            if temporal_ran {
                self.denoiser.encode_with_timestamps(
                    &mut encoder,
                    self.renderer.queue(),
                    &self.temporal_denoise_target,
                    1,
                    &self.denoise_cfg.viewer(1),
                    true,
                    ts_denoise_writes,
                );
            } else {
                self.denoiser.encode_with_timestamps(
                    &mut encoder,
                    self.renderer.queue(),
                    &self.denoise_target,
                    self.renderer.total_samples(),
                    &self.denoise_cfg.viewer(self.renderer.total_samples()),
                    false,
                    ts_denoise_writes,
                );
            }
            if temporal_ran {
                self.temporal.encode_taa(&mut encoder, self.renderer.queue());
            }
        }
        self.denoised_last_frame = denoiser_on;

        self.display.encode(
            &mut encoder,
            self.renderer.queue(),
            target_view,
            self.width,
            self.height,
            self.renderer.total_samples(),
            denoiser_on,
            self.logic.exposure_ev,
            self.logic.tonemap_mode,
            match self.split {
                Some((Split::Denoiser, x)) => split_column(x, self.width),
                _ => 0,
            },
        );

        let mut copy_ts = false;
        if let Some(ref mut ts) = self.timestamps {
            if ts_can_write && next_q > 0 {
                encoder.resolve_query_set(&ts.query_set, 0..next_q, &ts.resolve_buf, 0);
                encoder.copy_buffer_to_buffer(
                    &ts.resolve_buf,
                    0,
                    &ts.slots[slot_idx].buf,
                    0,
                    (next_q as u64) * 8,
                );
                ts.slots[slot_idx].restir_pair = restir_pair;
                ts.slots[slot_idx].trace_pair = trace_pair;
                ts.slots[slot_idx].trace_spp = spp_this_frame;
                ts.slots[slot_idx].temporal_pair = temporal_pair;
                ts.slots[slot_idx].denoise_pair = denoise_pair;
                copy_ts = true;
            }
        }
        self.prev_camera = curr_cam;

        let mut copy_stats = false;
        self.stats_dt_pending_ms += frame_dt_ms.max(0.0);
        if !self.stats_slots[slot_idx].in_flight {
            encoder.copy_buffer_to_buffer(
                self.renderer.stats_buffer(),
                0,
                &self.stats_slots[slot_idx].buf,
                0,
                8,
            );
            self.stats_slots[slot_idx].dt_secs = (self.stats_dt_pending_ms * 1e-3).max(1e-5);
            self.stats_dt_pending_ms = 0.0;
            self.stats_seq += 1;
            self.stats_slots[slot_idx].seq = self.stats_seq;
            self.stats_slots[slot_idx].generation = self.generation;
            copy_stats = true;
        }

        // Click-to-focus: copy the picked pixel's (albedo_sum, depth_sum) entry once it has
        // at least one sample. Layout: 3 vec4<f32> per pixel; entry 1 holds depth_sum in .w.
        let mut copy_focus = false;
        if let Some((fx, fy)) = self.focus_pick {
            let spp = self.renderer.total_samples();
            if spp > 0 && !self.focus_slot.in_flight {
                let pixel = fy as u64 * self.width as u64 + fx as u64;
                encoder.copy_buffer_to_buffer(
                    self.renderer.accum_buffer(),
                    (pixel * 3 + 1) * 16,
                    &self.focus_slot.buf,
                    0,
                    16,
                );
                self.focus_slot_spp = spp;
                self.focus_slot_generation = self.generation;
                self.focus_slot_pixel = (fx, fy);
                self.focus_pick = None;
                copy_focus = true;
            }
        }

        let gpu_backlog = self.gpu_frames_in_flight() >= MAX_FRAMES_IN_FLIGHT;
        self.renderer.queue().submit(Some(encoder.finish()));
        if copy_focus {
            self.focus_slot.arm_map();
        }
        self.frames_in_flight.fetch_add(1, Ordering::AcqRel);
        let in_flight = Arc::clone(&self.frames_in_flight);
        self.renderer.queue().on_submitted_work_done(move || {
            // Each submit increments exactly once and gets exactly one callback,
            // so this can never underflow.
            in_flight.fetch_sub(1, Ordering::AcqRel);
        });

        if copy_ts {
            if let Some(ref mut ts) = self.timestamps {
                ts.slots[slot_idx].arm_map();
            }
        }
        if copy_stats {
            self.stats_slots[slot_idx].arm_map();
        }

        #[cfg(not(target_arch = "wasm32"))]
        if wait_for_gpu {
            let _ = self.renderer.device().poll(wgpu::PollType::wait_indefinitely());
            self.harvest_ready_readbacks();
        }
        #[cfg(target_arch = "wasm32")]
        let _ = wait_for_gpu;

        let combined_trace_ms = match (self.last_gpu_trace_ms, self.last_gpu_restir_ms) {
            (Some(t), Some(r)) => Some(t + r),
            (t, _) => t,
        };
        let denoise_plus_temp = match (self.last_gpu_denoise_ms, self.last_gpu_temporal_ms) {
            (Some(d), Some(t)) => Some(d + t),
            (d, _) => d,
        };
        self.logic.pacer.record_frame(
            spp_this_frame,
            frame_dt_ms,
            combined_trace_ms,
            denoise_plus_temp,
            denoiser_on,
            wait_for_gpu && cfg!(not(target_arch = "wasm32")),
            gpu_backlog,
        );
        self.frame_index += 1;

        let fps = self.logic.pacer.smoothed_fps();
        let ms = self.logic.pacer.smoothed_frame_ms();
        let spp_acc = self.renderer.total_samples();
        let int_str = match self.logic.integrator {
            Integrator::Naive => "naive",
            Integrator::Nee => "nee",
            Integrator::Mis => "mis",
        };
        let mode_str = if self.logic.camera.orbit_mode {
            "orbit"
        } else {
            "fly"
        };
        let den_str = if denoiser_on {
            if self.logic.temporal_enabled { "ON+T" } else { "ON" }
        } else {
            "OFF"
        };
        let restir_str = if self.logic.restir_enabled {
            " | ReSTIR"
        } else {
            ""
        };
        let window_title = format!(
            "raytracer-rs | {} | {:.1} fps ({:.2} ms/frame) | {} spp | {:.1} Mrays/s | Denoise: {} | {} | {}{}",
            self.scene_name, fps, ms, spp_acc, self.ema_mrays, den_str, int_str, mode_str, restir_str
        );

        FrameReport {
            fps,
            ms_per_frame: ms,
            gpu_restir_ms: self.last_gpu_restir_ms,
            gpu_trace_ms: self.last_gpu_trace_ms,
            gpu_temporal_ms: self.last_gpu_temporal_ms,
            gpu_denoise_ms: self.last_gpu_denoise_ms,
            spp_this_frame,
            spp_accumulated: spp_acc,
            mrays_per_sec: self.ema_mrays,
            total_rays: self.last_total_rays,
            denoiser_enabled: denoiser_on,
            temporal_enabled: self.logic.temporal_enabled,
            restir_enabled: self.logic.restir_enabled,
            integrator: self.logic.integrator,
            orbit_mode: self.logic.camera.orbit_mode,
            window_title,
        }
    }
}
