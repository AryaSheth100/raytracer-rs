//! Platform-independent interactive viewer application (`ViewerApp`).
//!
//! Contains zero OS/filesystem/windowing/blocking-poll dependencies in its shared
//! path so both native (`winit` / headless) and WebGPU (`wasm32`) can reuse it.

use crate::denoise::DenoiseConfig;
use crate::gpu::{DenoiseTarget, GpuDenoiser, GpuRenderer};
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
    pub gpu_trace_ms: Option<f64>,
    pub gpu_denoise_ms: Option<f64>,
    pub spp_this_frame: u32,
    pub spp_accumulated: u32,
    pub mrays_per_sec: f64,
    pub total_rays: u64,
    pub denoiser_enabled: bool,
    pub integrator: Integrator,
    pub orbit_mode: bool,
    pub window_title: String,
}

struct ReadbackSlot {
    buf: wgpu::Buffer,
    in_flight: bool,
    ready: Arc<AtomicBool>,
    has_denoise: bool,
    dt_secs: f64,
    generation: u64,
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
            has_denoise: false,
            dt_secs: 0.0,
            generation: 0,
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
            count: 4,
        });
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewer-ts-resolve"),
            size: 32,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = [
            ReadbackSlot::new(device, "viewer-ts-readback-0", 32),
            ReadbackSlot::new(device, "viewer-ts-readback-1", 32),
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
    denoiser: GpuDenoiser,
    denoise_target: DenoiseTarget,
    denoise_cfg: DenoiseConfig,
    display: DisplayPipeline,
    logic: ViewerLogic,
    scene_name: String,
    width: u32,
    height: u32,
    timestamps: Option<TimestampProfiler>,
    stats_slots: [ReadbackSlot; 2],
    frame_index: usize,
    generation: u64,
    prev_total_rays: u64,
    last_total_rays: u64,
    ema_mrays: f64,
    last_gpu_trace_ms: Option<f64>,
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
    /// Render-to-target: stop tracing once this many samples per pixel are accumulated.
    target_spp: Option<u32>,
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
        let mut renderer =
            GpuRenderer::from_device(device, queue, adapter_name, scene, initial_camera, width, height)?;
        renderer.set_depth(config.max_depth);
        renderer.set_integrator(config.integrator);
        // Per-frame sample cap: the adaptive maximum, or a larger fixed rays-per-pixel value.
        renderer.set_batch_size(
            config
                .max_spp_per_frame
                .max(config.fixed_spp.unwrap_or(1))
                .clamp(1, MAX_FIXED_SPP),
        );

        let denoiser = GpuDenoiser::new(renderer.device(), width, height);
        let denoise_target = denoiser.create_target(renderer.device(), renderer.accum_buffer());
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
        let logic = ViewerLogic::new(
            cam_ctrl,
            config.integrator,
            config.denoiser,
            config.exposure_ev,
            config.tonemap_mode,
            pacer,
        );

        Ok(Self {
            renderer,
            denoiser,
            denoise_target,
            denoise_cfg: DenoiseConfig::default(),
            display,
            logic,
            scene_name: config.scene_name,
            width,
            height,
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
            target_spp: None,
            focus_pick: None,
            focus_slot: ReadbackSlot::new(renderer_device_for_focus, "viewer-focus", 16),
            focus_slot_spp: 0,
            focus_slot_generation: 0,
            focus_slot_pixel: (0, 0),
            last_gpu_trace_ms: None,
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

    /// Cap the adaptive samples-per-frame (e.g. lower on the web or in safe mode).
    pub fn set_max_spp_per_frame(&mut self, max_spp: u32) {
        let max_spp = max_spp.max(1);
        self.logic.pacer.max_spp_per_frame = max_spp;
        if let Some(fixed) = self.logic.pacer.fixed_spp {
            self.logic.pacer.fixed_spp = Some(fixed.min(max_spp));
        }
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
        self.logic.denoiser_enabled = enabled;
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
        self.width = width;
        self.height = height;
        self.logic.camera.set_aspect(width as f64 / height as f64);
        self.renderer.resize(width, height);
        self.denoiser = GpuDenoiser::new(self.renderer.device(), width, height);
        self.denoise_target = self
            .denoiser
            .create_target(self.renderer.device(), self.renderer.accum_buffer());
        self.display.rebind(
            self.renderer.device(),
            self.renderer.accum_buffer(),
            self.denoiser.output_buffer(),
        );
        self.logic.needs_reset = true;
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
                        if words[1] >= words[0] {
                            let ns = (words[1] - words[0]) as f64 * ts.period_ns;
                            self.last_gpu_trace_ms = Some(ns * 1e-6);
                        }
                        if slot.has_denoise && words[3] >= words[2] {
                            let ns = (words[3] - words[2]) as f64 * ts.period_ns;
                            self.last_gpu_denoise_ms = Some(ns * 1e-6);
                        } else if !slot.has_denoise {
                            self.last_gpu_denoise_ms = None;
                        }
                    }
                    drop(view);
                    slot.buf.unmap();
                }
            }
        }

        for slot in &mut self.stats_slots {
            if slot.in_flight && slot.ready.load(Ordering::Acquire) {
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
                let slot_gen = slot.generation;
                slot.buf.unmap();

                if slot_gen == self.generation {
                    if total >= self.prev_total_rays && slot.dt_secs > 1e-5 {
                        let delta_rays = total - self.prev_total_rays;
                        let inst_mrays = delta_rays as f64 / (slot.dt_secs * 1e6);
                        self.ema_mrays = if self.ema_mrays > 0.0 {
                            self.ema_mrays * 0.75 + inst_mrays * 0.25
                        } else {
                            inst_mrays
                        };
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
        self.harvest_ready_readbacks();

        let slot_idx = self.frame_index % 2;
        let just_reset = self.logic.needs_reset;

        let mut encoder =
            self.renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("viewer-frame-encoder"),
                });

        if just_reset {
            let cam = self.logic.camera.to_camera();
            self.renderer.set_camera(&cam);
            self.renderer.set_integrator(self.logic.integrator);
            self.renderer.encode_reset(&mut encoder);
            self.generation += 1;
            self.stats_dt_pending_ms = 0.0;
            self.prev_total_rays = 0;
            self.last_total_rays = 0;
            self.logic.needs_reset = false;
        }

        let requested_spp = self.logic.pacer.next_spp(just_reset);
        let ts_trace_writes = self.timestamps.as_ref().and_then(|ts| {
            if !ts.slots[slot_idx].in_flight {
                Some(wgpu::ComputePassTimestampWrites {
                    query_set: &ts.query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                })
            } else {
                None
            }
        });
        // Render-to-target: only trace the samples still missing, then stop tracing (the
        // display and denoiser keep presenting the finished image).
        let remaining = self
            .target_spp
            .map(|t| t.saturating_sub(self.renderer.total_samples()))
            .unwrap_or(u32::MAX);
        let requested_spp = requested_spp.min(remaining);
        let spp_this_frame = if self.trace_enabled && requested_spp > 0 {
            self.renderer
                .encode_samples(&mut encoder, requested_spp, ts_trace_writes)
        } else {
            0
        };

        let denoiser_on = self.logic.denoiser_enabled;
        if denoiser_on {
            let ts_denoise_writes = self.timestamps.as_ref().and_then(|ts| {
                if !ts.slots[slot_idx].in_flight {
                    Some(wgpu::ComputePassTimestampWrites {
                        query_set: &ts.query_set,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(3),
                    })
                } else {
                    None
                }
            });
            self.denoiser.encode_with_timestamps(
                &mut encoder,
                self.renderer.queue(),
                &self.denoise_target,
                self.renderer.total_samples(),
                &self.denoise_cfg,
                false,
                ts_denoise_writes,
            );
        }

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
        );

        let mut copy_ts = false;
        if let Some(ref mut ts) = self.timestamps {
            if !ts.slots[slot_idx].in_flight {
                let query_count = if denoiser_on { 4 } else { 2 };
                encoder.resolve_query_set(&ts.query_set, 0..query_count, &ts.resolve_buf, 0);
                encoder.copy_buffer_to_buffer(
                    &ts.resolve_buf,
                    0,
                    &ts.slots[slot_idx].buf,
                    0,
                    (query_count as u64) * 8,
                );
                ts.slots[slot_idx].has_denoise = denoiser_on;
                copy_ts = true;
            }
        }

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

        self.logic.pacer.record_frame(
            spp_this_frame,
            frame_dt_ms,
            self.last_gpu_trace_ms,
            self.last_gpu_denoise_ms,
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
        let den_str = if denoiser_on { "ON" } else { "OFF" };
        let window_title = format!(
            "raytracer-rs | {} | {:.1} fps ({:.2} ms/frame) | {} spp | {:.1} Mrays/s | Denoise: {} | {} | {}",
            self.scene_name, fps, ms, spp_acc, self.ema_mrays, den_str, int_str, mode_str
        );

        FrameReport {
            fps,
            ms_per_frame: ms,
            gpu_trace_ms: self.last_gpu_trace_ms,
            gpu_denoise_ms: self.last_gpu_denoise_ms,
            spp_this_frame,
            spp_accumulated: spp_acc,
            mrays_per_sec: self.ema_mrays,
            total_rays: self.last_total_rays,
            denoiser_enabled: denoiser_on,
            integrator: self.logic.integrator,
            orbit_mode: self.logic.camera.orbit_mode,
            window_title,
        }
    }
}
