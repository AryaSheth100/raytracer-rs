//! Adaptive frame pacer targeting ~60 fps and viewer accumulation state logic.

use crate::scene::Integrator;
use crate::viewer::camera::{CameraController, InputState, ViewerAction};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TonemapMode {
    Aces,
    Reinhard,
    None,
}

impl TonemapMode {
    pub fn as_u32(self) -> u32 {
        match self {
            TonemapMode::Aces => 0,
            TonemapMode::Reinhard => 1,
            TonemapMode::None => 2,
        }
    }
}

/// Adaptive samples-per-frame pacer targeting ~60 fps (`16.67 ms`).
#[derive(Clone, Debug)]
pub struct FramePacer {
    pub target_frame_ms: f64,
    pub max_spp_per_frame: u32,
    pub fixed_spp: Option<u32>,
    current_spp: u32,
    ema_ms_per_sample: Option<f64>,
    ema_denoise_ms: f64,
    ema_frame_ms: Option<f64>,
}

/// Most samples per frame while the image restarts every frame.
const MAX_MOVING_SPP: u32 = 4;

impl FramePacer {
    pub fn new(fixed_spp: Option<u32>, max_spp_per_frame: u32) -> Self {
        let max_spp = max_spp_per_frame.max(1);
        let current_spp = fixed_spp.unwrap_or(1).clamp(1, max_spp);
        Self {
            target_frame_ms: 16.67,
            max_spp_per_frame: max_spp,
            fixed_spp,
            current_spp,
            ema_ms_per_sample: None,
            ema_denoise_ms: 4.0,
            ema_frame_ms: None,
        }
    }

    pub fn current_spp(&self) -> u32 {
        self.fixed_spp.unwrap_or(self.current_spp).max(1)
    }

    pub fn smoothed_frame_ms(&self) -> f64 {
        self.ema_frame_ms.unwrap_or(self.target_frame_ms)
    }

    pub fn smoothed_fps(&self) -> f64 {
        let ms = self.smoothed_frame_ms().max(0.01);
        1000.0 / ms
    }

    /// Choose how many samples to trace for the upcoming frame.
    pub fn next_spp(&self, just_reset: bool) -> u32 {
        if let Some(fixed) = self.fixed_spp {
            return fixed.max(1);
        }
        if just_reset {
            // Camera or objects moving: every frame starts over, so spend spare GPU time on
            // it, within reason. `current_spp` only grows when real GPU timings allow it.
            return self.current_spp.clamp(1, self.max_spp_per_frame.min(MAX_MOVING_SPP));
        }
        self.current_spp.clamp(1, self.max_spp_per_frame)
    }

    /// Update timing EMAs and adapt `current_spp` based on GPU timestamp (or wall) time.
    ///
    /// * `wall_includes_gpu`: the caller waited for the GPU each frame, so wall time is a
    ///   valid upper bound on GPU time (headless / benchmark mode). In a browser or a
    ///   non-blocking window loop, wall time is just the display interval and says nothing
    ///   about GPU load, so it must never be used to *increase* the per-frame workload.
    /// * `gpu_backlog`: earlier frames are still executing on the GPU (we are submitting
    ///   faster than the GPU finishes). Back off immediately.
    #[allow(clippy::too_many_arguments)]
    pub fn record_frame(
        &mut self,
        spp_rendered: u32,
        wall_frame_ms: f64,
        gpu_trace_ms: Option<f64>,
        gpu_denoise_ms: Option<f64>,
        denoiser_on: bool,
        wall_includes_gpu: bool,
        gpu_backlog: bool,
    ) {
        // Some browsers/drivers return zeroed (or quantized-to-zero) timestamps. A 0 ms
        // GPU time would make samples look free and ramp the workload to the maximum,
        // so treat non-positive readings as "no timing available".
        let gpu_trace_ms = gpu_trace_ms.filter(|t| t.is_finite() && *t > 0.0);
        let gpu_denoise_ms = gpu_denoise_ms.filter(|t| t.is_finite() && *t > 0.0);
        let wall_clamped = wall_frame_ms.clamp(0.05, 5000.0);
        self.ema_frame_ms = Some(match self.ema_frame_ms {
            Some(prev) => prev * 0.8 + wall_clamped * 0.2,
            None => wall_clamped,
        });

        if let Some(d_ms) = gpu_denoise_ms {
            let d = d_ms.clamp(0.0, 500.0);
            self.ema_denoise_ms = self.ema_denoise_ms * 0.8 + d * 0.2;
        }

        let measured_ms = match (gpu_trace_ms, gpu_denoise_ms) {
            (Some(t), Some(d)) => t + if denoiser_on { d } else { 0.0 },
            (Some(t), None) => t + if denoiser_on { self.ema_denoise_ms } else { 0.0 },
            _ => wall_clamped,
        };

        let trace_only_ms = match gpu_trace_ms {
            Some(t) => t.max(0.05),
            None => {
                let d_est = if denoiser_on { self.ema_denoise_ms } else { 0.0 };
                (wall_clamped - d_est).max(0.1)
            }
        };
        let per_sample = (trace_only_ms / spp_rendered.max(1) as f64).clamp(0.02, 2000.0);
        self.ema_ms_per_sample = Some(match self.ema_ms_per_sample {
            Some(prev) => prev * 0.75 + per_sample * 0.25,
            None => per_sample,
        });

        if self.fixed_spp.is_some() {
            return;
        }

        if gpu_backlog {
            self.current_spp = (self.current_spp / 2).max(1);
            return;
        }
        if gpu_trace_ms.is_none() && !wall_includes_gpu {
            // No trustworthy GPU timing: stay at the safe minimum.
            self.current_spp = 1;
            return;
        }
        if measured_ms > self.target_frame_ms * 2.0 {
            self.current_spp = 1;
            return;
        }

        let denoise_budget = if denoiser_on { self.ema_denoise_ms } else { 0.0 };
        let trace_budget = (self.target_frame_ms - 1.8 - denoise_budget).max(0.5);
        let ideal = (trace_budget / self.ema_ms_per_sample.unwrap())
            .floor()
            .clamp(1.0, self.max_spp_per_frame as f64) as u32;

        if measured_ms > self.target_frame_ms * 1.05 && self.current_spp > 1 {
            self.current_spp = ideal.min(self.current_spp - 1).max(1);
        } else if measured_ms < self.target_frame_ms * 0.82 && ideal > self.current_spp {
            self.current_spp = (self.current_spp + 1).min(ideal);
        }
    }
}

/// Platform-independent viewer state controlling camera, integrator, exposure,
/// denoiser toggle, and accumulation reset tracking.
#[derive(Clone, Debug)]
pub struct ViewerLogic {
    pub camera: CameraController,
    pub input: InputState,
    pub pacer: FramePacer,
    pub integrator: Integrator,
    pub initial_integrator: Integrator,
    pub denoiser_enabled: bool,
    pub temporal_enabled: bool,
    pub restir_enabled: bool,
    pub exposure_ev: f32,
    pub initial_exposure_ev: f32,
    pub tonemap_mode: TonemapMode,
    pub needs_reset: bool,
    pub hard_reset: bool,
    pub pending_screenshot: bool,
}

impl ViewerLogic {
    pub fn new(
        camera: CameraController,
        integrator: Integrator,
        denoiser_enabled: bool,
        exposure_ev: f32,
        tonemap_mode: TonemapMode,
        pacer: FramePacer,
    ) -> Self {
        Self {
            camera,
            input: InputState::default(),
            pacer,
            integrator,
            initial_integrator: integrator,
            denoiser_enabled,
            temporal_enabled: true,
            restir_enabled: false,
            exposure_ev,
            initial_exposure_ev: exposure_ev,
            tonemap_mode,
            needs_reset: true,
            hard_reset: true,
            pending_screenshot: false,
        }
    }

    pub fn apply_action(&mut self, action: ViewerAction) {
        match action {
            ViewerAction::ToggleOrbit => {
                self.camera.toggle_orbit();
            }
            ViewerAction::ToggleDenoiser => {
                self.denoiser_enabled = !self.denoiser_enabled;
            }
            ViewerAction::ToggleTemporal => {
                self.temporal_enabled = !self.temporal_enabled;
            }
            ViewerAction::ToggleRestir => {
                self.restir_enabled = !self.restir_enabled;
                self.needs_reset = true;
                self.hard_reset = true;
            }
            ViewerAction::SetIntegrator(next) => {
                if self.integrator != next {
                    self.integrator = next;
                    self.needs_reset = true;
                    self.hard_reset = true;
                }
            }
            ViewerAction::AdjustExposure(delta) => {
                self.exposure_ev = (self.exposure_ev + delta as f32).clamp(-10.0, 10.0);
            }
            ViewerAction::AdjustAperture(dir) => {
                if self.camera.adjust_aperture(dir) {
                    self.needs_reset = true;
                    self.hard_reset = true;
                }
            }
            ViewerAction::SaveScreenshot => {
                self.pending_screenshot = true;
            }
            ViewerAction::Reset => {
                self.camera.reset();
                self.input.clear();
                self.integrator = self.initial_integrator;
                self.exposure_ev = self.initial_exposure_ev;
                self.needs_reset = true;
                self.hard_reset = true;
            }
            ViewerAction::AdjustMoveSpeed(lines) => {
                self.camera.adjust_move_speed(lines);
            }
            ViewerAction::MouseDrag { dx, dy } => {
                if self.camera.apply_mouse_drag(dx, dy) {
                    self.needs_reset = true;
                }
            }
        }
    }

    pub fn step_movement(&mut self, dt_secs: f64) {
        if self.camera.apply_movement(&self.input, dt_secs) {
            self.needs_reset = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Camera;
    use crate::vec3::Point;

    #[test]
    fn accumulation_reset_triggers_on_camera_integrator_aperture_and_not_denoise_or_exposure() {
        let cam = Camera::new(Point::new(0.0, 1.0, 5.0), Point::new(0.0, 1.0, 0.0), 40.0, 16.0 / 9.0, 0.0);
        let mut logic = ViewerLogic::new(
            CameraController::from_camera(&cam),
            Integrator::Mis,
            false,
            0.0,
            TonemapMode::Aces,
            FramePacer::new(None, 16),
        );
        logic.needs_reset = false;

        // Toggling denoiser or exposure must preserve accumulation
        logic.apply_action(ViewerAction::ToggleDenoiser);
        assert!(logic.denoiser_enabled);
        assert!(!logic.needs_reset);

        logic.apply_action(ViewerAction::AdjustExposure(0.5));
        assert!((logic.exposure_ev - 0.5).abs() < 1e-6);
        assert!(!logic.needs_reset);

        // Orbit toggle preserves exact camera pose -> no reset
        logic.apply_action(ViewerAction::ToggleOrbit);
        assert!(!logic.needs_reset);

        // Integrator switch resets accumulation (unless already active)
        logic.apply_action(ViewerAction::SetIntegrator(Integrator::Mis));
        assert!(!logic.needs_reset);
        logic.apply_action(ViewerAction::SetIntegrator(Integrator::Nee));
        assert!(logic.needs_reset);
        logic.needs_reset = false;

        // Aperture change resets accumulation
        logic.apply_action(ViewerAction::AdjustAperture(1.0));
        assert!(logic.needs_reset);
        logic.needs_reset = false;

        // Mouse drag resets accumulation
        logic.apply_action(ViewerAction::MouseDrag { dx: 10.0, dy: 0.0 });
        assert!(logic.needs_reset);
        logic.needs_reset = false;

        // Reset action restores defaults and resets accumulation
        logic.apply_action(ViewerAction::Reset);
        assert!(logic.needs_reset);
        assert_eq!(logic.integrator, Integrator::Mis);
        assert_eq!(logic.exposure_ev, 0.0);
        assert_eq!(logic.camera.aperture, 0.0);
    }

    #[test]
    fn adaptive_frame_pacer_ramps_up_on_fast_scenes_and_backs_off_on_heavy_scenes() {
        let mut pacer = FramePacer::new(None, 16);
        assert_eq!(pacer.next_spp(true), 1);

        // Simulate fast scene (~1 ms per sample, denoiser off): should ramp up spp/frame
        for _ in 0..20 {
            let spp = pacer.next_spp(false);
            pacer.record_frame(spp, spp as f64 * 1.0, Some(spp as f64 * 1.0), None, false, false, false);
        }
        assert!(pacer.next_spp(false) >= 8, "expected pacer to ramp up, got {}", pacer.next_spp(false));

        // Simulate heavy scene (~22 ms per sample): should drop back down to 1 spp/frame
        for _ in 0..20 {
            let spp = pacer.next_spp(false);
            pacer.record_frame(spp, spp as f64 * 22.0, Some(spp as f64 * 22.0), None, false, false, false);
        }
        assert_eq!(pacer.next_spp(false), 1);

        // Fixed spp overrides adaptation
        let fixed = FramePacer::new(Some(3), 16);
        assert_eq!(fixed.next_spp(true), 3);
        assert_eq!(fixed.next_spp(false), 3);
    }

    /// Regression: zeroed GPU timestamps (seen on some browser/driver combos) used to
    /// look like "samples are free" and ramp to the maximum spp/frame, producing one
    /// huge dispatch that tripped the Windows GPU watchdog (TDR).
    #[test]
    fn pacer_does_not_ramp_on_zero_timestamps_or_browser_wall_time() {
        let mut pacer = FramePacer::new(None, 16);
        for _ in 0..50 {
            let spp = pacer.next_spp(false);
            pacer.record_frame(spp, 6.9, Some(0.0), Some(0.0), true, false, false);
        }
        assert_eq!(pacer.next_spp(false), 1, "zero timestamps must not ramp spp");

        // Browser: no timestamps, wall time is only the (fast, 144 Hz) display interval.
        let mut pacer = FramePacer::new(None, 16);
        for _ in 0..50 {
            let spp = pacer.next_spp(false);
            pacer.record_frame(spp, 6.9, None, None, false, false, false);
        }
        assert_eq!(pacer.next_spp(false), 1, "untrusted wall time must not ramp spp");

        // Headless/benchmark mode waits for the GPU, so wall time is trustworthy.
        let mut pacer = FramePacer::new(None, 16);
        for _ in 0..50 {
            let spp = pacer.next_spp(false);
            pacer.record_frame(spp, spp as f64 * 1.0, None, None, false, true, false);
        }
        assert!(pacer.next_spp(false) >= 8);
    }

    #[test]
    fn pacer_backs_off_on_gpu_backlog_and_very_slow_frames() {
        let mut pacer = FramePacer::new(None, 16);
        for _ in 0..30 {
            let spp = pacer.next_spp(false);
            pacer.record_frame(spp, 1.0, Some(spp as f64 * 0.5), None, false, false, false);
        }
        let before = pacer.next_spp(false);
        assert!(before >= 8);
        pacer.record_frame(before, 1.0, Some(1.0), None, false, false, true);
        assert_eq!(pacer.next_spp(false), (before / 2).max(1), "backlog halves spp");

        // A frame taking > 2x the budget drops straight to 1 spp.
        let spp = pacer.next_spp(false);
        pacer.record_frame(spp, 50.0, Some(50.0), None, false, false, false);
        assert_eq!(pacer.next_spp(false), 1);
    }
}
