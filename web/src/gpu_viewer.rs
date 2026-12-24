use crate::input::{map_dom_key, map_dom_mouse_button};
use crate::scenes::{build_scene, integrator_name, parse_integrator};
use crate::FrameStats;
use raytracer_rs::scene::AccelMode;
use raytracer_rs::viewer::app::{Split, ViewerApp, ViewerConfig};
use raytracer_rs::bsdf::Material;
use raytracer_rs::gpu::TraversalMode;
use raytracer_rs::scene::Scene;
use raytracer_rs::vec3::Color;
use raytracer_rs::viewer::camera::ViewerAction;
use raytracer_rs::viewer::interact::{Interaction, Target};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use wasm_bindgen::prelude::*;

/// Default cap on samples per frame in the browser. Each sample is its own short
/// dispatch, and the pacer only goes above 1 when real GPU timings are available.
const WEB_MAX_SPP_PER_FRAME: u32 = 4;

/// Scattering albedo of the web demo's fog (slightly absorbing, light grey).
const FOG_ALBEDO: f64 = 0.95;

/// Movable spheres need the threaded traversal (the web default); other traversals are for
/// diagnostics and show the scene as a still.
fn prepare_scene(scene: Scene) -> Scene {
    if raytracer_rs::gpu::traversal_mode() == TraversalMode::Threaded {
        scene.into_dynamic()
    } else {
        scene
    }
}

fn encode_srgb(v: f64) -> f64 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn describe_material(m: Material) -> String {
    let hex = |c: Color| {
        let b = |v: f64| (encode_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8;
        format!("#{:02x}{:02x}{:02x}", b(c.x), b(c.y), b(c.z))
    };
    match m {
        Material::Lambertian { albedo } => format!(r#""type":"matte","color":"{}","roughness":1,"power":0"#, hex(albedo)),
        Material::Metal { albedo, roughness } => {
            format!(r#""type":"metal","color":"{}","roughness":{roughness},"power":0"#, hex(albedo))
        }
        Material::Dielectric { roughness, .. } => {
            format!(r##""type":"glass","color":"#ffffff","roughness":{roughness},"power":0"##)
        }
        Material::Emissive { color } => {
            let peak = color.x.max(color.y).max(color.z).max(1e-9);
            format!(r#""type":"lamp","color":"{}","roughness":1,"power":{peak}"#, hex(color / peak))
        }
    }
}

#[wasm_bindgen]
pub struct WebGpuViewer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    adapter_name: String,
    app: ViewerApp,
    /// CPU side of the scene: picking, physics and edits.
    interaction: Interaction,
    /// Before/after comparison, kept across scene switches.
    split: Option<(Split, f64)>,
    /// The last thing picked with `pick` (what `edit_selected` changes).
    selected: Option<Target>,
    width: u32,
    height: u32,
    max_spp_per_frame: u32,
    /// User-selected rays per pixel per frame (None = adaptive). Kept across scene switches.
    fixed_spp: Option<u32>,
    /// User-selected max bounces and render target, kept across scene switches.
    max_depth: u32,
    target_spp: Option<u32>,
    /// Fog optical depth (0 = off) and anisotropy, kept across scene switches.
    fog: (f64, f64),
    /// Draw the next frame even if the GPU is still busy (after a resize the canvas is blank).
    must_draw: bool,
    /// Frame time the sample pacer aims for.
    target_frame_ms: f64,
    /// Time of frames skipped because the GPU was busy; added to the next rendered frame so
    /// FPS and Mrays/s are measured over real elapsed time.
    skipped_dt_ms: f64,
    device_lost: Arc<AtomicBool>,
    device_lost_message: Arc<Mutex<String>>,
}

#[wasm_bindgen]
impl WebGpuViewer {
    #[allow(clippy::too_many_arguments)]
    pub async fn create(
        canvas: web_sys::HtmlCanvasElement,
        scene_id: &str,
        width: u32,
        height: u32,
        hdr_bytes: Option<Vec<u8>>,
        rtscene_bytes: Option<Vec<u8>>,
        env_override: Option<String>,
    ) -> Result<WebGpuViewer, JsValue> {
        let w = width.max(1);
        let h = height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| JsValue::from_str(&format!("failed to create WebGPU surface: {e}")))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| JsValue::from_str(&format!("no WebGPU adapter available: {e}")))?;

        let info = adapter.get_info();
        let adapter_name = if info.name.is_empty() {
            format!("WebGPU ({:?})", info.backend)
        } else {
            format!("{} ({:?})", info.name, info.backend)
        };

        let adapter_limits = adapter.limits();
        let mut required_limits = wgpu::Limits::default();
        required_limits.max_storage_buffer_binding_size = adapter_limits
            .max_storage_buffer_binding_size
            .min(1024 * 1024 * 1024)
            .max(required_limits.max_storage_buffer_binding_size);
        required_limits.max_buffer_size = adapter_limits
            .max_buffer_size
            .min(2 * 1024 * 1024 * 1024)
            .max(required_limits.max_buffer_size);
        required_limits.max_texture_dimension_2d = adapter_limits
            .max_texture_dimension_2d
            .min(16384)
            .max(required_limits.max_texture_dimension_2d);

        let mut required_features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("web-viewer-device"),
                required_features,
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                ..Default::default()
            })
            .await
            .map_err(|e| JsValue::from_str(&format!("failed to request WebGPU device: {e}")))?;

        // A device can be lost at any time, e.g. when the OS GPU watchdog (Windows TDR)
        // resets the driver. Record it so the page can stop rendering and tell the user,
        // instead of silently drawing nothing.
        let device_lost = Arc::new(AtomicBool::new(false));
        let device_lost_message = Arc::new(Mutex::new(String::new()));
        {
            let lost = Arc::clone(&device_lost);
            let msg = Arc::clone(&device_lost_message);
            device.set_device_lost_callback(move |reason, message| {
                web_sys::console::error_1(&JsValue::from_str(&format!(
                    "WebGPU device lost ({reason:?}): {message}"
                )));
                if let Ok(mut m) = msg.lock() {
                    *m = format!("{reason:?}: {message}");
                }
                lost.store(true, Ordering::Release);
            });
        }
        device.on_uncaptured_error(Arc::new(|err: wgpu::Error| {
            web_sys::console::error_1(&JsValue::from_str(&format!("WebGPU error: {err}")));
        }));

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8Unorm
                        | wgpu::TextureFormat::Rgba8Unorm
                        | wgpu::TextureFormat::Bgra8UnormSrgb
                        | wgpu::TextureFormat::Rgba8UnormSrgb
                )
            })
            .unwrap_or(caps.formats[0]);

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes[0]
        };

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: w,
            height: h,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let aspect = w as f64 / h as f64;
        let built = build_scene(
            scene_id,
            aspect,
            AccelMode::None,
            hdr_bytes.as_deref(),
            rtscene_bytes.as_deref(),
            env_override.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))?;

        let scene = prepare_scene(built.scene);
        let config = ViewerConfig {
            scene_name: built.label,
            exposure_ev: built.default_exposure_ev,
            max_spp_per_frame: WEB_MAX_SPP_PER_FRAME,
            ..Default::default()
        };

        let app = ViewerApp::new(
            device.clone(),
            queue.clone(),
            adapter_name.clone(),
            format,
            &scene,
            &built.camera,
            w,
            h,
            config,
        )
        .map_err(|e| JsValue::from_str(&e))?;

        let interaction = Interaction::new(scene, app.renderer().max_spheres());

        Ok(Self {
            device,
            queue,
            surface,
            surface_config,
            adapter_name,
            app,
            interaction,
            split: None,
            selected: None,
            width: w,
            height: h,
            max_spp_per_frame: WEB_MAX_SPP_PER_FRAME,
            fixed_spp: None,
            max_depth: ViewerConfig::default().max_depth,
            target_spp: None,
            fog: (0.0, 0.3),
            must_draw: false,
            target_frame_ms: 1000.0 / 60.0,
            skipped_dt_ms: 0.0,
            device_lost,
            device_lost_message,
        })
    }

    /// True once the GPU device has been lost (driver reset / timeout). The page should
    /// stop calling `render_frame` and offer a reload.
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    pub fn device_lost_message(&self) -> String {
        self.device_lost_message
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default()
    }

    /// Largest render resolution (in pixels) whose per-pixel GPU buffers fit this device's
    /// limits. The page uses it to disable resolution presets the GPU cannot hold.
    pub fn max_render_pixels(&self) -> f64 {
        raytracer_rs::gpu::max_render_pixels(&self.device.limits()) as f64
    }

    /// Largest canvas/texture side length supported by this device.
    pub fn max_texture_dimension(&self) -> u32 {
        self.device.limits().max_texture_dimension_2d
    }

    /// Diagnostics: enable/disable the path-tracing dispatches (display/denoise only).
    pub fn set_trace_enabled(&mut self, enabled: bool) {
        self.app.set_trace_enabled(enabled);
    }

    /// Maximum bounces per path (1..=64); restarts accumulation. Kept across scene switches.
    pub fn set_max_depth(&mut self, max_depth: u32) {
        self.max_depth = max_depth.clamp(1, 64);
        self.app.set_max_depth(self.max_depth);
    }

    /// `[pos.xyz, yaw, pitch, focus_distance, vfov, aperture, orbit]` for shareable links.
    pub fn camera_state(&self) -> Vec<f64> {
        self.app.camera_state().to_vec()
    }

    /// Restore a camera state from a shareable link; restarts accumulation.
    pub fn set_camera_state(&mut self, state: &[f64]) -> bool {
        self.app.set_camera_state(state)
    }

    /// Lens diameter in world units (0 = no depth of field).
    pub fn set_aperture(&mut self, aperture: f64) {
        self.app.set_aperture(aperture);
    }

    /// Focal-plane distance in world units.
    pub fn set_focus_distance(&mut self, distance: f64) {
        self.app.set_focus_distance(distance);
    }

    /// Click-to-focus at a render-pixel coordinate (resolved over the next frames).
    pub fn request_focus_at(&mut self, x: u32, y: u32) {
        self.app.request_focus_at(x, y);
    }

    /// Fog: optical depth across the scene's bounding box (0 = off) and Henyey-Greenstein
    /// anisotropy g. Restarts accumulation; ReSTIR is bypassed while fog is on.
    pub fn set_fog(&mut self, tau: f64, g: f64) {
        self.fog = (tau.max(0.0), g.clamp(-0.95, 0.95));
        self.app.set_fog(self.fog.0, self.fog.1, FOG_ALBEDO);
    }

    /// Render-to-target: stop tracing at `spp` samples per pixel (0 = never stop).
    pub fn set_target_spp(&mut self, spp: u32) {
        self.target_spp = (spp > 0).then_some(spp);
        self.app.set_target_spp(self.target_spp);
    }

    pub fn target_reached(&self) -> bool {
        self.app.target_reached()
    }

    /// Submitted frames the GPU has not finished yet.
    pub fn gpu_frames_in_flight(&self) -> u32 {
        self.app.gpu_frames_in_flight()
    }

    /// Rays (samples) per pixel per frame: 0 = adaptive ("Auto"), otherwise fixed and
    /// clamped to 1..=32. In safe mode (after a GPU reset) the fixed value is capped at 1.
    /// Returns the value actually applied (0 for Auto).
    pub fn set_rays_per_pixel(&mut self, rays: u32) -> u32 {
        let cap = if self.max_spp_per_frame <= 1 {
            1
        } else {
            raytracer_rs::viewer::app::MAX_FIXED_SPP
        };
        self.fixed_spp = (rays > 0).then(|| rays.min(cap));
        self.app.set_fixed_spp(self.fixed_spp);
        self.fixed_spp.unwrap_or(0)
    }

    /// Tell the sample pacer the display's refresh interval, so fast displays get more frames
    /// instead of more samples per frame.
    pub fn set_target_frame_ms(&mut self, ms: f64) {
        self.target_frame_ms = ms;
        self.app.set_target_frame_ms(ms);
    }

    /// Cap adaptive samples per frame (1 = safe mode after a GPU reset).
    pub fn set_max_spp_per_frame(&mut self, max_spp: u32) {
        self.max_spp_per_frame = max_spp.max(1);
        self.app.set_max_spp_per_frame(self.max_spp_per_frame);
    }

    pub fn adapter_name(&self) -> String {
        self.adapter_name.clone()
    }

    pub fn switch_scene(
        &mut self,
        scene_id: &str,
        hdr_bytes: Option<Vec<u8>>,
        rtscene_bytes: Option<Vec<u8>>,
        env_override: Option<String>,
        keep_exposure: Option<bool>,
    ) -> Result<(), JsValue> {
        let aspect = self.width as f64 / self.height as f64;
        let built = build_scene(
            scene_id,
            aspect,
            AccelMode::None,
            hdr_bytes.as_deref(),
            rtscene_bytes.as_deref(),
            env_override.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))?;

        let exposure_ev = if keep_exposure.unwrap_or(false) {
            self.app.exposure_ev()
        } else {
            built.default_exposure_ev
        };

        let scene = prepare_scene(built.scene);
        let config = ViewerConfig {
            scene_name: built.label,
            integrator: self.app.integrator(),
            denoiser: self.app.denoiser_enabled(),
            temporal: self.app.temporal_enabled(),
            restir: self.app.restir_enabled(),
            exposure_ev,
            max_spp_per_frame: self.max_spp_per_frame,
            fixed_spp: self.fixed_spp,
            max_depth: self.max_depth,
            ..Default::default()
        };

        self.app = ViewerApp::new(
            self.device.clone(),
            self.queue.clone(),
            self.adapter_name.clone(),
            self.surface_config.format,
            &scene,
            &built.camera,
            self.width,
            self.height,
            config,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        self.interaction = Interaction::new(scene, self.app.renderer().max_spheres());
        self.selected = None;
        self.app.set_target_frame_ms(self.target_frame_ms);
        self.app.set_split(self.split);
        self.app.set_target_spp(self.target_spp);
        if self.fog.0 > 0.0 {
            self.app.set_fog(self.fog.0, self.fog.1, FOG_ALBEDO);
        }
        Ok(())
    }

    /// Light the scene with another HDR environment, keeping everything else as it is. False
    /// if that takes a `switch_scene` (the scene has no environment map, or of another size).
    pub fn switch_env(&mut self, hdr_bytes: &[u8]) -> Result<bool, JsValue> {
        let env = raytracer_rs::hdr::EnvMap::parse_hdr(hdr_bytes).map_err(|e| JsValue::from_str(&e))?;
        let intensity = self.interaction.scene().env_intensity;
        Ok(self.interaction.set_env(&mut self.app, env, intensity))
    }

    /// True when balls can be grabbed and materials edited.
    pub fn is_interactive(&self) -> bool {
        self.app.renderer().is_dynamic()
    }

    /// What is at image position `(x, y)` (0..1, y down), as JSON, or an empty string.
    /// Remembered as the target of `edit_selected` when `select` is true.
    pub fn pick(&mut self, x: f64, y: f64, select: bool) -> String {
        if !self.is_interactive() {
            return String::new();
        }
        let pick = self.interaction.pick(&self.app.camera(), x, y);
        if select {
            self.selected = pick.map(|p| p.target);
        }
        let Some(p) = pick else { return String::new() };
        let (kind, movable) = match p.target {
            Target::Sphere { movable, .. } => ("ball", movable),
            // Movable meshes are edited like any other mesh surface.
            Target::Prop { .. } => ("mesh", true),
            Target::Mesh { .. } => ("mesh", false),
        };
        format!(r#"{{"kind":"{kind}","movable":{movable},{}}}"#, describe_material(p.material))
    }

    /// Change the selected object: `kind` is matte, metal, glass or lamp; colour is linear
    /// RGB; `power` is the brightness of a lamp. False if that is not possible (mesh surfaces
    /// can't become lamps).
    #[allow(clippy::too_many_arguments)]
    pub fn edit_selected(&mut self, kind: &str, r: f64, g: f64, b: f64, roughness: f64, power: f64) -> bool {
        let Some(target) = self.selected else { return false };
        let c = Color::new(r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
        let roughness = roughness.clamp(0.0, 1.0);
        let material = match kind {
            "matte" => Material::Lambertian { albedo: c },
            "metal" => Material::Metal { albedo: c, roughness },
            "glass" => Material::Dielectric { ior: 1.5, roughness, dispersion: 0.0, absorption: [0.0; 3] },
            "lamp" => Material::Emissive { color: c * power.clamp(0.0, 200.0) },
            _ => return false,
        };
        self.interaction.set_material(&mut self.app, target, material)
    }

    /// What was moved, thrown and edited, for a shareable link. Empty if nothing was.
    pub fn arrangement(&self) -> Vec<u8> {
        let a = self.interaction.arrangement();
        if a.is_empty() || !self.is_interactive() { Vec::new() } else { a.to_bytes() }
    }

    /// Restore such an arrangement. False if it is damaged.
    pub fn arrange(&mut self, bytes: &[u8]) -> bool {
        match raytracer_rs::viewer::arrangement::Arrangement::from_bytes(bytes) {
            Some(a) if self.is_interactive() => {
                self.interaction.arrange(&mut self.app, &a);
                true
            }
            _ => false,
        }
    }

    pub fn grab(&mut self, x: f64, y: f64) -> bool {
        self.is_interactive() && self.interaction.grab(&self.app.camera(), x, y)
    }

    pub fn drag(&mut self, x: f64, y: f64) {
        self.interaction.drag(&self.app.camera(), x, y);
    }

    /// Move the held ball away from (+) or towards (-) the camera.
    pub fn push_pull(&mut self, steps: f64) {
        self.interaction.push_pull(steps);
    }

    pub fn release(&mut self) {
        self.interaction.release();
    }

    pub fn throw_ball(&mut self, x: f64, y: f64) {
        if self.is_interactive() {
            let cam = self.app.camera();
            self.interaction.throw_ball(&mut self.app, &cam, x, y);
        }
    }

    /// Record light paths through image position `(x, y)`. Returns
    /// `[paths, paths that found light, average bounces]`.
    pub fn show_paths(&mut self, x: f64, y: f64, count: u32) -> Vec<f64> {
        let depth = self.max_depth;
        let paths = self.interaction.trace_paths(&self.app.camera(), x, y, count.min(256), depth);
        let bounces: usize = paths.iter().map(|p| p.points.len().saturating_sub(2)).sum();
        vec![
            paths.len() as f64,
            paths.iter().filter(|p| p.found_light()).count() as f64,
            bounces as f64 / paths.len().max(1) as f64,
        ]
    }

    pub fn clear_paths(&mut self) {
        self.interaction.clear_paths();
    }

    /// The recorded paths from the current camera (see `Interaction::project_paths`).
    pub fn path_segments(&self) -> Vec<f32> {
        self.interaction.project_paths(&self.app.camera())
    }

    /// Before/after comparison: `mode` is "denoiser", "bounces" or "" (off); `x` (0..1) is
    /// the divider; `depth` is the left side's bounce limit in "bounces" mode.
    pub fn set_split(&mut self, mode: &str, x: f64, depth: u32) {
        self.split = match mode {
            "denoiser" => Some((Split::Denoiser, x)),
            "bounces" => Some((Split::Bounces(depth.max(1)), x)),
            _ => None,
        };
        self.app.set_split(self.split);
    }

    /// True while physics is moving something.
    pub fn is_moving(&self) -> bool {
        self.interaction.is_moving()
    }

    /// Light the scene with a physical sun and sky at `hour` (6 = sunrise, 18 = sunset),
    /// replacing its environment and distant suns. The first call rebuilds the viewer; later
    /// ones only upload the new sky.
    pub fn set_time_of_day(&mut self, hour: f64) -> Result<(), JsValue> {
        let env = raytracer_rs::sky::sun_sky(hour.clamp(4.0, 20.0));
        if self.interaction.set_env(&mut self.app, env.clone(), 1.0) {
            return Ok(());
        }
        self.interaction.remove_distant_suns();
        let placeholder = Interaction::new(
            Scene::with_prims(vec![], vec![], vec![], vec![], vec![], false, AccelMode::None),
            0,
        );
        let scene = std::mem::replace(&mut self.interaction, placeholder)
            .into_scene()
            .with_env(Some(Arc::new(env)), 1.0);
        let state = self.app.camera_state();
        let config = ViewerConfig {
            integrator: self.app.integrator(),
            denoiser: self.app.denoiser_enabled(),
            temporal: self.app.temporal_enabled(),
            restir: self.app.restir_enabled(),
            exposure_ev: self.app.exposure_ev(),
            max_spp_per_frame: self.max_spp_per_frame,
            fixed_spp: self.fixed_spp,
            max_depth: self.max_depth,
            ..Default::default()
        };
        let camera = self.app.camera();
        self.app = ViewerApp::new(
            self.device.clone(),
            self.queue.clone(),
            self.adapter_name.clone(),
            self.surface_config.format,
            &scene,
            &camera,
            self.width,
            self.height,
            config,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        self.app.set_camera_state(&state);
        self.app.set_target_frame_ms(self.target_frame_ms);
        self.app.set_split(self.split);
        self.app.set_target_spp(self.target_spp);
        if self.fog.0 > 0.0 {
            self.app.set_fog(self.fog.0, self.fog.1, FOG_ALBEDO);
        }
        self.interaction = Interaction::new(scene, self.app.renderer().max_spheres());
        self.selected = None;
        Ok(())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if (w, h) == (self.width, self.height) {
            return;
        }
        self.width = w;
        self.height = h;
        self.surface_config.width = w;
        self.surface_config.height = h;
        self.surface.configure(&self.device, &self.surface_config);
        self.app.resize(w, h);
        self.must_draw = true;
    }

    pub fn render_frame(&mut self, dt_ms: f64) -> Option<FrameStats> {
        let dt_secs = (dt_ms * 1e-3).clamp(0.0001, 0.25);
        self.app.step_inputs(dt_secs);

        if self.is_device_lost() {
            return None;
        }
        // Backpressure: if the GPU is still working on earlier frames, don't queue more
        // path tracing. The canvas keeps showing the last presented frame.
        if self.app.gpu_busy() && !std::mem::take(&mut self.must_draw) {
            self.skipped_dt_ms += dt_ms.max(0.0);
            return None;
        }
        let dt_ms = dt_ms + std::mem::take(&mut self.skipped_dt_ms);
        // Physics advances only with frames that are drawn, over the real elapsed time.
        self.interaction.step(&mut self.app, dt_ms * 1e-3);

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) => f,
            wgpu::CurrentSurfaceTexture::Suboptimal(f) => {
                self.surface.configure(&self.device, &self.surface_config);
                f
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.surface_config);
                return None;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return None;
            }
            _ => return None,
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let report = self.app.render_frame(&view, dt_ms.max(0.1), false);
        drop(view);
        self.queue.present(frame);

        let screenshot_requested = self.app.take_screenshot_request();
        Some(FrameStats {
            fps: report.fps,
            ms_per_frame: report.ms_per_frame,
            spp: report.spp_accumulated,
            spp_this_frame: report.spp_this_frame,
            gpu_sample_ms: self.app.trace_ms_per_sample().unwrap_or(0.0),
            gpu_denoise_ms: report.gpu_denoise_ms.unwrap_or(0.0) + report.gpu_temporal_ms.unwrap_or(0.0),
            mrays_per_sec: report.mrays_per_sec,
            total_rays: report.total_rays as f64,
            denoiser_enabled: report.denoiser_enabled,
            temporal_enabled: report.temporal_enabled,
            restir_enabled: report.restir_enabled,
            integrator: integrator_name(report.integrator).to_string(),
            orbit_mode: report.orbit_mode,
            exposure_ev: self.app.exposure_ev(),
            screenshot_requested,
        })
    }

    pub fn on_key(&mut self, code: &str, pressed: bool) -> bool {
        if let Some(k) = map_dom_key(code) {
            self.app.handle_key(k, pressed);
            true
        } else {
            false
        }
    }

    pub fn on_mouse_button(&mut self, button: i16, pressed: bool) {
        if let Some(b) = map_dom_mouse_button(button) {
            self.app.handle_mouse_button(b, pressed);
        }
    }

    pub fn on_pointer_move(&mut self, x: f64, y: f64) {
        self.app.handle_cursor_moved(x, y);
    }

    pub fn on_wheel(&mut self, delta_lines: f64) {
        self.app.handle_scroll(delta_lines);
    }

    pub fn on_touch_drag(&mut self, dx: f64, dy: f64) {
        self.app.apply_action(ViewerAction::MouseDrag { dx, dy });
    }

    pub fn set_denoiser(&mut self, enabled: bool) {
        self.app.set_denoiser(enabled);
    }

    pub fn set_temporal(&mut self, enabled: bool) {
        self.app.set_temporal(enabled);
    }

    pub fn set_restir(&mut self, enabled: bool) {
        self.app.set_restir(enabled);
    }

    pub fn set_integrator(&mut self, name: &str) -> Result<(), JsValue> {
        let integ = parse_integrator(name).map_err(|e| JsValue::from_str(&e))?;
        self.app.set_integrator(integ);
        Ok(())
    }

    pub fn set_exposure_ev(&mut self, ev: f32) {
        self.app.set_exposure_ev(ev);
    }

    pub fn reset(&mut self) {
        self.app.apply_action(ViewerAction::Reset);
    }
}
