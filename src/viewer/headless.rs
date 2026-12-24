//! Headless offscreen viewer runner (`raytracer-rs view --headless ...`).
//!
//! Executes the exact same `ViewerApp` frame loop, `GpuRenderer`, `GpuDenoiser`,
//! and `DisplayPipeline` as the windowed viewer, rendering into an offscreen
//! `Rgba8Unorm` texture instead of a window surface.

use crate::image::{write_pfm_file, write_ppm_rgb_file};
use crate::json::{parse_json, JsonValue};
use crate::scene::{Camera, Integrator, Scene};
use crate::vec3::Point;
use crate::viewer::app::{FrameReport, ViewerApp, ViewerConfig};
use crate::viewer::camera::{Key, MouseButton, ViewerAction};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct HeadlessOptions {
    pub frames: usize,
    pub script_path: Option<PathBuf>,
    pub flythrough: bool,
    pub out_dir: Option<PathBuf>,
    pub pfm_out: Option<PathBuf>,
    pub pfm_dir: Option<PathBuf>,
    /// Keep rendering every frame until it has this many samples per pixel (0 = off): what
    /// the frames of a moving camera should look like.
    pub reference_spp: u32,
}

#[derive(Clone, Debug)]
struct ScriptKeyframe {
    frame: usize,
    from: Point,
    at: Point,
    aperture: Option<f64>,
    exposure: Option<f32>,
}

#[derive(Clone, Debug)]
enum ScriptEventKind {
    Action(ViewerAction),
    KeyPress(Key),
    KeyRelease(Key),
    MouseDown(MouseButton, f64, f64),
    MouseMove(f64, f64),
    MouseUp(MouseButton),
    Scroll(f64),
    SetDenoise(bool),
    SetTemporal(bool),
    SetRestir(bool),
    SetExposure(f32),
}

#[derive(Clone, Debug)]
struct ScriptEvent {
    frame: usize,
    kind: ScriptEventKind,
}

#[derive(Default)]
struct ViewerScript {
    frames: Option<usize>,
    fixed_spp: Option<u32>,
    denoise: Option<bool>,
    temporal: Option<bool>,
    restir: Option<bool>,
    exposure: Option<f32>,
    smooth: bool,
    keyframes: Vec<ScriptKeyframe>,
    events: Vec<ScriptEvent>,
}

fn parse_key_name(name: &str) -> Result<Key, String> {
    match name.to_ascii_lowercase().as_str() {
        "w" => Ok(Key::W),
        "a" => Ok(Key::A),
        "s" => Ok(Key::S),
        "d" => Ok(Key::D),
        "q" => Ok(Key::Q),
        "e" => Ok(Key::E),
        "o" => Ok(Key::O),
        "f" => Ok(Key::F),
        "t" => Ok(Key::T),
        "l" => Ok(Key::L),
        "1" => Ok(Key::Key1),
        "2" => Ok(Key::Key2),
        "3" => Ok(Key::Key3),
        "+" | "plus" | "=" => Ok(Key::Plus),
        "-" | "minus" => Ok(Key::Minus),
        "[" => Ok(Key::BracketLeft),
        "]" => Ok(Key::BracketRight),
        "p" => Ok(Key::P),
        "r" => Ok(Key::R),
        other => Err(format!("unknown script key {other:?}")),
    }
}

fn load_script(path: &Path) -> Result<ViewerScript, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read script {}: {e}", path.display()))?;
    let root = parse_json(&text)?;

    let frames = match root.get("frames") {
        Some(v) => Some(v.as_f64()? as usize),
        None => None,
    };
    let fixed_spp = match root.get("fixed_spp") {
        Some(v) => Some((v.as_f64()? as u32).max(1)),
        None => None,
    };
    let denoise = match root.get("denoise") {
        Some(v) => Some(v.as_bool()?),
        None => None,
    };
    let temporal = match root.get("temporal") {
        Some(v) => Some(v.as_bool()?),
        None => None,
    };
    let restir = match root.get("restir") {
        Some(v) => Some(v.as_bool()?),
        None => None,
    };
    let exposure = match root.get("exposure") {
        Some(v) => Some(v.as_f64()? as f32),
        None => None,
    };
    let smooth = match root.get("interp") {
        Some(v) => v.as_str()? != "linear",
        None => true,
    };

    let mut keyframes = Vec::new();
    if let Some(arr) = root.get("keyframes") {
        for item in arr.as_array()? {
            let frame = item.get("frame").ok_or("keyframe missing 'frame'")?.as_f64()? as usize;
            let from_v = item.get("from").ok_or("keyframe missing 'from'")?.as_vec3()?;
            let at_v = item.get("at").ok_or("keyframe missing 'at'")?.as_vec3()?;
            let aperture = match item.get("aperture") {
                Some(v) => Some(v.as_f64()?),
                None => None,
            };
            let exposure = match item.get("exposure") {
                Some(v) => Some(v.as_f64()? as f32),
                None => None,
            };
            keyframes.push(ScriptKeyframe {
                frame,
                from: Point::new(from_v[0], from_v[1], from_v[2]),
                at: Point::new(at_v[0], at_v[1], at_v[2]),
                aperture,
                exposure,
            });
        }
        keyframes.sort_by_key(|k| k.frame);
    }

    let mut events = Vec::new();
    if let Some(arr) = root.get("events") {
        for item in arr.as_array()? {
            let frame = item.get("frame").ok_or("event missing 'frame'")?.as_f64()? as usize;
            let kind_str = item.get("type").ok_or("event missing 'type'")?.as_str()?;
            let kind = match kind_str {
                "key_down" => {
                    let k = parse_key_name(item.get("key").ok_or("key_down missing 'key'")?.as_str()?)?;
                    ScriptEventKind::KeyPress(k)
                }
                "key_up" => {
                    let k = parse_key_name(item.get("key").ok_or("key_up missing 'key'")?.as_str()?)?;
                    ScriptEventKind::KeyRelease(k)
                }
                "mouse_down" => {
                    let x = item.get("x").map_or(Ok(0.0), |v| v.as_f64())?;
                    let y = item.get("y").map_or(Ok(0.0), |v| v.as_f64())?;
                    ScriptEventKind::MouseDown(MouseButton::Left, x, y)
                }
                "mouse_move" => {
                    let x = item.get("x").ok_or("mouse_move missing 'x'")?.as_f64()?;
                    let y = item.get("y").ok_or("mouse_move missing 'y'")?.as_f64()?;
                    ScriptEventKind::MouseMove(x, y)
                }
                "mouse_up" => ScriptEventKind::MouseUp(MouseButton::Left),
                "scroll" => {
                    let d = item.get("delta").ok_or("scroll missing 'delta'")?.as_f64()?;
                    ScriptEventKind::Scroll(d)
                }
                "toggle_denoise" => ScriptEventKind::Action(ViewerAction::ToggleDenoiser),
                "set_denoise" => {
                    let on = item.get("value").ok_or("set_denoise missing 'value'")?.as_bool()?;
                    ScriptEventKind::SetDenoise(on)
                }
                "toggle_temporal" => ScriptEventKind::Action(ViewerAction::ToggleTemporal),
                "set_temporal" => {
                    let on = item.get("value").ok_or("set_temporal missing 'value'")?.as_bool()?;
                    ScriptEventKind::SetTemporal(on)
                }
                "toggle_restir" => ScriptEventKind::Action(ViewerAction::ToggleRestir),
                "set_restir" => {
                    let on = item.get("value").ok_or("set_restir missing 'value'")?.as_bool()?;
                    ScriptEventKind::SetRestir(on)
                }
                "toggle_orbit" => ScriptEventKind::Action(ViewerAction::ToggleOrbit),
                "integrator" => {
                    let mode = match item.get("value").ok_or("integrator missing 'value'")?.as_str()? {
                        "naive" => Integrator::Naive,
                        "nee" => Integrator::Nee,
                        "mis" => Integrator::Mis,
                        other => return Err(format!("unknown integrator {other:?}")),
                    };
                    ScriptEventKind::Action(ViewerAction::SetIntegrator(mode))
                }
                "exposure_delta" => {
                    let d = item.get("delta").ok_or("exposure_delta missing 'delta'")?.as_f64()?;
                    ScriptEventKind::Action(ViewerAction::AdjustExposure(d))
                }
                "set_exposure" => {
                    let v = item.get("value").ok_or("set_exposure missing 'value'")?.as_f64()? as f32;
                    ScriptEventKind::SetExposure(v)
                }
                "aperture_delta" => {
                    let d = item.get("delta").ok_or("aperture_delta missing 'delta'")?.as_f64()?;
                    ScriptEventKind::Action(ViewerAction::AdjustAperture(d))
                }
                "reset" => ScriptEventKind::Action(ViewerAction::Reset),
                other => return Err(format!("unknown script event type {other:?}")),
            };
            events.push(ScriptEvent { frame, kind });
        }
    }

    Ok(ViewerScript {
        frames,
        fixed_spp,
        denoise,
        temporal,
        restir,
        exposure,
        smooth,
        keyframes,
        events,
    })
}

fn eval_keyframes(
    keyframes: &[ScriptKeyframe],
    frame: usize,
    smooth: bool,
) -> Option<(Point, Point, Option<f64>, Option<f32>)> {
    if keyframes.is_empty() {
        return None;
    }
    if frame <= keyframes[0].frame {
        let k = &keyframes[0];
        return Some((k.from, k.at, k.aperture, k.exposure));
    }
    let last = keyframes.last().unwrap();
    if frame >= last.frame {
        return Some((last.from, last.at, last.aperture, last.exposure));
    }
    for win in keyframes.windows(2) {
        let a = &win[0];
        let b = &win[1];
        if frame >= a.frame && frame <= b.frame {
            let span = (b.frame - a.frame).max(1) as f64;
            let raw_t = ((frame - a.frame) as f64 / span).clamp(0.0, 1.0);
            let t = if smooth {
                raw_t * raw_t * (3.0 - 2.0 * raw_t)
            } else {
                raw_t
            };
            let from = a.from * (1.0 - t) + b.from * t;
            let at = a.at * (1.0 - t) + b.at * t;
            let aperture = match (a.aperture, b.aperture) {
                (Some(x), Some(y)) => Some(x * (1.0 - t) + y * t),
                (Some(x), None) => Some(x),
                (None, Some(y)) => Some(y),
                (None, None) => None,
            };
            let exposure = match (a.exposure, b.exposure) {
                (Some(x), Some(y)) => Some(x * (1.0 - t as f32) + y * (t as f32)),
                (Some(x), None) => Some(x),
                (None, Some(y)) => Some(y),
                (None, None) => None,
            };
            return Some((from, at, aperture, exposure));
        }
    }
    None
}

fn builtin_flythrough_keyframes(cam: &Camera, total_frames: usize) -> Vec<ScriptKeyframe> {
    let move_end = (total_frames * 2 / 3).max(1);
    let offset = cam.origin - cam.at;
    let r = (offset.x * offset.x + offset.z * offset.z).sqrt();
    let base_angle = offset.z.atan2(offset.x);
    let mut kfs = Vec::new();
    let steps = 8usize;
    for i in 0..=steps {
        let f = i * move_end / steps;
        let frac = i as f64 / steps as f64;
        let ang = base_angle + frac * 0.85;
        let from = Point::new(
            cam.at.x + r * ang.cos(),
            cam.origin.y + (frac * std::f64::consts::PI).sin() * (r * 0.08),
            cam.at.z + r * ang.sin(),
        );
        kfs.push(ScriptKeyframe {
            frame: f,
            from,
            at: cam.at,
            aperture: None,
            exposure: None,
        });
    }
    kfs
}

pub struct HeadlessSummary {
    pub frames: usize,
    pub avg_wall_ms: f64,
    pub median_wall_ms: f64,
    pub fps: f64,
    pub avg_gpu_restir_ms: Option<f64>,
    pub avg_gpu_trace_ms: Option<f64>,
    pub avg_gpu_temporal_ms: Option<f64>,
    pub avg_gpu_denoise_ms: Option<f64>,
    pub avg_mrays_per_sec: f64,
    pub final_spp_accumulated: u32,
    pub min_spp_per_frame: u32,
    pub max_spp_per_frame: u32,
    pub reports: Vec<FrameReport>,
}

pub fn run_headless(
    scene: &Scene,
    camera: &Camera,
    width: u32,
    height: u32,
    mut config: ViewerConfig,
    opts: &HeadlessOptions,
) -> Result<HeadlessSummary, String> {
    let script = if let Some(ref p) = opts.script_path {
        Some(load_script(p)?)
    } else {
        None
    };

    let mut total_frames = opts.frames;
    if let Some(ref sc) = script {
        if let Some(f) = sc.frames {
            if opts.frames == 0 {
                total_frames = f;
            }
        }
        if let Some(spp) = sc.fixed_spp {
            config.fixed_spp = Some(spp);
        }
        if let Some(den) = sc.denoise {
            config.denoiser = den;
        }
        if let Some(tmp) = sc.temporal {
            config.temporal = tmp;
        }
        if let Some(rs) = sc.restir {
            config.restir = rs;
        }
        if let Some(exp) = sc.exposure {
            config.exposure_ev = exp;
        }
    }
    total_frames = total_frames.max(1);

    let fly_kfs = if script.is_none() && opts.flythrough {
        builtin_flythrough_keyframes(camera, total_frames)
    } else {
        Vec::new()
    };

    let t_setup = Instant::now();
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("no suitable GPU adapter found: {e}"))?;

    let info = adapter.get_info();
    let adapter_name = format!("{} ({:?})", info.name, info.backend);
    let adapter_limits = adapter.limits();
    let mut required_limits = wgpu::Limits::default();
    required_limits.max_storage_buffer_binding_size = adapter_limits
        .max_storage_buffer_binding_size
        .clamp(required_limits.max_storage_buffer_binding_size, 1024 * 1024 * 1024);
    required_limits.max_buffer_size = adapter_limits
        .max_buffer_size
        .clamp(required_limits.max_buffer_size, 2 * 1024 * 1024 * 1024);
    required_limits.max_texture_dimension_2d = adapter_limits
        .max_texture_dimension_2d
        .clamp(required_limits.max_texture_dimension_2d, 16384);

    let mut required_features = wgpu::Features::empty();
    if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        required_features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    let experimental_features = crate::gpu::configure_device_for_traversal(
        &adapter,
        &mut required_features,
        &mut required_limits,
    )?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("viewer-headless-device"),
        required_features,
        required_limits,
        experimental_features,
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        ..Default::default()
    }))
    .map_err(|e| format!("failed to request GPU device: {e}"))?;

    let target_format = wgpu::TextureFormat::Rgba8Unorm;
    let offscreen_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("viewer-headless-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let offscreen_view = offscreen_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let padded_bpr = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("viewer-headless-readback"),
        size: (padded_bpr as u64) * (height as u64),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let scene_label = config.scene_name.clone();
    let mut app = ViewerApp::new(
        device,
        queue,
        adapter_name,
        target_format,
        scene,
        camera,
        width,
        height,
        config,
    )?;

    eprintln!(
        "headless viewer ready: {} | {}x{} | timestamps={} | setup {:.2?}",
        app.adapter_name(),
        width,
        height,
        app.has_timestamp_queries(),
        t_setup.elapsed()
    );

    if let Some(ref dir) = opts.out_dir {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create out-dir {}: {e}", dir.display()))?;
    }
    if let Some(ref dir) = opts.pfm_dir {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create pfm-dir {}: {e}", dir.display()))?;
    }

    let mut wall_times_ms = Vec::with_capacity(total_frames);
    let mut restir_times_ms = Vec::new();
    let mut trace_times_ms = Vec::new();
    let mut temporal_times_ms = Vec::new();
    let mut denoise_times_ms = Vec::new();
    let mut mrays_samples = Vec::new();
    let mut reports = Vec::with_capacity(total_frames);
    let mut min_spp = u32::MAX;
    let mut max_spp = 0u32;
    let mut prev_ms = 16.67f64;

    for frame in 0..total_frames {
        // Apply script keyframes or built-in flythrough
        if let Some(ref sc) = script {
            if let Some((from, at, ap, exp)) = eval_keyframes(&sc.keyframes, frame, sc.smooth) {
                if app.camera_mut().set_pose(from, at) {
                    app.mark_reset();
                }
                if let Some(a) = ap {
                    if (app.camera().aperture - a).abs() > 1e-9 {
                        app.camera_mut().aperture = a;
                        app.mark_reset();
                    }
                }
                if let Some(e) = exp {
                    let cur = app.exposure_ev();
                    if (cur - e).abs() > 1e-6 {
                        app.apply_action(ViewerAction::AdjustExposure((e - cur) as f64));
                    }
                }
            }
            for ev in &sc.events {
                if ev.frame == frame {
                    match ev.kind {
                        ScriptEventKind::Action(act) => app.apply_action(act),
                        ScriptEventKind::KeyPress(k) => app.handle_key(k, true),
                        ScriptEventKind::KeyRelease(k) => app.handle_key(k, false),
                        ScriptEventKind::MouseDown(b, x, y) => {
                            app.handle_cursor_moved(x, y);
                            app.handle_mouse_button(b, true);
                        }
                        ScriptEventKind::MouseMove(x, y) => app.handle_cursor_moved(x, y),
                        ScriptEventKind::MouseUp(b) => app.handle_mouse_button(b, false),
                        ScriptEventKind::Scroll(d) => app.handle_scroll(d),
                        ScriptEventKind::SetDenoise(on) => {
                            if app.denoiser_enabled() != on {
                                app.apply_action(ViewerAction::ToggleDenoiser);
                            }
                        }
                        ScriptEventKind::SetTemporal(on) => {
                            if app.temporal_enabled() != on {
                                app.apply_action(ViewerAction::ToggleTemporal);
                            }
                        }
                        ScriptEventKind::SetRestir(on) => {
                            if app.restir_enabled() != on {
                                app.apply_action(ViewerAction::ToggleRestir);
                            }
                        }
                        ScriptEventKind::SetExposure(val) => {
                            let cur = app.exposure_ev();
                            app.apply_action(ViewerAction::AdjustExposure((val - cur) as f64));
                        }
                    }
                }
            }
        } else if !fly_kfs.is_empty() {
            if let Some((from, at, _, _)) = eval_keyframes(&fly_kfs, frame, true) {
                if app.camera_mut().set_pose(from, at) {
                    app.mark_reset();
                }
            }
        }

        // Advance any held WASD/QE inputs at simulated 60 Hz step
        app.step_inputs(1.0 / 60.0);

        let t0 = Instant::now();
        let mut report = app.render_frame(&offscreen_view, prev_ms, true);
        while report.spp_accumulated < opts.reference_spp && report.spp_this_frame > 0 {
            report = app.render_frame(&offscreen_view, prev_ms, true);
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        prev_ms = wall_ms;

        wall_times_ms.push(wall_ms);
        if let Some(gr) = report.gpu_restir_ms {
            restir_times_ms.push(gr);
        }
        if let Some(gt) = report.gpu_trace_ms {
            trace_times_ms.push(gt);
        }
        if let Some(gtemp) = report.gpu_temporal_ms {
            temporal_times_ms.push(gtemp);
        }
        if let Some(gd) = report.gpu_denoise_ms {
            denoise_times_ms.push(gd);
        }
        if report.mrays_per_sec > 0.0 {
            mrays_samples.push(report.mrays_per_sec);
        }
        min_spp = min_spp.min(report.spp_this_frame);
        max_spp = max_spp.max(report.spp_this_frame);

        if let Some(ref dir) = opts.out_dir {
            let dev = app.renderer().device();
            let q = app.renderer().queue();
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless-copy"),
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &offscreen_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            q.submit(Some(enc.finish()));
            let slice = readback_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = dev.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| format!("readback channel closed: {e}"))?
                .map_err(|e| format!("readback map failed: {e}"))?;

            let mapped = slice.get_mapped_range().unwrap();
            let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for y in 0..height as usize {
                let row = &mapped[y * (padded_bpr as usize)..y * (padded_bpr as usize) + (width as usize) * 4];
                for px in row.as_chunks::<4>().0 {
                    rgb.push(px[0]);
                    rgb.push(px[1]);
                    rgb.push(px[2]);
                }
            }
            drop(mapped);
            readback_buf.unmap();

            let out_path = dir.join(format!("frame_{frame:04}.ppm"));
            write_ppm_rgb_file(&out_path, width as usize, height as usize, &rgb)
                .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        }

        if let Some(ref pfm_dir) = opts.pfm_dir {
            let pixels = if app.denoiser_enabled() {
                app.denoiser()
                    .read_output(app.renderer().device(), app.renderer().queue())
            } else {
                app.renderer().read_image()
            };
            let out_path = pfm_dir.join(format!("frame_{frame:04}.pfm"));
            write_pfm_file(
                &out_path.to_string_lossy(),
                width as usize,
                height as usize,
                &pixels,
            )
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        }

        reports.push(report);
    }

    if let Some(ref pfm_path) = opts.pfm_out {
        let pixels = if app.denoiser_enabled() {
            app.denoiser()
                .read_output(app.renderer().device(), app.renderer().queue())
        } else {
            app.renderer().read_image()
        };
        write_pfm_file(
            &pfm_path.to_string_lossy(),
            width as usize,
            height as usize,
            &pixels,
        )
        .map_err(|e| format!("failed to write {}: {e}", pfm_path.display()))?;
    }

    // Compute steady-state stats (exclude frame 0 shader/pipeline warmup if > 1 frame)
    let eval_slice = if wall_times_ms.len() > 2 {
        &wall_times_ms[1..]
    } else {
        &wall_times_ms[..]
    };
    let avg_wall_ms = eval_slice.iter().sum::<f64>() / eval_slice.len() as f64;
    let mut sorted = eval_slice.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_wall_ms = sorted[sorted.len() / 2];
    let fps = 1000.0 / avg_wall_ms.max(0.001);

    let avg_gpu_restir_ms = if restir_times_ms.is_empty() {
        None
    } else {
        let s = if restir_times_ms.len() > 2 {
            &restir_times_ms[1..]
        } else {
            &restir_times_ms[..]
        };
        Some(s.iter().sum::<f64>() / s.len() as f64)
    };
    let avg_gpu_trace_ms = if trace_times_ms.is_empty() {
        None
    } else {
        let s = if trace_times_ms.len() > 2 {
            &trace_times_ms[1..]
        } else {
            &trace_times_ms[..]
        };
        Some(s.iter().sum::<f64>() / s.len() as f64)
    };
    let avg_gpu_temporal_ms = if temporal_times_ms.is_empty() {
        None
    } else {
        let s = if temporal_times_ms.len() > 2 {
            &temporal_times_ms[1..]
        } else {
            &temporal_times_ms[..]
        };
        Some(s.iter().sum::<f64>() / s.len() as f64)
    };
    let avg_gpu_denoise_ms = if denoise_times_ms.is_empty() {
        None
    } else {
        let s = if denoise_times_ms.len() > 2 {
            &denoise_times_ms[1..]
        } else {
            &denoise_times_ms[..]
        };
        Some(s.iter().sum::<f64>() / s.len() as f64)
    };

    // Also compute exact final Mrays/s from GPU renderer total_rays & steady wall time when static
    let avg_mrays_per_sec = if !mrays_samples.is_empty() {
        let s = if mrays_samples.len() > 2 {
            &mrays_samples[1..]
        } else {
            &mrays_samples[..]
        };
        s.iter().sum::<f64>() / s.len() as f64
    } else {
        0.0
    };

    let final_spp = reports.last().map_or(0, |r| r.spp_accumulated);
    println!(
        "headless scene={} res={}x{} frames={} spp_frame={}..{} avg_ms={:.2} median_ms={:.2} fps={:.1} gpu_restir_ms={} gpu_trace_ms={} gpu_temporal_ms={} gpu_denoise_ms={} mrays_s={:.1} final_spp={}",
        scene_label,
        width,
        height,
        total_frames,
        min_spp,
        max_spp,
        avg_wall_ms,
        median_wall_ms,
        fps,
        avg_gpu_restir_ms.map_or("n/a".to_string(), |v| format!("{v:.2}")),
        avg_gpu_trace_ms.map_or("n/a".to_string(), |v| format!("{v:.2}")),
        avg_gpu_temporal_ms.map_or("n/a".to_string(), |v| format!("{v:.2}")),
        avg_gpu_denoise_ms.map_or("n/a".to_string(), |v| format!("{v:.2}")),
        avg_mrays_per_sec,
        final_spp,
    );

    let _ = JsonValue::Null; // silence unused if needed
    Ok(HeadlessSummary {
        frames: total_frames,
        avg_wall_ms,
        median_wall_ms,
        fps,
        avg_gpu_restir_ms,
        avg_gpu_trace_ms,
        avg_gpu_temporal_ms,
        avg_gpu_denoise_ms,
        avg_mrays_per_sec,
        final_spp_accumulated: final_spp,
        min_spp_per_frame: min_spp,
        max_spp_per_frame: max_spp,
        reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3::Color;
    use crate::scene::{cornell_camera, cornell_scene, AccelMode};

    #[test]
    fn headless_verifies_accumulation_reset_denoise_and_pacing() {
        let probe = wgpu::Instance::default();
        if pollster::block_on(probe.request_adapter(&wgpu::RequestAdapterOptions::default())).is_err()
        {
            return;
        }

        let dir = std::env::temp_dir().join("rt_viewer_headless_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let script_path = dir.join("test_script.json");
        let script = r#"{
            "frames": 10,
            "fixed_spp": 1,
            "denoise": false,
            "events": [
                { "frame": 3, "type": "toggle_denoise" },
                { "frame": 5, "type": "key_down", "key": "w" },
                { "frame": 6, "type": "key_up", "key": "w" },
                { "frame": 7, "type": "integrator", "value": "nee" },
                { "frame": 9, "type": "reset" }
            ]
        }"#;
        std::fs::write(&script_path, script).unwrap();

        let frames_dir = dir.join("frames");
        let scene = cornell_scene(AccelMode::Bvh2);
        let cam = cornell_camera(16.0 / 9.0);
        let cfg = ViewerConfig {
            scene_name: "cornell".into(),
            ..ViewerConfig::default()
        };
        let opts = HeadlessOptions {
            frames: 10,
            script_path: Some(script_path),
            flythrough: false,
            out_dir: Some(frames_dir.clone()),
            pfm_out: None,
            pfm_dir: None,
            reference_spp: 0,
        };
        let summary = run_headless(&scene, &cam, 160, 90, cfg, &opts).unwrap();
        assert_eq!(summary.reports.len(), 10);

        // Frames 0..=4 stay stationary: spp accumulates 1..=5, denoise toggles ON at frame 3
        assert_eq!(summary.reports[0].spp_accumulated, 1);
        assert!(!summary.reports[0].denoiser_enabled);
        assert_eq!(summary.reports[2].spp_accumulated, 3);
        assert!(summary.reports[3].denoiser_enabled);
        assert_eq!(summary.reports[3].spp_accumulated, 4);
        assert_eq!(summary.reports[4].spp_accumulated, 5);

        // Frame 5 moves forward -> resets accumulation back to 1
        assert_eq!(summary.reports[5].spp_accumulated, 1);
        assert_eq!(summary.reports[6].spp_accumulated, 2);

        // Frame 7 switches integrator to NEE -> resets accumulation back to 1
        assert_eq!(summary.reports[7].integrator, Integrator::Nee);
        assert_eq!(summary.reports[7].spp_accumulated, 1);
        assert_eq!(summary.reports[8].spp_accumulated, 2);

        // Frame 9 resets camera & integrator -> MIS, spp = 1
        assert_eq!(summary.reports[9].integrator, Integrator::Mis);
        assert_eq!(summary.reports[9].spp_accumulated, 1);

        // Verify dumped PPM frames exist and contain non-black image data
        let ppm_bytes = std::fs::read(frames_dir.join("frame_0003.ppm")).unwrap();
        let ppm = crate::image::parse_ppm(&ppm_bytes).unwrap();
        assert_eq!((ppm.width, ppm.height), (160, 90));
        assert!(ppm.pixels.iter().any(|&b| b > 20));

        // Verify adaptive frame pacing ramps up spp_per_frame > 1 on fast cornell scene
        let pacer_opts = HeadlessOptions {
            frames: 15,
            script_path: None,
            flythrough: false,
            out_dir: None,
            pfm_out: None,
            pfm_dir: None,
            reference_spp: 0,
        };
        let pacer_cfg = ViewerConfig {
            scene_name: "cornell".into(),
            fixed_spp: None,
            max_spp_per_frame: 16,
            ..ViewerConfig::default()
        };
        let pacer_summary = run_headless(&scene, &cam, 160, 90, pacer_cfg, &pacer_opts).unwrap();
        assert!(
            pacer_summary.max_spp_per_frame > 1,
            "expected adaptive pacer to exceed 1 spp/frame, got max {}",
            pacer_summary.max_spp_per_frame
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn headless_temporal_motion_and_stop_transition() {
        let probe = wgpu::Instance::default();
        if pollster::block_on(probe.request_adapter(&wgpu::RequestAdapterOptions::default())).is_err()
        {
            return;
        }

        let dir = std::env::temp_dir().join("rt_viewer_temporal_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let script_path = dir.join("temporal_script.json");
        let script = r#"{
            "frames": 30,
            "fixed_spp": 1,
            "denoise": true,
            "temporal": true,
            "keyframes": [
                { "frame": 3, "from": [0.0, 2.5, 11.5], "at": [0.0, 2.5, 0.0] },
                { "frame": 10, "from": [1.5, 2.7, 10.5], "at": [0.0, 2.5, 0.0] }
            ]
        }"#;
        std::fs::write(&script_path, script).unwrap();

        let scene = cornell_scene(AccelMode::Bvh2);
        let cam = cornell_camera(16.0 / 9.0);
        let cfg = ViewerConfig {
            scene_name: "cornell".into(),
            denoiser: true,
            temporal: true,
            fixed_spp: Some(1),
            ..ViewerConfig::default()
        };
        let opts = HeadlessOptions {
            frames: 30,
            script_path: Some(script_path),
            flythrough: false,
            out_dir: None,
            pfm_out: None,
            pfm_dir: None,
            reference_spp: 0,
        };
        let summary = run_headless(&scene, &cam, 160, 90, cfg, &opts).unwrap();
        assert_eq!(summary.reports.len(), 30);
        // Frames 0..=3 are at the first keyframe -> accumulate 1..=4
        assert_eq!(summary.reports[3].spp_accumulated, 4);
        // Frames 4..=10 move every frame -> spp_accumulated resets to 1 each frame
        for (f, r) in summary.reports.iter().enumerate().take(11).skip(4) {
            assert_eq!(r.spp_accumulated, 1, "frame {f}");
            assert!(r.temporal_enabled);
        }
        // Frames 11..=29 stop moving -> transition seamlessly to progressive accumulation 2..=20
        for (f, r) in summary.reports.iter().enumerate().take(30).skip(11) {
            assert_eq!(r.spp_accumulated, (f - 9) as u32, "frame {f}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The light cache may speed things up, but not change how bright a room is, and a lamp
    /// that is switched off must not go on lighting the room from the cache.
    #[test]
    fn light_cache_is_faithful_and_follows_changes() {
        use crate::bsdf::Material;
        use crate::rigid::{Pose, Rotation};
        use crate::scene::{AccelMode, Sphere};
        // A closed grey room (a box seen from inside) with one lamp hanging in it.
        let grey = Material::Lambertian { albedo: Color::new(0.7, 0.7, 0.7) };
        let walls = crate::shapes::rounded_cube(2.0, 0.05, grey);
        let lamp = |power: f64| Sphere {
            center: Point::new(0.0, 1.2, 0.0),
            radius: 0.25,
            material: Material::Emissive { color: Color::new(power, power, power) },
        };
        let room = |power: f64| Scene::with_prims(
            vec![lamp(power)], walls.geoms.clone(), walls.attribs.clone(), vec![], vec![], false, AccelMode::None,
        ).into_dynamic();
        let camera = |turn: f64| {
            let r = Pose { pos: Point::default(), rot: Rotation::about(Point::new(0.0, 1.0, 0.0), turn) };
            Camera::new(r.to_world(Point::new(1.2, 0.2, 1.2)), Point::new(0.0, -0.3, 0.0), 60.0, 1.6, 0.0)
        };
        let Ok(gpu) = crate::gpu::GpuRenderer::new(&room(8.0), &camera(0.0), 8, 8) else {
            eprintln!("skipping: no GPU adapter");
            return;
        };
        let (device, queue) = (gpu.device().clone(), gpu.queue().clone());
        let (w, h) = (192u32, 120u32);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&Default::default());
        let config = ViewerConfig { denoiser: true, temporal: true, fixed_spp: Some(1), ..Default::default() };
        // Only this traversal can change a scene while it runs.
        crate::gpu::TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(crate::gpu::TraversalMode::Threaded)));
        let app = ViewerApp::new(device, queue, "test".into(), format, &room(8.0), &camera(0.0), w, h, config);
        crate::gpu::TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
        let mut app = app.unwrap();
        assert!(app.renderer().is_dynamic());
        let mean = |app: &ViewerApp| {
            let px = app.denoiser().read_output(app.renderer().device(), app.renderer().queue());
            px.iter().map(|c| (c.x + c.y + c.z) / 3.0).map(|v| v.min(2.0)).sum::<f64>() / px.len() as f64
        };
        let mut turn = 0.0;
        let mut orbit = |app: &mut ViewerApp, frames: usize| {
            for _ in 0..frames {
                turn += 0.004;
                let c = camera(turn);
                app.camera_mut().set_pose(c.origin, c.at);
                app.mark_reset();
                app.render_frame(&view, 16.0, true);
            }
        };
        orbit(&mut app, 60);
        let moving = mean(&app);
        for _ in 0..512 {
            app.render_frame(&view, 16.0, true);
        }
        let still = mean(&app);
        eprintln!("room brightness: moving {moving:.4}, at rest {still:.4}");
        assert!((moving / still - 1.0).abs() < 0.06, "moving {moving} vs at rest {still}");

        // Dim the lamp to a tenth without resetting anything, as if it had moved away.
        orbit(&mut app, 30);
        let bright = mean(&app);
        app.renderer_mut_for_test().update_spheres(&room(0.8));
        app.renderer_mut_for_test().update_lights(&room(0.8));
        let mut trace = Vec::new();
        for _ in 0..60 {
            app.move_spheres(&room(0.8), &[Point::default()]);
            orbit(&mut app, 1);
            trace.push(mean(&app) / bright);
        }
        eprintln!("brightness after 10, 20, 40 frames: {:.3} {:.3} {:.3}", trace[9], trace[19], trace[39]);
        assert!(trace[19] < 0.2, "the cache lags: {trace:?}");
        let dim = mean(&app);
        eprintln!("after dimming to 10%: {:.3}", dim / bright);
        assert!((dim / bright - 0.1).abs() < 0.03, "{dim} after {bright}");
    }

    /// Another resolution goes on from the picture at hand instead of starting from noise.
    #[test]
    fn resizing_keeps_the_picture() {
        use crate::scene::{demo_camera, demo_scene, AccelMode};
        let (scene, camera) = (demo_scene(2026, AccelMode::Bvh2), demo_camera(1.6));
        let Ok(gpu) = crate::gpu::GpuRenderer::new(&scene, &camera, 8, 8) else {
            eprintln!("skipping: no GPU adapter");
            return;
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        // Error of the first frame at the new size against the settled picture there.
        let first_frame_error = |temporal: bool| {
            let config = ViewerConfig { denoiser: true, temporal, fixed_spp: Some(1), ..Default::default() };
            let (device, queue) = (gpu.device().clone(), gpu.queue().clone());
            let mut app = ViewerApp::new(device, queue, "test".into(), format, &scene, &camera, 160, 100, config).unwrap();
            let draw = |app: &mut ViewerApp, frames: usize| -> Vec<Color> {
                let (width, height) = app.dimensions();
                let target = gpu.device().create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                for _ in 0..frames {
                    app.render_frame(&target.create_view(&Default::default()), 16.0, true);
                }
                app.denoiser().read_output(gpu.device(), gpu.queue())
            };
            draw(&mut app, 256);
            app.resize(240, 150);
            let first = draw(&mut app, 1);
            let settled = draw(&mut app, 400);
            let shown = |v: f64| v.clamp(0.0, 1.0).sqrt();
            let sq = |a: f64, b: f64| (shown(a) - shown(b)).powi(2);
            let sum: f64 = first.iter().zip(&settled).map(|(a, b)| sq(a.x, b.x) + sq(a.y, b.y) + sq(a.z, b.z)).sum();
            (sum / (3 * first.len()) as f64).sqrt()
        };
        let (kept, restarted) = (first_frame_error(true), first_frame_error(false));
        eprintln!("first frame after resizing: rmse {kept:.4}, restarting {restarted:.4}");
        assert!(kept < restarted * 0.75);
    }

    /// Reflections must slide over glossy metal as the camera moves, not stick to it.
    #[test]
    fn reflections_do_not_stick_to_glossy_surfaces() {
        use crate::scene::{AccelMode, Material, Sphere};
        // One glossy ball filling the view, reflecting one bright panel in dim surroundings.
        let ball = Sphere {
            center: Point::new(0.0, 0.0, 0.0),
            radius: 1.0,
            material: Material::Metal { albedo: Color::new(0.9, 0.9, 0.9), roughness: 0.25 },
        };
        let panel = |i: usize| (28..34).contains(&(i % 64)) && (8..22).contains(&(i / 64));
        let pixels = (0..64 * 32).map(|i| if panel(i) { Color::new(6.0, 6.0, 6.0) } else { Color::new(0.05, 0.05, 0.05) });
        let env = crate::hdr::EnvMap::from_pixels(64, 32, pixels.collect());
        let scene = Scene::with_accel(vec![ball], false, AccelMode::Bvh2).with_env(Some(std::sync::Arc::new(env)), 1.0);
        let camera = Camera::new(Point::new(-2.0, 0.3, 0.4), Point::new(0.0, 0.0, 0.0), 40.0, 1.6, 0.0);
        if crate::gpu::GpuRenderer::new(&scene, &camera, 8, 8).is_err() {
            eprintln!("skipping: no GPU adapter");
            return;
        }
        let (w, h) = (240u32, 150u32);
        let dir = std::env::temp_dir().join(format!("rt_gloss_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let render = |name: &str, temporal: bool, reference_spp: u32| {
            let out = dir.join(name);
            let config = ViewerConfig { denoiser: true, temporal, fixed_spp: Some(if temporal { 1 } else { 16 }), ..Default::default() };
            let opts = HeadlessOptions {
                frames: 13,
                script_path: None,
                flythrough: true,
                out_dir: None,
                pfm_out: Some(out.clone()),
                pfm_dir: None,
                reference_spp,
            };
            run_headless(&scene, &camera, w, h, config, &opts).unwrap();
            crate::image::parse_pfm(&std::fs::read(out).unwrap()).unwrap().pixels
        };
        let moving = render("moving.pfm", true, 0);
        let truth = render("truth.pfm", false, 1024);
        std::fs::remove_dir_all(&dir).unwrap();
        let shown = |c: [f32; 3]| crate::image::tonemap_aces_srgb(Color::new(c[0] as f64, c[1] as f64, c[2] as f64), 0.0).map(|v| v as f64 / 255.0);
        let err: f64 = moving
            .iter()
            .zip(&truth)
            .map(|(a, b)| shown(*a).iter().zip(shown(*b)).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / 3.0)
            .sum::<f64>()
            / moving.len() as f64;
        eprintln!("glossy motion rmse {:.4}", err.sqrt());
        assert!(err.sqrt() < 0.09, "rmse {}", err.sqrt());
    }

    #[test]
    fn headless_restir_accumulation_motion_and_toggle() {
        let probe = wgpu::Instance::default();
        if pollster::block_on(probe.request_adapter(&wgpu::RequestAdapterOptions::default())).is_err()
        {
            return;
        }

        let dir = std::env::temp_dir().join("rt_viewer_restir_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let script_path = dir.join("restir_script.json");
        let script = r#"{
            "frames": 12,
            "fixed_spp": 1,
            "restir": true,
            "keyframes": [
                { "frame": 3, "from": [0.0, 3.8, 13.0], "at": [0.0, 1.4, -2.0] },
                { "frame": 6, "from": [1.5, 4.0, 12.0], "at": [0.0, 1.4, -2.0] }
            ],
            "events": [
                { "frame": 8, "type": "toggle_restir" },
                { "frame": 10, "type": "set_restir", "value": true }
            ]
        }"#;
        std::fs::write(&script_path, script).unwrap();

        let pfm_path = dir.join("out.pfm");
        let scene = crate::scene::many_lights_scene(AccelMode::Bvh2);
        let cam = crate::scene::many_lights_camera(16.0 / 9.0);
        let cfg = ViewerConfig {
            scene_name: "many-lights".into(),
            restir: true,
            fixed_spp: Some(1),
            ..ViewerConfig::default()
        };
        let opts = HeadlessOptions {
            frames: 12,
            script_path: Some(script_path),
            flythrough: false,
            out_dir: None,
            pfm_out: Some(pfm_path.clone()),
            pfm_dir: None,
            reference_spp: 0,
        };
        let summary = run_headless(&scene, &cam, 128, 72, cfg, &opts).unwrap();
        assert_eq!(summary.reports.len(), 12);

        // Stationary accumulation with ReSTIR ON
        for (f, r) in summary.reports.iter().enumerate().take(4) {
            assert!(r.restir_enabled, "frame {f}");
            assert_eq!(r.spp_accumulated, (f + 1) as u32, "frame {f}");
        }
        if summary.avg_gpu_trace_ms.is_some() {
            assert!(
                summary.reports[2].gpu_restir_ms.unwrap_or(0.0) > 0.0,
                "expected gpu_restir_ms > 0 when timestamps enabled"
            );
        }

        // Camera motion resets spp_accumulated while keeping ReSTIR active
        for (f, r) in summary.reports.iter().enumerate().take(7).skip(4) {
            assert!(r.restir_enabled, "frame {f}");
            assert_eq!(r.spp_accumulated, 1, "frame {f}");
        }

        // Frame 8: toggle ReSTIR OFF -> resets accumulation
        assert!(!summary.reports[8].restir_enabled);
        assert_eq!(summary.reports[8].spp_accumulated, 1);
        assert!(summary.reports[8].gpu_restir_ms.is_none());
        assert_eq!(summary.reports[9].spp_accumulated, 2);

        // Frame 10: set ReSTIR ON -> resets accumulation
        assert!(summary.reports[10].restir_enabled);
        assert_eq!(summary.reports[10].spp_accumulated, 1);
        assert_eq!(summary.reports[11].spp_accumulated, 2);

        assert!(pfm_path.exists());
        let pfm_bytes = std::fs::read(&pfm_path).unwrap();
        let pfm = crate::image::parse_pfm(&pfm_bytes).unwrap();
        assert_eq!((pfm.width, pfm.height), (128, 72));
        let mean_lum: f64 = pfm
            .pixels
            .iter()
            .map(|p| (p[0] + p[1] + p[2]) as f64)
            .sum::<f64>()
            / (3.0 * pfm.pixels.len() as f64);
        assert!(mean_lum.is_finite() && mean_lum > 0.05, "mean_lum={mean_lum}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
