//! Native `winit` desktop window glue around the platform-independent `ViewerApp`.

use crate::image::{tonemap_aces_srgb, write_pfm_file, write_ppm_rgb_file};
use crate::scene::{Camera, Scene};
use crate::viewer::app::{ViewerApp, ViewerConfig};
use crate::viewer::camera::{Key, MouseButton};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton as WinitMouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

fn map_keycode(code: KeyCode) -> Option<Key> {
    match code {
        KeyCode::KeyW => Some(Key::W),
        KeyCode::KeyA => Some(Key::A),
        KeyCode::KeyS => Some(Key::S),
        KeyCode::KeyD => Some(Key::D),
        KeyCode::KeyQ => Some(Key::Q),
        KeyCode::KeyE => Some(Key::E),
        KeyCode::KeyO => Some(Key::O),
        KeyCode::KeyF => Some(Key::F),
        KeyCode::KeyT => Some(Key::T),
        KeyCode::KeyL => Some(Key::L),
        KeyCode::Digit1 | KeyCode::Numpad1 => Some(Key::Key1),
        KeyCode::Digit2 | KeyCode::Numpad2 => Some(Key::Key2),
        KeyCode::Digit3 | KeyCode::Numpad3 => Some(Key::Key3),
        KeyCode::Equal | KeyCode::NumpadAdd => Some(Key::Plus),
        KeyCode::Minus | KeyCode::NumpadSubtract => Some(Key::Minus),
        KeyCode::BracketLeft => Some(Key::BracketLeft),
        KeyCode::BracketRight => Some(Key::BracketRight),
        KeyCode::KeyP => Some(Key::P),
        KeyCode::KeyR => Some(Key::R),
        _ => None,
    }
}

struct NativeWindowState<'a> {
    window: Arc<Window>,
    surface: wgpu::Surface<'a>,
    surface_config: wgpu::SurfaceConfiguration,
    app: ViewerApp,
    last_frame: Instant,
    last_title_update: Instant,
    screenshot_counter: usize,
}

struct NativeViewerHandler {
    scene: Scene,
    initial_camera: Camera,
    width: u32,
    height: u32,
    config: ViewerConfig,
    state: Option<NativeWindowState<'static>>,
    error: Option<String>,
}

impl NativeViewerHandler {
    fn save_screenshot(&mut self) {
        let Some(ref mut st) = self.state else {
            return;
        };
        let (w, h) = st.app.dimensions();
        let linear = if st.app.denoiser_enabled() {
            st.app
                .denoiser()
                .read_output(st.app.renderer().device(), st.app.renderer().queue())
        } else {
            st.app.renderer().read_image()
        };

        let idx = st.screenshot_counter;
        st.screenshot_counter += 1;
        let pfm_name = format!("screenshot_{idx:04}.pfm");
        let ppm_name = format!("screenshot_{idx:04}.ppm");
        if let Err(e) = write_pfm_file(&pfm_name, w as usize, h as usize, &linear) {
            eprintln!("failed to write {pfm_name}: {e}");
        }
        let exp = st.app.exposure_ev() as f64;
        let mut rgb = Vec::with_capacity(linear.len() * 3);
        for c in &linear {
            rgb.extend_from_slice(&tonemap_aces_srgb(*c, exp));
        }
        if let Err(e) = write_ppm_rgb_file(Path::new(&ppm_name), w as usize, h as usize, &rgb) {
            eprintln!("failed to write {ppm_name}: {e}");
        } else {
            eprintln!(
                "saved screenshot {} + {} ({} spp, denoise={})",
                pfm_name,
                ppm_name,
                st.app.renderer().total_samples(),
                st.app.denoiser_enabled()
            );
        }
    }
}

impl ApplicationHandler for NativeViewerHandler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(format!("raytracer-rs | {}", self.config.scene_name))
            .with_inner_size(winit::dpi::LogicalSize::new(self.width, self.height));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("failed to create viewer window"),
        );

        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("failed to create wgpu surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("no suitable GPU adapter found for window surface");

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
        let experimental_features = match crate::gpu::configure_device_for_traversal(
            &adapter,
            &mut required_features,
            &mut required_limits,
        ) {
            Ok(ef) => ef,
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
                return;
            }
        };

        let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("viewer-native-device"),
            required_features,
            required_limits,
            experimental_features,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            ..Default::default()
        })) {
            Ok(dq) => dq,
            Err(e) => {
                self.error = Some(format!("failed to request GPU device: {e}"));
                event_loop.exit();
                return;
            }
        };

        let size = window.inner_size();
        let w = size.width.max(1);
        let h = size.height.max(1);
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb))
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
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

        let app = ViewerApp::new(
            device,
            queue,
            adapter_name,
            format,
            &self.scene,
            &self.initial_camera,
            w,
            h,
            self.config.clone(),
        )
        .expect("failed to initialize ViewerApp");

        window.request_redraw();
        let now = Instant::now();
        self.state = Some(NativeWindowState {
            window,
            surface,
            surface_config,
            app,
            last_frame: now,
            last_title_update: now,
            screenshot_counter: 0,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(ref mut st) = self.state else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                let w = size.width.max(1);
                let h = size.height.max(1);
                st.surface_config.width = w;
                st.surface_config.height = h;
                st.surface
                    .configure(st.app.renderer().device(), &st.surface_config);
                st.app.resize(w, h);
            }
            WindowEvent::KeyboardInput { event: kev, .. } => {
                let pressed = kev.state == ElementState::Pressed;
                if let PhysicalKey::Code(KeyCode::Escape) = kev.physical_key {
                    if pressed {
                        event_loop.exit();
                        return;
                    }
                }
                if let PhysicalKey::Code(code) = kev.physical_key {
                    if let Some(k) = map_keycode(code) {
                        st.app.handle_key(k, pressed);
                    }
                }
            }
            WindowEvent::MouseInput { button, state, .. } => {
                let btn = match button {
                    WinitMouseButton::Left => Some(MouseButton::Left),
                    WinitMouseButton::Right => Some(MouseButton::Right),
                    WinitMouseButton::Middle => Some(MouseButton::Middle),
                    _ => None,
                };
                if let Some(b) = btn {
                    st.app.handle_mouse_button(b, state == ElementState::Pressed);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                st.app.handle_cursor_moved(position.x, position.y);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(pos) => pos.y / 40.0,
                };
                st.app.handle_scroll(lines);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt_secs = (now - st.last_frame).as_secs_f64().clamp(0.0001, 0.25);
                st.last_frame = now;
                st.app.step_inputs(dt_secs);

                let frame = match st.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f) => f,
                    wgpu::CurrentSurfaceTexture::Suboptimal(f) => {
                        st.surface
                            .configure(st.app.renderer().device(), &st.surface_config);
                        f
                    }
                    wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                        st.surface
                            .configure(st.app.renderer().device(), &st.surface_config);
                        st.window.request_redraw();
                        return;
                    }
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded => {
                        st.window.request_redraw();
                        return;
                    }
                    _ => {
                        event_loop.exit();
                        return;
                    }
                };
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let report = st.app.render_frame(&view, dt_secs * 1000.0, false);
                drop(view);
                st.app.renderer().queue().present(frame);

                if now.duration_since(st.last_title_update).as_secs_f64() >= 0.1 {
                    st.window.set_title(&report.window_title);
                    st.last_title_update = now;
                }

                let take_shot = st.app.take_screenshot_request();
                st.window.request_redraw();
                if take_shot {
                    self.save_screenshot();
                }
            }
            _ => {}
        }
    }
}

pub fn run_windowed(
    scene: Scene,
    initial_camera: Camera,
    width: u32,
    height: u32,
    config: ViewerConfig,
) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("failed to create event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut handler = NativeViewerHandler {
        scene,
        initial_camera,
        width,
        height,
        config,
        state: None,
        error: None,
    };
    event_loop
        .run_app(&mut handler)
        .map_err(|e| format!("event loop error: {e}"))?;
    if let Some(err) = handler.error {
        return Err(err);
    }
    Ok(())
}
