//! Reusable WGSL compute À-trous denoiser (`GpuDenoiser`) callable directly
//! on `GpuRenderer`'s accumulation + AOV buffers (zero CPU readback between
//! passes, suitable for per-frame interactive viewing) as well as standalone
//! `AovBuffers` for testing and offline parity checks.

#[cfg(not(target_arch = "wasm32"))]
use crate::denoise::AovBuffers;
use crate::denoise::DenoiseConfig;
#[cfg(not(target_arch = "wasm32"))]
use crate::vec3::Color;
use bytemuck::{Pod, Zeroable};
use std::num::NonZeroU64;

const UNIFORM_STRIDE: u64 = 256;
const MAX_ITERATIONS: usize = 16;
const UNIFORM_SLOTS: u64 = 2 + MAX_ITERATIONS as u64; // slot 0: prepare/prefilter, slots 1..=N: atrous, last: remod

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDenoiseUniforms {
    width: u32,
    height: u32,
    sample_count: u32,
    step_size: u32,
    sigma_n_sq: f32,
    sigma_z: f32,
    sigma_a_sq: f32,
    sigma_l: f32,
    firefly_threshold: f32,
    variance_is_ready: u32,
    ping_to_pong: u32,
    remod_from_pong: u32,
    detail_recovery: u32,
    _pad: [u32; 3],
}

/// Bound GPU input buffers (either `GpuRenderer`'s live accumulation/AOV buffers
/// or standalone uploaded buffers) ready for `GpuDenoiser::encode`.
pub struct DenoiseTarget {
    bind_group: wgpu::BindGroup,
}

/// Reusable GPU edge-avoiding À-trous wavelet denoiser.
pub struct GpuDenoiser {
    width: u32,
    height: u32,
    bind_group_layout: wgpu::BindGroupLayout,
    prepare_pipeline: wgpu::ComputePipeline,
    prefilter_pipeline: wgpu::ComputePipeline,
    atrous_pipeline: wgpu::ComputePipeline,
    remod_pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    ping_buf: wgpu::Buffer,
    pong_buf: wgpu::Buffer,
    depth_grad_buf: wgpu::Buffer,
    output_buf: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    readback_buf: wgpu::Buffer,
}

impl GpuDenoiser {
    /// Allocate internal ping-pong/working buffers and compile the WGSL
    /// denoiser compute pipelines for images of size `width x height`.
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::build(device, width, height, None)
    }

    /// The same denoiser for another image size, without compiling the shaders again.
    pub fn resized(&self, device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::build(device, width, height, Some(self))
    }

    fn build(device: &wgpu::Device, width: u32, height: u32, reuse: Option<&Self>) -> Self {
        assert!(width > 0 && height > 0, "denoiser dimensions must be non-zero");
        let n_px = (width as u64) * (height as u64);
        let vec4_size = n_px * 16;
        let vec2_size = n_px * 8;


        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoise-uniforms"),
            size: UNIFORM_SLOTS * UNIFORM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_rw = |label: &str, size: u64, copy_src: bool| {
            let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            if copy_src {
                usage |= wgpu::BufferUsages::COPY_SRC;
            }
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };

        let ping_buf = make_rw("denoise-ping", vec4_size, false);
        let pong_buf = make_rw("denoise-pong", vec4_size, false);
        let depth_grad_buf = make_rw("denoise-depth-grad", vec2_size, false);
        let output_buf = make_rw("denoise-output", vec4_size, true);

        #[cfg(not(target_arch = "wasm32"))]
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoise-readback"),
            size: vec4_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ro_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let uniform_size = NonZeroU64::new(std::mem::size_of::<GpuDenoiseUniforms>() as u64);
        let compile = || {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("denoise-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("denoise.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("denoise-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                ro_entry(1),
                rw_entry(2),
                rw_entry(3),
                rw_entry(4),
                rw_entry(5),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("denoise-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

            let pipelines = ["prepare_demod", "prefilter_var", "atrous_step", "remodulate"].map(make_pipeline);
            (bind_group_layout, pipelines)
        };
        let (bind_group_layout, [prepare_pipeline, prefilter_pipeline, atrous_pipeline, remod_pipeline]) = match reuse {
            Some(d) => (
                d.bind_group_layout.clone(),
                [&d.prepare_pipeline, &d.prefilter_pipeline, &d.atrous_pipeline, &d.remod_pipeline].map(Clone::clone),
            ),
            None => compile(),
        };

        Self {
            width,
            height,
            bind_group_layout,
            prepare_pipeline,
            prefilter_pipeline,
            atrous_pipeline,
            remod_pipeline,
            uniform_buf,
            ping_buf,
            pong_buf,
            depth_grad_buf,
            output_buf,
            #[cfg(not(target_arch = "wasm32"))]
            readback_buf,
        }
    }

    #[allow(dead_code)]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Output storage buffer (`array<vec4<f32>>`, linear RGB in `.xyz`, `1.0` in `.w`)
    /// so an interactive viewer can display or blit it directly without CPU readback.
    #[allow(dead_code)]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output_buf
    }

    /// Bind `GpuDenoiser` to `GpuRenderer`'s packed accumulation+AOV buffer
    /// (stride 3 `vec4<f32>` per pixel). Create once and reuse across frames.
    pub fn create_target(&self, device: &wgpu::Device, accum_buf: &wgpu::Buffer) -> DenoiseTarget {
        let uniform_size = NonZeroU64::new(std::mem::size_of::<GpuDenoiseUniforms>() as u64);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("denoise-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uniform_buf,
                        offset: 0,
                        size: uniform_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.ping_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.pong_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.depth_grad_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.output_buf.as_entire_binding(),
                },
            ],
        });
        DenoiseTarget { bind_group }
    }

    fn write_uniform_slots(
        &self,
        queue: &wgpu::Queue,
        sample_count: u32,
        cfg: &DenoiseConfig,
        variance_is_ready: bool,
    ) -> u32 {
        let iters = (cfg.iterations as usize).min(MAX_ITERATIONS);
        let firefly = cfg.firefly_threshold.map(|v| v as f32).unwrap_or(-1.0);
        let base = GpuDenoiseUniforms {
            width: self.width,
            height: self.height,
            sample_count,
            step_size: 1,
            sigma_n_sq: (cfg.sigma_normal * cfg.sigma_normal) as f32,
            sigma_z: cfg.sigma_depth as f32,
            sigma_a_sq: (cfg.sigma_albedo * cfg.sigma_albedo) as f32,
            sigma_l: cfg.sigma_luma as f32,
            firefly_threshold: firefly,
            variance_is_ready: u32::from(variance_is_ready),
            ping_to_pong: 0,
            remod_from_pong: u32::from(iters.is_multiple_of(2)),
            detail_recovery: u32::from(cfg.detail_recovery),
            _pad: [0; 3],
        };

        let mut staging = vec![0u8; (2 + iters) * UNIFORM_STRIDE as usize];
        let u_size = std::mem::size_of::<GpuDenoiseUniforms>();
        // Slot 0: prepare / prefilter / remodulate
        staging[0..u_size].copy_from_slice(bytemuck::bytes_of(&base));

        // Slots 1..=iters: each À-trous iteration
        for iter in 0..iters {
            let mut u = base;
            u.step_size = 1u32 << iter;
            // prefilter wrote `pong`; iter 0 reads `pong` -> writes `ping` (ping_to_pong = 0),
            // iter 1 reads `ping` -> writes `pong` (ping_to_pong = 1), etc.
            u.ping_to_pong = (iter % 2) as u32;
            let off = (iter + 1) * UNIFORM_STRIDE as usize;
            staging[off..off + u_size].copy_from_slice(bytemuck::bytes_of(&u));
        }

        queue.write_buffer(&self.uniform_buf, 0, &staging);
        iters as u32
    }

    /// Encode all denoiser passes (`prepare_demod` -> `prefilter_var` -> N x `atrous_step` -> `remodulate`)
    /// into an existing `CommandEncoder` (zero CPU readback).
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        target: &DenoiseTarget,
        sample_count: u32,
        cfg: &DenoiseConfig,
        variance_is_ready: bool,
    ) {
        self.encode_with_timestamps(encoder, queue, target, sample_count, cfg, variance_is_ready, None);
    }

    /// Same as `encode`, with optional GPU timestamp writes around the denoiser compute pass.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_timestamps(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        target: &DenoiseTarget,
        sample_count: u32,
        cfg: &DenoiseConfig,
        variance_is_ready: bool,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let iters = self.write_uniform_slots(queue, sample_count, cfg, variance_is_ready);
        let wg_x = self.width.div_ceil(8);
        let wg_y = self.height.div_ceil(8);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("denoise-pass"),
            timestamp_writes,
        });

        pass.set_pipeline(&self.prepare_pipeline);
        pass.set_bind_group(0, &target.bind_group, &[0]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        pass.set_pipeline(&self.prefilter_pipeline);
        pass.set_bind_group(0, &target.bind_group, &[0]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        pass.set_pipeline(&self.atrous_pipeline);
        for iter in 0..iters {
            let offset = (iter + 1) * UNIFORM_STRIDE as u32;
            pass.set_bind_group(0, &target.bind_group, &[offset]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        pass.set_pipeline(&self.remod_pipeline);
        pass.set_bind_group(0, &target.bind_group, &[0]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Execute the denoiser on `target` and wait for GPU completion.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &DenoiseTarget,
        sample_count: u32,
        cfg: &DenoiseConfig,
        variance_is_ready: bool,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("denoise-encoder"),
        });
        self.encode(
            &mut encoder,
            queue,
            target,
            sample_count,
            cfg,
            variance_is_ready,
        );
        queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Read back the denoised linear RGB image from `output_buf`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_output(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Color> {
        pollster::block_on(self.read_output_async(device, queue))
    }

    /// Async readback of the denoised linear RGB image.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn read_output_async(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Color> {
        let size = (self.width as u64) * (self.height as u64) * 16;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("denoise-readback-encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.output_buf, 0, &self.readback_buf, 0, size);
        queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("GPU denoise readback channel closed")
            .expect("failed to map GPU denoise readback buffer");

        let data = slice
            .get_mapped_range()
            .expect("failed to map GPU denoise readback range");
        let raw: &[[f32; 4]] = bytemuck::cast_slice(&data);
        let pixels = raw
            .iter()
            .map(|p| Color::new(p[0] as f64, p[1] as f64, p[2] as f64))
            .collect();
        drop(data);
        self.readback_buf.unmap();
        pixels
    }

    /// Upload standalone `AovBuffers`, run the GPU denoiser, and read back the
    /// denoised pixels (used for CPU-vs-GPU numerical equivalence tests).
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(dead_code)]
    pub fn denoise_aovs(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        aovs: &AovBuffers,
        cfg: &DenoiseConfig,
    ) -> Vec<Color> {
        assert_eq!(aovs.width as u32, self.width);
        assert_eq!(aovs.height as u32, self.height);

        let n_px = (self.width as usize) * (self.height as usize);
        let mut packed = Vec::with_capacity(n_px * 3);
        for i in 0..n_px {
            let c = aovs.color[i];
            let a = aovs.albedo[i];
            let n = aovs.normal[i];
            packed.push([c.x as f32, c.y as f32, c.z as f32, aovs.variance[i] as f32]);
            packed.push([a.x as f32, a.y as f32, a.z as f32, aovs.depth[i] as f32]);
            packed.push([n.x as f32, n.y as f32, n.z as f32, 0.0]);
        }

        let bytes = bytemuck::cast_slice(&packed);
        let accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("standalone-accum"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&accum_buf, 0, bytes);

        let target = self.create_target(device, &accum_buf);
        self.run(device, queue, &target, 1, cfg, true);
        self.read_output(device, queue)
    }
}
