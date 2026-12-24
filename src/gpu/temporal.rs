//! WGSL compute SVGF-style temporal reprojection and accumulation pass (`GpuTemporal`).
//!
//! Reprojects the previous frame's history (color, luminance moments, normal, depth,
//! mesh/material ID, and history length) into the current frame using the current
//! primary-hit depth/direction and previous frame's camera, rejecting disocclusions
//! and blending via exponential moving average. Uses at most 4 storage buffers per
//! dispatch (well within WebGPU's 8-storage-buffer limit) and supports banded
//! dispatch for large frames.

use crate::scene::Camera;
use bytemuck::{Pod, Zeroable};

/// Maximum pixels per temporal compute dispatch before horizontal banding kicks in.
const MAX_PIXELS_PER_DISPATCH: u32 = 1 << 20;
const MAX_BANDS: u32 = 4096;

#[derive(Clone, Copy, Debug)]
pub struct TemporalConfig {
    /// Minimum EMA blend weight for new samples (effective max history ~ `1 / alpha_min`).
    pub alpha_min: f32,
    /// Maximum tracked per-pixel history length.
    pub max_history_len: f32,
    /// Optional 3x3 bilateral neighborhood color clamping multiplier (`<= 0.0` disables).
    pub clamp_sigma: f32,
    /// Normal dot-product threshold for disocclusion rejection.
    pub normal_threshold: f32,
    /// Minimum bilateral normal/depth/albedo sigmas for spatial variance fallback.
    pub sigma_normal: f32,
    pub sigma_depth: f32,
    pub sigma_albedo: f32,
}

impl Default for TemporalConfig {
    fn default() -> Self {
        Self {
            alpha_min: 0.12,
            max_history_len: 32.0,
            clamp_sigma: 0.0,
            normal_threshold: 0.8,
            sigma_normal: 0.2,
            sigma_depth: 1.0,
            sigma_albedo: 0.2,
        }
    }
}

/// Most spheres with individual motion vectors.
/// (`PROP_BASE` in temporal.wgsl: the moving meshes follow.)
const MAX_MOTION: usize = 1024;
const MAX_PROP_MOTION: usize = 32;

/// Camera parameters needed for 3D world-space <-> pixel reprojection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalCamera {
    pub origin: [f32; 3],
    pub lower_left: [f32; 3],
    pub horizontal: [f32; 3],
    pub vertical: [f32; 3],
}

impl TemporalCamera {
    pub fn from_camera(cam: &Camera) -> Self {
        Self {
            origin: [cam.origin.x as f32, cam.origin.y as f32, cam.origin.z as f32],
            lower_left: [
                cam.lower_left.x as f32,
                cam.lower_left.y as f32,
                cam.lower_left.z as f32,
            ],
            horizontal: [
                cam.horizontal.x as f32,
                cam.horizontal.y as f32,
                cam.horizontal.z as f32,
            ],
            vertical: [
                cam.vertical.x as f32,
                cam.vertical.y as f32,
                cam.vertical.z as f32,
            ],
        }
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Compute the unit ray direction through the center of pixel `(px, py)` (top-to-bottom).
pub fn pixel_ray_dir(cam: &TemporalCamera, px: u32, py: u32, width: u32, height: u32) -> [f32; 3] {
    let s = (px as f32 + 0.5) / width as f32;
    let t = ((height - 1 - py) as f32 + 0.5) / height as f32;
    let v = sub3(
        add3(
            add3(cam.lower_left, mul3(cam.horizontal, s)),
            mul3(cam.vertical, t),
        ),
        cam.origin,
    );
    normalize3(v)
}

/// Project a 3D vector `d` (`world_pos - prev_origin` or `sky_dir`) onto `prev_cam`'s pixel space.
/// Returns `None` if behind the camera (`k <= 1e-6`).
pub fn project_vector_to_prev(
    d: [f32; 3],
    prev_cam: &TemporalCamera,
    width: u32,
    height: u32,
) -> Option<(f32, f32)> {
    let center = add3(
        add3(
            sub3(prev_cam.lower_left, prev_cam.origin),
            mul3(prev_cam.horizontal, 0.5),
        ),
        mul3(prev_cam.vertical, 0.5),
    );
    let denom_c = dot3(center, center);
    if denom_c <= 1e-20 {
        return None;
    }
    let k = dot3(d, center) / denom_c;
    if k <= 1e-6 {
        return None;
    }
    let h2 = dot3(prev_cam.horizontal, prev_cam.horizontal).max(1e-20);
    let v2 = dot3(prev_cam.vertical, prev_cam.vertical).max(1e-20);
    let prev_s = 0.5 + (dot3(d, prev_cam.horizontal) / h2) / k;
    let prev_t = 0.5 + (dot3(d, prev_cam.vertical) / v2) / k;
    let prev_px = prev_s * width as f32 - 0.5;
    let prev_py = height as f32 - 0.5 - prev_t * height as f32;
    Some((prev_px, prev_py))
}

/// Reproject a geometry pixel `(px, py)` with depth `curr_depth > 0` from `curr_cam` into `prev_cam`.
/// Returns `Some((prev_px, prev_py, expected_prev_depth))`, or `None` if behind `prev_cam`.
pub fn reproject_pixel_geom(
    px: u32,
    py: u32,
    curr_depth: f32,
    curr_cam: &TemporalCamera,
    prev_cam: &TemporalCamera,
    width: u32,
    height: u32,
) -> Option<(f32, f32, f32)> {
    let dir = pixel_ray_dir(curr_cam, px, py, width, height);
    let world_pos = add3(curr_cam.origin, mul3(dir, curr_depth));
    let proj_vec = sub3(world_pos, prev_cam.origin);
    let expected_prev_depth = len3(proj_vec);
    let (prev_px, prev_py) = project_vector_to_prev(proj_vec, prev_cam, width, height)?;
    Some((prev_px, prev_py, expected_prev_depth))
}

/// Reproject a sky pixel (`curr_depth == 0`) by direction into `prev_cam`.
pub fn reproject_pixel_sky(
    px: u32,
    py: u32,
    curr_cam: &TemporalCamera,
    prev_cam: &TemporalCamera,
    width: u32,
    height: u32,
) -> Option<(f32, f32)> {
    let dir = pixel_ray_dir(curr_cam, px, py, width, height);
    project_vector_to_prev(dir, prev_cam, width, height)
}

/// Reference disocclusion consistency test matching `temporal.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn is_tap_consistent(
    curr_depth: f32,
    curr_normal: [f32; 3],
    curr_mesh_id: f32,
    curr_ray_dir: [f32; 3],
    expected_prev_depth: f32,
    prev_depth: f32,
    prev_normal: [f32; 3],
    prev_mesh_id: f32,
    prev_hist_len: f32,
    normal_threshold: f32,
) -> bool {
    if prev_hist_len <= 0.0 {
        return false;
    }
    let is_geom = curr_depth > 0.0;
    let prev_is_geom = prev_depth > 0.0;
    if is_geom != prev_is_geom {
        return false;
    }
    if !is_geom {
        return true;
    }
    if (curr_mesh_id - prev_mesh_id).abs() > 0.5 {
        return false;
    }
    if dot3(curr_normal, prev_normal) < normal_threshold {
        return false;
    }
    let ndotv = dot3(curr_ray_dir, curr_normal).abs().max(0.1);
    let depth_tol = expected_prev_depth * (0.05 / ndotv).clamp(0.05, 0.35) + 1e-3;
    (expected_prev_depth - prev_depth).abs() <= depth_tol
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTemporalUniforms {
    curr_origin: [f32; 4],
    curr_lower_left: [f32; 4],
    curr_horizontal: [f32; 4],
    curr_vertical: [f32; 4],
    prev_origin: [f32; 4],
    prev_lower_left: [f32; 4],
    prev_horizontal: [f32; 4],
    prev_vertical: [f32; 4],
    width: u32,
    height: u32,
    sample_count: u32,
    row_offset: u32,
    alpha_min: f32,
    max_history_len: f32,
    clamp_sigma: f32,
    blend_to_accum: f32,
    sigma_n_sq: f32,
    sigma_z: f32,
    sigma_a_sq: f32,
    motion_count: u32,
    camera_still: u32,
    prop_count: u32,
    old_size: [u32; 2],
}

fn band_rows(width: u32, height: u32, max_pixels: u32) -> u32 {
    let rows = (max_pixels / width.max(1)).max(4) / 4 * 4;
    rows.min(height.div_ceil(4) * 4).max(4)
}

/// Reusable GPU SVGF-style temporal reprojection & accumulation pass.
pub struct GpuTemporal {
    width: u32,
    height: u32,
    bind_group_layout: wgpu::BindGroupLayout,
    seed_pipeline: wgpu::ComputePipeline,
    reproject_pipeline: wgpu::ComputePipeline,
    transition_pipeline: wgpu::ComputePipeline,
    taa_pipeline: wgpu::ComputePipeline,
    resample_pipeline: wgpu::ComputePipeline,
    /// The resolved image of the last two frames, and which one is written next.
    taa_bufs: [wgpu::Buffer; 2],
    taa_idx: usize,
    /// Set by `attach_image`: the denoised image to smooth, in place.
    taa_image: Option<(wgpu::Buffer, [wgpu::BindGroup; 2])>,
    uniform_buf: wgpu::Buffer,
    band_offsets_buf: wgpu::Buffer,
    history_bufs: [wgpu::Buffer; 2],
    temporal_accum_buf: wgpu::Buffer,
    bind_groups: [wgpu::BindGroup; 2],
    motion_buf: wgpu::Buffer,
    motion_count: u32,
    prop_count: u32,
    curr_idx: usize,
    max_pixels_per_dispatch: u32,
}

impl GpuTemporal {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, raw_accum_buf: &wgpu::Buffer) -> Self {
        Self::build(device, width, height, raw_accum_buf, None)
    }

    /// The same pass for another image size, without compiling the shaders again.
    pub fn resized(&self, device: &wgpu::Device, width: u32, height: u32, raw_accum_buf: &wgpu::Buffer) -> Self {
        Self::build(device, width, height, raw_accum_buf, Some(self))
    }

    fn build(device: &wgpu::Device, width: u32, height: u32, raw_accum_buf: &wgpu::Buffer, reuse: Option<&Self>) -> Self {
        assert!(width > 0 && height > 0, "temporal dimensions must be non-zero");
        let n_px = (width as u64) * (height as u64);
        let buf_size = n_px * 48; // 3 x vec4<f32> per pixel


        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("temporal-uniforms"),
            size: std::mem::size_of::<GpuTemporalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let band_offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("temporal-band-offsets"),
            size: MAX_BANDS as u64 * 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_buf = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: if label.starts_with("taa") { n_px * 16 } else { buf_size },
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let history_bufs = [make_buf("temporal-history-0"), make_buf("temporal-history-1")];
        let temporal_accum_buf = make_buf("temporal-accum");
        let taa_bufs = [make_buf("taa-0"), make_buf("taa-1")];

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

        let compile = || {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("temporal-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("temporal.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("temporal-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                ro_entry(1),
                ro_entry(2),
                rw_entry(3),
                rw_entry(4),
                ro_entry(5),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("temporal-pl"),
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

            let pipelines = ["seed_history", "reproject_temporal", "transition_still", "resolve_taa", "resample_history"].map(make_pipeline);
            (bind_group_layout, pipelines)
        };
        let (bind_group_layout, [seed_pipeline, reproject_pipeline, transition_pipeline, taa_pipeline, resample_pipeline]) = match reuse {
            Some(t) => (
                t.bind_group_layout.clone(),
                [&t.seed_pipeline, &t.reproject_pipeline, &t.transition_pipeline, &t.taa_pipeline, &t.resample_pipeline].map(Clone::clone),
            ),
            None => compile(),
        };

        let motion_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("temporal-sphere-motion"),
            size: (MAX_MOTION + MAX_PROP_MOTION * 4) as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_groups = [
            Self::make_bind_group(
                device,
                &bind_group_layout,
                &uniform_buf,
                raw_accum_buf,
                &history_bufs[1],
                &history_bufs[0],
                &temporal_accum_buf,
                &motion_buf,
            ),
            Self::make_bind_group(
                device,
                &bind_group_layout,
                &uniform_buf,
                raw_accum_buf,
                &history_bufs[0],
                &history_bufs[1],
                &temporal_accum_buf,
                &motion_buf,
            ),
        ];

        Self {
            width,
            height,
            bind_group_layout,
            seed_pipeline,
            reproject_pipeline,
            transition_pipeline,
            taa_pipeline,
            resample_pipeline,
            taa_bufs,
            taa_idx: 0,
            taa_image: None,
            uniform_buf,
            band_offsets_buf,
            history_bufs,
            temporal_accum_buf,
            bind_groups,
            motion_buf,
            motion_count: 0,
            prop_count: 0,
            curr_idx: 0,
            max_pixels_per_dispatch: MAX_PIXELS_PER_DISPATCH,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        raw_accum_buf: &wgpu::Buffer,
        history_prev: &wgpu::Buffer,
        history_curr: &wgpu::Buffer,
        temporal_accum_buf: &wgpu::Buffer,
        motion_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("temporal-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: raw_accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: history_prev.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: history_curr.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: temporal_accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: motion_buf.as_entire_binding(),
                },
            ],
        })
    }

    pub fn temporal_accum_buffer(&self) -> &wgpu::Buffer {
        &self.temporal_accum_buf
    }

    #[allow(dead_code)]
    pub fn current_history_buffer(&self) -> &wgpu::Buffer {
        &self.history_bufs[1 - self.curr_idx]
    }

    #[allow(dead_code)]
    pub fn set_max_pixels_per_dispatch(&mut self, pixels: u32) {
        self.max_pixels_per_dispatch = pixels.max(4);
    }

    pub fn encode_clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.history_bufs[0], 0, None);
        encoder.clear_buffer(&self.history_bufs[1], 0, None);
        self.taa_bufs.iter().for_each(|b| encoder.clear_buffer(b, 0, None));
    }

    #[allow(clippy::too_many_arguments)]
    /// Displacement (previous minus current centre) of each sphere since the last frame, so
    /// history follows moving objects. An empty slice means nothing moved.
    pub fn set_sphere_motion(&mut self, queue: &wgpu::Queue, motion: &[[f32; 4]]) {
        let motion = &motion[..motion.len().min(MAX_MOTION)];
        self.motion_count = motion.len() as u32;
        if !motion.is_empty() {
            queue.write_buffer(&self.motion_buf, 0, bytemuck::cast_slice(motion));
        }
    }

    /// The same for meshes: first and last material record, pose now and pose at the last frame.
    pub fn set_prop_motion(&mut self, queue: &wgpu::Queue, moved: &[((u32, u32), crate::rigid::Pose, crate::rigid::Pose)]) {
        let moved = &moved[..moved.len().min(MAX_PROP_MOTION)];
        self.prop_count = moved.len() as u32;
        let mut data: Vec<[f32; 4]> = Vec::with_capacity(moved.len() * 4);
        for ((first, last), now, before) in moved {
            let turn = before.rot.after(&now.rot.inverse());
            let shift = before.pos - turn.apply(now.pos);
            let axes = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
                .map(|(x, y, z)| turn.apply(crate::vec3::Vec3::new(x, y, z)));
            data.push([*first as f32, *last as f32, 0.0, 0.0]);
            for row in 0..3 {
                data.push([axes[0].get(row) as f32, axes[1].get(row) as f32, axes[2].get(row) as f32, shift.get(row) as f32]);
            }
        }
        if !data.is_empty() {
            queue.write_buffer(&self.motion_buf, MAX_MOTION as u64 * 16, bytemuck::cast_slice(&data));
        }
    }

    fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        curr_cam: &Camera,
        prev_cam: &Camera,
        sample_count: u32,
        blend_to_accum: f32,
        cfg: &TemporalConfig,
    ) {
        let c = TemporalCamera::from_camera(curr_cam);
        let p = TemporalCamera::from_camera(prev_cam);
        let u = GpuTemporalUniforms {
            curr_origin: [c.origin[0], c.origin[1], c.origin[2], 0.0],
            curr_lower_left: [c.lower_left[0], c.lower_left[1], c.lower_left[2], 0.0],
            curr_horizontal: [c.horizontal[0], c.horizontal[1], c.horizontal[2], 0.0],
            curr_vertical: [c.vertical[0], c.vertical[1], c.vertical[2], 0.0],
            prev_origin: [p.origin[0], p.origin[1], p.origin[2], 0.0],
            prev_lower_left: [p.lower_left[0], p.lower_left[1], p.lower_left[2], 0.0],
            prev_horizontal: [p.horizontal[0], p.horizontal[1], p.horizontal[2], 0.0],
            prev_vertical: [p.vertical[0], p.vertical[1], p.vertical[2], 0.0],
            width: self.width,
            height: self.height,
            sample_count: sample_count.max(1),
            row_offset: 0,
            alpha_min: cfg.alpha_min,
            max_history_len: cfg.max_history_len,
            clamp_sigma: cfg.clamp_sigma,
            blend_to_accum,
            sigma_n_sq: cfg.sigma_normal * cfg.sigma_normal,
            sigma_z: cfg.sigma_depth,
            sigma_a_sq: cfg.sigma_albedo * cfg.sigma_albedo,
            motion_count: self.motion_count,
            camera_still: u32::from(c == p),
            prop_count: self.prop_count,
            old_size: [0; 2],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    fn dispatch_banded(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        label: &str,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let rows = band_rows(self.width, self.height, self.max_pixels_per_dispatch);
        let bands = self.height.div_ceil(rows).min(MAX_BANDS);
        let offsets: Vec<u32> = (0..bands).map(|b| b * rows).collect();
        queue.write_buffer(&self.band_offsets_buf, 0, bytemuck::cast_slice(&offsets));
        let row_dst_offset = std::mem::offset_of!(GpuTemporalUniforms, row_offset) as u64;
        let wg_x = self.width.div_ceil(8);

        for b in 0..bands {
            encoder.copy_buffer_to_buffer(
                &self.band_offsets_buf,
                b as u64 * 4,
                &self.uniform_buf,
                row_dst_offset,
                4,
            );
            let band_h = rows.min(self.height - b * rows);
            let first = b == 0;
            let last = b + 1 == bands;
            let ts = timestamp_writes.as_ref().and_then(|t| {
                let begin = if first { t.beginning_of_pass_write_index } else { None };
                let end = if last { t.end_of_pass_write_index } else { None };
                (begin.is_some() || end.is_some()).then_some(wgpu::ComputePassTimestampWrites {
                    query_set: t.query_set,
                    beginning_of_pass_write_index: begin,
                    end_of_pass_write_index: end,
                })
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: ts,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(wg_x, band_h.div_ceil(4), 1);
        }
    }

    /// Snapshot `raw_accum` (with `sample_count` samples) into `history_prev` for the upcoming reproject pass.
    pub fn encode_seed(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        cam: &Camera,
        sample_count: u32,
        cfg: &TemporalConfig,
    ) {
        self.write_uniforms(queue, cam, cam, sample_count, 0.0, cfg);
        self.dispatch_banded(
            encoder,
            queue,
            &self.seed_pipeline,
            &self.bind_groups[self.curr_idx],
            "temporal-seed",
            None,
        );
        self.curr_idx = 1 - self.curr_idx;
    }

    /// Reproject `history_prev` into the current frame, blend with `raw_accum`, and write `temporal_accum`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_reproject(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        curr_cam: &Camera,
        prev_cam: &Camera,
        sample_count: u32,
        cfg: &TemporalConfig,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.write_uniforms(queue, curr_cam, prev_cam, sample_count, 0.0, cfg);
        self.dispatch_banded(
            encoder,
            queue,
            &self.reproject_pipeline,
            &self.bind_groups[self.curr_idx],
            "temporal-reproject",
            timestamp_writes,
        );
        self.curr_idx = 1 - self.curr_idx;
    }

    /// Cross-fade `history_prev` with growing stationary `raw_accum` (`blend_to_accum` in `0..1`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_transition(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        cam: &Camera,
        sample_count: u32,
        blend_to_accum: f32,
        cfg: &TemporalConfig,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.write_uniforms(queue, cam, cam, sample_count, blend_to_accum, cfg);
        self.dispatch_banded(
            encoder,
            queue,
            &self.transition_pipeline,
            &self.bind_groups[self.curr_idx],
            "temporal-transition",
            timestamp_writes,
        );
    }

    /// The image `encode_taa` works on, one `vec4<f32>` per pixel (the denoiser's output).
    pub fn attach_image(&mut self, device: &wgpu::Device, raw_accum_buf: &wgpu::Buffer, image: &wgpu::Buffer) {
        let bind = |prev: usize, curr: usize| {
            Self::make_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buf,
                raw_accum_buf,
                &self.taa_bufs[prev],
                &self.taa_bufs[curr],
                image,
                &self.motion_buf,
            )
        };
        self.taa_image = Some((image.clone(), [bind(1, 0), bind(0, 1)]));
    }

    /// Start `encode_taa`'s history from the image as it is now, i.e. the previous frame's.
    pub fn encode_taa_seed(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some((image, _)) = &self.taa_image {
            encoder.copy_buffer_to_buffer(image, 0, &self.taa_bufs[1 - self.taa_idx], 0, image.size());
        }
    }

    /// Start from the picture of another resolution: its accumulation (`samples` per pixel) and
    /// the image shown. The next frame can then go on as if nothing had happened.
    #[allow(clippy::too_many_arguments)]
    pub fn carry_over(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        old_size: (u32, u32),
        old_accum: &wgpu::Buffer,
        old_image: &wgpu::Buffer,
        samples: u32,
        cam: &Camera,
        cfg: &TemporalConfig,
    ) {
        self.write_uniforms(queue, cam, cam, samples, 0.0, cfg);
        let offset = std::mem::offset_of!(GpuTemporalUniforms, old_size) as u64;
        queue.write_buffer(&self.uniform_buf, offset, bytemuck::cast_slice(&[old_size.0, old_size.1]));
        // Into the buffers that the next pass reads as the previous frame.
        let bind_group = Self::make_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform_buf,
            old_accum,
            old_image,
            &self.history_bufs[1 - self.curr_idx],
            &self.taa_bufs[1 - self.taa_idx],
            &self.motion_buf,
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("carry-over") });
        self.dispatch_banded(&mut encoder, queue, &self.resample_pipeline, &bind_group, "resample", None);
        queue.submit(Some(encoder.finish()));
    }

    /// Temporal anti-aliasing of the attached image, in place. Uses the cameras of the
    /// `encode_reproject` or `encode_transition` call in the same command encoder.
    pub fn encode_taa(&mut self, encoder: &mut wgpu::CommandEncoder, queue: &wgpu::Queue) {
        let Some((image, bind_groups)) = &self.taa_image else { return };
        self.dispatch_banded(encoder, queue, &self.taa_pipeline, &bind_groups[self.taa_idx], "taa", None);
        encoder.copy_buffer_to_buffer(&self.taa_bufs[self.taa_idx], 0, image, 0, image.size());
        self.taa_idx = 1 - self.taa_idx;
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn read_history(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        let size = (self.width as u64) * (self.height as u64) * 48;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("temporal-rb"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("temporal-rb-enc"),
        });
        enc.copy_buffer_to_buffer(self.current_history_buffer(), 0, &rb, 0, size);
        queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let out = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        rb.unmap();
        out
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn read_temporal_accum(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        let size = (self.width as u64) * (self.height as u64) * 48;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("temporal-accum-rb"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("temporal-accum-rb-enc"),
        });
        enc.copy_buffer_to_buffer(&self.temporal_accum_buf, 0, &rb, 0, size);
        queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let out = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        rb.unmap();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3::Point;

    #[test]
    fn reproject_identity_camera_maps_to_exact_pixel() {
        let cam = Camera::new(
            Point::new(1.5, 2.0, 6.0),
            Point::new(0.0, 1.0, 0.0),
            45.0,
            16.0 / 9.0,
            0.0,
        );
        let tc = TemporalCamera::from_camera(&cam);
        let (w, h) = (320u32, 180u32);
        for &(px, py) in &[(0, 0), (160, 90), (319, 179), (42, 123)] {
            let depth = 5.5f32;
            let (rx, ry, rdepth) = reproject_pixel_geom(px, py, depth, &tc, &tc, w, h)
                .expect("identity should not be behind camera");
            assert!(
                (rx - px as f32).abs() < 1e-4 && (ry - py as f32).abs() < 1e-4,
                "pixel ({px},{py}) reprojected to ({rx},{ry})"
            );
            assert!((rdepth - depth).abs() < 1e-4);

            let (sx, sy) = reproject_pixel_sky(px, py, &tc, &tc, w, h)
                .expect("sky identity should not fail");
            assert!(
                (sx - px as f32).abs() < 1e-4 && (sy - py as f32).abs() < 1e-4,
                "sky ({px},{py}) reprojected to ({sx},{sy})"
            );
        }
    }

    #[test]
    fn reproject_known_translation_produces_expected_pixel_shift() {
        // Camera looking down -Z at a plane at Z = 0 (depth = 10 at center pixel)
        let prev_cam = TemporalCamera::from_camera(&Camera::new(
            Point::new(0.0, 0.0, 10.0),
            Point::new(0.0, 0.0, 0.0),
            90.0,
            1.0,
            0.0,
        ));
        // Translate camera +1.0 in X; world point (0, 0, 0) is now to the left in curr_cam,
        // and from curr_cam center pixel (0 + 1, 0, 0) projects into prev_cam at x = +1.0!
        let curr_cam = TemporalCamera::from_camera(&Camera::new(
            Point::new(1.0, 0.0, 10.0),
            Point::new(1.0, 0.0, 0.0),
            90.0,
            1.0,
            0.0,
        ));
        let (w, h) = (200u32, 200u32);
        // Center pixel of curr_cam hits (1, 0, 0) at depth 10.
        // At 90 deg vfov, aspect=1, at z=0 (dist=10), half-width = 10.0.
        // x = +1.0 corresponds to s = 0.5 + 1.0 / 20.0 = 0.55 -> prev_px = 0.55 * 200 - 0.5 = 109.5!
        let (px, py) = (100u32, 100u32);
        // Note: pixel center (100, 100) has s = 100.5/200 = 0.5025 (offset +0.05 in X)
        // Wait: test at exact center using s = (px + 0.5)/w -> expected shift = +10.0 pixels!
        let (rx_curr, ry_curr, _) =
            reproject_pixel_geom(px, py, 10.0, &curr_cam, &curr_cam, w, h).unwrap();
        let (rx_prev, ry_prev, rdepth) =
            reproject_pixel_geom(px, py, 10.0, &curr_cam, &prev_cam, w, h).unwrap();
        assert!((rx_curr - 100.0).abs() < 1e-4);
        assert!(
            ((rx_prev - rx_curr) - 10.0).abs() < 1e-2,
            "expected +10 px shift, got {}",
            rx_prev - rx_curr
        );
        assert!((ry_prev - ry_curr).abs() < 1e-4);
        // Distance from (1.05, -0.05, 0) to (0, 0, 10) is sqrt(10^2 + 1.05^2 + 0.05^2)
        assert!((rdepth - 10.055).abs() < 0.02);

        // Sky reprojection under pure translation is invariant!
        let (sx, sy) = reproject_pixel_sky(px, py, &curr_cam, &prev_cam, w, h).unwrap();
        assert!((sx - 100.0).abs() < 1e-4 && (sy - 100.0).abs() < 1e-4);
    }

    #[test]
    fn reproject_behind_camera_is_rejected() {
        let prev_cam = TemporalCamera::from_camera(&Camera::new(
            Point::new(0.0, 0.0, 10.0),
            Point::new(0.0, 0.0, 0.0),
            45.0,
            1.0,
            0.0,
        ));
        // Point at (0, 0, 12) is behind prev_cam (which is at z=10 looking toward -Z)
        assert!(project_vector_to_prev([0.0, 0.0, 2.0], &prev_cam, 100, 100).is_none());

        // Curr camera moved forward to z=20 looking toward -Z, hits point at z=12 (depth 8)
        let curr_cam = TemporalCamera::from_camera(&Camera::new(
            Point::new(0.0, 0.0, 20.0),
            Point::new(0.0, 0.0, 0.0),
            45.0,
            1.0,
            0.0,
        ));
        assert!(reproject_pixel_geom(50, 50, 8.0, &curr_cam, &prev_cam, 100, 100).is_none());
    }

    #[test]
    fn disocclusion_rejects_depth_normal_mesh_and_sky_mismatches() {
        let n = [0.0, 0.0, 1.0];
        let dir = [0.0, 0.0, -1.0];
        // Consistent geometry tap
        assert!(is_tap_consistent(10.0, n, 1.0, dir, 10.0, 10.1, n, 1.0, 5.0, 0.8));
        // Empty history
        assert!(!is_tap_consistent(10.0, n, 1.0, dir, 10.0, 10.0, n, 1.0, 0.0, 0.8));
        // Depth discontinuity (e.g., 10.0 vs 14.0)
        assert!(!is_tap_consistent(10.0, n, 1.0, dir, 10.0, 14.0, n, 1.0, 5.0, 0.8));
        // Normal discontinuity (orthogonal wall)
        assert!(!is_tap_consistent(
            10.0,
            n,
            1.0,
            dir,
            10.0,
            10.0,
            [1.0, 0.0, 0.0],
            1.0,
            5.0,
            0.8
        ));
        // Mesh / material ID mismatch
        assert!(!is_tap_consistent(10.0, n, 1.0, dir, 10.0, 10.0, n, 2.0, 5.0, 0.8));
        assert!(!is_tap_consistent(10.0, n, -1.0, dir, 10.0, 10.0, n, -2.0, 5.0, 0.8));
        // Sky vs geometry mismatch
        assert!(!is_tap_consistent(0.0, [0.0; 3], 0.0, dir, 0.0, 10.0, n, 1.0, 5.0, 0.8));
        assert!(!is_tap_consistent(10.0, n, 1.0, dir, 10.0, 0.0, [0.0; 3], 0.0, 5.0, 0.8));
        // Sky vs sky is consistent
        assert!(is_tap_consistent(0.0, [0.0; 3], 0.0, dir, 0.0, 0.0, [0.0; 3], 0.0, 5.0, 0.8));
    }

    #[test]
    fn gpu_still_camera_with_temporal_matches_non_temporal_bit_identical() {
        use crate::scene::{cornell_camera, cornell_scene, AccelMode};
        use crate::viewer::app::{ViewerApp, ViewerConfig};

        let make_dev = || {
            let instance = wgpu::Instance::default();
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .ok()?;
            let info = adapter.get_info();
            let name = format!("{} ({:?})", info.name, info.backend);
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("temporal-still-test-dev"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))
            .ok()?;
            Some((device, queue, name))
        };

        let Some((dev1, q1, n1)) = make_dev() else {
            return;
        };
        let (dev2, q2, n2) = make_dev().unwrap();

        let (w, h) = (128u32, 72u32);
        let scene = cornell_scene(AccelMode::Bvh2);
        let cam = cornell_camera(w as f64 / h as f64);
        let fmt = wgpu::TextureFormat::Rgba8Unorm;

        let make_tex = |dev: &wgpu::Device| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("test-target"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
        };

        let view_t = make_tex(&dev1);
        let view_nt = make_tex(&dev2);

        let mut app_t = ViewerApp::new(
            dev1,
            q1,
            n1,
            fmt,
            &scene,
            &cam,
            w,
            h,
            ViewerConfig {
                denoiser: true,
                temporal: true,
                fixed_spp: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let mut app_nt = ViewerApp::new(
            dev2,
            q2,
            n2,
            fmt,
            &scene,
            &cam,
            w,
            h,
            ViewerConfig {
                denoiser: true,
                temporal: false,
                fixed_spp: Some(1),
                ..Default::default()
            },
        )
        .unwrap();

        for _ in 0..5 {
            let rt = app_t.render_frame(&view_t, 16.6, true);
            let rnt = app_nt.render_frame(&view_nt, 16.6, true);
            assert_eq!(rt.spp_accumulated, rnt.spp_accumulated);
        }

        let img_t = app_t.renderer().read_image();
        let img_nt = app_nt.renderer().read_image();
        assert_eq!(img_t.len(), img_nt.len());
        for (i, (a, b)) in img_t.iter().zip(img_nt.iter()).enumerate() {
            assert_eq!(
                (a.x.to_bits(), a.y.to_bits(), a.z.to_bits()),
                (b.x.to_bits(), b.y.to_bits(), b.z.to_bits()),
                "still accumulation mismatch at pixel {i}"
            );
        }

        let den_t = app_t
            .denoiser()
            .read_output(app_t.renderer().device(), app_t.renderer().queue());
        let den_nt = app_nt
            .denoiser()
            .read_output(app_nt.renderer().device(), app_nt.renderer().queue());
        for (i, (a, b)) in den_t.iter().zip(den_nt.iter()).enumerate() {
            assert_eq!(
                (a.x.to_bits(), a.y.to_bits(), a.z.to_bits()),
                (b.x.to_bits(), b.y.to_bits(), b.z.to_bits()),
                "still denoised output mismatch at pixel {i}"
            );
        }
    }

    #[test]
    fn gpu_temporal_reprojection_accumulates_and_matches_banded() {
        use crate::gpu::GpuRenderer;
        use crate::scene::{cornell_camera, cornell_scene, AccelMode};

        let probe = wgpu::Instance::default();
        if pollster::block_on(probe.request_adapter(&wgpu::RequestAdapterOptions::default())).is_err()
        {
            return;
        }

        let (w, h) = (128u32, 72u32);
        let scene = cornell_scene(AccelMode::Bvh2);
        let cam0 = cornell_camera(w as f64 / h as f64);
        let cam1 = Camera::new(
            cam0.origin + crate::vec3::Vec3::new(0.15, 0.0, 0.0),
            cam0.at,
            cam0.vfov_deg,
            cam0.aspect,
            0.0,
        );
        let cam2 = Camera::new(
            cam0.origin + crate::vec3::Vec3::new(0.30, 0.0, 0.0),
            cam0.at,
            cam0.vfov_deg,
            cam0.aspect,
            0.0,
        );

        let run_seq = |band_pixels: Option<u32>| {
            let mut gpu = GpuRenderer::new(&scene, &cam0, w, h).unwrap();
            let mut temporal = GpuTemporal::new(gpu.device(), w, h, gpu.accum_buffer());
            if let Some(bp) = band_pixels {
                temporal.set_max_pixels_per_dispatch(bp);
            }
            let cfg = TemporalConfig::default();

            gpu.render_samples(1);
            let mut enc = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            temporal.encode_seed(&mut enc, gpu.queue(), &cam0, 1, &cfg);
            gpu.queue().submit(Some(enc.finish()));
            let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());

            gpu.reset_camera(&cam1);
            gpu.render_samples(1);
            let mut enc = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            temporal.encode_reproject(&mut enc, gpu.queue(), &cam1, &cam0, 1, &cfg, None);
            gpu.queue().submit(Some(enc.finish()));
            let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());

            gpu.reset_camera(&cam2);
            gpu.render_samples(1);
            let mut enc = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            temporal.encode_reproject(&mut enc, gpu.queue(), &cam2, &cam1, 1, &cfg, None);
            gpu.queue().submit(Some(enc.finish()));
            let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());

            let hist = temporal.read_history(gpu.device(), gpu.queue());
            let out = temporal.read_temporal_accum(gpu.device(), gpu.queue());
            (hist, out)
        };

        let (hist_unbanded, out_unbanded) = run_seq(None);
        let (hist_banded, out_banded) = run_seq(Some(128 * 16));

        let multi_len = hist_unbanded
            .iter()
            .step_by(3)
            .filter(|v| v[3] >= 2.5)
            .count();
        assert!(
            multi_len > (w * h / 2) as usize,
            "expected majority of pixels to accumulate temporal history >= 2.5, got {multi_len}"
        );
        assert!(out_unbanded.iter().all(|v| v.iter().all(|x| x.is_finite())));
        assert_eq!(out_unbanded.len(), out_banded.len());
        for (i, (a, b)) in out_unbanded.iter().zip(out_banded.iter()).enumerate() {
            for c in 0..4 {
                assert_eq!(
                    a[c].to_bits(),
                    b[c].to_bits(),
                    "banded temporal mismatch at elem {i} comp {c}"
                );
            }
        }
        assert_eq!(hist_unbanded.len(), hist_banded.len());
    }
}
