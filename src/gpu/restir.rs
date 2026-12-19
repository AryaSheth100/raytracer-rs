//! GPU compute ReSTIR DI (`GpuReSTIR`): primary-hit G-buffer, M_cand=32 RIS initial
//! candidates, B1-reprojection temporal reuse (Talbot MIS), and k=4 spatial reuse
//! (unbiased visibility-aware Pairwise MIS). All passes stay <= 8 storage buffers per
//! stage (WebGPU default limit) and support horizontal banded dispatch + HWRT/threaded/flat/stack.

use crate::gpu::{band_rows, camera_to_uniform_fields};
use crate::scene::Camera;
use bytemuck::{Pod, Zeroable};

pub const RESTIR_MCAND: u32 = 32;
pub const RESTIR_MAX_M_FACTOR: u32 = 20;
pub const RESTIR_SPATIAL_K: u32 = 4;
pub const RESTIR_SPATIAL_RADIUS: f32 = 30.0;

/// Max pixels per ReSTIR temporal/spatial band so `shadow_rays` (8 * 48 B/px) stays <= 96 MiB (< 128 MiB WebGPU limit).
pub const MAX_RESTIR_BAND_PIXELS: u32 = 262_144;
pub const MAX_RESTIR_BANDS: u32 = 4096;
pub const MAX_RESTIR_SAMPLES_PER_ENCODE: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RestirUniforms {
    pub curr_origin_lens: [f32; 4],
    pub curr_lower_left: [f32; 4],
    pub curr_horizontal: [f32; 4],
    pub curr_vertical: [f32; 4],
    pub curr_u: [f32; 4],
    pub curr_v: [f32; 4],
    pub prev_origin_lens: [f32; 4],
    pub prev_lower_left: [f32; 4],
    pub prev_horizontal: [f32; 4],
    pub prev_vertical: [f32; 4],
    pub prev_u: [f32; 4],
    pub prev_v: [f32; 4],
    pub width: u32,
    pub height: u32,
    pub light_count: u32,
    pub lights_offset: u32,
    pub sphere_count: u32,
    pub tri_count: u32,
    pub m_cand: u32,
    pub max_m_factor: u32,
    pub spatial_k: u32,
    pub spatial_radius: f32,
    pub has_tris: u32,
    pub _pad_u0: u32,
    pub sample_idx: u32,
    pub prev_sample_idx: u32,
    pub temporal_valid: u32,
    pub _pad_u1: u32,
    pub row_offset: u32,
    pub band_rows: u32,
    pub _pad_u2: u32,
    pub _pad_u3: u32,
}

pub struct GpuReSTIR {
    pub width: u32,
    pub height: u32,
    pub gbuffer_bufs: [wgpu::Buffer; 2],
    pub reservoir_a_buf: wgpu::Buffer,
    pub reservoir_hist_bufs: [wgpu::Buffer; 2],
    pub shadow_rays_buf: wgpu::Buffer,
    pub uniform_buf: wgpu::Buffer,
    pub sample_params_buf: wgpu::Buffer,
    pub band_params_buf: wgpu::Buffer,
    pub pt_band_params_buf: wgpu::Buffer,
    pub shadow_counts_buf: wgpu::Buffer,

    // Group A (initial, apply_vis, spatial_prep, spatial_combine)
    pub initial_pipeline: wgpu::ComputePipeline,
    pub apply_vis_pipeline: wgpu::ComputePipeline,
    pub spatial_prep_pipeline: wgpu::ComputePipeline,
    pub spatial_combine_pipeline: wgpu::ComputePipeline,
    pub group_a_bgs: [wgpu::BindGroup; 2],

    // Group B (temporal_prep, temporal_combine)
    pub temporal_prep_pipeline: wgpu::ComputePipeline,
    pub temporal_combine_pipeline: wgpu::ComputePipeline,
    pub group_b_bgs: [wgpu::BindGroup; 2],

    // Group C (shade_primary, finish_accum)
    pub shade_primary_pipeline: wgpu::ComputePipeline,
    pub finish_accum_pipeline: wgpu::ComputePipeline,
    pub group_c_bgs: [wgpu::BindGroup; 2],

    // Pathtracer bind groups overriding @binding(7) with gbuffer_bufs[0/1] or shadow_rays_buf
    pub pt_gbuffer_bgs: [wgpu::BindGroup; 2],
    pub pt_shadow_bg: wgpu::BindGroup,

    pub ping: usize,
    pub history_valid: bool,
    pub prev_camera: Camera,
    pub prev_sample_idx: u32,
}

impl GpuReSTIR {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        spheres_buf: &wgpu::Buffer,
        tri_geoms_buf: &wgpu::Buffer,
        scene_data_buf: &wgpu::Buffer,
        accum_buf: &wgpu::Buffer,
        pt_gbuffer_bgs: [wgpu::BindGroup; 2],
        pt_shadow_bg: wgpu::BindGroup,
        gbuffer_bufs: [wgpu::Buffer; 2],
        shadow_rays_buf: wgpu::Buffer,
        initial_camera: &Camera,
        light_count: u32,
        lights_offset: u32,
        sphere_count: u32,
        tri_count: u32,
    ) -> Self {
        let n_px = (width as u64) * (height as u64);
        let res_size = n_px * 32;

        let make_rw = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let reservoir_a_buf = make_rw("restir-reservoir-a", res_size);
        let reservoir_hist_bufs = [
            make_rw("restir-reservoir-hist-0", res_size),
            make_rw("restir-reservoir-hist-1", res_size),
        ];

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-uniforms"),
            size: std::mem::size_of::<RestirUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sample_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-sample-params"),
            size: MAX_RESTIR_SAMPLES_PER_ENCODE as u64 * 16,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let band_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-band-params"),
            size: MAX_RESTIR_BANDS as u64 * 8,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pt_band_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-pt-band-params"),
            size: MAX_RESTIR_BANDS as u64 * 8,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // 3 shadow ray counts per band (initial, temporal, spatial)
        let shadow_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-shadow-counts"),
            size: MAX_RESTIR_BANDS as u64 * 3 * 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let common = include_str!("restir_common.wgsl");
        let mod_a = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("restir-group-a"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{common}\n{}", include_str!("restir_group_a.wgsl")).into(),
            ),
        });
        let mod_b = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("restir-group-b"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{common}\n{}", include_str!("restir_group_b.wgsl")).into(),
            ),
        });
        let mod_c = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("restir-group-c"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{common}\n{}", include_str!("restir_group_c.wgsl")).into(),
            ),
        });

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_a = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("restir-bgl-a"),
            entries: &[uniform_entry, ro(1), ro(2), ro(3), ro(4), rw(5), rw(6), rw(7)],
        });
        let bgl_b = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("restir-bgl-b"),
            entries: &[
                uniform_entry,
                ro(1),
                ro(2),
                ro(3),
                ro(4),
                ro(5),
                rw(6),
                ro(7),
                rw(8),
            ],
        });
        let bgl_c = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("restir-bgl-c"),
            entries: &[uniform_entry, ro(1), ro(2), ro(3), ro(4), ro(5), rw(6), rw(7)],
        });

        let make_pl = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let pl_a = make_pl("restir-pl-a", &bgl_a);
        let pl_b = make_pl("restir-pl-b", &bgl_b);
        let pl_c = make_pl("restir-pl-c", &bgl_c);

        let make_pipe = |module: &wgpu::ShaderModule, pl: &wgpu::PipelineLayout, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(pl),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let initial_pipeline = make_pipe(&mod_a, &pl_a, "restir_initial");
        let apply_vis_pipeline = make_pipe(&mod_a, &pl_a, "restir_apply_vis");
        let spatial_prep_pipeline = make_pipe(&mod_a, &pl_a, "restir_spatial_prep");
        let spatial_combine_pipeline = make_pipe(&mod_a, &pl_a, "restir_spatial_combine");
        let temporal_prep_pipeline = make_pipe(&mod_b, &pl_b, "restir_temporal_prep");
        let temporal_combine_pipeline = make_pipe(&mod_b, &pl_b, "restir_temporal_combine");
        let shade_primary_pipeline = make_pipe(&mod_c, &pl_c, "restir_shade_primary");
        let finish_accum_pipeline = make_pipe(&mod_c, &pl_c, "restir_finish_accum");

        let make_bgs = |ping: usize| {
            let prev = 1 - ping;
            let bg_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("restir-bg-a"),
                layout: &bgl_a,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: spheres_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tri_geoms_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scene_data_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: gbuffer_bufs[ping].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: reservoir_a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: shadow_rays_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: reservoir_hist_bufs[ping].as_entire_binding(),
                    },
                ],
            });
            let bg_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("restir-bg-b"),
                layout: &bgl_b,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: spheres_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tri_geoms_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scene_data_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: gbuffer_bufs[ping].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: gbuffer_bufs[prev].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: reservoir_a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: reservoir_hist_bufs[prev].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: shadow_rays_buf.as_entire_binding(),
                    },
                ],
            });
            let bg_c = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("restir-bg-c"),
                layout: &bgl_c,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: spheres_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tri_geoms_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scene_data_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: gbuffer_bufs[ping].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: reservoir_hist_bufs[ping].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: accum_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: shadow_rays_buf.as_entire_binding(),
                    },
                ],
            });
            (bg_a, bg_b, bg_c)
        };

        let (a0, b0, c0) = make_bgs(0);
        let (a1, b1, c1) = make_bgs(1);
        let _ = (light_count, lights_offset, sphere_count, tri_count);

        Self {
            width,
            height,
            gbuffer_bufs,
            reservoir_a_buf,
            reservoir_hist_bufs,
            shadow_rays_buf,
            uniform_buf,
            sample_params_buf,
            band_params_buf,
            pt_band_params_buf,
            shadow_counts_buf,
            initial_pipeline,
            apply_vis_pipeline,
            spatial_prep_pipeline,
            spatial_combine_pipeline,
            group_a_bgs: [a0, a1],
            temporal_prep_pipeline,
            temporal_combine_pipeline,
            group_b_bgs: [b0, b1],
            shade_primary_pipeline,
            finish_accum_pipeline,
            group_c_bgs: [c0, c1],
            pt_gbuffer_bgs,
            pt_shadow_bg,
            ping: 0,
            history_valid: false,
            prev_camera: *initial_camera,
            prev_sample_idx: 0,
        }
    }

    pub fn allocate_shared_buffers(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> ([wgpu::Buffer; 2], wgpu::Buffer) {
        let n_px = (width as u64) * (height as u64);
        let gbuf_size = n_px * 48;
        let band_px = n_px.min(MAX_RESTIR_BAND_PIXELS as u64);
        let shadow_size = (band_px * 8 * 48).max(n_px.min(1 << 20) * 16);
        let g0 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-gbuf-0"),
            size: gbuf_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let g1 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-gbuf-1"),
            size: gbuf_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-shadow-rays"),
            size: shadow_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ([g0, g1], sb)
    }

    pub fn make_uniforms(
        &self,
        curr_cam: &Camera,
        prev_cam: &Camera,
        light_count: u32,
        lights_offset: u32,
        sphere_count: u32,
        tri_count: u32,
    ) -> RestirUniforms {
        let cf = camera_to_uniform_fields(curr_cam);
        let pf = camera_to_uniform_fields(prev_cam);
        RestirUniforms {
            curr_origin_lens: cf[0],
            curr_lower_left: cf[1],
            curr_horizontal: cf[2],
            curr_vertical: cf[3],
            curr_u: cf[4],
            curr_v: cf[5],
            prev_origin_lens: pf[0],
            prev_lower_left: pf[1],
            prev_horizontal: pf[2],
            prev_vertical: pf[3],
            prev_u: pf[4],
            prev_v: pf[5],
            width: self.width,
            height: self.height,
            light_count,
            lights_offset,
            sphere_count,
            tri_count,
            m_cand: RESTIR_MCAND,
            max_m_factor: RESTIR_MAX_M_FACTOR,
            spatial_k: RESTIR_SPATIAL_K,
            spatial_radius: RESTIR_SPATIAL_RADIUS,
            has_tris: u32::from(tri_count > 0),
            _pad_u0: 0,
            sample_idx: 0,
            prev_sample_idx: 0,
            temporal_valid: 0,
            _pad_u1: 0,
            row_offset: 0,
            band_rows: self.height,
            _pad_u2: 0,
            _pad_u3: 0,
        }
    }

    pub fn restir_band_layout(&self) -> (u32, u32) {
        let rows = band_rows(self.width, self.height, MAX_RESTIR_BAND_PIXELS);
        let bands = self.height.div_ceil(rows).min(MAX_RESTIR_BANDS);
        (rows, bands)
    }
}
