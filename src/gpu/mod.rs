//! GPU compute path tracer backend using `wgpu`.
//!
//! Designed to be independent of the CLI so it can be reused by an interactive
//! viewer or a WebGPU (`wasm32`) build.

pub mod denoise;
mod pack;
pub mod restir;
mod setup;
pub mod temporal;
#[cfg(test)]
mod tests;
mod threaded;

pub use pack::*;
use setup::*;
pub use threaded::*;

use crate::bvh::Aabb;
use crate::bvh::{
    aabb_to_f32_conservative, Bvh, BvhNode, EMPTY_CHILD, LEAF_BIT, PRIM_ALPHA_BIT,
    PRIM_INDEX_MASK, PRIM_TRI_BIT,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::denoise::{compute_spatial_variance_cpu, AovBuffers, DenoiseConfig};
use crate::image::Texture;
use crate::scene::{Accel, Camera, Integrator, Material, Scene, Sphere, NO_TEX};
use crate::vec3::Color;
#[cfg(not(target_arch = "wasm32"))]
use crate::vec3::Vec3;
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

#[allow(unused_imports)]
pub use denoise::{DenoiseTarget, GpuDenoiser};
#[allow(unused_imports)]
pub use restir::GpuReSTIR;
#[allow(unused_imports)]
pub use temporal::{GpuTemporal, TemporalConfig};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuUniforms {
    cam_origin_lens: [f32; 4],
    cam_lower_left: [f32; 4],
    cam_horizontal: [f32; 4],
    cam_vertical: [f32; 4],
    cam_u: [f32; 4],
    cam_v: [f32; 4],
    width: u32,
    height: u32,
    sample_offset: u32,
    batch_samples: u32,
    max_depth: u32,
    sky: u32,
    bvh_root: u32,
    prim_order_offset: u32,
    sphere_count: u32,
    tri_count: u32,
    integrator: u32,
    light_count: u32,
    lights_offset: u32,
    tex_rects_offset: u32,
    env_cdf_offset: u32,
    has_env: u32,
    env_width: u32,
    env_height: u32,
    env_intensity: f32,
    /// First image row of the current dispatch band (see `encode_samples`).
    row_offset: u32,
    /// Bit 0: ReSTIR DI active.
    restir_flags: u32,
    /// Number of shadow rays for `restir_shadow_vis`.
    restir_ray_count: u32,
    frame_seed: u32,
    indirect_clamp: f32,
    /// Fog: (sigma_t, g, enabled 0/1, 0), scattering albedo, box min, box max.
    fog_params: [f32; 4],
    fog_albedo: [f32; 4],
    fog_min: [f32; 4],
    fog_max: [f32; 4],
    split_x: u32,
    split_depth: u32,
    threaded_count: u32,
    threaded_stride: u32,
    cache_base: u32,
    cache_keep: f32,
    cache_refresh: f32,
    cache_from: u32,
}

/// Insert `const HAS_FOG: bool` into generated WGSL, after any leading `enable` directives
/// (WGSL requires directives before declarations; the hardware-RT shader starts with one).
///
/// Without fog the `medium_nee` call is also removed textually: even though it is dead code
/// (HAS_FOG = false), its two extra inlined ray queries cost the hardware-RT kernel 16%
/// throughput on RADV (measured; likely ray-query state is budgeted before dead-code removal).
fn with_fog_const(src: &str, has_fog: bool) -> String {
    let decl = format!("const HAS_FOG: bool = {has_fog};\n");
    if has_fog {
        return with_decl(src, &decl);
    }
    debug_assert_eq!(src.matches(MEDIUM_NEE_CALL).count(), 1, "medium_nee call site changed");
    with_decl(&src.replace(MEDIUM_NEE_CALL, "vec3<f32>(0.0)"), &decl)
}

/// The fog NEE call in `trace_path` (see `with_fog_const`).
const MEDIUM_NEE_CALL: &str = "medium_nee(p, cur_dir, rng, ray_count)";

/// Quasi-Monte Carlo sampling (Owen-scrambled Sobol) in the path tracing kernel; read when
/// a renderer is created.
pub static QMC_SAMPLING: AtomicBool = AtomicBool::new(false);

/// Seed of the GPU sample generator (`--seed`); different seeds give independent renders.
pub static SAMPLE_SEED: AtomicU32 = AtomicU32::new(0);

/// `SPECTRAL` switch and the CMF -> RGB weight matrix rows for the WGSL spectral helpers.
fn spectral_wgsl_consts(spectral: bool) -> String {
    let m = crate::spectral::xyz_to_rgb_weight_matrix();
    let row = |r: usize| format!("vec3<f32>({:e}, {:e}, {:e})", m[r][0] as f32, m[r][1] as f32, m[r][2] as f32);
    format!(
        "const SPECTRAL: bool = {spectral};\nconst SPEC_M0: vec3<f32> = {};\nconst SPEC_M1: vec3<f32> = {};\nconst SPEC_M2: vec3<f32> = {};\n",
        row(0),
        row(1),
        row(2)
    )
}

/// Insert WGSL declarations after any leading `enable` directives.
fn with_decl(src: &str, decl: &str) -> String {
    let mut split = 0;
    for line in src.split_inclusive('\n') {
        if line.trim_start().starts_with("enable ") {
            split += line.len();
        } else {
            break;
        }
    }
    format!("{}{}{}", &src[..split], decl, &src[split..])
}

/// Pack the scene's fog into the four uniform vec4s (zeros = disabled).
fn fog_uniforms(fog: Option<crate::scene::Fog>) -> [[f32; 4]; 4] {
    match fog {
        Some(f) => [
            [f.sigma_t as f32, f.g as f32, 1.0, 0.0],
            [f.albedo.x as f32, f.albedo.y as f32, f.albedo.z as f32, 0.0],
            [f.min.x as f32, f.min.y as f32, f.min.z as f32, 0.0],
            [f.max.x as f32, f.max.y as f32, f.max.z as f32, 0.0],
        ],
        None => [[0.0; 4]; 4],
    }
}
pub(crate) fn camera_to_uniform_fields(cam: &Camera) -> [[f32; 4]; 6] {
    [
        [
            cam.origin.x as f32,
            cam.origin.y as f32,
            cam.origin.z as f32,
            cam.lens_radius as f32,
        ],
        [
            cam.lower_left.x as f32,
            cam.lower_left.y as f32,
            cam.lower_left.z as f32,
            0.0,
        ],
        [
            cam.horizontal.x as f32,
            cam.horizontal.y as f32,
            cam.horizontal.z as f32,
            0.0,
        ],
        [
            cam.vertical.x as f32,
            cam.vertical.y as f32,
            cam.vertical.z as f32,
            0.0,
        ],
        [cam.u.x as f32, cam.u.y as f32, cam.u.z as f32, 0.0],
        [cam.v.x as f32, cam.v.y as f32, cam.v.z as f32, 0.0],
    ]
}

/// Reusable GPU path tracer with progressive accumulation.
pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    /// G-buffer and visibility kernels, compiled when ReSTIR is first switched on.
    restir_pipelines: Option<[wgpu::ComputePipeline; 2]>,
    shader: wgpu::ShaderModule,
    /// Generated WGSL (without the HAS_FOG line) and layout, to build the other fog variant.
    shader_src: String,
    pipeline_layout: wgpu::PipelineLayout,
    /// Whether `pipeline` was compiled with HAS_FOG, and the cached other variant.
    pipeline_has_fog: bool,
    pipeline_alt: Option<wgpu::ComputePipeline>,
    fog_active: bool,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    nodes_buf: Option<wgpu::Buffer>,
    bvh_indices_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    tlas: Option<wgpu::Tlas>,
    #[cfg(not(target_arch = "wasm32"))]
    _tri_blas: Option<wgpu::Blas>,
    #[cfg(not(target_arch = "wasm32"))]
    _sphere_blas: Option<wgpu::Blas>,
    spheres_buf: wgpu::Buffer,
    tri_geoms_buf: wgpu::Buffer,
    tri_attribs_buf: wgpu::Buffer,
    scene_data_buf: wgpu::Buffer,
    env_tex: wgpu::Texture,
    env_view: wgpu::TextureView,
    dynamic: Option<DynamicRegion>,
    atlas_view: wgpu::TextureView,
    accum_buf: wgpu::Buffer,
    /// The shader has a light cache, `cache_offset` bytes into `accum_buf`.
    has_light_cache: bool,
    cache_offset: u64,
    stats_buf: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    readback_accum_buf: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    readback_stats_buf: wgpu::Buffer,
    uniforms: GpuUniforms,
    /// Per-dispatch `(sample_offset, batch_samples)` pairs, copied into the uniform
    /// buffer before each dispatch so every sample gets its own short dispatch.
    sample_params_buf: wgpu::Buffer,
    /// Row offset of every band (u32 each), copied into `row_offset` before each dispatch.
    band_offsets_buf: wgpu::Buffer,
    /// Shadow-ray counts per band for `restir_shadow_vis`.
    restir_ray_counts_buf: wgpu::Buffer,
    restir: Option<GpuReSTIR>,
    restir_enabled: bool,
    curr_camera: Camera,
    max_pixels_per_dispatch: u32,
    width: u32,
    height: u32,
    total_samples: u32,
    batch_size: u32,
    stack_size: u32,
    accel_build_secs: f64,
    accel_memory_bytes: u64,
    adapter_name: String,
}

/// How the path-tracing kernel counts traced rays (for Mrays/s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayCountMode {
    /// Sum per workgroup in shared memory, then one global atomic per workgroup.
    /// Needs two `workgroupBarrier()`s placed after long divergent loops. That pattern hung
    /// AMD RDNA4 under Chrome's D3D12 backend (DXGI_ERROR_DEVICE_HUNG) even at 1 spp/1 bounce.
    WorkgroupReduce = 0,
    /// One global atomic per invocation: no barriers, no workgroup memory (default).
    PerThreadAtomic = 1,
    /// No counting at all (diagnostics only; Mrays/s reads 0).
    Off = 2,
}

static RAY_COUNT_MODE: AtomicU32 = AtomicU32::new(RayCountMode::PerThreadAtomic as u32);
static TRACE_IN_KERNEL: AtomicBool = AtomicBool::new(true);
static DEBUG_STAGE: AtomicU32 = AtomicU32::new(0);
static TRAVERSAL_MODE: AtomicU32 = AtomicU32::new(TraversalMode::Flat as u32);

/// GPU BVH traversal algorithm baked into the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraversalMode {
    /// Near-child-first traversal with a (node, t) stack and a nested pop loop. The
    /// original version: kept for diagnostics/benchmarks. It hung AMD RDNA4 under Chrome's
    /// D3D12 backend, and is also the slowest of the three on RDNA4/Vulkan.
    Stack = 0,
    /// Same near-child-first ordering with a single u32 stack and one flat loop (no nested
    /// loop). Library default and `auto` fallback: 5-20% faster than `Stack` on every benchmark scene.
    Flat = 1,
    /// Stackless skip-pointer ("threaded") traversal: no arrays, one loop with a strictly
    /// increasing index, so it terminates by construction. Children are visited in fixed
    /// order. Fastest on small/medium scenes, ~9% slower than `Flat` on the 871k-triangle
    /// dragon, and doubles BVH memory. Default for the web build.
    Threaded = 2,
    /// Hardware ray tracing (native only) using `wgpu::Features::EXPERIMENTAL_RAY_QUERY`
    /// with a BLAS for triangles, procedural AABB BLAS for spheres, and a single-level TLAS.
    #[cfg(not(target_arch = "wasm32"))]
    HardwareRt = 3,
}

impl TraversalMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => TraversalMode::Flat,
            2 => TraversalMode::Threaded,
            #[cfg(not(target_arch = "wasm32"))]
            3 => TraversalMode::HardwareRt,
            _ => TraversalMode::Stack,
        }
    }
}

/// Enable `EXPERIMENTAL_RAY_QUERY` and acceleration-structure limits on `features`/`limits`
/// when `TraversalMode::HardwareRt` is active, returning a clear error if unsupported.
#[cfg(not(target_arch = "wasm32"))]
pub fn configure_device_for_traversal(
    adapter: &wgpu::Adapter,
    features: &mut wgpu::Features,
    limits: &mut wgpu::Limits,
) -> Result<wgpu::ExperimentalFeatures, String> {
    if traversal_mode() == TraversalMode::HardwareRt {
        if !adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            let info = adapter.get_info();
            return Err(format!(
                "adapter '{}' ({:?}) does not support wgpu::Features::EXPERIMENTAL_RAY_QUERY (required for --gpu-traversal hwrt)",
                info.name, info.backend
            ));
        }
        *features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        *limits = limits
            .clone()
            .using_acceleration_structure_values(adapter.limits());
        // SAFETY: Hardware RT was selected (explicitly or by `auto`) and the adapter supports it.
        Ok(unsafe { wgpu::ExperimentalFeatures::enabled() })
    } else {
        Ok(wgpu::ExperimentalFeatures::disabled())
    }
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static TEST_TRAVERSAL_OVERRIDE: std::cell::Cell<Option<TraversalMode>> = const { std::cell::Cell::new(None) };
}

/// Whether the default (high-performance) adapter supports hardware ray queries.
#[cfg(not(target_arch = "wasm32"))]
pub fn hardware_rt_available() -> bool {
    pollster::block_on(wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .is_ok_and(|a| a.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY))
}

/// Up to this many primitives the software BVH beats hardware ray tracing (measured on an
/// RX 9070 XT: the crossover is around 32; at 8 spheres hardware RT is about 7% slower).
pub const SOFTWARE_TRAVERSAL_MAX_PRIMS: usize = 32;

/// Traversal for `--gpu-traversal auto`: the GPU's ray tracing cores whenever available,
/// except on tiny scenes.
#[cfg(not(target_arch = "wasm32"))]
pub fn auto_traversal(hardware_rt: bool, prim_count: usize) -> TraversalMode {
    if hardware_rt && prim_count > SOFTWARE_TRAVERSAL_MAX_PRIMS {
        TraversalMode::HardwareRt
    } else {
        TraversalMode::Flat
    }
}

/// Select the traversal used by renderers created after this call.
pub fn set_traversal_mode(mode: TraversalMode) {
    TRAVERSAL_MODE.store(mode as u32, Ordering::Relaxed);
}

pub fn traversal_mode() -> TraversalMode {
    #[cfg(test)]
    if let Some(m) = TEST_TRAVERSAL_OVERRIDE.with(|c| c.get()) {
        return m;
    }
    TraversalMode::from_u32(TRAVERSAL_MODE.load(Ordering::Relaxed))
}

/// How the interactive view uses the light cache (see pathtracer.wgsl).
#[derive(Clone, Copy, Debug)]
pub struct LightCacheUse {
    /// Results a cell averages.
    pub keep: u32,
    /// Share of paths that go on past a known cell, to check it.
    pub refresh: f32,
    /// First bounce that may end in the cache.
    pub from_bounce: u32,
}

impl LightCacheUse {
    /// Only the camera moves: the light stays as it is.
    pub const STEADY: Self = Self { keep: 200, refresh: 0.05, from_bounce: 1 };
    /// Things or lights move: learn fast, and trust the cache only for further bounces.
    pub const CHANGING: Self = Self { keep: 4, refresh: 0.5, from_bounce: 2 };
}

thread_local! {
    static INTERACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Renderers made by `create` get the parts of the shader that only the interactive view uses
/// (`split_pass` and the light cache in pathtracer.wgsl). They cost speed even when idle.
pub fn for_interactive_view<T>(create: impl FnOnce() -> T) -> T {
    INTERACTIVE.with(|s| s.set(true));
    let out = create();
    INTERACTIVE.with(|s| s.set(false));
    out
}

/// Select the kernel variant used by renderers created *after* this call. Diagnostics use
/// this to isolate driver/compiler problems; normal code never needs to call it.
///
/// `debug_stage` (0 = normal): 1 = sky only, 2 = brute-force primary hit only, 3 = BVH
/// primary hit only, 4 = full path tracing with brute-force (no-BVH) intersection.
/// Stages 2 and 4 only intersect spheres.
pub fn set_kernel_variant(mode: RayCountMode, trace_in_kernel: bool, debug_stage: u32) {
    RAY_COUNT_MODE.store(mode as u32, Ordering::Relaxed);
    TRACE_IN_KERNEL.store(trace_in_kernel, Ordering::Relaxed);
    DEBUG_STAGE.store(debug_stage.min(4), Ordering::Relaxed);
}

/// WGSL for the injected ray-counting hooks. The workgroup variable only exists in the
/// reduction variant: Chrome's WGSL compiler zero-initializes any workgroup variable an
/// entry point references and inserts a barrier for it, so the other variants must not
/// declare it at all to be truly barrier-free.
fn ray_count_wgsl(mode: RayCountMode) -> &'static str {
    match mode {
        RayCountMode::WorkgroupReduce => {
            "var<workgroup> wg_rays: atomic<u32>;
             fn ray_count_begin(local_idx: u32) {
                 if (local_idx == 0u) { atomicStore(&wg_rays, 0u); }
                 workgroupBarrier();
             }
             fn ray_count_end(local_idx: u32, local_rays: u32) {
                 atomicAdd(&wg_rays, local_rays);
                 workgroupBarrier();
                 if (local_idx == 0u) { add_rays_global(atomicLoad(&wg_rays)); }
             }
"
        }
        RayCountMode::PerThreadAtomic => {
            "fn ray_count_begin(local_idx: u32) {}
             fn ray_count_end(local_idx: u32, local_rays: u32) { add_rays_global(local_rays); }
"
        }
        RayCountMode::Off => {
            "fn ray_count_begin(local_idx: u32) {}
             fn ray_count_end(local_idx: u32, local_rays: u32) {}
"
        }
    }
}

fn current_ray_count_mode() -> RayCountMode {
    match RAY_COUNT_MODE.load(Ordering::Relaxed) {
        0 => RayCountMode::WorkgroupReduce,
        2 => RayCountMode::Off,
        _ => RayCountMode::PerThreadAtomic,
    }
}

/// Upper bound on samples encoded per `encode_samples` call.
const MAX_DISPATCHES_PER_ENCODE: u32 = 64;
/// Pixels per path-tracing dispatch. Bigger frames (e.g. 4K = 8.3M px) are split into
/// horizontal bands of at most this many pixels, so one dispatch stays short even on slow
/// GPUs (Windows resets the driver if one piece of GPU work runs for more than ~2 s).
const MAX_PIXELS_PER_DISPATCH: u32 = 1 << 20;
/// Maximum number of bands (16384 rows / 4-row workgroups).
const MAX_BANDS: u32 = 4096;
/// Bytes per pixel of the largest per-pixel buffer (the accumulation buffer: 3 x vec4<f32>).
pub const BYTES_PER_PIXEL_MAX_BUFFER: u64 = 48;
/// `CACHE_CELLS` in pathtracer.wgsl, one vec4 each.
const LIGHT_CACHE_BYTES: u64 = (1 << 18) * 16;

/// Rows per band for a given width: a multiple of the workgroup height (4) covering at
/// most `MAX_PIXELS_PER_DISPATCH` pixels (at least one workgroup row).
pub(crate) fn band_rows(width: u32, height: u32, max_pixels: u32) -> u32 {
    let rows = (max_pixels / width.max(1)).max(4) / 4 * 4;
    rows.min(height.div_ceil(4) * 4).max(4)
}

/// Largest pixel count whose per-pixel buffers fit this device's limits.
pub fn max_render_pixels(limits: &wgpu::Limits) -> u64 {
    let binding = limits.max_storage_buffer_binding_size;
    (binding.min(limits.max_buffer_size) - LIGHT_CACHE_BYTES) / BYTES_PER_PIXEL_MAX_BUFFER
}
/// Byte size of one `(sample_offset, batch_samples)` entry.
const SAMPLE_PARAMS_STRIDE: u64 = 8;
impl GpuRenderer {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(scene: &Scene, camera: &Camera, width: u32, height: u32) -> Result<Self, String> {
        pollster::block_on(Self::new_async(scene, camera, width, height))
    }

    pub async fn new_async(
        scene: &Scene,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("image dimensions must be non-zero".to_string());
        }

        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no suitable GPU adapter found: {e}"))?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let adapter_limits = adapter.limits();
        #[cfg(not(target_arch = "wasm32"))]
        let mut required_features = wgpu::Features::empty();
        #[cfg(target_arch = "wasm32")]
        let required_features = wgpu::Features::empty();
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

        #[cfg(not(target_arch = "wasm32"))]
        let experimental_features =
            configure_device_for_traversal(&adapter, &mut required_features, &mut required_limits)?;
        #[cfg(target_arch = "wasm32")]
        let experimental_features = wgpu::ExperimentalFeatures::disabled();

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("raytracer-gpu-device"),
                required_features,
                required_limits,
                experimental_features,
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("failed to request GPU device: {e}"))?;

        Self::from_device(device, queue, adapter_name, scene, camera, width, height)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        nodes_buf: Option<&wgpu::Buffer>,
        bvh_indices_buf: Option<&wgpu::Buffer>,
        #[cfg(not(target_arch = "wasm32"))] tlas: Option<&wgpu::Tlas>,
        spheres_buf: &wgpu::Buffer,
        tri_geoms_buf: &wgpu::Buffer,
        tri_attribs_buf: &wgpu::Buffer,
        scene_data_buf: &wgpu::Buffer,
        accum_buf: &wgpu::Buffer,
        stats_buf: &wgpu::Buffer,
        env_view: &wgpu::TextureView,
        atlas_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let mut entries = Vec::with_capacity(11);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buf.as_entire_binding(),
        });
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(tlas) = tlas {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: tlas.as_binding(),
            });
        }
        if let (Some(nodes), Some(indices)) = (nodes_buf, bvh_indices_buf) {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: nodes.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: indices.as_entire_binding(),
            });
        }
        entries.extend_from_slice(&[
            wgpu::BindGroupEntry {
                binding: 3,
                resource: spheres_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: tri_geoms_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: tri_attribs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: scene_data_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: accum_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: stats_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(env_view),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(atlas_view),
            },
        ]);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pathtracer-bg"),
            layout,
            entries: &entries,
        })
    }

    /// Construct a `GpuRenderer` on an existing `wgpu::Device` + `wgpu::Queue` (e.g. shared
    /// with a surface/window or WebGPU canvas, with no blocking calls).
    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        scene: &Scene,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("image dimensions must be non-zero".to_string());
        }

        let traversal = traversal_mode();
        #[cfg(not(target_arch = "wasm32"))]
        let is_hwrt = traversal == TraversalMode::HardwareRt;
        #[cfg(target_arch = "wasm32")]
        let is_hwrt = false;

        #[cfg(not(target_arch = "wasm32"))]
        if is_hwrt && !device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            return Err(
                "GPU device does not have wgpu::Features::EXPERIMENTAL_RAY_QUERY enabled \
                 (required for --gpu-traversal hwrt)"
                    .to_string(),
            );
        }

        let create_ro_storage =
            |label: &str, data: &[&[u8]], extra| storage_buffer(&device, &queue, label, data, extra);

        #[cfg(not(target_arch = "wasm32"))]
        let prepared = if is_hwrt { prepare_hardware(scene) } else { prepare_software(&device, &queue, scene, traversal) };
        #[cfg(target_arch = "wasm32")]
        let prepared = prepare_software(&device, &queue, scene, traversal);
        let PreparedScene {
            spheres: spheres_vec,
            tri_geoms: tri_geoms_vec,
            tri_attribs: tri_attribs_vec,
            materials: materials_vec,
            lights: lights_vec,
            nodes_buf,
            bvh_indices_buf,
            bvh_root,
            prim_order_offset,
            stack_size,
            shader_src,
            #[cfg(not(target_arch = "wasm32"))]
            hwrt_meta,
            accel_bytes: sw_accel_bytes,
            accel_secs: sw_accel_secs,
            threaded_size,
            dynamic_region,
        } = prepared;

        // HAS_FOG is a compile-time constant: the fog-free shader contains no medium code at
        // all (a runtime-disabled branch still cost 4-9% from register pressure). The other
        // variant is built lazily when fog is switched on/off (see `set_fog`).
        let shader_src = with_decl(&shader_src, &spectral_wgsl_consts(scene.spectral));
        // Glass interior media are compiled in only when some glass absorbs (keeps register
        // pressure, and so throughput, unchanged for every other scene).
        let has_media = {
            let absorbs = |m: &Material| matches!(m, Material::Dielectric { absorption: a, .. } if a.iter().any(|&v| v > 0.0));
            scene.spheres.iter().any(|s| absorbs(&s.material)) || scene.tri_attribs.iter().any(|a| absorbs(&a.material))
        };
        let shader_src = with_decl(&shader_src, &format!("const HAS_MEDIA: bool = {has_media};\n"));
        let shader_src = with_decl(
            &shader_src,
            &format!(
                "const QMC: bool = {};\nconst SEED: u32 = {}u;\n",
                QMC_SAMPLING.load(Ordering::Relaxed),
                // Spread small seeds over all bits; seed 0 keeps the original sequence.
                SAMPLE_SEED.load(Ordering::Relaxed).wrapping_mul(0x9e37_79b9)
            ),
        );
        // Costs about 10% wherever it is compiled in, so only where clear glass can be seen.
        let clear = |m: &Material| matches!(m, Material::Dielectric { roughness, .. } if *roughness < 1e-3);
        let split_glass = INTERACTIVE.with(|s| s.get())
            && (scene.spheres.iter().any(|s| clear(&s.material))
                || scene.tri_attribs.iter().any(|a| clear(&a.material)));
        let shader_src = with_decl(&shader_src, &format!("const SPLIT_GLASS: bool = {split_glass};\n"));
        let light_cache = INTERACTIVE.with(|s| s.get()) && !scene.tri_geoms.is_empty() && !scene.spectral;
        let shader_src = with_decl(&shader_src, &format!("const LIGHT_CACHE: bool = {light_cache};\n"));
        let has_fog = scene.fog.is_some();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pathtracer-wgsl"),
            source: wgpu::ShaderSource::Wgsl(with_fog_const(&shader_src, has_fog).into()),
        });
        let sphere_count = spheres_vec.len() as u32;
        let tri_count = tri_geoms_vec.len() as u32;
        let light_count = lights_vec.len() as u32;

        let mut spheres_upload = if spheres_vec.is_empty() {
            vec![GpuSphere::zeroed()]
        } else {
            spheres_vec
        };
        if let Some(d) = &dynamic_region {
            spheres_upload.resize(d.max_spheres, GpuSphere::zeroed());
        }
        let tri_geoms_upload = if tri_geoms_vec.is_empty() {
            vec![GpuTriGeom::zeroed()]
        } else {
            tri_geoms_vec
        };
        let tri_attribs_upload = if tri_attribs_vec.is_empty() {
            vec![GpuTriAttrib::zeroed()]
        } else {
            tri_attribs_vec
        };

        let PackedAtlas {
            width: atlas_w,
            height: atlas_h,
            pixels: atlas_bytes,
            rects: tex_rects,
        } = pack_texture_atlas(&scene.textures, device.limits().max_texture_dimension_2d)?;

        let (has_env, env_width, env_height, env_pixels_upload, env_cdfs_raw) =
            if let Some(ref env) = scene.env {
                let mut px = Vec::with_capacity(env.pixels.len() * 4);
                for (c, &p) in env.pixels.iter().zip(env.p_uv.iter()) {
                    px.push(c.x as f32);
                    px.push(c.y as f32);
                    px.push(c.z as f32);
                    px.push(p as f32);
                }
                let mut cdfs = Vec::with_capacity(env.marginal_cdf.len() + env.cond_cdf.len());
                cdfs.extend(env.marginal_cdf.iter().map(|&v| v as f32));
                cdfs.extend(env.cond_cdf.iter().map(|&v| v as f32));
                (1u32, env.width as u32, env.height as u32, px, cdfs)
            } else {
                (0u32, 1u32, 1u32, vec![0.0f32; 4], vec![0.0f32])
            };

        // Pack scene_data: materials (2 vec4/mat), lights (1 vec4/light), tex_rects (1 vec4/tex), env_cdfs (4 f32/vec4)
        let mut scene_data: Vec<[f32; 4]> = materials_vec;
        let lights_offset = scene_data.len() as u32;
        scene_data.extend_from_slice(&lights_vec);
        if let Some(d) = &dynamic_region {
            scene_data.resize(lights_offset as usize + d.max_lights, [0.0; 4]);
        }
        let tex_rects_offset = scene_data.len() as u32;
        scene_data.extend_from_slice(&tex_rects);
        let env_cdf_offset = scene_data.len() as u32;
        for chunk in env_cdfs_raw.chunks(4) {
            let mut v = [0.0f32; 4];
            v[..chunk.len()].copy_from_slice(chunk);
            scene_data.push(v);
        }
        if scene_data.is_empty() {
            scene_data.push([0.0; 4]);
        }

        let integrator_id = match scene.integrator {
            Integrator::Naive => 0u32,
            Integrator::Nee => 1u32,
            Integrator::Mis => 2u32,
        };

        let cam_fields = camera_to_uniform_fields(camera);
        let uniforms = GpuUniforms {
            cam_origin_lens: cam_fields[0],
            cam_lower_left: cam_fields[1],
            cam_horizontal: cam_fields[2],
            cam_vertical: cam_fields[3],
            cam_u: cam_fields[4],
            cam_v: cam_fields[5],
            width,
            height,
            sample_offset: 0,
            batch_samples: 1,
            max_depth: 30,
            sky: u32::from(scene.sky),
            bvh_root,
            prim_order_offset,
            sphere_count,
            tri_count,
            integrator: integrator_id,
            light_count,
            lights_offset,
            tex_rects_offset,
            env_cdf_offset,
            has_env,
            env_width,
            env_height,
            env_intensity: scene.env_intensity as f32,
            row_offset: 0,
            restir_flags: 0,
            restir_ray_count: 0,
            frame_seed: 0,
            indirect_clamp: 0.0,
            fog_params: fog_uniforms(scene.fog)[0],
            fog_albedo: fog_uniforms(scene.fog)[1],
            fog_min: fog_uniforms(scene.fog)[2],
            fog_max: fog_uniforms(scene.fog)[3],
            split_x: 0,
            split_depth: 0,
            threaded_count: threaded_size.0,
            threaded_stride: threaded_size.1,
            cache_base: 0,
            cache_keep: 64.0,
            cache_refresh: 0.05,
            cache_from: 1,
        };

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<GpuUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let sample_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sample-params"),
            size: MAX_DISPATCHES_PER_ENCODE as u64 * SAMPLE_PARAMS_STRIDE,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let band_offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("band-offsets"),
            size: MAX_BANDS as u64 * 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let restir_ray_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-ray-counts"),
            size: MAX_BANDS as u64 * 3 * 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tri_extra = if is_hwrt {
            wgpu::BufferUsages::BLAS_INPUT
        } else {
            wgpu::BufferUsages::empty()
        };
        let spheres_buf = create_ro_storage(
            "spheres",
            &[bytemuck::cast_slice(&spheres_upload)],
            wgpu::BufferUsages::empty(),
        );
        let tri_geoms_buf = create_ro_storage(
            "tri-geoms",
            &[bytemuck::cast_slice(&tri_geoms_upload)],
            tri_extra,
        );
        let tri_attribs_buf = create_ro_storage(
            "tri-attribs",
            &[bytemuck::cast_slice(&tri_attribs_upload)],
            wgpu::BufferUsages::empty(),
        );
        let scene_data_buf = create_ro_storage(
            "scene-data",
            &[bytemuck::cast_slice(&scene_data)],
            wgpu::BufferUsages::empty(),
        );

        #[cfg(not(target_arch = "wasm32"))]
        let (tlas, _tri_blas, _sphere_blas, accel_build_secs, accel_memory_bytes) =
            if let Some((sphere_aabbs, opaque_tri_count)) = hwrt_meta {
                let t_as = std::time::Instant::now();
                let mem_before = device
                    .generate_allocator_report()
                    .map(|r| r.total_allocated_bytes)
                    .unwrap_or(0);

                let non_opaque_count = tri_count.saturating_sub(opaque_tri_count);
                let mut tri_size_descs = Vec::new();
                if opaque_tri_count > 0 {
                    tri_size_descs.push(wgpu::BlasTriangleGeometrySizeDescriptor {
                        vertex_format: wgpu::VertexFormat::Float32x3,
                        vertex_count: opaque_tri_count * 3,
                        index_format: None,
                        index_count: None,
                        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                    });
                }
                if non_opaque_count > 0 {
                    tri_size_descs.push(wgpu::BlasTriangleGeometrySizeDescriptor {
                        vertex_format: wgpu::VertexFormat::Float32x3,
                        vertex_count: non_opaque_count * 3,
                        index_format: None,
                        index_count: None,
                        flags: wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
                    });
                }

                let tri_blas = if !tri_size_descs.is_empty() {
                    Some(device.create_blas(
                        &wgpu::CreateBlasDescriptor {
                            label: Some("tri-blas"),
                            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                        },
                        wgpu::BlasGeometrySizeDescriptors::Triangles {
                            descriptors: tri_size_descs.clone(),
                        },
                    ))
                } else {
                    None
                };

                let (sphere_blas, aabb_buf, sphere_size_desc) = if !sphere_aabbs.is_empty() {
                    let buf = create_ro_storage(
                        "sphere-aabbs",
                        &[bytemuck::cast_slice(&sphere_aabbs)],
                        wgpu::BufferUsages::BLAS_INPUT,
                    );
                    let desc = wgpu::BlasAABBGeometrySizeDescriptor {
                        primitive_count: sphere_aabbs.len() as u32,
                        flags: wgpu::AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
                    };
                    let blas = device.create_blas(
                        &wgpu::CreateBlasDescriptor {
                            label: Some("sphere-blas"),
                            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                        },
                        wgpu::BlasGeometrySizeDescriptors::AABBs {
                            descriptors: vec![desc.clone()],
                        },
                    );
                    (Some(blas), Some(buf), Some(desc))
                } else {
                    (None, None, None)
                };

                let mut instances = Vec::new();
                if let Some(ref tb) = tri_blas {
                    instances.push(wgpu::TlasInstance::from_blas_untransformed(tb));
                }
                if let Some(ref sb) = sphere_blas {
                    instances.push(wgpu::TlasInstance::from_blas_untransformed(sb));
                }

                let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
                    label: Some("scene-tlas"),
                    max_instances: instances.len().max(1) as u32,
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                });
                for (idx, inst) in instances.into_iter().enumerate() {
                    tlas[idx] = Some(inst);
                }

                let mut blas_entries = Vec::new();
                if let Some(ref tb) = tri_blas {
                    let mut tri_geos = Vec::new();
                    let mut first_vert = 0u32;
                    for sd in &tri_size_descs {
                        tri_geos.push(wgpu::BlasTriangleGeometry {
                            size: sd,
                            vertex_buffer: &tri_geoms_buf,
                            first_vertex: first_vert,
                            vertex_stride: 12,
                            index_buffer: None,
                            first_index: None,
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        });
                        first_vert += sd.vertex_count;
                    }
                    blas_entries.push(wgpu::BlasBuildEntry {
                        blas: tb,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(tri_geos),
                    });
                }
                if let (Some(ref sb), Some(ref ab), Some(ref sd)) =
                    (&sphere_blas, &aabb_buf, &sphere_size_desc)
                {
                    blas_entries.push(wgpu::BlasBuildEntry {
                        blas: sb,
                        geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                            size: sd,
                            stride: wgpu::AABB_GEOMETRY_MIN_STRIDE,
                            aabb_buffer: ab,
                            primitive_offset: 0,
                        }]),
                    });
                }

                let mut as_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("as-build-encoder"),
                });
                as_enc.build_acceleration_structures(&blas_entries, std::iter::once(&tlas));
                queue.submit(Some(as_enc.finish()));
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                drop(aabb_buf);

                let mem_after = device
                    .generate_allocator_report()
                    .map(|r| r.total_allocated_bytes)
                    .unwrap_or(mem_before);
                (
                    Some(tlas),
                    tri_blas,
                    sphere_blas,
                    t_as.elapsed().as_secs_f64(),
                    mem_after.saturating_sub(mem_before),
                )
            } else {
                (None, None, None, sw_accel_secs, sw_accel_bytes)
            };
        #[cfg(target_arch = "wasm32")]
        let (accel_build_secs, accel_memory_bytes) = (sw_accel_secs, sw_accel_bytes);

        let env_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env-tex"),
            size: wgpu::Extent3d {
                width: env_width,
                height: env_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &env_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&env_pixels_upload),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(env_width * 16),
                rows_per_image: Some(env_height),
            },
            wgpu::Extent3d {
                width: env_width,
                height: env_height,
                depth_or_array_layers: 1,
            },
        );
        let env_view = env_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let tex_atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tex-atlas"),
            size: wgpu::Extent3d {
                width: atlas_w,
                height: atlas_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex_atlas,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(atlas_w * 4),
                rows_per_image: Some(atlas_h),
            },
            wgpu::Extent3d {
                width: atlas_w,
                height: atlas_h,
                depth_or_array_layers: 1,
            },
        );
        let atlas_view = tex_atlas.create_view(&wgpu::TextureViewDescriptor::default());

        let accum_size = (width as u64) * (height as u64) * 48;
        let accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: accum_size + if light_cache { LIGHT_CACHE_BYTES } else { 0 },
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let stats_size = 8u64;
        let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats"),
            size: stats_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        #[cfg(not(target_arch = "wasm32"))]
        let readback_accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-accum"),
            size: accum_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        #[cfg(not(target_arch = "wasm32"))]
        let readback_stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-stats"),
            size: stats_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let mut bgl_entries = vec![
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
        ];
        if is_hwrt {
            bgl_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::AccelerationStructure {
                    vertex_return: false,
                },
                count: None,
            });
        } else {
            bgl_entries.push(ro_storage(1));
            bgl_entries.push(ro_storage(2));
        }
        bgl_entries.extend([
            ro_storage(3),
            ro_storage(4),
            ro_storage(5),
            ro_storage(6),
            rw_storage(7),
            rw_storage(8),
            tex_entry(9),
            tex_entry(10),
        ]);

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pathtracer-bgl"),
            entries: &bgl_entries,
        });

        let bind_group = Self::create_bind_group(
            &device,
            &bind_group_layout,
            &uniform_buf,
            nodes_buf.as_ref(),
            bvh_indices_buf.as_ref(),
            #[cfg(not(target_arch = "wasm32"))]
            tlas.as_ref(),
            &spheres_buf,
            &tri_geoms_buf,
            &tri_attribs_buf,
            &scene_data_buf,
            &accum_buf,
            &stats_buf,
            &env_view,
            &atlas_view,
        );

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pathtracer-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pathtracer-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pixels = (width as u64 * height as u64).max(1);
        let batch_size = (4_000_000 / pixels).clamp(1, 16) as u32;

        Ok(Self {
            device,
            queue,
            pipeline,
            restir_pipelines: None,
            shader,
            shader_src,
            pipeline_layout,
            pipeline_has_fog: has_fog,
            pipeline_alt: None,
            fog_active: has_fog,
            bind_group_layout,
            bind_group,
            uniform_buf,
            nodes_buf,
            bvh_indices_buf,
            #[cfg(not(target_arch = "wasm32"))]
            tlas,
            #[cfg(not(target_arch = "wasm32"))]
            _tri_blas,
            #[cfg(not(target_arch = "wasm32"))]
            _sphere_blas,
            spheres_buf,
            tri_geoms_buf,
            tri_attribs_buf,
            env_tex,
            dynamic: dynamic_region,
            scene_data_buf,
            env_view,
            atlas_view,
            accum_buf,
            has_light_cache: light_cache,
            cache_offset: accum_size,
            stats_buf,
            #[cfg(not(target_arch = "wasm32"))]
            readback_accum_buf,
            #[cfg(not(target_arch = "wasm32"))]
            readback_stats_buf,
            uniforms,
            sample_params_buf,
            band_offsets_buf,
            restir_ray_counts_buf,
            restir: None,
            restir_enabled: false,
            curr_camera: *camera,
            max_pixels_per_dispatch: MAX_PIXELS_PER_DISPATCH,
            width,
            height,
            total_samples: 0,
            batch_size,
            stack_size,
            accel_build_secs,
            accel_memory_bytes,
            adapter_name,
        })
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Override the per-dispatch pixel budget used to split large frames into bands
    /// (default `MAX_PIXELS_PER_DISPATCH`). Mainly for tests and tuning.
    #[allow(dead_code)]
    pub fn set_max_pixels_per_dispatch(&mut self, pixels: u32) {
        self.max_pixels_per_dispatch = pixels.max(4);
    }

    /// Traversal stack size compiled into the shader for this scene's BVH.
    #[allow(dead_code)]
    pub fn stack_size(&self) -> u32 {
        self.stack_size
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn accum_buffer(&self) -> &wgpu::Buffer {
        &self.accum_buf
    }

    pub fn stats_buffer(&self) -> &wgpu::Buffer {
        &self.stats_buf
    }

    #[allow(dead_code)]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn accel_build_secs(&self) -> f64 {
        self.accel_build_secs
    }

    pub fn accel_memory_bytes(&self) -> u64 {
        self.accel_memory_bytes
    }

    pub fn set_depth(&mut self, max_depth: u32) {
        self.uniforms.max_depth = max_depth;
    }

    pub fn max_batch_size(&self) -> u32 {
        self.batch_size
    }

    #[allow(dead_code)]
    pub fn set_batch_size(&mut self, batch_size: u32) {
        self.batch_size = batch_size.max(1);
    }

    #[allow(dead_code)]
    pub fn total_samples(&self) -> u32 {
        self.total_samples
    }

    /// Update camera uniforms in-place (caller should also encode a reset).
    pub fn set_camera(&mut self, camera: &Camera) {
        self.curr_camera = *camera;
        let cam_fields = camera_to_uniform_fields(camera);
        self.uniforms.cam_origin_lens = cam_fields[0];
        self.uniforms.cam_lower_left = cam_fields[1];
        self.uniforms.cam_horizontal = cam_fields[2];
        self.uniforms.cam_vertical = cam_fields[3];
        self.uniforms.cam_u = cam_fields[4];
        self.uniforms.cam_v = cam_fields[5];
    }

    /// Trace at most `depth` bounces in the image columns left of `x` (`x` = 0: off).
    pub fn set_depth_split(&mut self, x: u32, depth: u32) {
        self.uniforms.split_x = x;
        self.uniforms.split_depth = depth.max(1);
    }

    /// Decorrelate the frames of a moving scene (0 = the normal sequence). Set with a reset.
    pub fn set_frame_seed(&mut self, seed: u32) {
        self.uniforms.frame_seed = seed;
    }

    /// Cap the luminance of light found by bounced rays (`None` = unbiased). Set with a reset.
    pub fn set_indirect_clamp(&mut self, max_luminance: Option<f32>) {
        self.uniforms.indirect_clamp = max_luminance.unwrap_or(0.0);
    }

    /// Use the light cache from the next sample on, or not (`None`). Does nothing without one.
    pub fn set_light_cache(&mut self, settings: Option<LightCacheUse>) {
        let on = self.has_light_cache && settings.is_some();
        let LightCacheUse { keep, refresh, from_bounce } = settings.unwrap_or(LightCacheUse::STEADY);
        self.uniforms.cache_base = if on { (self.cache_offset / 16) as u32 } else { 0 };
        self.uniforms.cache_keep = keep.clamp(2, 250) as f32;
        self.uniforms.cache_refresh = refresh;
        self.uniforms.cache_from = from_bounce;
    }

    /// Forget the light cache, after an edit.
    pub fn encode_clear_light_cache(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.has_light_cache {
            encoder.clear_buffer(&self.accum_buf, self.cache_offset, None);
        }
    }

    /// Whether spheres can be moved, added and edited (`update_spheres`, ...).
    pub fn is_dynamic(&self) -> bool {
        self.dynamic.is_some()
    }

    /// Most spheres a dynamic scene can hold.
    pub fn max_spheres(&self) -> usize {
        self.dynamic.as_ref().map_or(0, |d| d.max_spheres)
    }

    /// Upload the scene's spheres (moved, added or edited) and rebuild their BVH region.
    /// The mesh BVH is untouched, so the cost does not depend on the triangle count.
    pub fn update_spheres(&mut self, scene: &Scene) {
        let Some(d) = &self.dynamic else { return };
        let n = scene.spheres.len().min(d.max_spheres);
        let mut gpu: Vec<GpuSphere> = scene.spheres[..n].iter().map(GpuSphere::from).collect();
        for l in scene.lights.iter().filter(|l| (l.prim_ref & PRIM_TRI_BIT) == 0) {
            if let Some(s) = gpu.get_mut(l.prim_ref as usize) {
                s.param2 = l.select_prob as f32;
            }
        }
        self.queue.write_buffer(&self.spheres_buf, 0, bytemuck::cast_slice(&gpu));
        let entries = sphere_entries(&scene.spheres[..n], d.first_entry, d.max_spheres);
        let bytes: Vec<u32> = entries
            .iter()
            .flat_map(|e| {
                let f = |v: [f32; 3]| v.map(f32::to_bits);
                let (lo, hi) = (f(e.bmin), f(e.bmax));
                [lo[0], lo[1], lo[2], e.leaf, hi[0], hi[1], hi[2], e.miss]
            })
            .collect();
        if let Some(nodes) = &self.nodes_buf {
            self.queue.write_buffer(nodes, d.byte_offset, bytemuck::cast_slice(&bytes));
        }
        self.uniforms.sphere_count = n as u32;
    }

    /// Upload the triangles and boxes of the props that moved.
    pub fn update_props(&mut self, scene: &Scene, moved: &[usize]) {
        let (Some(d), Some(nodes)) = (&self.dynamic, &self.nodes_buf) else { return };
        for &i in moved {
            let (prop, region) = (&scene.props[i], &d.props[i]);
            let entries = region.entries(scene, prop);
            let offset = d.base_offset + region.first_entry as u64 * 32;
            self.queue.write_buffer(nodes, offset, bytemuck::cast_slice(&entries));
            let (geoms, attribs): (Vec<_>, Vec<_>) = prop
                .tris
                .clone()
                .map(|t| {
                    let mat = d.tri_material[region.first_tri as usize + t - prop.tris.start];
                    pack_tri(&scene.tri_geoms[t], &scene.tri_attribs[t], mat)
                })
                .unzip();
            let first = region.first_tri as u64;
            self.queue.write_buffer(
                &self.tri_geoms_buf,
                first * std::mem::size_of::<GpuTriGeom>() as u64,
                bytemuck::cast_slice(&geoms),
            );
            self.queue.write_buffer(
                &self.tri_attribs_buf,
                first * std::mem::size_of::<GpuTriAttrib>() as u64,
                bytemuck::cast_slice(&attribs),
            );
        }
    }

    /// First and last material record of a prop, by which the denoiser recognises it.
    pub fn prop_materials(&self, i: usize) -> Option<(u32, u32)> {
        let d = self.dynamic.as_ref()?;
        let p = d.props.get(i)?;
        let end = d.props.get(i + 1).map_or(d.tri_material.len(), |next| next.first_tri as usize);
        let records = &d.tri_material[p.first_tri as usize..end];
        Some((*records.iter().min()?, *records.iter().max()?))
    }

    /// Upload lights and the light-selection probabilities stored with emissive surfaces.
    /// Call after `Scene::rebuild_lights`, together with `update_spheres`.
    pub fn update_lights(&mut self, scene: &Scene) {
        let Some(d) = &mut self.dynamic else { return };
        let mut data = Vec::with_capacity(scene.lights.len());
        for l in scene.lights.iter().take(d.max_lights) {
            let (gpu_ref, mat) = if (l.prim_ref & PRIM_TRI_BIT) == 0 {
                (l.prim_ref, 0.0)
            } else {
                let gti = d.tri_order[(l.prim_ref & !PRIM_TRI_BIT) as usize];
                let mat = d.tri_material[gti as usize];
                d.materials[mat as usize * 2 + 1][2] = l.select_prob as f32;
                (gti | PRIM_TRI_BIT, f32::from_bits(mat))
            };
            data.push([f32::from_bits(gpu_ref), l.select_prob as f32, l.cdf as f32, mat]);
        }
        if !d.materials.is_empty() {
            self.queue.write_buffer(&self.scene_data_buf, 0, bytemuck::cast_slice(&d.materials));
        }
        if !data.is_empty() {
            let offset = self.uniforms.lights_offset as u64 * 16;
            self.queue.write_buffer(&self.scene_data_buf, offset, bytemuck::cast_slice(&data));
        }
        self.uniforms.light_count = data.len() as u32;
        // ReSTIR caches the light count and reservoirs refer to the old lights.
        self.restir = None;
        if self.restir_enabled {
            self.ensure_restir();
        }
    }

    /// Whether two scene triangles share one GPU material record (and so change together).
    pub fn shares_material(&self, a: usize, b: usize) -> bool {
        let Some(d) = &self.dynamic else { return a == b };
        d.tri_material[d.tri_order[a] as usize] == d.tri_material[d.tri_order[b] as usize]
    }

    /// Replace the (untextured) material of scene triangle `tri`'s GPU material record; all
    /// triangles sharing the record change. Upload with `update_lights`.
    pub fn set_triangle_material(&mut self, tri: usize, material: Material) {
        if let Some(d) = &mut self.dynamic {
            let id = d.tri_material[d.tri_order[tri] as usize] as usize;
            let enc = encode_material(material, NO_TEX, 0.0);
            d.materials[id * 2] = enc[0];
            d.materials[id * 2 + 1] = enc[1];
        }
    }

    /// Replace the environment map's contents. Its size must match the current one; returns
    /// false (and changes nothing) otherwise.
    pub fn update_env(&mut self, env: &crate::hdr::EnvMap, intensity: f64) -> bool {
        let (w, h) = (self.uniforms.env_width, self.uniforms.env_height);
        if self.uniforms.has_env == 0 || (env.width as u32, env.height as u32) != (w, h) {
            return false;
        }
        let px: Vec<f32> = env
            .pixels
            .iter()
            .zip(&env.p_uv)
            .flat_map(|(c, &p)| [c.x as f32, c.y as f32, c.z as f32, p as f32])
            .collect();
        self.queue.write_texture(
            self.env_tex.as_image_copy(),
            bytemuck::cast_slice(&px),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 16), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let cdf: Vec<f32> = env.marginal_cdf.iter().chain(&env.cond_cdf).map(|&v| v as f32).collect();
        let offset = self.uniforms.env_cdf_offset as u64 * 16;
        self.queue.write_buffer(&self.scene_data_buf, offset, bytemuck::cast_slice(&cdf));
        self.uniforms.env_intensity = intensity as f32;
        true
    }

    pub fn restir_enabled(&self) -> bool {
        self.restir_enabled
    }

    pub fn restir_active(&self) -> bool {
        self.restir_enabled && self.uniforms.light_count > 0 && self.uniforms.integrator != 0
    }

    pub fn set_restir(&mut self, enabled: bool) {
        self.restir_enabled = enabled;
        if enabled {
            self.ensure_restir();
        }
    }

    pub fn reset_restir_history(&mut self) {
        if let Some(ref mut r) = self.restir {
            r.history_valid = false;
            r.prev_camera = self.curr_camera;
            r.prev_sample_idx = 0;
        }
    }

    pub fn set_prev_camera(&mut self, cam: &Camera) {
        if let Some(ref mut r) = self.restir {
            r.prev_camera = *cam;
        }
    }

    fn init_restir(&self) -> GpuReSTIR {
        let (gbufs, shadow_buf) = GpuReSTIR::allocate_shared_buffers(&self.device, self.width, self.height);
        let mk_pt_bg = |buf: &wgpu::Buffer| {
            Self::create_bind_group(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buf,
                self.nodes_buf.as_ref(),
                self.bvh_indices_buf.as_ref(),
                #[cfg(not(target_arch = "wasm32"))]
                self.tlas.as_ref(),
                &self.spheres_buf,
                &self.tri_geoms_buf,
                &self.tri_attribs_buf,
                &self.scene_data_buf,
                buf,
                &self.stats_buf,
                &self.env_view,
                &self.atlas_view,
            )
        };
        let pt_g0 = mk_pt_bg(&gbufs[0]);
        let pt_g1 = mk_pt_bg(&gbufs[1]);
        let pt_sh = mk_pt_bg(&shadow_buf);
        GpuReSTIR::new(
            &self.device,
            self.width,
            self.height,
            &self.spheres_buf,
            &self.tri_geoms_buf,
            &self.scene_data_buf,
            &self.accum_buf,
            [pt_g0, pt_g1],
            pt_sh,
            gbufs,
            shadow_buf,
            &self.curr_camera,
            self.uniforms.light_count,
            self.uniforms.lights_offset,
            self.uniforms.sphere_count,
            self.uniforms.tri_count,
        )
    }

    fn ensure_restir(&mut self) {
        if self.restir_pipelines.is_none() {
            self.restir_pipelines = Some(["restir_primary", "restir_shadow_vis"].map(|entry| {
                self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&self.pipeline_layout),
                    module: &self.shader,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
            }));
        }
        if self.restir.is_none() {
            self.restir = Some(self.init_restir());
        }
    }

    /// Update integrator uniform (`naive` / `nee` / `mis`).
    /// Path-tracing pipeline matching the current fog state (see `set_fog`).
    fn active_pipeline(&self) -> &wgpu::ComputePipeline {
        if self.fog_active == self.pipeline_has_fog {
            &self.pipeline
        } else {
            self.pipeline_alt.as_ref().unwrap_or(&self.pipeline)
        }
    }

    /// Change (or remove) the fog; takes effect on the next encoded samples. Accumulation
    /// should be reset by the caller.
    pub fn set_fog(&mut self, fog: Option<crate::scene::Fog>) {
        self.fog_active = fog.is_some();
        if self.fog_active != self.pipeline_has_fog && self.pipeline_alt.is_none() {
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pathtracer-wgsl-fog-variant"),
                source: wgpu::ShaderSource::Wgsl(with_fog_const(&self.shader_src, self.fog_active).into()),
            });
            self.pipeline_alt = Some(self.device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("pathtracer-pipeline-fog-variant"),
                    layout: Some(&self.pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                },
            ));
        }
        let [p, a, lo, hi] = fog_uniforms(fog);
        self.uniforms.fog_params = p;
        self.uniforms.fog_albedo = a;
        self.uniforms.fog_min = lo;
        self.uniforms.fog_max = hi;
    }

    pub fn set_integrator(&mut self, integrator: Integrator) {
        self.uniforms.integrator = match integrator {
            Integrator::Naive => 0,
            Integrator::Nee => 1,
            Integrator::Mis => 2,
        };
    }

    /// Reallocate accumulation buffers for a new viewport size without rebuilding BVH/textures.
    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if (width, height) == (self.width, self.height) {
            return;
        }
        self.width = width;
        self.height = height;
        self.uniforms.width = width;
        self.uniforms.height = height;
        self.total_samples = 0;

        let accum_size = (width as u64) * (height as u64) * 48;
        let old = (self.cache_offset, self.accum_buf.clone());
        self.accum_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: accum_size + if self.has_light_cache { LIGHT_CACHE_BYTES } else { 0 },
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.readback_accum_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback-accum"),
                size: accum_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        self.cache_offset = accum_size;
        if self.has_light_cache {
            // What the cache learned doesn't depend on the image size.
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&old.1, old.0, &self.accum_buf, accum_size, LIGHT_CACHE_BYTES);
            self.queue.submit(Some(encoder.finish()));
        }
        self.bind_group = Self::create_bind_group(
            &self.device,
            &self.bind_group_layout,
            &self.uniform_buf,
            self.nodes_buf.as_ref(),
            self.bvh_indices_buf.as_ref(),
            #[cfg(not(target_arch = "wasm32"))]
            self.tlas.as_ref(),
            &self.spheres_buf,
            &self.tri_geoms_buf,
            &self.tri_attribs_buf,
            &self.scene_data_buf,
            &self.accum_buf,
            &self.stats_buf,
            &self.env_view,
            &self.atlas_view,
        );
        if self.restir.is_some() {
            self.restir = Some(self.init_restir());
        }
    }

    /// Encode non-blocking accumulation + ray-counter clear into `encoder`.
    pub fn encode_reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.total_samples = 0;
        encoder.clear_buffer(&self.accum_buf, 0, Some(self.width as u64 * self.height as u64 * 48));
        encoder.clear_buffer(&self.stats_buf, 0, None);
    }

    /// Encode one non-blocking compute pass tracing `samples` (clamped to `1..=max_batch_size()`)
    /// into `encoder` without polling or blocking.
    pub fn encode_samples(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        samples: u32,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> u32 {
        self.encode_samples_ex(encoder, samples, None, timestamp_writes)
    }

    /// Extended `encode_samples` that also accepts separate `restir_ts_writes` (only used when
    /// ReSTIR DI is active and `cur_batch == 1`, so pass timestamps never interleave).
    pub fn encode_samples_ex(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        samples: u32,
        restir_ts_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> u32 {
        if self.restir_active() {
            return self.encode_samples_restir(
                encoder,
                samples,
                restir_ts_writes,
                timestamp_writes,
            );
        }

        let cur_batch = samples
            .clamp(1, self.batch_size.max(1))
            .min(MAX_DISPATCHES_PER_ENCODE);
        self.uniforms.sample_offset = self.total_samples;
        self.uniforms.batch_samples = 1;
        self.uniforms.restir_flags = 0;
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&self.uniforms));

        // One dispatch per sample instead of one dispatch looping over all samples.
        // A single long dispatch can exceed the OS GPU watchdog (Windows TDR is 2 s)
        // on slower GPUs, which resets the driver and makes the browser block WebGPU.
        // Short dispatches give the GPU scheduler preemption points between samples.
        let params: Vec<[u32; 2]> = (0..cur_batch)
            .map(|i| [self.total_samples + i, 1])
            .collect();
        self.queue
            .write_buffer(&self.sample_params_buf, 0, bytemuck::cast_slice(&params));
        let params_dst_offset = std::mem::offset_of!(GpuUniforms, sample_offset) as u64;

        // Split the frame into horizontal bands (one band unless the frame exceeds
        // MAX_PIXELS_PER_DISPATCH pixels).
        let rows = band_rows(self.width, self.height, self.max_pixels_per_dispatch);
        let bands = self.height.div_ceil(rows).min(MAX_BANDS);
        let offsets: Vec<u32> = (0..bands).map(|b| b * rows).collect();
        self.queue
            .write_buffer(&self.band_offsets_buf, 0, bytemuck::cast_slice(&offsets));
        let row_dst_offset = std::mem::offset_of!(GpuUniforms, row_offset) as u64;

        let wg_x = self.width.div_ceil(8);
        for i in 0..cur_batch {
            encoder.copy_buffer_to_buffer(
                &self.sample_params_buf,
                i as u64 * SAMPLE_PARAMS_STRIDE,
                &self.uniform_buf,
                params_dst_offset,
                SAMPLE_PARAMS_STRIDE,
            );
            for b in 0..bands {
                encoder.copy_buffer_to_buffer(
                    &self.band_offsets_buf,
                    b as u64 * 4,
                    &self.uniform_buf,
                    row_dst_offset,
                    4,
                );
                let band_h = rows.min(self.height - b * rows);
                // Timestamps bracket the whole frame: begin on the first pass, end on the last.
                let first = i == 0 && b == 0;
                let last = i + 1 == cur_batch && b + 1 == bands;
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
                    label: Some("pathtracer-pass"),
                    timestamp_writes: ts,
                });
                pass.set_pipeline(self.active_pipeline());
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(wg_x, band_h.div_ceil(4), 1);
            }
        }

        self.total_samples += cur_batch;
        self.uniforms.sample_offset = self.total_samples;
        cur_batch
    }

    fn encode_samples_restir(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        samples: u32,
        restir_ts_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
        trace_ts_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> u32 {
        self.ensure_restir();
        let cam_moved = {
            let r = self.restir.as_ref().unwrap();
            (r.prev_camera.origin - self.curr_camera.origin).length() > 1e-9
                || (r.prev_camera.at - self.curr_camera.at).length() > 1e-9
                || (r.prev_camera.vfov_deg - self.curr_camera.vfov_deg).abs() > 1e-9
                || (r.prev_camera.aperture - self.curr_camera.aperture).abs() > 1e-9
        };
        let max_batch = if cam_moved {
            1
        } else {
            self.batch_size.max(1)
        };
        let cur_batch = samples
            .clamp(1, max_batch)
            .min(restir::MAX_RESTIR_SAMPLES_PER_ENCODE);

        self.uniforms.sample_offset = self.total_samples;
        self.uniforms.batch_samples = 1;
        self.uniforms.restir_flags = 1;
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&self.uniforms));

        let pt_params: Vec<[u32; 2]> = (0..cur_batch)
            .map(|i| [self.total_samples + i, 1])
            .collect();
        self.queue
            .write_buffer(&self.sample_params_buf, 0, bytemuck::cast_slice(&pt_params));
        let pt_params_dst = std::mem::offset_of!(GpuUniforms, sample_offset) as u64;

        let rows_pt = band_rows(self.width, self.height, self.max_pixels_per_dispatch);
        let bands_pt = self.height.div_ceil(rows_pt).min(MAX_BANDS);
        let pt_offsets: Vec<u32> = (0..bands_pt).map(|b| b * rows_pt).collect();
        self.queue
            .write_buffer(&self.band_offsets_buf, 0, bytemuck::cast_slice(&pt_offsets));
        let pt_row_dst = std::mem::offset_of!(GpuUniforms, row_offset) as u64;

        let r_ref = self.restir.as_mut().unwrap();
        let restir_uni = r_ref.make_uniforms(
            &self.curr_camera,
            &r_ref.prev_camera,
            self.uniforms.light_count,
            self.uniforms.lights_offset,
            self.uniforms.sphere_count,
            self.uniforms.tri_count,
        );
        self.queue
            .write_buffer(&r_ref.uniform_buf, 0, bytemuck::bytes_of(&restir_uni));

        let (rows_r, bands_r) = r_ref.restir_band_layout();
        let mut band_params = Vec::with_capacity(bands_r as usize);
        let mut ray_counts = Vec::with_capacity(bands_r as usize * 3);
        for b in 0..bands_r {
            let off = b * rows_r;
            let bh = rows_r.min(self.height - off);
            let bpx = self.width * bh;
            band_params.push([off, bh]);
            ray_counts.push(bpx);
            ray_counts.push(bpx * 2);
            ray_counts.push(bpx * restir::RESTIR_SPATIAL_K * 2);
        }
        self.queue
            .write_buffer(&r_ref.band_params_buf, 0, bytemuck::cast_slice(&band_params));
        self.queue.write_buffer(
            &self.restir_ray_counts_buf,
            0,
            bytemuck::cast_slice(&ray_counts),
        );

        let pt_band_params: Vec<[u32; 2]> = (0..bands_pt)
            .map(|b| {
                let off = b * rows_pt;
                [off, rows_pt.min(self.height - off)]
            })
            .collect();
        self.queue.write_buffer(
            &r_ref.pt_band_params_buf,
            0,
            bytemuck::cast_slice(&pt_band_params),
        );

        let r_sample_params: Vec<[u32; 4]> = (0..cur_batch)
            .map(|i| {
                let sidx = self.total_samples + i;
                let prev_s = if i == 0 { r_ref.prev_sample_idx } else { sidx - 1 };
                let tvalid = u32::from(r_ref.history_valid || i > 0);
                [sidx, prev_s, tvalid, 0]
            })
            .collect();
        self.queue.write_buffer(
            &r_ref.sample_params_buf,
            0,
            bytemuck::cast_slice(&r_sample_params),
        );

        let r_sample_dst = std::mem::offset_of!(restir::RestirUniforms, sample_idx) as u64;
        let r_band_dst = std::mem::offset_of!(restir::RestirUniforms, row_offset) as u64;
        let pt_ray_count_dst = std::mem::offset_of!(GpuUniforms, restir_ray_count) as u64;
        let wg_x = self.width.div_ceil(8);

        let split_ts = cur_batch == 1;
        fn ts_opt<'a>(
            t: &Option<wgpu::ComputePassTimestampWrites<'a>>,
            begin: bool,
            end: bool,
        ) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
            t.as_ref().and_then(|tw| {
                let b = if begin { tw.beginning_of_pass_write_index } else { None };
                let e = if end { tw.end_of_pass_write_index } else { None };
                (b.is_some() || e.is_some()).then_some(wgpu::ComputePassTimestampWrites {
                    query_set: tw.query_set,
                    beginning_of_pass_write_index: b,
                    end_of_pass_write_index: e,
                })
            })
        }

        for i in 0..cur_batch {
            let ping = r_ref.ping;
            let tvalid = r_ref.history_valid || i > 0;

            encoder.copy_buffer_to_buffer(
                &self.sample_params_buf,
                i as u64 * SAMPLE_PARAMS_STRIDE,
                &self.uniform_buf,
                pt_params_dst,
                SAMPLE_PARAMS_STRIDE,
            );
            encoder.copy_buffer_to_buffer(
                &r_ref.sample_params_buf,
                i as u64 * 16,
                &r_ref.uniform_buf,
                r_sample_dst,
                16,
            );

            // 1. Primary-hit G-buffer
            for b in 0..bands_pt {
                encoder.copy_buffer_to_buffer(
                    &self.band_offsets_buf,
                    b as u64 * 4,
                    &self.uniform_buf,
                    pt_row_dst,
                    4,
                );
                let bh = rows_pt.min(self.height - b * rows_pt);
                let begin = i == 0 && b == 0;
                let ts = if split_ts {
                    ts_opt(&restir_ts_writes, begin, false)
                } else {
                    ts_opt(&trace_ts_writes, begin, false)
                };
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("restir-primary"),
                    timestamp_writes: ts,
                });
                pass.set_pipeline(&self.restir_pipelines.as_ref().expect("ensure_restir ran")[0]);
                pass.set_bind_group(0, &r_ref.pt_gbuffer_bgs[ping], &[]);
                pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
            }

            // 2. Initial RIS candidates + 1 shadow ray per pixel
            for b in 0..bands_r {
                let bh = rows_r.min(self.height - b * rows_r);
                let r_cnt = ray_counts[b as usize * 3];
                encoder.copy_buffer_to_buffer(
                    &r_ref.band_params_buf,
                    b as u64 * 8,
                    &r_ref.uniform_buf,
                    r_band_dst,
                    8,
                );
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir-initial"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&r_ref.initial_pipeline);
                    pass.set_bind_group(0, &r_ref.group_a_bgs[ping], &[]);
                    pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                }
                encoder.copy_buffer_to_buffer(
                    &self.restir_ray_counts_buf,
                    (b as u64 * 3) * 4,
                    &self.uniform_buf,
                    pt_ray_count_dst,
                    4,
                );
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir-shadow-init"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.restir_pipelines.as_ref().expect("ensure_restir ran")[1]);
                    pass.set_bind_group(0, &r_ref.pt_shadow_bg, &[]);
                    pass.dispatch_workgroups(r_cnt.div_ceil(64), 1, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir-apply-vis"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&r_ref.apply_vis_pipeline);
                    pass.set_bind_group(0, &r_ref.group_a_bgs[ping], &[]);
                    pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                }
            }

            // 3. Temporal reuse (B1 reprojection + Talbot MIS)
            if tvalid {
                for b in 0..bands_r {
                    let bh = rows_r.min(self.height - b * rows_r);
                    let r_cnt = ray_counts[b as usize * 3 + 1];
                    encoder.copy_buffer_to_buffer(
                        &r_ref.band_params_buf,
                        b as u64 * 8,
                        &r_ref.uniform_buf,
                        r_band_dst,
                        8,
                    );
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("restir-temporal-prep"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&r_ref.temporal_prep_pipeline);
                        pass.set_bind_group(0, &r_ref.group_b_bgs[ping], &[]);
                        pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                    }
                    encoder.copy_buffer_to_buffer(
                        &self.restir_ray_counts_buf,
                        (b as u64 * 3 + 1) * 4,
                        &self.uniform_buf,
                        pt_ray_count_dst,
                        4,
                    );
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("restir-shadow-temporal"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.restir_pipelines.as_ref().expect("ensure_restir ran")[1]);
                        pass.set_bind_group(0, &r_ref.pt_shadow_bg, &[]);
                        pass.dispatch_workgroups(r_cnt.div_ceil(64), 1, 1);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("restir-temporal-combine"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&r_ref.temporal_combine_pipeline);
                        pass.set_bind_group(0, &r_ref.group_b_bgs[ping], &[]);
                        pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                    }
                }
            }

            // 4. Spatial reuse (Pairwise MIS, k=4)
            for b in 0..bands_r {
                let bh = rows_r.min(self.height - b * rows_r);
                let r_cnt = ray_counts[b as usize * 3 + 2];
                encoder.copy_buffer_to_buffer(
                    &r_ref.band_params_buf,
                    b as u64 * 8,
                    &r_ref.uniform_buf,
                    r_band_dst,
                    8,
                );
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir-spatial-prep"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&r_ref.spatial_prep_pipeline);
                    pass.set_bind_group(0, &r_ref.group_a_bgs[ping], &[]);
                    pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                }
                encoder.copy_buffer_to_buffer(
                    &self.restir_ray_counts_buf,
                    (b as u64 * 3 + 2) * 4,
                    &self.uniform_buf,
                    pt_ray_count_dst,
                    4,
                );
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir-shadow-spatial"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.restir_pipelines.as_ref().expect("ensure_restir ran")[1]);
                    pass.set_bind_group(0, &r_ref.pt_shadow_bg, &[]);
                    pass.dispatch_workgroups(r_cnt.div_ceil(64), 1, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir-spatial-combine"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&r_ref.spatial_combine_pipeline);
                    pass.set_bind_group(0, &r_ref.group_a_bgs[ping], &[]);
                    pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                }
            }

            // 5. Shade primary DI + indirect path tracer + Welford accum finish
            for b in 0..bands_pt {
                let bh = rows_pt.min(self.height - b * rows_pt);
                encoder.copy_buffer_to_buffer(
                    &r_ref.pt_band_params_buf,
                    b as u64 * 8,
                    &r_ref.uniform_buf,
                    r_band_dst,
                    8,
                );
                encoder.copy_buffer_to_buffer(
                    &self.band_offsets_buf,
                    b as u64 * 4,
                    &self.uniform_buf,
                    pt_row_dst,
                    4,
                );
                {
                    let ts = if split_ts && b + 1 == bands_pt {
                        ts_opt(&restir_ts_writes, false, true)
                    } else {
                        None
                    };
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir-shade-primary"),
                        timestamp_writes: ts,
                    });
                    pass.set_pipeline(&r_ref.shade_primary_pipeline);
                    pass.set_bind_group(0, &r_ref.group_c_bgs[ping], &[]);
                    pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                }
                {
                    let ts = if split_ts {
                        ts_opt(&trace_ts_writes, b == 0, false)
                    } else {
                        None
                    };
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pathtracer-restir"),
                        timestamp_writes: ts,
                    });
                    pass.set_pipeline(if self.fog_active == self.pipeline_has_fog { &self.pipeline } else { self.pipeline_alt.as_ref().unwrap_or(&self.pipeline) });
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                }
                {
                    let last = i + 1 == cur_batch && b + 1 == bands_pt;
                    let ts = if split_ts {
                        ts_opt(&trace_ts_writes, false, b + 1 == bands_pt)
                    } else {
                        ts_opt(&trace_ts_writes, false, last)
                    };
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir-finish-accum"),
                        timestamp_writes: ts,
                    });
                    pass.set_pipeline(&r_ref.finish_accum_pipeline);
                    pass.set_bind_group(0, &r_ref.group_c_bgs[ping], &[]);
                    pass.dispatch_workgroups(wg_x, bh.div_ceil(4), 1);
                }
            }

            r_ref.ping = 1 - ping;
            r_ref.history_valid = true;
            r_ref.prev_camera = self.curr_camera;
            r_ref.prev_sample_idx = self.total_samples + i;
        }

        self.total_samples += cur_batch;
        self.uniforms.sample_offset = self.total_samples;
        cur_batch
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(dead_code)]
    pub fn reset_camera(&mut self, camera: &Camera) {
        self.set_camera(camera);
        self.reset_accumulation();
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(dead_code)]
    pub fn reset_accumulation(&mut self) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("reset-encoder"),
            });
        self.encode_reset(&mut encoder);
        self.queue.submit(Some(encoder.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_samples(&mut self, samples: u32) {
        if self.restir_active() {
            let mut remaining = samples;
            let rows = band_rows(self.width, self.height, self.max_pixels_per_dispatch);
            let bands = self.height.div_ceil(rows);
            let batch = if bands > 1 { 1 } else { self.batch_size.min(4) };
            while remaining > 0 {
                let cur = remaining.min(batch);
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("restir-offline-encoder"),
                        });
                let done = self.encode_samples_restir(&mut encoder, cur, None, None);
                self.queue.submit(Some(encoder.finish()));
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                remaining -= done;
            }
            self.uniforms.row_offset = 0;
            return;
        }
        self.uniforms.restir_flags = 0;
        let mut remaining = samples;
        let wg_x = self.width.div_ceil(8);
        // Big frames are split into horizontal bands (separate submissions) so no single
        // dispatch runs long enough to trip an OS GPU watchdog.
        let rows = band_rows(self.width, self.height, self.max_pixels_per_dispatch);
        let bands = self.height.div_ceil(rows);
        // Keep the work per submission bounded: fewer samples per batch when banding.
        let batch = if bands > 1 { 1 } else { self.batch_size };
        let mut in_flight: Option<wgpu::SubmissionIndex> = None;

        while remaining > 0 {
            let cur_batch = remaining.min(batch);
            self.uniforms.sample_offset = self.total_samples;
            self.uniforms.batch_samples = cur_batch;
            for b in 0..bands {
                self.uniforms.row_offset = b * rows;
                self.queue
                    .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&self.uniforms));
                let band_h = rows.min(self.height - b * rows);
                let mut encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pathtracer-encoder"),
                    });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pathtracer-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(self.active_pipeline());
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.dispatch_workgroups(wg_x, band_h.div_ceil(4), 1);
                }
                let sub = self.queue.submit(Some(encoder.finish()));
                // Keep at most two submissions in flight: the GPU never idles between
                // batches, and the queue stays short.
                if let Some(prev) = std::mem::replace(&mut in_flight, sub) {
                    let _ = self.device.poll(wgpu::PollType::Wait {
                        submission_index: Some(prev),
                        timeout: None,
                    });
                }
            }

            self.total_samples += cur_batch;
            remaining -= cur_batch;
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.uniforms.row_offset = 0;
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_image(&self) -> Vec<Color> {
        pollster::block_on(self.read_image_async())
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn read_packed_accum_async(&self) -> Vec<[f32; 4]> {
        let size = (self.width as u64) * (self.height as u64) * 48;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-accum-encoder"),
            });
        encoder.copy_buffer_to_buffer(&self.accum_buf, 0, &self.readback_accum_buf, 0, size);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_accum_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("GPU readback channel closed")
            .expect("failed to map GPU readback buffer");

        let data = slice
            .get_mapped_range()
            .expect("failed to get mapped range for readback buffer");
        let raw: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.readback_accum_buf.unmap();
        raw
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub async fn read_image_async(&self) -> Vec<Color> {
        let raw = self.read_packed_accum_async().await;
        let inv = 1.0 / (self.total_samples.max(1) as f64);
        raw.as_chunks::<3>()
            .0
            .iter()
            .map(|c| {
                let p = c[0];
                Color::new(p[0] as f64 * inv, p[1] as f64 * inv, p[2] as f64 * inv)
            })
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_aovs(&self) -> AovBuffers {
        pollster::block_on(self.read_aovs_async())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub async fn read_aovs_async(&self) -> AovBuffers {
        let raw = self.read_packed_accum_async().await;

        let n = self.total_samples;
        let inv = 1.0 / (n.max(1) as f64);
        let var_denom = if n >= 2 {
            (n as f64) * ((n - 1) as f64)
        } else {
            1.0
        };

        let n_px = (self.width as usize) * (self.height as usize);
        let mut color = Vec::with_capacity(n_px);
        let mut albedo = Vec::with_capacity(n_px);
        let mut normal = Vec::with_capacity(n_px);
        let mut depth = Vec::with_capacity(n_px);
        let mut variance = Vec::with_capacity(n_px);

        for px in raw.as_chunks::<3>().0 {
            let acc = px[0];
            let ad = px[1];
            let nm = px[2];
            color.push(Color::new(acc[0] as f64 * inv, acc[1] as f64 * inv, acc[2] as f64 * inv));
            albedo.push(Color::new(ad[0] as f64 * inv, ad[1] as f64 * inv, ad[2] as f64 * inv));
            normal.push(Vec3::new(nm[0] as f64 * inv, nm[1] as f64 * inv, nm[2] as f64 * inv));
            depth.push(ad[3] as f64 * inv);
            variance.push(if n >= 2 {
                (acc[3] as f64 / var_denom).max(0.0)
            } else {
                0.0
            });
        }

        let mut aovs = AovBuffers {
            width: self.width as usize,
            height: self.height as usize,
            color,
            albedo,
            normal,
            depth,
            variance,
        };

        if n < 2 {
            aovs.variance = compute_spatial_variance_cpu(&aovs, &DenoiseConfig::default(), 4);
        }

        aovs
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn total_rays(&self) -> u64 {
        pollster::block_on(self.total_rays_async())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub async fn total_rays_async(&self) -> u64 {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-stats-encoder"),
            });
        encoder.copy_buffer_to_buffer(&self.stats_buf, 0, &self.readback_stats_buf, 0, 8);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_stats_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("GPU stats channel closed")
            .expect("failed to map GPU stats buffer");

        let data = slice
            .get_mapped_range()
            .expect("failed to get mapped range for stats buffer");
        let words: &[u32] = bytemuck::cast_slice(&data);
        let total = ((words[1] as u64) << 32) | (words[0] as u64);
        drop(data);
        self.readback_stats_buf.unmap();
        total
    }
}
