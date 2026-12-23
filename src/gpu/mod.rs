//! GPU compute path tracer backend using `wgpu`.
//!
//! Designed to be independent of the CLI so it can be reused by an interactive
//! viewer or a WebGPU (`wasm32`) build.

pub mod denoise;
pub mod restir;
pub mod temporal;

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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSphere {
    center_radius: [f32; 4],
    albedo_param: [f32; 4],
    mat_type: u32,
    param2: f32,
    /// Cauchy dispersion B (dielectrics), else 0.
    dispersion: f32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTriGeom {
    p0x: f32,
    p0y: f32,
    p0z: f32,
    p1x: f32,
    p1y: f32,
    p1z: f32,
    p2x: f32,
    p2y: f32,
    p2z: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTriAttrib {
    n0_u0: [f32; 4],
    n1_v0: [f32; 4],
    n2_u1: [f32; 4],
    uv12_mat: [f32; 4],
}

/// Material record (2 vec4). The 4th word of the second vec4 is the packed bump map
/// (`NO_BUMP` unless `MaterialTable::intern` sets one) or, for dielectrics, the Cauchy
/// dispersion coefficient as f32.
fn encode_material(m: Material, tex_id: u32, light_prob: f32) -> [[f32; 4]; 2] {
    let word4 = match m {
        Material::Dielectric { dispersion, .. } => dispersion,
        _ => f32::from_bits(NO_BUMP),
    };
    let (mat_type, albedo, param1, param2) = match m {
        Material::Lambertian { albedo } => (0u32, albedo, 0.0f32, 0.0f32),
        Material::Metal { albedo, roughness } => (1u32, albedo, roughness as f32, 0.0f32),
        // Dielectrics carry their interior absorption σa in the colour slot.
        Material::Dielectric { ior, roughness, absorption: a, .. } => (
            2u32,
            Color::new(a[0] as f64, a[1] as f64, a[2] as f64),
            ior as f32,
            roughness as f32,
        ),
        Material::Emissive { color } => (3u32, color, 0.0f32, light_prob),
    };
    [
        [albedo.x as f32, albedo.y as f32, albedo.z as f32, param1],
        [
            f32::from_bits(mat_type),
            f32::from_bits(tex_id),
            param2,
            word4,
        ],
    ]
}

impl From<&Sphere> for GpuSphere {
    fn from(s: &Sphere) -> Self {
        let dispersion = match s.material {
            Material::Dielectric { dispersion, .. } => dispersion,
            _ => 0.0,
        };
        let (mat_type, albedo, param, param2) = match s.material {
            Material::Lambertian { albedo } => (0, albedo, 0.0, 0.0),
            Material::Metal { albedo, roughness } => (1, albedo, roughness as f32, 0.0),
            Material::Dielectric { ior, roughness, absorption: a, .. } => (
                2,
                Color::new(a[0] as f64, a[1] as f64, a[2] as f64),
                ior as f32,
                roughness as f32,
            ),
            Material::Emissive { color } => (3, color, 0.0, 0.0),
        };
        Self {
            center_radius: [
                s.center.x as f32,
                s.center.y as f32,
                s.center.z as f32,
                s.radius as f32,
            ],
            albedo_param: [albedo.x as f32, albedo.y as f32, albedo.z as f32, param],
            mat_type,
            param2,
            dispersion,
            _pad2: 0,
        }
    }
}

const MIXED_LEAF_BIT: u32 = 0x4000_0000;
const LEAF_TRI_BIT: u32 = 0x2000_0000;
const DIRECT_LEAF_MAX_COUNT: usize = 8;
const DIRECT_LEAF_INDEX_LIMIT: u32 = 1 << 26;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBvhNode {
    left_min: [f32; 3],
    left_child: u32,
    left_max: [f32; 3],
    right_child: u32,
    right_min: [f32; 3],
    _pad0: u32,
    right_max: [f32; 3],
    _pad1: u32,
}

struct FlattenedBvh {
    spheres: Vec<GpuSphere>,
    tri_geoms: Vec<GpuTriGeom>,
    tri_attribs: Vec<GpuTriAttrib>,
    materials: Vec<[f32; 4]>,
    lights: Vec<[f32; 4]>,
    nodes: Vec<GpuBvhNode>,
    bvh_indices: Vec<u32>,
    prim_order_offset: u32,
    root: u32,
    /// Scene triangle index -> GPU triangle index.
    tri_order: Vec<u32>,
}

fn encode_leaf_ref(
    prim_order: &[u32],
    start: usize,
    count: usize,
    out_leaves: &mut Vec<u32>,
) -> u32 {
    if (1..=DIRECT_LEAF_MAX_COUNT).contains(&count) {
        let slice = &prim_order[start..start + count];
        let first = slice[0];
        let is_tri = (first & PRIM_TRI_BIT) != 0;
        let base = first & !PRIM_TRI_BIT;
        if base < DIRECT_LEAF_INDEX_LIMIT
            && slice.iter().enumerate().all(|(i, &p)| {
                (p & PRIM_ALPHA_BIT) == 0
                    && ((p & PRIM_TRI_BIT) != 0) == is_tri
                    && (p & PRIM_INDEX_MASK) == base + i as u32
            })
        {
            let tri_flag = if is_tri { LEAF_TRI_BIT } else { 0 };
            return LEAF_BIT | tri_flag | (((count as u32) - 1) << 26) | base;
        }
    }
    let leaf_idx = (out_leaves.len() / 2) as u32;
    out_leaves.push(start as u32);
    out_leaves.push(count as u32);
    LEAF_BIT | MIXED_LEAF_BIT | leaf_idx
}

fn flatten_node(
    src: &[BvhNode],
    idx: usize,
    prim_order: &[u32],
    out_nodes: &mut Vec<GpuBvhNode>,
    out_leaves: &mut Vec<u32>,
) -> (u32, [f32; 3], [f32; 3]) {
    match src[idx] {
        BvhNode::Leaf {
            bounds,
            start,
            count,
        } => {
            let leaf_ref = encode_leaf_ref(prim_order, start, count, out_leaves);
            let (lo, hi) = aabb_to_f32_conservative(bounds);
            (leaf_ref, lo, hi)
        }
        BvhNode::Inner { left, right, .. } => {
            let me = out_nodes.len();
            out_nodes.push(GpuBvhNode::zeroed());
            let (l_ref, l_min, l_max) = flatten_node(src, left, prim_order, out_nodes, out_leaves);
            let (r_ref, r_min, r_max) = flatten_node(src, right, prim_order, out_nodes, out_leaves);
            out_nodes[me] = GpuBvhNode {
                left_min: l_min,
                left_child: l_ref,
                left_max: l_max,
                right_child: r_ref,
                right_min: r_min,
                _pad0: 0,
                right_max: r_max,
                _pad1: 0,
            };
            let lo = [
                l_min[0].min(r_min[0]),
                l_min[1].min(r_min[1]),
                l_min[2].min(r_min[2]),
            ];
            let hi = [
                l_max[0].max(r_max[0]),
                l_max[1].max(r_max[1]),
                l_max[2].max(r_max[2]),
            ];
            (me as u32, lo, hi)
        }
    }
}

fn mat_dedup_key(m: Material, tex_id: u32) -> [u64; 5] {
    match m {
        Material::Lambertian { albedo } => [
            0,
            (albedo.x as f32).to_bits() as u64,
            (albedo.y as f32).to_bits() as u64,
            (albedo.z as f32).to_bits() as u64,
            tex_id as u64,
        ],
        Material::Metal { albedo, roughness } => [
            1,
            (albedo.x as f32).to_bits() as u64,
            (albedo.y as f32).to_bits() as u64,
            (albedo.z as f32).to_bits() as u64,
            (((roughness as f32).to_bits() as u64) << 32) | (tex_id as u64),
        ],
        Material::Dielectric { ior, roughness, dispersion, absorption: a } => [
            2,
            (ior as f32).to_bits() as u64,
            (roughness as f32).to_bits() as u64,
            dispersion.to_bits() as u64 | ((a[2].to_bits() as u64) << 32),
            a[0].to_bits() as u64 | ((a[1].to_bits() as u64) << 32),
        ],
        Material::Emissive { color } => [
            3,
            (color.x as f32).to_bits() as u64,
            (color.y as f32).to_bits() as u64,
            (color.z as f32).to_bits() as u64,
            0,
        ],
    }
}

struct MaterialTable {
    data: Vec<[f32; 4]>,
    map: HashMap<[u64; 5], u32>,
    /// The previous triangle's material.
    last: Option<([u64; 5], u32)>,
    /// Packed bump word per base texture id (see `encode_bump`).
    bumps: Vec<u32>,
}

/// No bump/normal map in a material record's 4th word.
pub const NO_BUMP: u32 = 0xFFFF_FFFF;

/// Pack a bump map into one u32 (the material record's free 4th word):
/// bit 31 = tangent-space normal map (else height map), bits 24..30 = strength * 16
/// (0..7.94), bits 0..23 = bump texture id.
fn encode_bump(b: &crate::image::BumpMap) -> u32 {
    let kind = if b.kind == crate::image::BumpKind::Normal { 1u32 << 31 } else { 0 };
    let q = (b.strength * 16.0).round().clamp(0.0, 127.0) as u32;
    kind | (q << 24) | (b.tex as u32 & 0x00FF_FFFF)
}

impl MaterialTable {
    fn new(texture_bumps: &[Option<crate::image::BumpMap>]) -> Self {
        Self {
            data: Vec::new(),
            map: HashMap::new(),
            last: None,
            bumps: texture_bumps
                .iter()
                .map(|b| b.as_ref().map_or(NO_BUMP, encode_bump))
                .collect(),
        }
    }

    /// A new record, even if there is an equal one.
    fn add(&mut self, a: &crate::scene::TriAttrib) -> u32 {
        self.data.extend(encode_material(a.material, a.tex_id, 0.0));
        (self.data.len() / 2 - 1) as u32
    }

    fn intern(&mut self, a: &crate::scene::TriAttrib, light_prob: f32) -> u32 {
        if matches!(a.material, Material::Emissive { .. }) {
            let id = (self.data.len() / 2) as u32;
            let enc = encode_material(a.material, NO_TEX, light_prob);
            self.data.push(enc[0]);
            self.data.push(enc[1]);
            id
        } else {
            let key = mat_dedup_key(a.material, a.tex_id);
            // Neighbouring triangles mostly share their material.
            if let Some((_, id)) = self.last.as_ref().filter(|(k, _)| *k == key) {
                return *id;
            }
            let id = if let Some(&id) = self.map.get(&key) {
                id
            } else {
                let id = (self.data.len() / 2) as u32;
                let mut enc = encode_material(a.material, a.tex_id, 0.0);
                if !matches!(a.material, Material::Dielectric { .. }) {
                    let bump = self.bumps.get(a.tex_id as usize).copied().unwrap_or(NO_BUMP);
                    enc[1][3] = f32::from_bits(bump);
                }
                self.data.push(enc[0]);
                self.data.push(enc[1]);
                self.map.insert(key, id);
                id
            };
            self.last = Some((key, id));
            id
        }
    }
}

fn pack_tri(
    g: &crate::scene::TriGeom,
    a: &crate::scene::TriAttrib,
    mat_id: u32,
) -> (GpuTriGeom, GpuTriAttrib) {
    (
        GpuTriGeom {
            p0x: g.p0.x as f32,
            p0y: g.p0.y as f32,
            p0z: g.p0.z as f32,
            p1x: g.p1.x as f32,
            p1y: g.p1.y as f32,
            p1z: g.p1.z as f32,
            p2x: g.p2.x as f32,
            p2y: g.p2.y as f32,
            p2z: g.p2.z as f32,
        },
        GpuTriAttrib {
            n0_u0: [a.n0.x as f32, a.n0.y as f32, a.n0.z as f32, a.uv0[0] as f32],
            n1_v0: [a.n1.x as f32, a.n1.y as f32, a.n1.z as f32, a.uv0[1] as f32],
            n2_u1: [a.n2.x as f32, a.n2.y as f32, a.n2.z as f32, a.uv1[0] as f32],
            uv12_mat: [
                a.uv1[1] as f32,
                a.uv2[0] as f32,
                a.uv2[1] as f32,
                f32::from_bits(mat_id),
            ],
        },
    )
}

fn build_tri_light_probs(scene: &Scene) -> Vec<f32> {
    let mut probs = vec![0.0f32; scene.tri_geoms.len()];
    for l in &scene.lights {
        if (l.prim_ref & PRIM_TRI_BIT) != 0 {
            probs[(l.prim_ref & !PRIM_TRI_BIT) as usize] = l.select_prob as f32;
        }
    }
    probs
}

fn build_gpu_lights(
    scene: &Scene,
    orig_to_gpu_sphere: &[u32],
    orig_to_gpu_tri: &[u32],
    spheres: &mut [GpuSphere],
    tri_attribs: &[GpuTriAttrib],
) -> Vec<[f32; 4]> {
    scene
        .lights
        .iter()
        .map(|l| {
            let (gpu_ref, extra) = if (l.prim_ref & PRIM_TRI_BIT) == 0 {
                let gi = orig_to_gpu_sphere[l.prim_ref as usize];
                spheres[gi as usize].param2 = l.select_prob as f32;
                (gi, 0.0f32)
            } else {
                let gti = orig_to_gpu_tri[(l.prim_ref & !PRIM_TRI_BIT) as usize];
                (gti | PRIM_TRI_BIT, tri_attribs[gti as usize].uv12_mat[3])
            };
            [
                f32::from_bits(gpu_ref),
                l.select_prob as f32,
                l.cdf as f32,
                extra,
            ]
        })
        .collect()
}

/// Flatten the scene and its BVH2 for the GPU. With `dynamic`, spheres keep their scene
/// order and stay out of the nodes: they live in the dynamic region (`DynamicRegion`).
fn flatten_scene_bvh(scene: &Scene, dynamic: bool) -> FlattenedBvh {
    if scene.static_tris() == 0 && scene.props.is_empty() && (scene.spheres.is_empty() || dynamic) {
        let mut spheres: Vec<GpuSphere> = scene.spheres.iter().map(GpuSphere::from).collect();
        let identity: Vec<u32> = (0..spheres.len() as u32).collect();
        let lights = build_gpu_lights(scene, &identity, &[], &mut spheres, &[]);
        return FlattenedBvh {
            spheres,
            tri_geoms: Vec::new(),
            tri_attribs: Vec::new(),
            materials: Vec::new(),
            lights,
            nodes: Vec::new(),
            bvh_indices: Vec::new(),
            prim_order_offset: 0,
            root: EMPTY_CHILD,
            tri_order: Vec::new(),
        };
    }

    let owned_bvh;
    let bvh = match scene.accel() {
        Accel::Bvh2(b) if dynamic || !scene.dynamic => b,
        _ => {
            owned_bvh = Bvh::build_with_attribs(&scene.spheres, &scene.tri_geoms, &scene.tri_attribs);
            &owned_bvh
        }
    };

    let mut orig_to_gpu_sphere = vec![0u32; scene.spheres.len()];
    let mut orig_to_gpu_tri = vec![0u32; scene.tri_geoms.len()];
    let mut spheres: Vec<GpuSphere> = Vec::with_capacity(scene.spheres.len());
    let mut tri_geoms: Vec<GpuTriGeom> = Vec::with_capacity(scene.tri_geoms.len());
    let mut tri_attribs: Vec<GpuTriAttrib> = Vec::with_capacity(scene.tri_geoms.len());
    let mut mat_table = MaterialTable::new(&scene.texture_bumps);
    let mut prim_order: Vec<u32> = Vec::with_capacity(bvh.order().len());
    let tri_light_prob = build_tri_light_probs(scene);

    for &orig_ref in bvh.order() {
        if (orig_ref & PRIM_TRI_BIT) == 0 {
            let si = orig_ref as usize;
            let gpu_idx = spheres.len() as u32;
            orig_to_gpu_sphere[si] = gpu_idx;
            spheres.push(GpuSphere::from(&scene.spheres[si]));
            prim_order.push(gpu_idx);
        } else {
            let ti = (orig_ref & PRIM_INDEX_MASK) as usize;
            let alpha_bit = orig_ref & PRIM_ALPHA_BIT;
            let gpu_idx = tri_geoms.len() as u32;
            orig_to_gpu_tri[ti] = gpu_idx;
            let a = &scene.tri_attribs[ti];
            let mat_id = mat_table.intern(a, tri_light_prob[ti]);
            let (tg, ta) = pack_tri(&scene.tri_geoms[ti], a, mat_id);
            tri_geoms.push(tg);
            tri_attribs.push(ta);
            prim_order.push(gpu_idx | PRIM_TRI_BIT | alpha_bit);
        }
    }

    if dynamic {
        // Props follow the static triangles, in their own leaf order. Each has a material
        // record of its own, by which the temporal denoiser recognises it.
        for p in &scene.props {
            let mat_id = mat_table.add(&scene.tri_attribs[p.tris.start]);
            for ti in p.tris.clone() {
                orig_to_gpu_tri[ti] = tri_geoms.len() as u32;
                let (tg, ta) = pack_tri(&scene.tri_geoms[ti], &scene.tri_attribs[ti], mat_id);
                tri_geoms.push(tg);
                tri_attribs.push(ta);
            }
        }
        spheres = scene.spheres.iter().map(GpuSphere::from).collect();
        orig_to_gpu_sphere = (0..spheres.len() as u32).collect();
    }
    let lights = build_gpu_lights(
        scene,
        &orig_to_gpu_sphere,
        &orig_to_gpu_tri,
        &mut spheres,
        &tri_attribs,
    );

    let mut nodes = Vec::with_capacity(bvh.node_count());
    let mut leaves = Vec::new();
    let (root, _, _) = flatten_node(bvh.nodes(), 0, &prim_order, &mut nodes, &mut leaves);
    let prim_order_offset = leaves.len() as u32;
    if !leaves.is_empty() {
        leaves.extend(prim_order);
    }

    FlattenedBvh {
        spheres,
        tri_geoms,
        tri_attribs,
        materials: mat_table.data,
        lights,
        nodes,
        bvh_indices: leaves,
        prim_order_offset,
        root,
        tri_order: orig_to_gpu_tri,
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct HwrtSceneData {
    spheres: Vec<GpuSphere>,
    sphere_aabbs: Vec<[f32; 6]>,
    tri_geoms: Vec<GpuTriGeom>,
    tri_attribs: Vec<GpuTriAttrib>,
    materials: Vec<[f32; 4]>,
    lights: Vec<[f32; 4]>,
    opaque_tri_count: u32,
    alpha_tri_start: u32,
    emissive_tri_start: u32,
}

#[cfg(not(target_arch = "wasm32"))]
fn prepare_hwrt_scene(scene: &Scene) -> HwrtSceneData {
    let mut spheres: Vec<GpuSphere> = scene.spheres.iter().map(GpuSphere::from).collect();
    let sphere_aabbs: Vec<[f32; 6]> = scene
        .spheres
        .iter()
        .map(|s| {
            let (lo, hi) = aabb_to_f32_conservative(Aabb::of_sphere(s));
            [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
        })
        .collect();
    let orig_to_gpu_sphere: Vec<u32> = (0..scene.spheres.len() as u32).collect();

    let n_tris = scene.tri_geoms.len();
    let mut opaque_ids = Vec::new();
    let mut alpha_ids = Vec::new();
    let mut emissive_ids = Vec::new();
    for (ti, a) in scene.tri_attribs.iter().enumerate() {
        if a.has_alpha && a.tex_id != NO_TEX {
            alpha_ids.push(ti);
        } else if matches!(a.material, Material::Emissive { .. }) {
            emissive_ids.push(ti);
        } else {
            opaque_ids.push(ti);
        }
    }

    let opaque_tri_count = opaque_ids.len() as u32;
    let alpha_tri_start = opaque_tri_count;
    let emissive_tri_start = opaque_tri_count + alpha_ids.len() as u32;

    let mut orig_to_gpu_tri = vec![0u32; n_tris];
    let mut tri_geoms = Vec::with_capacity(n_tris);
    let mut tri_attribs = Vec::with_capacity(n_tris);
    let mut mat_table = MaterialTable::new(&scene.texture_bumps);
    let tri_light_prob = build_tri_light_probs(scene);

    for ti in opaque_ids
        .into_iter()
        .chain(alpha_ids)
        .chain(emissive_ids)
    {
        let gpu_idx = tri_geoms.len() as u32;
        orig_to_gpu_tri[ti] = gpu_idx;
        let a = &scene.tri_attribs[ti];
        let mat_id = mat_table.intern(a, tri_light_prob[ti]);
        let (tg, ta) = pack_tri(&scene.tri_geoms[ti], a, mat_id);
        tri_geoms.push(tg);
        tri_attribs.push(ta);
    }

    let lights = build_gpu_lights(
        scene,
        &orig_to_gpu_sphere,
        &orig_to_gpu_tri,
        &mut spheres,
        &tri_attribs,
    );

    HwrtSceneData {
        spheres,
        sphere_aabbs,
        tri_geoms,
        tri_attribs,
        materials: mat_table.data,
        lights,
        opaque_tri_count,
        alpha_tri_start,
        emissive_tri_start,
    }
}

struct PackedAtlas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    rects: Vec<[f32; 4]>,
}

fn pack_texture_atlas(textures: &[Texture], max_dim: u32) -> Result<PackedAtlas, String> {
    if textures.is_empty() {
        return Ok(PackedAtlas {
            width: 1,
            height: 1,
            pixels: vec![255, 255, 255, 255],
            rects: Vec::new(),
        });
    }

    let mut order: Vec<usize> = (0..textures.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(textures[i].height));

    let max_d = max_dim as usize;
    let candidates = [2048usize, 4096, 8192, max_d];
    for &aw in &candidates {
        if aw > max_d {
            continue;
        }
        let mut x = 0usize;
        let mut y = 0usize;
        let mut row_h = 0usize;
        let mut rects = vec![[0usize; 4]; textures.len()];
        let mut fits = true;

        for &ti in &order {
            let tw = textures[ti].width;
            let th = textures[ti].height;
            if tw > aw {
                fits = false;
                break;
            }
            if x + tw > aw {
                y += row_h;
                x = 0;
                row_h = 0;
            }
            if y + th > max_d {
                fits = false;
                break;
            }
            rects[ti] = [x, y, tw, th];
            x += tw;
            row_h = row_h.max(th);
        }
        let ah = (y + row_h).max(1);
        if fits && ah <= max_d {
            let mut atlas = vec![0u8; aw * ah * 4];
            let mut gpu_rects = Vec::with_capacity(textures.len());
            for (ti, r) in rects.iter().enumerate() {
                let [rx, ry, tw, th] = *r;
                let src = &textures[ti].rgba_srgb;
                for row in 0..th {
                    let s_off = row * tw * 4;
                    let d_off = ((ry + row) * aw + rx) * 4;
                    atlas[d_off..d_off + tw * 4].copy_from_slice(&src[s_off..s_off + tw * 4]);
                }
                gpu_rects.push([
                    f32::from_bits(rx as u32),
                    f32::from_bits(ry as u32),
                    f32::from_bits(tw as u32),
                    f32::from_bits(th as u32),
                ]);
            }
            return Ok(PackedAtlas {
                width: aw as u32,
                height: ah as u32,
                pixels: atlas,
                rects: gpu_rects,
            });
        }
    }

    Err(format!(
        "textures exceed GPU max_texture_dimension_2d={max_dim}"
    ))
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
    static TEST_TRAVERSAL_OVERRIDE: std::cell::Cell<Option<TraversalMode>> = const { std::cell::Cell::new(None) };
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

/// One entry of the threaded (skip-pointer) BVH: box, leaf ref (0 = inner) and the index
/// of the first entry after this entry's subtree.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ThreadEntry {
    bmin: [f32; 3],
    leaf: u32,
    bmax: [f32; 3],
    miss: u32,
}

/// Main ray directions with their own copy of the static list: +x, -x, +y, -y, +z, -z.
const THREADED_ORDERS: usize = 6;

/// Largest threaded BVH stored in all six orders; bigger scenes get a single list.
const MAX_ORDERED_BYTES: usize = 256 << 20;

/// The static list in every order (or just one if that would be too big for `max_bytes`),
/// one after the other, and the length of each. Links leaving a list go to the end of all of
/// them, where the dynamic spheres follow.
fn build_threaded_orders(nodes: &[GpuBvhNode], root: u32, max_bytes: usize) -> (Vec<ThreadEntry>, u32) {
    if root == EMPTY_CHILD || (root & LEAF_BIT) != 0 || nodes.is_empty() {
        return (Vec::new(), 0);
    }
    let len = 2 * nodes.len() + 1;
    let bytes = len * THREADED_ORDERS * std::mem::size_of::<ThreadEntry>();
    if bytes > max_bytes.min(MAX_ORDERED_BYTES) {
        return (build_threaded(nodes, root, 0), 0);
    }
    let mut out = Vec::with_capacity(len * THREADED_ORDERS + 4 * DYNAMIC_SPHERE_HEADROOM);
    for order in 0..THREADED_ORDERS {
        append_threaded(nodes, root, order, (len * THREADED_ORDERS) as u32, &mut out);
    }
    (out, len as u32)
}

/// One list on its own.
fn build_threaded(nodes: &[GpuBvhNode], root: u32, order: usize) -> Vec<ThreadEntry> {
    let mut out = Vec::new();
    if root != EMPTY_CHILD && (root & LEAF_BIT) == 0 && !nodes.is_empty() {
        append_threaded(nodes, root, order, 2 * nodes.len() as u32 + 1, &mut out);
    }
    out
}

/// Append the depth-first skip-pointer list of the flattened BVH2 (whose nodes store their
/// children's boxes). The first entry is the root's box. The child nearer to rays of direction
/// `order` (see `THREADED_ORDERS`) comes first. Links that leave the list go to `end`.
fn append_threaded(nodes: &[GpuBvhNode], root: u32, order: usize, end: u32, out: &mut Vec<ThreadEntry>) {
    let (axis, backwards) = (order / 2, order % 2 == 1);
    let list_end = out.len() + 2 * nodes.len() + 1;
    let link = |next: usize| if next == list_end { end } else { next as u32 };
    let r = &nodes[root as usize];
    let root_min = [0, 1, 2].map(|a| r.left_min[a].min(r.right_min[a]));
    let root_max = [0, 1, 2].map(|a| r.left_max[a].max(r.right_max[a]));
    // Iterative DFS; `miss` is patched when a subtree is finished.
    enum Work {
        Visit(u32, [f32; 3], [f32; 3]),
        Close(usize),
    }
    let mut work = Vec::with_capacity(128);
    work.push(Work::Visit(root, root_min, root_max));
    while let Some(w) = work.pop() {
        match w {
            Work::Visit(child, bmin, bmax) => {
                let idx = out.len();
                if (child & LEAF_BIT) != 0 {
                    out.push(ThreadEntry { bmin, leaf: child, bmax, miss: link(idx + 1) });
                } else {
                    out.push(ThreadEntry { bmin, leaf: 0, bmax, miss: 0 });
                    let n = &nodes[child as usize];
                    let left = Work::Visit(n.left_child, n.left_min, n.left_max);
                    let right = Work::Visit(n.right_child, n.right_min, n.right_max);
                    let left_first = (n.left_min[axis] + n.left_max[axis] <= n.right_min[axis] + n.right_max[axis])
                        != backwards;
                    // Stack order: the last one pushed is visited first; closing comes last.
                    work.push(Work::Close(idx));
                    work.extend(if left_first { [right, left] } else { [left, right] });
                }
            }
            Work::Close(idx) => out[idx].miss = link(out.len()),
        }
    }
    debug_assert_eq!(out.len(), list_end);
}

/// Extra spheres that can be added to a dynamic scene at runtime.
pub const DYNAMIC_SPHERE_HEADROOM: usize = 96;

/// Movable spheres in the threaded BVH.
///
/// The threaded BVH is one depth-first list that is walked front to back, so appending the
/// entries of a second, small BVH over the spheres after the static mesh entries gives a
/// combined BVH without any change to the traversal shader. The region has a fixed capacity
/// (the entry count is a shader constant); unused entries are ended by a box that is never
/// hit and whose `miss` link leaves the list.
struct DynamicRegion {
    /// Index of the first dynamic entry in the threaded list, and its byte offset.
    first_entry: u32,
    byte_offset: u64,
    max_spheres: usize,
    max_lights: usize,
    /// CPU copy of the material records, for edits.
    materials: Vec<[f32; 4]>,
    /// Scene triangle index -> GPU triangle index, and GPU triangle -> material record.
    tri_order: Vec<u32>,
    tri_material: Vec<u32>,
    props: Vec<PropRegion>,
    /// Byte offset of the threaded list.
    base_offset: u64,
}

/// A prop's part of the threaded list: its BVH as built once, with boxes that are recomputed
/// around the triangles wherever they are now.
struct PropRegion {
    first_tri: u32,
    first_entry: u32,
    /// Leaf reference and miss link of every entry. BVH nodes are stored depth first, so node
    /// i is entry i and a subtree ends where the next one starts.
    links: Vec<(u32, u32)>,
}

impl PropRegion {
    fn new(prop: &crate::props::Prop, first_tri: u32, first_entry: u32) -> Self {
        let nodes = prop.bvh.nodes();
        let mut links = vec![(0u32, 0u32); nodes.len()];
        for i in (0..nodes.len()).rev() {
            links[i] = match nodes[i] {
                BvhNode::Leaf { start, count, .. } => {
                    assert!(count <= 8, "prop BVH leaf too large");
                    let leaf = LEAF_BIT | LEAF_TRI_BIT | (count as u32 - 1) << 26 | (first_tri + start as u32);
                    (leaf, first_entry + i as u32 + 1)
                }
                BvhNode::Inner { right, .. } => (0, links[right].1),
            };
        }
        Self { first_tri, first_entry, links }
    }

    fn entries(&self, scene: &Scene, prop: &crate::props::Prop) -> Vec<ThreadEntry> {
        let nodes = prop.bvh.nodes();
        let mut boxes = vec![Aabb::EMPTY; nodes.len()];
        for i in (0..nodes.len()).rev() {
            boxes[i] = match nodes[i] {
                BvhNode::Leaf { start, count, .. } => scene.tri_geoms[prop.tris.start + start..][..count]
                    .iter()
                    .fold(Aabb::EMPTY, |b, g| b.union(Aabb::of_triangle(g))),
                BvhNode::Inner { left, right, .. } => boxes[left].union(boxes[right]),
            };
        }
        boxes
            .iter()
            .zip(&self.links)
            .map(|(b, &(leaf, miss))| {
                let (bmin, bmax) = aabb_to_f32_conservative(*b);
                ThreadEntry { bmin, leaf, bmax, miss }
            })
            .collect()
    }
}

fn tri_bounds(scene: &Scene) -> ([f32; 3], [f32; 3]) {
    let mut b = Aabb::of_triangle(&scene.tri_geoms[0]);
    for t in &scene.tri_geoms[1..] {
        b = b.union(Aabb::of_triangle(t));
    }
    aabb_to_f32_conservative(b)
}

/// Conservative f32 box (min, max).
type Box3 = ([f32; 3], [f32; 3]);

fn sphere_box(s: &Sphere) -> Box3 {
    aabb_to_f32_conservative(Aabb::of_sphere(s))
}

fn union_box(a: Box3, b: Box3) -> Box3 {
    (std::array::from_fn(|k| a.0[k].min(b.0[k])), std::array::from_fn(|k| a.1[k].max(b.1[k])))
}

fn half_area(b: &Box3) -> f64 {
    let d: [f64; 3] = std::array::from_fn(|k| (b.1[k] - b.0[k]) as f64);
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
}

/// Threaded BVH over the spheres (one per leaf, full SAH sweep), padded to `2 * capacity`
/// entries. Links are absolute, starting at `first`.
fn sphere_entries(spheres: &[Sphere], first: u32, capacity: usize) -> Vec<ThreadEntry> {
    fn build(items: &mut [(u32, Box3)], first: u32, out: &mut Vec<ThreadEntry>) {
        let bounds = items.iter().skip(1).fold(items[0].1, |a, b| union_box(a, b.1));
        let me = out.len();
        out.push(ThreadEntry { bmin: bounds.0, leaf: 0, bmax: bounds.1, miss: 0 });
        if items.len() == 1 {
            // Direct sphere leaf of one primitive (see `test_leaf` in WGSL).
            out[me].leaf = LEAF_BIT | items[0].0;
        } else {
            let n = items.len();
            let mut best = (f64::INFINITY, 0usize, n / 2);
            let sort = |items: &mut [(u32, Box3)], k: usize| {
                items.sort_by(|a, b| (a.1 .0[k] + a.1 .1[k]).total_cmp(&(b.1 .0[k] + b.1 .1[k])));
            };
            for axis in 0..3 {
                sort(items, axis);
                let mut right = vec![0.0; n];
                let mut acc = items[n - 1].1;
                for i in (1..n).rev() {
                    acc = union_box(acc, items[i].1);
                    right[i] = half_area(&acc);
                }
                let mut acc = items[0].1;
                for i in 1..n {
                    let cost = half_area(&acc) * i as f64 + right[i] * (n - i) as f64;
                    if cost < best.0 {
                        best = (cost, axis, i);
                    }
                    acc = union_box(acc, items[i].1);
                }
            }
            sort(items, best.1);
            let (l, r) = items.split_at_mut(best.2);
            build(l, first, out);
            build(r, first, out);
        }
        out[me].miss = first + out.len() as u32;
    }
    let total = 2 * capacity;
    let mut out = Vec::with_capacity(total);
    let mut items: Vec<_> = spheres.iter().take(capacity).enumerate().map(|(i, s)| (i as u32, sphere_box(s))).collect();
    if !items.is_empty() {
        build(&mut items, first, &mut out);
    }
    let end = first + total as u32;
    // A point beyond every ray's reach. (An inverted box would be hit by *every* ray: the slab
    // test sorts its corners.)
    out.resize(total, ThreadEntry { bmin: [1e30; 3], leaf: 0, bmax: [1e30; 3], miss: end });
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

/// Rows per band for a given width: a multiple of the workgroup height (4) covering at
/// most `MAX_PIXELS_PER_DISPATCH` pixels (at least one workgroup row).
pub(crate) fn band_rows(width: u32, height: u32, max_pixels: u32) -> u32 {
    let rows = (max_pixels / width.max(1)).max(4) / 4 * 4;
    rows.min(height.div_ceil(4) * 4).max(4)
}

/// Largest pixel count whose per-pixel buffers fit this device's limits.
pub fn max_render_pixels(limits: &wgpu::Limits) -> u64 {
    let binding = limits.max_storage_buffer_binding_size;
    binding.min(limits.max_buffer_size) / BYTES_PER_PIXEL_MAX_BUFFER
}
/// Byte size of one `(sample_offset, batch_samples)` entry.
const SAMPLE_PARAMS_STRIDE: u64 = 8;
/// Smallest / largest traversal stack compiled into the shader.
const MIN_STACK_SIZE: u32 = 32;
const MAX_STACK_SIZE: u32 = 128;

/// Maximum number of inner nodes on any root-to-leaf path of the flattened BVH.
/// Near-child-first traversal defers at most one sibling per inner node on the
/// current path, so this bounds the number of live stack entries.
fn gpu_bvh_inner_depth(nodes: &[GpuBvhNode], root: u32) -> u32 {
    if root == EMPTY_CHILD || (root & LEAF_BIT) != 0 || nodes.is_empty() {
        return 0;
    }
    let mut max_depth = 0u32;
    let mut stack = vec![(root, 1u32)];
    while let Some((idx, depth)) = stack.pop() {
        max_depth = max_depth.max(depth);
        let node = &nodes[idx as usize];
        for child in [node.left_child, node.right_child] {
            if (child & LEAF_BIT) == 0 && child != EMPTY_CHILD {
                stack.push((child, depth + 1));
            }
        }
    }
    max_depth
}

/// Traversal stack size for a BVH: at least the inner-node depth, rounded up to a
/// multiple of 8, never below the tuned default of 32.
fn stack_size_for_depth(depth: u32) -> u32 {
    depth.div_ceil(8).saturating_mul(8).clamp(MIN_STACK_SIZE, MAX_STACK_SIZE)
}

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

        let has_alpha = scene
            .tri_attribs
            .iter()
            .any(|a| a.has_alpha && a.tex_id != NO_TEX);

        let mut dynamic_region: Option<DynamicRegion> = None;
        // Threaded BVH: entries, and entries per ordered list.
        let threaded_size: (u32, u32);
        // A buffer with the given pieces of data one after the other.
        let create_ro_storage = |label: &str, data: &[&[u8]], extra: wgpu::BufferUsages| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: data.iter().map(|d| d.len() as u64).sum(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            });
            let mut offset = 0;
            for piece in data.iter().filter(|d| !d.is_empty()) {
                queue.write_buffer(&buf, offset, piece);
                offset += piece.len() as u64;
            }
            buf
        };

        #[cfg(not(target_arch = "wasm32"))]
        let (
            spheres_vec,
            tri_geoms_vec,
            tri_attribs_vec,
            materials_vec,
            lights_vec,
            nodes_buf,
            bvh_indices_buf,
            tlas,
            tri_blas,
            sphere_blas,
            bvh_root,
            prim_order_offset,
            stack_size,
            shader_src,
            hwrt_meta,
            sw_accel_bytes,
            sw_accel_secs,
        ) = if is_hwrt {
            threaded_size = (0, 0);
            let hw = prepare_hwrt_scene(scene);
            let wgsl_src = format!(
                "enable wgpu_ray_query;\nconst HAS_TRIS: bool = {};\nconst HAS_ALPHA: bool = {};\nconst TRACE_IN_KERNEL: bool = {};\nconst DEBUG_STAGE: u32 = {}u;\nconst ALPHA_TRI_OFFSET: u32 = {}u;\nconst ALPHA_TRI_START: u32 = {}u;\nconst EMISSIVE_TRI_START: u32 = {}u;\n{}\n{}\n{}",
                !scene.tri_geoms.is_empty(),
                has_alpha,
                TRACE_IN_KERNEL.load(Ordering::Relaxed),
                DEBUG_STAGE.load(Ordering::Relaxed),
                hw.opaque_tri_count,
                hw.alpha_tri_start,
                hw.emissive_tri_start,
                include_str!("pathtracer.wgsl"),
                include_str!("traversal_hwrt.wgsl"),
                ray_count_wgsl(current_ray_count_mode())
            );
            (
                hw.spheres,
                hw.tri_geoms,
                hw.tri_attribs,
                hw.materials,
                hw.lights,
                None,
                None,
                None,
                None,
                None,
                EMPTY_CHILD,
                0u32,
                0u32,
                wgsl_src,
                Some((hw.sphere_aabbs, hw.opaque_tri_count)),
                0u64,
                0.0f64,
            )
        } else {
            let t_sw = std::time::Instant::now();
            let is_dynamic = scene.dynamic && traversal == TraversalMode::Threaded;
            let flat = flatten_scene_bvh(scene, is_dynamic);
            let inner_depth = gpu_bvh_inner_depth(&flat.nodes, flat.root);
            let stack_size = stack_size_for_depth(inner_depth);
            if inner_depth > stack_size {
                eprintln!(
                    "warning: BVH inner depth {inner_depth} exceeds GPU traversal stack {stack_size}; \
                     some far children may be skipped"
                );
            }
            let node_count = flat.nodes.len().max(1) as u32;
            // Threaded mode never reads the tree itself, only the lists made from it.
            let threaded_mode = traversal == TraversalMode::Threaded;
            let node_count = if threaded_mode { 1 } else { node_count };
            let (mut threaded, threaded_stride) = if threaded_mode {
                build_threaded_orders(&flat.nodes, flat.root, device.limits().max_storage_buffer_binding_size as usize / 2)
            } else {
                (Vec::new(), 0)
            };
            let threaded_base = node_count;
            let mut bvh_root = flat.root;
            if is_dynamic {
                if flat.root != EMPTY_CHILD && (flat.root & LEAF_BIT) != 0 {
                    // A handful of triangles: a single static leaf.
                    let (bmin, bmax) = tri_bounds(scene);
                    threaded = vec![ThreadEntry { bmin, leaf: flat.root, bmax, miss: 1 }];
                }
                let first_entry = threaded.len() as u32;
                let max_spheres = flat.spheres.len() + DYNAMIC_SPHERE_HEADROOM;
                threaded.extend(sphere_entries(&scene.spheres, first_entry, max_spheres));
                let mut props = Vec::new();
                for p in &scene.props {
                    let region = PropRegion::new(p, flat.tri_order[p.tris.start], threaded.len() as u32);
                    threaded.extend(region.entries(scene, p));
                    props.push(region);
                }
                // Only tested for "empty" and "single leaf" in threaded mode; it is neither.
                bvh_root = 0;
                dynamic_region = Some(DynamicRegion {
                    first_entry,
                    props,
                    base_offset: threaded_base as u64 * 64,
                    byte_offset: threaded_base as u64 * 64 + first_entry as u64 * 32,
                    max_spheres,
                    max_lights: flat.lights.len() + DYNAMIC_SPHERE_HEADROOM + flat.spheres.len(),
                    materials: flat.materials.clone(),
                    tri_material: flat.tri_attribs.iter().map(|a| a.uv12_mat[3].to_bits()).collect(),
                    tri_order: flat.tri_order.clone(),
                });
            }
            threaded_size = (threaded.len() as u32, threaded_stride);
            // The stack only exists for the other traversals.
            let stack_size = if threaded_mode { 1 } else { stack_size };
            let wgsl_src = format!(
                "const HAS_TRIS: bool = {};\nconst HAS_ALPHA: bool = {};\nconst STACK_SIZE: u32 = {}u;\nconst NODE_COUNT: u32 = {}u;\nconst TRACE_IN_KERNEL: bool = {};\nconst DEBUG_STAGE: u32 = {}u;\nconst TRAVERSAL_MODE: u32 = {}u;\nconst THREADED_BASE: u32 = {}u;\n{}\n{}\n{}",
                !scene.tri_geoms.is_empty(),
                has_alpha,
                stack_size,
                node_count,
                TRACE_IN_KERNEL.load(Ordering::Relaxed),
                DEBUG_STAGE.load(Ordering::Relaxed),
                traversal as u32,
                threaded_base,
                include_str!("pathtracer.wgsl"),
                include_str!("traversal_sw.wgsl"),
                ray_count_wgsl(current_ray_count_mode())
            );
            let nodes_upload = if flat.nodes.is_empty() || threaded_mode {
                vec![GpuBvhNode::zeroed()]
            } else {
                flat.nodes
            };
            debug_assert_eq!(nodes_upload.len() as u32, threaded_base);
            // Two entries take the space of one `GpuBvhNode` (see `threaded_entry` in WGSL).
            if threaded.len() % 2 == 1 {
                threaded.push(ThreadEntry { bmin: [0.0; 3], leaf: 0, bmax: [0.0; 3], miss: u32::MAX });
            }
            let bvh_indices_upload = if flat.bvh_indices.is_empty() {
                vec![0u32; 2]
            } else {
                flat.bvh_indices
            };
            let sw_mem = (std::mem::size_of_val(&nodes_upload[..]) + std::mem::size_of_val(&threaded[..])
                + bvh_indices_upload.len() * std::mem::size_of::<u32>()) as u64;
            let nodes_buf = create_ro_storage(
                "bvh-nodes",
                &[bytemuck::cast_slice(&nodes_upload), bytemuck::cast_slice(&threaded)],
                wgpu::BufferUsages::empty(),
            );
            let bvh_indices_buf = create_ro_storage(
                "bvh-indices",
                &[bytemuck::cast_slice(&bvh_indices_upload)],
                wgpu::BufferUsages::empty(),
            );
            let sw_secs = scene.bvh_build_secs + t_sw.elapsed().as_secs_f64();
            (
                flat.spheres,
                flat.tri_geoms,
                flat.tri_attribs,
                flat.materials,
                flat.lights,
                Some(nodes_buf),
                Some(bvh_indices_buf),
                None,
                None,
                None,
                bvh_root,
                flat.prim_order_offset,
                stack_size,
                wgsl_src,
                None,
                sw_mem,
                sw_secs,
            )
        };

        #[cfg(target_arch = "wasm32")]
        let (
            spheres_vec,
            tri_geoms_vec,
            tri_attribs_vec,
            materials_vec,
            lights_vec,
            nodes_buf,
            bvh_indices_buf,
            bvh_root,
            prim_order_offset,
            stack_size,
            shader_src,
            sw_accel_bytes,
            sw_accel_secs,
        ) = {
            let is_dynamic = scene.dynamic && traversal == TraversalMode::Threaded;
            let flat = flatten_scene_bvh(scene, is_dynamic);
            let inner_depth = gpu_bvh_inner_depth(&flat.nodes, flat.root);
            let stack_size = stack_size_for_depth(inner_depth);
            let node_count = flat.nodes.len().max(1) as u32;
            // Threaded mode never reads the tree itself, only the lists made from it.
            let threaded_mode = traversal == TraversalMode::Threaded;
            let node_count = if threaded_mode { 1 } else { node_count };
            let (mut threaded, threaded_stride) = if threaded_mode {
                build_threaded_orders(&flat.nodes, flat.root, device.limits().max_storage_buffer_binding_size as usize / 2)
            } else {
                (Vec::new(), 0)
            };
            let threaded_base = node_count;
            let mut bvh_root = flat.root;
            if is_dynamic {
                if flat.root != EMPTY_CHILD && (flat.root & LEAF_BIT) != 0 {
                    // A handful of triangles: a single static leaf.
                    let (bmin, bmax) = tri_bounds(scene);
                    threaded = vec![ThreadEntry { bmin, leaf: flat.root, bmax, miss: 1 }];
                }
                let first_entry = threaded.len() as u32;
                let max_spheres = flat.spheres.len() + DYNAMIC_SPHERE_HEADROOM;
                threaded.extend(sphere_entries(&scene.spheres, first_entry, max_spheres));
                let mut props = Vec::new();
                for p in &scene.props {
                    let region = PropRegion::new(p, flat.tri_order[p.tris.start], threaded.len() as u32);
                    threaded.extend(region.entries(scene, p));
                    props.push(region);
                }
                // Only tested for "empty" and "single leaf" in threaded mode; it is neither.
                bvh_root = 0;
                dynamic_region = Some(DynamicRegion {
                    first_entry,
                    props,
                    base_offset: threaded_base as u64 * 64,
                    byte_offset: threaded_base as u64 * 64 + first_entry as u64 * 32,
                    max_spheres,
                    max_lights: flat.lights.len() + DYNAMIC_SPHERE_HEADROOM + flat.spheres.len(),
                    materials: flat.materials.clone(),
                    tri_material: flat.tri_attribs.iter().map(|a| a.uv12_mat[3].to_bits()).collect(),
                    tri_order: flat.tri_order.clone(),
                });
            }
            threaded_size = (threaded.len() as u32, threaded_stride);
            // The stack only exists for the other traversals.
            let stack_size = if threaded_mode { 1 } else { stack_size };
            let wgsl_src = format!(
                "const HAS_TRIS: bool = {};\nconst HAS_ALPHA: bool = {};\nconst STACK_SIZE: u32 = {}u;\nconst NODE_COUNT: u32 = {}u;\nconst TRACE_IN_KERNEL: bool = {};\nconst DEBUG_STAGE: u32 = {}u;\nconst TRAVERSAL_MODE: u32 = {}u;\nconst THREADED_BASE: u32 = {}u;\n{}\n{}\n{}",
                !scene.tri_geoms.is_empty(),
                has_alpha,
                stack_size,
                node_count,
                TRACE_IN_KERNEL.load(Ordering::Relaxed),
                DEBUG_STAGE.load(Ordering::Relaxed),
                traversal as u32,
                threaded_base,
                include_str!("pathtracer.wgsl"),
                include_str!("traversal_sw.wgsl"),
                ray_count_wgsl(current_ray_count_mode())
            );
            let nodes_upload = if flat.nodes.is_empty() || threaded_mode {
                vec![GpuBvhNode::zeroed()]
            } else {
                flat.nodes
            };
            // Two entries take the space of one `GpuBvhNode` (see `threaded_entry` in WGSL).
            if threaded.len() % 2 == 1 {
                threaded.push(ThreadEntry { bmin: [0.0; 3], leaf: 0, bmax: [0.0; 3], miss: u32::MAX });
            }
            let bvh_indices_upload = if flat.bvh_indices.is_empty() {
                vec![0u32; 2]
            } else {
                flat.bvh_indices
            };
            let sw_mem = (std::mem::size_of_val(&nodes_upload[..]) + std::mem::size_of_val(&threaded[..])
                + bvh_indices_upload.len() * std::mem::size_of::<u32>()) as u64;
            let nodes_buf = create_ro_storage(
                "bvh-nodes",
                &[bytemuck::cast_slice(&nodes_upload), bytemuck::cast_slice(&threaded)],
                wgpu::BufferUsages::empty(),
            );
            let bvh_indices_buf = create_ro_storage(
                "bvh-indices",
                &[bytemuck::cast_slice(&bvh_indices_upload)],
                wgpu::BufferUsages::empty(),
            );
            (
                flat.spheres,
                flat.tri_geoms,
                flat.tri_attribs,
                flat.materials,
                flat.lights,
                Some(nodes_buf),
                Some(bvh_indices_buf),
                bvh_root,
                flat.prim_order_offset,
                stack_size,
                wgsl_src,
                sw_mem,
                scene.bvh_build_secs,
            )
        };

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
                (tlas, tri_blas, sphere_blas, sw_accel_secs, sw_accel_bytes)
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
            size: accum_size,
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

    /// The material record of a prop, which is also its mesh id in the denoiser.
    pub fn prop_material(&self, i: usize) -> Option<u32> {
        let d = self.dynamic.as_ref()?;
        d.props.get(i).map(|p| d.tri_material[p.first_tri as usize])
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
        self.accum_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: accum_size,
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
        encoder.clear_buffer(&self.accum_buf, 0, None);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdr::EnvMap;
    use crate::rng::Rng;
    use crate::scene::{
        cornell_camera, cornell_diffuse_scene, cornell_mesh_camera, cornell_mesh_scene,
        cornell_scene, demo_camera, demo_scene, diffuse_env_camera, diffuse_env_scene,
        field_camera, field_scene, materials_camera, materials_scene, render_cpu, AccelMode,
        Ray, TriAttrib, TriGeom,
    };
    use crate::vec3::{Point, Vec3};
    use std::path::Path;
    use std::sync::Arc;

    fn safe_inv_dir_f32(d: [f32; 3]) -> [f32; 3] {
        let f = |x: f32| {
            if x.abs() < 1e-30 {
                if x < 0.0 { -1e30 } else { 1e30 }
            } else {
                1.0 / x
            }
        };
        [f(d[0]), f(d[1]), f(d[2])]
    }

    fn hit_aabb_f32(
        box_min: [f32; 3],
        box_max: [f32; 3],
        origin: [f32; 3],
        inv: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> f32 {
        let mut t_enter = t_min;
        let mut t_exit = t_max;
        for a in 0..3 {
            let t0 = (box_min[a] - origin[a]) * inv[a];
            let t1 = (box_max[a] - origin[a]) * inv[a];
            t_enter = t_enter.max(t0.min(t1));
            t_exit = t_exit.min(t0.max(t1));
        }
        if t_enter <= t_exit { t_enter } else { 1e30 }
    }

    fn hit_sphere_f32(
        center_radius: [f32; 4],
        origin: [f32; 3],
        unit_dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<f32> {
        let oc = [
            origin[0] - center_radius[0],
            origin[1] - center_radius[1],
            origin[2] - center_radius[2],
        ];
        let r = center_radius[3];
        let half_b = oc[0] * unit_dir[0] + oc[1] * unit_dir[1] + oc[2] * unit_dir[2];
        let f_perp = [
            oc[0] - half_b * unit_dir[0],
            oc[1] - half_b * unit_dir[1],
            oc[2] - half_b * unit_dir[2],
        ];
        let disc = r * r - (f_perp[0] * f_perp[0] + f_perp[1] * f_perp[1] + f_perp[2] * f_perp[2]);
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let sign_b = if half_b >= 0.0 { 1.0f32 } else { -1.0f32 };
        let q = -half_b - sign_b * sqrt_d;
        if q == 0.0 {
            return None;
        }
        let c = (oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2]) - r * r;
        let r0 = c / q;
        let r1 = q;
        let t_near = r0.min(r1);
        let t_far = r0.max(r1);
        if t_near > t_min && t_near < t_max {
            return Some(t_near);
        }
        if t_far > t_min && t_far < t_max {
            return Some(t_far);
        }
        None
    }

    fn hit_tri_woop_f32(
        tri: &GpuTriGeom,
        origin: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<f32> {
        let ad = [dir[0].abs(), dir[1].abs(), dir[2].abs()];
        let kz = if ad[0] > ad[1] && ad[0] > ad[2] {
            0
        } else if ad[1] > ad[2] {
            1
        } else {
            2
        };
        let mut kx = (kz + 1) % 3;
        let mut ky = (kx + 1) % 3;
        if dir[kz] < 0.0 {
            std::mem::swap(&mut kx, &mut ky);
        }
        let sz = 1.0 / dir[kz];
        let sx = dir[kx] * sz;
        let sy = dir[ky] * sz;

        let a = [tri.p0x - origin[0], tri.p0y - origin[1], tri.p0z - origin[2]];
        let b = [tri.p1x - origin[0], tri.p1y - origin[1], tri.p1z - origin[2]];
        let c = [tri.p2x - origin[0], tri.p2y - origin[1], tri.p2z - origin[2]];

        let ax = a[kx] - sx * a[kz];
        let ay = a[ky] - sy * a[kz];
        let bx = b[kx] - sx * b[kz];
        let by = b[ky] - sy * b[kz];
        let cx = c[kx] - sx * c[kz];
        let cy = c[ky] - sy * c[kz];

        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;
        if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
            return None;
        }
        let det = u + v + w;
        if det == 0.0 {
            return None;
        }
        let t_s = u * sz * a[kz] + v * sz * b[kz] + w * sz * c[kz];
        if det > 0.0 {
            if t_s <= t_min * det || t_s >= t_max * det {
                return None;
            }
        } else if t_s >= t_min * det || t_s <= t_max * det {
            return None;
        }
        Some(t_s / det)
    }

    fn hit_flat_bvh(
        flat: &FlattenedBvh,
        origin: [f32; 3],
        unit_dir: [f32; 3],
        t_min: f32,
    ) -> Option<(f32, u32)> {
        if (flat.spheres.is_empty() && flat.tri_geoms.is_empty()) || flat.root == EMPTY_CHILD {
            return None;
        }
        let mut closest = 1e20f32;
        let mut best_idx = EMPTY_CHILD;

        let test_leaf_cpu = |leaf_ref: u32, closest: &mut f32, best_idx: &mut u32| {
            if (leaf_ref & MIXED_LEAF_BIT) == 0 {
                let is_tri = (leaf_ref & LEAF_TRI_BIT) != 0;
                let count = ((leaf_ref >> 26) & 7) + 1;
                let base = leaf_ref & 0x03FF_FFFF;
                if !is_tri {
                    for si in base..(base + count) {
                        if let Some(t) = hit_sphere_f32(
                            flat.spheres[si as usize].center_radius,
                            origin,
                            unit_dir,
                            t_min,
                            *closest,
                        ) {
                            *closest = t;
                            *best_idx = si;
                        }
                    }
                } else {
                    for ti in base..(base + count) {
                        if let Some(t) = hit_tri_woop_f32(
                            &flat.tri_geoms[ti as usize],
                            origin,
                            unit_dir,
                            t_min,
                            *closest,
                        ) {
                            *closest = t;
                            *best_idx = ti | PRIM_TRI_BIT;
                        }
                    }
                }
                return;
            }
            let leaf_idx = leaf_ref & 0x3FFF_FFFF;
            let start = flat.bvh_indices[leaf_idx as usize * 2] + flat.prim_order_offset;
            let count = flat.bvh_indices[leaf_idx as usize * 2 + 1];
            for i in start..(start + count) {
                let k = flat.bvh_indices[i as usize];
                let prim_id = k & !PRIM_ALPHA_BIT;
                if (k & PRIM_TRI_BIT) == 0 {
                    if let Some(t) = hit_sphere_f32(
                        flat.spheres[k as usize].center_radius,
                        origin,
                        unit_dir,
                        t_min,
                        *closest,
                    ) {
                        *closest = t;
                        *best_idx = k;
                    }
                } else {
                    let ti = (k & PRIM_INDEX_MASK) as usize;
                    if let Some(t) =
                        hit_tri_woop_f32(&flat.tri_geoms[ti], origin, unit_dir, t_min, *closest)
                    {
                        *closest = t;
                        *best_idx = prim_id;
                    }
                }
            }
        };

        if (flat.root & LEAF_BIT) != 0 {
            test_leaf_cpu(flat.root, &mut closest, &mut best_idx);
            return (best_idx != EMPTY_CHILD).then_some((closest, best_idx));
        }

        let inv = safe_inv_dir_f32(unit_dir);
        let mut stack_node = [0u32; 64];
        let mut stack_t = [0.0f32; 64];
        let mut sp = 0usize;
        let mut cur = flat.root;

        loop {
            let node = &flat.nodes[cur as usize];
            let t_l = hit_aabb_f32(node.left_min, node.left_max, origin, inv, t_min, closest);
            let t_r = hit_aabb_f32(node.right_min, node.right_max, origin, inv, t_min, closest);
            let mut hit_l = t_l <= closest;
            let mut hit_r = t_r <= closest;

            if hit_l && (node.left_child & LEAF_BIT) != 0 {
                test_leaf_cpu(node.left_child, &mut closest, &mut best_idx);
                hit_l = false;
            }
            if hit_r && (node.right_child & LEAF_BIT) != 0 {
                test_leaf_cpu(node.right_child, &mut closest, &mut best_idx);
                hit_r = false;
            }

            hit_l = hit_l && t_l <= closest;
            hit_r = hit_r && t_r <= closest;

            if hit_l && hit_r {
                if t_l <= t_r {
                    stack_node[sp] = node.right_child;
                    stack_t[sp] = t_r;
                    sp += 1;
                    cur = node.left_child;
                } else {
                    stack_node[sp] = node.left_child;
                    stack_t[sp] = t_l;
                    sp += 1;
                    cur = node.right_child;
                }
            } else if hit_l {
                cur = node.left_child;
            } else if hit_r {
                cur = node.right_child;
            } else {
                let mut found = false;
                while sp > 0 {
                    sp -= 1;
                    if stack_t[sp] <= closest {
                        cur = stack_node[sp];
                        found = true;
                        break;
                    }
                }
                if !found {
                    break;
                }
            }
        }

        (best_idx != EMPTY_CHILD).then_some((closest, best_idx))
    }

    /// Regression: the default path-tracing kernel must not contain any workgroup barrier
    /// or workgroup memory. The barrier-based ray-count reduction hung AMD RDNA4 under
    /// Chrome/D3D12 (DXGI_ERROR_DEVICE_HUNG) even at 1 spp with 1 bounce.
    #[test]
    fn default_pathtracer_kernel_is_barrier_free() {
        let base = include_str!("pathtracer.wgsl");
        let sw = include_str!("traversal_sw.wgsl");
        let hw = include_str!("traversal_hwrt.wgsl");
        for (name, src) in [
            ("pathtracer.wgsl", base),
            ("traversal_sw.wgsl", sw),
            ("traversal_hwrt.wgsl", hw),
            ("per-thread", ray_count_wgsl(RayCountMode::PerThreadAtomic)),
            ("off", ray_count_wgsl(RayCountMode::Off)),
        ] {
            assert!(!src.contains("workgroupBarrier"), "{name} contains a barrier");
            assert!(!src.contains("var<workgroup>"), "{name} uses workgroup memory");
        }
        assert!(!base.contains("wgpu_ray_query") && !sw.contains("wgpu_ray_query"));
        assert_eq!(current_ray_count_mode(), RayCountMode::PerThreadAtomic);
        assert_eq!(traversal_mode(), TraversalMode::Flat, "native default traversal");
        // The diagnostics-only variant still has it, so it can confirm the root cause.
        assert!(ray_count_wgsl(RayCountMode::WorkgroupReduce).contains("workgroupBarrier"));
    }

    /// The threaded (skip-pointer) list must be an exact re-encoding of the BVH:
    /// structurally (miss pointers, leaves once, nested boxes) and functionally (for any
    /// ray it reaches exactly the leaves a recursive descent reaches).
    #[test]
    fn threaded_bvh_matches_tree_traversal() {
        fn slab(bmin: [f32; 3], bmax: [f32; 3], o: [f32; 3], inv: [f32; 3]) -> bool {
            let mut t0 = 0.0f32;
            let mut t1 = f32::INFINITY;
            for a in 0..3 {
                let (mut lo, mut hi) = ((bmin[a] - o[a]) * inv[a], (bmax[a] - o[a]) * inv[a]);
                if lo > hi {
                    std::mem::swap(&mut lo, &mut hi);
                }
                t0 = t0.max(lo);
                t1 = t1.min(hi);
            }
            t0 <= t1
        }
        fn descend(
            nodes: &[GpuBvhNode],
            r: u32,
            o: [f32; 3],
            inv: [f32; 3],
            out: &mut Vec<u32>,
        ) {
            if (r & LEAF_BIT) != 0 {
                out.push(r);
                return;
            }
            let n = &nodes[r as usize];
            if slab(n.left_min, n.left_max, o, inv) {
                descend(nodes, n.left_child, o, inv, out);
            }
            if slab(n.right_min, n.right_max, o, inv) {
                descend(nodes, n.right_child, o, inv, out);
            }
        }

        let mut scene = field_scene(800, 3, AccelMode::Bvh2);
        let mut rng_t = Rng::new(42);
        let mat = Material::Lambertian { albedo: Color::new(0.5, 0.5, 0.5) };
        let (mut geoms, mut attribs) = (Vec::new(), Vec::new());
        for _ in 0..1500 {
            let c = Point::new(rng_t.range(-12.0, 12.0), rng_t.range(0.1, 6.0), rng_t.range(-12.0, 12.0));
            let e1 = Vec3::new(rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0));
            let e2 = Vec3::new(rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0));
            geoms.push(TriGeom { p0: c, p1: c + e1, p2: c + e2 });
            attribs.push(TriAttrib::flat(mat));
        }
        scene = Scene::with_prims(scene.spheres, geoms, attribs, Vec::new(), Vec::new(), true, AccelMode::Bvh2);
        let flat = flatten_scene_bvh(&scene, false);
        let (lists, len) = build_threaded_orders(&flat.nodes, flat.root, usize::MAX);
        assert_eq!(lists.len(), THREADED_ORDERS * len as usize);
        assert_eq!(build_threaded_orders(&flat.nodes, flat.root, 1000).1, 0, "too big: one list only");
        for (order, list) in lists.chunks(len as usize).enumerate() {
        let th = build_threaded(&flat.nodes, flat.root, order);
        // In the combined array, links are shifted to this list, or leave all of them.
        for (e, c) in th.iter().zip(list) {
            let link = if e.miss == len { lists.len() as u32 } else { e.miss + order as u32 * len };
            assert_eq!((c.leaf, c.miss, c.bmin), (e.leaf, link, e.bmin));
        }

        // Structure: one entry per inner node + one per leaf; miss pointers move forward
        // and equal the end of the subtree; root miss is the end of the list.
        assert_eq!(th.len(), 2 * flat.nodes.len() + 1);
        assert_eq!(th[0].miss as usize, th.len());
        let mut leaves_tree = Vec::new();
        fn all_leaves(nodes: &[GpuBvhNode], r: u32, out: &mut Vec<u32>) {
            if (r & LEAF_BIT) != 0 {
                out.push(r);
            } else {
                all_leaves(nodes, nodes[r as usize].left_child, out);
                all_leaves(nodes, nodes[r as usize].right_child, out);
            }
        }
        all_leaves(&flat.nodes, flat.root, &mut leaves_tree);
        let mut leaves_th: Vec<u32> = th.iter().filter(|e| e.leaf != 0).map(|e| e.leaf).collect();
        leaves_th.sort_unstable();
        leaves_tree.sort_unstable();
        assert_eq!(leaves_th, leaves_tree, "same leaves in every order");
        for (i, e) in th.iter().enumerate() {
            assert!(e.miss as usize > i && e.miss as usize <= th.len());
            if e.leaf == 0 {
                // The child nearer to rays of this direction comes first.
                let (n, f) = (th[i + 1], th[th[i + 1].miss as usize]);
                let (axis, sign) = (order / 2, if order % 2 == 0 { 1.0 } else { -1.0 });
                assert!((n.bmin[axis] + n.bmax[axis]) * sign <= (f.bmin[axis] + f.bmax[axis]) * sign);
                // Children of an inner entry start at i+1 and lie inside its box.
                let c = th[i + 1];
                for a in 0..3 {
                    assert!(c.bmin[a] >= e.bmin[a] && c.bmax[a] <= e.bmax[a]);
                }
            }
        }

        // Function: threaded walk reaches exactly the leaves a recursive descent reaches.
        let mut rng = Rng::new(9);
        for _ in 0..3000 {
            let o = [rng.range(-15.0, 15.0) as f32, rng.range(0.0, 8.0) as f32, rng.range(-15.0, 15.0) as f32];
            let d = rng.unit_vector();
            let inv = [1.0 / d.x as f32, 1.0 / d.y as f32, 1.0 / d.z as f32];
            let mut want = Vec::new();
            let root = &flat.nodes[flat.root as usize];
            let rmin = [0, 1, 2].map(|a| root.left_min[a].min(root.right_min[a]));
            let rmax = [0, 1, 2].map(|a| root.left_max[a].max(root.right_max[a]));
            if slab(rmin, rmax, o, inv) {
                descend(&flat.nodes, flat.root, o, inv, &mut want);
            }
            let mut got = Vec::new();
            let mut i = 0usize;
            while i < th.len() {
                let e = th[i];
                let mut next = e.miss as usize;
                if slab(e.bmin, e.bmax, o, inv) {
                    if e.leaf != 0 {
                        got.push(e.leaf);
                    } else {
                        next = i + 1;
                    }
                }
                i = next.max(i + 1);
            }
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want);
        }
        }
    }

    #[test]
    fn gpu_stack_size_covers_bvh_depth() {
        assert_eq!(stack_size_for_depth(0), MIN_STACK_SIZE);
        assert_eq!(stack_size_for_depth(30), 32);
        assert_eq!(stack_size_for_depth(33), 40);
        assert_eq!(stack_size_for_depth(1000), MAX_STACK_SIZE);

        let empty = Scene::with_accel(vec![], true, AccelMode::Bvh2);
        let flat = flatten_scene_bvh(&empty, false);
        assert_eq!(gpu_bvh_inner_depth(&flat.nodes, flat.root), 0);

        // The inner-node depth must bound the live stack entries of a real traversal:
        // simulate near-child-first traversal with every child "hit" and track the peak.
        let scene = field_scene(3000, 5, AccelMode::Bvh2);
        let flat = flatten_scene_bvh(&scene, false);
        let depth = gpu_bvh_inner_depth(&flat.nodes, flat.root);
        assert!(depth > 0);
        let mut stack: Vec<u32> = Vec::new();
        let mut peak = 0usize;
        let mut cur = flat.root;
        loop {
            let node = &flat.nodes[cur as usize];
            let l_inner = (node.left_child & LEAF_BIT) == 0;
            let r_inner = (node.right_child & LEAF_BIT) == 0;
            let next = match (l_inner, r_inner) {
                (true, true) => {
                    stack.push(node.right_child);
                    peak = peak.max(stack.len());
                    Some(node.left_child)
                }
                (true, false) => Some(node.left_child),
                (false, true) => Some(node.right_child),
                (false, false) => None,
            };
            cur = match next {
                Some(n) => n,
                None => match stack.pop() {
                    Some(n) => n,
                    None => break,
                },
            };
        }
        assert!(
            peak as u32 <= depth && depth <= stack_size_for_depth(depth),
            "peak stack {peak} must fit in inner depth {depth}"
        );
    }

    #[test]
    fn flattened_bvh_matches_brute_force() {
        let empty = Scene::with_accel(vec![], true, AccelMode::Bvh2);
        let flat_empty = flatten_scene_bvh(&empty, false);
        assert_eq!(flat_empty.root, EMPTY_CHILD);
        assert!(hit_flat_bvh(&flat_empty, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001).is_none());

        let single = Scene::with_accel(
            vec![Sphere {
                center: Vec3::new(0.0, 0.0, -5.0),
                radius: 1.0,
                material: Material::Dielectric { ior: 1.5, roughness: 0.0, dispersion: 0.0, absorption: [0.0; 3] },
            }],
            true,
            AccelMode::Bvh2,
        );
        let flat_single = flatten_scene_bvh(&single, false);
        assert_ne!(flat_single.root & LEAF_BIT, 0);
        let hit = hit_flat_bvh(&flat_single, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001).unwrap();
        assert!((hit.0 - 4.0).abs() < 1e-5);

        // Dense mixed spheres + triangles scene vs brute-force f64
        let mut scene = field_scene(500, 99, AccelMode::Bvh2);
        let mut geoms = Vec::new();
        let mut attribs = Vec::new();
        let mut rng_t = Rng::new(1234);
        let mat = Material::Lambertian { albedo: Color::new(0.5, 0.5, 0.5) };
        for _ in 0..1000 {
            let c = Point::new(rng_t.range(-12.0, 12.0), rng_t.range(0.1, 6.0), rng_t.range(-12.0, 12.0));
            let e1 = Vec3::new(rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0));
            let e2 = Vec3::new(rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0));
            geoms.push(TriGeom { p0: c, p1: c + e1, p2: c + e2 });
            attribs.push(TriAttrib::flat(mat));
        }
        scene = Scene::with_prims(scene.spheres, geoms, attribs, Vec::new(), Vec::new(), true, AccelMode::Bvh2);
        let flat = flatten_scene_bvh(&scene, false);
        let mut rng = Rng::new(777);
        let mut dirs = vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];
        for _ in 0..5000 {
            dirs.push(rng.unit_vector());
        }
        for d in dirs {
            let origin = Vec3::new(
                rng.range(-15.0, 15.0),
                rng.range(0.05, 8.0),
                rng.range(-15.0, 15.0),
            );
            let ray = Ray { origin, dir: d };
            let cpu_hit = scene.hit_brute_force(&ray, 0.001, f64::INFINITY, crate::bvh::NO_PRIM);
            let gpu_hit = hit_flat_bvh(
                &flat,
                [origin.x as f32, origin.y as f32, origin.z as f32],
                [d.x as f32, d.y as f32, d.z as f32],
                0.001,
            );
            match (cpu_hit, gpu_hit) {
                (None, None) => {}
                (Some(ch), Some((gt, _))) => {
                    assert!(
                        (ch.t as f32 - gt).abs() < 1e-2,
                        "hit distance mismatch: cpu={} vs flat_bvh={}",
                        ch.t,
                        gt
                    );
                }
                (c, g) => panic!(
                    "hit presence mismatch for origin={origin:?} dir={d:?}: cpu={:?}, flat_bvh={:?}",
                    c.map(|h| h.t),
                    g
                ),
            }
        }
    }

    fn assert_cpu_gpu_match(
        label: &str,
        scene: &Scene,
        cam: &Camera,
        res: (usize, usize),
        spp: u32,
        depth: u32,
        ray_tol: f64,
    ) {
        let (w, h) = res;
        let Ok(mut gpu) = GpuRenderer::new(scene, cam, w as u32, h as u32) else {
            eprintln!("skipping {label}: no GPU adapter available");
            return;
        };
        gpu.set_depth(depth);
        gpu.render_samples(spp);
        let gpu_pixels = gpu.read_image();
        let gpu_rays = gpu.total_rays();

        let (cpu_pixels, cpu_rays) = render_cpu(scene, cam, w, h, spp, depth, 8);
        assert_eq!(gpu_pixels.len(), cpu_pixels.len());
        assert!(gpu_rays > (w * h) as u64 * spp as u64);

        let to_gamma = |v: f64| v.clamp(0.0, 1.0).sqrt();
        let mut mean_cpu = [0.0f64; 3];
        let mut mean_gpu = [0.0f64; 3];
        let mut sq_err = 0.0f64;

        for (c, g) in cpu_pixels.iter().zip(gpu_pixels.iter()) {
            assert!(g.x.is_finite() && g.y.is_finite() && g.z.is_finite());
            let cg = [to_gamma(c.x), to_gamma(c.y), to_gamma(c.z)];
            let gg = [to_gamma(g.x), to_gamma(g.y), to_gamma(g.z)];
            for k in 0..3 {
                mean_cpu[k] += cg[k];
                mean_gpu[k] += gg[k];
                let d = cg[k] - gg[k];
                sq_err += d * d;
            }
        }

        let n = cpu_pixels.len() as f64;
        for k in 0..3 {
            mean_cpu[k] /= n;
            mean_gpu[k] /= n;
        }
        let rmse = (sq_err / (n * 3.0)).sqrt();
        let mean_diff = [
            (mean_cpu[0] - mean_gpu[0]).abs(),
            (mean_cpu[1] - mean_gpu[1]).abs(),
            (mean_cpu[2] - mean_gpu[2]).abs(),
        ];
        let ray_ratio = gpu_rays as f64 / cpu_rays as f64;

        eprintln!(
            "CPU vs GPU {label} ({w}x{h} @ {spp} spp): rmse={rmse:.5}, mean_diff={mean_diff:?}, cpu_rays={cpu_rays}, gpu_rays={gpu_rays}, ratio={ray_ratio:.4}"
        );

        assert!(
            mean_diff.iter().all(|&d| d < 0.005),
            "{label} mean per-channel difference too high: {mean_diff:?}"
        );
        assert!(rmse < 0.05, "{label} RMSE too high: {rmse}");
        assert!(
            (1.0 - ray_tol..=1.0 + ray_tol).contains(&ray_ratio),
            "{label} ray count mismatch: cpu={cpu_rays}, gpu={gpu_rays}, ratio={ray_ratio:.4}"
        );
    }

    #[test]
    fn gpu_demo_scene_matches_cpu_statistically() {
        let (w, h) = (320usize, 180usize);
        let cam = demo_camera(w as f64 / h as f64);
        let scene = demo_scene(2026, AccelMode::Bvh4);
        assert_cpu_gpu_match("demo", &scene, &cam, (w, h), 128, 30, 0.10);
    }

    /// The diagnostics kernel variants must be faithful: brute-force intersection (stage 4)
    /// has to render the same image as BVH traversal, so a pass/fail difference between
    /// them on some driver really isolates the traversal code.
    /// Mutates the global kernel variant, so it is ignored by default; run alone with
    /// `cargo test --features gpu -- --ignored --test-threads=1 debug_kernel`.
    #[test]
    #[ignore]
    fn debug_kernel_brute_force_matches_bvh() {
        let (w, h) = (160u32, 90u32);
        let cam = demo_camera(w as f64 / h as f64);
        let scene = demo_scene(2026, AccelMode::Bvh2);
        let render = |stage: u32| -> Option<(Vec<Color>, u64)> {
            set_kernel_variant(RayCountMode::PerThreadAtomic, true, stage);
            let r = GpuRenderer::new(&scene, &cam, w, h);
            set_kernel_variant(RayCountMode::PerThreadAtomic, true, 0);
            let mut gpu = r.ok()?;
            gpu.render_samples(256);
            Some((gpu.read_image(), gpu.total_rays()))
        };
        let Some((bvh, bvh_rays)) = render(0) else {
            eprintln!("skipping debug_kernel_brute_force_matches_bvh: no GPU adapter");
            return;
        };
        let (brute, brute_rays) = render(4).unwrap();
        let n = bvh.len() as f64;
        let mse: f64 = bvh
            .iter()
            .zip(&brute)
            .map(|(a, b)| {
                let d = *a - *b;
                (d.x * d.x + d.y * d.y + d.z * d.z) / 3.0
            })
            .sum::<f64>()
            / n;
        let mean = |img: &[Color]| img.iter().map(|c| c.x + c.y + c.z).sum::<f64>() / n;
        eprintln!(
            "brute vs bvh: rmse={:.4} mean {:.4} vs {:.4} rays {} vs {}",
            mse.sqrt(),
            mean(&brute),
            mean(&bvh),
            brute_rays,
            bvh_rays
        );
        assert!(mse.sqrt() < 0.05);
        assert!((mean(&brute) - mean(&bvh)).abs() < 0.01 * mean(&bvh));
        let ratio = brute_rays as f64 / bvh_rays as f64;
        assert!((0.99..=1.01).contains(&ratio), "ray ratio {ratio}");

        // Stages 1-3 must at least produce finite, non-black images.
        for stage in 1..=3 {
            let (img, _) = render(stage).unwrap();
            let m = mean(&img);
            assert!(m.is_finite() && m > 0.05, "stage {stage} mean {m}");
        }
    }

    /// All traversal modes must render the same image (closest hit is order-independent),
    /// for spheres (demo), triangles + area light with shadow rays (cornell-mesh), and
    /// alpha-cutout geometry.
    /// Mutates the global traversal mode, so it is ignored by default; run alone with
    /// `cargo test --features gpu -- --ignored --test-threads=1 traversal_modes`.
    #[test]
    #[ignore]
    fn traversal_modes_render_identically() {
        let (w, h) = (160u32, 90u32);
        let aspect = w as f64 / h as f64;
        let (alpha_scene, alpha_cam) = alpha_cutout_test_scene(aspect, AccelMode::Bvh2);
        let scenes = [
            ("demo", demo_scene(2026, AccelMode::Bvh2), demo_camera(aspect)),
            ("cornell-mesh", cornell_mesh_scene(AccelMode::Bvh2), cornell_mesh_camera(aspect)),
            ("alpha-cutout", alpha_scene, alpha_cam),
        ];

        let mut modes = vec![TraversalMode::Flat, TraversalMode::Threaded];
        let instance = wgpu::Instance::default();
        let hwrt_supported = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .is_ok_and(|a| a.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        if hwrt_supported {
            modes.push(TraversalMode::HardwareRt);
        } else {
            eprintln!("skipping HardwareRt in traversal_modes_render_identically: adapter lacks EXPERIMENTAL_RAY_QUERY");
        }

        for (name, scene, cam) in &scenes {
            let render = |mode: TraversalMode| -> Option<(Vec<Color>, u64)> {
                set_traversal_mode(mode);
                let r = GpuRenderer::new(scene, cam, w, h);
                set_traversal_mode(TraversalMode::Flat);
                let mut gpu = r.ok()?;
                gpu.render_samples(128);
                Some((gpu.read_image(), gpu.total_rays()))
            };
            let Some((base, base_rays)) = render(TraversalMode::Stack) else {
                eprintln!("skipping traversal_modes_render_identically: no GPU adapter");
                return;
            };
            for &mode in &modes {
                let (img, rays) = render(mode).unwrap();
                let n = img.len() as f64;
                let rmse = (img
                    .iter()
                    .zip(&base)
                    .map(|(a, b)| {
                        let d = *a - *b;
                        (d.x * d.x + d.y * d.y + d.z * d.z) / 3.0
                    })
                    .sum::<f64>()
                    / n)
                    .sqrt();
                let ratio = rays as f64 / base_rays as f64;
                eprintln!("{name} {mode:?}: rmse={rmse:.5} ray_ratio={ratio:.5} ({rays} vs {base_rays})");
                assert!(rmse < 0.01, "{name} {mode:?} rmse {rmse}");
                assert!((0.995..=1.005).contains(&ratio), "{name} {mode:?} ray ratio {ratio}");
            }
        }
    }

    #[test]
    #[ignore]
    fn hwrt_rejects_device_without_ray_query() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let scene = demo_scene(2026, AccelMode::None);
        let cam = demo_camera(16.0 / 9.0);
        set_traversal_mode(TraversalMode::HardwareRt);
        let res = GpuRenderer::from_device(device, queue, "test".into(), &scene, &cam, 64, 36);
        set_traversal_mode(TraversalMode::Flat);
        let err = res.err().expect("expected clear error when EXPERIMENTAL_RAY_QUERY is missing");
        assert!(err.contains("EXPERIMENTAL_RAY_QUERY"), "unexpected error: {err}");
    }

    /// Splitting frames into bands must not change the image: per-pixel RNG depends only
    /// on (pixel, sample), so banded and unbanded renders are bit-identical.
    #[test]
    fn banded_dispatch_matches_single_dispatch() {
        let (w, h) = (200u32, 150u32);
        let cam = demo_camera(w as f64 / h as f64);
        let scene = demo_scene(2026, AccelMode::Bvh2);
        let Ok(mut one) = GpuRenderer::new(&scene, &cam, w, h) else {
            eprintln!("skipping banded_dispatch_matches_single_dispatch: no GPU adapter");
            return;
        };
        one.render_samples(8);
        let mut banded = GpuRenderer::new(&scene, &cam, w, h).unwrap();
        banded.set_max_pixels_per_dispatch(w * 12); // 12-row bands: 13 bands, last partial
        assert!(h.div_ceil(band_rows(w, h, w * 12)) > 1);
        banded.render_samples(8);
        assert_eq!(one.read_image(), banded.read_image());
        assert_eq!(one.total_rays(), banded.total_rays());
        assert_eq!(band_rows(3840, 2160, MAX_PIXELS_PER_DISPATCH) % 4, 0);
        assert!(band_rows(3840, 2160, MAX_PIXELS_PER_DISPATCH) * 3840 <= MAX_PIXELS_PER_DISPATCH);
        assert_eq!(band_rows(1280, 720, MAX_PIXELS_PER_DISPATCH), 720, "720p stays one band");
    }

    #[test]
    fn gpu_progressive_accumulation_and_field_scene() {
        let (w, h) = (160u32, 90u32);
        let aspect = w as f64 / h as f64;
        let scene = field_scene(1000, 2026, AccelMode::Bvh2);
        let cam = field_camera(aspect);

        let Ok(mut gpu) = GpuRenderer::new(&scene, &cam, w, h) else {
            eprintln!("skipping gpu_progressive_accumulation_and_field_scene: no GPU adapter");
            return;
        };
        gpu.set_batch_size(2);
        gpu.render_samples(4);
        let rays_4 = gpu.total_rays();
        assert_eq!(gpu.total_samples(), 4);
        assert!(rays_4 > (w * h * 4) as u64);

        gpu.render_samples(4);
        let rays_8 = gpu.total_rays();
        assert_eq!(gpu.total_samples(), 8);
        assert!(rays_8 > rays_4);

        let img = gpu.read_image();
        assert_eq!(img.len(), (w * h) as usize);
        let avg_luma: f64 = img.iter().map(|c| c.x + c.y + c.z).sum::<f64>() / img.len() as f64;
        assert!(avg_luma.is_finite() && avg_luma > 0.1, "unexpected avg luma {avg_luma}");

        gpu.reset_accumulation();
        assert_eq!(gpu.total_samples(), 0);
        assert_eq!(gpu.total_rays(), 0);
    }

    #[test]
    fn gpu_field_scene_matches_cpu_statistically() {
        let (w, h) = (160usize, 90usize);
        let cam = field_camera(w as f64 / h as f64);
        let scene = field_scene(10_000, 2026, AccelMode::Bvh4);
        assert_cpu_gpu_match("field", &scene, &cam, (w, h), 128, 30, 0.01);
    }

    #[test]
    fn gpu_cornell_scene_matches_cpu_statistically() {
        let (w, h) = (128usize, 72usize);
        let cam = cornell_camera(w as f64 / h as f64);
        let scene = cornell_scene(AccelMode::Bvh4);
        assert_cpu_gpu_match("cornell", &scene, &cam, (w, h), 1024, 30, 0.02);
    }

    #[test]
    fn gpu_cornell_mesh_scene_matches_cpu_statistically() {
        let (w, h) = (128usize, 72usize);
        let cam = cornell_mesh_camera(w as f64 / h as f64);
        let scene = cornell_mesh_scene(AccelMode::Bvh4);
        assert_cpu_gpu_match("cornell-mesh", &scene, &cam, (w, h), 512, 30, 0.02);
    }

    /// Checker-textured quad lit by sky + sphere light, with an optional bump/normal map
    /// (texture index 1) attached to the base texture.
    fn bumped_quad_scene(bump: Option<(Texture, crate::image::BumpKind, f64)>) -> (Scene, Camera) {
        let mut rgba = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16 {
            for x in 0..16 {
                let c = if (x / 4 + y / 4) % 2 == 0 { [220, 200, 180, 255] } else { [160, 180, 220, 255] };
                rgba.extend_from_slice(&c);
            }
        }
        let base = Texture::from_rgba_srgb(16, 16, rgba);
        let mat = Material::Lambertian { albedo: Color::new(1.0, 1.0, 1.0) };
        let n = Vec3::new(0.0, 1.0, 0.0);
        let geoms = vec![
            TriGeom { p0: Point::new(-2.0, 0.0, 2.0), p1: Point::new(2.0, 0.0, 2.0), p2: Point::new(2.0, 0.0, -2.0) },
            TriGeom { p0: Point::new(-2.0, 0.0, 2.0), p1: Point::new(2.0, 0.0, -2.0), p2: Point::new(-2.0, 0.0, -2.0) },
        ];
        let attr = |uv0: [f64; 2], uv1: [f64; 2], uv2: [f64; 2]| TriAttrib {
            n0: n, n1: n, n2: n, uv0, uv1, uv2, material: mat, tex_id: 0, has_alpha: false,
        };
        let attribs = vec![attr([0.0, 0.0], [2.0, 0.0], [2.0, 2.0]), attr([0.0, 0.0], [2.0, 2.0], [0.0, 2.0])];
        let spheres = vec![Sphere {
            center: Point::new(1.5, 1.2, 0.0),
            radius: 0.3,
            material: Material::Emissive { color: Color::new(20.0, 18.0, 15.0) },
        }];
        let mut textures = vec![base];
        let mut bumps = vec![None];
        if let Some((t, kind, strength)) = bump {
            textures.push(t);
            bumps[0] = Some(crate::image::BumpMap { tex: 1, kind, strength });
            bumps.push(None);
        }
        let scene = Scene::with_prims(spheres, geoms, attribs, textures, vec![], true, AccelMode::Bvh4)
            .with_texture_bumps(bumps);
        let cam = Camera::new(Point::new(0.0, 2.2, 3.8), Point::new(0.0, 0.0, 0.0), 40.0, 16.0 / 9.0, 0.0);
        (scene, cam)
    }

    /// Tangent-space normal map of sinusoidal ridges (OpenGL convention, 8-bit encoded).
    fn ridge_normal_map() -> Texture {
        let (w, h) = (32usize, 32usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for _y in 0..h {
            for x in 0..w {
                let a = (x as f64 / w as f64 * std::f64::consts::TAU * 2.0).sin() * 0.6;
                let n = Vec3::new(a, 0.0, 1.0).unit();
                let enc = |v: f64| ((v * 0.5 + 0.5) * 255.0).round() as u8;
                rgba.extend_from_slice(&[enc(n.x), enc(n.y), enc(n.z), 255]);
            }
        }
        Texture::from_rgba_srgb(w, h, rgba)
    }

    /// Grayscale height map of concentric rings.
    fn ring_height_map() -> Texture {
        let (w, h) = (32usize, 32usize);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f64 - 15.5, y as f64 - 15.5);
                let v = (((dx * dx + dy * dy).sqrt() * 0.8).sin() * 0.5 + 0.5) * 255.0;
                let g = v.round() as u8;
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        Texture::from_rgba_srgb(w, h, rgba)
    }

    #[test]
    fn gpu_normal_mapped_quad_matches_cpu_statistically() {
        let (scene, cam) = bumped_quad_scene(Some((ridge_normal_map(), crate::image::BumpKind::Normal, 1.0)));
        assert_cpu_gpu_match("normal-mapped-quad", &scene, &cam, (128, 72), 256, 12, 0.02);
    }

    #[test]
    fn gpu_height_mapped_quad_matches_cpu_statistically() {
        let (scene, cam) = bumped_quad_scene(Some((ring_height_map(), crate::image::BumpKind::Height, 2.0)));
        assert_cpu_gpu_match("height-mapped-quad", &scene, &cam, (128, 72), 256, 12, 0.02);
    }

    /// The bump must actually change the GPU image (guards against the material word or
    /// the shader path silently being ignored).
    #[test]
    fn gpu_bump_map_changes_shading() {
        let render = |bump| -> Option<Vec<Color>> {
            let (scene, cam) = bumped_quad_scene(bump);
            let mut gpu = GpuRenderer::new(&scene, &cam, 128, 72).ok()?;
            gpu.set_depth(12);
            gpu.render_samples(128);
            Some(gpu.read_image())
        };
        let Some(plain) = render(None) else {
            eprintln!("skipping gpu_bump_map_changes_shading: no GPU adapter");
            return;
        };
        let bumped = render(Some((ridge_normal_map(), crate::image::BumpKind::Normal, 1.0))).unwrap();
        let mad: f64 = plain
            .iter()
            .zip(&bumped)
            .map(|(a, b)| ((a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs()) / 3.0)
            .sum::<f64>()
            / plain.len() as f64;
        assert!(mad > 0.01, "normal map had no visible effect on the GPU (mean abs diff {mad})");
    }

    /// Fog on the GPU obeys the same physics as on the CPU: the medium white furnace (albedo 1
    /// fog under uniform unit light stays at 1).
    #[test]
    fn gpu_fog_white_furnace_conserves_energy() {
        let env = Arc::new(EnvMap::from_pixels(16, 8, vec![Color::new(1.0, 1.0, 1.0); 16 * 8]));
        let cam = Camera::new(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 0.0), 35.0, 1.0, 0.0);
        let scene = Scene::with_accel(vec![], false, AccelMode::Bvh2)
            .with_env(Some(env), 1.0)
            .with_fog(1.5, Color::new(1.0, 1.0, 1.0), 0.4, Some((Point::new(-1.0, -1.0, -1.0), Point::new(1.0, 1.0, 1.0))));
        let Ok(mut gpu) = GpuRenderer::new(&scene, &cam, 32, 32) else {
            eprintln!("skipping gpu_fog_white_furnace_conserves_energy: no GPU adapter");
            return;
        };
        gpu.set_depth(64);
        gpu.render_samples(1024);
        let img = gpu.read_image();
        let mean = img.iter().map(|c| (c.x + c.y + c.z) / 3.0).sum::<f64>() / img.len() as f64;
        assert!((mean - 1.0).abs() < 0.02, "GPU fog furnace mean {mean}");
    }

    /// Fog switched on at runtime (lazily compiled HAS_FOG pipeline variant) renders the same
    /// as a renderer built with fog, and switching it off again restores the fog-free image.
    #[test]
    fn gpu_runtime_fog_toggle_uses_fog_pipeline() {
        let (w, h) = (64u32, 36u32);
        let cam = cornell_mesh_camera(w as f64 / h as f64);
        let plain = cornell_mesh_scene(AccelMode::Bvh2);
        let foggy = cornell_mesh_scene(AccelMode::Bvh2).with_fog_optical_depth(2.0, Color::new(0.9, 0.9, 0.9), 0.3);
        let fog = foggy.fog;
        let mean = |r: &mut GpuRenderer| {
            r.reset_accumulation();
            r.render_samples(512);
            let img = r.read_image();
            img.iter().map(|c| (c.x + c.y + c.z) / 3.0).sum::<f64>() / img.len() as f64
        };
        let Ok(mut built_foggy) = GpuRenderer::new(&foggy, &cam, w, h) else {
            eprintln!("skipping gpu_runtime_fog_toggle_uses_fog_pipeline: no GPU adapter");
            return;
        };
        let mut toggled = GpuRenderer::new(&plain, &cam, w, h).unwrap();
        let m_plain = mean(&mut toggled);
        toggled.set_fog(fog);
        let m_toggled = mean(&mut toggled);
        let m_built = mean(&mut built_foggy);
        assert!((m_toggled - m_built).abs() < 0.03 * m_built, "toggled {m_toggled} vs built {m_built}");
        assert!((m_toggled - m_plain).abs() > 0.05 * m_plain, "fog had no effect: {m_plain} vs {m_toggled}");
        toggled.set_fog(None);
        let m_off = mean(&mut toggled);
        assert!((m_off - m_plain).abs() < 0.03 * m_plain, "fog off again: {m_off} vs {m_plain}");
    }

    /// Tinted glass (interior absorption) on spheres and triangle meshes, rough and smooth,
    /// matches the CPU in RGB and spectral mode.
    #[test]
    fn gpu_tinted_glass_matches_cpu_statistically() {
        let (w, h) = (96usize, 54usize);
        let cam = crate::scene::tinted_glass_test_camera(w as f64 / h as f64);
        let rgb = crate::scene::tinted_glass_test_scene(AccelMode::Bvh4);
        assert_cpu_gpu_match("tinted-glass", &rgb, &cam, (w, h), 1024, 16, 0.02);
        let spec = crate::scene::tinted_glass_test_scene(AccelMode::Bvh4).with_spectral(Some(true));
        assert_cpu_gpu_match("tinted-glass-spectral", &spec, &cam, (w, h), 2048, 16, 0.02);
    }

    fn threaded_render(scene: &Scene, cam: &Camera, edit: impl FnOnce(&mut GpuRenderer)) -> Option<Vec<Color>> {
        TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(TraversalMode::Threaded)));
        let r = GpuRenderer::new(scene, cam, 96, 54);
        TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
        let mut r = r.ok()?;
        edit(&mut r);
        r.reset_accumulation();
        r.render_samples(256);
        Some(r.read_image())
    }

    fn assert_same_image(label: &str, a: &[Color], b: &[Color]) {
        let g = |v: f64| v.clamp(0.0, 1.0).sqrt();
        let mse = a
            .iter()
            .zip(b)
            .map(|(p, q)| (g(p.x) - g(q.x)).powi(2) + (g(p.y) - g(q.y)).powi(2) + (g(p.z) - g(q.z)).powi(2))
            .sum::<f64>()
            / (3 * a.len()) as f64;
        println!("{label}: rmse {:.6}", mse.sqrt());
        assert!(mse.sqrt() < 0.004, "{label}: rmse {}", mse.sqrt());
    }

    /// Moving props at runtime gives the image of a scene that was built that way.
    #[test]
    fn moved_props_match_a_fresh_scene() {
        use crate::rigid::{Pose, Rotation};
        let scene = || crate::scene::playground_scene(AccelMode::None);
        let cam = crate::scene::playground_camera(96.0 / 54.0);
        let pose = |i: usize| Pose {
            pos: Point::new(i as f64 - 1.0, 1.0 + 0.3 * i as f64, 3.2),
            rot: Rotation::about(Vec3::new(0.6, 0.0, 0.8), 0.9 + i as f64),
        };
        let mut fresh = scene();
        (0..fresh.props.len()).for_each(|i| fresh.move_prop(i, pose(i)));
        let mut moved = scene().into_dynamic();
        let all: Vec<usize> = (0..moved.props.len()).collect();
        assert_eq!(all.len(), 5);

        // CPU: the same hits through the props' own BVHs as through one over everything.
        let start = scene().into_dynamic();
        all.iter().for_each(|&i| moved.move_prop(i, pose(i)));
        let fixed = fresh.rebuilt(AccelMode::Bvh2);
        let mut rng = Rng::new(5);
        for _ in 0..4000 {
            let ray = cam.ray(rng.range(0.0, 1.0), rng.range(0.0, 1.0), &mut rng);
            let t = |s: &Scene| s.hit_ignoring(&ray, 1e-4, f64::INFINITY, u32::MAX).map(|h| h.t);
            assert_eq!(t(&fixed), t(&moved));
            assert_eq!(
                fixed.occluded(&ray, 1e-4, 9.0, u32::MAX, u32::MAX),
                moved.occluded(&ray, 1e-4, 9.0, u32::MAX, u32::MAX)
            );
        }

        let Some(a) = threaded_render(&fixed, &cam, |_| {}) else { return };
        let b = threaded_render(&start, &cam, |r| r.update_props(&moved, &all)).unwrap();
        assert_same_image("moved props", &a, &b);
    }

    /// The dynamic sphere region renders the same image as one BVH over everything: sphere
    /// scenes, mesh scenes, a mesh small enough to be a single leaf, and lights of both kinds.
    #[test]
    fn dynamic_spheres_match_static_bvh() {
        let aspect = 96.0 / 54.0;
        let tinted = crate::scene::tinted_glass_test_scene;
        let small_mesh = |accel| {
            let quad = cornell_mesh_scene(AccelMode::None);
            let keep = 2; // the floor
            Scene::with_prims(
                demo_scene(2026, AccelMode::None).spheres,
                quad.tri_geoms[..keep].to_vec(),
                quad.tri_attribs[..keep].to_vec(),
                vec![],
                vec![],
                true,
                accel,
            )
        };
        let cases: [(&str, Scene, Scene, Camera); 5] = [
            ("demo", demo_scene(2026, AccelMode::Bvh2), demo_scene(2026, AccelMode::None), demo_camera(aspect)),
            ("tinted", tinted(AccelMode::Bvh2), tinted(AccelMode::None), crate::scene::tinted_glass_test_camera(aspect)),
            ("mesh only", cornell_mesh_scene(AccelMode::Bvh2), cornell_mesh_scene(AccelMode::None), cornell_mesh_camera(aspect)),
            ("small mesh", small_mesh(AccelMode::Bvh2), small_mesh(AccelMode::None), demo_camera(aspect)),
            (
                "playground",
                crate::scene::playground_scene(AccelMode::Bvh2),
                crate::scene::playground_scene(AccelMode::None),
                crate::scene::playground_camera(aspect),
            ),
        ];
        for (label, fixed, dynamic, cam) in cases {
            let Some(a) = threaded_render(&fixed, &cam, |_| {}) else { return };
            let b = threaded_render(&dynamic.into_dynamic(), &cam, |r| assert!(r.is_dynamic())).unwrap();
            assert_same_image(label, &a, &b);
        }
    }

    /// Moving, adding and editing spheres, editing a mesh material and replacing the sky in
    /// place give the same image as building a new renderer for the changed scene.
    #[test]
    fn dynamic_updates_match_a_fresh_renderer() {
        let cam = crate::scene::playground_camera(96.0 / 54.0);
        let env = |k: f64| {
            let px = (0..64 * 32).map(|i| Color::new(0.2 + k * (i % 64) as f64 / 64.0, 0.4, 0.9 - k * 0.5)).collect();
            Arc::new(crate::hdr::EnvMap::from_pixels(64, 32, px))
        };
        let scene = || crate::scene::playground_scene(AccelMode::None).into_dynamic().with_env(Some(env(0.1)), 1.0);
        let mut changed = scene().with_env(Some(env(1.0)), 1.5);
        for (i, s) in changed.spheres.iter_mut().enumerate() {
            s.center += crate::vec3::Vec3::new((i % 5) as f64 * 0.2, (i % 3) as f64 * 0.4, 0.1);
        }
        changed.spheres[1].material = Material::Emissive { color: Color::new(4.0, 8.0, 2.0) };
        let mut extra = changed.spheres[0];
        extra.center = Point::new(0.0, 2.6, 2.0);
        changed.spheres.push(extra);
        // Every triangle with the floor's material turns to gold.
        let gold = Material::Metal { albedo: Color::new(1.0, 0.78, 0.34), roughness: 0.3 };
        let floor = changed.tri_attribs[0].material;
        let tri = 0;
        for a in changed.tri_attribs.iter_mut().filter(|a| a.material == floor) {
            a.material = gold;
        }
        changed.rebuild_lights();

        let Some(fresh) = threaded_render(&changed, &cam, |_| {}) else { return };
        let updated = threaded_render(&scene(), &cam, |r| {
            r.set_triangle_material(tri, gold);
            r.update_lights(&changed);
            r.update_spheres(&changed);
            assert!(r.update_env(changed.env.as_ref().unwrap(), 1.5));
            assert!(!r.update_env(&crate::hdr::EnvMap::from_pixels(2, 1, vec![Color::default(); 2]), 1.0));
        })
        .unwrap();
        assert_same_image("updated", &fresh, &updated);
    }

    /// Prints browser-style (threaded, dynamic) throughput on the web demo's heavy scenes.
    #[test]
    #[ignore]
    fn threaded_scene_throughput() {
        for name in ["breakfast_room", "living_room", "fireplace_room", "lost_empire", "sportsCar", "dragon", "bunny", "sponza"] {
            let path = format!("scenes/{name}.json");
            let Ok(l) = crate::scene::load_scene_file(std::path::Path::new(&path), 16.0 / 9.0, AccelMode::None) else {
                println!("{name}: assets missing");
                continue;
            };
            let env = l.env_path.as_ref().and_then(|p| crate::hdr::EnvMap::load_hdr(std::path::Path::new(p)).ok());
            let scene = l.scene.into_dynamic().with_env(env.map(Arc::new), l.env_intensity);
            TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(TraversalMode::Threaded)));
            let r = GpuRenderer::new(&scene, &l.camera, 1280, 720);
            TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
            let Ok(mut r) = r else { return };
            // Like the browser: one sample per GPU job.
            r.set_batch_size(std::env::var("RT_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
            if let Some(d) = std::env::var("RT_DEPTH").ok().and_then(|v| v.parse().ok()) {
                r.set_depth(d);
            }
            r.render_samples(16);
            let rays0 = r.total_rays();
            let t = std::time::Instant::now();
            r.render_samples(48);
            let secs = t.elapsed().as_secs_f64();
            println!("{name:15} {:6.0} Mrays/s  {:5.2} ms/sample  {:4.1} rays/px", (r.total_rays() - rays0) as f64 / secs / 1e6, secs / 48.0 * 1e3, (r.total_rays() - rays0) as f64 / 48.0 / 921600.0);
        }
    }

    /// Prints threaded traversal speed: one BVH over everything vs the dynamic sphere region.
    #[test]
    #[ignore]
    fn dynamic_sphere_throughput() {
        for (label, make) in [("demo", demo_scene as fn(u64, AccelMode) -> Scene), ("playground", |_, a| crate::scene::playground_scene(a))] {
            let cam = if label == "demo" { demo_camera(16.0 / 9.0) } else { crate::scene::playground_camera(16.0 / 9.0) };
            for (kind, scene) in [("static", make(2026, AccelMode::Bvh2)), ("dynamic", make(2026, AccelMode::None).into_dynamic())] {
                TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(TraversalMode::Threaded)));
                let r = GpuRenderer::new(&scene, &cam, 1280, 720);
                TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
                let Ok(mut r) = r else { return };
                r.render_samples(200);
                let rays0 = r.total_rays();
                let t = std::time::Instant::now();
                r.render_samples(400);
                let secs = t.elapsed().as_secs_f64();
                println!("{label} {kind}: {:.0} Mrays/s", (r.total_rays() - rays0) as f64 / secs / 1e6);
            }
        }
    }

    /// Sobol and PCG sampling agree on the image mean, and Sobol has clearly lower error at
    /// equal sample count (its reference uses Sobol with another seed: a PCG reference of
    /// the same cost is noisier than the images under test). Ignored by default: it sets process-wide sampler globals
    /// (run with `--ignored --test-threads=1`).
    #[test]
    #[ignore]
    fn gpu_sobol_is_unbiased_and_beats_random() {
        let (w, h) = (96u32, 54u32);
        let cam = cornell_mesh_camera(w as f64 / h as f64);
        let scene = cornell_mesh_scene(AccelMode::Bvh4);
        let render = |qmc: bool, seed: u32, spp: u32| {
            QMC_SAMPLING.store(qmc, Ordering::Relaxed);
            SAMPLE_SEED.store(seed, Ordering::Relaxed);
            let r = GpuRenderer::new(&scene, &cam, w, h);
            QMC_SAMPLING.store(false, Ordering::Relaxed);
            SAMPLE_SEED.store(0, Ordering::Relaxed);
            r.ok().map(|mut r| {
                r.render_samples(spp);
                r.read_image()
            })
        };
        let Some(reference) = render(true, 99, 16384) else {
            eprintln!("skipping gpu_sobol_is_unbiased_and_beats_random: no GPU adapter");
            return;
        };
        let mse = |a: &[Color]| {
            a.iter().zip(&reference).map(|(x, y)| (*x - *y).dot(*x - *y)).sum::<f64>() / a.len() as f64
        };
        let mean = |a: &[Color]| a.iter().map(|c| c.x + c.y + c.z).sum::<f64>() / a.len() as f64;
        let sobol = render(true, 1, 256).unwrap();
        let random = render(false, 1, 256).unwrap();
        let random_mean = mean(&render(false, 98, 16384).unwrap());
        assert!((mean(&sobol) / random_mean - 1.0).abs() < 0.005, "biased mean");
        let (es, er) = (mse(&sobol), mse(&random));
        assert!(es < 0.75 * er, "sobol mse {es} vs random {er}");
        assert!(mse(&render(true, 1, 4096).unwrap()) < 0.2 * es, "sobol error must keep falling");
        assert!(mse(&render(false, 1, 4096).unwrap()) < 0.2 * er, "PCG must converge to it too");
    }

    /// Spectral transport with dispersive glass (prism showcase) matches the CPU.
    #[test]
    fn gpu_spectral_prism_matches_cpu_statistically() {
        let (w, h) = (96usize, 54usize);
        let cam = crate::scene::prism_camera(w as f64 / h as f64);
        let scene = crate::scene::prism_scene(AccelMode::Bvh4).with_spectral(None);
        assert!(scene.spectral);
        assert_cpu_gpu_match("spectral-prism", &scene, &cam, (w, h), 1024, 16, 0.02);
    }

    /// Spectral mode on a non-dispersive scene (all three wavelengths kept) matches the CPU.
    #[test]
    fn gpu_spectral_cornell_matches_cpu_statistically() {
        let (w, h) = (96usize, 54usize);
        let cam = cornell_camera(w as f64 / h as f64);
        let scene = cornell_scene(AccelMode::Bvh4).with_spectral(Some(true));
        // Wavelength sampling adds colour noise; 2048 spp keeps the noise RMSE under the bound.
        assert_cpu_gpu_match("spectral-cornell", &scene, &cam, (w, h), 2048, 16, 0.02);
    }

    #[test]
    fn auto_traversal_uses_hardware_except_on_tiny_scenes() {
        assert_eq!(auto_traversal(true, 38), TraversalMode::HardwareRt);
        assert_eq!(auto_traversal(true, SOFTWARE_TRAVERSAL_MAX_PRIMS), TraversalMode::Flat);
        assert_eq!(auto_traversal(false, 1_000_000), TraversalMode::Flat);
    }

    #[test]
    fn gpu_fog_cornell_matches_cpu_statistically() {
        let (w, h) = (96usize, 54usize);
        let cam = cornell_camera(w as f64 / h as f64);
        let scene = cornell_scene(AccelMode::Bvh4).with_fog(0.35, Color::new(0.9, 0.9, 0.9), 0.3, None);
        assert!(scene.fog.is_some());
        // Fog adds variance; 2048 spp keeps the noise-driven RMSE well below the threshold.
        assert_cpu_gpu_match("fog-cornell", &scene, &cam, (w, h), 2048, 16, 0.02);
    }

    #[test]
    fn gpu_textured_mesh_scene_matches_cpu_statistically() {
        // Checkerboard + gradient texture on a tilted quad, lit by sky + sphere light
        let mut rgba = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16 {
            for x in 0..16 {
                let c = if (x / 4 + y / 4) % 2 == 0 {
                    [220, 60, 40, 255]
                } else {
                    [40, 180, 220, 255]
                };
                rgba.extend_from_slice(&c);
            }
        }
        let tex = Texture::from_rgba_srgb(16, 16, rgba);
        let mat = Material::Lambertian {
            albedo: Color::new(1.0, 1.0, 1.0),
        };
        let n = Vec3::new(0.0, 1.0, 0.0);
        let geoms = vec![
            TriGeom {
                p0: Point::new(-2.0, 0.0, 2.0),
                p1: Point::new(2.0, 0.0, 2.0),
                p2: Point::new(2.0, 0.0, -2.0),
            },
            TriGeom {
                p0: Point::new(-2.0, 0.0, 2.0),
                p1: Point::new(2.0, 0.0, -2.0),
                p2: Point::new(-2.0, 0.0, -2.0),
            },
        ];
        let attribs = vec![
            TriAttrib {
                n0: n,
                n1: n,
                n2: n,
                uv0: [0.0, 0.0],
                uv1: [2.0, 0.0],
                uv2: [2.0, 2.0],
                material: mat,
                tex_id: 0,
                has_alpha: false,
            },
            TriAttrib {
                n0: n,
                n1: n,
                n2: n,
                uv0: [0.0, 0.0],
                uv1: [2.0, 2.0],
                uv2: [0.0, 2.0],
                material: mat,
                tex_id: 0,
                has_alpha: false,
            },
        ];
        let spheres = vec![Sphere {
            center: Point::new(0.0, 2.5, 0.0),
            radius: 0.4,
            material: Material::Emissive {
                color: Color::new(12.0, 11.0, 9.0),
            },
        }];
        let scene = Scene::with_prims(
            spheres,
            geoms,
            attribs,
            vec![tex],
            vec![],
            true,
            AccelMode::Bvh4,
        );
        let cam = Camera::new(
            Point::new(0.0, 2.2, 3.8),
            Point::new(0.0, 0.0, 0.0),
            40.0,
            16.0 / 9.0,
            0.0,
        );
        assert_cpu_gpu_match("textured-mesh", &scene, &cam, (128, 72), 256, 12, 0.02);
    }

    #[test]
    fn gpu_materials_scene_matches_cpu_statistically() {
        let (w, h) = (160usize, 90usize);
        let cam = materials_camera(w as f64 / h as f64);
        let hdr_path = Path::new("assets/venice_sunset_1k.hdr");
        let env = if hdr_path.exists() {
            Some(Arc::new(EnvMap::load_hdr(hdr_path).unwrap()))
        } else {
            Some(Arc::new(EnvMap::from_pixels(
                16,
                8,
                vec![Color::new(0.8, 0.9, 1.0); 16 * 8],
            )))
        };
        let scene = materials_scene(AccelMode::Bvh4).with_env(env, 1.0);
        assert_cpu_gpu_match("materials", &scene, &cam, (w, h), 128, 30, 0.02);
    }

    #[test]
    fn gpu_cornell_diffuse_scene_matches_cpu_statistically() {
        let (w, h) = (128usize, 72usize);
        let cam = cornell_camera(w as f64 / h as f64);
        let scene = cornell_diffuse_scene(AccelMode::Bvh4);
        assert_cpu_gpu_match("cornell-diffuse", &scene, &cam, (w, h), 1024, 30, 0.02);
    }

    #[test]
    fn gpu_diffuse_env_scene_matches_cpu_statistically() {
        let (w, h) = (160usize, 90usize);
        let cam = diffuse_env_camera(w as f64 / h as f64);
        let hdr_path = Path::new("assets/venice_sunset_1k.hdr");
        let env = if hdr_path.exists() {
            Some(Arc::new(EnvMap::load_hdr(hdr_path).unwrap()))
        } else {
            Some(Arc::new(EnvMap::from_pixels(
                16,
                8,
                vec![Color::new(0.8, 0.9, 1.0); 16 * 8],
            )))
        };
        let scene = diffuse_env_scene(AccelMode::Bvh4).with_env(env, 1.0);
        assert_cpu_gpu_match("diffuse-env", &scene, &cam, (w, h), 128, 30, 0.02);
    }

    #[test]
    fn gpu_denoiser_matches_cpu_numerically_and_preserves_edges() {
        let (w, h) = (48usize, 32usize);
        let cam = cornell_camera(w as f64 / h as f64);
        let scene = cornell_scene(AccelMode::Bvh4);
        let Ok(mut gpu) = GpuRenderer::new(&scene, &cam, w as u32, h as u32) else {
            eprintln!("skipping gpu_denoiser_matches_cpu_numerically: no GPU adapter");
            return;
        };

        gpu.render_samples(8);
        let aovs = gpu.read_aovs();
        let cfg = DenoiseConfig::default();
        let cpu_out = crate::denoise::denoise_cpu(&aovs, &cfg, 4);

        let denoiser = GpuDenoiser::new(gpu.device(), w as u32, h as u32);
        let target = denoiser.create_target(gpu.device(), gpu.accum_buffer());
        denoiser.run(gpu.device(), gpu.queue(), &target, gpu.total_samples(), &cfg, false);
        let gpu_out = denoiser.read_output(gpu.device(), gpu.queue());

        assert_eq!(cpu_out.len(), gpu_out.len());
        let mut max_diff = 0.0f64;
        for (i, (c, g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            let d = (c.x - g.x).abs().max((c.y - g.y).abs()).max((c.z - g.z).abs());
            max_diff = max_diff.max(d);
            assert!(
                d < 1e-3,
                "GPU vs CPU denoiser mismatch at pixel {i}: cpu={c:?}, gpu={g:?}, diff={d}"
            );
        }
        eprintln!("GPU vs CPU denoiser on cornell 8spp ({w}x{h}): max_diff={max_diff:.6}");

        let n_px = w * h;
        let mut synth = crate::denoise::AovBuffers {
            width: w,
            height: h,
            color: vec![Color::new(0.8, 0.2, 0.2); n_px],
            albedo: vec![Color::new(0.8, 0.2, 0.2); n_px],
            normal: vec![Vec3::new(1.0, 0.0, 0.0); n_px],
            depth: vec![4.0; n_px],
            variance: vec![0.1; n_px],
        };
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                if x >= w / 2 {
                    synth.normal[p] = Vec3::new(0.0, 1.0, 0.0);
                    synth.depth[p] = 12.0 + 0.05 * y as f64;
                    synth.albedo[p] = Color::new(0.2, 0.7, 0.3);
                    let jitter = if (x + y) % 2 == 0 { 0.15 } else { -0.15 };
                    synth.color[p] = Color::new(0.2 + jitter, 0.7 + jitter, 0.3 + jitter);
                }
            }
        }
        let synth_cpu = crate::denoise::denoise_cpu(&synth, &cfg, 4);
        let synth_gpu = denoiser.denoise_aovs(gpu.device(), gpu.queue(), &synth, &cfg);
        let mut synth_max_diff = 0.0f64;
        for (i, (c, g)) in synth_cpu.iter().zip(synth_gpu.iter()).enumerate() {
            let d = (c.x - g.x).abs().max((c.y - g.y).abs()).max((c.z - g.z).abs());
            synth_max_diff = synth_max_diff.max(d);
            assert!(
                d < 1e-4,
                "GPU vs CPU synthetic denoiser mismatch at {i}: cpu={c:?}, gpu={g:?}, diff={d}"
            );
        }
        eprintln!("GPU vs CPU synthetic denoiser max_diff={synth_max_diff:.7}");

        gpu.reset_accumulation();
        gpu.render_samples(1);
        let aovs_1 = gpu.read_aovs();
        let cpu_1 = crate::denoise::denoise_cpu(&aovs_1, &cfg.for_spp(1), 4);
        denoiser.run(gpu.device(), gpu.queue(), &target, gpu.total_samples(), &cfg, false);
        let gpu_1 = denoiser.read_output(gpu.device(), gpu.queue());
        let max_diff_1 = cpu_1
            .iter()
            .zip(gpu_1.iter())
            .map(|(c, g)| (c.x - g.x).abs().max((c.y - g.y).abs()).max((c.z - g.z).abs()))
            .fold(0.0f64, f64::max);
        eprintln!("GPU vs CPU 1-spp denoiser max_diff={max_diff_1:.6}");
        assert!(max_diff_1 < 1e-3, "1-spp GPU vs CPU mismatch: {max_diff_1}");
    }

    #[test]
    fn gpu_aov_sanity_matches_cpu() {
        let (w, h) = (32usize, 18usize);
        let cam = Camera::new(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(0.0, 0.0, 0.0),
            45.0,
            w as f64 / h as f64,
            0.0,
        );
        let alb = Color::new(0.4, 0.7, 0.2);
        let scene = Scene::with_accel(
            vec![Sphere {
                center: Vec3::new(0.0, 0.0, 0.0),
                radius: 1.0,
                material: Material::Lambertian { albedo: alb },
            }],
            true,
            AccelMode::Bvh4,
        );
        let Ok(mut gpu) = GpuRenderer::new(&scene, &cam, w as u32, h as u32) else {
            eprintln!("skipping gpu_aov_sanity_matches_cpu: no GPU adapter");
            return;
        };
        gpu.render_samples(1);
        let ga1 = gpu.read_aovs();
        let center = 9 * 32 + 16;
        assert!(
            (ga1.normal[center].length() - 1.0).abs() < 1e-5,
            "1-spp hit normal not unit length: {:?}",
            ga1.normal[center]
        );

        gpu.render_samples(3);
        let ga = gpu.read_aovs();
        let (ca, _) = crate::scene::render_cpu_with_aovs(&scene, &cam, w, h, 4, 8, 2);

        assert!((ga.albedo[center] - alb).length() < 1e-4);
        assert!(
            (ga.normal[center].length() - 1.0).abs() < 1e-2,
            "4-spp averaged normal unexpected length: {:?}",
            ga.normal[center]
        );
        assert!((ga.normal[center] - ca.normal[center]).length() < 0.05);
        assert!((ga.depth[center] - ca.depth[center]).abs() < 0.05);
        assert!(ga.normal[0].length() < 1e-6);
        assert!(ga.depth[0].abs() < 1e-6);
        assert!((ga.albedo[0] - ca.albedo[0]).length() < 0.02);

        // Smooth-normal textured triangle AOV + denoiser parity
        let tex = Texture::from_rgba_srgb(2, 2, vec![
            255, 0, 0, 255, 0, 255, 0, 255,
            0, 0, 255, 255, 255, 255, 0, 255,
        ]);
        let tri_scene = Scene::with_prims(
            vec![],
            vec![TriGeom {
                p0: Point::new(-1.5, -1.0, 0.0),
                p1: Point::new(1.5, -1.0, 0.0),
                p2: Point::new(0.0, 1.5, 0.0),
            }],
            vec![TriAttrib {
                n0: Vec3::new(-0.3, -0.2, 1.0).unit(),
                n1: Vec3::new(0.3, -0.2, 1.0).unit(),
                n2: Vec3::new(0.0, 0.3, 1.0).unit(),
                uv0: [0.0, 0.0],
                uv1: [1.0, 0.0],
                uv2: [0.5, 1.0],
                material: Material::Lambertian { albedo: Color::new(1.0, 1.0, 1.0) },
                tex_id: 0,
                has_alpha: false,
            }],
            vec![tex],
            vec![],
            true,
            AccelMode::Bvh4,
        );
        let Ok(mut tgpu) = GpuRenderer::new(&tri_scene, &cam, w as u32, h as u32) else {
            return;
        };
        tgpu.render_samples(8);
        let tga = tgpu.read_aovs();
        let (tca, _) = crate::scene::render_cpu_with_aovs(&tri_scene, &cam, w, h, 8, 8, 2);
        assert!((tga.albedo[center] - tca.albedo[center]).length() < 0.02);
        assert!((tga.normal[center] - tca.normal[center]).length() < 0.02);
        assert!(tga.normal[center].length() > 0.9);
        let tden = GpuDenoiser::new(tgpu.device(), w as u32, h as u32);
        let ttgt = tden.create_target(tgpu.device(), tgpu.accum_buffer());
        tden.run(tgpu.device(), tgpu.queue(), &ttgt, tgpu.total_samples(), &DenoiseConfig::default(), false);
        let td_gpu = tden.read_output(tgpu.device(), tgpu.queue());
        let td_cpu = crate::denoise::denoise_cpu(&tga, &DenoiseConfig::default(), 4);
        let max_d = td_cpu.iter().zip(td_gpu.iter())
            .map(|(c, g)| (c.x - g.x).abs().max((c.y - g.y).abs()).max((c.z - g.z).abs()))
            .fold(0.0f64, f64::max);
        assert!(max_d < 1e-3, "textured mesh denoiser CPU/GPU mismatch: {max_d}");
    }

    fn alpha_cutout_test_scene(aspect: f64, accel: AccelMode) -> (Scene, Camera) {
        // Checkerboard cutout mask (opaque green / transparent) suspended above a white floor,
        // lit by an area light sphere so both primary/bounce hits and shadow rays test alpha cutouts.
        let mut rgba = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16 {
            for x in 0..16 {
                let opaque = (x / 4 + y / 4) % 2 == 0;
                if opaque {
                    rgba.extend_from_slice(&[60, 200, 80, 255]);
                } else {
                    rgba.extend_from_slice(&[60, 200, 80, 0]);
                }
            }
        }
        let cutout_tex = Texture::from_rgba_srgb(16, 16, rgba);
        let floor_mat = Material::Lambertian {
            albedo: Color::new(0.85, 0.85, 0.85),
        };
        let leaf_mat = Material::Lambertian {
            albedo: Color::new(1.0, 1.0, 1.0),
        };
        let n = Vec3::new(0.0, 1.0, 0.0);
        let geoms = vec![
            // Floor at y = 0
            TriGeom {
                p0: Point::new(-4.0, 0.0, 4.0),
                p1: Point::new(4.0, 0.0, 4.0),
                p2: Point::new(4.0, 0.0, -4.0),
            },
            TriGeom {
                p0: Point::new(-4.0, 0.0, 4.0),
                p1: Point::new(4.0, 0.0, -4.0),
                p2: Point::new(-4.0, 0.0, -4.0),
            },
            // Cutout canopy at y = 1.2
            TriGeom {
                p0: Point::new(-1.8, 1.2, 1.8),
                p1: Point::new(1.8, 1.2, 1.8),
                p2: Point::new(1.8, 1.2, -1.8),
            },
            TriGeom {
                p0: Point::new(-1.8, 1.2, 1.8),
                p1: Point::new(1.8, 1.2, -1.8),
                p2: Point::new(-1.8, 1.2, -1.8),
            },
        ];
        let attribs = vec![
            TriAttrib::flat(floor_mat),
            TriAttrib::flat(floor_mat),
            TriAttrib {
                n0: n,
                n1: n,
                n2: n,
                uv0: [0.0, 0.0],
                uv1: [1.0, 0.0],
                uv2: [1.0, 1.0],
                material: leaf_mat,
                tex_id: 0,
                has_alpha: true,
            },
            TriAttrib {
                n0: n,
                n1: n,
                n2: n,
                uv0: [0.0, 0.0],
                uv1: [1.0, 1.0],
                uv2: [0.0, 1.0],
                material: leaf_mat,
                tex_id: 0,
                has_alpha: true,
            },
        ];
        let spheres = vec![Sphere {
            center: Point::new(0.8, 3.6, 0.4),
            radius: 0.45,
            material: Material::Emissive {
                color: Color::new(18.0, 17.0, 15.0),
            },
        }];
        let scene = Scene::with_prims(
            spheres,
            geoms,
            attribs,
            vec![cutout_tex],
            vec![],
            true,
            accel,
        );
        let cam = Camera::new(
            Point::new(0.0, 3.0, 4.2),
            Point::new(0.0, 0.5, 0.0),
            42.0,
            aspect,
            0.0,
        );
        (scene, cam)
    }

    #[test]
    fn gpu_alpha_cutout_mesh_matches_cpu_statistically() {
        let (scene, cam) = alpha_cutout_test_scene(16.0 / 9.0, AccelMode::Bvh4);
        assert_cpu_gpu_match("alpha-cutout-mesh", &scene, &cam, (128, 72), 256, 12, 0.02);
    }

    #[test]
    fn web_rtscene_bundles_fit_default_webgpu_limits() {
        let dir = std::path::Path::new("web/dist/scenes");
        if !dir.is_dir() {
            return;
        }
        let default_max_binding: u64 = 128 * 1024 * 1024;
        let default_max_tex_dim: u32 = 8192;
        let mut checked = 0usize;
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "rtscene"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let bytes = std::fs::read(&path).unwrap();
            let loaded = crate::rtscene::load_rtscene_from_bytes(
                &bytes,
                16.0 / 9.0,
                AccelMode::Bvh2,
                None,
            )
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
            let flat = flatten_scene_bvh(&loaded.scene, false);
            let threaded = build_threaded(&flat.nodes, flat.root, 0);
            let nodes_bytes =
                flat.nodes.len() as u64 * 64 + threaded.len() as u64 * 32;
            let bvh_idx_bytes = flat.bvh_indices.len() as u64 * 4;
            let spheres_bytes = flat.spheres.len() as u64 * 48;
            let tri_geoms_bytes = flat.tri_geoms.len() as u64 * 36;
            let tri_attribs_bytes = flat.tri_attribs.len() as u64 * 64;
            let atlas = pack_texture_atlas(&loaded.scene.textures, default_max_tex_dim)
                .unwrap_or_else(|e| panic!("{} atlas exceeded 8192: {e}", path.display()));
            let max_buf = [
                ("bvh_nodes", nodes_bytes),
                ("bvh_indices", bvh_idx_bytes),
                ("spheres", spheres_bytes),
                ("tri_geoms", tri_geoms_bytes),
                ("tri_attribs", tri_attribs_bytes),
            ]
            .into_iter()
            .max_by_key(|&(_, sz)| sz)
            .unwrap();
            eprintln!(
                "[gpu-limits] {:28} tris={:7} largest={} ({:.2} MiB) atlas={}x{}",
                path.file_name().unwrap().to_string_lossy(),
                loaded.scene.tri_geoms.len(),
                max_buf.0,
                max_buf.1 as f64 / (1024.0 * 1024.0),
                atlas.width,
                atlas.height
            );
            assert!(
                max_buf.1 <= default_max_binding,
                "{}: buffer {} ({} B) exceeds default 128 MiB WebGPU limit",
                path.display(),
                max_buf.0,
                max_buf.1
            );
            checked += 1;
        }
        assert!(checked >= 6, "expected >= 6 .rtscene bundles in web/dist/scenes");
    }

    #[test]
    fn gpu_many_lights_matches_cpu_statistically() {
        let (w, h) = (96usize, 54usize);
        let scene = crate::scene::many_lights_scene(AccelMode::Bvh4);
        let cam = crate::scene::many_lights_camera(w as f64 / h as f64);
        assert_cpu_gpu_match("many-lights", &scene, &cam, (w, h), 512, 8, 0.04);
    }

    #[test]
    fn gpu_restir_converges_to_mis_on_cornell_mesh_and_many_lights() {
        let (w, h) = (64usize, 36usize);
        let aspect = w as f64 / h as f64;
        let mean_rgb = |img: &[Color]| {
            let sum = img.iter().copied().fold(Color::default(), |a, b| a + b);
            sum / img.len() as f64
        };

        for (name, scene, cam, mis_spp, restir_spp, tol) in [
            (
                "cornell-mesh",
                cornell_mesh_scene(AccelMode::Bvh2),
                cornell_mesh_camera(aspect),
                512u32,
                64u32,
                0.015,
            ),
            (
                "many-lights",
                crate::scene::many_lights_scene(AccelMode::Bvh2),
                crate::scene::many_lights_camera(aspect),
                2048u32,
                128u32,
                0.025,
            ),
        ] {
            let Ok(mut gpu_mis) = GpuRenderer::new(&scene, &cam, w as u32, h as u32) else {
                eprintln!("skipping gpu_restir_converges_to_mis: no GPU adapter");
                return;
            };
            gpu_mis.set_depth(8);
            gpu_mis.render_samples(mis_spp);
            let mis_img = gpu_mis.read_image();

            let Ok(mut gpu_restir) = GpuRenderer::new(&scene, &cam, w as u32, h as u32) else {
                return;
            };
            gpu_restir.set_depth(8);
            gpu_restir.set_restir(true);
            gpu_restir.render_samples(restir_spp);
            let restir_img = gpu_restir.read_image();

            let m_mis = mean_rgb(&mis_img);
            let m_res = mean_rgb(&restir_img);
            let diff = (m_mis - m_res).length();
            eprintln!(
                "[restir-gpu] {name}: MIS({mis_spp} spp) mean={m_mis:?}, ReSTIR({restir_spp} spp) mean={m_res:?}, diff={diff:.5}"
            );
            assert!(
                diff < tol,
                "{name}: GPU ReSTIR mean {m_res:?} diverged from MIS mean {m_mis:?} (diff={diff:.5} >= {tol})"
            );
            assert!(gpu_restir.total_rays() > 0);
        }
    }

    #[test]
    fn gpu_restir_banded_matches_unbanded() {
        let (w, h) = (64u32, 36u32);
        let scene = crate::scene::many_lights_scene(AccelMode::Bvh2);
        let cam = crate::scene::many_lights_camera(w as f64 / h as f64);

        let Ok(mut unbanded) = GpuRenderer::new(&scene, &cam, w, h) else {
            return;
        };
        unbanded.set_depth(4);
        unbanded.set_restir(true);
        unbanded.render_samples(8);
        let img_a = unbanded.read_image();

        let Ok(mut b1) = GpuRenderer::new(&scene, &cam, w, h) else {
            return;
        };
        b1.set_depth(4);
        b1.set_batch_size(1);
        b1.set_restir(true);
        b1.render_samples(8);
        let img_b1 = b1.read_image();

        let Ok(mut banded) = GpuRenderer::new(&scene, &cam, w, h) else {
            return;
        };
        banded.set_depth(4);
        banded.set_max_pixels_per_dispatch(512);
        banded.set_restir(true);
        banded.render_samples(8);
        let img_b = banded.read_image();

        let diff_batch = img_a
            .iter()
            .zip(img_b1.iter())
            .map(|(&a, &b)| (a - b).length())
            .fold(0.0f64, f64::max);
        let diff_band = img_b1
            .iter()
            .zip(img_b.iter())
            .map(|(&a, &b)| (a - b).length())
            .fold(0.0f64, f64::max);
        assert!(diff_band < 1e-4, "ReSTIR banded vs unbanded mismatch: {diff_band}");
        assert!(diff_batch < 1e-4, "ReSTIR batch4 vs batch1 mismatch: {diff_batch}");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_restir_hwrt_matches_flat() {
        TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(TraversalMode::HardwareRt)));
        let (w, h) = (64u32, 36u32);
        let scene = crate::scene::many_lights_scene(AccelMode::None);
        let cam = crate::scene::many_lights_camera(w as f64 / h as f64);
        let hw_res = GpuRenderer::new(&scene, &cam, w, h);
        TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
        let Ok(mut gpu_hw) = hw_res else {
            eprintln!("skipping gpu_restir_hwrt_matches_flat: HWRT unsupported");
            return;
        };
        gpu_hw.set_depth(6);
        gpu_hw.set_restir(true);
        gpu_hw.render_samples(64);
        let hw_img = gpu_hw.read_image();

        let scene_sw = crate::scene::many_lights_scene(AccelMode::Bvh2);
        let mut gpu_sw = GpuRenderer::new(&scene_sw, &cam, w, h).unwrap();
        gpu_sw.set_depth(6);
        gpu_sw.set_restir(true);
        gpu_sw.render_samples(64);
        let sw_img = gpu_sw.read_image();

        let mean = |img: &[Color]| img.iter().copied().fold(Color::default(), |a, b| a + b) / img.len() as f64;
        let diff = (mean(&hw_img) - mean(&sw_img)).length();
        assert!(diff < 0.03, "ReSTIR HWRT vs flat mean diff {diff}");
    }
}
