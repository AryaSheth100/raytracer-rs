// WGSL compute path tracer with unified binary BVH traversal (spheres + triangles),
// Woop-Benthin-Wald (2013) watertight triangle intersection, RTG Ch.6 ray offset,
// GGX VNDF microfacet BSDFs, NEE + MIS (area lights + HDR env CDFs), texture atlas,
// unbiased Russian roulette, progressive accumulation, PCG RNG, and 64-bit ray counting.

const LEAF_BIT: u32 = 0x80000000u;
const MIXED_LEAF_BIT: u32 = 0x40000000u;
const LEAF_TRI_BIT: u32 = 0x20000000u;
const PRIM_TRI_BIT: u32 = 0x80000000u;
const PRIM_ALPHA_BIT: u32 = 0x40000000u;
const PRIM_INDEX_MASK: u32 = 0x3fffffffu;
const EMPTY_NODE: u32 = 0xffffffffu;

// EMPTY_NODE's bit pattern is a NaN when viewed as f32, and WGSL forbids constant expressions
// that evaluate to NaN (Chrome's Tint rejects them; naga accepts). Bitcast at runtime instead.
fn pt_empty_ref_f32() -> f32 {
    var bits = EMPTY_NODE;
    return bitcast<f32>(bits);
}
const NO_TEX: u32 = 0xffffffffu;

const MAT_LAMBERTIAN: u32 = 0u;
const MAT_METAL: u32 = 1u;
const MAT_DIELECTRIC: u32 = 2u;
const MAT_EMISSIVE: u32 = 3u;

const INT_NAIVE: u32 = 0u;
const INT_NEE: u32 = 1u;
const INT_MIS: u32 = 2u;

const DELTA_ROUGHNESS: f32 = 1e-3;
const PI: f32 = 3.14159265358979323846;
const TWO_PI: f32 = 6.28318530717958647692;

struct Uniforms {
    cam_origin_lens: vec4<f32>,
    cam_lower_left: vec4<f32>,
    cam_horizontal: vec4<f32>,
    cam_vertical: vec4<f32>,
    cam_u: vec4<f32>,
    cam_v: vec4<f32>,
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
    // First image row of this dispatch: large frames are split into horizontal bands so
    // no single dispatch gets long enough to trip an OS GPU watchdog (Windows TDR).
    row_offset: u32,
    // Bit 0: ReSTIR DI active (skip primary area-light NEE & defer Welford luma_m2 update).
    restir_flags: u32,
    // Number of shadow rays in `accum` for the `restir_shadow_vis` pass.
    restir_ray_count: u32,
    // Added to the sample index in the random seed: a new sequence for every frame of a
    // moving scene (0 otherwise).
    frame_seed: u32,
    // Luminance cap for light found by bounced rays (0 = off, unbiased).
    indirect_clamp: f32,
    fog_params: vec4<f32>,
    fog_albedo: vec4<f32>,
    fog_min: vec4<f32>,
    fog_max: vec4<f32>,
    // Columns left of `split_x` trace at most `split_depth` bounces (0 = off).
    split_x: u32,
    split_depth: u32,
    // Threaded BVH: number of entries, and length of each direction-ordered list. Not shader
    // constants, so that all scenes share one compiled shader.
    threaded_count: u32,
    threaded_stride: u32,
    // Light cache: its place in `accum` (0 = off), and how many results a cell averages.
    cache_base: u32,
    cache_keep: f32,
    // Share of paths that go on past a known cell, to check it.
    cache_refresh: f32,
    // First bounce that may end in the cache.
    cache_from: u32,
};

// Bounce limit of the current pixel.
var<private> path_depth: u32 = 0u;

struct Sphere {
    center_radius: vec4<f32>,
    albedo_param: vec4<f32>,
    mat_type: u32,
    param2: f32,
    dispersion: f32,
    _pad2: u32,
};

struct TriGeom {
    p0x: f32,
    p0y: f32,
    p0z: f32,
    p1x: f32,
    p1y: f32,
    p1z: f32,
    p2x: f32,
    p2y: f32,
    p2z: f32,
};

fn tri_p0(t: TriGeom) -> vec3<f32> { return vec3<f32>(t.p0x, t.p0y, t.p0z); }
fn tri_p1(t: TriGeom) -> vec3<f32> { return vec3<f32>(t.p1x, t.p1y, t.p1z); }
fn tri_p2(t: TriGeom) -> vec3<f32> { return vec3<f32>(t.p2x, t.p2y, t.p2z); }

struct TriAttrib {
    n0_u0: vec4<f32>,
    n1_v0: vec4<f32>,
    n2_u1: vec4<f32>,
    uv12_mat: vec4<f32>, // (uv1.y, uv2.x, uv2.y, bitcast<f32>(mat_id))
};

struct Stats {
    rays_lo: atomic<u32>,
    rays_hi: atomic<u32>,
};

struct MatInfo {
    albedo_param: vec4<f32>,
    mat_type: u32,
    tex_id: u32,
    param2: f32,
    // Packed bump/normal map (NO_BUMP if none): bit 31 normal map, bits 24..30 strength*16,
    // bits 0..23 bump texture id. See `encode_bump` in mod.rs.
    bump: u32,
};

struct Light {
    prim_ref: u32,
    select_prob: f32,
    cdf: f32,
};

@group(0) @binding(0) var<uniform> params: Uniforms;
@group(0) @binding(3) var<storage, read> spheres: array<Sphere>;
@group(0) @binding(4) var<storage, read> tri_geom: array<TriGeom>;
@group(0) @binding(5) var<storage, read> tri_attrib: array<TriAttrib>;
// Packed vec4<f32>: materials (2 vec4/mat), lights (1 vec4/light), tex_rects (1 vec4/tex), env_cdfs (4 f32/vec4)
@group(0) @binding(6) var<storage, read> scene_data: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> stats: Stats;
@group(0) @binding(9) var env_tex: texture_2d<f32>;
@group(0) @binding(10) var tex_atlas: texture_2d<f32>;

// Ray counting is injected from Rust (`ray_count_begin` / `ray_count_end`, plus the
// `wg_rays` workgroup variable for the reduction variant). See `RayCountMode` in mod.rs.

/// Add `n` rays to the 64-bit (lo, hi) global counter.
fn add_rays_global(n: u32) {
    if (n > 0u) {
        let old = atomicAdd(&stats.rays_lo, n);
        if (old > 0xffffffffu - n) {
            atomicAdd(&stats.rays_hi, 1u);
        }
    }
}

fn read_material(mat_id: u32) -> MatInfo {
    let base = mat_id * 2u;
    let a = scene_data[base];
    let b = scene_data[base + 1u];
    return MatInfo(a, bitcast<u32>(b.x), bitcast<u32>(b.y), b.z, bitcast<u32>(b.w));
}

fn read_light(idx: u32) -> Light {
    let v = scene_data[params.lights_offset + idx];
    return Light(bitcast<u32>(v.x), v.y, v.z);
}

fn read_env_cdf(idx: u32) -> f32 {
    return scene_data[params.env_cdf_offset + (idx >> 2u)][idx & 3u];
}

fn sample_tex_atlas(tex_id: u32, uv: vec2<f32>) -> vec4<f32> {
    let rect_f = scene_data[params.tex_rects_offset + tex_id];
    let rx = i32(bitcast<u32>(rect_f.x));
    let ry = i32(bitcast<u32>(rect_f.y));
    let rw = i32(bitcast<u32>(rect_f.z));
    let rh = i32(bitcast<u32>(rect_f.w));

    let uw = fract(uv.x);
    let vw = fract(1.0 - uv.y);

    let fx = uw * f32(rw) - 0.5;
    let fy = vw * f32(rh) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let ix0 = ((x0 % rw) + rw) % rw;
    let ix1 = (ix0 + 1) % rw;
    let iy0 = ((y0 % rh) + rh) % rh;
    let iy1 = (iy0 + 1) % rh;

    let c00 = textureLoad(tex_atlas, vec2<i32>(rx + ix0, ry + iy0), 0);
    let c10 = textureLoad(tex_atlas, vec2<i32>(rx + ix1, ry + iy0), 0);
    let c01 = textureLoad(tex_atlas, vec2<i32>(rx + ix0, ry + iy1), 0);
    let c11 = textureLoad(tex_atlas, vec2<i32>(rx + ix1, ry + iy1), 0);

    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

// --- Bump / normal mapping (mirrors scene.rs: bump_shading_normal) ---
const NO_BUMP: u32 = 0xffffffffu;
const BUMP_HEIGHT_SCALE: f32 = 4.0;

fn srgb_encode1(x: f32) -> f32 {
    let c = clamp(x, 0.0, 1.0);
    return select(1.055 * pow(c, 1.0 / 2.4) - 0.055, 12.92 * c, c <= 0.0031308);
}

// The atlas is Rgba8UnormSrgb, so loads come back sRGB-decoded. Normal and height maps are
// raw data: re-encode each texel BEFORE bilinear blending (exactly what the CPU does on the
// raw bytes), so CPU and GPU agree.
fn sample_tex_atlas_raw(tex_id: u32, uv: vec2<f32>) -> vec4<f32> {
    let rect_f = scene_data[params.tex_rects_offset + tex_id];
    let rx = i32(bitcast<u32>(rect_f.x));
    let ry = i32(bitcast<u32>(rect_f.y));
    let rw = i32(bitcast<u32>(rect_f.z));
    let rh = i32(bitcast<u32>(rect_f.w));
    let fx = fract(uv.x) * f32(rw) - 0.5;
    let fy = fract(1.0 - uv.y) * f32(rh) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let ix0 = ((x0 % rw) + rw) % rw;
    let ix1 = (ix0 + 1) % rw;
    let iy0 = ((y0 % rh) + rh) % rh;
    let iy1 = (iy0 + 1) % rh;
    let c00 = textureLoad(tex_atlas, vec2<i32>(rx + ix0, ry + iy0), 0);
    let c10 = textureLoad(tex_atlas, vec2<i32>(rx + ix1, ry + iy0), 0);
    let c01 = textureLoad(tex_atlas, vec2<i32>(rx + ix0, ry + iy1), 0);
    let c11 = textureLoad(tex_atlas, vec2<i32>(rx + ix1, ry + iy1), 0);
    let r00 = vec4<f32>(srgb_encode1(c00.x), srgb_encode1(c00.y), srgb_encode1(c00.z), c00.w);
    let r10 = vec4<f32>(srgb_encode1(c10.x), srgb_encode1(c10.y), srgb_encode1(c10.z), c10.w);
    let r01 = vec4<f32>(srgb_encode1(c01.x), srgb_encode1(c01.y), srgb_encode1(c01.z), c01.w);
    let r11 = vec4<f32>(srgb_encode1(c11.x), srgb_encode1(c11.y), srgb_encode1(c11.z), c11.w);
    return mix(mix(r00, r10, tx), mix(r01, r11, tx), ty);
}

fn bump_luma(c: vec4<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

// Perturb shading normal `ns` (already facing the ray) with a height or tangent-space normal
// map; tangent frame from the triangle's position and UV derivatives.
fn bump_shading_normal(
    ns: vec3<f32>,
    p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>,
    uv0: vec2<f32>, uv1: vec2<f32>, uv2: vec2<f32>,
    uv: vec2<f32>,
    bump: u32,
) -> vec3<f32> {
    let dp1 = p1 - p0;
    let dp2 = p2 - p0;
    let d1 = uv1 - uv0;
    let d2 = uv2 - uv0;
    let det = d1.x * d2.y - d1.y * d2.x;
    if (abs(det) < 1e-20) {
        return ns;
    }
    let r = 1.0 / det;
    let t_raw = (dp1 * d2.y - dp2 * d1.y) * r;
    let b_raw = (dp2 * d1.x - dp1 * d2.x) * r;
    let t_orth = t_raw - ns * dot(ns, t_raw);
    let tl2 = dot(t_orth, t_orth);
    if (!(tl2 > 1e-30)) {
        return ns;
    }
    let t = t_orth / sqrt(tl2);
    var b = cross(ns, t);
    if (dot(b, b_raw) < 0.0) {
        b = -b;
    }
    let tex = bump & 0x00ffffffu;
    let strength = f32((bump >> 24u) & 0x7fu) / 16.0;
    var n: vec3<f32>;
    if ((bump & 0x80000000u) != 0u) {
        let c = sample_tex_atlas_raw(tex, uv);
        n = t * ((c.x * 2.0 - 1.0) * strength) + b * ((c.y * 2.0 - 1.0) * strength) + ns * (c.z * 2.0 - 1.0);
    } else {
        let rect_f = scene_data[params.tex_rects_offset + tex];
        let rw = max(f32(bitcast<u32>(rect_f.z)), 1.0);
        let rh = max(f32(bitcast<u32>(rect_f.w)), 1.0);
        let h0 = bump_luma(sample_tex_atlas_raw(tex, uv));
        let hu = bump_luma(sample_tex_atlas_raw(tex, uv + vec2<f32>(1.0 / rw, 0.0)));
        let hv = bump_luma(sample_tex_atlas_raw(tex, uv + vec2<f32>(0.0, 1.0 / rh)));
        n = ns - (t * (hu - h0) + b * (hv - h0)) * (strength * BUMP_HEIGHT_SCALE);
    }
    let l2 = dot(n, n);
    if (!(l2 > 1e-24) || l2 > 1e30) {
        return ns;
    }
    return n / sqrt(l2);
}

fn alpha_pass(ti: u32, b0: f32, b1: f32) -> bool {
    let ta = tri_attrib[ti];
    let mat_id = bitcast<u32>(ta.uv12_mat.w);
    let minfo = read_material(mat_id);
    if (minfo.tex_id == NO_TEX) {
        return true;
    }
    let b2 = 1.0 - b0 - b1;
    let uv0 = vec2<f32>(ta.n0_u0.w, ta.n1_v0.w);
    let uv1 = vec2<f32>(ta.n2_u1.w, ta.uv12_mat.x);
    let uv2 = vec2<f32>(ta.uv12_mat.y, ta.uv12_mat.z);
    let uv = uv0 * b0 + uv1 * b1 + uv2 * b2;
    return sample_tex_atlas(minfo.tex_id, uv).w >= 0.5;
}

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn pcg_next(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

// ---- Quasi-Monte Carlo sampling (QMC, injected from Rust) ----
// With QMC on, the per-path `rng` state is a *dimension counter* instead of a PCG state.
// Dimension pair k of sample i is a padded 2D Sobol point (Burley 2020): the sample index is
// shuffled per pair with a hash-based Owen scramble, and each coordinate is Owen-scrambled
// with a per-pixel seed. Every point is uniformly distributed (unbiased), but the samples of a
// pixel are stratified in every 2D projection.
var<private> qmc_on: bool = false;
var<private> qmc_index: u32 = 0u;
var<private> qmc_seed: u32 = 0u;

fn qmc_lk(x_in: u32, seed: u32) -> u32 {
    var x = x_in + seed;
    x = x ^ (x * 0x6c50b47cu);
    x = x ^ (x * 0xb82f1e52u);
    x = x ^ (x * 0xc7afe638u);
    x = x ^ (x * 0x8d22f6e6u);
    return x;
}

fn qmc_owen(x: u32, seed: u32) -> u32 {
    return reverseBits(qmc_lk(reverseBits(x), seed));
}

// Second Sobol dimension: direction numbers v_0 = 2^31, v_j = v_{j-1} ^ (v_{j-1} >> 1).
fn qmc_sobol1(i_in: u32) -> u32 {
    var i = i_in;
    var v = 0x80000000u;
    var r = 0u;
    loop {
        if (i == 0u) {
            break;
        }
        if ((i & 1u) != 0u) {
            r = r ^ v;
        }
        i = i >> 1u;
        v = v ^ (v >> 1u);
    }
    return r;
}

// The shuffled index is masked to 16 bits: Sobol points are linear in the index bits, and
// the shuffle maps the first 2^m samples to one aligned block, so the high bits only add a
// per-pixel digital shift that the output Owen scramble already randomises (exact for up to
// 65536 samples per pixel). This halves the cost of `qmc_sobol1`.
fn qmc_pair_index(pair_seed: u32) -> u32 {
    return qmc_owen(qmc_index, pair_seed) & 0xffffu;
}

fn qmc_to_f32(x: u32) -> f32 {
    return f32(x >> 8u) * (1.0 / 16777216.0);
}

fn qmc_sample(dim: u32) -> f32 {
    let pair_seed = pcg_hash(qmc_seed ^ ((dim >> 1u) * 0x9e3779b9u));
    let idx = qmc_pair_index(pair_seed);
    if ((dim & 1u) == 0u) {
        return qmc_to_f32(qmc_owen(reverseBits(idx), pair_seed ^ 0x68bc21ebu));
    }
    return qmc_to_f32(qmc_owen(qmc_sobol1(idx), pair_seed ^ 0x02e5be93u));
}

fn qmc_sample2(pair: u32) -> vec2<f32> {
    let pair_seed = pcg_hash(qmc_seed ^ (pair * 0x9e3779b9u));
    let idx = qmc_pair_index(pair_seed);
    return vec2<f32>(
        qmc_to_f32(qmc_owen(reverseBits(idx), pair_seed ^ 0x68bc21ebu)),
        qmc_to_f32(qmc_owen(qmc_sobol1(idx), pair_seed ^ 0x02e5be93u)),
    );
}

fn rand_f32(state: ptr<function, u32>) -> f32 {
    if (QMC && qmc_on) {
        let d = *state;
        *state = d + 1u;
        return qmc_sample(d);
    }
    return f32(pcg_next(state) >> 8u) * (1.0 / 16777216.0);
}

// Two dimensions forming one stratified 2D point (QMC aligns to a dimension pair).
fn rand2(state: ptr<function, u32>) -> vec2<f32> {
    if (QMC && qmc_on) {
        let d = (*state + 1u) & ~1u;
        *state = d + 2u;
        return qmc_sample2(d >> 1u);
    }
    let a = rand_f32(state);
    let b = rand_f32(state);
    return vec2<f32>(a, b);
}

// QMC dimension layout: 0-1 pixel, 2-3 lens, 4 wavelength; each bounce owns 32 dimensions.
const QMC_PATH_BASE: u32 = 6u;
const QMC_DIMS_PER_BOUNCE: u32 = 32u;

fn rand_unit_disk(state: ptr<function, u32>) -> vec2<f32> {
    let uv = rand2(state);
    let r = sqrt(uv.x);
    let theta = TWO_PI * uv.y;
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

fn hit_sphere(
    center_radius: vec4<f32>,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
) -> f32 {
    let oc = origin - center_radius.xyz;
    let radius = center_radius.w;
    let half_b = dot(oc, unit_dir);
    let f_perp = oc - half_b * unit_dir;
    let disc = radius * radius - dot(f_perp, f_perp);
    if (disc < 0.0) {
        return -1.0;
    }
    let sqrt_d = sqrt(disc);
    let sign_b = select(-1.0, 1.0, half_b >= 0.0);
    let q = -half_b - sign_b * sqrt_d;
    if (q == 0.0) {
        return -1.0;
    }
    let c = dot(oc, oc) - radius * radius;
    let r0 = c / q;
    let r1 = q;
    let t_near = min(r0, r1);
    let t_far = max(r0, r1);
    if (t_near > t_min && t_near < t_max) {
        return t_near;
    }
    if (t_far > t_min && t_far < t_max) {
        return t_far;
    }
    return -1.0;
}

// --- Woop, Benthin, Wald (2013) watertight ray-triangle intersection ---

struct WoopRay {
    kx: u32,
    ky: u32,
    kz: u32,
    sx: f32,
    sy: f32,
    sz: f32,
};

fn vec_comp(v: vec3<f32>, axis: u32) -> f32 {
    return select(select(v.z, v.y, axis == 1u), v.x, axis == 0u);
}

fn make_woop_ray(dir: vec3<f32>) -> WoopRay {
    let ad = abs(dir);
    var kz = 2u;
    if (ad.x > ad.y && ad.x > ad.z) {
        kz = 0u;
    } else if (ad.y > ad.z) {
        kz = 1u;
    }
    var kx = (kz + 1u) % 3u;
    var ky = (kx + 1u) % 3u;
    let dz = vec_comp(dir, kz);
    if (dz < 0.0) {
        let tmp = kx;
        kx = ky;
        ky = tmp;
    }
    let sz = 1.0 / dz;
    let sx = vec_comp(dir, kx) * sz;
    let sy = vec_comp(dir, ky) * sz;
    return WoopRay(kx, ky, kz, sx, sy, sz);
}

fn hit_triangle_woop(
    tri: TriGeom,
    origin: vec3<f32>,
    wr: WoopRay,
    t_min: f32,
    t_max: f32,
) -> vec3<f32> {
    let a = tri_p0(tri) - origin;
    let b = tri_p1(tri) - origin;
    let c = tri_p2(tri) - origin;

    let akz = vec_comp(a, wr.kz);
    let bkz = vec_comp(b, wr.kz);
    let ckz = vec_comp(c, wr.kz);

    let ax = vec_comp(a, wr.kx) - wr.sx * akz;
    let ay = vec_comp(a, wr.ky) - wr.sy * akz;
    let bx = vec_comp(b, wr.kx) - wr.sx * bkz;
    let by = vec_comp(b, wr.ky) - wr.sy * bkz;
    let cx = vec_comp(c, wr.kx) - wr.sx * ckz;
    let cy = vec_comp(c, wr.ky) - wr.sy * ckz;

    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;

    if ((u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0)) {
        return vec3<f32>(-1.0);
    }

    let det = u + v + w;
    if (det == 0.0) {
        return vec3<f32>(-1.0);
    }

    let az = wr.sz * akz;
    let bz = wr.sz * bkz;
    let cz = wr.sz * ckz;
    let t_scaled = u * az + v * bz + w * cz;

    if (det > 0.0) {
        if (t_scaled <= t_min * det || t_scaled >= t_max * det) {
            return vec3<f32>(-1.0);
        }
    } else {
        if (t_scaled >= t_min * det || t_scaled <= t_max * det) {
            return vec3<f32>(-1.0);
        }
    }

    let inv_det = 1.0 / det;
    return vec3<f32>(t_scaled * inv_det, u * inv_det, v * inv_det);
}

fn hit_triangle_woop_any(
    tri: TriGeom,
    origin: vec3<f32>,
    wr: WoopRay,
    t_min: f32,
    t_max: f32,
) -> bool {
    let a = tri_p0(tri) - origin;
    let b = tri_p1(tri) - origin;
    let c = tri_p2(tri) - origin;

    let akz = vec_comp(a, wr.kz);
    let bkz = vec_comp(b, wr.kz);
    let ckz = vec_comp(c, wr.kz);

    let ax = vec_comp(a, wr.kx) - wr.sx * akz;
    let ay = vec_comp(a, wr.ky) - wr.sy * akz;
    let bx = vec_comp(b, wr.kx) - wr.sx * bkz;
    let by = vec_comp(b, wr.ky) - wr.sy * bkz;
    let cx = vec_comp(c, wr.kx) - wr.sx * ckz;
    let cy = vec_comp(c, wr.ky) - wr.sy * ckz;

    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;

    if ((u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0)) {
        return false;
    }

    let det = u + v + w;
    if (det == 0.0) {
        return false;
    }

    let az = wr.sz * akz;
    let bz = wr.sz * bkz;
    let cz = wr.sz * ckz;
    let t_scaled = u * az + v * bz + w * cz;

    if (det > 0.0) {
        return t_scaled > t_min * det && t_scaled < t_max * det;
    } else {
        return t_scaled < t_min * det && t_scaled > t_max * det;
    }
}

// Wächter & Binder (Ray Tracing Gems Ch. 6) scale-adaptive self-intersection offset.
fn offset_ray(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let origin = 1.0 / 32.0;
    let float_scale = 1.0 / 65536.0;
    let int_scale = 256.0;
    let of_i = vec3<i32>(i32(int_scale * n.x), i32(int_scale * n.y), i32(int_scale * n.z));
    let p_i = vec3<f32>(
        bitcast<f32>(bitcast<i32>(p.x) + select(of_i.x, -of_i.x, p.x < 0.0)),
        bitcast<f32>(bitcast<i32>(p.y) + select(of_i.y, -of_i.y, p.y < 0.0)),
        bitcast<f32>(bitcast<i32>(p.z) + select(of_i.z, -of_i.z, p.z < 0.0)),
    );
    return vec3<f32>(
        select(p_i.x, p.x + float_scale * n.x, abs(p.x) < origin),
        select(p_i.y, p.y + float_scale * n.y, abs(p.y) < origin),
        select(p_i.z, p.z + float_scale * n.z, abs(p.z) < origin),
    );
}

struct Hit {
    t: f32,
    prim_ref: u32,
    b0: f32,
    b1: f32,
};

// --- Diagnostics: brute-force sphere intersection (no BVH, no traversal stack) ---
// DEBUG_STAGE (injected from Rust; 0 in normal builds):
//   1 = sky only, 2 = brute-force primary hit only, 3 = BVH primary hit only,
//   4 = full path tracing with brute-force intersection. Spheres-only scenes.
fn debug_brute_force() -> bool {
    return DEBUG_STAGE == 2u || DEBUG_STAGE == 4u;
}

fn hit_spheres_brute(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_idx = EMPTY_NODE;
    for (var i: u32 = 0u; i < params.sphere_count; i = i + 1u) {
        if (i != ignore_idx) {
            let t = hit_sphere(spheres[i].center_radius, origin, unit_dir, t_min, closest);
            if (t > 0.0) {
                closest = t;
                best_idx = i;
            }
        }
    }
    return Hit(closest, best_idx, 0.0, 0.0);
}

// --- Orthonormal basis (Duff et al. 2017) ---

struct Onb {
    t: vec3<f32>,
    b: vec3<f32>,
    n: vec3<f32>,
};

fn build_onb(n: vec3<f32>) -> Onb {
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let tangent = vec3<f32>(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let bitangent = vec3<f32>(b, sign + n.y * n.y * a, -n.y);
    return Onb(tangent, bitangent, n);
}

fn to_local(onb: Onb, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v, onb.t), dot(v, onb.b), dot(v, onb.n));
}

fn to_world(onb: Onb, v: vec3<f32>) -> vec3<f32> {
    return onb.t * v.x + onb.b * v.y + onb.n * v.z;
}

// --- Fresnel & GGX microfacet BSDFs ---

fn power_heuristic(a: f32, b: f32) -> f32 {
    if (a <= 0.0) {
        return 0.0;
    }
    let r = b / a;
    return 1.0 / (1.0 + r * r);
}

fn schlick_color(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = 1.0 - clamp(cos_theta, 0.0, 1.0);
    let x2 = x * x;
    let x5 = x2 * x2 * x;
    return f0 + (vec3<f32>(1.0) - f0) * x5;
}

fn fresnel_dielectric(cos_theta_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    let cos_i = clamp(cos_theta_i, 0.0, 1.0);
    let sin_i_sq = max(0.0, 1.0 - cos_i * cos_i);
    let eta = eta_i / eta_t;
    let sin_t_sq = eta * eta * sin_i_sq;
    if (sin_t_sq >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(1.0 - sin_t_sq);
    let r_par = (eta_t * cos_i - eta_i * cos_t) / (eta_t * cos_i + eta_i * cos_t);
    let r_perp = (eta_i * cos_i - eta_t * cos_t) / (eta_i * cos_i + eta_t * cos_t);
    return 0.5 * (r_par * r_par + r_perp * r_perp);
}

fn ggx_d(h: vec3<f32>, alpha: f32) -> f32 {
    if (h.z <= 0.0) {
        return 0.0;
    }
    let a2 = alpha * alpha;
    let denom = h.z * h.z * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

fn ggx_lambda(v: vec3<f32>, alpha: f32) -> f32 {
    let abs_vz = abs(v.z);
    if (abs_vz < 1e-6) {
        return 1e6;
    }
    let a2 = alpha * alpha;
    let sin2 = max(0.0, 1.0 - abs_vz * abs_vz);
    let root = sqrt(abs_vz * abs_vz + a2 * sin2);
    return (root - abs_vz) / (2.0 * abs_vz);
}

fn ggx_g1(v: vec3<f32>, alpha: f32) -> f32 {
    if (abs(v.z) < 1e-6) {
        return 0.0;
    }
    return 1.0 / (1.0 + ggx_lambda(v, alpha));
}

fn ggx_g2(wo: vec3<f32>, wi: vec3<f32>, alpha: f32) -> f32 {
    if (abs(wo.z) < 1e-6 || abs(wi.z) < 1e-6) {
        return 0.0;
    }
    return 1.0 / (1.0 + ggx_lambda(wo, alpha) + ggx_lambda(wi, alpha));
}

fn sample_ggx_vndf(wo: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let vh = normalize(vec3<f32>(alpha * wo.x, alpha * wo.y, wo.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(lensq), lensq > 1e-10);
    let t2 = cross(vh, t1);

    let r = sqrt(u1);
    let phi = TWO_PI * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;

    let nh = t1 * p1 + t2 * p2 + vh * sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2));
    return normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}

fn eval_ggx_metal_local(wo: vec3<f32>, wi: vec3<f32>, albedo: vec3<f32>, alpha: f32) -> vec3<f32> {
    if (wo.z <= 1e-6 || wi.z <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let h_raw = wo + wi;
    if (dot(h_raw, h_raw) < 1e-12) {
        return vec3<f32>(0.0);
    }
    let h = normalize(h_raw);
    let d = ggx_d(h, alpha);
    let g = ggx_g2(wo, wi, alpha);
    let f = schlick_color(dot(wo, h), albedo);
    return f * (d * g / (4.0 * wo.z * wi.z));
}

fn pdf_ggx_metal_local(wo: vec3<f32>, wi: vec3<f32>, alpha: f32) -> f32 {
    if (wo.z <= 1e-6 || wi.z <= 1e-6) {
        return 0.0;
    }
    let h_raw = wo + wi;
    if (dot(h_raw, h_raw) < 1e-12) {
        return 0.0;
    }
    let h = normalize(h_raw);
    return ggx_g1(wo, alpha) * ggx_d(h, alpha) / (4.0 * wo.z);
}

fn eval_ggx_dielectric_local(
    wo: vec3<f32>,
    wi: vec3<f32>,
    eta_o: f32,
    eta_i: f32,
    alpha: f32,
) -> vec3<f32> {
    if (wo.z <= 1e-6 || abs(wi.z) <= 1e-6) {
        return vec3<f32>(0.0);
    }
    if (wi.z > 0.0) {
        let h_raw = wo + wi;
        if (dot(h_raw, h_raw) < 1e-12) {
            return vec3<f32>(0.0);
        }
        let h = normalize(h_raw);
        let f_r = fresnel_dielectric(dot(wo, h), eta_o, eta_i);
        let val = ggx_d(h, alpha) * ggx_g2(wo, wi, alpha) * f_r / (4.0 * wo.z * wi.z);
        return vec3<f32>(val);
    } else {
        let h_raw = -(wo * eta_o + wi * eta_i);
        if (dot(h_raw, h_raw) < 1e-12) {
            return vec3<f32>(0.0);
        }
        var h = normalize(h_raw);
        if (h.z < 0.0) {
            h = -h;
        }
        let cos_oh = dot(wo, h);
        let cos_ih = dot(wi, h);
        if (cos_oh <= 0.0 || cos_ih >= 0.0) {
            return vec3<f32>(0.0);
        }
        let denom = eta_o * cos_oh + eta_i * cos_ih;
        if (abs(denom) < 1e-6) {
            return vec3<f32>(0.0);
        }
        let f_r = fresnel_dielectric(cos_oh, eta_o, eta_i);
        let d = ggx_d(h, alpha);
        let g = ggx_g2(wo, wi, alpha);
        let val = (cos_oh * (-cos_ih)) / (wo.z * (-wi.z))
            * (eta_o * eta_o * (1.0 - f_r) * g * d)
            / (denom * denom);
        return vec3<f32>(val);
    }
}

fn pdf_ggx_dielectric_local(
    wo: vec3<f32>,
    wi: vec3<f32>,
    eta_o: f32,
    eta_i: f32,
    alpha: f32,
) -> f32 {
    if (wo.z <= 1e-6 || abs(wi.z) <= 1e-6) {
        return 0.0;
    }
    if (wi.z > 0.0) {
        let h_raw = wo + wi;
        if (dot(h_raw, h_raw) < 1e-12) {
            return 0.0;
        }
        let h = normalize(h_raw);
        let f_r = fresnel_dielectric(dot(wo, h), eta_o, eta_i);
        return f_r * ggx_g1(wo, alpha) * ggx_d(h, alpha) / (4.0 * wo.z);
    } else {
        let h_raw = -(wo * eta_o + wi * eta_i);
        if (dot(h_raw, h_raw) < 1e-12) {
            return 0.0;
        }
        var h = normalize(h_raw);
        if (h.z < 0.0) {
            h = -h;
        }
        let cos_oh = dot(wo, h);
        let cos_ih = dot(wi, h);
        if (cos_oh <= 0.0 || cos_ih >= 0.0) {
            return 0.0;
        }
        let denom = eta_o * cos_oh + eta_i * cos_ih;
        if (abs(denom) < 1e-6) {
            return 0.0;
        }
        let f_r = fresnel_dielectric(cos_oh, eta_o, eta_i);
        let dwh_dwi = (eta_i * eta_i * (-cos_ih)) / (denom * denom);
        let vndf_pdf = ggx_g1(wo, alpha) * cos_oh * ggx_d(h, alpha) / wo.z;
        return (1.0 - f_r) * vndf_pdf * dwh_dwi;
    }
}

struct BsdfSample {
    wi: vec3<f32>,
    f: vec3<f32>,
    pdf: f32,
    is_specular: bool,
};

struct SurfaceMat {
    albedo_param: vec4<f32>,
    mat_type: u32,
    param2: f32,
    // Cauchy dispersion B for dielectrics (0 = non-dispersive).
    dispersion: f32,
};

fn rough_param(sp: SurfaceMat) -> f32 {
    return select(sp.albedo_param.w, sp.param2, sp.mat_type == MAT_DIELECTRIC);
}

fn bsdf_is_delta(sp: SurfaceMat) -> bool {
    if (sp.mat_type == MAT_METAL) {
        return sp.albedo_param.w < DELTA_ROUGHNESS;
    }
    if (sp.mat_type == MAT_DIELECTRIC) {
        return sp.param2 < DELTA_ROUGHNESS;
    }
    return false;
}

// Interactive view: seen directly (or in mirrors), clear glass shows both what is behind it
// and what it reflects. Choosing one at random per ray makes it grainy, so such pixels trace
// two paths, one for each, weighted by the share of light that takes it.
const SPLIT_OFF: u32 = 0u;
const SPLIT_REFRACT: u32 = 1u;
const SPLIT_REFLECT: u32 = 2u;
var<private> split_pass: u32 = 0u;
var<private> split_share: f32 = 1.0;
// Share of the light that was reflected at the split.
var<private> split_mirrored: f32 = 0.0;
var<private> split_happened: bool = false;

fn bsdf_sample(
    sp: SurfaceMat,
    onb: Onb,
    front_face: bool,
    wo: vec3<f32>,
    rng: ptr<function, u32>,
) -> BsdfSample {
    let wo_l = to_local(onb, wo);
    if (wo_l.z <= 1e-6) {
        return BsdfSample(onb.n, vec3<f32>(0.0), 0.0, false);
    }

    if (sp.mat_type == MAT_LAMBERTIAN) {
        let u12 = rand2(rng);
        let u1 = u12.x;
        let u2 = u12.y;
        let r = sqrt(u1);
        let phi = TWO_PI * u2;
        let z = sqrt(max(0.0, 1.0 - u1));
        let wi_l = vec3<f32>(r * cos(phi), r * sin(phi), z);
        if (wi_l.z <= 1e-6) {
            return BsdfSample(onb.n, vec3<f32>(0.0), 0.0, false);
        }
        return BsdfSample(
            normalize(to_world(onb, wi_l)),
            sp.albedo_param.xyz / PI,
            wi_l.z / PI,
            false,
        );
    }

    if (sp.mat_type == MAT_METAL) {
        let roughness = sp.albedo_param.w;
        if (roughness < DELTA_ROUGHNESS) {
            let wi_l = vec3<f32>(-wo_l.x, -wo_l.y, wo_l.z);
            let f = schlick_color(wo_l.z, sp.albedo_param.xyz) / max(wi_l.z, 1e-6);
            return BsdfSample(normalize(to_world(onb, wi_l)), f, 1.0, true);
        }
        let alpha = roughness * roughness;
        let uh = rand2(rng);
        let h = sample_ggx_vndf(wo_l, alpha, uh.x, uh.y);
        let wi_l = reflect(-wo_l, h);
        if (wi_l.z <= 1e-6) {
            return BsdfSample(onb.n, vec3<f32>(0.0), 0.0, false);
        }
        let f = eval_ggx_metal_local(wo_l, wi_l, sp.albedo_param.xyz, alpha);
        let pdf = pdf_ggx_metal_local(wo_l, wi_l, alpha);
        return BsdfSample(normalize(to_world(onb, wi_l)), f, pdf, false);
    }

    if (sp.mat_type == MAT_DIELECTRIC) {
        let ior = sp.albedo_param.w;
        let roughness = sp.param2;
        let eta_o = select(ior, 1.0, front_face);
        let eta_i = select(1.0, ior, front_face);
        let eta = eta_o / eta_i;

        if (roughness < DELTA_ROUGHNESS) {
            let f_r = fresnel_dielectric(wo_l.z, eta_o, eta_i);
            var reflects = rand_f32(rng) < f_r;
            if (SPLIT_GLASS && split_pass != SPLIT_OFF) {
                reflects = split_pass == SPLIT_REFLECT;
                split_share = select(1.0 - f_r, f_r, reflects);
                split_mirrored = f_r;
                split_pass = SPLIT_OFF;
                split_happened = true;
            }
            if (reflects) {
                let wi_l = vec3<f32>(-wo_l.x, -wo_l.y, wo_l.z);
                let pdf = max(f_r, 1e-8);
                return BsdfSample(
                    normalize(to_world(onb, wi_l)),
                    vec3<f32>(f_r / max(wi_l.z, 1e-6)),
                    pdf,
                    true,
                );
            } else {
                let sin_o_sq = max(0.0, 1.0 - wo_l.z * wo_l.z);
                let sin_t_sq = eta * eta * sin_o_sq;
                if (sin_t_sq >= 1.0) {
                    let wi_l = vec3<f32>(-wo_l.x, -wo_l.y, wo_l.z);
                    return BsdfSample(
                        normalize(to_world(onb, wi_l)),
                        vec3<f32>(1.0 / max(wi_l.z, 1e-6)),
                        1.0,
                        true,
                    );
                }
                let cos_t = sqrt(1.0 - sin_t_sq);
                let wi_l = vec3<f32>(-eta * wo_l.x, -eta * wo_l.y, -cos_t);
                let t_prob = max(1.0 - f_r, 1e-8);
                let scale = (1.0 - f_r) * eta * eta / max(cos_t, 1e-6);
                return BsdfSample(
                    normalize(to_world(onb, wi_l)),
                    vec3<f32>(scale),
                    t_prob,
                    true,
                );
            }
        }

        let alpha = roughness * roughness;
        let uh = rand2(rng);
        let h = sample_ggx_vndf(wo_l, alpha, uh.x, uh.y);
        let cos_oh = clamp(dot(wo_l, h), 0.0, 1.0);
        let f_r = fresnel_dielectric(cos_oh, eta_o, eta_i);
        var wi_l: vec3<f32>;
        if (rand_f32(rng) < f_r) {
            wi_l = reflect(-wo_l, h);
            if (wi_l.z <= 1e-6) {
                return BsdfSample(onb.n, vec3<f32>(0.0), 0.0, false);
            }
        } else {
            let sin_t_sq = eta * eta * max(0.0, 1.0 - cos_oh * cos_oh);
            if (sin_t_sq >= 1.0) {
                return BsdfSample(onb.n, vec3<f32>(0.0), 0.0, false);
            }
            let cos_ih = -sqrt(1.0 - sin_t_sq);
            wi_l = normalize(h * (eta * cos_oh + cos_ih) - wo_l * eta);
            if (wi_l.z >= -1e-6) {
                return BsdfSample(onb.n, vec3<f32>(0.0), 0.0, false);
            }
        }
        let f = eval_ggx_dielectric_local(wo_l, wi_l, eta_o, eta_i, alpha);
        let pdf = pdf_ggx_dielectric_local(wo_l, wi_l, eta_o, eta_i, alpha);
        return BsdfSample(normalize(to_world(onb, wi_l)), f, pdf, false);
    }

    return BsdfSample(onb.n, vec3<f32>(0.0), 0.0, false);
}

fn bsdf_eval(sp: SurfaceMat, onb: Onb, front_face: bool, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    let wo_l = to_local(onb, wo);
    let wi_l = to_local(onb, wi);
    if (wo_l.z <= 1e-6) {
        return vec3<f32>(0.0);
    }
    if (sp.mat_type == MAT_LAMBERTIAN) {
        return select(vec3<f32>(0.0), sp.albedo_param.xyz / PI, wi_l.z > 1e-6);
    }
    if (sp.mat_type == MAT_METAL) {
        let roughness = sp.albedo_param.w;
        if (roughness < DELTA_ROUGHNESS || wi_l.z <= 1e-6) {
            return vec3<f32>(0.0);
        }
        return eval_ggx_metal_local(wo_l, wi_l, sp.albedo_param.xyz, roughness * roughness);
    }
    if (sp.mat_type == MAT_DIELECTRIC) {
        let roughness = sp.param2;
        if (roughness < DELTA_ROUGHNESS) {
            return vec3<f32>(0.0);
        }
        let ior = sp.albedo_param.w;
        let eta_o = select(ior, 1.0, front_face);
        let eta_i = select(1.0, ior, front_face);
        return eval_ggx_dielectric_local(wo_l, wi_l, eta_o, eta_i, roughness * roughness);
    }
    return vec3<f32>(0.0);
}

fn bsdf_pdf(sp: SurfaceMat, onb: Onb, front_face: bool, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    let wo_l = to_local(onb, wo);
    let wi_l = to_local(onb, wi);
    if (wo_l.z <= 1e-6) {
        return 0.0;
    }
    if (sp.mat_type == MAT_LAMBERTIAN) {
        return select(0.0, wi_l.z / PI, wi_l.z > 1e-6);
    }
    if (sp.mat_type == MAT_METAL) {
        let roughness = sp.albedo_param.w;
        if (roughness < DELTA_ROUGHNESS || wi_l.z <= 1e-6) {
            return 0.0;
        }
        return pdf_ggx_metal_local(wo_l, wi_l, roughness * roughness);
    }
    if (sp.mat_type == MAT_DIELECTRIC) {
        let roughness = sp.param2;
        if (roughness < DELTA_ROUGHNESS) {
            return 0.0;
        }
        let ior = sp.albedo_param.w;
        let eta_o = select(ior, 1.0, front_face);
        let eta_i = select(1.0, ior, front_face);
        return pdf_ggx_dielectric_local(wo_l, wi_l, eta_o, eta_i, roughness * roughness);
    }
    return 0.0;
}

// --- Sphere & Triangle area light sampling ---

fn sample_sphere_cone(
    origin: vec3<f32>,
    center: vec3<f32>,
    radius: f32,
    rng: ptr<function, u32>,
) -> vec4<f32> {
    let to_center = center - origin;
    let dist_sq = dot(to_center, to_center);
    let r2 = radius * radius;
    if (dist_sq <= r2) {
        return vec4<f32>(0.0);
    }
    let dist = sqrt(dist_sq);
    let sin_theta_max_sq = min(r2 / dist_sq, 1.0);
    let cos_theta_max = sqrt(max(0.0, 1.0 - sin_theta_max_sq));
    let one_minus_cos = sin_theta_max_sq / (1.0 + cos_theta_max);
    if (one_minus_cos <= 0.0) {
        return vec4<f32>(0.0);
    }

    let u12 = rand2(rng);
    let u1 = u12.x;
    let u2 = u12.y;
    let cos_theta = 1.0 - u1 * one_minus_cos;
    let sin_theta = sqrt(max(0.0, u1 * one_minus_cos * (2.0 - u1 * one_minus_cos)));
    let phi = TWO_PI * u2;

    let w = to_center / dist;
    let frame = build_onb(w);
    let dir = normalize(frame.t * (cos(phi) * sin_theta) + frame.b * (sin(phi) * sin_theta) + w * cos_theta);
    let pdf = 1.0 / (TWO_PI * one_minus_cos);
    return vec4<f32>(dir, pdf);
}

fn sphere_cone_pdf_on_hit(origin: vec3<f32>, center: vec3<f32>, radius: f32) -> f32 {
    let to_center = center - origin;
    let dist_sq = dot(to_center, to_center);
    let r2 = radius * radius;
    if (dist_sq <= r2) {
        return 0.0;
    }
    let sin_theta_max_sq = min(r2 / dist_sq, 1.0);
    let cos_theta_max = sqrt(max(0.0, 1.0 - sin_theta_max_sq));
    let one_minus_cos = sin_theta_max_sq / (1.0 + cos_theta_max);
    if (one_minus_cos <= 0.0) {
        return 0.0;
    }
    return 1.0 / (TWO_PI * one_minus_cos);
}

fn sample_tri_light(origin: vec3<f32>, tri: TriGeom, rng: ptr<function, u32>) -> vec4<f32> {
    let p0 = tri_p0(tri);
    let p1 = tri_p1(tri);
    let p2 = tri_p2(tri);
    let cross_e = cross(p1 - p0, p2 - p0);
    let len = length(cross_e);
    let area = 0.5 * len;
    if (area <= 0.0) {
        return vec4<f32>(0.0);
    }
    let ng = cross_e / len;
    let r12 = rand2(rng);
    let r1 = r12.x;
    let r2 = r12.y;
    let su = sqrt(r1);
    let b0 = 1.0 - su;
    let b1 = r2 * su;
    let b2 = 1.0 - b0 - b1;
    let lp = p0 * b0 + p1 * b1 + p2 * b2;

    let to_light = lp - origin;
    let dist_sq = dot(to_light, to_light);
    if (dist_sq <= 1e-12) {
        return vec4<f32>(0.0);
    }
    let dir = to_light / sqrt(dist_sq);
    let cos_light = abs(dot(dir, ng));
    if (cos_light <= 1e-6) {
        return vec4<f32>(0.0);
    }
    let pdf = dist_sq / (area * cos_light);
    return vec4<f32>(dir, pdf);
}

fn tri_light_pdf_on_hit(origin: vec3<f32>, hit_point: vec3<f32>, tri: TriGeom) -> f32 {
    let cross_e = cross(tri_p1(tri) - tri_p0(tri), tri_p2(tri) - tri_p0(tri));
    let len = length(cross_e);
    let area = 0.5 * len;
    if (area <= 0.0) {
        return 0.0;
    }
    let ng = cross_e / len;
    let d = hit_point - origin;
    let dist_sq = dot(d, d);
    if (dist_sq <= 1e-12) {
        return 0.0;
    }
    let dir = d / sqrt(dist_sq);
    let cos_light = abs(dot(dir, ng));
    if (cos_light <= 1e-6) {
        return 0.0;
    }
    return dist_sq / (area * cos_light);
}

fn sample_light(rng: ptr<function, u32>) -> Light {
    if (params.light_count == 1u) {
        return read_light(0u);
    }
    let u = rand_f32(rng);
    var lo: u32 = 0u;
    var hi: u32 = params.light_count - 1u;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (read_light(mid).cdf < u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return read_light(lo);
}

// --- HDR environment map equirectangular lookup & 2D CDF sampling ---

fn dir_to_uv(dir: vec3<f32>) -> vec3<f32> {
    let cos_theta = clamp(dir.y, -1.0, 1.0);
    let theta = acos(cos_theta);
    let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    var phi = atan2(dir.z, dir.x);
    if (phi < 0.0) {
        phi = phi + TWO_PI;
    }
    let u = clamp(phi / TWO_PI, 0.0, 0.9999999);
    let v = clamp(theta / PI, 0.0, 0.9999999);
    return vec3<f32>(u, v, sin_theta);
}

fn uv_to_dir(u: f32, v: f32) -> vec4<f32> {
    let phi = u * TWO_PI;
    let theta = v * PI;
    let sin_theta = sin(theta);
    let dir = vec3<f32>(sin_theta * cos(phi), cos(theta), sin_theta * sin(phi));
    return vec4<f32>(dir, sin_theta);
}

fn env_eval(dir: vec3<f32>) -> vec3<f32> {
    let uvs = dir_to_uv(dir);
    let w = i32(params.env_width);
    let h = i32(params.env_height);
    let fx = uvs.x * f32(w) - 0.5;
    let fy = uvs.y * f32(h) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let ix0 = ((x0 % w) + w) % w;
    let ix1 = (ix0 + 1) % w;
    let iy0 = clamp(y0, 0, h - 1);
    let iy1 = min(iy0 + 1, h - 1);

    let c00 = textureLoad(env_tex, vec2<i32>(ix0, iy0), 0).xyz;
    let c10 = textureLoad(env_tex, vec2<i32>(ix1, iy0), 0).xyz;
    let c01 = textureLoad(env_tex, vec2<i32>(ix0, iy1), 0).xyz;
    let c11 = textureLoad(env_tex, vec2<i32>(ix1, iy1), 0).xyz;

    let top = mix(c00, c10, tx);
    let bot = mix(c01, c11, tx);
    return mix(top, bot, ty) * params.env_intensity;
}

fn env_pdf(dir: vec3<f32>) -> f32 {
    let uvs = dir_to_uv(dir);
    if (uvs.z < 1e-6) {
        return 0.0;
    }
    let ix = min(i32(uvs.x * f32(params.env_width)), i32(params.env_width) - 1);
    let iy = min(i32(uvs.y * f32(params.env_height)), i32(params.env_height) - 1);
    let p_uv = textureLoad(env_tex, vec2<i32>(ix, iy), 0).w;
    return p_uv / (2.0 * PI * PI * uvs.z);
}

fn sample_cdf(offset: u32, len: u32, u: f32) -> vec2<f32> {
    var lo: u32 = 0u;
    var hi: u32 = len - 2u;
    while (lo < hi) {
        let mid = (lo + hi + 1u) >> 1u;
        if (read_env_cdf(offset + mid) <= u) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    let c0 = read_env_cdf(offset + lo);
    let c1 = read_env_cdf(offset + lo + 1u);
    let du = select(0.0, clamp((u - c0) / (c1 - c0), 0.0, 0.9999999), c1 > c0);
    return vec2<f32>(f32(lo), du);
}

struct EnvSample {
    dir: vec3<f32>,
    radiance: vec3<f32>,
    pdf: f32,
};

fn env_sample(rng: ptr<function, u32>) -> EnvSample {
    let u12 = rand2(rng);
    let u1 = clamp(u12.x, 0.0, 0.9999999);
    let u2 = clamp(u12.y, 0.0, 0.9999999);
    let marg_len = params.env_height + 1u;
    let row_res = sample_cdf(0u, marg_len, u2);
    let iy = u32(row_res.x);
    let dv = row_res.y;

    let row_off = marg_len + iy * (params.env_width + 1u);
    let col_res = sample_cdf(row_off, params.env_width + 1u, u1);
    let ix = u32(col_res.x);
    let du = col_res.y;

    let u = (f32(ix) + du) / f32(params.env_width);
    let v = (f32(iy) + dv) / f32(params.env_height);
    let d_sin = uv_to_dir(u, v);
    let dir = d_sin.xyz;
    let sin_theta = d_sin.w;
    if (sin_theta < 1e-6) {
        return EnvSample(dir, env_eval(dir), 0.0);
    }
    let p_uv = textureLoad(env_tex, vec2<i32>(i32(ix), i32(iy)), 0).w;
    let pdf = p_uv / (2.0 * PI * PI * sin_theta);
    return EnvSample(dir, env_eval(dir), pdf);
}

fn background(dir: vec3<f32>) -> vec3<f32> {
    if (params.has_env != 0u) {
        return env_eval(dir);
    }
    if (params.sky == 0u) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let t = 0.5 * (dir.y + 1.0);
    return mix(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.5, 0.7, 1.0), t);
}

// --- Iterative path tracer ---

struct TraceResult {
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    normal: vec3<f32>,
    depth: f32,
    mesh_id: f32,
};

struct HitSurface {
    point: vec3<f32>,
    normal: vec3<f32>,
    ng: vec3<f32>,
    front_face: bool,
    sp: SurfaceMat,
    p_sel: f32,
    hit_mesh_id: f32,
    is_tri: bool,
};

fn decode_hit_surface(hit: Hit, cur_origin: vec3<f32>, cur_dir: vec3<f32>) -> HitSurface {
    let is_tri = HAS_TRIS && ((hit.prim_ref & PRIM_TRI_BIT) != 0u);
    var point: vec3<f32>;
    var normal: vec3<f32>;
    var ng: vec3<f32>;
    var front_face: bool;
    var sp: SurfaceMat;
    var p_sel: f32 = 0.0;
    var hit_mesh_id: f32 = 0.0;

    if (!is_tri) {
        let gsp = spheres[hit.prim_ref];
        point = cur_origin + cur_dir * hit.t;
        let outward = (point - gsp.center_radius.xyz) / gsp.center_radius.w;
        front_face = dot(cur_dir, outward) < 0.0;
        normal = select(-outward, outward, front_face);
        ng = normal;
        sp = SurfaceMat(gsp.albedo_param, gsp.mat_type, gsp.param2, gsp.dispersion);
        p_sel = gsp.param2;
        hit_mesh_id = f32(hit.prim_ref + 1u);
    } else {
        let ti = hit.prim_ref & (~PRIM_TRI_BIT);
        let tg = tri_geom[ti];
        let ta = tri_attrib[ti];
        let b0 = hit.b0;
        let b1 = hit.b1;
        let b2 = 1.0 - b0 - b1;
        let p0 = tri_p0(tg);
        let p1 = tri_p1(tg);
        let p2 = tri_p2(tg);
        point = p0 * b0 + p1 * b1 + p2 * b2;
        let ng_raw = cross(p1 - p0, p2 - p0);
        let ng_len2 = dot(ng_raw, ng_raw);
        let ng_unit = select(vec3<f32>(0.0, 1.0, 0.0), ng_raw / sqrt(ng_len2), ng_len2 > 1e-24);
        front_face = dot(cur_dir, ng_unit) < 0.0;
        ng = select(-ng_unit, ng_unit, front_face);

        let n_interp = ta.n0_u0.xyz * b0 + ta.n1_v0.xyz * b1 + ta.n2_u1.xyz * b2;
        let n_len2 = dot(n_interp, n_interp);
        var ns = select(ng, n_interp / sqrt(n_len2), n_len2 > 1e-20);
        if (dot(ns, ng) < 0.0) {
            ns = -ns;
        }
        let mat_id = bitcast<u32>(ta.uv12_mat.w);
        let minfo = read_material(mat_id);
        let uv0 = vec2<f32>(ta.n0_u0.w, ta.n1_v0.w);
        let uv1 = vec2<f32>(ta.n2_u1.w, ta.uv12_mat.x);
        let uv2 = vec2<f32>(ta.uv12_mat.y, ta.uv12_mat.z);
        let uv = uv0 * b0 + uv1 * b1 + uv2 * b2;
        if (minfo.bump != NO_BUMP && minfo.mat_type != MAT_DIELECTRIC) {
            ns = bump_shading_normal(ns, p0, p1, p2, uv0, uv1, uv2, uv, minfo.bump);
        }
        let wo_dir = -cur_dir;
        let dot_wo_ns = dot(wo_dir, ns);
        if (dot_wo_ns < 1e-4) {
            let dot_wo_ng = dot(wo_dir, ng);
            if (dot_wo_ng > 1e-4) {
                let alpha = clamp((1e-4 - dot_wo_ns) / (dot_wo_ng - dot_wo_ns), 0.0, 1.0);
                let blended = mix(ns, ng, alpha);
                let bl2 = dot(blended, blended);
                ns = select(ng, blended / sqrt(bl2), bl2 > 1e-20);
            } else {
                ns = ng;
            }
        }
        normal = ns;

        var alb_param = minfo.albedo_param;
        // Textures modulate Lambertian/Metal albedo only (dielectrics keep σa here).
        if (minfo.tex_id != NO_TEX && minfo.mat_type <= MAT_METAL) {
            let tc = sample_tex_atlas(minfo.tex_id, uv).xyz;
            alb_param = vec4<f32>(alb_param.xyz * tc, alb_param.w);
        }
        // Dielectric records carry dispersion in the bump word (see encode_material).
        let disp = select(0.0, bitcast<f32>(minfo.bump), minfo.mat_type == MAT_DIELECTRIC);
        sp = SurfaceMat(alb_param, minfo.mat_type, minfo.param2, disp);
        p_sel = minfo.param2;
        hit_mesh_id = -f32(mat_id + 1u);
    }

    return HitSurface(point, normal, ng, front_face, sp, p_sel, hit_mesh_id, is_tri);
}

fn restir_handles_surface(sp: SurfaceMat) -> bool {
    if (sp.mat_type == MAT_LAMBERTIAN) {
        return true;
    }
    if (sp.mat_type == MAT_METAL) {
        return sp.albedo_param.w >= 0.35;
    }
    return false;
}

// --- Participating medium (homogeneous fog box; mirrors scene.rs Fog / medium_nee) ---
// HAS_FOG (injected from Rust) compiles the medium code out entirely when fog is off.
fn fog_enabled() -> bool {
    return HAS_FOG && params.fog_params.z > 0.5;
}

// Overlap (a, b) of ray segment [t0, t1] with the fog box; empty when a >= b.
fn fog_overlap(o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32) -> vec2<f32> {
    // Own safe reciprocal: this file is also used with the hardware-RT traversal, which
    // does not include traversal_sw.wgsl (where safe_inv_dir lives).
    let eps = 1e-30;
    let inv = vec3<f32>(
        select(1.0 / d.x, select(1e30, -1e30, d.x < 0.0), abs(d.x) < eps),
        select(1.0 / d.y, select(1e30, -1e30, d.y < 0.0), abs(d.y) < eps),
        select(1.0 / d.z, select(1e30, -1e30, d.z < 0.0), abs(d.z) < eps),
    );
    let ta = (params.fog_min.xyz - o) * inv;
    let tb = (params.fog_max.xyz - o) * inv;
    let lo = min(ta, tb);
    let hi = max(ta, tb);
    let a = max(max(max(lo.x, lo.y), lo.z), t0);
    let b = min(min(min(hi.x, hi.y), hi.z), t1);
    return vec2<f32>(a, b);
}

fn fog_transmittance(o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32) -> f32 {
    if (!fog_enabled()) {
        return 1.0;
    }
    let ab = fog_overlap(o, d, t0, t1);
    if (!(ab.x < ab.y)) {
        return 1.0;
    }
    return exp(-params.fog_params.x * (ab.y - ab.x));
}

fn hg_phase(cos_t: f32, g: f32) -> f32 {
    let denom = max(1.0 + g * g - 2.0 * g * cos_t, 1e-12);
    return (1.0 - g * g) / (4.0 * PI * denom * sqrt(denom));
}

// Exact inverse-CDF Henyey-Greenstein sampling around `dir`: (wi, pdf).
fn hg_sample(dir: vec3<f32>, g: f32, rng: ptr<function, u32>) -> vec4<f32> {
    let u12 = rand2(rng);
    let u1 = u12.x;
    let u2 = u12.y;
    var cos_t = 1.0 - 2.0 * u1;
    if (abs(g) >= 1e-3) {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        cos_t = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
    }
    let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    let phi = TWO_PI * u2;
    let onb = build_onb(dir);
    let wi = normalize(onb.t * (cos(phi) * sin_t) + onb.b * (sin(phi) * sin_t) + onb.n * cos_t);
    return vec4<f32>(wi, hg_phase(cos_t, g));
}

// NEE from a scattering point in the fog: one light + one env sample, phase-weighted,
// shadow transmittance, MIS against phase sampling. Caller multiplies by throughput.
fn medium_nee(p: vec3<f32>, dir: vec3<f32>, rng: ptr<function, u32>, ray_count: ptr<function, u32>) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    let g = params.fog_params.y;
    if (params.light_count > 0u) {
        let light = sample_light(rng);
        var sampled = vec4<f32>(0.0);
        var le = vec3<f32>(0.0);
        if (!HAS_TRIS || (light.prim_ref & PRIM_TRI_BIT) == 0u) {
            let lsp = spheres[light.prim_ref];
            sampled = sample_sphere_cone(p, lsp.center_radius.xyz, lsp.center_radius.w, rng);
            le = lsp.albedo_param.xyz;
        } else {
            let lti = light.prim_ref & (~PRIM_TRI_BIT);
            sampled = sample_tri_light(p, tri_geom[lti], rng);
            le = read_material(bitcast<u32>(tri_attrib[lti].uv12_mat.w)).albedo_param.xyz;
        }
        if (sampled.w > 0.0) {
            let wi = sampled.xyz;
            var t_light: f32 = -1.0;
            if (!HAS_TRIS || (light.prim_ref & PRIM_TRI_BIT) == 0u) {
                t_light = hit_sphere(spheres[light.prim_ref].center_radius, p, wi, 1e-6, 1e20);
            } else {
                let lti = light.prim_ref & (~PRIM_TRI_BIT);
                t_light = hit_triangle_woop(tri_geom[lti], p, make_woop_ray(wi), 1e-6, 1e20).x;
            }
            if (t_light > 0.0) {
                *ray_count = *ray_count + 1u;
                if (!occluded_scene(p, wi, 1e-6, t_light, EMPTY_NODE, light.prim_ref)) {
                    let phase = hg_phase(dot(dir, wi), g);
                    let p_light = light.select_prob * sampled.w;
                    var w = 1.0;
                    if (params.integrator == INT_MIS) {
                        w = power_heuristic(p_light, phase);
                    }
                    out = out + spec_up(le) * (phase * fog_transmittance(p, wi, 0.0, t_light) * w / p_light);
                }
            }
        }
    }
    if (params.has_env != 0u) {
        let es = env_sample(rng);
        if (es.pdf > 0.0) {
            *ray_count = *ray_count + 1u;
            if (!occluded_scene(p, es.dir, 1e-6, 1e20, EMPTY_NODE, EMPTY_NODE)) {
                let phase = hg_phase(dot(dir, es.dir), g);
                var w = 1.0;
                if (params.integrator == INT_MIS) {
                    w = power_heuristic(es.pdf, phase);
                }
                out = out + spec_up(es.radiance) * (phase * fog_transmittance(p, es.dir, 0.0, 1e20) * w / es.pdf);
            }
        }
    }
    return out;
}

// ---- Hero-wavelength spectral transport (mirrors src/spectral.rs) ----
// SPECTRAL and SPEC_M0..2 (CMF -> white-balanced linear sRGB rows) are injected from Rust.
// The three vec3 slots of radiance/throughput hold values at wl_lambda.xyz.
var<private> wl_lambda: vec3<f32>;
var<private> wl_pdf: vec3<f32>;
// Smits basis (white, cyan, magenta, yellow, red, green, blue) at the three wavelengths.
var<private> wl_basis: array<vec3<f32>, 7>;

const SMITS_TABLE = array<f32, 70>(
    1.0000, 1.0000, 0.9999, 0.9993, 0.9992, 0.9998, 1.0000, 1.0000, 1.0000, 1.0000,
    0.9710, 0.9426, 1.0007, 1.0007, 1.0007, 1.0007, 0.1564, 0.0000, 0.0000, 0.0000,
    1.0000, 1.0000, 0.9685, 0.2229, 0.0000, 0.0458, 0.8369, 1.0000, 1.0000, 0.9959,
    0.0001, 0.0000, 0.1088, 0.6651, 1.0000, 1.0000, 0.9996, 0.9586, 0.9685, 0.9840,
    0.1012, 0.0515, 0.0000, 0.0000, 0.0000, 0.0000, 0.8325, 1.0149, 1.0149, 1.0149,
    0.0000, 0.0000, 0.0273, 0.7937, 1.0000, 0.9418, 0.1719, 0.0000, 0.0000, 0.0025,
    1.0000, 1.0000, 0.8916, 0.3323, 0.0000, 0.0000, 0.0003, 0.0369, 0.0483, 0.0496,
);

fn spec_lobe(x: f32, mu: f32, t1: f32, t2: f32) -> f32 {
    let t = (x - mu) * select(t2, t1, x < mu);
    return exp(-0.5 * t * t);
}

fn spec_cie_xyz(l: f32) -> vec3<f32> {
    let x = 1.056 * spec_lobe(l, 599.8, 0.0264, 0.0323) + 0.362 * spec_lobe(l, 442.0, 0.0624, 0.0374)
        - 0.065 * spec_lobe(l, 501.1, 0.0490, 0.0382);
    let y = 0.821 * spec_lobe(l, 568.8, 0.0213, 0.0247) + 0.286 * spec_lobe(l, 530.9, 0.0613, 0.0322);
    let z = 1.217 * spec_lobe(l, 437.0, 0.0845, 0.0278) + 0.681 * spec_lobe(l, 459.0, 0.0385, 0.0725);
    return vec3<f32>(x, y, z);
}

fn spec_rgb_weight(l: f32) -> vec3<f32> {
    let xyz = spec_cie_xyz(l);
    return vec3<f32>(dot(SPEC_M0, xyz), dot(SPEC_M1, xyz), dot(SPEC_M2, xyz));
}

fn spec_visible_pdf(l: f32) -> f32 {
    let c = cosh(0.0072 * (l - 538.0));
    return select(0.0, 0.0039398042 / (c * c), l >= 360.0 && l <= 830.0);
}

// Draw the hero wavelength and its two rotated companions; cache the Smits basis values.
fn spec_begin(u: f32) {
    var tbl = SMITS_TABLE;
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        let ui = fract(u + f32(i) / 3.0);
        let l = clamp(538.0 - 138.888889 * atanh(0.85691062 - 1.82750197 * ui), 360.0, 830.0);
        wl_lambda[i] = l;
        wl_pdf[i] = spec_visible_pdf(l);
        let x = clamp((l - 380.0) / 34.0 - 0.5, 0.0, 9.0);
        let i0 = min(u32(floor(x)), 8u);
        let f = x - f32(i0);
        for (var k: u32 = 0u; k < 7u; k = k + 1u) {
            wl_basis[k][i] = mix(tbl[k * 10u + i0], tbl[k * 10u + i0 + 1u], f);
        }
    }
}

// Smits RGB -> spectral values at the three wavelengths (emission scaled into [0, 1]).
fn spec_up(c_in: vec3<f32>) -> vec3<f32> {
    if (!SPECTRAL) {
        return c_in;
    }
    let c = max(c_in, vec3<f32>(0.0));
    let m = max(c.x, max(c.y, c.z));
    if (m <= 0.0) {
        return vec3<f32>(0.0);
    }
    let sc = max(m, 1.0);
    let r = c.x / sc;
    let g = c.y / sc;
    let b = c.z / sc;
    var v: vec3<f32>;
    if (r <= g && r <= b) {
        v = r * wl_basis[0];
        if (g <= b) {
            v = v + (g - r) * wl_basis[1] + (b - g) * wl_basis[6];
        } else {
            v = v + (b - r) * wl_basis[1] + (g - b) * wl_basis[5];
        }
    } else if (g <= r && g <= b) {
        v = g * wl_basis[0];
        if (r <= b) {
            v = v + (r - g) * wl_basis[2] + (b - r) * wl_basis[6];
        } else {
            v = v + (b - g) * wl_basis[2] + (r - b) * wl_basis[4];
        }
    } else {
        v = b * wl_basis[0];
        if (r <= g) {
            v = v + (r - b) * wl_basis[3] + (g - r) * wl_basis[5];
        } else {
            v = v + (g - b) * wl_basis[3] + (r - g) * wl_basis[4];
        }
    }
    return max(v * sc, vec3<f32>(0.0));
}

// Spectral radiance at the three wavelengths -> linear RGB estimate.
fn spec_to_rgb(l: vec3<f32>) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        if (wl_pdf[i] > 0.0 && l[i] != 0.0) {
            out = out + spec_rgb_weight(wl_lambda[i]) * (l[i] / (wl_pdf[i] * 3.0));
        }
    }
    return out;
}

fn spec_cauchy_ior(ior: f32, b: f32, l_nm: f32) -> f32 {
    let l = l_nm * 1e-3;
    return ior + b * (1.0 / (l * l) - 1.0 / (0.5876 * 0.5876));
}

// Rare bounced paths that find a tiny bright light (e.g. the sun in a mirror ball) show up as
// speckles; the interactive viewer caps them while its denoiser is on.
// ---- World-space light cache (interactive view) ----
// A hash table over small patches of the scene's matte surfaces, holding the light they send
// out divided by their colour. A path that reaches a known patch after its first bounce takes
// the answer from there and ends; now and then it goes on instead and improves the answer.
// Since those longer paths end in the cache too, it converges to light bounced many times.
//
// A cell is one vec4: the light, and check * 256 + count as an exactly stored integer. Writes
// may race; a lost update costs nothing, as thousands arrive every frame.
const CACHE_CELLS: u32 = 1u << 18u;
const CACHE_PROBES: u32 = 4u;
const CACHE_READY: u32 = 4u; // results before a cell may answer
const CACHE_CELL_ANGLE: f32 = 0.04; // cell size relative to the distance from the camera

struct CacheKey {
    slot: u32,
    check: u32,
    size: f32,
};

fn cache_key(p: vec3<f32>, n: vec3<f32>) -> CacheKey {
    let level = floor(log2(max(distance(p, params.cam_origin_lens.xyz), 1e-6) * CACHE_CELL_ANGLE));
    let size = exp2(level);
    let q = bitcast<vec3<u32>>(vec3<i32>(floor(p / size)));
    let a = abs(n);
    var side = select(4u, 5u, n.z < 0.0);
    if (a.x >= a.y && a.x >= a.z) {
        side = select(0u, 1u, n.x < 0.0);
    } else if (a.y >= a.z) {
        side = select(2u, 3u, n.y < 0.0);
    }
    let lod = bitcast<u32>(i32(level));
    let h = pcg_hash(q.x + pcg_hash(q.y + pcg_hash(q.z + pcg_hash(lod * 8u + side))));
    return CacheKey(h % CACHE_CELLS, (pcg_hash(h ^ 0x9e3779b9u) & 0xfffeu) + 1u, size);
}

// Light leaving the patch per unit of colour, and 1 if known.
fn cache_read(key: CacheKey) -> vec4<f32> {
    for (var i = 0u; i < CACHE_PROBES; i = i + 1u) {
        let cell = accum[params.cache_base + (key.slot + i) % CACHE_CELLS];
        let tag = u32(cell.w);
        if (tag / 256u == key.check) {
            return vec4<f32>(cell.xyz, select(0.0, 1.0, tag % 256u >= CACHE_READY));
        }
    }
    return vec4<f32>(0.0);
}

fn cache_write(key: CacheKey, light: vec3<f32>) {
    var weakest = key.slot;
    var weakest_count = 256u;
    for (var i = 0u; i < CACHE_PROBES; i = i + 1u) {
        let at = (key.slot + i) % CACHE_CELLS;
        let cell = accum[params.cache_base + at];
        let tag = u32(cell.w);
        let count = tag % 256u;
        if (tag / 256u == key.check) {
            let n = min(f32(count) + 1.0, params.cache_keep);
            accum[params.cache_base + at] = vec4<f32>(mix(cell.xyz, light, 1.0 / n), f32(key.check * 256u + u32(n)));
            return;
        }
        if (count < weakest_count) {
            weakest = at;
            weakest_count = count;
        }
    }
    if (weakest_count > 1u) {
        // All places are taken: wear down the least used one until it gives way.
        let cell = accum[params.cache_base + weakest];
        accum[params.cache_base + weakest].w = cell.w - 1.0;
        return;
    }
    accum[params.cache_base + weakest] = vec4<f32>(light, f32(key.check * 256u + 1u));
}

fn clamp_indirect(c: vec3<f32>, active_here: bool) -> vec3<f32> {
    if (!active_here || params.indirect_clamp <= 0.0) {
        return c;
    }
    return c * min(1.0, params.indirect_clamp / max(luma(c), 1e-6));
}

fn trace_path(
    init_origin: vec3<f32>,
    init_dir: vec3<f32>,
    rng: ptr<function, u32>,
    ray_count: ptr<function, u32>,
    restir_active: bool,
) -> TraceResult {
    var cur_origin = init_origin;
    var cur_dir = normalize(init_dir);
    var cur_t_min: f32 = select(0.001, 1e-4, HAS_TRIS);
    var radiance = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);
    var ignore_idx = EMPTY_NODE;
    var prev_bsdf_pdf: f32 = 0.0;
    var prev_specular: bool = true;
    var prev_hit_point = init_origin;
    var restir_handled_primary: bool = false;

    var aov_albedo = vec3<f32>(0.0);
    var aov_normal = vec3<f32>(0.0);
    var aov_depth: f32 = 0.0;
    var aov_mesh_id: f32 = 0.0;
    var aov_recorded = false;
    var aov_hit_delta = false;
    var aov_throughput = vec3<f32>(1.0);
    var aov_dist: f32 = 0.0;
    var companions_alive = SPECTRAL;
    // Absorption σa of the glass interior the path is in (zero = outside).
    var medium_sigma = vec3<f32>(0.0);
    // The patch whose light this path is measuring, and the state when it got there.
    var learning = false;
    var learn_key = CacheKey(0u, 0u, 0.0);
    var learn_radiance = vec3<f32>(0.0);
    var learn_throughput = vec3<f32>(1.0);
    if (SPECTRAL) {
        spec_begin(rand_f32(rng));
    }

    if (DEBUG_STAGE == 1u) {
        return TraceResult(background(cur_dir), vec3<f32>(0.5), vec3<f32>(0.0, 1.0, 0.0), 1.0, 0.0);
    }

    for (var bounce: u32 = 0u; bounce < path_depth; bounce = bounce + 1u) {
        if (QMC && qmc_on) {
            *rng = QMC_PATH_BASE + bounce * QMC_DIMS_PER_BOUNCE;
        }
        if (!(restir_active && bounce == 0u)) {
            *ray_count = *ray_count + 1u;
        }
        let hit = hit_scene(cur_origin, cur_dir, cur_t_min, 1e20, ignore_idx);
        if (DEBUG_STAGE == 2u || DEBUG_STAGE == 3u) {
            let shade = select(vec3<f32>(0.1), vec3<f32>(1.0 / (1.0 + 0.1 * hit.t)), hit.prim_ref != EMPTY_NODE);
            return TraceResult(shade, vec3<f32>(0.5), vec3<f32>(0.0, 1.0, 0.0), 1.0, 0.0);
        }

        // Participating medium: analog free-flight sampling inside the fog box (pass-through
        // weight 1, scattering weight = albedo). Mirrors Scene::trace_inner.
        if (fog_enabled()) {
            let t_hit = select(1e20, hit.t, hit.prim_ref != EMPTY_NODE);
            let ab = fog_overlap(cur_origin, cur_dir, max(cur_t_min, 0.0), t_hit);
            if (ab.x < ab.y) {
                let ts = ab.x - log(max(1.0 - rand_f32(rng), 1e-30)) / params.fog_params.x;
                if (ts < ab.y) {
                    let p = cur_origin + cur_dir * ts;
                    if (!aov_recorded) {
                        aov_albedo = aov_throughput * params.fog_albedo.xyz;
                        aov_normal = vec3<f32>(0.0);
                        aov_depth = aov_dist + ts;
                        aov_mesh_id = 0.0;
                        aov_recorded = true;
                    }
                    aov_dist = aov_dist + ts;
                    if (HAS_MEDIA) {
                        throughput = throughput * exp(-medium_sigma * ts);
                    }
                    throughput = throughput * spec_up(params.fog_albedo.xyz);
                    if (params.integrator != INT_NAIVE) {
                        radiance = radiance + throughput * medium_nee(p, cur_dir, rng, ray_count);
                    }
                    if (bounce + 1u == path_depth) {
                        break;
                    }
                    let hs_dir = hg_sample(cur_dir, params.fog_params.y, rng);
                    if (throughput.x <= 0.0 && throughput.y <= 0.0 && throughput.z <= 0.0) {
                        break;
                    }
                    if (bounce >= 3u) {
                        let q = min(max(max(throughput.x, throughput.y), throughput.z), 0.95);
                        if (rand_f32(rng) >= q) {
                            break;
                        }
                        throughput = throughput / q;
                    }
                    prev_bsdf_pdf = hs_dir.w;
                    prev_specular = false;
                    prev_hit_point = p;
                    cur_origin = p;
                    cur_dir = hs_dir.xyz;
                    ignore_idx = EMPTY_NODE;
                    cur_t_min = 1e-6;
                    continue;
                }
            }
        }
        // Light seen directly or in a mirror is never capped, only light a rough surface
        // happened to find.
        let after_surface = aov_recorded;
        if (hit.prim_ref == EMPTY_NODE) {
            let bg = background(cur_dir);
            if (!aov_recorded) {
                aov_albedo = aov_throughput * bg;
                aov_normal = vec3<f32>(0.0);
                aov_depth = 0.0;
                aov_mesh_id = select(0.0, 0.5, aov_hit_delta);
                aov_recorded = true;
            }
            var w = 1.0;
            if (bounce > 0u && !prev_specular && params.has_env != 0u) {
                if (params.integrator == INT_NEE) {
                    w = 0.0;
                } else if (params.integrator == INT_MIS) {
                    w = power_heuristic(prev_bsdf_pdf, env_pdf(cur_dir));
                }
            }
            radiance = radiance + clamp_indirect(throughput * spec_up(bg) * w, after_surface);
            break;
        }

        aov_dist = aov_dist + hit.t;
        if (HAS_MEDIA && any(medium_sigma > vec3<f32>(0.0))) {
            // Beer-Lambert through the glass interior up to this hit.
            throughput = throughput * exp(-medium_sigma * hit.t);
        }
        let hs = decode_hit_surface(hit, cur_origin, cur_dir);
        let is_tri = hs.is_tri;
        let point = hs.point;
        let normal = hs.normal;
        let ng = hs.ng;
        let front_face = hs.front_face;
        var sp = hs.sp;
        let p_sel = hs.p_sel;
        let hit_mesh_id = hs.hit_mesh_id;

        if (sp.mat_type == MAT_EMISSIVE) {
            if (!aov_recorded) {
                aov_albedo = aov_throughput * sp.albedo_param.xyz;
                aov_normal = normal;
                aov_depth = aov_dist;
                aov_mesh_id = select(hit_mesh_id, 0.5, aov_hit_delta);
                aov_recorded = true;
            }
            var w = 1.0;
            if (bounce > 0u && !prev_specular) {
                if (params.integrator == INT_NEE) {
                    w = 0.0;
                } else if (restir_handled_primary && bounce == 1u && p_sel > 0.0) {
                    w = 0.0;
                } else if (params.integrator == INT_MIS && p_sel > 0.0) {
                    if (!is_tri) {
                        let gsp = spheres[hit.prim_ref];
                        let p_cone = sphere_cone_pdf_on_hit(prev_hit_point, gsp.center_radius.xyz, gsp.center_radius.w);
                        w = power_heuristic(prev_bsdf_pdf, p_sel * p_cone);
                    } else {
                        let ti = hit.prim_ref & (~PRIM_TRI_BIT);
                        let p_area = tri_light_pdf_on_hit(prev_hit_point, point, tri_geom[ti]);
                        w = power_heuristic(prev_bsdf_pdf, p_sel * p_area);
                    }
                }
            }
            radiance = radiance + clamp_indirect(throughput * spec_up(sp.albedo_param.xyz) * w, after_surface);
            break;
        }

        // AOV albedo stays RGB; transport uses spectral values. Dielectrics store σa in the
        // colour slot, so their AOV albedo is white (as on the CPU).
        let rgb_albedo = select(sp.albedo_param.xyz, vec3<f32>(1.0), sp.mat_type == MAT_DIELECTRIC);
        if (SPECTRAL) {
            if (sp.mat_type == MAT_DIELECTRIC) {
                if (sp.dispersion > 0.0) {
                    // Each wavelength refracts differently: keep only the hero (x3).
                    if (companions_alive) {
                        throughput = vec3<f32>(throughput.x * 3.0, 0.0, 0.0);
                        companions_alive = false;
                    }
                    sp.albedo_param.w = spec_cauchy_ior(sp.albedo_param.w, sp.dispersion, wl_lambda.x);
                }
            } else {
                sp.albedo_param = vec4<f32>(spec_up(sp.albedo_param.xyz), sp.albedo_param.w);
            }
        }

        let onb = build_onb(normal);
        let wo = -cur_dir;
        let is_delta = bsdf_is_delta(sp);
        if (!aov_recorded && is_delta) {
            aov_hit_delta = true;
        }

        if (!aov_recorded && !is_delta) {
            aov_albedo = aov_throughput * rgb_albedo;
            aov_normal = normal;
            aov_depth = aov_dist;
            // The fraction says how glossy the surface is (see `lobe_width` in temporal.wgsl).
            let gloss = select(0.0, clamp(0.25 - 0.25 * rough_param(sp), 0.0, 0.2), sp.mat_type != MAT_LAMBERTIAN);
            aov_mesh_id = select(hit_mesh_id + gloss, 0.5, aov_hit_delta);
            aov_recorded = true;
        }

        if (LIGHT_CACHE && params.cache_base != 0u && bounce >= params.cache_from && !prev_specular && !learning
            && sp.mat_type == MAT_LAMBERTIAN) {
            // Look the light up a little to the side, so that cells don't show.
            let onb_jitter = rand2(rng) - 0.5;
            let own = cache_key(point, ng);
            let aside = point + (onb.t * onb_jitter.x + onb.b * onb_jitter.y) * own.size;
            let known = cache_read(cache_key(aside, ng));
            // Too close to where it came from, the patch is seen too large.
            let far_enough = hit.t > own.size;
            if (known.w > 0.5 && far_enough && rand_f32(rng) > params.cache_refresh) {
                radiance = radiance + clamp_indirect(throughput * sp.albedo_param.xyz * known.xyz, true);
                break;
            }
            learning = true;
            learn_key = own;
            learn_radiance = radiance;
            learn_throughput = throughput * max(sp.albedo_param.xyz, vec3<f32>(0.02));
        }

        // Next-event estimation for non-delta BSDFs
        let skip_light_nee = restir_active && bounce == 0u && restir_handles_surface(sp);
        if (skip_light_nee) {
            restir_handled_primary = true;
        }
        if (params.integrator != INT_NAIVE && !is_delta) {
            if (params.light_count > 0u && !skip_light_nee) {
                let light = sample_light(rng);
                var sampled = vec4<f32>(0.0);
                var le = vec3<f32>(0.0);
                if (!HAS_TRIS || (light.prim_ref & PRIM_TRI_BIT) == 0u) {
                    let lsp = spheres[light.prim_ref];
                    sampled = sample_sphere_cone(point, lsp.center_radius.xyz, lsp.center_radius.w, rng);
                    le = lsp.albedo_param.xyz;
                } else {
                    let lti = light.prim_ref & (~PRIM_TRI_BIT);
                    sampled = sample_tri_light(point, tri_geom[lti], rng);
                    let lmat_id = bitcast<u32>(tri_attrib[lti].uv12_mat.w);
                    le = read_material(lmat_id).albedo_param.xyz;
                }
                let light_pdf = sampled.w;
                if (light_pdf > 0.0) {
                    let wi = sampled.xyz;
                    let same_side = (dot(wi, ng) > 0.0) == (dot(wi, normal) > 0.0);
                    if (same_side) {
                        let f = bsdf_eval(sp, onb, front_face, wo, wi);
                        let cos_i = abs(dot(wi, normal));
                        if (cos_i > 0.0 && (f.x > 0.0 || f.y > 0.0 || f.z > 0.0)) {
                            *ray_count = *ray_count + 1u;
                            var shadow_origin = point;
                            var shadow_t_min: f32 = 0.001;
                            var shadow_ignore = EMPTY_NODE;
                            if (is_tri) {
                                let n_out = select(-ng, ng, dot(wi, ng) >= 0.0);
                                shadow_origin = offset_ray(point, n_out);
                                shadow_t_min = 1e-6;
                                shadow_ignore = hit.prim_ref;
                            } else {
                                let shadow_outward = front_face == (dot(wi, ng) > 0.0);
                                shadow_ignore = select(EMPTY_NODE, hit.prim_ref, shadow_outward);
                            }
                            var t_light: f32 = -1.0;
                            if (!HAS_TRIS || (light.prim_ref & PRIM_TRI_BIT) == 0u) {
                                t_light = hit_sphere(spheres[light.prim_ref].center_radius, shadow_origin, wi, shadow_t_min, 1e20);
                            } else {
                                let lti = light.prim_ref & (~PRIM_TRI_BIT);
                                let wr_l = make_woop_ray(wi);
                                t_light = hit_triangle_woop(tri_geom[lti], shadow_origin, wr_l, shadow_t_min, 1e20).x;
                            }
                            if (t_light > 0.0 && !occluded_scene(shadow_origin, wi, shadow_t_min, t_light, shadow_ignore, light.prim_ref)) {
                                let p_light = light.select_prob * light_pdf;
                                var w = 1.0;
                                if (params.integrator == INT_MIS) {
                                    w = power_heuristic(p_light, bsdf_pdf(sp, onb, front_face, wo, wi));
                                }
                                let tr = fog_transmittance(shadow_origin, wi, shadow_t_min, t_light);
                                radiance = radiance + throughput * f * spec_up(le) * (cos_i * w * tr / p_light);
                            }
                        }
                    }
                }
            }

            if (params.has_env != 0u) {
                let es = env_sample(rng);
                if (es.pdf > 0.0) {
                    let wi = es.dir;
                    let same_side = (dot(wi, ng) > 0.0) == (dot(wi, normal) > 0.0);
                    if (same_side) {
                        let f = bsdf_eval(sp, onb, front_face, wo, wi);
                        let cos_i = abs(dot(wi, normal));
                        if (cos_i > 0.0 && (f.x > 0.0 || f.y > 0.0 || f.z > 0.0)) {
                            *ray_count = *ray_count + 1u;
                            var shadow_origin = point;
                            var shadow_t_min: f32 = 0.001;
                            var shadow_ignore = EMPTY_NODE;
                            if (is_tri) {
                                let n_out = select(-ng, ng, dot(wi, ng) >= 0.0);
                                shadow_origin = offset_ray(point, n_out);
                                shadow_t_min = 1e-6;
                                shadow_ignore = hit.prim_ref;
                            } else {
                                let shadow_outward = front_face == (dot(wi, ng) > 0.0);
                                shadow_ignore = select(EMPTY_NODE, hit.prim_ref, shadow_outward);
                            }
                            if (!occluded_scene(shadow_origin, wi, shadow_t_min, 1e20, shadow_ignore, EMPTY_NODE)) {
                                var w = 1.0;
                                if (params.integrator == INT_MIS) {
                                    w = power_heuristic(es.pdf, bsdf_pdf(sp, onb, front_face, wo, wi));
                                }
                                let tr = fog_transmittance(shadow_origin, wi, shadow_t_min, 1e20);
                                radiance = radiance + throughput * f * spec_up(es.radiance) * (cos_i * w * tr / es.pdf);
                            }
                        }
                    }
                }
            }
        }

        if (bounce + 1u == path_depth) {
            break;
        }

        if (SPLIT_GLASS) {
            if (aov_recorded) {
                split_pass = SPLIT_OFF;
            }
            split_share = 1.0;
        }
        let bs = bsdf_sample(sp, onb, front_face, wo, rng);
        if (SPLIT_GLASS) {
            throughput = throughput * split_share;
        }
        if (bs.pdf <= 0.0) {
            break;
        }
        if ((dot(bs.wi, ng) > 0.0) != (dot(bs.wi, normal) > 0.0)) {
            break;
        }
        let cos_i = abs(dot(bs.wi, normal));
        let bsdf_weight = bs.f * (cos_i / bs.pdf);
        if (!aov_recorded && sp.mat_type == MAT_METAL) {
            aov_throughput = aov_throughput * select(bsdf_weight, rgb_albedo, SPECTRAL);
        }
        throughput = throughput * bsdf_weight;
        if (throughput.x <= 0.0 && throughput.y <= 0.0 && throughput.z <= 0.0) {
            break;
        }
        // Refraction through glass enters (front face) or leaves (back face) its medium.
        if (HAS_MEDIA && sp.mat_type == MAT_DIELECTRIC && (dot(bs.wi, ng) > 0.0) != (dot(wo, ng) > 0.0)) {
            medium_sigma = select(vec3<f32>(0.0), spec_up(sp.albedo_param.xyz), front_face);
        }

        if (bounce >= 3u) {
            // Interactive view: end very long paths sooner. Still unbiased; the few longest
            // paths hold up a whole frame while contributing next to nothing.
            let longest = select(0.95, 0.7, bounce >= 6u && params.indirect_clamp > 0.0);
            let p = min(max(throughput.x, max(throughput.y, throughput.z)), longest);
            if (rand_f32(rng) >= p) {
                break;
            }
            throughput = throughput / p;
        }

        prev_bsdf_pdf = bs.pdf;
        prev_specular = bs.is_specular;
        prev_hit_point = point;
        if (is_tri) {
            let n_out = select(-ng, ng, dot(bs.wi, ng) >= 0.0);
            cur_origin = offset_ray(point, n_out);
            cur_t_min = 1e-6;
            ignore_idx = hit.prim_ref;
        } else {
            let next_outward = front_face == (dot(bs.wi, ng) > 0.0);
            ignore_idx = select(EMPTY_NODE, hit.prim_ref, next_outward);
            cur_origin = point;
            cur_t_min = 0.001;
        }
        cur_dir = bs.wi;
    }

    if (LIGHT_CACHE && learning) {
        cache_write(learn_key, (radiance - learn_radiance) / max(learn_throughput, vec3<f32>(1e-4)));
    }
    if (SPECTRAL) {
        radiance = spec_to_rgb(radiance);
    }
    return TraceResult(radiance, aov_albedo, aov_normal, aov_depth, aov_mesh_id);
}

fn luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

@compute @workgroup_size(8, 4, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    ray_count_begin(local_idx);

    var local_rays: u32 = 0u;
    let px = gid.x;
    let py = gid.y + params.row_offset;

    let restir_active = (params.restir_flags & 1u) != 0u
        && !fog_enabled() // reservoirs don't model fog transmittance
        && !SPECTRAL
        && params.integrator != INT_NAIVE
        && params.light_count > 0u;

    if (px < params.width && py < params.height) {
        path_depth = select(params.max_depth, params.split_depth, px < params.split_x);
        let pixel_idx = py * params.width + px;
        let acc_base = pixel_idx * 3u;
        let denom_w = f32(params.width);
        let denom_h = f32(params.height);
        let prev_acc = accum[acc_base];
        var color_sum = prev_acc.xyz;
        var luma_m2 = prev_acc.w;
        let prev_ad = accum[acc_base + 1u];
        var albedo_sum = prev_ad.xyz;
        var depth_sum = prev_ad.w;
        var normal_sum = accum[acc_base + 2u].xyz;
        var last_mesh_id = accum[acc_base + 2u].w;

        for (var s: u32 = 0u; s < params.batch_samples; s = s + 1u) {
            let sample_idx = params.sample_offset + s;
            var rng = pcg_hash(pixel_idx ^ pcg_hash(sample_idx + 1u + params.frame_seed) ^ SEED);
            let _warm = pcg_next(&rng);
            // QMC (not with ReSTIR, whose G-buffer pass regenerates the same PCG camera ray).
            qmc_on = QMC && !restir_active;
            if (qmc_on) {
                qmc_index = sample_idx;
                qmc_seed = pcg_hash((pixel_idx * 0x9e3779b9u + 0x85ebca6bu) ^ SEED);
                rng = 0u;
            }

            let jit = rand2(&rng);
            let u = (f32(px) + jit.x) / denom_w;
            let v = (f32(params.height - 1u - py) + jit.y) / denom_h;

            let rd = rand_unit_disk(&rng) * params.cam_origin_lens.w;
            let offset = params.cam_u.xyz * rd.x + params.cam_v.xyz * rd.y;
            let ray_origin = params.cam_origin_lens.xyz + offset;
            let ray_dir = params.cam_lower_left.xyz
                + params.cam_horizontal.xyz * u
                + params.cam_vertical.xyz * v
                - ray_origin;

            // TRACE_IN_KERNEL=false is a diagnostics variant that keeps everything except
            // the path tracing itself (bindings, accumulation, ray counting).
            var tr = TraceResult(vec3<f32>(0.5), vec3<f32>(0.5), vec3<f32>(0.0, 1.0, 0.0), 1.0, 0.0);
            if (TRACE_IN_KERNEL) {
                split_happened = false;
                for (var pass_idx = 0u; pass_idx < 2u; pass_idx = pass_idx + 1u) {
                    let split = SPLIT_GLASS && params.indirect_clamp > 0.0 && !restir_active;
                    split_pass = select(SPLIT_OFF, SPLIT_REFRACT + pass_idx, split);
                    let one = trace_path(ray_origin, ray_dir, &rng, &local_rays, restir_active);
                    if (pass_idx == 0u) {
                        tr = one;
                    } else {
                        // Guide the denoiser by the surface seen in the larger share, and mix
                        // the colours like the light. Must not depend on noisy radiance.
                        let radiance = tr.radiance + one.radiance;
                        let albedo = mix(tr.albedo, one.albedo, split_mirrored);
                        if (split_mirrored > 0.5) {
                            tr = one;
                        }
                        tr.radiance = radiance;
                        tr.albedo = albedo;
                    }
                    if (!SPLIT_GLASS || !split_happened) {
                        break;
                    }
                }
            } else {
                local_rays = local_rays + 1u;
            }
            if (!restir_active) {
                let y = luma(tr.radiance);
                let old_mean = select(0.0, luma(color_sum) / f32(sample_idx), sample_idx > 0u);
                color_sum = color_sum + tr.radiance;
                let new_mean = luma(color_sum) / f32(sample_idx + 1u);
                luma_m2 = luma_m2 + (y - old_mean) * (y - new_mean);
            } else {
                color_sum = color_sum + tr.radiance;
            }
            albedo_sum = albedo_sum + tr.albedo;
            depth_sum = depth_sum + tr.depth;
            normal_sum = normal_sum + tr.normal;
            last_mesh_id = tr.mesh_id;
        }

        accum[acc_base] = vec4<f32>(color_sum, luma_m2);
        accum[acc_base + 1u] = vec4<f32>(albedo_sum, depth_sum);
        accum[acc_base + 2u] = vec4<f32>(normal_sum, last_mesh_id);
    }

    ray_count_end(local_idx, local_rays);
}

// ReSTIR DI primary-hit G-buffer pass (writes 3 vec4<f32> per pixel into `accum` slot 7).
@compute @workgroup_size(8, 4, 1)
fn restir_primary(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    ray_count_begin(local_idx);

    var local_rays: u32 = 0u;
    let px = gid.x;
    let py = gid.y + params.row_offset;

    if (px < params.width && py < params.height) {
        let pixel_idx = py * params.width + px;
        let base = pixel_idx * 3u;
        let denom_w = f32(params.width);
        let denom_h = f32(params.height);
        var rng = pcg_hash(pixel_idx ^ pcg_hash(params.sample_offset + 1u + params.frame_seed) ^ SEED);
        let _warm = pcg_next(&rng);

        let jit = rand2(&rng);
        let u = (f32(px) + jit.x) / denom_w;
        let v = (f32(params.height - 1u - py) + jit.y) / denom_h;
        let rd = rand_unit_disk(&rng) * params.cam_origin_lens.w;
        let offset = params.cam_u.xyz * rd.x + params.cam_v.xyz * rd.y;
        let ray_origin = params.cam_origin_lens.xyz + offset;
        let ray_dir = normalize(
            params.cam_lower_left.xyz
                + params.cam_horizontal.xyz * u
                + params.cam_vertical.xyz * v
                - ray_origin
        );
        let t_min = select(0.001, 1e-4, HAS_TRIS);
        local_rays = 1u;
        let hit = hit_scene(ray_origin, ray_dir, t_min, 1e20, EMPTY_NODE);
        if (hit.prim_ref != EMPTY_NODE) {
            let hs = decode_hit_surface(hit, ray_origin, ray_dir);
            let is_delta = bsdf_is_delta(hs.sp);
            if (hs.sp.mat_type != MAT_EMISSIVE && !is_delta && restir_handles_surface(hs.sp)) {
                accum[base] = vec4<f32>(hs.point, bitcast<f32>(hit.prim_ref));
                accum[base + 1u] = vec4<f32>(hs.normal, hit.t);
                let ff_bit = select(0u, 4u, hs.front_face);
                if (hs.sp.mat_type == MAT_LAMBERTIAN) {
                    accum[base + 2u] = vec4<f32>(hs.sp.albedo_param.xyz, bitcast<f32>(ff_bit));
                } else if (hs.sp.mat_type == MAT_METAL) {
                    let r_bits = (bitcast<u32>(hs.sp.albedo_param.w) & 0xfffffff8u) | 1u | ff_bit;
                    accum[base + 2u] = vec4<f32>(hs.sp.albedo_param.xyz, bitcast<f32>(r_bits));
                } else {
                    let flags = 2u | ff_bit;
                    accum[base + 2u] = vec4<f32>(hs.sp.albedo_param.w, hs.sp.param2, 0.0, bitcast<f32>(flags));
                }
            } else {
                accum[base] = vec4<f32>(0.0, 0.0, 0.0, pt_empty_ref_f32());
                accum[base + 1u] = vec4<f32>(0.0);
                accum[base + 2u] = vec4<f32>(0.0);
            }
        } else {
            accum[base] = vec4<f32>(0.0, 0.0, 0.0, pt_empty_ref_f32());
            accum[base + 1u] = vec4<f32>(0.0);
            accum[base + 2u] = vec4<f32>(0.0);
        }
    }

    ray_count_end(local_idx, local_rays);
}

// ReSTIR DI batched shadow-ray visibility pass (reads/writes `accum` slot 7 as ShadowRay array).
@compute @workgroup_size(64, 1, 1)
fn restir_shadow_vis(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    ray_count_begin(local_idx);

    var local_rays: u32 = 0u;
    let idx = gid.x;
    if (idx < params.restir_ray_count) {
        let base = idx * 3u;
        let r0 = accum[base];
        let r1 = accum[base + 1u];
        var r2 = accum[base + 2u];
        let t_max = r1.w;
        var vis: u32 = 0u;
        if (t_max > 0.0) {
            let origin = r0.xyz;
            let ignore1 = bitcast<u32>(r0.w);
            let dir = r1.xyz;
            let ignore2 = bitcast<u32>(r2.x);
            let t_min = r2.y;
            local_rays = 1u;
            let occ = occluded_scene(origin, dir, t_min, t_max, ignore1, ignore2);
            vis = select(0u, 1u, !occ);
        }
        r2.z = bitcast<f32>(vis);
        accum[base + 2u] = r2;
    }

    ray_count_end(local_idx, local_rays);
}
