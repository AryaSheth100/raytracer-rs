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
};

struct Sphere {
    center_radius: vec4<f32>,
    albedo_param: vec4<f32>,
    mat_type: u32,
    param2: f32,
    _pad1: u32,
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

struct BvhNode {
    left_min: vec3<f32>,
    left_child: u32,
    left_max: vec3<f32>,
    right_child: u32,
    right_min: vec3<f32>,
    _pad0: u32,
    right_max: vec3<f32>,
    _pad1: u32,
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
};

struct Light {
    prim_ref: u32,
    select_prob: f32,
    cdf: f32,
};

@group(0) @binding(0) var<uniform> params: Uniforms;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
// [0 .. prim_order_offset): BvhLeaf pairs (start, count); [prim_order_offset ..): prim_order
@group(0) @binding(2) var<storage, read> bvh_indices: array<u32>;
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
    return MatInfo(a, bitcast<u32>(b.x), bitcast<u32>(b.y), b.z);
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

fn rand_f32(state: ptr<function, u32>) -> f32 {
    return f32(pcg_next(state) >> 8u) * (1.0 / 16777216.0);
}

fn rand_unit_disk(state: ptr<function, u32>) -> vec2<f32> {
    let r = sqrt(rand_f32(state));
    let theta = TWO_PI * rand_f32(state);
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

fn safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
    let eps = 1e-30;
    let sx = select(1.0 / d.x, select(1e30, -1e30, d.x < 0.0), abs(d.x) < eps);
    let sy = select(1.0 / d.y, select(1e30, -1e30, d.y < 0.0), abs(d.y) < eps);
    let sz = select(1.0 / d.z, select(1e30, -1e30, d.z < 0.0), abs(d.z) < eps);
    return vec3<f32>(sx, sy, sz);
}

fn hit_aabb(
    box_min: vec3<f32>,
    box_max: vec3<f32>,
    origin: vec3<f32>,
    inv_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
) -> f32 {
    let t0 = (box_min - origin) * inv_dir;
    let t1 = (box_max - origin) * inv_dir;
    let t_small = min(t0, t1);
    let t_big = max(t0, t1);
    let t_enter = max(max(t_small.x, t_small.y), max(t_small.z, t_min));
    let t_exit = min(min(t_big.x, t_big.y), min(t_big.z, t_max));
    return select(1e30, t_enter, t_enter <= t_exit);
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

fn test_leaf(
    leaf_ref: u32,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    wr: WoopRay,
    has_tris: bool,
    t_min: f32,
    ignore_idx: u32,
    closest: ptr<function, f32>,
    best_prim: ptr<function, u32>,
    best_b0: ptr<function, f32>,
    best_b1: ptr<function, f32>,
) {
    if ((leaf_ref & MIXED_LEAF_BIT) == 0u) {
        let count = ((leaf_ref >> 26u) & 7u) + 1u;
        let base = leaf_ref & 0x03ffffffu;
        if (!has_tris || (leaf_ref & LEAF_TRI_BIT) == 0u) {
            for (var si: u32 = base; si < base + count; si = si + 1u) {
                if (si == ignore_idx) { continue; }
                let t = hit_sphere(spheres[si].center_radius, origin, unit_dir, t_min, *closest);
                if (t > 0.0) {
                    *closest = t;
                    *best_prim = si;
                }
            }
        } else {
            for (var ti: u32 = base; ti < base + count; ti = ti + 1u) {
                let k = ti | PRIM_TRI_BIT;
                if (k == ignore_idx) { continue; }
                let res = hit_triangle_woop(tri_geom[ti], origin, wr, t_min, *closest);
                if (res.x > 0.0) {
                    *closest = res.x;
                    *best_prim = k;
                    *best_b0 = res.y;
                    *best_b1 = res.z;
                }
            }
        }
        return;
    }

    let leaf_idx = leaf_ref & 0x3fffffffu;
    let start = bvh_indices[leaf_idx * 2u] + params.prim_order_offset;
    let count = bvh_indices[leaf_idx * 2u + 1u];
    let end = start + count;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let k = bvh_indices[i];
        let prim_id = k & (~PRIM_ALPHA_BIT);
        if (prim_id == ignore_idx) { continue; }
        if (!has_tris || (k & PRIM_TRI_BIT) == 0u) {
            let t = hit_sphere(spheres[k].center_radius, origin, unit_dir, t_min, *closest);
            if (t > 0.0) {
                *closest = t;
                *best_prim = k;
            }
        } else {
            let ti = k & PRIM_INDEX_MASK;
            let res = hit_triangle_woop(tri_geom[ti], origin, wr, t_min, *closest);
            if (res.x > 0.0) {
                if (HAS_ALPHA && (k & PRIM_ALPHA_BIT) != 0u && !alpha_pass(ti, res.y, res.z)) {
                    continue;
                }
                *closest = res.x;
                *best_prim = prim_id;
                *best_b0 = res.y;
                *best_b1 = res.z;
            }
        }
    }
}

fn test_sphere_leaf(
    leaf_ref: u32,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    ignore_idx: u32,
    closest: ptr<function, f32>,
    best_idx: ptr<function, u32>,
) {
    if ((leaf_ref & MIXED_LEAF_BIT) == 0u) {
        let count = ((leaf_ref >> 26u) & 7u) + 1u;
        let base = leaf_ref & 0x03ffffffu;
        for (var i: u32 = base; i < base + count; i = i + 1u) {
            if (i == ignore_idx) { continue; }
            let t = hit_sphere(spheres[i].center_radius, origin, unit_dir, t_min, *closest);
            if (t > 0.0) {
                *closest = t;
                *best_idx = i;
            }
        }
        return;
    }
    let leaf_idx = leaf_ref & 0x3fffffffu;
    let start = bvh_indices[leaf_idx * 2u] + params.prim_order_offset;
    let count = bvh_indices[leaf_idx * 2u + 1u];
    let end = start + count;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let k = bvh_indices[i];
        if (k == ignore_idx) { continue; }
        let t = hit_sphere(spheres[k].center_radius, origin, unit_dir, t_min, *closest);
        if (t > 0.0) {
            *closest = t;
            *best_idx = k;
        }
    }
}

fn hit_scene_spheres(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_idx = EMPTY_NODE;

    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_idx, 0.0, 0.0);
    }

    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
        return Hit(closest, best_idx, 0.0, 0.0);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var stack_t: array<f32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    // Watchdog: a correct traversal visits each inner node at most once, so more than
    // NODE_COUNT iterations can only mean corrupt data (e.g. an out-of-range read) or a
    // miscompile. Bail out instead of spinning until the OS resets the GPU (TDR).
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = bvh_nodes[cur];
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);

        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            test_sphere_leaf(node.left_child, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            test_sphere_leaf(node.right_child, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            hit_r = false;
        }

        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                // STACK_SIZE >= the BVH's inner-node depth (set from Rust), so this
                // guard never drops a node in practice; it only prevents OOB indexing.
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.right_child;
                    stack_t[sp] = t_r;
                    sp = sp + 1u;
                }
                cur = node.left_child;
            } else {
                // STACK_SIZE >= the BVH's inner-node depth (set from Rust), so this
                // guard never drops a node in practice; it only prevents OOB indexing.
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.left_child;
                    stack_t[sp] = t_l;
                    sp = sp + 1u;
                }
                cur = node.right_child;
            }
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            var found = false;
            while (sp > 0u) {
                sp = sp - 1u;
                if (stack_t[sp] <= closest) {
                    cur = stack_node[sp];
                    found = true;
                    break;
                }
            }
            if (!found) {
                break;
            }
        }
    }

    return Hit(closest, best_idx, 0.0, 0.0);
}

fn hit_scene_mixed(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_prim = EMPTY_NODE;
    var best_b0 = 0.0;
    var best_b1 = 0.0;

    if (params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_prim, 0.0, 0.0);
    }

    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_leaf(
            params.bvh_root,
            origin, unit_dir, wr, true, t_min, ignore_idx,
            &closest, &best_prim, &best_b0, &best_b1
        );
        return Hit(closest, best_prim, best_b0, best_b1);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var stack_t: array<f32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    // Watchdog: a correct traversal visits each inner node at most once, so more than
    // NODE_COUNT iterations can only mean corrupt data (e.g. an out-of-range read) or a
    // miscompile. Bail out instead of spinning until the OS resets the GPU (TDR).
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = bvh_nodes[cur];
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);

        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            test_leaf(
                node.left_child,
                origin, unit_dir, wr, true, t_min, ignore_idx,
                &closest, &best_prim, &best_b0, &best_b1
            );
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            test_leaf(
                node.right_child,
                origin, unit_dir, wr, true, t_min, ignore_idx,
                &closest, &best_prim, &best_b0, &best_b1
            );
            hit_r = false;
        }

        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                // STACK_SIZE >= the BVH's inner-node depth (set from Rust), so this
                // guard never drops a node in practice; it only prevents OOB indexing.
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.right_child;
                    stack_t[sp] = t_r;
                    sp = sp + 1u;
                }
                cur = node.left_child;
            } else {
                // STACK_SIZE >= the BVH's inner-node depth (set from Rust), so this
                // guard never drops a node in practice; it only prevents OOB indexing.
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.left_child;
                    stack_t[sp] = t_l;
                    sp = sp + 1u;
                }
                cur = node.right_child;
            }
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            var found = false;
            while (sp > 0u) {
                sp = sp - 1u;
                if (stack_t[sp] <= closest) {
                    cur = stack_node[sp];
                    found = true;
                    break;
                }
            }
            if (!found) {
                break;
            }
        }
    }

    return Hit(closest, best_prim, best_b0, best_b1);
}

// --- Alternative BVH traversals (TRAVERSAL_MODE, injected from Rust) ---
// 0 = stack traversal with a (node, t) stack and a nested pop loop (default, fastest).
// 1 = "flat": one u32 stack array, one loop, no nested loop (same shape as the shadow-ray
//     traversals).
// 2 = "threaded": stackless skip-pointer BVH. Entries are a depth-first list where each
//     entry stores its box, a leaf reference (0 for inner) and a "miss" index (the entry
//     after its subtree). No arrays, one loop, and the index only ever increases, so the
//     loop terminates by construction. Chrome's D3D12 backend hung on AMD RDNA4 in the
//     stack traversal (diagnostics: only steps that traverse the BVH hang) while
//     Firefox/D3D12 and Chrome/Vulkan ran it fine.

struct ThreadEntry {
    bmin: vec3<f32>,
    leaf: u32,
    bmax: vec3<f32>,
    miss: u32,
};

// Two 32-byte entries are packed per 64-byte BvhNode, appended after the regular nodes.
fn threaded_entry(i: u32) -> ThreadEntry {
    let n = bvh_nodes[THREADED_BASE + (i >> 1u)];
    if ((i & 1u) == 0u) {
        return ThreadEntry(n.left_min, n.left_child, n.left_max, n.right_child);
    }
    return ThreadEntry(n.right_min, n._pad0, n.right_max, n._pad1);
}

fn hit_spheres_threaded(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_idx = EMPTY_NODE;
    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_idx, 0.0, 0.0);
    }
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
        return Hit(closest, best_idx, 0.0, 0.0);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var i: u32 = 0u;
    loop {
        if (i >= THREADED_COUNT) {
            break;
        }
        let e = threaded_entry(i);
        var next = e.miss;
        if (hit_aabb(e.bmin, e.bmax, origin, inv_dir, t_min, closest) <= closest) {
            if (e.leaf != 0u) {
                test_sphere_leaf(e.leaf, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            } else {
                next = i + 1u;
            }
        }
        i = max(next, i + 1u); // strictly increasing: guaranteed termination
    }
    return Hit(closest, best_idx, 0.0, 0.0);
}

fn hit_mixed_threaded(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_prim = EMPTY_NODE;
    var best_b0 = 0.0;
    var best_b1 = 0.0;
    if (params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_prim, 0.0, 0.0);
    }
    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_leaf(params.bvh_root, origin, unit_dir, wr, true, t_min, ignore_idx,
                  &closest, &best_prim, &best_b0, &best_b1);
        return Hit(closest, best_prim, best_b0, best_b1);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var i: u32 = 0u;
    loop {
        if (i >= THREADED_COUNT) {
            break;
        }
        let e = threaded_entry(i);
        var next = e.miss;
        if (hit_aabb(e.bmin, e.bmax, origin, inv_dir, t_min, closest) <= closest) {
            if (e.leaf != 0u) {
                test_leaf(e.leaf, origin, unit_dir, wr, true, t_min, ignore_idx,
                          &closest, &best_prim, &best_b0, &best_b1);
            } else {
                next = i + 1u;
            }
        }
        i = max(next, i + 1u);
    }
    return Hit(closest, best_prim, best_b0, best_b1);
}

fn occluded_threaded(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore1: u32, ignore2: u32) -> bool {
    if (params.bvh_root == EMPTY_NODE || (!HAS_TRIS && params.sphere_count == 0u)) {
        return false;
    }
    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        if (HAS_TRIS) {
            return occluded_leaf(params.bvh_root, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2);
        }
        return occluded_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, t_max, ignore1, ignore2);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var i: u32 = 0u;
    loop {
        if (i >= THREADED_COUNT) {
            break;
        }
        let e = threaded_entry(i);
        var next = e.miss;
        if (hit_aabb(e.bmin, e.bmax, origin, inv_dir, t_min, t_max) <= t_max) {
            if (e.leaf != 0u) {
                var blocked = false;
                if (HAS_TRIS) {
                    blocked = occluded_leaf(e.leaf, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2);
                } else {
                    blocked = occluded_sphere_leaf(e.leaf, origin, unit_dir, t_min, t_max, ignore1, ignore2);
                }
                if (blocked) {
                    return true;
                }
            } else {
                next = i + 1u;
            }
        }
        i = max(next, i + 1u);
    }
    return false;
}

// Flat-loop stack traversal (TRAVERSAL_MODE 1): one u32 stack, one loop, no nested loop.
fn hit_spheres_flat(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_idx = EMPTY_NODE;
    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_idx, 0.0, 0.0);
    }
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
        return Hit(closest, best_idx, 0.0, 0.0);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = bvh_nodes[cur];
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);
        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;
        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            test_sphere_leaf(node.left_child, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            test_sphere_leaf(node.right_child, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            hit_r = false;
        }
        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);
        if (hit_l && hit_r) {
            let near_left = t_l <= t_r;
            if (sp < STACK_SIZE) {
                stack_node[sp] = select(node.left_child, node.right_child, near_left);
                sp = sp + 1u;
            }
            cur = select(node.right_child, node.left_child, near_left);
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            cur = stack_node[sp];
        }
    }
    return Hit(closest, best_idx, 0.0, 0.0);
}

fn hit_mixed_flat(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_prim = EMPTY_NODE;
    var best_b0 = 0.0;
    var best_b1 = 0.0;
    if (params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_prim, 0.0, 0.0);
    }
    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_leaf(params.bvh_root, origin, unit_dir, wr, true, t_min, ignore_idx,
                  &closest, &best_prim, &best_b0, &best_b1);
        return Hit(closest, best_prim, best_b0, best_b1);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = bvh_nodes[cur];
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);
        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;
        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            test_leaf(node.left_child, origin, unit_dir, wr, true, t_min, ignore_idx,
                      &closest, &best_prim, &best_b0, &best_b1);
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            test_leaf(node.right_child, origin, unit_dir, wr, true, t_min, ignore_idx,
                      &closest, &best_prim, &best_b0, &best_b1);
            hit_r = false;
        }
        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);
        if (hit_l && hit_r) {
            let near_left = t_l <= t_r;
            if (sp < STACK_SIZE) {
                stack_node[sp] = select(node.left_child, node.right_child, near_left);
                sp = sp + 1u;
            }
            cur = select(node.right_child, node.left_child, near_left);
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            cur = stack_node[sp];
        }
    }
    return Hit(closest, best_prim, best_b0, best_b1);
}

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

fn hit_scene(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    if (debug_brute_force()) {
        return hit_spheres_brute(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    if (TRAVERSAL_MODE == 2u) {
        if (!HAS_TRIS) {
            return hit_spheres_threaded(origin, unit_dir, t_min, t_max, ignore_idx);
        }
        return hit_mixed_threaded(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    if (TRAVERSAL_MODE == 1u) {
        if (!HAS_TRIS) {
            return hit_spheres_flat(origin, unit_dir, t_min, t_max, ignore_idx);
        }
        return hit_mixed_flat(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    if (!HAS_TRIS) {
        return hit_scene_spheres(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    return hit_scene_mixed(origin, unit_dir, t_min, t_max, ignore_idx);
}

fn occluded_leaf(
    leaf_ref: u32,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    wr: WoopRay,
    has_tris: bool,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if ((leaf_ref & MIXED_LEAF_BIT) == 0u) {
        let count = ((leaf_ref >> 26u) & 7u) + 1u;
        let base = leaf_ref & 0x03ffffffu;
        if (!has_tris || (leaf_ref & LEAF_TRI_BIT) == 0u) {
            for (var si: u32 = base; si < base + count; si = si + 1u) {
                if (si == ignore1 || si == ignore2) { continue; }
                if (hit_sphere(spheres[si].center_radius, origin, unit_dir, t_min, t_max) > 0.0) {
                    return true;
                }
            }
        } else {
            for (var ti: u32 = base; ti < base + count; ti = ti + 1u) {
                let k = ti | PRIM_TRI_BIT;
                if (k == ignore1 || k == ignore2) { continue; }
                if (hit_triangle_woop_any(tri_geom[ti], origin, wr, t_min, t_max)) {
                    return true;
                }
            }
        }
        return false;
    }

    let leaf_idx = leaf_ref & 0x3fffffffu;
    let start = bvh_indices[leaf_idx * 2u] + params.prim_order_offset;
    let count = bvh_indices[leaf_idx * 2u + 1u];
    let end = start + count;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let k = bvh_indices[i];
        let prim_id = k & (~PRIM_ALPHA_BIT);
        if (prim_id == ignore1 || prim_id == ignore2) { continue; }
        if (!has_tris || (k & PRIM_TRI_BIT) == 0u) {
            if (hit_sphere(spheres[k].center_radius, origin, unit_dir, t_min, t_max) > 0.0) {
                return true;
            }
        } else {
            let ti = k & PRIM_INDEX_MASK;
            if (HAS_ALPHA && (k & PRIM_ALPHA_BIT) != 0u) {
                let res = hit_triangle_woop(tri_geom[ti], origin, wr, t_min, t_max);
                if (res.x > 0.0 && alpha_pass(ti, res.y, res.z)) {
                    return true;
                }
            } else if (hit_triangle_woop_any(tri_geom[ti], origin, wr, t_min, t_max)) {
                return true;
            }
        }
    }
    return false;
}

fn occluded_sphere_leaf(
    leaf_ref: u32,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if ((leaf_ref & MIXED_LEAF_BIT) == 0u) {
        let count = ((leaf_ref >> 26u) & 7u) + 1u;
        let base = leaf_ref & 0x03ffffffu;
        for (var i: u32 = base; i < base + count; i = i + 1u) {
            if (i == ignore1 || i == ignore2) { continue; }
            if (hit_sphere(spheres[i].center_radius, origin, unit_dir, t_min, t_max) > 0.0) {
                return true;
            }
        }
        return false;
    }
    let leaf_idx = leaf_ref & 0x3fffffffu;
    let start = bvh_indices[leaf_idx * 2u] + params.prim_order_offset;
    let count = bvh_indices[leaf_idx * 2u + 1u];
    let end = start + count;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let k = bvh_indices[i];
        if (k == ignore1 || k == ignore2) { continue; }
        if (hit_sphere(spheres[k].center_radius, origin, unit_dir, t_min, t_max) > 0.0) {
            return true;
        }
    }
    return false;
}

fn occluded_spheres(
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return false;
    }
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        return occluded_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, t_max, ignore1, ignore2);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    // Watchdog: a correct traversal visits each inner node at most once, so more than
    // NODE_COUNT iterations can only mean corrupt data (e.g. an out-of-range read) or a
    // miscompile. Bail out instead of spinning until the OS resets the GPU (TDR).
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = bvh_nodes[cur];
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, t_max);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, t_max);

        var hit_l = t_l <= t_max;
        var hit_r = t_r <= t_max;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            if (occluded_sphere_leaf(node.left_child, origin, unit_dir, t_min, t_max, ignore1, ignore2)) {
                return true;
            }
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            if (occluded_sphere_leaf(node.right_child, origin, unit_dir, t_min, t_max, ignore1, ignore2)) {
                return true;
            }
            hit_r = false;
        }

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.right_child;
                    sp = sp + 1u;
                }
                cur = node.left_child;
            } else {
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.left_child;
                    sp = sp + 1u;
                }
                cur = node.right_child;
            }
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            cur = stack_node[sp];
        }
    }
    return false;
}

fn occluded_mixed(
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if (params.bvh_root == EMPTY_NODE) {
        return false;
    }
    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        return occluded_leaf(params.bvh_root, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    // Watchdog: a correct traversal visits each inner node at most once, so more than
    // NODE_COUNT iterations can only mean corrupt data (e.g. an out-of-range read) or a
    // miscompile. Bail out instead of spinning until the OS resets the GPU (TDR).
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = bvh_nodes[cur];
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, t_max);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, t_max);

        var hit_l = t_l <= t_max;
        var hit_r = t_r <= t_max;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            if (occluded_leaf(node.left_child, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2)) {
                return true;
            }
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            if (occluded_leaf(node.right_child, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2)) {
                return true;
            }
            hit_r = false;
        }

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.right_child;
                    sp = sp + 1u;
                }
                cur = node.left_child;
            } else {
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.left_child;
                    sp = sp + 1u;
                }
                cur = node.right_child;
            }
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            cur = stack_node[sp];
        }
    }
    return false;
}

fn occluded_scene(
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if (debug_brute_force()) {
        let ignore = select(ignore1, EMPTY_NODE, ignore1 == ignore2);
        let h = hit_spheres_brute(origin, unit_dir, t_min, t_max, ignore);
        return h.prim_ref != EMPTY_NODE && h.prim_ref != ignore2 && h.t < t_max;
    }
    if (TRAVERSAL_MODE == 2u) {
        return occluded_threaded(origin, unit_dir, t_min, t_max, ignore1, ignore2);
    }
    if (!HAS_TRIS) {
        return occluded_spheres(origin, unit_dir, t_min, t_max, ignore1, ignore2);
    }
    return occluded_mixed(origin, unit_dir, t_min, t_max, ignore1, ignore2);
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
};

fn bsdf_is_delta(sp: SurfaceMat) -> bool {
    if (sp.mat_type == MAT_METAL) {
        return sp.albedo_param.w < DELTA_ROUGHNESS;
    }
    if (sp.mat_type == MAT_DIELECTRIC) {
        return sp.param2 < DELTA_ROUGHNESS;
    }
    return false;
}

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
        let u1 = rand_f32(rng);
        let u2 = rand_f32(rng);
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
        let h = sample_ggx_vndf(wo_l, alpha, rand_f32(rng), rand_f32(rng));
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
            if (rand_f32(rng) < f_r) {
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
        let h = sample_ggx_vndf(wo_l, alpha, rand_f32(rng), rand_f32(rng));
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

    let u1 = rand_f32(rng);
    let u2 = rand_f32(rng);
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
    let r1 = rand_f32(rng);
    let r2 = rand_f32(rng);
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
    let u1 = clamp(rand_f32(rng), 0.0, 0.9999999);
    let u2 = clamp(rand_f32(rng), 0.0, 0.9999999);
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

fn trace_path(
    init_origin: vec3<f32>,
    init_dir: vec3<f32>,
    rng: ptr<function, u32>,
    ray_count: ptr<function, u32>,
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

    var aov_albedo = vec3<f32>(0.0);
    var aov_normal = vec3<f32>(0.0);
    var aov_depth: f32 = 0.0;
    var aov_mesh_id: f32 = 0.0;
    var aov_recorded = false;
    var aov_hit_delta = false;
    var aov_throughput = vec3<f32>(1.0);
    var aov_dist: f32 = 0.0;

    if (DEBUG_STAGE == 1u) {
        return TraceResult(background(cur_dir), vec3<f32>(0.5), vec3<f32>(0.0, 1.0, 0.0), 1.0, 0.0);
    }

    for (var bounce: u32 = 0u; bounce < params.max_depth; bounce = bounce + 1u) {
        *ray_count = *ray_count + 1u;
        let hit = hit_scene(cur_origin, cur_dir, cur_t_min, 1e20, ignore_idx);
        if (DEBUG_STAGE == 2u || DEBUG_STAGE == 3u) {
            let shade = select(vec3<f32>(0.1), vec3<f32>(1.0 / (1.0 + 0.1 * hit.t)), hit.prim_ref != EMPTY_NODE);
            return TraceResult(shade, vec3<f32>(0.5), vec3<f32>(0.0, 1.0, 0.0), 1.0, 0.0);
        }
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
            radiance = radiance + throughput * bg * w;
            break;
        }

        aov_dist = aov_dist + hit.t;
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
            sp = SurfaceMat(gsp.albedo_param, gsp.mat_type, gsp.param2);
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

            let mat_id = bitcast<u32>(ta.uv12_mat.w);
            let minfo = read_material(mat_id);
            var alb_param = minfo.albedo_param;
            if (minfo.tex_id != NO_TEX) {
                let uv0 = vec2<f32>(ta.n0_u0.w, ta.n1_v0.w);
                let uv1 = vec2<f32>(ta.n2_u1.w, ta.uv12_mat.x);
                let uv2 = vec2<f32>(ta.uv12_mat.y, ta.uv12_mat.z);
                let uv = uv0 * b0 + uv1 * b1 + uv2 * b2;
                let tc = sample_tex_atlas(minfo.tex_id, uv).xyz;
                alb_param = vec4<f32>(alb_param.xyz * tc, alb_param.w);
            }
            sp = SurfaceMat(alb_param, minfo.mat_type, minfo.param2);
            p_sel = minfo.param2;
            hit_mesh_id = -f32(mat_id + 1u);
        }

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
            radiance = radiance + throughput * sp.albedo_param.xyz * w;
            break;
        }

        let onb = build_onb(normal);
        let wo = -cur_dir;
        let is_delta = bsdf_is_delta(sp);
        if (!aov_recorded && is_delta) {
            aov_hit_delta = true;
        }

        if (!aov_recorded && !is_delta) {
            aov_albedo = aov_throughput * sp.albedo_param.xyz;
            aov_normal = normal;
            aov_depth = aov_dist;
            aov_mesh_id = select(hit_mesh_id, 0.5, aov_hit_delta);
            aov_recorded = true;
        }

        // Next-event estimation for non-delta BSDFs
        if (params.integrator != INT_NAIVE && !is_delta) {
            if (params.light_count > 0u) {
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
                                radiance = radiance + throughput * f * le * (cos_i * w / p_light);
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
                                radiance = radiance + throughput * f * es.radiance * (cos_i * w / es.pdf);
                            }
                        }
                    }
                }
            }
        }

        if (bounce + 1u == params.max_depth) {
            break;
        }

        let bs = bsdf_sample(sp, onb, front_face, wo, rng);
        if (bs.pdf <= 0.0) {
            break;
        }
        if ((dot(bs.wi, ng) > 0.0) != (dot(bs.wi, normal) > 0.0)) {
            break;
        }
        let cos_i = abs(dot(bs.wi, normal));
        let bsdf_weight = bs.f * (cos_i / bs.pdf);
        if (!aov_recorded && sp.mat_type == MAT_METAL) {
            aov_throughput = aov_throughput * bsdf_weight;
        }
        throughput = throughput * bsdf_weight;
        if (throughput.x <= 0.0 && throughput.y <= 0.0 && throughput.z <= 0.0) {
            break;
        }

        if (bounce >= 3u) {
            let p = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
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

    if (px < params.width && py < params.height) {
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
            var rng = pcg_hash(pixel_idx ^ pcg_hash(sample_idx + 1u));
            let _warm = pcg_next(&rng);

            let u = (f32(px) + rand_f32(&rng)) / denom_w;
            let v = (f32(params.height - 1u - py) + rand_f32(&rng)) / denom_h;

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
                tr = trace_path(ray_origin, ray_dir, &rng, &local_rays);
            } else {
                local_rays = local_rays + 1u;
            }
            let y = luma(tr.radiance);
            let old_mean = select(0.0, luma(color_sum) / f32(sample_idx), sample_idx > 0u);
            color_sum = color_sum + tr.radiance;
            let new_mean = luma(color_sum) / f32(sample_idx + 1u);
            luma_m2 = luma_m2 + (y - old_mean) * (y - new_mean);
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
