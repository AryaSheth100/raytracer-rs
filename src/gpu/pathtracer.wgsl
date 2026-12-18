// WGSL compute path tracer with binary BVH traversal, progressive accumulation,
// PCG per-pixel/per-sample RNG, and 64-bit emulated atomic ray counting.

const LEAF_BIT: u32 = 0x80000000u;
const EMPTY_NODE: u32 = 0xffffffffu;

const MAT_LAMBERTIAN: u32 = 0u;
const MAT_METAL: u32 = 1u;
const MAT_DIELECTRIC: u32 = 2u;
const MAT_EMISSIVE: u32 = 3u;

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
    sphere_count: u32,
};

struct Sphere {
    center_radius: vec4<f32>,
    albedo_param: vec4<f32>,
    mat_type: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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

struct BvhLeaf {
    start: u32,
    count: u32,
};

struct Stats {
    rays_lo: atomic<u32>,
    rays_hi: atomic<u32>,
};

@group(0) @binding(0) var<uniform> params: Uniforms;
@group(0) @binding(1) var<storage, read> spheres: array<Sphere>;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvh_leaves: array<BvhLeaf>;
@group(0) @binding(4) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> stats: Stats;

var<workgroup> wg_rays: atomic<u32>;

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

fn rand_unit_vector(state: ptr<function, u32>) -> vec3<f32> {
    let z = 1.0 - 2.0 * rand_f32(state);
    let r = sqrt(max(0.0, 1.0 - z * z));
    let phi = TWO_PI * rand_f32(state);
    return vec3<f32>(r * cos(phi), r * sin(phi), z);
}

fn rand_in_unit_sphere(state: ptr<function, u32>) -> vec3<f32> {
    let r = pow(max(rand_f32(state), 1e-7), 1.0 / 3.0);
    return rand_unit_vector(state) * r;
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
    // Ray Tracing Gems Ch. 7: compute the discriminant from the perpendicular
    // offset `oc - half_b * unit_dir` so distant small spheres don't lose
    // mantissa bits to `half_b^2 - c`, and use Citardauq's formula for roots.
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

struct Hit {
    t: f32,
    sphere_idx: u32,
};

fn hit_scene(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_idx = EMPTY_NODE;

    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_idx);
    }

    if ((params.bvh_root & LEAF_BIT) != 0u) {
        let leaf = bvh_leaves[params.bvh_root & (~LEAF_BIT)];
        let end = leaf.start + leaf.count;
        for (var i: u32 = leaf.start; i < end; i = i + 1u) {
            if (i == ignore_idx) { continue; }
            let t = hit_sphere(spheres[i].center_radius, origin, unit_dir, t_min, closest);
            if (t > 0.0) {
                closest = t;
                best_idx = i;
            }
        }
        return Hit(closest, best_idx);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, 64>;
    var stack_t: array<f32, 64>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    loop {
        let node = bvh_nodes[cur];
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);

        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            let leaf = bvh_leaves[node.left_child & (~LEAF_BIT)];
            let end = leaf.start + leaf.count;
            for (var i: u32 = leaf.start; i < end; i = i + 1u) {
                if (i == ignore_idx) { continue; }
                let t = hit_sphere(spheres[i].center_radius, origin, unit_dir, t_min, closest);
                if (t > 0.0) {
                    closest = t;
                    best_idx = i;
                }
            }
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            let leaf = bvh_leaves[node.right_child & (~LEAF_BIT)];
            let end = leaf.start + leaf.count;
            for (var i: u32 = leaf.start; i < end; i = i + 1u) {
                if (i == ignore_idx) { continue; }
                let t = hit_sphere(spheres[i].center_radius, origin, unit_dir, t_min, closest);
                if (t > 0.0) {
                    closest = t;
                    best_idx = i;
                }
            }
            hit_r = false;
        }

        // Re-prune remaining inner children if a leaf hit shrunk `closest`.
        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                stack_node[sp] = node.right_child;
                stack_t[sp] = t_r;
                sp = sp + 1u;
                cur = node.left_child;
            } else {
                stack_node[sp] = node.left_child;
                stack_t[sp] = t_l;
                sp = sp + 1u;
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

    return Hit(closest, best_idx);
}

fn schlick(cosine: f32, ratio: f32) -> f32 {
    var r0 = (1.0 - ratio) / (1.0 + ratio);
    r0 = r0 * r0;
    let x = 1.0 - cosine;
    let x2 = x * x;
    return r0 + (1.0 - r0) * x2 * x2 * x;
}

fn refract_vec(uv: vec3<f32>, n: vec3<f32>, ratio: f32) -> vec3<f32> {
    let cos_theta = min(dot(-uv, n), 1.0);
    let perp = (uv + n * cos_theta) * ratio;
    let parallel = -sqrt(abs(1.0 - dot(perp, perp))) * n;
    return perp + parallel;
}

fn trace_path(
    init_origin: vec3<f32>,
    init_dir: vec3<f32>,
    rng: ptr<function, u32>,
    ray_count: ptr<function, u32>,
) -> vec3<f32> {
    var cur_origin = init_origin;
    var cur_dir = normalize(init_dir);
    var throughput = vec3<f32>(1.0, 1.0, 1.0);
    var ignore_idx = EMPTY_NODE;

    for (var bounce: u32 = 0u; bounce < params.max_depth; bounce = bounce + 1u) {
        *ray_count = *ray_count + 1u;
        let hit = hit_scene(cur_origin, cur_dir, 0.001, 1e20, ignore_idx);
        if (hit.sphere_idx == EMPTY_NODE) {
            if (params.sky == 0u) {
                return vec3<f32>(0.0, 0.0, 0.0);
            }
            let t = 0.5 * (cur_dir.y + 1.0);
            let sky_color = mix(vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(0.5, 0.7, 1.0), t);
            return throughput * sky_color;
        }

        let sp = spheres[hit.sphere_idx];
        let point = cur_origin + cur_dir * hit.t;
        let outward = (point - sp.center_radius.xyz) / sp.center_radius.w;
        let front_face = dot(cur_dir, outward) < 0.0;
        let normal = select(-outward, outward, front_face);

        if (sp.mat_type == MAT_LAMBERTIAN) {
            var scatter_dir = normal + rand_unit_vector(rng);
            if (all(abs(scatter_dir) < vec3<f32>(1e-6))) {
                scatter_dir = normal;
            }
            throughput = throughput * sp.albedo_param.xyz;
            cur_origin = point;
            cur_dir = normalize(scatter_dir);
            ignore_idx = hit.sphere_idx;
        } else if (sp.mat_type == MAT_METAL) {
            let fuzz = sp.albedo_param.w;
            let scatter_dir = reflect(cur_dir, normal) + rand_in_unit_sphere(rng) * fuzz;
            if (dot(scatter_dir, normal) > 0.0) {
                throughput = throughput * sp.albedo_param.xyz;
                cur_origin = point;
                cur_dir = normalize(scatter_dir);
                ignore_idx = hit.sphere_idx;
            } else {
                return vec3<f32>(0.0, 0.0, 0.0);
            }
        } else if (sp.mat_type == MAT_DIELECTRIC) {
            let ior = sp.albedo_param.w;
            let ratio = select(ior, 1.0 / ior, front_face);
            let cos_theta = min(dot(-cur_dir, normal), 1.0);
            let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
            let cannot_refract = ratio * sin_theta > 1.0;
            var next_dir: vec3<f32>;
            if (cannot_refract || schlick(cos_theta, ratio) > rand_f32(rng)) {
                next_dir = reflect(cur_dir, normal);
                ignore_idx = select(EMPTY_NODE, hit.sphere_idx, front_face);
            } else {
                next_dir = refract_vec(cur_dir, normal, ratio);
                ignore_idx = select(hit.sphere_idx, EMPTY_NODE, front_face);
            }
            cur_origin = point;
            cur_dir = normalize(next_dir);
        } else {
            // MAT_EMISSIVE
            return throughput * sp.albedo_param.xyz;
        }
    }

    return vec3<f32>(0.0, 0.0, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    if (local_idx == 0u) {
        atomicStore(&wg_rays, 0u);
    }
    workgroupBarrier();

    var local_rays: u32 = 0u;
    let px = gid.x;
    let py = gid.y;

    if (px < params.width && py < params.height) {
        let pixel_idx = py * params.width + px;
        let denom_w = f32(max(params.width, 2u) - 1u);
        let denom_h = f32(max(params.height, 2u) - 1u);
        var color_sum = vec3<f32>(0.0, 0.0, 0.0);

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

            color_sum = color_sum + trace_path(ray_origin, ray_dir, &rng, &local_rays);
        }

        accum[pixel_idx] = accum[pixel_idx] + vec4<f32>(color_sum, 0.0);
    }

    atomicAdd(&wg_rays, local_rays);
    workgroupBarrier();

    if (local_idx == 0u) {
        let total_wg = atomicLoad(&wg_rays);
        if (total_wg > 0u) {
            let old = atomicAdd(&stats.rays_lo, total_wg);
            if (old > 0xffffffffu - total_wg) {
                atomicAdd(&stats.rays_hi, 1u);
            }
        }
    }
}
