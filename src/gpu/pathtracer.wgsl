// WGSL compute path tracer with binary BVH traversal, GGX VNDF microfacet BSDFs,
// NEE + MIS (power heuristic), HDR environment-map CDF importance sampling,
// unbiased Russian roulette, progressive accumulation, PCG RNG, and 64-bit ray counting.

const LEAF_BIT: u32 = 0x80000000u;
const EMPTY_NODE: u32 = 0xffffffffu;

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
    sphere_count: u32,
    integrator: u32,
    light_count: u32,
    has_env: u32,
    env_width: u32,
    env_height: u32,
    env_intensity: f32,
    _pad_u0: u32,
    _pad_u1: u32,
};

struct Sphere {
    center_radius: vec4<f32>,
    albedo_param: vec4<f32>,
    mat_type: u32,
    param2: f32,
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

struct Light {
    sphere_idx: u32,
    select_prob: f32,
    cdf: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Uniforms;
@group(0) @binding(1) var<storage, read> spheres: array<Sphere>;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> bvh_leaves: array<BvhLeaf>;
@group(0) @binding(4) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> stats: Stats;
@group(0) @binding(6) var<storage, read> lights: array<Light>;
@group(0) @binding(7) var<storage, read> env_pixels: array<vec4<f32>>;
// Marginal CDF occupies [0 .. env_height + 1], conditional CDFs follow at [env_height + 1 ..].
@group(0) @binding(8) var<storage, read> env_cdfs: array<f32>;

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

fn bsdf_is_delta(sp: Sphere) -> bool {
    if (sp.mat_type == MAT_METAL) {
        return sp.albedo_param.w < DELTA_ROUGHNESS;
    }
    if (sp.mat_type == MAT_DIELECTRIC) {
        return sp.param2 < DELTA_ROUGHNESS;
    }
    return false;
}

fn bsdf_sample(
    sp: Sphere,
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

fn bsdf_eval(sp: Sphere, onb: Onb, front_face: bool, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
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

fn bsdf_pdf(sp: Sphere, onb: Onb, front_face: bool, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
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

// --- Sphere light cone sampling ---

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

fn sample_light(rng: ptr<function, u32>) -> Light {
    if (params.light_count == 1u) {
        return lights[0];
    }
    let u = rand_f32(rng);
    for (var i: u32 = 0u; i < params.light_count; i = i + 1u) {
        if (u <= lights[i].cdf) {
            return lights[i];
        }
    }
    return lights[params.light_count - 1u];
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

    let ix0 = u32(((x0 % w) + w) % w);
    let ix1 = (ix0 + 1u) % params.env_width;
    let iy0 = u32(clamp(y0, 0, h - 1));
    let iy1 = min(iy0 + 1u, params.env_height - 1u);

    let c00 = env_pixels[iy0 * params.env_width + ix0].xyz;
    let c10 = env_pixels[iy0 * params.env_width + ix1].xyz;
    let c01 = env_pixels[iy1 * params.env_width + ix0].xyz;
    let c11 = env_pixels[iy1 * params.env_width + ix1].xyz;

    let top = mix(c00, c10, tx);
    let bot = mix(c01, c11, tx);
    return mix(top, bot, ty) * params.env_intensity;
}

fn env_pdf(dir: vec3<f32>) -> f32 {
    let uvs = dir_to_uv(dir);
    if (uvs.z < 1e-6) {
        return 0.0;
    }
    let ix = min(u32(uvs.x * f32(params.env_width)), params.env_width - 1u);
    let iy = min(u32(uvs.y * f32(params.env_height)), params.env_height - 1u);
    let p_uv = env_pixels[iy * params.env_width + ix].w;
    return p_uv / (2.0 * PI * PI * uvs.z);
}

fn sample_cdf(offset: u32, len: u32, u: f32) -> vec2<f32> {
    var lo: u32 = 0u;
    var hi: u32 = len - 2u;
    while (lo < hi) {
        let mid = (lo + hi + 1u) >> 1u;
        if (env_cdfs[offset + mid] <= u) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    let c0 = env_cdfs[offset + lo];
    let c1 = env_cdfs[offset + lo + 1u];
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
    let p_uv = env_pixels[iy * params.env_width + ix].w;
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
};

fn trace_path(
    init_origin: vec3<f32>,
    init_dir: vec3<f32>,
    rng: ptr<function, u32>,
    ray_count: ptr<function, u32>,
) -> TraceResult {
    var cur_origin = init_origin;
    var cur_dir = normalize(init_dir);
    var radiance = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);
    var ignore_idx = EMPTY_NODE;
    var prev_bsdf_pdf: f32 = 0.0;
    var prev_specular: bool = true;
    var prev_hit_point = init_origin;

    var aov_albedo = vec3<f32>(0.0);
    var aov_normal = vec3<f32>(0.0);
    var aov_depth: f32 = 0.0;
    var aov_recorded = false;
    var aov_throughput = vec3<f32>(1.0);
    var aov_dist: f32 = 0.0;

    for (var bounce: u32 = 0u; bounce < params.max_depth; bounce = bounce + 1u) {
        *ray_count = *ray_count + 1u;
        let hit = hit_scene(cur_origin, cur_dir, 0.001, 1e20, ignore_idx);
        if (hit.sphere_idx == EMPTY_NODE) {
            let bg = background(cur_dir);
            if (!aov_recorded) {
                aov_albedo = aov_throughput * bg;
                aov_normal = vec3<f32>(0.0);
                aov_depth = 0.0;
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
        let sp = spheres[hit.sphere_idx];
        let point = cur_origin + cur_dir * hit.t;
        let outward = (point - sp.center_radius.xyz) / sp.center_radius.w;
        let front_face = dot(cur_dir, outward) < 0.0;
        let normal = select(-outward, outward, front_face);

        if (sp.mat_type == MAT_EMISSIVE) {
            if (!aov_recorded) {
                aov_albedo = aov_throughput * sp.albedo_param.xyz;
                aov_normal = normal;
                aov_depth = aov_dist;
                aov_recorded = true;
            }
            var w = 1.0;
            if (bounce > 0u && !prev_specular) {
                if (params.integrator == INT_NEE) {
                    w = 0.0;
                } else if (params.integrator == INT_MIS) {
                    let p_sel = sp.param2;
                    if (p_sel > 0.0) {
                        let p_cone = sphere_cone_pdf_on_hit(prev_hit_point, sp.center_radius.xyz, sp.center_radius.w);
                        w = power_heuristic(prev_bsdf_pdf, p_sel * p_cone);
                    }
                }
            }
            radiance = radiance + throughput * sp.albedo_param.xyz * w;
            break;
        }

        let onb = build_onb(normal);
        let wo = -cur_dir;
        let is_delta = bsdf_is_delta(sp);

        if (!aov_recorded && !is_delta) {
            aov_albedo = aov_throughput * sp.albedo_param.xyz;
            aov_normal = normal;
            aov_depth = aov_dist;
            aov_recorded = true;
        }

        // Next-event estimation for non-delta BSDFs
        if (params.integrator != INT_NAIVE && !is_delta) {
            if (params.light_count > 0u) {
                let light = sample_light(rng);
                let lsp = spheres[light.sphere_idx];
                let cone = sample_sphere_cone(point, lsp.center_radius.xyz, lsp.center_radius.w, rng);
                let cone_pdf = cone.w;
                if (cone_pdf > 0.0) {
                    let wi = cone.xyz;
                    let f = bsdf_eval(sp, onb, front_face, wo, wi);
                    let cos_i = abs(dot(wi, normal));
                    if (cos_i > 0.0 && (f.x > 0.0 || f.y > 0.0 || f.z > 0.0)) {
                        *ray_count = *ray_count + 1u;
                        let shadow_outward = front_face == (dot(wi, normal) > 0.0);
                        let shadow_ignore = select(EMPTY_NODE, hit.sphere_idx, shadow_outward);
                        let sh = hit_scene(point, wi, 0.001, 1e20, shadow_ignore);
                        if (sh.sphere_idx == light.sphere_idx) {
                            let p_light = light.select_prob * cone_pdf;
                            var w = 1.0;
                            if (params.integrator == INT_MIS) {
                                w = power_heuristic(p_light, bsdf_pdf(sp, onb, front_face, wo, wi));
                            }
                            radiance = radiance + throughput * f * lsp.albedo_param.xyz * (cos_i * w / p_light);
                        }
                    }
                }
            }

            if (params.has_env != 0u) {
                let es = env_sample(rng);
                if (es.pdf > 0.0) {
                    let wi = es.dir;
                    let f = bsdf_eval(sp, onb, front_face, wo, wi);
                    let cos_i = abs(dot(wi, normal));
                    if (cos_i > 0.0 && (f.x > 0.0 || f.y > 0.0 || f.z > 0.0)) {
                        *ray_count = *ray_count + 1u;
                        let shadow_outward = front_face == (dot(wi, normal) > 0.0);
                        let shadow_ignore = select(EMPTY_NODE, hit.sphere_idx, shadow_outward);
                        let sh = hit_scene(point, wi, 0.001, 1e20, shadow_ignore);
                        if (sh.sphere_idx == EMPTY_NODE) {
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

        if (bounce + 1u == params.max_depth) {
            break;
        }

        let bs = bsdf_sample(sp, onb, front_face, wo, rng);
        if (bs.pdf <= 0.0) {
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

        // Unbiased Russian roulette after 3 bounces
        if (bounce >= 3u) {
            let p = min(max(throughput.x, max(throughput.y, throughput.z)), 0.95);
            if (rand_f32(rng) >= p) {
                break;
            }
            throughput = throughput / p;
        }

        let next_outward = front_face == (dot(bs.wi, normal) > 0.0);
        ignore_idx = select(EMPTY_NODE, hit.sphere_idx, next_outward);
        prev_bsdf_pdf = bs.pdf;
        prev_specular = bs.is_specular;
        prev_hit_point = point;
        cur_origin = point;
        cur_dir = bs.wi;
    }

    return TraceResult(radiance, aov_albedo, aov_normal, aov_depth);
}

fn luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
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

            let tr = trace_path(ray_origin, ray_dir, &rng, &local_rays);
            let y = luma(tr.radiance);
            let old_mean = select(0.0, luma(color_sum) / f32(sample_idx), sample_idx > 0u);
            color_sum = color_sum + tr.radiance;
            let new_mean = luma(color_sum) / f32(sample_idx + 1u);
            luma_m2 = luma_m2 + (y - old_mean) * (y - new_mean);
            albedo_sum = albedo_sum + tr.albedo;
            depth_sum = depth_sum + tr.depth;
            normal_sum = normal_sum + tr.normal;
        }

        accum[acc_base] = vec4<f32>(color_sum, luma_m2);
        accum[acc_base + 1u] = vec4<f32>(albedo_sum, depth_sum);
        accum[acc_base + 2u] = vec4<f32>(normal_sum, 0.0);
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
