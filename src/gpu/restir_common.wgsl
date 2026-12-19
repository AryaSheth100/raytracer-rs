// Shared WGSL types, BSDF, light sampling, octahedral encoding, and target p_hat
// evaluation for ReSTIR DI passes.

const PRIM_TRI_BIT: u32 = 0x80000000u;
const EMPTY_NODE: u32 = 0xffffffffu;

// EMPTY_NODE's bit pattern is a NaN when viewed as f32, and WGSL forbids constant expressions
// that evaluate to NaN (Chrome's Tint rejects them; naga accepts). Bitcast at runtime instead.
fn rs_empty_ref_f32() -> f32 {
    var bits = EMPTY_NODE;
    return bitcast<f32>(bits);
}

const MAT_LAMBERTIAN: u32 = 0u;
const MAT_METAL: u32 = 1u;
const MAT_DIELECTRIC: u32 = 2u;

const DELTA_ROUGHNESS: f32 = 1e-3;
const PI: f32 = 3.14159265358979323846;
const TWO_PI: f32 = 6.28318530717958647692;

struct RestirUniforms {
    curr_origin_lens: vec4<f32>,
    curr_lower_left: vec4<f32>,
    curr_horizontal: vec4<f32>,
    curr_vertical: vec4<f32>,
    curr_u: vec4<f32>,
    curr_v: vec4<f32>,
    prev_origin_lens: vec4<f32>,
    prev_lower_left: vec4<f32>,
    prev_horizontal: vec4<f32>,
    prev_vertical: vec4<f32>,
    prev_u: vec4<f32>,
    prev_v: vec4<f32>,
    width: u32,
    height: u32,
    light_count: u32,
    lights_offset: u32,
    sphere_count: u32,
    tri_count: u32,
    m_cand: u32,
    max_m_factor: u32,
    spatial_k: u32,
    spatial_radius: f32,
    has_tris: u32,
    _pad_u0: u32,
    sample_idx: u32,
    prev_sample_idx: u32,
    temporal_valid: u32,
    _pad_u1: u32,
    row_offset: u32,
    band_rows: u32,
    _pad_u2: u32,
    _pad_u3: u32,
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
    mat_id: u32,
};

struct Reservoir {
    light_idx: u32,
    uv: vec2<f32>,
    w_sum: f32,
    m: u32,
    w: f32,
    _pad0: u32,
    _pad1: u32,
};

struct SurfaceMat {
    albedo_param: vec4<f32>,
    mat_type: u32,
    param2: f32,
};

struct GbufferSurf {
    valid: bool,
    pos: vec3<f32>,
    prim_ref: u32,
    ns: vec3<f32>,
    ng: vec3<f32>,
    depth: f32,
    front_face: bool,
    sp: SurfaceMat,
    is_tri: bool,
};

struct Onb {
    t: vec3<f32>,
    b: vec3<f32>,
    n: vec3<f32>,
};

@group(0) @binding(0) var<uniform> params: RestirUniforms;
@group(0) @binding(1) var<storage, read> spheres: array<Sphere>;
@group(0) @binding(2) var<storage, read> tri_geom: array<TriGeom>;
@group(0) @binding(3) var<storage, read> scene_data: array<vec4<f32>>;

fn luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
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

fn read_material(mat_id: u32) -> MatInfo {
    let base = mat_id * 2u;
    let a = scene_data[base];
    let b = scene_data[base + 1u];
    return MatInfo(a, bitcast<u32>(b.x), bitcast<u32>(b.y), b.z);
}

fn read_light(idx: u32) -> Light {
    let v = scene_data[params.lights_offset + idx];
    return Light(bitcast<u32>(v.x), v.y, v.z, bitcast<u32>(v.w));
}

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

fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    let denom = abs(n.x) + abs(n.y) + abs(n.z);
    if (denom <= 1e-30) {
        return vec2<f32>(0.0);
    }
    var p = n.xy / denom;
    if (n.z < 0.0) {
        let ox = p.x;
        let oy = p.y;
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        p = vec2<f32>((1.0 - abs(oy)) * sx, (1.0 - abs(ox)) * sy);
    }
    return p;
}

fn oct_decode(p: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let ox = n.x;
        let oy = n.y;
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        n.x = (1.0 - abs(oy)) * sx;
        n.y = (1.0 - abs(ox)) * sy;
    }
    return normalize(n);
}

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

fn ggx_g2(wo: vec3<f32>, wi: vec3<f32>, alpha: f32) -> f32 {
    if (abs(wo.z) < 1e-6 || abs(wi.z) < 1e-6) {
        return 0.0;
    }
    return 1.0 / (1.0 + ggx_lambda(wo, alpha) + ggx_lambda(wi, alpha));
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

fn hit_sphere(center_radius: vec4<f32>, origin: vec3<f32>, unit_dir: vec3<f32>) -> f32 {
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
    if (t_near > 0.0) {
        return t_near;
    }
    if (t_far > 0.0) {
        return t_far;
    }
    return -1.0;
}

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

fn sample_light(rng: ptr<function, u32>) -> u32 {
    if (params.light_count == 1u) {
        return 0u;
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
    return lo;
}

fn primary_ray_dir(
    px: u32,
    py: u32,
    sample_idx: u32,
    origin_lens: vec4<f32>,
    lower_left: vec4<f32>,
    horizontal: vec4<f32>,
    vertical: vec4<f32>,
    cam_u: vec4<f32>,
    cam_v: vec4<f32>,
) -> vec3<f32> {
    let pixel_idx = py * params.width + px;
    var rng = pcg_hash(pixel_idx ^ pcg_hash(sample_idx + 1u));
    let _warm = pcg_next(&rng);
    let u = (f32(px) + rand_f32(&rng)) / f32(params.width);
    let v = (f32(params.height - 1u - py) + rand_f32(&rng)) / f32(params.height);
    let rd = rand_unit_disk(&rng) * origin_lens.w;
    let offset = cam_u.xyz * rd.x + cam_v.xyz * rd.y;
    let ray_origin = origin_lens.xyz + offset;
    return normalize(
        lower_left.xyz + horizontal.xyz * u + vertical.xyz * v - ray_origin
    );
}

fn unpack_gbuffer(v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>) -> GbufferSurf {
    var s: GbufferSurf;
    s.pos = v0.xyz;
    s.prim_ref = bitcast<u32>(v0.w);
    s.ns = v1.xyz;
    s.depth = v1.w;
    s.valid = (s.depth > 0.0) && (s.prim_ref != EMPTY_NODE);
    if (!s.valid) {
        return s;
    }
    let flags = bitcast<u32>(v2.w);
    let mat_type = flags & 3u;
    s.front_face = (flags & 4u) != 0u;
    s.is_tri = (params.has_tris != 0u) && ((s.prim_ref & PRIM_TRI_BIT) != 0u);
    if (!s.is_tri) {
        s.ng = s.ns;
    } else {
        let ti = s.prim_ref & (~PRIM_TRI_BIT);
        let tg = tri_geom[ti];
        let ng_raw = cross(tri_p1(tg) - tri_p0(tg), tri_p2(tg) - tri_p0(tg));
        let l2 = dot(ng_raw, ng_raw);
        let ng_u = select(vec3<f32>(0.0, 1.0, 0.0), ng_raw * inverseSqrt(l2), l2 > 1e-24);
        s.ng = select(-ng_u, ng_u, s.front_face);
    }
    if (mat_type == MAT_LAMBERTIAN) {
        s.sp = SurfaceMat(vec4<f32>(v2.xyz, 0.0), MAT_LAMBERTIAN, 0.0);
    } else if (mat_type == MAT_METAL) {
        let r = bitcast<f32>(flags & 0xfffffff8u);
        s.sp = SurfaceMat(vec4<f32>(v2.xyz, r), MAT_METAL, 0.0);
    } else {
        s.sp = SurfaceMat(vec4<f32>(1.0, 1.0, 1.0, v2.x), MAT_DIELECTRIC, v2.y);
    }
    return s;
}

fn unpack_reservoir(r0: vec4<f32>, r1: vec4<f32>) -> Reservoir {
    return Reservoir(
        bitcast<u32>(r0.x),
        r0.yz,
        r0.w,
        bitcast<u32>(r1.x),
        r1.y,
        bitcast<u32>(r1.z),
        bitcast<u32>(r1.w),
    );
}

struct LightEval {
    contrib: vec3<f32>,
    p_hat: f32,
    light_pos: vec3<f32>,
    light_prim_ref: u32,
};

fn eval_light_sample(surf: GbufferSurf, wo: vec3<f32>, light_idx: u32, uv: vec2<f32>) -> LightEval {
    var out = LightEval(vec3<f32>(0.0), 0.0, vec3<f32>(0.0), EMPTY_NODE);
    if (!surf.valid || light_idx >= params.light_count) {
        return out;
    }
    let light = read_light(light_idx);
    let is_tri_light = (params.has_tris != 0u) && ((light.prim_ref & PRIM_TRI_BIT) != 0u);

    var light_pos: vec3<f32>;
    var n_light: vec3<f32>;
    var le: vec3<f32>;

    if (!is_tri_light) {
        let lsp = spheres[light.prim_ref];
        n_light = oct_decode(uv);
        light_pos = lsp.center_radius.xyz + lsp.center_radius.w * n_light;
        le = lsp.albedo_param.xyz;
    } else {
        let lti = light.prim_ref & (~PRIM_TRI_BIT);
        let tg = tri_geom[lti];
        let p0 = tri_p0(tg);
        let p1 = tri_p1(tg);
        let p2 = tri_p2(tg);
        let b0 = uv.x;
        let b1 = uv.y;
        let b2 = 1.0 - b0 - b1;
        light_pos = p0 * b0 + p1 * b1 + p2 * b2;
        let cross_e = cross(p1 - p0, p2 - p0);
        let len2 = dot(cross_e, cross_e);
        if (len2 <= 1e-24) {
            return out;
        }
        n_light = cross_e * inverseSqrt(len2);
        le = read_material(light.mat_id).albedo_param.xyz;
    }

    let to_light = light_pos - surf.pos;
    let dist_sq = dot(to_light, to_light);
    if (dist_sq <= 1e-12) {
        return out;
    }
    let wi = to_light * inverseSqrt(dist_sq);
    var cos_l: f32;
    if (!is_tri_light) {
        cos_l = dot(-wi, n_light);
    } else {
        cos_l = abs(dot(wi, n_light));
    }
    if (cos_l <= 1e-6) {
        return out;
    }

    if ((dot(wi, surf.ng) > 0.0) != (dot(wi, surf.ns) > 0.0)) {
        return out;
    }
    let cos_x = abs(dot(wi, surf.ns));
    if (cos_x <= 1e-6) {
        return out;
    }

    let onb = build_onb(surf.ns);
    let f = bsdf_eval(surf.sp, onb, surf.front_face, wo, wi);
    if (f.x <= 0.0 && f.y <= 0.0 && f.z <= 0.0) {
        return out;
    }

    let geom = (cos_x * cos_l) / dist_sq;
    let contrib = f * le * geom;
    let p_hat = luma(contrib);
    if (p_hat <= 0.0) {
        return out;
    }
    return LightEval(contrib, p_hat, light_pos, light.prim_ref);
}

fn build_shadow_ray(
    surf: GbufferSurf,
    light_pos: vec3<f32>,
    light_prim_ref: u32,
    aux_u32: u32,
) -> array<vec4<f32>, 3> {
    let wi_hint = normalize(light_pos - surf.pos);
    var shadow_origin = surf.pos;
    var shadow_t_min: f32 = 0.001;
    var ignore1 = EMPTY_NODE;
    if (surf.is_tri) {
        let n_out = select(-surf.ng, surf.ng, dot(wi_hint, surf.ng) >= 0.0);
        shadow_origin = offset_ray(surf.pos, n_out);
        shadow_t_min = 1e-6;
        ignore1 = surf.prim_ref;
    } else {
        let shadow_outward = surf.front_face == (dot(wi_hint, surf.ng) > 0.0);
        ignore1 = select(EMPTY_NODE, surf.prim_ref, shadow_outward);
    }
    let delta = light_pos - shadow_origin;
    let dist = length(delta);
    if (dist <= shadow_t_min) {
        return array<vec4<f32>, 3>(
            vec4<f32>(0.0),
            vec4<f32>(0.0, 0.0, 0.0, -1.0),
            vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(aux_u32)),
        );
    }
    let dir = delta / dist;
    return array<vec4<f32>, 3>(
        vec4<f32>(shadow_origin, bitcast<f32>(ignore1)),
        vec4<f32>(dir, dist),
        vec4<f32>(bitcast<f32>(light_prim_ref), shadow_t_min, 0.0, bitcast<f32>(aux_u32)),
    );
}

fn surfaces_compatible(a: GbufferSurf, b: GbufferSurf, norm_thresh: f32, depth_rel: f32) -> bool {
    if (!a.valid || !b.valid) {
        return false;
    }
    if (dot(a.ns, b.ns) < norm_thresh) {
        return false;
    }
    let max_d = max(a.depth, b.depth);
    return abs(a.depth - b.depth) <= depth_rel * max_d + 1e-4;
}

fn spatial_neighbor(px: u32, py: u32, j: u32) -> vec2<i32> {
    var rng = pcg_hash((py * params.width + px) ^ pcg_hash(params.sample_idx * 977u + 13u + j * 131u));
    let _w = pcg_next(&rng);
    let r = params.spatial_radius * sqrt(rand_f32(&rng));
    let ang = TWO_PI * rand_f32(&rng);
    let qx = i32(floor(f32(px) + 0.5 + r * cos(ang)));
    let qy = i32(floor(f32(py) + 0.5 + r * sin(ang)));
    return vec2<i32>(qx, qy);
}
