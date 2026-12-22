// WGSL compute implementation of the edge-avoiding À-trous wavelet denoiser
// (Dammertz et al. 2010) with SVGF-style variance-guided luminance weights
// (Schied et al. 2017). Mirrors `src/denoise.rs` numerically.

const ALBEDO_EPS: f32 = 1e-3;

struct DenoiseUniforms {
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
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: DenoiseUniforms;
// Stride 3 vec4<f32> per pixel: [0]=color_sum+m2, [1]=albedo_sum+depth_sum, [2]=normal_sum
@group(0) @binding(1) var<storage, read> raw_accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ping: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pong: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> depth_grad: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> output: array<vec4<f32>>;

fn luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn demod_ch(c: f32, a: f32) -> f32 {
    return c / max(a, ALBEDO_EPS);
}

fn remod_ch(c: f32, a: f32) -> f32 {
    return c * max(a, ALBEDO_EPS);
}

fn demod_color(c: vec3<f32>, a: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(demod_ch(c.x, a.x), demod_ch(c.y, a.y), demod_ch(c.z, a.z));
}

fn remod_color(c: vec3<f32>, a: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(remod_ch(c.x, a.x), remod_ch(c.y, a.y), remod_ch(c.z, a.z));
}

fn demod_var(v: f32, a: vec3<f32>) -> f32 {
    let al = luma(a);
    return select(v, v / (al * al), al > ALBEDO_EPS);
}

fn sample_scale() -> f32 {
    return select(1.0 / f32(max(params.sample_count, 1u)), 1.0, params.variance_is_ready != 0u);
}

fn b3_weight(offset: i32) -> f32 {
    let a = abs(offset);
    if (a == 0) { return 6.0 / 16.0; }
    if (a == 1) { return 4.0 / 16.0; }
    return 1.0 / 16.0;
}

fn gauss_weight(offset: i32) -> f32 {
    return select(1.0, 2.0, offset == 0);
}

fn load_depth(x: u32, y: u32, inv_n: f32) -> f32 {
    let base = (y * params.width + x) * 3u;
    return raw_accum[base + 1u].w * inv_n;
}

@compute @workgroup_size(8, 8, 1)
fn prepare_demod(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let p = y * params.width + x;
    let p_base = p * 3u;
    let inv_n = sample_scale();

    let acc = raw_accum[p_base];
    let ad = raw_accum[p_base + 1u];
    let n_p = raw_accum[p_base + 2u].xyz * inv_n;
    let c_raw = acc.xyz * inv_n;
    let a_p = ad.xyz * inv_n;
    let z_p = ad.w * inv_n;

    var var_raw: f32 = 0.0;
    if (params.variance_is_ready != 0u) {
        var_raw = max(0.0, acc.w);
    } else if (params.sample_count >= 2u) {
        let denom = f32(params.sample_count) * f32(params.sample_count - 1u);
        var_raw = max(0.0, acc.w / denom);
    } else {
        // 3x3 bilateral spatial variance fallback for 1-spp renders
        var sum_w: f32 = 0.0;
        var sum_y: f32 = 0.0;
        var sum_y2: f32 = 0.0;
        let w_i = i32(params.width);
        let h_i = i32(params.height);
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            let qy = i32(y) + dy;
            if (qy < 0 || qy >= h_i) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let qx = i32(x) + dx;
                if (qx < 0 || qx >= w_i) { continue; }
                let q = u32(qy) * params.width + u32(qx);
                let q_base = q * 3u;
                var w_edge: f32 = 1.0;
                if (dx != 0 || dy != 0) {
                    let qad = raw_accum[q_base + 1u] * inv_n;
                    let qn = raw_accum[q_base + 2u].xyz * inv_n;
                    let dn = n_p - qn;
                    let wn = exp(-dot(dn, dn) / params.sigma_n_sq);
                    let dz = abs(z_p - qad.w);
                    let wz = exp(-dz / (params.sigma_z * (0.05 * z_p + 1e-4)));
                    let da = a_p - qad.xyz;
                    let wa = exp(-dot(da, da) / params.sigma_a_sq);
                    w_edge = wn * wz * wa;
                }
                let lq = luma(raw_accum[q_base].xyz * inv_n);
                sum_w = sum_w + w_edge;
                sum_y = sum_y + w_edge * lq;
                sum_y2 = sum_y2 + w_edge * lq * lq;
            }
        }
        let mean_y = sum_y / sum_w;
        let mean_y2 = sum_y2 / sum_w;
        var_raw = max(0.0, mean_y2 - mean_y * mean_y);
    }

    ping[p] = vec4<f32>(demod_color(c_raw, a_p), demod_var(var_raw, a_p));

    // Min-magnitude finite-difference depth gradient
    var gx: f32 = 0.0;
    if (x > 0u && x + 1u < params.width) {
        let dl = z_p - load_depth(x - 1u, y, inv_n);
        let dr = load_depth(x + 1u, y, inv_n) - z_p;
        gx = select(dr, dl, abs(dl) <= abs(dr));
    } else if (x > 0u) {
        gx = z_p - load_depth(x - 1u, y, inv_n);
    } else if (x + 1u < params.width) {
        gx = load_depth(x + 1u, y, inv_n) - z_p;
    }

    var gy: f32 = 0.0;
    if (y > 0u && y + 1u < params.height) {
        let du = z_p - load_depth(x, y - 1u, inv_n);
        let dd = load_depth(x, y + 1u, inv_n) - z_p;
        gy = select(dd, du, abs(du) <= abs(dd));
    } else if (y > 0u) {
        gy = z_p - load_depth(x, y - 1u, inv_n);
    } else if (y + 1u < params.height) {
        gy = load_depth(x, y + 1u, inv_n) - z_p;
    }

    depth_grad[p] = vec2<f32>(gx, gy);
}

@compute @workgroup_size(8, 8, 1)
fn prefilter_var(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let p = y * params.width + x;
    let w_i = i32(params.width);
    let h_i = i32(params.height);

    var sum_v: f32 = 0.0;
    var sum_w: f32 = 0.0;
    var sum_l: f32 = 0.0;
    var sum_l2: f32 = 0.0;
    var count_8: f32 = 0.0;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let qy = i32(y) + dy;
        if (qy < 0 || qy >= h_i) { continue; }
        let wy = gauss_weight(dy);
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let qx = i32(x) + dx;
            if (qx < 0 || qx >= w_i) { continue; }
            let q = u32(qy) * params.width + u32(qx);
            let gw = wy * gauss_weight(dx);
            let pq = ping[q];
            sum_v = sum_v + gw * pq.w;
            sum_w = sum_w + gw;
            if (dx != 0 || dy != 0) {
                let lq = luma(pq.xyz);
                sum_l = sum_l + lq;
                sum_l2 = sum_l2 + lq * lq;
                count_8 = count_8 + 1.0;
            }
        }
    }

    var c = ping[p].xyz;
    if (params.firefly_threshold > 0.0 && count_8 > 0.0) {
        let mean_l = sum_l / count_8;
        let var_l = max(0.0, sum_l2 / count_8 - mean_l * mean_l);
        let limit = mean_l + params.firefly_threshold * sqrt(var_l) + 0.05;
        let lc = luma(c);
        if (lc > limit && lc > 1e-8) {
            c = c * (limit / lc);
        }
    }

    pong[p] = vec4<f32>(c, sum_v / sum_w);
}

fn load_src(q: u32) -> vec4<f32> {
    if (params.ping_to_pong != 0u) {
        return ping[q];
    } else {
        return pong[q];
    }
}

@compute @workgroup_size(8, 8, 1)
fn atrous_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let p = y * params.width + x;
    let p_base = p * 3u;
    let w_i = i32(params.width);
    let h_i = i32(params.height);
    let step = i32(params.step_size);
    let inv_n = sample_scale();

    let center_src = load_src(p);
    let c_p = center_src.xyz;
    let v_p = center_src.w;
    let l_p = luma(c_p);
    let ad_p = raw_accum[p_base + 1u] * inv_n;
    let a_p = ad_p.xyz;
    let z_p = ad_p.w;
    let n_p = raw_accum[p_base + 2u].xyz * inv_n;
    let gz = depth_grad[p];
    let l_denom = params.sigma_l * sqrt(max(v_p, 0.0) + 1e-10);

    var sum_c = vec3<f32>(0.0);
    var sum_w: f32 = 0.0;
    var sum_w2_v: f32 = 0.0;

    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let qy = i32(y) + dy * step;
        if (qy < 0 || qy >= h_i) { continue; }
        let ky = b3_weight(dy);
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let qx = i32(x) + dx * step;
            if (qx < 0 || qx >= w_i) { continue; }
            let k = ky * b3_weight(dx);
            let q = u32(qy) * params.width + u32(qx);
            let q_src = load_src(q);
            let c_q = q_src.xyz;
            let v_q = q_src.w;

            var w_tap = k;
            if (dx != 0 || dy != 0) {
                let q_base = q * 3u;
                let ad_q = raw_accum[q_base + 1u] * inv_n;
                let n_q = raw_accum[q_base + 2u].xyz * inv_n;

                let dn = n_p - n_q;
                let wn = exp(-dot(dn, dn) / params.sigma_n_sq);

                let dz = abs(z_p - ad_q.w);
                let grad_proj = abs(gz.x * f32(dx * step) + gz.y * f32(dy * step));
                let z_denom = params.sigma_z * (grad_proj + 0.02 * z_p + 1e-4);
                let wz = exp(-dz / z_denom);

                let da = a_p - ad_q.xyz;
                let wa = exp(-dot(da, da) / params.sigma_a_sq);

                let dl = abs(l_p - luma(c_q));
                let wl = exp(-dl / l_denom);

                w_tap = k * wn * wz * wa * wl;
            }

            sum_c = sum_c + c_q * w_tap;
            sum_w = sum_w + w_tap;
            sum_w2_v = sum_w2_v + w_tap * w_tap * v_q;
        }
    }

    let res = vec4<f32>(sum_c / sum_w, sum_w2_v / (sum_w * sum_w));
    if (params.ping_to_pong != 0u) {
        pong[p] = res;
    } else {
        ping[p] = res;
    }
}

fn filtered(q: u32) -> vec3<f32> {
    if (params.remod_from_pong != 0u) {
        return pong[q].xyz;
    }
    return ping[q].xyz;
}

// Weight of the noisy input against the filtered image: bias^2 / (bias^2 + variance), with
// the filter's bias estimated from the residual in a 7x7 window. Mirrors `blend_weight` in
// src/denoise.rs.
fn recovery_weight(x: u32, y: u32, inv_n: f32) -> f32 {
    var var_scale = 1.0;
    if (params.variance_is_ready == 0u) {
        if (params.sample_count < 2u) {
            return 0.0; // no per-pixel variance yet
        }
        var_scale = 1.0 / (f32(params.sample_count) * f32(params.sample_count - 1u));
    }
    var sum_d2 = 0.0;
    var sum_v = 0.0;
    var n = 0.0;
    for (var dy: i32 = -3; dy <= 3; dy = dy + 1) {
        let qy = i32(y) + dy;
        if (qy < 0 || qy >= i32(params.height)) { continue; }
        for (var dx: i32 = -3; dx <= 3; dx = dx + 1) {
            let qx = i32(x) + dx;
            if (qx < 0 || qx >= i32(params.width)) { continue; }
            let q = u32(qy) * params.width + u32(qx);
            let acc = raw_accum[q * 3u];
            let a = raw_accum[q * 3u + 1u].xyz * inv_n;
            let d = luma(filtered(q)) - luma(demod_color(acc.xyz * inv_n, a));
            sum_d2 = sum_d2 + d * d;
            sum_v = sum_v + demod_var(max(0.0, acc.w) * var_scale, a);
            n = n + 1.0;
        }
    }
    let v = sum_v / n;
    let bias_sq = max(0.0, sum_d2 / n - 1.5 * v);
    return bias_sq / (bias_sq + v + 1e-12);
}

@compute @workgroup_size(8, 8, 1)
fn remodulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let p = y * params.width + x;
    let inv_n = sample_scale();
    let a = raw_accum[p * 3u + 1u].xyz * inv_n;
    var c_demod = filtered(p);
    if (params.detail_recovery != 0u) {
        let noisy = demod_color(raw_accum[p * 3u].xyz * inv_n, a);
        c_demod = mix(c_demod, noisy, recovery_weight(x, y, inv_n));
    }
    output[p] = vec4<f32>(remod_color(c_demod, a), 1.0);
}
