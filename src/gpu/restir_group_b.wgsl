// Group B ReSTIR DI passes: B1-reprojection temporal reuse with unbiased 2-strategy Talbot MIS.

@group(0) @binding(4) var<storage, read> gbuffer_curr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> gbuffer_prev: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> reservoir_a: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> reservoir_hist_prev: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> shadow_rays: array<vec4<f32>>;

fn write_inactive_ray_t(ray_idx: u32, aux_u32: u32) {
    let base = ray_idx * 3u;
    shadow_rays[base] = vec4<f32>(0.0);
    shadow_rays[base + 1u] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    shadow_rays[base + 2u] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(aux_u32));
}

fn write_ray_t(ray_idx: u32, r: array<vec4<f32>, 3>) {
    let base = ray_idx * 3u;
    shadow_rays[base] = r[0];
    shadow_rays[base + 1u] = r[1];
    shadow_rays[base + 2u] = r[2];
}

fn project_to_prev(world_pos: vec3<f32>) -> vec3<f32> {
    let d = world_pos - params.prev_origin_lens.xyz;
    let center = (params.prev_lower_left.xyz - params.prev_origin_lens.xyz)
        + 0.5 * params.prev_horizontal.xyz
        + 0.5 * params.prev_vertical.xyz;
    let denom_c = dot(center, center);
    if (denom_c <= 1e-20) {
        return vec3<f32>(0.0);
    }
    let k = dot(d, center) / denom_c;
    if (k <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let h2 = max(dot(params.prev_horizontal.xyz, params.prev_horizontal.xyz), 1e-20);
    let v2 = max(dot(params.prev_vertical.xyz, params.prev_vertical.xyz), 1e-20);
    let prev_s = 0.5 + (dot(d, params.prev_horizontal.xyz) / h2) / k;
    let prev_t = 0.5 + (dot(d, params.prev_vertical.xyz) / v2) / k;
    let prev_px = prev_s * f32(params.width) - 0.5;
    let prev_py = f32(params.height) - 0.5 - prev_t * f32(params.height);
    return vec3<f32>(prev_px, prev_py, 1.0);
}

fn temporal_compatible(curr: GbufferSurf, prev: GbufferSurf, expected_prev_depth: f32) -> bool {
    if (!curr.valid || !prev.valid) {
        return false;
    }
    if ((curr.prim_ref & PRIM_TRI_BIT) != (prev.prim_ref & PRIM_TRI_BIT)) {
        return false;
    }
    if (curr.sp.mat_type != prev.sp.mat_type) {
        return false;
    }
    if (!curr.is_tri && curr.prim_ref != prev.prim_ref) {
        return false;
    }
    if (dot(curr.ns, prev.ns) < 0.8) {
        return false;
    }
    let view_vec = curr.pos - params.curr_origin_lens.xyz;
    let vlen2 = dot(view_vec, view_vec);
    let vdir = select(vec3<f32>(0.0, 0.0, 1.0), view_vec * inverseSqrt(vlen2), vlen2 > 1e-12);
    let ndotv = max(abs(dot(vdir, curr.ns)), 0.1);
    let depth_tol = expected_prev_depth * clamp(0.05 / ndotv, 0.05, 0.35) + 1e-3;
    return abs(expected_prev_depth - prev.depth) <= depth_tol;
}

@compute @workgroup_size(8, 4, 1)
fn restir_temporal_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let local_py = gid.y;
    let py = local_py + params.row_offset;
    if (px >= params.width || local_py >= params.band_rows || py >= params.height) {
        return;
    }
    let global_idx = py * params.width + px;
    let local_idx = local_py * params.width + px;
    let ray0 = local_idx * 2u;
    let ray1 = ray0 + 1u;

    if (params.temporal_valid == 0u) {
        write_inactive_ray_t(ray0, EMPTY_NODE);
        write_inactive_ray_t(ray1, 0u);
        return;
    }

    let gbase = global_idx * 3u;
    let rbase = global_idx * 2u;
    let surf_curr = unpack_gbuffer(gbuffer_curr[gbase], gbuffer_curr[gbase + 1u], gbuffer_curr[gbase + 2u]);
    let r0 = unpack_reservoir(reservoir_a[rbase], reservoir_a[rbase + 1u]);
    if (!surf_curr.valid) {
        write_inactive_ray_t(ray0, EMPTY_NODE);
        write_inactive_ray_t(ray1, 0u);
        return;
    }

    let proj = project_to_prev(surf_curr.pos);
    if (proj.z <= 0.5) {
        write_inactive_ray_t(ray0, EMPTY_NODE);
        write_inactive_ray_t(ray1, 0u);
        return;
    }

    let expected_d = length(surf_curr.pos - params.prev_origin_lens.xyz);
    let x0 = i32(floor(proj.x));
    let y0 = i32(floor(proj.y));
    let w_i = i32(params.width);
    let h_i = i32(params.height);

    var best_q = EMPTY_NODE;
    var best_dist = 1e30;
    var best_prev_surf: GbufferSurf;
    best_prev_surf.valid = false;
    var best_qx: u32 = 0u;
    var best_qy: u32 = 0u;

    for (var dy: i32 = 0; dy <= 1; dy = dy + 1) {
        let qy = y0 + dy;
        if (qy < 0 || qy >= h_i) { continue; }
        for (var dx: i32 = 0; dx <= 1; dx = dx + 1) {
            let qx = x0 + dx;
            if (qx < 0 || qx >= w_i) { continue; }
            let q_idx = u32(qy) * params.width + u32(qx);
            let qg = q_idx * 3u;
            let qr = q_idx * 2u;
            let m_prev = bitcast<u32>(reservoir_hist_prev[qr + 1u].x);
            if (m_prev == 0u) { continue; }
            let ps = unpack_gbuffer(gbuffer_prev[qg], gbuffer_prev[qg + 1u], gbuffer_prev[qg + 2u]);
            if (!temporal_compatible(surf_curr, ps, expected_d)) { continue; }
            let ddx = f32(qx) - proj.x;
            let ddy = f32(qy) - proj.y;
            let dist2 = ddx * ddx + ddy * ddy;
            if (dist2 < best_dist) {
                best_dist = dist2;
                best_q = q_idx;
                best_prev_surf = ps;
                best_qx = u32(qx);
                best_qy = u32(qy);
            }
        }
    }

    if (best_q == EMPTY_NODE) {
        write_inactive_ray_t(ray0, EMPTY_NODE);
        write_inactive_ray_t(ray1, 0u);
        return;
    }

    let r_prev = unpack_reservoir(reservoir_hist_prev[best_q * 2u], reservoir_hist_prev[best_q * 2u + 1u]);

    // Ray 0: V(x_curr, Y_1)
    if (r_prev.light_idx != EMPTY_NODE && r_prev.w > 0.0) {
        let wo_curr = -primary_ray_dir(
            px, py, params.sample_idx,
            params.curr_origin_lens, params.curr_lower_left,
            params.curr_horizontal, params.curr_vertical,
            params.curr_u, params.curr_v,
        );
        let ev_c1 = eval_light_sample(surf_curr, wo_curr, r_prev.light_idx, r_prev.uv);
        if (ev_c1.p_hat > 0.0) {
            write_ray_t(ray0, build_shadow_ray(surf_curr, ev_c1.light_pos, ev_c1.light_prim_ref, best_q));
        } else {
            write_inactive_ray_t(ray0, best_q);
        }
    } else {
        write_inactive_ray_t(ray0, best_q);
    }

    // Ray 1: V(x_prev, Y_0)
    if (r0.light_idx != EMPTY_NODE && r0.m > 0u && r0.w > 0.0) {
        let wo_prev = -primary_ray_dir(
            best_qx, best_qy, params.prev_sample_idx,
            params.prev_origin_lens, params.prev_lower_left,
            params.prev_horizontal, params.prev_vertical,
            params.prev_u, params.prev_v,
        );
        let ev_p0 = eval_light_sample(best_prev_surf, wo_prev, r0.light_idx, r0.uv);
        if (ev_p0.p_hat > 0.0) {
            write_ray_t(ray1, build_shadow_ray(best_prev_surf, ev_p0.light_pos, ev_p0.light_prim_ref, 0u));
        } else {
            write_inactive_ray_t(ray1, 0u);
        }
    } else {
        write_inactive_ray_t(ray1, 0u);
    }
}

@compute @workgroup_size(8, 4, 1)
fn restir_temporal_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let local_py = gid.y;
    let py = local_py + params.row_offset;
    if (px >= params.width || local_py >= params.band_rows || py >= params.height) {
        return;
    }
    let global_idx = py * params.width + px;
    let local_idx = local_py * params.width + px;
    let ray0 = local_idx * 2u;
    let ray1 = ray0 + 1u;

    let best_q = bitcast<u32>(shadow_rays[ray0 * 3u + 2u].w);
    if (params.temporal_valid == 0u || best_q == EMPTY_NODE) {
        return;
    }

    let gbase = global_idx * 3u;
    let rbase = global_idx * 2u;
    let surf_curr = unpack_gbuffer(gbuffer_curr[gbase], gbuffer_curr[gbase + 1u], gbuffer_curr[gbase + 2u]);
    if (!surf_curr.valid) {
        return;
    }

    let qx = best_q % params.width;
    let qy = best_q / params.width;
    let qg = best_q * 3u;
    let qr = best_q * 2u;
    let surf_prev = unpack_gbuffer(gbuffer_prev[qg], gbuffer_prev[qg + 1u], gbuffer_prev[qg + 2u]);
    let r0 = unpack_reservoir(reservoir_a[rbase], reservoir_a[rbase + 1u]);
    let r_prev_raw = unpack_reservoir(reservoir_hist_prev[qr], reservoir_hist_prev[qr + 1u]);

    let max_m = params.m_cand * params.max_m_factor;
    let m0 = r0.m;
    let m1 = min(r_prev_raw.m, max_m);
    let m_total = m0 + m1;

    let wo_curr = -primary_ray_dir(
        px, py, params.sample_idx,
        params.curr_origin_lens, params.curr_lower_left,
        params.curr_horizontal, params.curr_vertical,
        params.curr_u, params.curr_v,
    );
    let wo_prev = -primary_ray_dir(
        qx, qy, params.prev_sample_idx,
        params.prev_origin_lens, params.prev_lower_left,
        params.prev_horizontal, params.prev_vertical,
        params.prev_u, params.prev_v,
    );

    let vis_curr_1 = bitcast<u32>(shadow_rays[ray0 * 3u + 2u].z);
    let vis_prev_0 = bitcast<u32>(shadow_rays[ray1 * 3u + 2u].z);

    var rng = pcg_hash(global_idx ^ pcg_hash(params.sample_idx * 3037u + 97u));
    let _warm = pcg_next(&rng);

    var out_light = EMPTY_NODE;
    var out_uv = vec2<f32>(0.0);
    var out_w_sum: f32 = 0.0;
    var out_p_hat: f32 = 0.0;

    // Strategy 0: current frame sample Y_0 (already visibility-verified at curr)
    if (r0.light_idx != EMPTY_NODE && m0 > 0u && r0.w > 0.0) {
        let p_c0 = eval_light_sample(surf_curr, wo_curr, r0.light_idx, r0.uv).p_hat;
        if (p_c0 > 0.0) {
            var p_p0: f32 = 0.0;
            if (vis_prev_0 != 0u) {
                p_p0 = eval_light_sample(surf_prev, wo_prev, r0.light_idx, r0.uv).p_hat;
            }
            let num = f32(m0) * p_c0;
            let denom = num + f32(m1) * p_p0;
            if (denom > 0.0) {
                let weight = (num / denom) * p_c0 * r0.w;
                if (weight > 0.0) {
                    out_w_sum = out_w_sum + weight;
                    out_light = r0.light_idx;
                    out_uv = r0.uv;
                    out_p_hat = p_c0;
                }
            }
        }
    }

    // Strategy 1: previous frame sample Y_1 (already visibility-verified at prev)
    if (r_prev_raw.light_idx != EMPTY_NODE && m1 > 0u && r_prev_raw.w > 0.0 && vis_curr_1 != 0u) {
        let p_c1 = eval_light_sample(surf_curr, wo_curr, r_prev_raw.light_idx, r_prev_raw.uv).p_hat;
        if (p_c1 > 0.0) {
            let p_p1 = eval_light_sample(surf_prev, wo_prev, r_prev_raw.light_idx, r_prev_raw.uv).p_hat;
            let num = f32(m1) * p_p1;
            let denom = f32(m0) * p_c1 + num;
            if (denom > 0.0) {
                let weight = (num / denom) * p_c1 * r_prev_raw.w;
                if (weight > 0.0) {
                    out_w_sum = out_w_sum + weight;
                    if (out_light == EMPTY_NODE || rand_f32(&rng) * out_w_sum < weight) {
                        out_light = r_prev_raw.light_idx;
                        out_uv = r_prev_raw.uv;
                        out_p_hat = p_c1;
                    }
                }
            }
        }
    }

    var out_W: f32 = 0.0;
    if (out_light != EMPTY_NODE && m_total > 0u && out_p_hat > 0.0) {
        out_W = out_w_sum / out_p_hat;
    }
    let m_capped = min(m_total, max_m);
    reservoir_a[rbase] = vec4<f32>(bitcast<f32>(out_light), out_uv.x, out_uv.y, out_w_sum);
    reservoir_a[rbase + 1u] = vec4<f32>(bitcast<f32>(m_capped), out_W, 0.0, 0.0);
}
