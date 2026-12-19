// Group A ReSTIR DI passes: initial RIS candidates, visibility apply, and Pairwise MIS spatial reuse.

@group(0) @binding(4) var<storage, read> gbuffer_curr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> reservoir_a: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> shadow_rays: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> reservoir_hist_curr: array<vec4<f32>>;

fn write_inactive_ray(ray_idx: u32) {
    let base = ray_idx * 3u;
    shadow_rays[base] = vec4<f32>(0.0);
    shadow_rays[base + 1u] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    shadow_rays[base + 2u] = vec4<f32>(0.0);
}

fn write_ray(ray_idx: u32, r: array<vec4<f32>, 3>) {
    let base = ray_idx * 3u;
    shadow_rays[base] = r[0];
    shadow_rays[base + 1u] = r[1];
    shadow_rays[base + 2u] = r[2];
}

@compute @workgroup_size(8, 4, 1)
fn restir_initial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let local_py = gid.y;
    let py = local_py + params.row_offset;
    if (px >= params.width || local_py >= params.band_rows || py >= params.height) {
        return;
    }
    let global_idx = py * params.width + px;
    let local_idx = local_py * params.width + px;
    let gbase = global_idx * 3u;
    let rbase = global_idx * 2u;

    let surf = unpack_gbuffer(gbuffer_curr[gbase], gbuffer_curr[gbase + 1u], gbuffer_curr[gbase + 2u]);
    if (!surf.valid || params.light_count == 0u) {
        reservoir_a[rbase] = vec4<f32>(rs_empty_ref_f32(), 0.0, 0.0, 0.0);
        reservoir_a[rbase + 1u] = vec4<f32>(0.0);
        write_inactive_ray(local_idx);
        return;
    }

    let wo = -primary_ray_dir(
        px, py, params.sample_idx,
        params.curr_origin_lens, params.curr_lower_left,
        params.curr_horizontal, params.curr_vertical,
        params.curr_u, params.curr_v,
    );

    var rng = pcg_hash(global_idx ^ pcg_hash(params.sample_idx * 1009u + 37u));
    let _warm = pcg_next(&rng);

    var best_light = EMPTY_NODE;
    var best_uv = vec2<f32>(0.0);
    var w_sum: f32 = 0.0;
    var m: u32 = 0u;
    var best_p_hat: f32 = 0.0;
    var best_pos = vec3<f32>(0.0);
    var best_prim = EMPTY_NODE;

    for (var c: u32 = 0u; c < params.m_cand; c = c + 1u) {
        let light_idx = sample_light(&rng);
        let light = read_light(light_idx);
        let is_tri_light = (params.has_tris != 0u) && ((light.prim_ref & PRIM_TRI_BIT) != 0u);

        var cand_uv = vec2<f32>(0.0);
        var p_area: f32 = 0.0;

        if (!is_tri_light) {
            let lsp = spheres[light.prim_ref];
            let r = lsp.center_radius.w;
            let to_surf = surf.pos - lsp.center_radius.xyz;
            let dist = length(to_surf);
            if (r > 0.0 && dist > r * (1.0 + 1e-5)) {
                // Sample uniformly by surface area on the visible spherical cap dot(nl, w) in [r/d, 1].
                // Eliminates the 1/cos_l variance singularity of solid-angle sphere-cone sampling under reuse.
                let w = to_surf / dist;
                let min_z = r / dist;
                let z = mix(min_z, 1.0, rand_f32(&rng));
                let sin_t = sqrt(max(0.0, 1.0 - z * z));
                let phi = TWO_PI * rand_f32(&rng);
                let onb = build_onb(w);
                let nl = normalize(to_world(onb, vec3<f32>(cos(phi) * sin_t, sin(phi) * sin_t, z)));
                let cap_area = TWO_PI * r * r * (1.0 - min_z);
                if (cap_area > 0.0) {
                    cand_uv = oct_encode(nl);
                    p_area = light.select_prob / cap_area;
                }
            }
        } else {
            let lti = light.prim_ref & (~PRIM_TRI_BIT);
            let tg = tri_geom[lti];
            let cross_e = cross(tri_p1(tg) - tri_p0(tg), tri_p2(tg) - tri_p0(tg));
            let area = 0.5 * length(cross_e);
            if (area > 0.0) {
                let r1 = rand_f32(&rng);
                let r2 = rand_f32(&rng);
                let su = sqrt(r1);
                cand_uv = vec2<f32>(1.0 - su, r2 * su);
                p_area = light.select_prob / area;
            }
        }

        m = m + 1u;
        if (p_area > 0.0) {
            let ev = eval_light_sample(surf, wo, light_idx, cand_uv);
            let weight = ev.p_hat / p_area;
            if (weight > 0.0) {
                w_sum = w_sum + weight;
                if (best_light == EMPTY_NODE || rand_f32(&rng) * w_sum < weight) {
                    best_light = light_idx;
                    best_uv = cand_uv;
                    best_p_hat = ev.p_hat;
                    best_pos = ev.light_pos;
                    best_prim = ev.light_prim_ref;
                }
            }
        }
    }

    var W: f32 = 0.0;
    if (best_light != EMPTY_NODE && m > 0u && best_p_hat > 0.0) {
        W = (w_sum / f32(m)) / best_p_hat;
    }

    reservoir_a[rbase] = vec4<f32>(bitcast<f32>(best_light), best_uv.x, best_uv.y, w_sum);
    reservoir_a[rbase + 1u] = vec4<f32>(bitcast<f32>(m), W, 0.0, 0.0);

    if (W > 0.0) {
        write_ray(local_idx, build_shadow_ray(surf, best_pos, best_prim, 0u));
    } else {
        write_inactive_ray(local_idx);
    }
}

@compute @workgroup_size(8, 4, 1)
fn restir_apply_vis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let local_py = gid.y;
    let py = local_py + params.row_offset;
    if (px >= params.width || local_py >= params.band_rows || py >= params.height) {
        return;
    }
    let global_idx = py * params.width + px;
    let local_idx = local_py * params.width + px;
    let vis = bitcast<u32>(shadow_rays[local_idx * 3u + 2u].z);
    if (vis == 0u) {
        reservoir_a[global_idx * 2u + 1u].y = 0.0;
    }
}

@compute @workgroup_size(8, 4, 1)
fn restir_spatial_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let local_py = gid.y;
    let py = local_py + params.row_offset;
    if (px >= params.width || local_py >= params.band_rows || py >= params.height) {
        return;
    }
    let global_idx = py * params.width + px;
    let local_idx = local_py * params.width + px;
    let gbase = global_idx * 3u;
    let rbase = global_idx * 2u;
    let stride = params.spatial_k * 2u;
    let ray_base = local_idx * stride;

    let surf_p = unpack_gbuffer(gbuffer_curr[gbase], gbuffer_curr[gbase + 1u], gbuffer_curr[gbase + 2u]);
    let r0 = unpack_reservoir(reservoir_a[rbase], reservoir_a[rbase + 1u]);
    if (!surf_p.valid) {
        for (var j: u32 = 0u; j < stride; j = j + 1u) {
            write_inactive_ray(ray_base + j);
        }
        return;
    }

    let wo_p = -primary_ray_dir(
        px, py, params.sample_idx,
        params.curr_origin_lens, params.curr_lower_left,
        params.curr_horizontal, params.curr_vertical,
        params.curr_u, params.curr_v,
    );

    let w_i = i32(params.width);
    let h_i = i32(params.height);
    for (var j: u32 = 0u; j < params.spatial_k; j = j + 1u) {
        let qc = spatial_neighbor(px, py, j);
        let slot0 = ray_base + j * 2u;
        let slot1 = slot0 + 1u;
        if (qc.x < 0 || qc.y < 0 || qc.x >= w_i || qc.y >= h_i) {
            write_inactive_ray(slot0);
            write_inactive_ray(slot1);
            continue;
        }
        let qx = u32(qc.x);
        let qy = u32(qc.y);
        let q_idx = qy * params.width + qx;
        let qg = q_idx * 3u;
        let qr = q_idx * 2u;
        let surf_q = unpack_gbuffer(gbuffer_curr[qg], gbuffer_curr[qg + 1u], gbuffer_curr[qg + 2u]);
        let rj = unpack_reservoir(reservoir_a[qr], reservoir_a[qr + 1u]);
        if (!surfaces_compatible(surf_p, surf_q, 0.85, 0.1) || rj.m == 0u) {
            write_inactive_ray(slot0);
            write_inactive_ray(slot1);
            continue;
        }

        // Ray 0: V(x_p, Y_j)
        if (rj.light_idx != EMPTY_NODE && rj.w > 0.0) {
            let ev_pj = eval_light_sample(surf_p, wo_p, rj.light_idx, rj.uv);
            if (ev_pj.p_hat > 0.0) {
                write_ray(slot0, build_shadow_ray(surf_p, ev_pj.light_pos, ev_pj.light_prim_ref, 0u));
            } else {
                write_inactive_ray(slot0);
            }
        } else {
            write_inactive_ray(slot0);
        }

        // Ray 1: V(x_j, Y_0)
        if (r0.light_idx != EMPTY_NODE && r0.m > 0u && r0.w > 0.0) {
            let wo_q = -primary_ray_dir(
                qx, qy, params.sample_idx,
                params.curr_origin_lens, params.curr_lower_left,
                params.curr_horizontal, params.curr_vertical,
                params.curr_u, params.curr_v,
            );
            let ev_j0 = eval_light_sample(surf_q, wo_q, r0.light_idx, r0.uv);
            if (ev_j0.p_hat > 0.0) {
                write_ray(slot1, build_shadow_ray(surf_q, ev_j0.light_pos, ev_j0.light_prim_ref, 0u));
            } else {
                write_inactive_ray(slot1);
            }
        } else {
            write_inactive_ray(slot1);
        }
    }
}

@compute @workgroup_size(8, 4, 1)
fn restir_spatial_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let local_py = gid.y;
    let py = local_py + params.row_offset;
    if (px >= params.width || local_py >= params.band_rows || py >= params.height) {
        return;
    }
    let global_idx = py * params.width + px;
    let local_idx = local_py * params.width + px;
    let gbase = global_idx * 3u;
    let rbase = global_idx * 2u;
    let stride = params.spatial_k * 2u;
    let ray_base = local_idx * stride;

    let surf_p = unpack_gbuffer(gbuffer_curr[gbase], gbuffer_curr[gbase + 1u], gbuffer_curr[gbase + 2u]);
    let r0 = unpack_reservoir(reservoir_a[rbase], reservoir_a[rbase + 1u]);
    if (!surf_p.valid) {
        reservoir_hist_curr[rbase] = vec4<f32>(rs_empty_ref_f32(), 0.0, 0.0, 0.0);
        reservoir_hist_curr[rbase + 1u] = vec4<f32>(0.0);
        return;
    }

    let wo_p = -primary_ray_dir(
        px, py, params.sample_idx,
        params.curr_origin_lens, params.curr_lower_left,
        params.curr_horizontal, params.curr_vertical,
        params.curr_u, params.curr_v,
    );

    let w_i = i32(params.width);
    let h_i = i32(params.height);

    // Count valid neighbors first so k_eff matches Pairwise MIS normalization
    var valid_mask: u32 = 0u;
    var k_eff: u32 = 0u;
    for (var j: u32 = 0u; j < params.spatial_k; j = j + 1u) {
        let qc = spatial_neighbor(px, py, j);
        if (qc.x >= 0 && qc.y >= 0 && qc.x < w_i && qc.y < h_i) {
            let q_idx = u32(qc.y) * params.width + u32(qc.x);
            let qg = q_idx * 3u;
            let qr = q_idx * 2u;
            let surf_q = unpack_gbuffer(gbuffer_curr[qg], gbuffer_curr[qg + 1u], gbuffer_curr[qg + 2u]);
            let m_q = bitcast<u32>(reservoir_a[qr + 1u].x);
            if (surfaces_compatible(surf_p, surf_q, 0.85, 0.1) && m_q > 0u) {
                valid_mask = valid_mask | (1u << j);
                k_eff = k_eff + 1u;
            }
        }
    }

    if (k_eff == 0u) {
        let m_cap = min(r0.m, params.m_cand * params.max_m_factor);
        reservoir_hist_curr[rbase] = reservoir_a[rbase];
        reservoir_hist_curr[rbase + 1u] = vec4<f32>(bitcast<f32>(m_cap), r0.w, 0.0, 0.0);
        return;
    }

    var rng = pcg_hash(global_idx ^ pcg_hash(params.sample_idx * 2029u + 71u));
    let _warm = pcg_next(&rng);

    let k_f = f32(k_eff);
    var out_light = EMPTY_NODE;
    var out_uv = vec2<f32>(0.0);
    var out_w_sum: f32 = 0.0;
    var m_total: u32 = r0.m;
    var out_p_hat: f32 = 0.0;

    var p0_y0: f32 = 0.0;
    if (r0.light_idx != EMPTY_NODE && r0.m > 0u && r0.w > 0.0) {
        p0_y0 = eval_light_sample(surf_p, wo_p, r0.light_idx, r0.uv).p_hat;
    }
    var m0_sum: f32 = 0.0;

    for (var j: u32 = 0u; j < params.spatial_k; j = j + 1u) {
        if ((valid_mask & (1u << j)) == 0u) {
            continue;
        }
        let qc = spatial_neighbor(px, py, j);
        let qx = u32(qc.x);
        let qy = u32(qc.y);
        let q_idx = qy * params.width + qx;
        let qg = q_idx * 3u;
        let qr = q_idx * 2u;
        let surf_q = unpack_gbuffer(gbuffer_curr[qg], gbuffer_curr[qg + 1u], gbuffer_curr[qg + 2u]);
        let rj = unpack_reservoir(reservoir_a[qr], reservoir_a[qr + 1u]);
        let wo_q = -primary_ray_dir(
            qx, qy, params.sample_idx,
            params.curr_origin_lens, params.curr_lower_left,
            params.curr_horizontal, params.curr_vertical,
            params.curr_u, params.curr_v,
        );

        m_total = m_total + rj.m;

        let slot0 = ray_base + j * 2u;
        let slot1 = slot0 + 1u;
        let vis_pj = bitcast<u32>(shadow_rays[slot0 * 3u + 2u].z);
        let vis_j0 = bitcast<u32>(shadow_rays[slot1 * 3u + 2u].z);

        // Canonical Y_0 against neighbor j
        if (p0_y0 > 0.0 && r0.m > 0u) {
            var pj_y0: f32 = 0.0;
            if (vis_j0 != 0u) {
                pj_y0 = eval_light_sample(surf_q, wo_q, r0.light_idx, r0.uv).p_hat;
            }
            let c0 = f32(r0.m) * p0_y0;
            let cj = k_f * f32(rj.m) * pj_y0;
            if (c0 + cj > 0.0) {
                m0_sum = m0_sum + c0 / (c0 + cj);
            }
        }

        // Neighbor j's sample Y_j against canonical pixel p
        if (rj.light_idx != EMPTY_NODE && rj.w > 0.0 && vis_pj != 0u) {
            let p0_yj = eval_light_sample(surf_p, wo_p, rj.light_idx, rj.uv).p_hat;
            if (p0_yj > 0.0) {
                let pj_yj = eval_light_sample(surf_q, wo_q, rj.light_idx, rj.uv).p_hat;
                let cj = k_f * f32(rj.m) * pj_yj;
                let c0 = f32(r0.m) * p0_yj;
                if (cj + c0 > 0.0) {
                    let mj = (1.0 / k_f) * (cj / (cj + c0));
                    let weight = mj * p0_yj * rj.w;
                    if (weight > 0.0) {
                        out_w_sum = out_w_sum + weight;
                        if (out_light == EMPTY_NODE || rand_f32(&rng) * out_w_sum < weight) {
                            out_light = rj.light_idx;
                            out_uv = rj.uv;
                            out_p_hat = p0_yj;
                        }
                    }
                }
            }
        }
    }

    if (p0_y0 > 0.0 && m0_sum > 0.0) {
        let m0 = m0_sum / k_f;
        let weight = m0 * p0_y0 * r0.w;
        if (weight > 0.0) {
            out_w_sum = out_w_sum + weight;
            if (out_light == EMPTY_NODE || rand_f32(&rng) * out_w_sum < weight) {
                out_light = r0.light_idx;
                out_uv = r0.uv;
                out_p_hat = p0_y0;
            }
        }
    }

    var out_W: f32 = 0.0;
    if (out_light != EMPTY_NODE && m_total > 0u && out_p_hat > 0.0) {
        out_W = out_w_sum / out_p_hat;
    }
    let m_capped = min(m_total, params.m_cand * params.max_m_factor);

    reservoir_hist_curr[rbase] = vec4<f32>(bitcast<f32>(out_light), out_uv.x, out_uv.y, out_w_sum);
    reservoir_hist_curr[rbase + 1u] = vec4<f32>(bitcast<f32>(m_capped), out_W, 0.0, 0.0);
}
