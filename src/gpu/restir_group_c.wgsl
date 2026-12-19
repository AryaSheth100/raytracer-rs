// Group C ReSTIR DI passes: primary-hit DI shading and final Welford accumulation.

@group(0) @binding(4) var<storage, read> gbuffer_curr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> reservoir_hist_curr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> shadow_rays: array<vec4<f32>>;

@compute @workgroup_size(8, 4, 1)
fn restir_shade_primary(@builtin(global_invocation_id) gid: vec3<u32>) {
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

    let old_luma = luma(accum[global_idx * 3u].xyz);
    var l_di = vec3<f32>(0.0);

    let surf = unpack_gbuffer(gbuffer_curr[gbase], gbuffer_curr[gbase + 1u], gbuffer_curr[gbase + 2u]);
    let r = unpack_reservoir(reservoir_hist_curr[rbase], reservoir_hist_curr[rbase + 1u]);
    if (surf.valid && r.light_idx != EMPTY_NODE && r.w > 0.0) {
        let wo = -primary_ray_dir(
            px, py, params.sample_idx,
            params.curr_origin_lens, params.curr_lower_left,
            params.curr_horizontal, params.curr_vertical,
            params.curr_u, params.curr_v,
        );
        let ev = eval_light_sample(surf, wo, r.light_idx, r.uv);
        if (ev.p_hat > 0.0) {
            l_di = ev.contrib * r.w;
        }
    }

    shadow_rays[local_idx] = vec4<f32>(l_di, old_luma);
}

@compute @workgroup_size(8, 4, 1)
fn restir_finish_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let local_py = gid.y;
    let py = local_py + params.row_offset;
    if (px >= params.width || local_py >= params.band_rows || py >= params.height) {
        return;
    }
    let global_idx = py * params.width + px;
    let local_idx = local_py * params.width + px;
    let acc_base = global_idx * 3u;

    let di_info = shadow_rays[local_idx];
    let l_di = di_info.xyz;
    let old_luma = di_info.w;

    let acc = accum[acc_base];
    let new_color_sum = acc.xyz + l_di;
    let new_sum_luma = luma(new_color_sum);
    let y = max(0.0, new_sum_luma - old_luma);
    let old_mean = select(0.0, old_luma / f32(params.sample_idx), params.sample_idx > 0u);
    let new_mean = new_sum_luma / f32(params.sample_idx + 1u);
    let new_m2 = acc.w + (y - old_mean) * (y - new_mean);

    accum[acc_base] = vec4<f32>(new_color_sum, new_m2);
}
