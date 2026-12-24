// WGSL compute SVGF-style temporal reprojection and accumulation pass.
// Reads current frame's `raw_accum` (from GpuRenderer) and `history_prev`,
// writes updated `history_curr` and `temporal_accum` (in GpuDenoiser's raw_accum layout).

struct TemporalUniforms {
    curr_origin: vec4<f32>,
    curr_lower_left: vec4<f32>,
    curr_horizontal: vec4<f32>,
    curr_vertical: vec4<f32>,
    prev_origin: vec4<f32>,
    prev_lower_left: vec4<f32>,
    prev_horizontal: vec4<f32>,
    prev_vertical: vec4<f32>,
    width: u32,
    height: u32,
    sample_count: u32,
    row_offset: u32,
    alpha_min: f32,
    max_history_len: f32,
    clamp_sigma: f32,
    blend_to_accum: f32,
    sigma_n_sq: f32,
    sigma_z: f32,
    sigma_a_sq: f32,
    // Number of entries in `sphere_motion` (0 = nothing in the scene moved).
    motion_count: u32,
    // 1 if the camera did not move since the last frame.
    camera_still: u32,
    // Moving meshes in `sphere_motion`, from PROP_BASE.
    prop_count: u32,
    // Size of the old image in `resample_history`.
    old_width: u32,
    old_height: u32,
};

@group(0) @binding(0) var<uniform> params: TemporalUniforms;
// Stride 3 vec4<f32> per pixel: [0]=color_sum+m2, [1]=albedo_sum+depth_sum, [2]=normal_sum+mesh_id
@group(0) @binding(1) var<storage, read> raw_accum: array<vec4<f32>>;
// Stride 3 vec4<f32> per pixel: [0]=color+hist_len, [1]=normal+depth, [2]=m1+m2+mesh_id+0
@group(0) @binding(2) var<storage, read> history_prev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> history_curr: array<vec4<f32>>;
// Output in raw_accum layout for GpuDenoiser (with variance_is_ready = 1)
@group(0) @binding(4) var<storage, read_write> temporal_accum: array<vec4<f32>>;
// Per sphere: its previous minus its current centre (sphere i has mesh id i + 1).
// From PROP_BASE, four per moving mesh: its first and last material record (mesh id -(record + 1)), and
// the rows of the matrix from its current to its previous position.
@group(0) @binding(5) var<storage, read> sphere_motion: array<vec4<f32>>;

const PROP_BASE: u32 = 1024u;

struct Moved {
    pos: vec3<f32>,
    normal: vec3<f32>,
};

// Where a point of the surface `mesh_id` was in the previous frame.
fn where_before(mesh_id: f32, pos: vec3<f32>, normal: vec3<f32>) -> Moved {
    let id = i32(round(mesh_id));
    if (id > 0 && u32(id) <= params.motion_count) {
        return Moved(pos + sphere_motion[u32(id) - 1u].xyz, normal);
    }
    if (id < 0) {
        for (var i = 0u; i < params.prop_count; i = i + 1u) {
            let k = PROP_BASE + i * 4u;
            let record = f32(-id - 1);
            if (record >= sphere_motion[k].x && record <= sphere_motion[k].y) {
                let a = sphere_motion[k + 1u];
                let b = sphere_motion[k + 2u];
                let c = sphere_motion[k + 3u];
                let p = vec4<f32>(pos, 1.0);
                return Moved(
                    vec3<f32>(dot(a, p), dot(b, p), dot(c, p)),
                    vec3<f32>(dot(a.xyz, normal), dot(b.xyz, normal), dot(c.xyz, normal)),
                );
            }
        }
    }
    return Moved(pos, normal);
}

fn luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(vec3<f32>(0.0), v * inverseSqrt(l2), l2 > 1e-12);
}

// Width (GGX alpha) of a glossy surface's reflections, from the fraction of its mesh id:
// 0.2 = nearly a mirror, 0 = matte. 1 for matte surfaces.
fn lobe_width(mesh_id: f32) -> f32 {
    let roughness = 1.0 - 4.0 * clamp(mesh_id - round(mesh_id), 0.0, 0.2);
    return roughness * roughness;
}

fn pixel_ray_dir_curr(px: u32, py: u32) -> vec3<f32> {
    let s = (f32(px) + 0.5) / f32(params.width);
    let t = (f32(params.height - 1u - py) + 0.5) / f32(params.height);
    let v = params.curr_lower_left.xyz
        + params.curr_horizontal.xyz * s
        + params.curr_vertical.xyz * t
        - params.curr_origin.xyz;
    return safe_normalize(v);
}

// Project a vector `d` (either `world_pos - prev_origin` or `sky_dir`) onto prev camera.
// Returns (prev_px, prev_py, valid_flag).
fn project_to_prev(d: vec3<f32>) -> vec3<f32> {
    let center = (params.prev_lower_left.xyz - params.prev_origin.xyz)
        + 0.5 * params.prev_horizontal.xyz
        + 0.5 * params.prev_vertical.xyz;
    let denom_c = dot(center, center);
    if (denom_c <= 1e-20) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let k = dot(d, center) / denom_c;
    if (k <= 1e-6) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let h2 = max(dot(params.prev_horizontal.xyz, params.prev_horizontal.xyz), 1e-20);
    let v2 = max(dot(params.prev_vertical.xyz, params.prev_vertical.xyz), 1e-20);
    let prev_s = 0.5 + (dot(d, params.prev_horizontal.xyz) / h2) / k;
    let prev_t = 0.5 + (dot(d, params.prev_vertical.xyz) / v2) / k;
    let prev_px = prev_s * f32(params.width) - 0.5;
    let prev_py = f32(params.height) - 0.5 - prev_t * f32(params.height);
    return vec3<f32>(prev_px, prev_py, 1.0);
}

@compute @workgroup_size(8, 4, 1)
fn seed_history(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y + params.row_offset;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let p = y * params.width + x;
    let p_base = p * 3u;
    let n = f32(max(params.sample_count, 1u));
    let inv_n = 1.0 / n;

    let acc = raw_accum[p_base];
    let ad = raw_accum[p_base + 1u];
    let nm = raw_accum[p_base + 2u];

    let c = acc.xyz * inv_n;
    let depth = ad.w * inv_n;
    let normal = select(vec3<f32>(0.0), safe_normalize(nm.xyz * inv_n), depth > 0.0);
    let y_luma = luma(c);
    let sample_var = select(0.0, max(0.0, acc.w / (n - 1.0)), params.sample_count >= 2u);
    let m2 = y_luma * y_luma + sample_var;
    let hist_len = min(n, params.max_history_len);

    history_curr[p_base] = vec4<f32>(c, hist_len);
    history_curr[p_base + 1u] = vec4<f32>(normal, depth);
    history_curr[p_base + 2u] = vec4<f32>(y_luma, m2, nm.w, 0.0);
}

@compute @workgroup_size(8, 4, 1)
fn reproject_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y + params.row_offset;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let p = y * params.width + x;
    let p_base = p * 3u;
    let inv_n = 1.0 / f32(max(params.sample_count, 1u));

    let curr_acc = raw_accum[p_base];
    let curr_ad = raw_accum[p_base + 1u];
    let curr_nm = raw_accum[p_base + 2u];

    let curr_color = curr_acc.xyz * inv_n;
    let curr_albedo = curr_ad.xyz * inv_n;
    let curr_depth = curr_ad.w * inv_n;
    let curr_normal_raw = curr_nm.xyz * inv_n;
    let curr_normal = select(vec3<f32>(0.0), safe_normalize(curr_normal_raw), curr_depth > 0.0);
    let curr_mesh_id = curr_nm.w;
    // Delta specular chains (mirror/glass) bend rays non-linearly so surface-based
    // pinhole reprojection does not track reflected/refracted parallax accurately.
    // With a still camera (objects moving), the same pixel is the right history for them too.
    let is_mirrored = abs(curr_mesh_id - round(curr_mesh_id)) > 0.25;
    let is_delta_chain = params.camera_still == 0u && is_mirrored;

    let ray_dir = pixel_ray_dir_curr(x, y);
    let is_geom = curr_depth > 0.0;
    var proj_vec = ray_dir;
    var expected_prev_depth: f32 = 0.0;
    // Reflections slide over a surface as the view turns. Only average as many frames as keep
    // the reflected direction within half the lobe.
    var slide: f32 = 0.0;
    var normal_before = curr_normal;
    if (is_geom) {
        let before = where_before(curr_mesh_id, params.curr_origin.xyz + ray_dir * curr_depth, curr_normal);
        normal_before = before.normal;
        proj_vec = before.pos - params.prev_origin.xyz;
        expected_prev_depth = length(proj_vec);
        let lobe = lobe_width(curr_mesh_id);
        if (lobe < 0.99) {
            slide = 2.0 * length(proj_vec / max(expected_prev_depth, 1e-6) - ray_dir) / lobe;
        }
    }

    let proj = project_to_prev(proj_vec);
    var sum_w: f32 = 0.0;
    var sum_col = vec3<f32>(0.0);
    var sum_m1: f32 = 0.0;
    var sum_m2: f32 = 0.0;
    var sum_len: f32 = 0.0;

    if (proj.z > 0.5 && !is_delta_chain) {
        let prev_px = proj.x;
        let prev_py = proj.y;
        let x0 = i32(floor(prev_px));
        let y0 = i32(floor(prev_py));
        let fx = prev_px - f32(x0);
        let fy = prev_py - f32(y0);

        let w_i = i32(params.width);
        let h_i = i32(params.height);
        let ndotv = max(abs(dot(ray_dir, curr_normal)), 0.1);
        let depth_tol = expected_prev_depth * clamp(0.05 / ndotv, 0.05, 0.35) + 1e-3;

        for (var dy: i32 = 0; dy <= 1; dy = dy + 1) {
            let qy = y0 + dy;
            if (qy < 0 || qy >= h_i) { continue; }
            let wy = select(1.0 - fy, fy, dy == 1);
            for (var dx: i32 = 0; dx <= 1; dx = dx + 1) {
                let qx = x0 + dx;
                if (qx < 0 || qx >= w_i) { continue; }
                let wx = select(1.0 - fx, fx, dx == 1);
                let w_bilin = wx * wy;
                if (w_bilin <= 1e-6) { continue; }

                let q_base = (u32(qy) * params.width + u32(qx)) * 3u;
                let h0 = history_prev[q_base];
                if (h0.w <= 0.0) { continue; }
                let h1 = history_prev[q_base + 1u];
                let h2 = history_prev[q_base + 2u];

                // Things seen in glass or mirrors only mix with the same: sky behind a mirror
                // ball must not inherit the ball's reflection of the sky.
                if (is_mirrored != (abs(h2.z - round(h2.z)) > 0.25)) { continue; }

                let prev_is_geom = h1.w > 0.0;
                if (is_geom != prev_is_geom && !is_mirrored) { continue; }

                if (is_geom && !is_mirrored) {
                    if (abs(curr_mesh_id - h2.z) > 0.5) { continue; }
                    if (dot(normal_before, h1.xyz) < 0.8) { continue; }
                    if (abs(expected_prev_depth - h1.w) > depth_tol) { continue; }
                }

                sum_w = sum_w + w_bilin;
                sum_col = sum_col + h0.xyz * w_bilin;
                sum_len = sum_len + h0.w * w_bilin;
                sum_m1 = sum_m1 + h2.x * w_bilin;
                sum_m2 = sum_m2 + h2.y * w_bilin;
            }
        }
    }

    // 3x3 bilateral spatial neighborhood (used for disoccluded variance fallback & optional clamping)
    var nb_w: f32 = 0.0;
    var nb_y: f32 = 0.0;
    var nb_y2: f32 = 0.0;
    var nb_c = vec3<f32>(0.0);
    var nb_c2 = vec3<f32>(0.0);

    let need_spatial = (sum_w <= 1e-4) || ((sum_len / max(sum_w, 1e-6)) < 3.5) || (params.clamp_sigma > 0.0);
    if (need_spatial) {
        let w_i = i32(params.width);
        let h_i = i32(params.height);
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            let qy = i32(y) + dy;
            if (qy < 0 || qy >= h_i) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let qx = i32(x) + dx;
                if (qx < 0 || qx >= w_i) { continue; }
                let q_base = (u32(qy) * params.width + u32(qx)) * 3u;
                var w_edge: f32 = 1.0;
                if (dx != 0 || dy != 0) {
                    let qad = raw_accum[q_base + 1u] * inv_n;
                    let qn = raw_accum[q_base + 2u].xyz * inv_n;
                    let dn = curr_normal_raw - qn;
                    let wn = exp(-dot(dn, dn) / params.sigma_n_sq);
                    let dz = abs(curr_depth - qad.w);
                    let wz = exp(-dz / (params.sigma_z * (0.05 * curr_depth + 1e-4)));
                    let da = curr_albedo - qad.xyz;
                    let wa = exp(-dot(da, da) / params.sigma_a_sq);
                    w_edge = wn * wz * wa;
                }
                let cq = raw_accum[q_base].xyz * inv_n;
                let lq = luma(cq);
                nb_w = nb_w + w_edge;
                nb_y = nb_y + w_edge * lq;
                nb_y2 = nb_y2 + w_edge * lq * lq;
                if (params.clamp_sigma > 0.0) {
                    nb_c = nb_c + w_edge * cq;
                    nb_c2 = nb_c2 + w_edge * cq * cq;
                }
            }
        }
    }

    let mean_y = nb_y / max(nb_w, 1e-6);
    let mean_y2 = nb_y2 / max(nb_w, 1e-6);
    var spatial_var = max(0.0, mean_y2 - mean_y * mean_y);
    if (params.sample_count >= 2u) {
        let denom = f32(params.sample_count) * f32(params.sample_count - 1u);
        spatial_var = max(0.0, curr_acc.w / denom);
    }

    let curr_luma = luma(curr_color);
    var out_color = curr_color;
    var out_m1 = curr_luma;
    var out_m2 = curr_luma * curr_luma;
    var out_len: f32 = 1.0;
    var out_var = spatial_var;

    if (sum_w > 1e-4) {
        var hist_color = sum_col / sum_w;
        let hist_len = sum_len / sum_w;
        let hist_m1 = sum_m1 / sum_w;
        let hist_m2 = sum_m2 / sum_w;

        if (params.clamp_sigma > 0.0 && nb_w > 1e-4) {
            let mean_c = nb_c / nb_w;
            let var_c = max(vec3<f32>(0.0), nb_c2 / nb_w - mean_c * mean_c);
            let std_c = sqrt(var_c) * params.clamp_sigma + abs(mean_c) * 0.01 + vec3<f32>(1e-4);
            hist_color = clamp(hist_color, max(vec3<f32>(0.0), mean_c - std_c), mean_c + std_c);
        }

        out_len = min(hist_len + 1.0, min(params.max_history_len, max(1.0, 1.0 / max(slide, 1e-4))));
        let alpha = min(1.0, max(max(1.0 / out_len, params.alpha_min), slide));
        out_color = mix(hist_color, curr_color, alpha);
        out_m1 = mix(hist_m1, curr_luma, alpha);
        out_m2 = mix(hist_m2, curr_luma * curr_luma, alpha);

        let temp_var = max(0.0, out_m2 - out_m1 * out_m1);
        let eff_n = min(out_len, 1.0 / max(params.alpha_min, 1e-4));
        let scaled_temp_var = temp_var / max(min(eff_n, 4.0), 1.0);
        if (out_len < 4.0) {
            let w_t = clamp((out_len - 1.0) / 3.0, 0.0, 1.0);
            out_var = mix(spatial_var, scaled_temp_var, w_t);
        } else {
            out_var = scaled_temp_var;
        }
    }

    history_curr[p_base] = vec4<f32>(out_color, out_len);
    history_curr[p_base + 1u] = vec4<f32>(curr_normal, curr_depth);
    history_curr[p_base + 2u] = vec4<f32>(out_m1, out_m2, curr_mesh_id, 0.0);

    temporal_accum[p_base] = vec4<f32>(out_color, out_var);
    temporal_accum[p_base + 1u] = vec4<f32>(curr_albedo, curr_depth);
    temporal_accum[p_base + 2u] = vec4<f32>(curr_normal_raw, 0.0);
}

@compute @workgroup_size(8, 4, 1)
fn transition_still(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y + params.row_offset;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let p = y * params.width + x;
    let p_base = p * 3u;
    let n = f32(max(params.sample_count, 1u));
    let inv_n = 1.0 / n;

    let acc = raw_accum[p_base];
    let ad = raw_accum[p_base + 1u];
    let nm = raw_accum[p_base + 2u];

    let prog_color = acc.xyz * inv_n;
    let prog_var = select(0.0, max(0.0, acc.w / (n * (n - 1.0))), params.sample_count >= 2u);
    let curr_albedo = ad.xyz * inv_n;
    let curr_depth = ad.w * inv_n;
    let curr_normal_raw = nm.xyz * inv_n;

    let h0 = history_prev[p_base];
    let h1 = history_prev[p_base + 1u];
    let h2 = history_prev[p_base + 2u];

    var out_color = prog_color;
    var out_var = prog_var;
    let surface_ok = (curr_depth > 0.0) == (h1.w > 0.0);
    let geom_ok = (curr_depth <= 0.0)
        || (dot(safe_normalize(curr_normal_raw), h1.xyz) >= 0.7
            && abs(curr_depth - h1.w) <= max(curr_depth, h1.w) * 0.2 + 1e-3);
    if (h0.w > 0.0 && surface_ok && geom_ok) {
        let hist_var = max(0.0, h2.y - h2.x * h2.x) * params.alpha_min;
        let t = clamp(params.blend_to_accum, 0.0, 1.0);
        out_color = mix(h0.xyz, prog_color, t);
        out_var = mix(hist_var, prog_var, t);
    }

    temporal_accum[p_base] = vec4<f32>(out_color, out_var);
    temporal_accum[p_base + 1u] = vec4<f32>(curr_albedo, curr_depth);
    temporal_accum[p_base + 2u] = vec4<f32>(curr_normal_raw, 0.0);
}

// ---- Temporal anti-aliasing of the denoised image ----
// Runs with other buffers at the same bindings: history_prev / history_curr hold one vec4 per
// pixel (the resolved image), temporal_accum is the denoiser's output (only read here).
//
// The pass above averages lighting per surface, so pixels on outlines, whose single ray hits
// another surface every frame, never build up history. Here the finished image is averaged
// instead, whatever the ray hit, and history is only limited to colours seen nearby.

const TAA_ALPHA: f32 = 0.2;
const TAA_SIGMA: f32 = 0.7;

// Compressing bright values keeps single highlights from flickering.
fn taa_compress(c: vec3<f32>) -> vec3<f32> {
    let m = max(c, vec3<f32>(0.0));
    return m / (1.0 + luma(m));
}

fn taa_expand(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - luma(c), 1e-4);
}

fn to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.25 * c.x + 0.5 * c.y + 0.25 * c.z, 0.5 * (c.x - c.z), 0.5 * c.y - 0.25 * (c.x + c.z));
}

fn from_ycocg(c: vec3<f32>) -> vec3<f32> {
    let t = c.x - c.z;
    return vec3<f32>(t + c.y, c.x + c.z, t - c.y);
}

fn cubic_weights(f: f32) -> vec4<f32> {
    // Catmull-Rom: resampling the history every frame must not blur it.
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4<f32>(
        -0.5 * f3 + f2 - 0.5 * f,
        1.5 * f3 - 2.5 * f2 + 1.0,
        -1.5 * f3 + 2.0 * f2 + 0.5 * f,
        0.5 * f3 - 0.5 * f2,
    );
}

@compute @workgroup_size(8, 4, 1)
fn resolve_taa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y + params.row_offset;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let p = y * params.width + x;
    let size = vec2<i32>(i32(params.width), i32(params.height));
    var current = to_ycocg(taa_compress(temporal_accum[p].xyz));
    var lowest = vec3<f32>(1e30);
    var highest = vec3<f32>(-1e30);

    // Colours nearby, and the nearest surface nearby: outlines move with what is in front.
    var mean = vec3<f32>(0.0);
    var square = vec3<f32>(0.0);
    var front = vec2<i32>(i32(x), i32(y));
    var front_depth = 1e30;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let q = clamp(vec2<i32>(i32(x) + dx, i32(y) + dy), vec2<i32>(0), size - 1);
            let qi = u32(q.y) * params.width + u32(q.x);
            let c = to_ycocg(taa_compress(temporal_accum[qi].xyz));
            mean = mean + c;
            square = square + c * c;
            if (dx != 0 || dy != 0) {
                lowest = min(lowest, c);
                highest = max(highest, c);
            }
            let depth = raw_accum[qi * 3u + 1u].w;
            if (depth > 0.0 && depth < front_depth) {
                front_depth = depth;
                front = q;
            }
        }
    }
    mean = mean / 9.0;
    let spread = sqrt(max(square / 9.0 - mean * mean, vec3<f32>(0.0))) * TAA_SIGMA;

    // Behind glass, single pixels stand out where a ray happened to bounce around inside.
    let own_id = raw_accum[p * 3u + 2u].w;
    if (abs(own_id - round(own_id)) > 0.25) {
        current = clamp(current, lowest, highest);
    }

    let front_dir = pixel_ray_dir_curr(u32(front.x), u32(front.y));
    var to_point = front_dir;
    if (front_depth < 1e30) {
        let world = params.curr_origin.xyz + front_dir * front_depth / f32(max(params.sample_count, 1u));
        let id = raw_accum[(u32(front.y) * params.width + u32(front.x)) * 3u + 2u].w;
        to_point = where_before(id, world, front_dir).pos - params.prev_origin.xyz;
    }
    let proj = project_to_prev(to_point);
    let prev = vec2<f32>(f32(x), f32(y)) + proj.xy - vec2<f32>(front);

    var result = current;
    let inside = all(prev >= vec2<f32>(-0.5)) && all(prev <= vec2<f32>(size) - 0.5);
    if (proj.z > 0.5 && inside) {
        let base = floor(prev);
        let wx = cubic_weights(prev.x - base.x);
        let wy = cubic_weights(prev.y - base.y);
        var sum = vec3<f32>(0.0);
        var weight = 0.0;
        for (var j: i32 = 0; j < 4; j = j + 1) {
            for (var i: i32 = 0; i < 4; i = i + 1) {
                let q = clamp(vec2<i32>(base) + vec2<i32>(i - 1, j - 1), vec2<i32>(0), size - 1);
                let h = history_prev[u32(q.y) * params.width + u32(q.x)];
                let w = wx[i] * wy[j] * h.w;
                sum = sum + to_ycocg(taa_compress(h.xyz)) * w;
                weight = weight + w;
            }
        }
        if (weight > 0.5) {
            let history = clamp(sum / weight, mean - spread, mean + spread);
            result = mix(history, current, max(TAA_ALPHA, params.blend_to_accum));
        }
    }
    history_curr[p] = vec4<f32>(taa_expand(clamp(from_ycocg(result), vec3<f32>(0.0), vec3<f32>(0.9999))), 1.0);
}

// ---- Carrying the picture over to another resolution ----
// Bindings: raw_accum is the old accumulation (`sample_count` samples), history_prev the old
// displayed image (one vec4 per pixel), history_curr the new history and temporal_accum the new
// anti-aliasing history.

@compute @workgroup_size(8, 4, 1)
fn resample_history(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y + params.row_offset;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let old = vec2<i32>(i32(params.old_width), i32(params.old_height));
    let at = (vec2<f32>(f32(x), f32(y)) + 0.5) * vec2<f32>(old) / vec2<f32>(f32(params.width), f32(params.height));
    let corner = floor(at - 0.5);
    let f = at - 0.5 - corner;
    var color = vec3<f32>(0.0);
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let d = vec2<i32>(i & 1, i >> 1u);
        let q = clamp(vec2<i32>(corner) + d, vec2<i32>(0), old - 1);
        let w = select(1.0 - f.x, f.x, d.x == 1) * select(1.0 - f.y, f.y, d.y == 1);
        color = color + history_prev[u32(q.y) * params.old_width + u32(q.x)].xyz * w;
    }
    // What the pixel shows can't be averaged: take the nearest one's.
    let nearest = clamp(vec2<i32>(at), vec2<i32>(0), old - 1);
    let o = (u32(nearest.y) * params.old_width + u32(nearest.x)) * 3u;
    let inv_n = 1.0 / f32(max(params.sample_count, 1u));
    let depth = raw_accum[o + 1u].w * inv_n;
    let normal = select(vec3<f32>(0.0), safe_normalize(raw_accum[o + 2u].xyz), depth > 0.0);
    let brightness = luma(color);

    let p = y * params.width + x;
    history_curr[p * 3u] = vec4<f32>(color, min(f32(params.sample_count), params.max_history_len));
    history_curr[p * 3u + 1u] = vec4<f32>(normal, depth);
    history_curr[p * 3u + 2u] = vec4<f32>(brightness, brightness * brightness, raw_accum[o + 2u].w, 0.0);
    temporal_accum[p] = vec4<f32>(color, 1.0);
}
