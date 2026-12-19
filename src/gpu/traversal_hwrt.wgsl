// Hardware ray tracing traversal using wgpu experimental ray queries (`enable wgpu_ray_query`).
// Appended to `pathtracer.wgsl` only when `TraversalMode::HardwareRt` is active so the
// default shader does not require `Features::EXPERIMENTAL_RAY_QUERY`.

@group(0) @binding(1) var tlas: acceleration_structure;

fn hit_scene(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    if (debug_brute_force()) {
        return hit_spheres_brute(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    let tmax_c = min(t_max, 1e20);
    if ((params.sphere_count == 0u && params.tri_count == 0u) || t_min < 0.0 || tmax_c <= t_min) {
        return Hit(tmax_c, EMPTY_NODE, 0.0, 0.0);
    }

    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(0u, 0xffu, t_min, tmax_c, origin, unit_dir));
    var best_t = tmax_c;

    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == RAY_QUERY_INTERSECTION_AABB) {
            let si = cand.primitive_index;
            if (si == ignore_idx) {
                continue;
            }
            let t = hit_sphere(spheres[si].center_radius, origin, unit_dir, t_min, best_t);
            if (t > 0.0) {
                rayQueryGenerateIntersection(&rq, t);
                best_t = t;
            }
        } else if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
            let ti = select(0u, ALPHA_TRI_OFFSET, cand.geometry_index != 0u) + cand.primitive_index;
            let prim_id = ti | PRIM_TRI_BIT;
            if (prim_id == ignore_idx) {
                continue;
            }
            let b0 = 1.0 - cand.barycentrics.x - cand.barycentrics.y;
            let b1 = cand.barycentrics.x;
            let is_alpha = HAS_ALPHA && ti >= ALPHA_TRI_START && ti < EMISSIVE_TRI_START;
            if (!is_alpha || alpha_pass(ti, b0, b1)) {
                rayQueryConfirmIntersection(&rq);
                best_t = min(best_t, cand.t);
            }
        }
    }

    let comm = rayQueryGetCommittedIntersection(&rq);
    if (comm.kind == RAY_QUERY_INTERSECTION_GENERATED) {
        return Hit(comm.t, comm.primitive_index, 0.0, 0.0);
    }
    if (comm.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
        let ti = select(0u, ALPHA_TRI_OFFSET, comm.geometry_index != 0u) + comm.primitive_index;
        let b0 = 1.0 - comm.barycentrics.x - comm.barycentrics.y;
        let b1 = comm.barycentrics.x;
        return Hit(comm.t, ti | PRIM_TRI_BIT, b0, b1);
    }
    return Hit(tmax_c, EMPTY_NODE, 0.0, 0.0);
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
    let tmax_c = min(t_max, 1e20);
    if ((params.sphere_count == 0u && params.tri_count == 0u) || t_min < 0.0 || tmax_c <= t_min) {
        return false;
    }

    var rq: ray_query;
    // RAY_FLAG_TERMINATE_ON_FIRST_HIT = 0x4u
    rayQueryInitialize(&rq, tlas, RayDesc(0x4u, 0xffu, t_min, tmax_c, origin, unit_dir));
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == RAY_QUERY_INTERSECTION_AABB) {
            let si = cand.primitive_index;
            if (si == ignore1 || si == ignore2) {
                continue;
            }
            let t = hit_sphere(spheres[si].center_radius, origin, unit_dir, t_min, tmax_c);
            if (t > 0.0) {
                rayQueryGenerateIntersection(&rq, t);
                rayQueryTerminate(&rq);
            }
        } else if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
            let ti = select(0u, ALPHA_TRI_OFFSET, cand.geometry_index != 0u) + cand.primitive_index;
            let prim_id = ti | PRIM_TRI_BIT;
            if (prim_id == ignore1 || prim_id == ignore2) {
                continue;
            }
            let b0 = 1.0 - cand.barycentrics.x - cand.barycentrics.y;
            let b1 = cand.barycentrics.x;
            let is_alpha = HAS_ALPHA && ti >= ALPHA_TRI_START && ti < EMISSIVE_TRI_START;
            if (!is_alpha || alpha_pass(ti, b0, b1)) {
                rayQueryConfirmIntersection(&rq);
                rayQueryTerminate(&rq);
            }
        }
    }

    let comm = rayQueryGetCommittedIntersection(&rq);
    return comm.kind != RAY_QUERY_INTERSECTION_NONE;
}
