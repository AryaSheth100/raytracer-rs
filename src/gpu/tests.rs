use super::*;
use crate::hdr::EnvMap;
use crate::rng::Rng;
use crate::scene::{
    cornell_camera, cornell_diffuse_scene, cornell_mesh_camera, cornell_mesh_scene,
    cornell_scene, demo_camera, demo_scene, diffuse_env_camera, diffuse_env_scene,
    field_camera, field_scene, materials_camera, materials_scene, render_cpu, AccelMode,
    Ray, TriAttrib, TriGeom,
};
use crate::vec3::{Point, Vec3};
use std::path::Path;
use std::sync::Arc;

fn safe_inv_dir_f32(d: [f32; 3]) -> [f32; 3] {
    let f = |x: f32| {
        if x.abs() < 1e-30 {
            if x < 0.0 { -1e30 } else { 1e30 }
        } else {
            1.0 / x
        }
    };
    [f(d[0]), f(d[1]), f(d[2])]
}

fn hit_aabb_f32(
    box_min: [f32; 3],
    box_max: [f32; 3],
    origin: [f32; 3],
    inv: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> f32 {
    let mut t_enter = t_min;
    let mut t_exit = t_max;
    for a in 0..3 {
        let t0 = (box_min[a] - origin[a]) * inv[a];
        let t1 = (box_max[a] - origin[a]) * inv[a];
        t_enter = t_enter.max(t0.min(t1));
        t_exit = t_exit.min(t0.max(t1));
    }
    if t_enter <= t_exit { t_enter } else { 1e30 }
}

fn hit_sphere_f32(
    center_radius: [f32; 4],
    origin: [f32; 3],
    unit_dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let oc = [
        origin[0] - center_radius[0],
        origin[1] - center_radius[1],
        origin[2] - center_radius[2],
    ];
    let r = center_radius[3];
    let half_b = oc[0] * unit_dir[0] + oc[1] * unit_dir[1] + oc[2] * unit_dir[2];
    let f_perp = [
        oc[0] - half_b * unit_dir[0],
        oc[1] - half_b * unit_dir[1],
        oc[2] - half_b * unit_dir[2],
    ];
    let disc = r * r - (f_perp[0] * f_perp[0] + f_perp[1] * f_perp[1] + f_perp[2] * f_perp[2]);
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let sign_b = if half_b >= 0.0 { 1.0f32 } else { -1.0f32 };
    let q = -half_b - sign_b * sqrt_d;
    if q == 0.0 {
        return None;
    }
    let c = (oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2]) - r * r;
    let r0 = c / q;
    let r1 = q;
    let t_near = r0.min(r1);
    let t_far = r0.max(r1);
    if t_near > t_min && t_near < t_max {
        return Some(t_near);
    }
    if t_far > t_min && t_far < t_max {
        return Some(t_far);
    }
    None
}

fn hit_tri_woop_f32(
    tri: &GpuTriGeom,
    origin: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let ad = [dir[0].abs(), dir[1].abs(), dir[2].abs()];
    let kz = if ad[0] > ad[1] && ad[0] > ad[2] {
        0
    } else if ad[1] > ad[2] {
        1
    } else {
        2
    };
    let mut kx = (kz + 1) % 3;
    let mut ky = (kx + 1) % 3;
    if dir[kz] < 0.0 {
        std::mem::swap(&mut kx, &mut ky);
    }
    let sz = 1.0 / dir[kz];
    let sx = dir[kx] * sz;
    let sy = dir[ky] * sz;

    let a = [tri.p0x - origin[0], tri.p0y - origin[1], tri.p0z - origin[2]];
    let b = [tri.p1x - origin[0], tri.p1y - origin[1], tri.p1z - origin[2]];
    let c = [tri.p2x - origin[0], tri.p2y - origin[1], tri.p2z - origin[2]];

    let ax = a[kx] - sx * a[kz];
    let ay = a[ky] - sy * a[kz];
    let bx = b[kx] - sx * b[kz];
    let by = b[ky] - sy * b[kz];
    let cx = c[kx] - sx * c[kz];
    let cy = c[ky] - sy * c[kz];

    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;
    if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
        return None;
    }
    let det = u + v + w;
    if det == 0.0 {
        return None;
    }
    let t_s = u * sz * a[kz] + v * sz * b[kz] + w * sz * c[kz];
    if det > 0.0 {
        if t_s <= t_min * det || t_s >= t_max * det {
            return None;
        }
    } else if t_s >= t_min * det || t_s <= t_max * det {
        return None;
    }
    Some(t_s / det)
}

fn hit_flat_bvh(
    flat: &FlattenedBvh,
    origin: [f32; 3],
    unit_dir: [f32; 3],
    t_min: f32,
) -> Option<(f32, u32)> {
    if (flat.spheres.is_empty() && flat.tri_geoms.is_empty()) || flat.root == EMPTY_CHILD {
        return None;
    }
    let mut closest = 1e20f32;
    let mut best_idx = EMPTY_CHILD;

    let test_leaf_cpu = |leaf_ref: u32, closest: &mut f32, best_idx: &mut u32| {
        if (leaf_ref & MIXED_LEAF_BIT) == 0 {
            let is_tri = (leaf_ref & LEAF_TRI_BIT) != 0;
            let count = ((leaf_ref >> 26) & 7) + 1;
            let base = leaf_ref & 0x03FF_FFFF;
            if !is_tri {
                for si in base..(base + count) {
                    if let Some(t) = hit_sphere_f32(
                        flat.spheres[si as usize].center_radius,
                        origin,
                        unit_dir,
                        t_min,
                        *closest,
                    ) {
                        *closest = t;
                        *best_idx = si;
                    }
                }
            } else {
                for ti in base..(base + count) {
                    if let Some(t) = hit_tri_woop_f32(
                        &flat.tri_geoms[ti as usize],
                        origin,
                        unit_dir,
                        t_min,
                        *closest,
                    ) {
                        *closest = t;
                        *best_idx = ti | PRIM_TRI_BIT;
                    }
                }
            }
            return;
        }
        let leaf_idx = leaf_ref & 0x3FFF_FFFF;
        let start = flat.bvh_indices[leaf_idx as usize * 2] + flat.prim_order_offset;
        let count = flat.bvh_indices[leaf_idx as usize * 2 + 1];
        for i in start..(start + count) {
            let k = flat.bvh_indices[i as usize];
            let prim_id = k & !PRIM_ALPHA_BIT;
            if (k & PRIM_TRI_BIT) == 0 {
                if let Some(t) = hit_sphere_f32(
                    flat.spheres[k as usize].center_radius,
                    origin,
                    unit_dir,
                    t_min,
                    *closest,
                ) {
                    *closest = t;
                    *best_idx = k;
                }
            } else {
                let ti = (k & PRIM_INDEX_MASK) as usize;
                if let Some(t) =
                    hit_tri_woop_f32(&flat.tri_geoms[ti], origin, unit_dir, t_min, *closest)
                {
                    *closest = t;
                    *best_idx = prim_id;
                }
            }
        }
    };

    if (flat.root & LEAF_BIT) != 0 {
        test_leaf_cpu(flat.root, &mut closest, &mut best_idx);
        return (best_idx != EMPTY_CHILD).then_some((closest, best_idx));
    }

    let inv = safe_inv_dir_f32(unit_dir);
    let mut stack_node = [0u32; 64];
    let mut stack_t = [0.0f32; 64];
    let mut sp = 0usize;
    let mut cur = flat.root;

    loop {
        let node = &flat.nodes[cur as usize];
        let t_l = hit_aabb_f32(node.left_min, node.left_max, origin, inv, t_min, closest);
        let t_r = hit_aabb_f32(node.right_min, node.right_max, origin, inv, t_min, closest);
        let mut hit_l = t_l <= closest;
        let mut hit_r = t_r <= closest;

        if hit_l && (node.left_child & LEAF_BIT) != 0 {
            test_leaf_cpu(node.left_child, &mut closest, &mut best_idx);
            hit_l = false;
        }
        if hit_r && (node.right_child & LEAF_BIT) != 0 {
            test_leaf_cpu(node.right_child, &mut closest, &mut best_idx);
            hit_r = false;
        }

        hit_l = hit_l && t_l <= closest;
        hit_r = hit_r && t_r <= closest;

        if hit_l && hit_r {
            if t_l <= t_r {
                stack_node[sp] = node.right_child;
                stack_t[sp] = t_r;
                sp += 1;
                cur = node.left_child;
            } else {
                stack_node[sp] = node.left_child;
                stack_t[sp] = t_l;
                sp += 1;
                cur = node.right_child;
            }
        } else if hit_l {
            cur = node.left_child;
        } else if hit_r {
            cur = node.right_child;
        } else {
            let mut found = false;
            while sp > 0 {
                sp -= 1;
                if stack_t[sp] <= closest {
                    cur = stack_node[sp];
                    found = true;
                    break;
                }
            }
            if !found {
                break;
            }
        }
    }

    (best_idx != EMPTY_CHILD).then_some((closest, best_idx))
}

/// Regression: the default path-tracing kernel must not contain any workgroup barrier
/// or workgroup memory. The barrier-based ray-count reduction hung AMD RDNA4 under
/// Chrome/D3D12 (DXGI_ERROR_DEVICE_HUNG) even at 1 spp with 1 bounce.
#[test]
fn default_pathtracer_kernel_is_barrier_free() {
    let base = include_str!("pathtracer.wgsl");
    let sw = include_str!("traversal_sw.wgsl");
    let hw = include_str!("traversal_hwrt.wgsl");
    for (name, src) in [
        ("pathtracer.wgsl", base),
        ("traversal_sw.wgsl", sw),
        ("traversal_hwrt.wgsl", hw),
        ("per-thread", ray_count_wgsl(RayCountMode::PerThreadAtomic)),
        ("off", ray_count_wgsl(RayCountMode::Off)),
    ] {
        assert!(!src.contains("workgroupBarrier"), "{name} contains a barrier");
        assert!(!src.contains("var<workgroup>"), "{name} uses workgroup memory");
    }
    assert!(!base.contains("wgpu_ray_query") && !sw.contains("wgpu_ray_query"));
    assert_eq!(current_ray_count_mode(), RayCountMode::PerThreadAtomic);
    assert_eq!(traversal_mode(), TraversalMode::Flat, "native default traversal");
    // The diagnostics-only variant still has it, so it can confirm the root cause.
    assert!(ray_count_wgsl(RayCountMode::WorkgroupReduce).contains("workgroupBarrier"));
}

/// The threaded (skip-pointer) list must be an exact re-encoding of the BVH:
/// structurally (miss pointers, leaves once, nested boxes) and functionally (for any
/// ray it reaches exactly the leaves a recursive descent reaches).
#[test]
fn threaded_bvh_matches_tree_traversal() {
    fn slab(bmin: [f32; 3], bmax: [f32; 3], o: [f32; 3], inv: [f32; 3]) -> bool {
        let mut t0 = 0.0f32;
        let mut t1 = f32::INFINITY;
        for a in 0..3 {
            let (mut lo, mut hi) = ((bmin[a] - o[a]) * inv[a], (bmax[a] - o[a]) * inv[a]);
            if lo > hi {
                std::mem::swap(&mut lo, &mut hi);
            }
            t0 = t0.max(lo);
            t1 = t1.min(hi);
        }
        t0 <= t1
    }
    fn descend(
        nodes: &[GpuBvhNode],
        r: u32,
        o: [f32; 3],
        inv: [f32; 3],
        out: &mut Vec<u32>,
    ) {
        if (r & LEAF_BIT) != 0 {
            out.push(r);
            return;
        }
        let n = &nodes[r as usize];
        if slab(n.left_min, n.left_max, o, inv) {
            descend(nodes, n.left_child, o, inv, out);
        }
        if slab(n.right_min, n.right_max, o, inv) {
            descend(nodes, n.right_child, o, inv, out);
        }
    }

    let mut scene = field_scene(800, 3, AccelMode::Bvh2);
    let mut rng_t = Rng::new(42);
    let mat = Material::Lambertian { albedo: Color::new(0.5, 0.5, 0.5) };
    let (mut geoms, mut attribs) = (Vec::new(), Vec::new());
    for _ in 0..1500 {
        let c = Point::new(rng_t.range(-12.0, 12.0), rng_t.range(0.1, 6.0), rng_t.range(-12.0, 12.0));
        let e1 = Vec3::new(rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0));
        let e2 = Vec3::new(rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0));
        geoms.push(TriGeom { p0: c, p1: c + e1, p2: c + e2 });
        attribs.push(TriAttrib::flat(mat));
    }
    scene = Scene::with_prims(scene.spheres, geoms, attribs, Vec::new(), Vec::new(), true, AccelMode::Bvh2);
    let flat = flatten_scene_bvh(&scene, false);
    let (lists, len) = build_threaded_orders(&flat.nodes, flat.root, usize::MAX);
    assert_eq!(lists.len(), THREADED_ORDERS * len as usize);
    assert_eq!(build_threaded_orders(&flat.nodes, flat.root, 1000).1, 0, "too big: one list only");
    for (order, list) in lists.chunks(len as usize).enumerate() {
    let th = build_threaded(&flat.nodes, flat.root, order);
    // In the combined array, links are shifted to this list, or leave all of them.
    for (e, c) in th.iter().zip(list) {
        let link = if e.miss == len { lists.len() as u32 } else { e.miss + order as u32 * len };
        assert_eq!((c.leaf, c.miss, c.bmin), (e.leaf, link, e.bmin));
    }

    // Structure: one entry per inner node + one per leaf; miss pointers move forward
    // and equal the end of the subtree; root miss is the end of the list.
    assert_eq!(th.len(), 2 * flat.nodes.len() + 1);
    assert_eq!(th[0].miss as usize, th.len());
    let mut leaves_tree = Vec::new();
    fn all_leaves(nodes: &[GpuBvhNode], r: u32, out: &mut Vec<u32>) {
        if (r & LEAF_BIT) != 0 {
            out.push(r);
        } else {
            all_leaves(nodes, nodes[r as usize].left_child, out);
            all_leaves(nodes, nodes[r as usize].right_child, out);
        }
    }
    all_leaves(&flat.nodes, flat.root, &mut leaves_tree);
    let mut leaves_th: Vec<u32> = th.iter().filter(|e| e.leaf != 0).map(|e| e.leaf).collect();
    leaves_th.sort_unstable();
    leaves_tree.sort_unstable();
    assert_eq!(leaves_th, leaves_tree, "same leaves in every order");
    for (i, e) in th.iter().enumerate() {
        assert!(e.miss as usize > i && e.miss as usize <= th.len());
        if e.leaf == 0 {
            // The child nearer to rays of this direction comes first.
            let (n, f) = (th[i + 1], th[th[i + 1].miss as usize]);
            let (axis, sign) = (order / 2, if order % 2 == 0 { 1.0 } else { -1.0 });
            assert!((n.bmin[axis] + n.bmax[axis]) * sign <= (f.bmin[axis] + f.bmax[axis]) * sign);
            // Children of an inner entry start at i+1 and lie inside its box.
            let c = th[i + 1];
            for a in 0..3 {
                assert!(c.bmin[a] >= e.bmin[a] && c.bmax[a] <= e.bmax[a]);
            }
        }
    }

    // Function: threaded walk reaches exactly the leaves a recursive descent reaches.
    let mut rng = Rng::new(9);
    for _ in 0..3000 {
        let o = [rng.range(-15.0, 15.0) as f32, rng.range(0.0, 8.0) as f32, rng.range(-15.0, 15.0) as f32];
        let d = rng.unit_vector();
        let inv = [1.0 / d.x as f32, 1.0 / d.y as f32, 1.0 / d.z as f32];
        let mut want = Vec::new();
        let root = &flat.nodes[flat.root as usize];
        let rmin = [0, 1, 2].map(|a| root.left_min[a].min(root.right_min[a]));
        let rmax = [0, 1, 2].map(|a| root.left_max[a].max(root.right_max[a]));
        if slab(rmin, rmax, o, inv) {
            descend(&flat.nodes, flat.root, o, inv, &mut want);
        }
        let mut got = Vec::new();
        let mut i = 0usize;
        while i < th.len() {
            let e = th[i];
            let mut next = e.miss as usize;
            if slab(e.bmin, e.bmax, o, inv) {
                if e.leaf != 0 {
                    got.push(e.leaf);
                } else {
                    next = i + 1;
                }
            }
            i = next.max(i + 1);
        }
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want);
    }
    }
}

#[test]
fn gpu_stack_size_covers_bvh_depth() {
    assert_eq!(stack_size_for_depth(0), MIN_STACK_SIZE);
    assert_eq!(stack_size_for_depth(30), 32);
    assert_eq!(stack_size_for_depth(33), 40);
    assert_eq!(stack_size_for_depth(1000), MAX_STACK_SIZE);

    let empty = Scene::with_accel(vec![], true, AccelMode::Bvh2);
    let flat = flatten_scene_bvh(&empty, false);
    assert_eq!(gpu_bvh_inner_depth(&flat.nodes, flat.root), 0);

    // The inner-node depth must bound the live stack entries of a real traversal:
    // simulate near-child-first traversal with every child "hit" and track the peak.
    let scene = field_scene(3000, 5, AccelMode::Bvh2);
    let flat = flatten_scene_bvh(&scene, false);
    let depth = gpu_bvh_inner_depth(&flat.nodes, flat.root);
    assert!(depth > 0);
    let mut stack: Vec<u32> = Vec::new();
    let mut peak = 0usize;
    let mut cur = flat.root;
    loop {
        let node = &flat.nodes[cur as usize];
        let l_inner = (node.left_child & LEAF_BIT) == 0;
        let r_inner = (node.right_child & LEAF_BIT) == 0;
        let next = match (l_inner, r_inner) {
            (true, true) => {
                stack.push(node.right_child);
                peak = peak.max(stack.len());
                Some(node.left_child)
            }
            (true, false) => Some(node.left_child),
            (false, true) => Some(node.right_child),
            (false, false) => None,
        };
        cur = match next {
            Some(n) => n,
            None => match stack.pop() {
                Some(n) => n,
                None => break,
            },
        };
    }
    assert!(
        peak as u32 <= depth && depth <= stack_size_for_depth(depth),
        "peak stack {peak} must fit in inner depth {depth}"
    );
}

#[test]
fn flattened_bvh_matches_brute_force() {
    let empty = Scene::with_accel(vec![], true, AccelMode::Bvh2);
    let flat_empty = flatten_scene_bvh(&empty, false);
    assert_eq!(flat_empty.root, EMPTY_CHILD);
    assert!(hit_flat_bvh(&flat_empty, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001).is_none());

    let single = Scene::with_accel(
        vec![Sphere {
            center: Vec3::new(0.0, 0.0, -5.0),
            radius: 1.0,
            material: Material::Dielectric { ior: 1.5, roughness: 0.0, dispersion: 0.0, absorption: [0.0; 3] },
        }],
        true,
        AccelMode::Bvh2,
    );
    let flat_single = flatten_scene_bvh(&single, false);
    assert_ne!(flat_single.root & LEAF_BIT, 0);
    let hit = hit_flat_bvh(&flat_single, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001).unwrap();
    assert!((hit.0 - 4.0).abs() < 1e-5);

    // Dense mixed spheres + triangles scene vs brute-force f64
    let mut scene = field_scene(500, 99, AccelMode::Bvh2);
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();
    let mut rng_t = Rng::new(1234);
    let mat = Material::Lambertian { albedo: Color::new(0.5, 0.5, 0.5) };
    for _ in 0..1000 {
        let c = Point::new(rng_t.range(-12.0, 12.0), rng_t.range(0.1, 6.0), rng_t.range(-12.0, 12.0));
        let e1 = Vec3::new(rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0));
        let e2 = Vec3::new(rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0), rng_t.range(-1.0, 1.0));
        geoms.push(TriGeom { p0: c, p1: c + e1, p2: c + e2 });
        attribs.push(TriAttrib::flat(mat));
    }
    scene = Scene::with_prims(scene.spheres, geoms, attribs, Vec::new(), Vec::new(), true, AccelMode::Bvh2);
    let flat = flatten_scene_bvh(&scene, false);
    let mut rng = Rng::new(777);
    let mut dirs = vec![
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
    ];
    for _ in 0..5000 {
        dirs.push(rng.unit_vector());
    }
    for d in dirs {
        let origin = Vec3::new(
            rng.range(-15.0, 15.0),
            rng.range(0.05, 8.0),
            rng.range(-15.0, 15.0),
        );
        let ray = Ray { origin, dir: d };
        let cpu_hit = scene.hit_brute_force(&ray, 0.001, f64::INFINITY, crate::bvh::NO_PRIM);
        let gpu_hit = hit_flat_bvh(
            &flat,
            [origin.x as f32, origin.y as f32, origin.z as f32],
            [d.x as f32, d.y as f32, d.z as f32],
            0.001,
        );
        match (cpu_hit, gpu_hit) {
            (None, None) => {}
            (Some(ch), Some((gt, _))) => {
                assert!(
                    (ch.t as f32 - gt).abs() < 1e-2,
                    "hit distance mismatch: cpu={} vs flat_bvh={}",
                    ch.t,
                    gt
                );
            }
            (c, g) => panic!(
                "hit presence mismatch for origin={origin:?} dir={d:?}: cpu={:?}, flat_bvh={:?}",
                c.map(|h| h.t),
                g
            ),
        }
    }
}

fn assert_cpu_gpu_match(
    label: &str,
    scene: &Scene,
    cam: &Camera,
    res: (usize, usize),
    spp: u32,
    depth: u32,
    ray_tol: f64,
) {
    let (w, h) = res;
    let Ok(mut gpu) = GpuRenderer::new(scene, cam, w as u32, h as u32) else {
        eprintln!("skipping {label}: no GPU adapter available");
        return;
    };
    gpu.set_depth(depth);
    gpu.render_samples(spp);
    let gpu_pixels = gpu.read_image();
    let gpu_rays = gpu.total_rays();

    let (cpu_pixels, cpu_rays) = render_cpu(scene, cam, w, h, spp, depth, 8);
    assert_eq!(gpu_pixels.len(), cpu_pixels.len());
    assert!(gpu_rays > (w * h) as u64 * spp as u64);

    let to_gamma = |v: f64| v.clamp(0.0, 1.0).sqrt();
    let mut mean_cpu = [0.0f64; 3];
    let mut mean_gpu = [0.0f64; 3];
    let mut sq_err = 0.0f64;

    for (c, g) in cpu_pixels.iter().zip(gpu_pixels.iter()) {
        assert!(g.x.is_finite() && g.y.is_finite() && g.z.is_finite());
        let cg = [to_gamma(c.x), to_gamma(c.y), to_gamma(c.z)];
        let gg = [to_gamma(g.x), to_gamma(g.y), to_gamma(g.z)];
        for k in 0..3 {
            mean_cpu[k] += cg[k];
            mean_gpu[k] += gg[k];
            let d = cg[k] - gg[k];
            sq_err += d * d;
        }
    }

    let n = cpu_pixels.len() as f64;
    for k in 0..3 {
        mean_cpu[k] /= n;
        mean_gpu[k] /= n;
    }
    let rmse = (sq_err / (n * 3.0)).sqrt();
    let mean_diff = [
        (mean_cpu[0] - mean_gpu[0]).abs(),
        (mean_cpu[1] - mean_gpu[1]).abs(),
        (mean_cpu[2] - mean_gpu[2]).abs(),
    ];
    let ray_ratio = gpu_rays as f64 / cpu_rays as f64;

    eprintln!(
        "CPU vs GPU {label} ({w}x{h} @ {spp} spp): rmse={rmse:.5}, mean_diff={mean_diff:?}, cpu_rays={cpu_rays}, gpu_rays={gpu_rays}, ratio={ray_ratio:.4}"
    );

    assert!(
        mean_diff.iter().all(|&d| d < 0.005),
        "{label} mean per-channel difference too high: {mean_diff:?}"
    );
    assert!(rmse < 0.05, "{label} RMSE too high: {rmse}");
    assert!(
        (1.0 - ray_tol..=1.0 + ray_tol).contains(&ray_ratio),
        "{label} ray count mismatch: cpu={cpu_rays}, gpu={gpu_rays}, ratio={ray_ratio:.4}"
    );
}

#[test]
fn gpu_demo_scene_matches_cpu_statistically() {
    let (w, h) = (320usize, 180usize);
    let cam = demo_camera(w as f64 / h as f64);
    let scene = demo_scene(2026, AccelMode::Bvh4);
    assert_cpu_gpu_match("demo", &scene, &cam, (w, h), 128, 30, 0.10);
}

/// The diagnostics kernel variants must be faithful: brute-force intersection (stage 4)
/// has to render the same image as BVH traversal, so a pass/fail difference between
/// them on some driver really isolates the traversal code.
/// Mutates the global kernel variant, so it is ignored by default; run alone with
/// `cargo test --features gpu -- --ignored --test-threads=1 debug_kernel`.
#[test]
#[ignore]
fn debug_kernel_brute_force_matches_bvh() {
    let (w, h) = (160u32, 90u32);
    let cam = demo_camera(w as f64 / h as f64);
    let scene = demo_scene(2026, AccelMode::Bvh2);
    let render = |stage: u32| -> Option<(Vec<Color>, u64)> {
        set_kernel_variant(RayCountMode::PerThreadAtomic, true, stage);
        let r = GpuRenderer::new(&scene, &cam, w, h);
        set_kernel_variant(RayCountMode::PerThreadAtomic, true, 0);
        let mut gpu = r.ok()?;
        gpu.render_samples(256);
        Some((gpu.read_image(), gpu.total_rays()))
    };
    let Some((bvh, bvh_rays)) = render(0) else {
        eprintln!("skipping debug_kernel_brute_force_matches_bvh: no GPU adapter");
        return;
    };
    let (brute, brute_rays) = render(4).unwrap();
    let n = bvh.len() as f64;
    let mse: f64 = bvh
        .iter()
        .zip(&brute)
        .map(|(a, b)| {
            let d = *a - *b;
            (d.x * d.x + d.y * d.y + d.z * d.z) / 3.0
        })
        .sum::<f64>()
        / n;
    let mean = |img: &[Color]| img.iter().map(|c| c.x + c.y + c.z).sum::<f64>() / n;
    eprintln!(
        "brute vs bvh: rmse={:.4} mean {:.4} vs {:.4} rays {} vs {}",
        mse.sqrt(),
        mean(&brute),
        mean(&bvh),
        brute_rays,
        bvh_rays
    );
    assert!(mse.sqrt() < 0.05);
    assert!((mean(&brute) - mean(&bvh)).abs() < 0.01 * mean(&bvh));
    let ratio = brute_rays as f64 / bvh_rays as f64;
    assert!((0.99..=1.01).contains(&ratio), "ray ratio {ratio}");

    // Stages 1-3 must at least produce finite, non-black images.
    for stage in 1..=3 {
        let (img, _) = render(stage).unwrap();
        let m = mean(&img);
        assert!(m.is_finite() && m > 0.05, "stage {stage} mean {m}");
    }
}

/// All traversal modes must render the same image (closest hit is order-independent),
/// for spheres (demo), triangles + area light with shadow rays (cornell-mesh), and
/// alpha-cutout geometry.
/// Mutates the global traversal mode, so it is ignored by default; run alone with
/// `cargo test --features gpu -- --ignored --test-threads=1 traversal_modes`.
#[test]
#[ignore]
fn traversal_modes_render_identically() {
    let (w, h) = (160u32, 90u32);
    let aspect = w as f64 / h as f64;
    let (alpha_scene, alpha_cam) = alpha_cutout_test_scene(aspect, AccelMode::Bvh2);
    let scenes = [
        ("demo", demo_scene(2026, AccelMode::Bvh2), demo_camera(aspect)),
        ("cornell-mesh", cornell_mesh_scene(AccelMode::Bvh2), cornell_mesh_camera(aspect)),
        ("alpha-cutout", alpha_scene, alpha_cam),
    ];

    let mut modes = vec![TraversalMode::Flat, TraversalMode::Threaded];
    let instance = wgpu::Instance::default();
    let hwrt_supported = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .is_ok_and(|a| a.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
    if hwrt_supported {
        modes.push(TraversalMode::HardwareRt);
    } else {
        eprintln!("skipping HardwareRt in traversal_modes_render_identically: adapter lacks EXPERIMENTAL_RAY_QUERY");
    }

    for (name, scene, cam) in &scenes {
        let render = |mode: TraversalMode| -> Option<(Vec<Color>, u64)> {
            set_traversal_mode(mode);
            let r = GpuRenderer::new(scene, cam, w, h);
            set_traversal_mode(TraversalMode::Flat);
            let mut gpu = r.ok()?;
            gpu.render_samples(128);
            Some((gpu.read_image(), gpu.total_rays()))
        };
        let Some((base, base_rays)) = render(TraversalMode::Stack) else {
            eprintln!("skipping traversal_modes_render_identically: no GPU adapter");
            return;
        };
        for &mode in &modes {
            let (img, rays) = render(mode).unwrap();
            let n = img.len() as f64;
            let rmse = (img
                .iter()
                .zip(&base)
                .map(|(a, b)| {
                    let d = *a - *b;
                    (d.x * d.x + d.y * d.y + d.z * d.z) / 3.0
                })
                .sum::<f64>()
                / n)
                .sqrt();
            let ratio = rays as f64 / base_rays as f64;
            eprintln!("{name} {mode:?}: rmse={rmse:.5} ray_ratio={ratio:.5} ({rays} vs {base_rays})");
            assert!(rmse < 0.01, "{name} {mode:?} rmse {rmse}");
            assert!((0.995..=1.005).contains(&ratio), "{name} {mode:?} ray ratio {ratio}");
        }
    }
}

#[test]
#[ignore]
fn hwrt_rejects_device_without_ray_query() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let scene = demo_scene(2026, AccelMode::None);
    let cam = demo_camera(16.0 / 9.0);
    set_traversal_mode(TraversalMode::HardwareRt);
    let res = GpuRenderer::from_device(device, queue, "test".into(), &scene, &cam, 64, 36);
    set_traversal_mode(TraversalMode::Flat);
    let err = res.err().expect("expected clear error when EXPERIMENTAL_RAY_QUERY is missing");
    assert!(err.contains("EXPERIMENTAL_RAY_QUERY"), "unexpected error: {err}");
}

/// Splitting frames into bands must not change the image: per-pixel RNG depends only
/// on (pixel, sample), so banded and unbanded renders are bit-identical.
#[test]
fn banded_dispatch_matches_single_dispatch() {
    let (w, h) = (200u32, 150u32);
    let cam = demo_camera(w as f64 / h as f64);
    let scene = demo_scene(2026, AccelMode::Bvh2);
    let Ok(mut one) = GpuRenderer::new(&scene, &cam, w, h) else {
        eprintln!("skipping banded_dispatch_matches_single_dispatch: no GPU adapter");
        return;
    };
    one.render_samples(8);
    let mut banded = GpuRenderer::new(&scene, &cam, w, h).unwrap();
    banded.set_max_pixels_per_dispatch(w * 12); // 12-row bands: 13 bands, last partial
    assert!(h.div_ceil(band_rows(w, h, w * 12)) > 1);
    banded.render_samples(8);
    assert_eq!(one.read_image(), banded.read_image());
    assert_eq!(one.total_rays(), banded.total_rays());
    assert_eq!(band_rows(3840, 2160, MAX_PIXELS_PER_DISPATCH) % 4, 0);
    assert!(band_rows(3840, 2160, MAX_PIXELS_PER_DISPATCH) * 3840 <= MAX_PIXELS_PER_DISPATCH);
    assert_eq!(band_rows(1280, 720, MAX_PIXELS_PER_DISPATCH), 720, "720p stays one band");
}

#[test]
fn gpu_progressive_accumulation_and_field_scene() {
    let (w, h) = (160u32, 90u32);
    let aspect = w as f64 / h as f64;
    let scene = field_scene(1000, 2026, AccelMode::Bvh2);
    let cam = field_camera(aspect);

    let Ok(mut gpu) = GpuRenderer::new(&scene, &cam, w, h) else {
        eprintln!("skipping gpu_progressive_accumulation_and_field_scene: no GPU adapter");
        return;
    };
    gpu.set_batch_size(2);
    gpu.render_samples(4);
    let rays_4 = gpu.total_rays();
    assert_eq!(gpu.total_samples(), 4);
    assert!(rays_4 > (w * h * 4) as u64);

    gpu.render_samples(4);
    let rays_8 = gpu.total_rays();
    assert_eq!(gpu.total_samples(), 8);
    assert!(rays_8 > rays_4);

    let img = gpu.read_image();
    assert_eq!(img.len(), (w * h) as usize);
    let avg_luma: f64 = img.iter().map(|c| c.x + c.y + c.z).sum::<f64>() / img.len() as f64;
    assert!(avg_luma.is_finite() && avg_luma > 0.1, "unexpected avg luma {avg_luma}");

    gpu.reset_accumulation();
    assert_eq!(gpu.total_samples(), 0);
    assert_eq!(gpu.total_rays(), 0);
}

#[test]
fn gpu_field_scene_matches_cpu_statistically() {
    let (w, h) = (160usize, 90usize);
    let cam = field_camera(w as f64 / h as f64);
    let scene = field_scene(10_000, 2026, AccelMode::Bvh4);
    assert_cpu_gpu_match("field", &scene, &cam, (w, h), 128, 30, 0.01);
}

#[test]
fn gpu_cornell_scene_matches_cpu_statistically() {
    let (w, h) = (128usize, 72usize);
    let cam = cornell_camera(w as f64 / h as f64);
    let scene = cornell_scene(AccelMode::Bvh4);
    assert_cpu_gpu_match("cornell", &scene, &cam, (w, h), 1024, 30, 0.02);
}

#[test]
fn gpu_cornell_mesh_scene_matches_cpu_statistically() {
    let (w, h) = (128usize, 72usize);
    let cam = cornell_mesh_camera(w as f64 / h as f64);
    let scene = cornell_mesh_scene(AccelMode::Bvh4);
    assert_cpu_gpu_match("cornell-mesh", &scene, &cam, (w, h), 512, 30, 0.02);
}

/// Checker-textured quad lit by sky + sphere light, with an optional bump/normal map
/// (texture index 1) attached to the base texture.
fn bumped_quad_scene(bump: Option<(Texture, crate::image::BumpKind, f64)>) -> (Scene, Camera) {
    let mut rgba = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16 {
        for x in 0..16 {
            let c = if (x / 4 + y / 4) % 2 == 0 { [220, 200, 180, 255] } else { [160, 180, 220, 255] };
            rgba.extend_from_slice(&c);
        }
    }
    let base = Texture::from_rgba_srgb(16, 16, rgba);
    let mat = Material::Lambertian { albedo: Color::new(1.0, 1.0, 1.0) };
    let n = Vec3::new(0.0, 1.0, 0.0);
    let geoms = vec![
        TriGeom { p0: Point::new(-2.0, 0.0, 2.0), p1: Point::new(2.0, 0.0, 2.0), p2: Point::new(2.0, 0.0, -2.0) },
        TriGeom { p0: Point::new(-2.0, 0.0, 2.0), p1: Point::new(2.0, 0.0, -2.0), p2: Point::new(-2.0, 0.0, -2.0) },
    ];
    let attr = |uv0: [f64; 2], uv1: [f64; 2], uv2: [f64; 2]| TriAttrib {
        n0: n, n1: n, n2: n, uv0, uv1, uv2, material: mat, tex_id: 0, has_alpha: false,
    };
    let attribs = vec![attr([0.0, 0.0], [2.0, 0.0], [2.0, 2.0]), attr([0.0, 0.0], [2.0, 2.0], [0.0, 2.0])];
    let spheres = vec![Sphere {
        center: Point::new(1.5, 1.2, 0.0),
        radius: 0.3,
        material: Material::Emissive { color: Color::new(20.0, 18.0, 15.0) },
    }];
    let mut textures = vec![base];
    let mut bumps = vec![None];
    if let Some((t, kind, strength)) = bump {
        textures.push(t);
        bumps[0] = Some(crate::image::BumpMap { tex: 1, kind, strength });
        bumps.push(None);
    }
    let scene = Scene::with_prims(spheres, geoms, attribs, textures, vec![], true, AccelMode::Bvh4)
        .with_texture_bumps(bumps);
    let cam = Camera::new(Point::new(0.0, 2.2, 3.8), Point::new(0.0, 0.0, 0.0), 40.0, 16.0 / 9.0, 0.0);
    (scene, cam)
}

/// Tangent-space normal map of sinusoidal ridges (OpenGL convention, 8-bit encoded).
fn ridge_normal_map() -> Texture {
    let (w, h) = (32usize, 32usize);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for _y in 0..h {
        for x in 0..w {
            let a = (x as f64 / w as f64 * std::f64::consts::TAU * 2.0).sin() * 0.6;
            let n = Vec3::new(a, 0.0, 1.0).unit();
            let enc = |v: f64| ((v * 0.5 + 0.5) * 255.0).round() as u8;
            rgba.extend_from_slice(&[enc(n.x), enc(n.y), enc(n.z), 255]);
        }
    }
    Texture::from_rgba_srgb(w, h, rgba)
}

/// Grayscale height map of concentric rings.
fn ring_height_map() -> Texture {
    let (w, h) = (32usize, 32usize);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = (x as f64 - 15.5, y as f64 - 15.5);
            let v = (((dx * dx + dy * dy).sqrt() * 0.8).sin() * 0.5 + 0.5) * 255.0;
            let g = v.round() as u8;
            rgba.extend_from_slice(&[g, g, g, 255]);
        }
    }
    Texture::from_rgba_srgb(w, h, rgba)
}

#[test]
fn gpu_normal_mapped_quad_matches_cpu_statistically() {
    let (scene, cam) = bumped_quad_scene(Some((ridge_normal_map(), crate::image::BumpKind::Normal, 1.0)));
    assert_cpu_gpu_match("normal-mapped-quad", &scene, &cam, (128, 72), 256, 12, 0.02);
}

#[test]
fn gpu_height_mapped_quad_matches_cpu_statistically() {
    let (scene, cam) = bumped_quad_scene(Some((ring_height_map(), crate::image::BumpKind::Height, 2.0)));
    assert_cpu_gpu_match("height-mapped-quad", &scene, &cam, (128, 72), 256, 12, 0.02);
}

/// The bump must actually change the GPU image (guards against the material word or
/// the shader path silently being ignored).
#[test]
fn gpu_bump_map_changes_shading() {
    let render = |bump| -> Option<Vec<Color>> {
        let (scene, cam) = bumped_quad_scene(bump);
        let mut gpu = GpuRenderer::new(&scene, &cam, 128, 72).ok()?;
        gpu.set_depth(12);
        gpu.render_samples(128);
        Some(gpu.read_image())
    };
    let Some(plain) = render(None) else {
        eprintln!("skipping gpu_bump_map_changes_shading: no GPU adapter");
        return;
    };
    let bumped = render(Some((ridge_normal_map(), crate::image::BumpKind::Normal, 1.0))).unwrap();
    let mad: f64 = plain
        .iter()
        .zip(&bumped)
        .map(|(a, b)| ((a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs()) / 3.0)
        .sum::<f64>()
        / plain.len() as f64;
    assert!(mad > 0.01, "normal map had no visible effect on the GPU (mean abs diff {mad})");
}

/// Fog on the GPU obeys the same physics as on the CPU: the medium white furnace (albedo 1
/// fog under uniform unit light stays at 1).
#[test]
fn gpu_fog_white_furnace_conserves_energy() {
    let env = Arc::new(EnvMap::from_pixels(16, 8, vec![Color::new(1.0, 1.0, 1.0); 16 * 8]));
    let cam = Camera::new(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 0.0), 35.0, 1.0, 0.0);
    let scene = Scene::with_accel(vec![], false, AccelMode::Bvh2)
        .with_env(Some(env), 1.0)
        .with_fog(1.5, Color::new(1.0, 1.0, 1.0), 0.4, Some((Point::new(-1.0, -1.0, -1.0), Point::new(1.0, 1.0, 1.0))));
    let Ok(mut gpu) = GpuRenderer::new(&scene, &cam, 32, 32) else {
        eprintln!("skipping gpu_fog_white_furnace_conserves_energy: no GPU adapter");
        return;
    };
    gpu.set_depth(64);
    gpu.render_samples(1024);
    let img = gpu.read_image();
    let mean = img.iter().map(|c| (c.x + c.y + c.z) / 3.0).sum::<f64>() / img.len() as f64;
    assert!((mean - 1.0).abs() < 0.02, "GPU fog furnace mean {mean}");
}

/// Fog switched on at runtime (lazily compiled HAS_FOG pipeline variant) renders the same
/// as a renderer built with fog, and switching it off again restores the fog-free image.
#[test]
fn gpu_runtime_fog_toggle_uses_fog_pipeline() {
    let (w, h) = (64u32, 36u32);
    let cam = cornell_mesh_camera(w as f64 / h as f64);
    let plain = cornell_mesh_scene(AccelMode::Bvh2);
    let foggy = cornell_mesh_scene(AccelMode::Bvh2).with_fog_optical_depth(2.0, Color::new(0.9, 0.9, 0.9), 0.3);
    let fog = foggy.fog;
    let mean = |r: &mut GpuRenderer| {
        r.reset_accumulation();
        r.render_samples(512);
        let img = r.read_image();
        img.iter().map(|c| (c.x + c.y + c.z) / 3.0).sum::<f64>() / img.len() as f64
    };
    let Ok(mut built_foggy) = GpuRenderer::new(&foggy, &cam, w, h) else {
        eprintln!("skipping gpu_runtime_fog_toggle_uses_fog_pipeline: no GPU adapter");
        return;
    };
    let mut toggled = GpuRenderer::new(&plain, &cam, w, h).unwrap();
    let m_plain = mean(&mut toggled);
    toggled.set_fog(fog);
    let m_toggled = mean(&mut toggled);
    let m_built = mean(&mut built_foggy);
    assert!((m_toggled - m_built).abs() < 0.03 * m_built, "toggled {m_toggled} vs built {m_built}");
    assert!((m_toggled - m_plain).abs() > 0.05 * m_plain, "fog had no effect: {m_plain} vs {m_toggled}");
    toggled.set_fog(None);
    let m_off = mean(&mut toggled);
    assert!((m_off - m_plain).abs() < 0.03 * m_plain, "fog off again: {m_off} vs {m_plain}");
}

/// Tinted glass (interior absorption) on spheres and triangle meshes, rough and smooth,
/// matches the CPU in RGB and spectral mode.
#[test]
fn gpu_tinted_glass_matches_cpu_statistically() {
    let (w, h) = (96usize, 54usize);
    let cam = crate::scene::tinted_glass_test_camera(w as f64 / h as f64);
    let rgb = crate::scene::tinted_glass_test_scene(AccelMode::Bvh4);
    assert_cpu_gpu_match("tinted-glass", &rgb, &cam, (w, h), 1024, 16, 0.02);
    let spec = crate::scene::tinted_glass_test_scene(AccelMode::Bvh4).with_spectral(Some(true));
    assert_cpu_gpu_match("tinted-glass-spectral", &spec, &cam, (w, h), 2048, 16, 0.02);
}

fn threaded_render(scene: &Scene, cam: &Camera, edit: impl FnOnce(&mut GpuRenderer)) -> Option<Vec<Color>> {
    TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(TraversalMode::Threaded)));
    let r = GpuRenderer::new(scene, cam, 96, 54);
    TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
    let mut r = r.ok()?;
    edit(&mut r);
    r.reset_accumulation();
    r.render_samples(256);
    Some(r.read_image())
}

fn assert_same_image(label: &str, a: &[Color], b: &[Color]) {
    let g = |v: f64| v.clamp(0.0, 1.0).sqrt();
    let mse = a
        .iter()
        .zip(b)
        .map(|(p, q)| (g(p.x) - g(q.x)).powi(2) + (g(p.y) - g(q.y)).powi(2) + (g(p.z) - g(q.z)).powi(2))
        .sum::<f64>()
        / (3 * a.len()) as f64;
    println!("{label}: rmse {:.6}", mse.sqrt());
    assert!(mse.sqrt() < 0.004, "{label}: rmse {}", mse.sqrt());
}

/// Moving props at runtime gives the image of a scene that was built that way.
#[test]
fn moved_props_match_a_fresh_scene() {
    use crate::rigid::{Pose, Rotation};
    let scene = || crate::scene::playground_scene(AccelMode::None);
    let cam = crate::scene::playground_camera(96.0 / 54.0);
    let pose = |i: usize| Pose {
        pos: Point::new(i as f64 - 1.0, 1.0 + 0.3 * i as f64, 3.2),
        rot: Rotation::about(Vec3::new(0.6, 0.0, 0.8), 0.9 + i as f64),
    };
    let mut fresh = scene();
    (0..fresh.props.len()).for_each(|i| fresh.move_prop(i, pose(i)));
    let mut moved = scene().into_dynamic();
    let all: Vec<usize> = (0..moved.props.len()).collect();
    assert_eq!(all.len(), 5);

    // CPU: the same hits through the props' own BVHs as through one over everything.
    let start = scene().into_dynamic();
    all.iter().for_each(|&i| moved.move_prop(i, pose(i)));
    let fixed = fresh.rebuilt(AccelMode::Bvh2);
    let mut rng = Rng::new(5);
    for _ in 0..4000 {
        let ray = cam.ray(rng.range(0.0, 1.0), rng.range(0.0, 1.0), &mut rng);
        let t = |s: &Scene| s.hit_ignoring(&ray, 1e-4, f64::INFINITY, u32::MAX).map(|h| h.t);
        assert_eq!(t(&fixed), t(&moved));
        assert_eq!(
            fixed.occluded(&ray, 1e-4, 9.0, u32::MAX, u32::MAX),
            moved.occluded(&ray, 1e-4, 9.0, u32::MAX, u32::MAX)
        );
    }

    let Some(a) = threaded_render(&fixed, &cam, |_| {}) else { return };
    let b = threaded_render(&start, &cam, |r| r.update_props(&moved, &all)).unwrap();
    assert_same_image("moved props", &a, &b);
}

/// The dynamic sphere region renders the same image as one BVH over everything: sphere
/// scenes, mesh scenes, a mesh small enough to be a single leaf, and lights of both kinds.
#[test]
fn dynamic_spheres_match_static_bvh() {
    let aspect = 96.0 / 54.0;
    let tinted = crate::scene::tinted_glass_test_scene;
    let small_mesh = |accel| {
        let quad = cornell_mesh_scene(AccelMode::None);
        let keep = 2; // the floor
        Scene::with_prims(
            demo_scene(2026, AccelMode::None).spheres,
            quad.tri_geoms[..keep].to_vec(),
            quad.tri_attribs[..keep].to_vec(),
            vec![],
            vec![],
            true,
            accel,
        )
    };
    let cases: [(&str, Scene, Scene, Camera); 5] = [
        ("demo", demo_scene(2026, AccelMode::Bvh2), demo_scene(2026, AccelMode::None), demo_camera(aspect)),
        ("tinted", tinted(AccelMode::Bvh2), tinted(AccelMode::None), crate::scene::tinted_glass_test_camera(aspect)),
        ("mesh only", cornell_mesh_scene(AccelMode::Bvh2), cornell_mesh_scene(AccelMode::None), cornell_mesh_camera(aspect)),
        ("small mesh", small_mesh(AccelMode::Bvh2), small_mesh(AccelMode::None), demo_camera(aspect)),
        (
            "playground",
            crate::scene::playground_scene(AccelMode::Bvh2),
            crate::scene::playground_scene(AccelMode::None),
            crate::scene::playground_camera(aspect),
        ),
    ];
    for (label, fixed, dynamic, cam) in cases {
        let Some(a) = threaded_render(&fixed, &cam, |_| {}) else { return };
        let b = threaded_render(&dynamic.into_dynamic(), &cam, |r| assert!(r.is_dynamic())).unwrap();
        assert_same_image(label, &a, &b);
    }
}

/// Moving, adding and editing spheres, editing a mesh material and replacing the sky in
/// place give the same image as building a new renderer for the changed scene.
#[test]
fn dynamic_updates_match_a_fresh_renderer() {
    let cam = crate::scene::playground_camera(96.0 / 54.0);
    let env = |k: f64| {
        let px = (0..64 * 32).map(|i| Color::new(0.2 + k * (i % 64) as f64 / 64.0, 0.4, 0.9 - k * 0.5)).collect();
        Arc::new(crate::hdr::EnvMap::from_pixels(64, 32, px))
    };
    let scene = || crate::scene::playground_scene(AccelMode::None).into_dynamic().with_env(Some(env(0.1)), 1.0);
    let mut changed = scene().with_env(Some(env(1.0)), 1.5);
    for (i, s) in changed.spheres.iter_mut().enumerate() {
        s.center += crate::vec3::Vec3::new((i % 5) as f64 * 0.2, (i % 3) as f64 * 0.4, 0.1);
    }
    changed.spheres[1].material = Material::Emissive { color: Color::new(4.0, 8.0, 2.0) };
    let mut extra = changed.spheres[0];
    extra.center = Point::new(0.0, 2.6, 2.0);
    changed.spheres.push(extra);
    // Every triangle with the floor's material turns to gold.
    let gold = Material::Metal { albedo: Color::new(1.0, 0.78, 0.34), roughness: 0.3 };
    let floor = changed.tri_attribs[0].material;
    let tri = 0;
    for a in changed.tri_attribs.iter_mut().filter(|a| a.material == floor) {
        a.material = gold;
    }
    changed.rebuild_lights();

    let Some(fresh) = threaded_render(&changed, &cam, |_| {}) else { return };
    let updated = threaded_render(&scene(), &cam, |r| {
        r.set_triangle_material(tri, gold);
        r.update_lights(&changed);
        r.update_spheres(&changed);
        assert!(r.update_env(changed.env.as_ref().unwrap(), 1.5));
        assert!(!r.update_env(&crate::hdr::EnvMap::from_pixels(2, 1, vec![Color::default(); 2]), 1.0));
    })
    .unwrap();
    assert_same_image("updated", &fresh, &updated);
}

/// Prints browser-style (threaded, dynamic) throughput on the web demo's heavy scenes.
#[test]
#[ignore]
fn threaded_scene_throughput() {
    for name in ["breakfast_room", "living_room", "fireplace_room", "lost_empire", "sportsCar", "dragon", "bunny", "sponza"] {
        let path = format!("scenes/{name}.json");
        let Ok(l) = crate::scene::load_scene_file(std::path::Path::new(&path), 16.0 / 9.0, AccelMode::None) else {
            println!("{name}: assets missing");
            continue;
        };
        let env = l.env_path.as_ref().and_then(|p| crate::hdr::EnvMap::load_hdr(std::path::Path::new(p)).ok());
        let scene = l.scene.into_dynamic().with_env(env.map(Arc::new), l.env_intensity);
        TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(TraversalMode::Threaded)));
        let r = GpuRenderer::new(&scene, &l.camera, 1280, 720);
        TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
        let Ok(mut r) = r else { return };
        // Like the browser: one sample per GPU job.
        r.set_batch_size(std::env::var("RT_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
        if let Some(d) = std::env::var("RT_DEPTH").ok().and_then(|v| v.parse().ok()) {
            r.set_depth(d);
        }
        r.render_samples(16);
        let rays0 = r.total_rays();
        let t = std::time::Instant::now();
        r.render_samples(48);
        let secs = t.elapsed().as_secs_f64();
        println!("{name:15} {:6.0} Mrays/s  {:5.2} ms/sample  {:4.1} rays/px", (r.total_rays() - rays0) as f64 / secs / 1e6, secs / 48.0 * 1e3, (r.total_rays() - rays0) as f64 / 48.0 / 921600.0);
    }
}

/// Prints threaded traversal speed: one BVH over everything vs the dynamic sphere region.
#[test]
#[ignore]
fn dynamic_sphere_throughput() {
    for (label, make) in [("demo", demo_scene as fn(u64, AccelMode) -> Scene), ("playground", |_, a| crate::scene::playground_scene(a))] {
        let cam = if label == "demo" { demo_camera(16.0 / 9.0) } else { crate::scene::playground_camera(16.0 / 9.0) };
        for (kind, scene) in [("static", make(2026, AccelMode::Bvh2)), ("dynamic", make(2026, AccelMode::None).into_dynamic())] {
            TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(TraversalMode::Threaded)));
            let r = GpuRenderer::new(&scene, &cam, 1280, 720);
            TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
            let Ok(mut r) = r else { return };
            r.render_samples(200);
            let rays0 = r.total_rays();
            let t = std::time::Instant::now();
            r.render_samples(400);
            let secs = t.elapsed().as_secs_f64();
            println!("{label} {kind}: {:.0} Mrays/s", (r.total_rays() - rays0) as f64 / secs / 1e6);
        }
    }
}

/// Sobol and PCG sampling agree on the image mean, and Sobol has clearly lower error at
/// equal sample count (its reference uses Sobol with another seed: a PCG reference of
/// the same cost is noisier than the images under test). Ignored by default: it sets process-wide sampler globals
/// (run with `--ignored --test-threads=1`).
#[test]
#[ignore]
fn gpu_sobol_is_unbiased_and_beats_random() {
    let (w, h) = (96u32, 54u32);
    let cam = cornell_mesh_camera(w as f64 / h as f64);
    let scene = cornell_mesh_scene(AccelMode::Bvh4);
    let render = |qmc: bool, seed: u32, spp: u32| {
        QMC_SAMPLING.store(qmc, Ordering::Relaxed);
        SAMPLE_SEED.store(seed, Ordering::Relaxed);
        let r = GpuRenderer::new(&scene, &cam, w, h);
        QMC_SAMPLING.store(false, Ordering::Relaxed);
        SAMPLE_SEED.store(0, Ordering::Relaxed);
        r.ok().map(|mut r| {
            r.render_samples(spp);
            r.read_image()
        })
    };
    let Some(reference) = render(true, 99, 16384) else {
        eprintln!("skipping gpu_sobol_is_unbiased_and_beats_random: no GPU adapter");
        return;
    };
    let mse = |a: &[Color]| {
        a.iter().zip(&reference).map(|(x, y)| (*x - *y).dot(*x - *y)).sum::<f64>() / a.len() as f64
    };
    let mean = |a: &[Color]| a.iter().map(|c| c.x + c.y + c.z).sum::<f64>() / a.len() as f64;
    let sobol = render(true, 1, 256).unwrap();
    let random = render(false, 1, 256).unwrap();
    let random_mean = mean(&render(false, 98, 16384).unwrap());
    assert!((mean(&sobol) / random_mean - 1.0).abs() < 0.005, "biased mean");
    let (es, er) = (mse(&sobol), mse(&random));
    assert!(es < 0.75 * er, "sobol mse {es} vs random {er}");
    assert!(mse(&render(true, 1, 4096).unwrap()) < 0.2 * es, "sobol error must keep falling");
    assert!(mse(&render(false, 1, 4096).unwrap()) < 0.2 * er, "PCG must converge to it too");
}

/// Spectral transport with dispersive glass (prism showcase) matches the CPU.
#[test]
fn gpu_spectral_prism_matches_cpu_statistically() {
    let (w, h) = (96usize, 54usize);
    let cam = crate::scene::prism_camera(w as f64 / h as f64);
    let scene = crate::scene::prism_scene(AccelMode::Bvh4).with_spectral(None);
    assert!(scene.spectral);
    assert_cpu_gpu_match("spectral-prism", &scene, &cam, (w, h), 1024, 16, 0.02);
}

/// Spectral mode on a non-dispersive scene (all three wavelengths kept) matches the CPU.
#[test]
fn gpu_spectral_cornell_matches_cpu_statistically() {
    let (w, h) = (96usize, 54usize);
    let cam = cornell_camera(w as f64 / h as f64);
    let scene = cornell_scene(AccelMode::Bvh4).with_spectral(Some(true));
    // Wavelength sampling adds colour noise; 2048 spp keeps the noise RMSE under the bound.
    assert_cpu_gpu_match("spectral-cornell", &scene, &cam, (w, h), 2048, 16, 0.02);
}

#[test]
fn auto_traversal_uses_hardware_except_on_tiny_scenes() {
    assert_eq!(auto_traversal(true, 38), TraversalMode::HardwareRt);
    assert_eq!(auto_traversal(true, SOFTWARE_TRAVERSAL_MAX_PRIMS), TraversalMode::Flat);
    assert_eq!(auto_traversal(false, 1_000_000), TraversalMode::Flat);
}

#[test]
fn gpu_fog_cornell_matches_cpu_statistically() {
    let (w, h) = (96usize, 54usize);
    let cam = cornell_camera(w as f64 / h as f64);
    let scene = cornell_scene(AccelMode::Bvh4).with_fog(0.35, Color::new(0.9, 0.9, 0.9), 0.3, None);
    assert!(scene.fog.is_some());
    // Fog adds variance; 2048 spp keeps the noise-driven RMSE well below the threshold.
    assert_cpu_gpu_match("fog-cornell", &scene, &cam, (w, h), 2048, 16, 0.02);
}

#[test]
fn gpu_textured_mesh_scene_matches_cpu_statistically() {
    // Checkerboard + gradient texture on a tilted quad, lit by sky + sphere light
    let mut rgba = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16 {
        for x in 0..16 {
            let c = if (x / 4 + y / 4) % 2 == 0 {
                [220, 60, 40, 255]
            } else {
                [40, 180, 220, 255]
            };
            rgba.extend_from_slice(&c);
        }
    }
    let tex = Texture::from_rgba_srgb(16, 16, rgba);
    let mat = Material::Lambertian {
        albedo: Color::new(1.0, 1.0, 1.0),
    };
    let n = Vec3::new(0.0, 1.0, 0.0);
    let geoms = vec![
        TriGeom {
            p0: Point::new(-2.0, 0.0, 2.0),
            p1: Point::new(2.0, 0.0, 2.0),
            p2: Point::new(2.0, 0.0, -2.0),
        },
        TriGeom {
            p0: Point::new(-2.0, 0.0, 2.0),
            p1: Point::new(2.0, 0.0, -2.0),
            p2: Point::new(-2.0, 0.0, -2.0),
        },
    ];
    let attribs = vec![
        TriAttrib {
            n0: n,
            n1: n,
            n2: n,
            uv0: [0.0, 0.0],
            uv1: [2.0, 0.0],
            uv2: [2.0, 2.0],
            material: mat,
            tex_id: 0,
            has_alpha: false,
        },
        TriAttrib {
            n0: n,
            n1: n,
            n2: n,
            uv0: [0.0, 0.0],
            uv1: [2.0, 2.0],
            uv2: [0.0, 2.0],
            material: mat,
            tex_id: 0,
            has_alpha: false,
        },
    ];
    let spheres = vec![Sphere {
        center: Point::new(0.0, 2.5, 0.0),
        radius: 0.4,
        material: Material::Emissive {
            color: Color::new(12.0, 11.0, 9.0),
        },
    }];
    let scene = Scene::with_prims(
        spheres,
        geoms,
        attribs,
        vec![tex],
        vec![],
        true,
        AccelMode::Bvh4,
    );
    let cam = Camera::new(
        Point::new(0.0, 2.2, 3.8),
        Point::new(0.0, 0.0, 0.0),
        40.0,
        16.0 / 9.0,
        0.0,
    );
    assert_cpu_gpu_match("textured-mesh", &scene, &cam, (128, 72), 256, 12, 0.02);
}

#[test]
fn gpu_materials_scene_matches_cpu_statistically() {
    let (w, h) = (160usize, 90usize);
    let cam = materials_camera(w as f64 / h as f64);
    let hdr_path = Path::new("assets/venice_sunset_1k.hdr");
    let env = if hdr_path.exists() {
        Some(Arc::new(EnvMap::load_hdr(hdr_path).unwrap()))
    } else {
        Some(Arc::new(EnvMap::from_pixels(
            16,
            8,
            vec![Color::new(0.8, 0.9, 1.0); 16 * 8],
        )))
    };
    let scene = materials_scene(AccelMode::Bvh4).with_env(env, 1.0);
    assert_cpu_gpu_match("materials", &scene, &cam, (w, h), 128, 30, 0.02);
}

#[test]
fn gpu_cornell_diffuse_scene_matches_cpu_statistically() {
    let (w, h) = (128usize, 72usize);
    let cam = cornell_camera(w as f64 / h as f64);
    let scene = cornell_diffuse_scene(AccelMode::Bvh4);
    assert_cpu_gpu_match("cornell-diffuse", &scene, &cam, (w, h), 1024, 30, 0.02);
}

#[test]
fn gpu_diffuse_env_scene_matches_cpu_statistically() {
    let (w, h) = (160usize, 90usize);
    let cam = diffuse_env_camera(w as f64 / h as f64);
    let hdr_path = Path::new("assets/venice_sunset_1k.hdr");
    let env = if hdr_path.exists() {
        Some(Arc::new(EnvMap::load_hdr(hdr_path).unwrap()))
    } else {
        Some(Arc::new(EnvMap::from_pixels(
            16,
            8,
            vec![Color::new(0.8, 0.9, 1.0); 16 * 8],
        )))
    };
    let scene = diffuse_env_scene(AccelMode::Bvh4).with_env(env, 1.0);
    assert_cpu_gpu_match("diffuse-env", &scene, &cam, (w, h), 128, 30, 0.02);
}

#[test]
fn gpu_denoiser_matches_cpu_numerically_and_preserves_edges() {
    let (w, h) = (48usize, 32usize);
    let cam = cornell_camera(w as f64 / h as f64);
    let scene = cornell_scene(AccelMode::Bvh4);
    let Ok(mut gpu) = GpuRenderer::new(&scene, &cam, w as u32, h as u32) else {
        eprintln!("skipping gpu_denoiser_matches_cpu_numerically: no GPU adapter");
        return;
    };

    gpu.render_samples(8);
    let aovs = gpu.read_aovs();
    let cfg = DenoiseConfig::default();
    let cpu_out = crate::denoise::denoise_cpu(&aovs, &cfg, 4);

    let denoiser = GpuDenoiser::new(gpu.device(), w as u32, h as u32);
    let target = denoiser.create_target(gpu.device(), gpu.accum_buffer());
    denoiser.run(gpu.device(), gpu.queue(), &target, gpu.total_samples(), &cfg, false);
    let gpu_out = denoiser.read_output(gpu.device(), gpu.queue());

    assert_eq!(cpu_out.len(), gpu_out.len());
    let mut max_diff = 0.0f64;
    for (i, (c, g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
        let d = (c.x - g.x).abs().max((c.y - g.y).abs()).max((c.z - g.z).abs());
        max_diff = max_diff.max(d);
        assert!(
            d < 1e-3,
            "GPU vs CPU denoiser mismatch at pixel {i}: cpu={c:?}, gpu={g:?}, diff={d}"
        );
    }
    eprintln!("GPU vs CPU denoiser on cornell 8spp ({w}x{h}): max_diff={max_diff:.6}");

    let n_px = w * h;
    let mut synth = crate::denoise::AovBuffers {
        width: w,
        height: h,
        color: vec![Color::new(0.8, 0.2, 0.2); n_px],
        albedo: vec![Color::new(0.8, 0.2, 0.2); n_px],
        normal: vec![Vec3::new(1.0, 0.0, 0.0); n_px],
        depth: vec![4.0; n_px],
        variance: vec![0.1; n_px],
    };
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            if x >= w / 2 {
                synth.normal[p] = Vec3::new(0.0, 1.0, 0.0);
                synth.depth[p] = 12.0 + 0.05 * y as f64;
                synth.albedo[p] = Color::new(0.2, 0.7, 0.3);
                let jitter = if (x + y) % 2 == 0 { 0.15 } else { -0.15 };
                synth.color[p] = Color::new(0.2 + jitter, 0.7 + jitter, 0.3 + jitter);
            }
        }
    }
    let synth_cpu = crate::denoise::denoise_cpu(&synth, &cfg, 4);
    let synth_gpu = denoiser.denoise_aovs(gpu.device(), gpu.queue(), &synth, &cfg);
    let mut synth_max_diff = 0.0f64;
    for (i, (c, g)) in synth_cpu.iter().zip(synth_gpu.iter()).enumerate() {
        let d = (c.x - g.x).abs().max((c.y - g.y).abs()).max((c.z - g.z).abs());
        synth_max_diff = synth_max_diff.max(d);
        assert!(
            d < 1e-4,
            "GPU vs CPU synthetic denoiser mismatch at {i}: cpu={c:?}, gpu={g:?}, diff={d}"
        );
    }
    eprintln!("GPU vs CPU synthetic denoiser max_diff={synth_max_diff:.7}");

    gpu.reset_accumulation();
    gpu.render_samples(1);
    let aovs_1 = gpu.read_aovs();
    let cpu_1 = crate::denoise::denoise_cpu(&aovs_1, &cfg.for_spp(1), 4);
    denoiser.run(gpu.device(), gpu.queue(), &target, gpu.total_samples(), &cfg, false);
    let gpu_1 = denoiser.read_output(gpu.device(), gpu.queue());
    let max_diff_1 = cpu_1
        .iter()
        .zip(gpu_1.iter())
        .map(|(c, g)| (c.x - g.x).abs().max((c.y - g.y).abs()).max((c.z - g.z).abs()))
        .fold(0.0f64, f64::max);
    eprintln!("GPU vs CPU 1-spp denoiser max_diff={max_diff_1:.6}");
    assert!(max_diff_1 < 1e-3, "1-spp GPU vs CPU mismatch: {max_diff_1}");
}

#[test]
fn gpu_aov_sanity_matches_cpu() {
    let (w, h) = (32usize, 18usize);
    let cam = Camera::new(
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(0.0, 0.0, 0.0),
        45.0,
        w as f64 / h as f64,
        0.0,
    );
    let alb = Color::new(0.4, 0.7, 0.2);
    let scene = Scene::with_accel(
        vec![Sphere {
            center: Vec3::new(0.0, 0.0, 0.0),
            radius: 1.0,
            material: Material::Lambertian { albedo: alb },
        }],
        true,
        AccelMode::Bvh4,
    );
    let Ok(mut gpu) = GpuRenderer::new(&scene, &cam, w as u32, h as u32) else {
        eprintln!("skipping gpu_aov_sanity_matches_cpu: no GPU adapter");
        return;
    };
    gpu.render_samples(1);
    let ga1 = gpu.read_aovs();
    let center = 9 * 32 + 16;
    assert!(
        (ga1.normal[center].length() - 1.0).abs() < 1e-5,
        "1-spp hit normal not unit length: {:?}",
        ga1.normal[center]
    );

    gpu.render_samples(3);
    let ga = gpu.read_aovs();
    let (ca, _) = crate::scene::render_cpu_with_aovs(&scene, &cam, w, h, 4, 8, 2);

    assert!((ga.albedo[center] - alb).length() < 1e-4);
    assert!(
        (ga.normal[center].length() - 1.0).abs() < 1e-2,
        "4-spp averaged normal unexpected length: {:?}",
        ga.normal[center]
    );
    assert!((ga.normal[center] - ca.normal[center]).length() < 0.05);
    assert!((ga.depth[center] - ca.depth[center]).abs() < 0.05);
    assert!(ga.normal[0].length() < 1e-6);
    assert!(ga.depth[0].abs() < 1e-6);
    assert!((ga.albedo[0] - ca.albedo[0]).length() < 0.02);

    // Smooth-normal textured triangle AOV + denoiser parity
    let tex = Texture::from_rgba_srgb(2, 2, vec![
        255, 0, 0, 255, 0, 255, 0, 255,
        0, 0, 255, 255, 255, 255, 0, 255,
    ]);
    let tri_scene = Scene::with_prims(
        vec![],
        vec![TriGeom {
            p0: Point::new(-1.5, -1.0, 0.0),
            p1: Point::new(1.5, -1.0, 0.0),
            p2: Point::new(0.0, 1.5, 0.0),
        }],
        vec![TriAttrib {
            n0: Vec3::new(-0.3, -0.2, 1.0).unit(),
            n1: Vec3::new(0.3, -0.2, 1.0).unit(),
            n2: Vec3::new(0.0, 0.3, 1.0).unit(),
            uv0: [0.0, 0.0],
            uv1: [1.0, 0.0],
            uv2: [0.5, 1.0],
            material: Material::Lambertian { albedo: Color::new(1.0, 1.0, 1.0) },
            tex_id: 0,
            has_alpha: false,
        }],
        vec![tex],
        vec![],
        true,
        AccelMode::Bvh4,
    );
    let Ok(mut tgpu) = GpuRenderer::new(&tri_scene, &cam, w as u32, h as u32) else {
        return;
    };
    tgpu.render_samples(8);
    let tga = tgpu.read_aovs();
    let (tca, _) = crate::scene::render_cpu_with_aovs(&tri_scene, &cam, w, h, 8, 8, 2);
    assert!((tga.albedo[center] - tca.albedo[center]).length() < 0.02);
    assert!((tga.normal[center] - tca.normal[center]).length() < 0.02);
    assert!(tga.normal[center].length() > 0.9);
    let tden = GpuDenoiser::new(tgpu.device(), w as u32, h as u32);
    let ttgt = tden.create_target(tgpu.device(), tgpu.accum_buffer());
    tden.run(tgpu.device(), tgpu.queue(), &ttgt, tgpu.total_samples(), &DenoiseConfig::default(), false);
    let td_gpu = tden.read_output(tgpu.device(), tgpu.queue());
    let td_cpu = crate::denoise::denoise_cpu(&tga, &DenoiseConfig::default(), 4);
    let max_d = td_cpu.iter().zip(td_gpu.iter())
        .map(|(c, g)| (c.x - g.x).abs().max((c.y - g.y).abs()).max((c.z - g.z).abs()))
        .fold(0.0f64, f64::max);
    assert!(max_d < 1e-3, "textured mesh denoiser CPU/GPU mismatch: {max_d}");
}

fn alpha_cutout_test_scene(aspect: f64, accel: AccelMode) -> (Scene, Camera) {
    // Checkerboard cutout mask (opaque green / transparent) suspended above a white floor,
    // lit by an area light sphere so both primary/bounce hits and shadow rays test alpha cutouts.
    let mut rgba = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16 {
        for x in 0..16 {
            let opaque = (x / 4 + y / 4) % 2 == 0;
            if opaque {
                rgba.extend_from_slice(&[60, 200, 80, 255]);
            } else {
                rgba.extend_from_slice(&[60, 200, 80, 0]);
            }
        }
    }
    let cutout_tex = Texture::from_rgba_srgb(16, 16, rgba);
    let floor_mat = Material::Lambertian {
        albedo: Color::new(0.85, 0.85, 0.85),
    };
    let leaf_mat = Material::Lambertian {
        albedo: Color::new(1.0, 1.0, 1.0),
    };
    let n = Vec3::new(0.0, 1.0, 0.0);
    let geoms = vec![
        // Floor at y = 0
        TriGeom {
            p0: Point::new(-4.0, 0.0, 4.0),
            p1: Point::new(4.0, 0.0, 4.0),
            p2: Point::new(4.0, 0.0, -4.0),
        },
        TriGeom {
            p0: Point::new(-4.0, 0.0, 4.0),
            p1: Point::new(4.0, 0.0, -4.0),
            p2: Point::new(-4.0, 0.0, -4.0),
        },
        // Cutout canopy at y = 1.2
        TriGeom {
            p0: Point::new(-1.8, 1.2, 1.8),
            p1: Point::new(1.8, 1.2, 1.8),
            p2: Point::new(1.8, 1.2, -1.8),
        },
        TriGeom {
            p0: Point::new(-1.8, 1.2, 1.8),
            p1: Point::new(1.8, 1.2, -1.8),
            p2: Point::new(-1.8, 1.2, -1.8),
        },
    ];
    let attribs = vec![
        TriAttrib::flat(floor_mat),
        TriAttrib::flat(floor_mat),
        TriAttrib {
            n0: n,
            n1: n,
            n2: n,
            uv0: [0.0, 0.0],
            uv1: [1.0, 0.0],
            uv2: [1.0, 1.0],
            material: leaf_mat,
            tex_id: 0,
            has_alpha: true,
        },
        TriAttrib {
            n0: n,
            n1: n,
            n2: n,
            uv0: [0.0, 0.0],
            uv1: [1.0, 1.0],
            uv2: [0.0, 1.0],
            material: leaf_mat,
            tex_id: 0,
            has_alpha: true,
        },
    ];
    let spheres = vec![Sphere {
        center: Point::new(0.8, 3.6, 0.4),
        radius: 0.45,
        material: Material::Emissive {
            color: Color::new(18.0, 17.0, 15.0),
        },
    }];
    let scene = Scene::with_prims(
        spheres,
        geoms,
        attribs,
        vec![cutout_tex],
        vec![],
        true,
        accel,
    );
    let cam = Camera::new(
        Point::new(0.0, 3.0, 4.2),
        Point::new(0.0, 0.5, 0.0),
        42.0,
        aspect,
        0.0,
    );
    (scene, cam)
}

#[test]
fn gpu_alpha_cutout_mesh_matches_cpu_statistically() {
    let (scene, cam) = alpha_cutout_test_scene(16.0 / 9.0, AccelMode::Bvh4);
    assert_cpu_gpu_match("alpha-cutout-mesh", &scene, &cam, (128, 72), 256, 12, 0.02);
}

#[test]
fn web_rtscene_bundles_fit_default_webgpu_limits() {
    let dir = std::path::Path::new("web/dist/scenes");
    if !dir.is_dir() {
        return;
    }
    let default_max_binding: u64 = 128 * 1024 * 1024;
    let default_max_tex_dim: u32 = 8192;
    let mut checked = 0usize;
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "rtscene"))
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let bytes = std::fs::read(&path).unwrap();
        let loaded = crate::rtscene::load_rtscene_from_bytes(
            &bytes,
            16.0 / 9.0,
            AccelMode::Bvh2,
            None,
        )
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
        let flat = flatten_scene_bvh(&loaded.scene, false);
        let threaded = build_threaded(&flat.nodes, flat.root, 0);
        let nodes_bytes =
            flat.nodes.len() as u64 * 64 + threaded.len() as u64 * 32;
        let bvh_idx_bytes = flat.bvh_indices.len() as u64 * 4;
        let spheres_bytes = flat.spheres.len() as u64 * 48;
        let tri_geoms_bytes = flat.tri_geoms.len() as u64 * 36;
        let tri_attribs_bytes = flat.tri_attribs.len() as u64 * 64;
        let atlas = pack_texture_atlas(&loaded.scene.textures, default_max_tex_dim)
            .unwrap_or_else(|e| panic!("{} atlas exceeded 8192: {e}", path.display()));
        let max_buf = [
            ("bvh_nodes", nodes_bytes),
            ("bvh_indices", bvh_idx_bytes),
            ("spheres", spheres_bytes),
            ("tri_geoms", tri_geoms_bytes),
            ("tri_attribs", tri_attribs_bytes),
        ]
        .into_iter()
        .max_by_key(|&(_, sz)| sz)
        .unwrap();
        eprintln!(
            "[gpu-limits] {:28} tris={:7} largest={} ({:.2} MiB) atlas={}x{}",
            path.file_name().unwrap().to_string_lossy(),
            loaded.scene.tri_geoms.len(),
            max_buf.0,
            max_buf.1 as f64 / (1024.0 * 1024.0),
            atlas.width,
            atlas.height
        );
        assert!(
            max_buf.1 <= default_max_binding,
            "{}: buffer {} ({} B) exceeds default 128 MiB WebGPU limit",
            path.display(),
            max_buf.0,
            max_buf.1
        );
        checked += 1;
    }
    assert!(checked >= 6, "expected >= 6 .rtscene bundles in web/dist/scenes");
}

#[test]
fn gpu_many_lights_matches_cpu_statistically() {
    let (w, h) = (96usize, 54usize);
    let scene = crate::scene::many_lights_scene(AccelMode::Bvh4);
    let cam = crate::scene::many_lights_camera(w as f64 / h as f64);
    assert_cpu_gpu_match("many-lights", &scene, &cam, (w, h), 512, 8, 0.04);
}

#[test]
fn gpu_restir_converges_to_mis_on_cornell_mesh_and_many_lights() {
    let (w, h) = (64usize, 36usize);
    let aspect = w as f64 / h as f64;
    let mean_rgb = |img: &[Color]| {
        let sum = img.iter().copied().fold(Color::default(), |a, b| a + b);
        sum / img.len() as f64
    };

    for (name, scene, cam, mis_spp, restir_spp, tol) in [
        (
            "cornell-mesh",
            cornell_mesh_scene(AccelMode::Bvh2),
            cornell_mesh_camera(aspect),
            512u32,
            64u32,
            0.015,
        ),
        (
            "many-lights",
            crate::scene::many_lights_scene(AccelMode::Bvh2),
            crate::scene::many_lights_camera(aspect),
            2048u32,
            128u32,
            0.025,
        ),
    ] {
        let Ok(mut gpu_mis) = GpuRenderer::new(&scene, &cam, w as u32, h as u32) else {
            eprintln!("skipping gpu_restir_converges_to_mis: no GPU adapter");
            return;
        };
        gpu_mis.set_depth(8);
        gpu_mis.render_samples(mis_spp);
        let mis_img = gpu_mis.read_image();

        let Ok(mut gpu_restir) = GpuRenderer::new(&scene, &cam, w as u32, h as u32) else {
            return;
        };
        gpu_restir.set_depth(8);
        gpu_restir.set_restir(true);
        gpu_restir.render_samples(restir_spp);
        let restir_img = gpu_restir.read_image();

        let m_mis = mean_rgb(&mis_img);
        let m_res = mean_rgb(&restir_img);
        let diff = (m_mis - m_res).length();
        eprintln!(
            "[restir-gpu] {name}: MIS({mis_spp} spp) mean={m_mis:?}, ReSTIR({restir_spp} spp) mean={m_res:?}, diff={diff:.5}"
        );
        assert!(
            diff < tol,
            "{name}: GPU ReSTIR mean {m_res:?} diverged from MIS mean {m_mis:?} (diff={diff:.5} >= {tol})"
        );
        assert!(gpu_restir.total_rays() > 0);
    }
}

#[test]
fn gpu_restir_banded_matches_unbanded() {
    let (w, h) = (64u32, 36u32);
    let scene = crate::scene::many_lights_scene(AccelMode::Bvh2);
    let cam = crate::scene::many_lights_camera(w as f64 / h as f64);

    let Ok(mut unbanded) = GpuRenderer::new(&scene, &cam, w, h) else {
        return;
    };
    unbanded.set_depth(4);
    unbanded.set_restir(true);
    unbanded.render_samples(8);
    let img_a = unbanded.read_image();

    let Ok(mut b1) = GpuRenderer::new(&scene, &cam, w, h) else {
        return;
    };
    b1.set_depth(4);
    b1.set_batch_size(1);
    b1.set_restir(true);
    b1.render_samples(8);
    let img_b1 = b1.read_image();

    let Ok(mut banded) = GpuRenderer::new(&scene, &cam, w, h) else {
        return;
    };
    banded.set_depth(4);
    banded.set_max_pixels_per_dispatch(512);
    banded.set_restir(true);
    banded.render_samples(8);
    let img_b = banded.read_image();

    let diff_batch = img_a
        .iter()
        .zip(img_b1.iter())
        .map(|(&a, &b)| (a - b).length())
        .fold(0.0f64, f64::max);
    let diff_band = img_b1
        .iter()
        .zip(img_b.iter())
        .map(|(&a, &b)| (a - b).length())
        .fold(0.0f64, f64::max);
    assert!(diff_band < 1e-4, "ReSTIR banded vs unbanded mismatch: {diff_band}");
    assert!(diff_batch < 1e-4, "ReSTIR batch4 vs batch1 mismatch: {diff_batch}");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_restir_hwrt_matches_flat() {
    TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(Some(TraversalMode::HardwareRt)));
    let (w, h) = (64u32, 36u32);
    let scene = crate::scene::many_lights_scene(AccelMode::None);
    let cam = crate::scene::many_lights_camera(w as f64 / h as f64);
    let hw_res = GpuRenderer::new(&scene, &cam, w, h);
    TEST_TRAVERSAL_OVERRIDE.with(|c| c.set(None));
    let Ok(mut gpu_hw) = hw_res else {
        eprintln!("skipping gpu_restir_hwrt_matches_flat: HWRT unsupported");
        return;
    };
    gpu_hw.set_depth(6);
    gpu_hw.set_restir(true);
    gpu_hw.render_samples(64);
    let hw_img = gpu_hw.read_image();

    let scene_sw = crate::scene::many_lights_scene(AccelMode::Bvh2);
    let mut gpu_sw = GpuRenderer::new(&scene_sw, &cam, w, h).unwrap();
    gpu_sw.set_depth(6);
    gpu_sw.set_restir(true);
    gpu_sw.render_samples(64);
    let sw_img = gpu_sw.read_image();

    let mean = |img: &[Color]| img.iter().copied().fold(Color::default(), |a, b| a + b) / img.len() as f64;
    let diff = (mean(&hw_img) - mean(&sw_img)).length();
    assert!(diff < 0.03, "ReSTIR HWRT vs flat mean diff {diff}");
}
