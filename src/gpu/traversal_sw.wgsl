// Software BVH2 traversal (Stack, Flat, Threaded) appended to pathtracer.wgsl.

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

@group(0) @binding(1) var<storage, read> bvh_nodes: array<vec4<f32>>;

// Nodes are stored as plain vec4s so that a threaded entry (half a node) loads only its own
// 32 bytes; browsers' shader compilers do not trim unused struct members.
fn node_at(i: u32) -> BvhNode {
    let a = bvh_nodes[i * 4u];
    let b = bvh_nodes[i * 4u + 1u];
    let c = bvh_nodes[i * 4u + 2u];
    let d = bvh_nodes[i * 4u + 3u];
    return BvhNode(a.xyz, bitcast<u32>(a.w), b.xyz, bitcast<u32>(b.w), c.xyz, bitcast<u32>(c.w), d.xyz, bitcast<u32>(d.w));
}
// [0 .. prim_order_offset): BvhLeaf pairs (start, count); [prim_order_offset ..): prim_order
@group(0) @binding(2) var<storage, read> bvh_indices: array<u32>;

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

fn test_leaf(
    leaf_ref: u32,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    wr: WoopRay,
    has_tris: bool,
    t_min: f32,
    ignore_idx: u32,
    closest: ptr<function, f32>,
    best_prim: ptr<function, u32>,
    best_b0: ptr<function, f32>,
    best_b1: ptr<function, f32>,
) {
    if ((leaf_ref & MIXED_LEAF_BIT) == 0u) {
        let count = ((leaf_ref >> 26u) & 7u) + 1u;
        let base = leaf_ref & 0x03ffffffu;
        if (!has_tris || (leaf_ref & LEAF_TRI_BIT) == 0u) {
            for (var si: u32 = base; si < base + count; si = si + 1u) {
                if (si == ignore_idx) { continue; }
                let t = hit_sphere(spheres[si].center_radius, origin, unit_dir, t_min, *closest);
                if (t > 0.0) {
                    *closest = t;
                    *best_prim = si;
                }
            }
        } else {
            for (var ti: u32 = base; ti < base + count; ti = ti + 1u) {
                let k = ti | PRIM_TRI_BIT;
                if (k == ignore_idx) { continue; }
                let res = hit_triangle_woop(tri_geom[ti], origin, wr, t_min, *closest);
                if (res.x > 0.0) {
                    *closest = res.x;
                    *best_prim = k;
                    *best_b0 = res.y;
                    *best_b1 = res.z;
                }
            }
        }
        return;
    }

    let leaf_idx = leaf_ref & 0x3fffffffu;
    let start = bvh_indices[leaf_idx * 2u] + params.prim_order_offset;
    let count = bvh_indices[leaf_idx * 2u + 1u];
    let end = start + count;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let k = bvh_indices[i];
        let prim_id = k & (~PRIM_ALPHA_BIT);
        if (prim_id == ignore_idx) { continue; }
        if (!has_tris || (k & PRIM_TRI_BIT) == 0u) {
            let t = hit_sphere(spheres[k].center_radius, origin, unit_dir, t_min, *closest);
            if (t > 0.0) {
                *closest = t;
                *best_prim = k;
            }
        } else {
            let ti = k & PRIM_INDEX_MASK;
            let res = hit_triangle_woop(tri_geom[ti], origin, wr, t_min, *closest);
            if (res.x > 0.0) {
                if (HAS_ALPHA && (k & PRIM_ALPHA_BIT) != 0u && !alpha_pass(ti, res.y, res.z)) {
                    continue;
                }
                *closest = res.x;
                *best_prim = prim_id;
                *best_b0 = res.y;
                *best_b1 = res.z;
            }
        }
    }
}

fn test_sphere_leaf(
    leaf_ref: u32,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    ignore_idx: u32,
    closest: ptr<function, f32>,
    best_idx: ptr<function, u32>,
) {
    if ((leaf_ref & MIXED_LEAF_BIT) == 0u) {
        let count = ((leaf_ref >> 26u) & 7u) + 1u;
        let base = leaf_ref & 0x03ffffffu;
        for (var i: u32 = base; i < base + count; i = i + 1u) {
            if (i == ignore_idx) { continue; }
            let t = hit_sphere(spheres[i].center_radius, origin, unit_dir, t_min, *closest);
            if (t > 0.0) {
                *closest = t;
                *best_idx = i;
            }
        }
        return;
    }
    let leaf_idx = leaf_ref & 0x3fffffffu;
    let start = bvh_indices[leaf_idx * 2u] + params.prim_order_offset;
    let count = bvh_indices[leaf_idx * 2u + 1u];
    let end = start + count;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let k = bvh_indices[i];
        if (k == ignore_idx) { continue; }
        let t = hit_sphere(spheres[k].center_radius, origin, unit_dir, t_min, *closest);
        if (t > 0.0) {
            *closest = t;
            *best_idx = k;
        }
    }
}

fn hit_scene_spheres(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_idx = EMPTY_NODE;

    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_idx, 0.0, 0.0);
    }

    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
        return Hit(closest, best_idx, 0.0, 0.0);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var stack_t: array<f32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    // Watchdog: a correct traversal visits each inner node at most once, so more than
    // NODE_COUNT iterations can only mean corrupt data (e.g. an out-of-range read) or a
    // miscompile. Bail out instead of spinning until the OS resets the GPU (TDR).
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = node_at(cur);
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);

        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            test_sphere_leaf(node.left_child, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            test_sphere_leaf(node.right_child, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            hit_r = false;
        }

        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                // STACK_SIZE >= the BVH's inner-node depth (set from Rust), so this
                // guard never drops a node in practice; it only prevents OOB indexing.
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.right_child;
                    stack_t[sp] = t_r;
                    sp = sp + 1u;
                }
                cur = node.left_child;
            } else {
                // STACK_SIZE >= the BVH's inner-node depth (set from Rust), so this
                // guard never drops a node in practice; it only prevents OOB indexing.
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.left_child;
                    stack_t[sp] = t_l;
                    sp = sp + 1u;
                }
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

    return Hit(closest, best_idx, 0.0, 0.0);
}

fn hit_scene_mixed(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_prim = EMPTY_NODE;
    var best_b0 = 0.0;
    var best_b1 = 0.0;

    if (params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_prim, 0.0, 0.0);
    }

    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_leaf(
            params.bvh_root,
            origin, unit_dir, wr, true, t_min, ignore_idx,
            &closest, &best_prim, &best_b0, &best_b1
        );
        return Hit(closest, best_prim, best_b0, best_b1);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var stack_t: array<f32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    // Watchdog: a correct traversal visits each inner node at most once, so more than
    // NODE_COUNT iterations can only mean corrupt data (e.g. an out-of-range read) or a
    // miscompile. Bail out instead of spinning until the OS resets the GPU (TDR).
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = node_at(cur);
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);

        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            test_leaf(
                node.left_child,
                origin, unit_dir, wr, true, t_min, ignore_idx,
                &closest, &best_prim, &best_b0, &best_b1
            );
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            test_leaf(
                node.right_child,
                origin, unit_dir, wr, true, t_min, ignore_idx,
                &closest, &best_prim, &best_b0, &best_b1
            );
            hit_r = false;
        }

        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                // STACK_SIZE >= the BVH's inner-node depth (set from Rust), so this
                // guard never drops a node in practice; it only prevents OOB indexing.
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.right_child;
                    stack_t[sp] = t_r;
                    sp = sp + 1u;
                }
                cur = node.left_child;
            } else {
                // STACK_SIZE >= the BVH's inner-node depth (set from Rust), so this
                // guard never drops a node in practice; it only prevents OOB indexing.
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.left_child;
                    stack_t[sp] = t_l;
                    sp = sp + 1u;
                }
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

    return Hit(closest, best_prim, best_b0, best_b1);
}

// --- Alternative BVH traversals (TRAVERSAL_MODE, injected from Rust) ---
// 0 = stack traversal with a (node, t) stack and a nested pop loop (default, fastest).
// 1 = "flat": one u32 stack array, one loop, no nested loop (same shape as the shadow-ray
//     traversals).
// 2 = "threaded": stackless skip-pointer BVH. Entries are a depth-first list where each
//     entry stores its box, a leaf reference (0 for inner) and a "miss" index (the entry
//     after its subtree). No arrays, one loop, and the index only ever increases, so the
//     loop terminates by construction. Chrome's D3D12 backend hung on AMD RDNA4 in the
//     stack traversal (diagnostics: only steps that traverse the BVH hang) while
//     Firefox/D3D12 and Chrome/Vulkan ran it fine.

struct ThreadEntry {
    bmin: vec3<f32>,
    leaf: u32,
    bmax: vec3<f32>,
    miss: u32,
};

// Two 32-byte entries are packed per 64-byte BvhNode, appended after the regular nodes.
fn threaded_entry(i: u32) -> ThreadEntry {
    let a = bvh_nodes[THREADED_BASE * 4u + i * 2u];
    let b = bvh_nodes[THREADED_BASE * 4u + i * 2u + 1u];
    return ThreadEntry(a.xyz, bitcast<u32>(a.w), b.xyz, bitcast<u32>(b.w));
}

// The static tree is stored once per main ray direction (+x, -x, +y, -y, +z, -z), each list
// visiting the nearer child first, so rays find close hits early and skip more boxes. All
// lists lead on to the dynamic spheres (if any) at the end.
fn threaded_start(d: vec3<f32>) -> u32 {
    let a = abs(d);
    var order = select(4u, 5u, d.z < 0.0);
    if (a.x >= a.y && a.x >= a.z) {
        order = select(0u, 1u, d.x < 0.0);
    } else if (a.y >= a.z) {
        order = select(2u, 3u, d.y < 0.0);
    }
    return order * params.threaded_stride;
}

fn hit_spheres_threaded(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_idx = EMPTY_NODE;
    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_idx, 0.0, 0.0);
    }
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
        return Hit(closest, best_idx, 0.0, 0.0);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var i: u32 = threaded_start(unit_dir);
    loop {
        if (i >= params.threaded_count) {
            break;
        }
        let e = threaded_entry(i);
        var next = e.miss;
        if (hit_aabb(e.bmin, e.bmax, origin, inv_dir, t_min, closest) <= closest) {
            if (e.leaf != 0u) {
                test_sphere_leaf(e.leaf, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            } else {
                next = i + 1u;
            }
        }
        i = max(next, i + 1u); // strictly increasing: guaranteed termination
    }
    return Hit(closest, best_idx, 0.0, 0.0);
}

fn hit_mixed_threaded(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_prim = EMPTY_NODE;
    var best_b0 = 0.0;
    var best_b1 = 0.0;
    if (params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_prim, 0.0, 0.0);
    }
    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_leaf(params.bvh_root, origin, unit_dir, wr, true, t_min, ignore_idx,
                  &closest, &best_prim, &best_b0, &best_b1);
        return Hit(closest, best_prim, best_b0, best_b1);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var i: u32 = threaded_start(unit_dir);
    loop {
        if (i >= params.threaded_count) {
            break;
        }
        let e = threaded_entry(i);
        var next = e.miss;
        if (hit_aabb(e.bmin, e.bmax, origin, inv_dir, t_min, closest) <= closest) {
            if (e.leaf != 0u) {
                test_leaf(e.leaf, origin, unit_dir, wr, true, t_min, ignore_idx,
                          &closest, &best_prim, &best_b0, &best_b1);
            } else {
                next = i + 1u;
            }
        }
        i = max(next, i + 1u);
    }
    return Hit(closest, best_prim, best_b0, best_b1);
}

fn occluded_threaded(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore1: u32, ignore2: u32) -> bool {
    if (params.bvh_root == EMPTY_NODE || (!HAS_TRIS && params.sphere_count == 0u)) {
        return false;
    }
    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        if (HAS_TRIS) {
            return occluded_leaf(params.bvh_root, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2);
        }
        return occluded_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, t_max, ignore1, ignore2);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var i: u32 = 0u;
    loop {
        if (i >= params.threaded_count) {
            break;
        }
        let e = threaded_entry(i);
        var next = e.miss;
        if (hit_aabb(e.bmin, e.bmax, origin, inv_dir, t_min, t_max) <= t_max) {
            if (e.leaf != 0u) {
                var blocked = false;
                if (HAS_TRIS) {
                    blocked = occluded_leaf(e.leaf, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2);
                } else {
                    blocked = occluded_sphere_leaf(e.leaf, origin, unit_dir, t_min, t_max, ignore1, ignore2);
                }
                if (blocked) {
                    return true;
                }
            } else {
                next = i + 1u;
            }
        }
        i = max(next, i + 1u);
    }
    return false;
}

// Flat-loop stack traversal (TRAVERSAL_MODE 1): one u32 stack, one loop, no nested loop.
fn hit_spheres_flat(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_idx = EMPTY_NODE;
    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_idx, 0.0, 0.0);
    }
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
        return Hit(closest, best_idx, 0.0, 0.0);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = node_at(cur);
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);
        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;
        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            test_sphere_leaf(node.left_child, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            test_sphere_leaf(node.right_child, origin, unit_dir, t_min, ignore_idx, &closest, &best_idx);
            hit_r = false;
        }
        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);
        if (hit_l && hit_r) {
            let near_left = t_l <= t_r;
            if (sp < STACK_SIZE) {
                stack_node[sp] = select(node.left_child, node.right_child, near_left);
                sp = sp + 1u;
            }
            cur = select(node.right_child, node.left_child, near_left);
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            cur = stack_node[sp];
        }
    }
    return Hit(closest, best_idx, 0.0, 0.0);
}

fn hit_mixed_flat(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    var closest = min(t_max, 1e20);
    var best_prim = EMPTY_NODE;
    var best_b0 = 0.0;
    var best_b1 = 0.0;
    if (params.bvh_root == EMPTY_NODE) {
        return Hit(closest, best_prim, 0.0, 0.0);
    }
    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        test_leaf(params.bvh_root, origin, unit_dir, wr, true, t_min, ignore_idx,
                  &closest, &best_prim, &best_b0, &best_b1);
        return Hit(closest, best_prim, best_b0, best_b1);
    }
    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = node_at(cur);
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, closest);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, closest);
        var hit_l = t_l <= closest;
        var hit_r = t_r <= closest;
        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            test_leaf(node.left_child, origin, unit_dir, wr, true, t_min, ignore_idx,
                      &closest, &best_prim, &best_b0, &best_b1);
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            test_leaf(node.right_child, origin, unit_dir, wr, true, t_min, ignore_idx,
                      &closest, &best_prim, &best_b0, &best_b1);
            hit_r = false;
        }
        hit_l = hit_l && (t_l <= closest);
        hit_r = hit_r && (t_r <= closest);
        if (hit_l && hit_r) {
            let near_left = t_l <= t_r;
            if (sp < STACK_SIZE) {
                stack_node[sp] = select(node.left_child, node.right_child, near_left);
                sp = sp + 1u;
            }
            cur = select(node.right_child, node.left_child, near_left);
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            cur = stack_node[sp];
        }
    }
    return Hit(closest, best_prim, best_b0, best_b1);
}

fn hit_scene(origin: vec3<f32>, unit_dir: vec3<f32>, t_min: f32, t_max: f32, ignore_idx: u32) -> Hit {
    if (debug_brute_force()) {
        return hit_spheres_brute(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    if (TRAVERSAL_MODE == 2u) {
        if (!HAS_TRIS) {
            return hit_spheres_threaded(origin, unit_dir, t_min, t_max, ignore_idx);
        }
        return hit_mixed_threaded(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    if (TRAVERSAL_MODE == 1u) {
        if (!HAS_TRIS) {
            return hit_spheres_flat(origin, unit_dir, t_min, t_max, ignore_idx);
        }
        return hit_mixed_flat(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    if (!HAS_TRIS) {
        return hit_scene_spheres(origin, unit_dir, t_min, t_max, ignore_idx);
    }
    return hit_scene_mixed(origin, unit_dir, t_min, t_max, ignore_idx);
}

fn occluded_leaf(
    leaf_ref: u32,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    wr: WoopRay,
    has_tris: bool,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if ((leaf_ref & MIXED_LEAF_BIT) == 0u) {
        let count = ((leaf_ref >> 26u) & 7u) + 1u;
        let base = leaf_ref & 0x03ffffffu;
        if (!has_tris || (leaf_ref & LEAF_TRI_BIT) == 0u) {
            for (var si: u32 = base; si < base + count; si = si + 1u) {
                if (si == ignore1 || si == ignore2) { continue; }
                if (hit_sphere(spheres[si].center_radius, origin, unit_dir, t_min, t_max) > 0.0) {
                    return true;
                }
            }
        } else {
            for (var ti: u32 = base; ti < base + count; ti = ti + 1u) {
                let k = ti | PRIM_TRI_BIT;
                if (k == ignore1 || k == ignore2) { continue; }
                if (hit_triangle_woop_any(tri_geom[ti], origin, wr, t_min, t_max)) {
                    return true;
                }
            }
        }
        return false;
    }

    let leaf_idx = leaf_ref & 0x3fffffffu;
    let start = bvh_indices[leaf_idx * 2u] + params.prim_order_offset;
    let count = bvh_indices[leaf_idx * 2u + 1u];
    let end = start + count;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let k = bvh_indices[i];
        let prim_id = k & (~PRIM_ALPHA_BIT);
        if (prim_id == ignore1 || prim_id == ignore2) { continue; }
        if (!has_tris || (k & PRIM_TRI_BIT) == 0u) {
            if (hit_sphere(spheres[k].center_radius, origin, unit_dir, t_min, t_max) > 0.0) {
                return true;
            }
        } else {
            let ti = k & PRIM_INDEX_MASK;
            if (HAS_ALPHA && (k & PRIM_ALPHA_BIT) != 0u) {
                let res = hit_triangle_woop(tri_geom[ti], origin, wr, t_min, t_max);
                if (res.x > 0.0 && alpha_pass(ti, res.y, res.z)) {
                    return true;
                }
            } else if (hit_triangle_woop_any(tri_geom[ti], origin, wr, t_min, t_max)) {
                return true;
            }
        }
    }
    return false;
}

fn occluded_sphere_leaf(
    leaf_ref: u32,
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if ((leaf_ref & MIXED_LEAF_BIT) == 0u) {
        let count = ((leaf_ref >> 26u) & 7u) + 1u;
        let base = leaf_ref & 0x03ffffffu;
        for (var i: u32 = base; i < base + count; i = i + 1u) {
            if (i == ignore1 || i == ignore2) { continue; }
            if (hit_sphere(spheres[i].center_radius, origin, unit_dir, t_min, t_max) > 0.0) {
                return true;
            }
        }
        return false;
    }
    let leaf_idx = leaf_ref & 0x3fffffffu;
    let start = bvh_indices[leaf_idx * 2u] + params.prim_order_offset;
    let count = bvh_indices[leaf_idx * 2u + 1u];
    let end = start + count;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let k = bvh_indices[i];
        if (k == ignore1 || k == ignore2) { continue; }
        if (hit_sphere(spheres[k].center_radius, origin, unit_dir, t_min, t_max) > 0.0) {
            return true;
        }
    }
    return false;
}

fn occluded_spheres(
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if (params.sphere_count == 0u || params.bvh_root == EMPTY_NODE) {
        return false;
    }
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        return occluded_sphere_leaf(params.bvh_root, origin, unit_dir, t_min, t_max, ignore1, ignore2);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    // Watchdog: a correct traversal visits each inner node at most once, so more than
    // NODE_COUNT iterations can only mean corrupt data (e.g. an out-of-range read) or a
    // miscompile. Bail out instead of spinning until the OS resets the GPU (TDR).
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = node_at(cur);
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, t_max);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, t_max);

        var hit_l = t_l <= t_max;
        var hit_r = t_r <= t_max;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            if (occluded_sphere_leaf(node.left_child, origin, unit_dir, t_min, t_max, ignore1, ignore2)) {
                return true;
            }
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            if (occluded_sphere_leaf(node.right_child, origin, unit_dir, t_min, t_max, ignore1, ignore2)) {
                return true;
            }
            hit_r = false;
        }

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.right_child;
                    sp = sp + 1u;
                }
                cur = node.left_child;
            } else {
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.left_child;
                    sp = sp + 1u;
                }
                cur = node.right_child;
            }
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            cur = stack_node[sp];
        }
    }
    return false;
}

fn occluded_mixed(
    origin: vec3<f32>,
    unit_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
    ignore1: u32,
    ignore2: u32,
) -> bool {
    if (params.bvh_root == EMPTY_NODE) {
        return false;
    }
    let wr = make_woop_ray(unit_dir);
    if ((params.bvh_root & LEAF_BIT) != 0u) {
        return occluded_leaf(params.bvh_root, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2);
    }

    let inv_dir = safe_inv_dir(unit_dir);
    var stack_node: array<u32, STACK_SIZE>;
    var sp: u32 = 0u;
    var cur: u32 = params.bvh_root;

    // Watchdog: a correct traversal visits each inner node at most once, so more than
    // NODE_COUNT iterations can only mean corrupt data (e.g. an out-of-range read) or a
    // miscompile. Bail out instead of spinning until the OS resets the GPU (TDR).
    var visits: u32 = 0u;
    loop {
        visits = visits + 1u;
        if (visits > NODE_COUNT) {
            break;
        }
        let node = node_at(cur);
        let t_l = hit_aabb(node.left_min, node.left_max, origin, inv_dir, t_min, t_max);
        let t_r = hit_aabb(node.right_min, node.right_max, origin, inv_dir, t_min, t_max);

        var hit_l = t_l <= t_max;
        var hit_r = t_r <= t_max;

        if (hit_l && (node.left_child & LEAF_BIT) != 0u) {
            if (occluded_leaf(node.left_child, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2)) {
                return true;
            }
            hit_l = false;
        }
        if (hit_r && (node.right_child & LEAF_BIT) != 0u) {
            if (occluded_leaf(node.right_child, origin, unit_dir, wr, true, t_min, t_max, ignore1, ignore2)) {
                return true;
            }
            hit_r = false;
        }

        if (hit_l && hit_r) {
            if (t_l <= t_r) {
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.right_child;
                    sp = sp + 1u;
                }
                cur = node.left_child;
            } else {
                if (sp < STACK_SIZE) {
                    stack_node[sp] = node.left_child;
                    sp = sp + 1u;
                }
                cur = node.right_child;
            }
        } else if (hit_l) {
            cur = node.left_child;
        } else if (hit_r) {
            cur = node.right_child;
        } else {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            cur = stack_node[sp];
        }
    }
    return false;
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
    if (TRAVERSAL_MODE == 2u) {
        return occluded_threaded(origin, unit_dir, t_min, t_max, ignore1, ignore2);
    }
    if (!HAS_TRIS) {
        return occluded_spheres(origin, unit_dir, t_min, t_max, ignore1, ignore2);
    }
    return occluded_mixed(origin, unit_dir, t_min, t_max, ignore1, ignore2);
}

