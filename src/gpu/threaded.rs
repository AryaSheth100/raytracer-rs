//! The threaded (skip-pointer) BVH, and its parts that change at runtime.

use super::*;

/// One entry of the threaded (skip-pointer) BVH: box, leaf ref (0 = inner) and the index
/// of the first entry after this entry's subtree.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ThreadEntry {
    pub(super) bmin: [f32; 3],
    pub(super) leaf: u32,
    pub(super) bmax: [f32; 3],
    pub(super) miss: u32,
}

/// Main ray directions with their own copy of the static list: +x, -x, +y, -y, +z, -z.
pub(super) const THREADED_ORDERS: usize = 6;

/// Largest threaded BVH stored in all six orders; bigger scenes get a single list.
pub(super) const MAX_ORDERED_BYTES: usize = 256 << 20;

/// The static list in every order (or just one if that would be too big for `max_bytes`),
/// one after the other, and the length of each. Links leaving a list go to the end of all of
/// them, where the dynamic spheres follow.
pub(super) fn build_threaded_orders(nodes: &[GpuBvhNode], root: u32, max_bytes: usize) -> (Vec<ThreadEntry>, u32) {
    if root == EMPTY_CHILD || (root & LEAF_BIT) != 0 || nodes.is_empty() {
        return (Vec::new(), 0);
    }
    let len = 2 * nodes.len() + 1;
    let bytes = len * THREADED_ORDERS * std::mem::size_of::<ThreadEntry>();
    if bytes > max_bytes.min(MAX_ORDERED_BYTES) {
        return (build_threaded(nodes, root, 0), 0);
    }
    let mut out = Vec::with_capacity(len * THREADED_ORDERS + 4 * DYNAMIC_SPHERE_HEADROOM);
    for order in 0..THREADED_ORDERS {
        append_threaded(nodes, root, order, (len * THREADED_ORDERS) as u32, &mut out);
    }
    (out, len as u32)
}

/// One list on its own.
pub(super) fn build_threaded(nodes: &[GpuBvhNode], root: u32, order: usize) -> Vec<ThreadEntry> {
    let mut out = Vec::new();
    if root != EMPTY_CHILD && (root & LEAF_BIT) == 0 && !nodes.is_empty() {
        append_threaded(nodes, root, order, 2 * nodes.len() as u32 + 1, &mut out);
    }
    out
}

/// Append the depth-first skip-pointer list of the flattened BVH2 (whose nodes store their
/// children's boxes). The first entry is the root's box. The child nearer to rays of direction
/// `order` (see `THREADED_ORDERS`) comes first. Links that leave the list go to `end`.
pub(super) fn append_threaded(nodes: &[GpuBvhNode], root: u32, order: usize, end: u32, out: &mut Vec<ThreadEntry>) {
    let (axis, backwards) = (order / 2, order % 2 == 1);
    let list_end = out.len() + 2 * nodes.len() + 1;
    let link = |next: usize| if next == list_end { end } else { next as u32 };
    let r = &nodes[root as usize];
    let root_min = [0, 1, 2].map(|a| r.left_min[a].min(r.right_min[a]));
    let root_max = [0, 1, 2].map(|a| r.left_max[a].max(r.right_max[a]));
    // Iterative DFS; `miss` is patched when a subtree is finished.
    enum Work {
        Visit(u32, [f32; 3], [f32; 3]),
        Close(usize),
    }
    let mut work = Vec::with_capacity(128);
    work.push(Work::Visit(root, root_min, root_max));
    while let Some(w) = work.pop() {
        match w {
            Work::Visit(child, bmin, bmax) => {
                let idx = out.len();
                if (child & LEAF_BIT) != 0 {
                    out.push(ThreadEntry { bmin, leaf: child, bmax, miss: link(idx + 1) });
                } else {
                    out.push(ThreadEntry { bmin, leaf: 0, bmax, miss: 0 });
                    let n = &nodes[child as usize];
                    let left = Work::Visit(n.left_child, n.left_min, n.left_max);
                    let right = Work::Visit(n.right_child, n.right_min, n.right_max);
                    let left_first = (n.left_min[axis] + n.left_max[axis] <= n.right_min[axis] + n.right_max[axis])
                        != backwards;
                    // Stack order: the last one pushed is visited first; closing comes last.
                    work.push(Work::Close(idx));
                    work.extend(if left_first { [right, left] } else { [left, right] });
                }
            }
            Work::Close(idx) => out[idx].miss = link(out.len()),
        }
    }
    debug_assert_eq!(out.len(), list_end);
}

/// Extra spheres that can be added to a dynamic scene at runtime.
pub const DYNAMIC_SPHERE_HEADROOM: usize = 96;

/// Movable spheres in the threaded BVH.
///
/// The threaded BVH is one depth-first list that is walked front to back, so appending the
/// entries of a second, small BVH over the spheres after the static mesh entries gives a
/// combined BVH without any change to the traversal shader. The region has a fixed capacity
/// (the entry count is a shader constant); unused entries are ended by a box that is never
/// hit and whose `miss` link leaves the list.
pub(super) struct DynamicRegion {
    /// Index of the first dynamic entry in the threaded list, and its byte offset.
    pub(super) first_entry: u32,
    pub(super) byte_offset: u64,
    pub(super) max_spheres: usize,
    pub(super) max_lights: usize,
    /// CPU copy of the material records, for edits.
    pub(super) materials: Vec<[f32; 4]>,
    /// Scene triangle index -> GPU triangle index, and GPU triangle -> material record.
    pub(super) tri_order: Vec<u32>,
    pub(super) tri_material: Vec<u32>,
    pub(super) props: Vec<PropRegion>,
    /// Byte offset of the threaded list.
    pub(super) base_offset: u64,
}

/// A prop's part of the threaded list: its BVH as built once, with boxes that are recomputed
/// around the triangles wherever they are now.
pub(super) struct PropRegion {
    pub(super) first_tri: u32,
    pub(super) first_entry: u32,
    /// Leaf reference and miss link of every entry. BVH nodes are stored depth first, so node
    /// i is entry i and a subtree ends where the next one starts.
    pub(super) links: Vec<(u32, u32)>,
}

impl PropRegion {
    pub(super) fn new(prop: &crate::props::Prop, first_tri: u32, first_entry: u32) -> Self {
        let nodes = prop.bvh.nodes();
        let mut links = vec![(0u32, 0u32); nodes.len()];
        for i in (0..nodes.len()).rev() {
            links[i] = match nodes[i] {
                BvhNode::Leaf { start, count, .. } => {
                    assert!(count <= 8, "prop BVH leaf too large");
                    let leaf = LEAF_BIT | LEAF_TRI_BIT | (count as u32 - 1) << 26 | (first_tri + start as u32);
                    (leaf, first_entry + i as u32 + 1)
                }
                BvhNode::Inner { right, .. } => (0, links[right].1),
            };
        }
        Self { first_tri, first_entry, links }
    }

    pub(super) fn entries(&self, scene: &Scene, prop: &crate::props::Prop) -> Vec<ThreadEntry> {
        let nodes = prop.bvh.nodes();
        let mut boxes = vec![Aabb::EMPTY; nodes.len()];
        for i in (0..nodes.len()).rev() {
            boxes[i] = match nodes[i] {
                BvhNode::Leaf { start, count, .. } => scene.tri_geoms[prop.tris.start + start..][..count]
                    .iter()
                    .fold(Aabb::EMPTY, |b, g| b.union(Aabb::of_triangle(g))),
                BvhNode::Inner { left, right, .. } => boxes[left].union(boxes[right]),
            };
        }
        boxes
            .iter()
            .zip(&self.links)
            .map(|(b, &(leaf, miss))| {
                let (bmin, bmax) = aabb_to_f32_conservative(*b);
                ThreadEntry { bmin, leaf, bmax, miss }
            })
            .collect()
    }
}

pub(super) fn tri_bounds(scene: &Scene) -> ([f32; 3], [f32; 3]) {
    let mut b = Aabb::of_triangle(&scene.tri_geoms[0]);
    for t in &scene.tri_geoms[1..] {
        b = b.union(Aabb::of_triangle(t));
    }
    aabb_to_f32_conservative(b)
}

/// Conservative f32 box (min, max).
pub(super) type Box3 = ([f32; 3], [f32; 3]);

pub(super) fn sphere_box(s: &Sphere) -> Box3 {
    aabb_to_f32_conservative(Aabb::of_sphere(s))
}

pub(super) fn union_box(a: Box3, b: Box3) -> Box3 {
    (std::array::from_fn(|k| a.0[k].min(b.0[k])), std::array::from_fn(|k| a.1[k].max(b.1[k])))
}

pub(super) fn half_area(b: &Box3) -> f64 {
    let d: [f64; 3] = std::array::from_fn(|k| (b.1[k] - b.0[k]) as f64);
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
}

/// Threaded BVH over the spheres (one per leaf, full SAH sweep), padded to `2 * capacity`
/// entries. Links are absolute, starting at `first`.
pub(super) fn sphere_entries(spheres: &[Sphere], first: u32, capacity: usize) -> Vec<ThreadEntry> {
    fn build(items: &mut [(u32, Box3)], first: u32, out: &mut Vec<ThreadEntry>) {
        let bounds = items.iter().skip(1).fold(items[0].1, |a, b| union_box(a, b.1));
        let me = out.len();
        out.push(ThreadEntry { bmin: bounds.0, leaf: 0, bmax: bounds.1, miss: 0 });
        if items.len() == 1 {
            // Direct sphere leaf of one primitive (see `test_leaf` in WGSL).
            out[me].leaf = LEAF_BIT | items[0].0;
        } else {
            let n = items.len();
            let mut best = (f64::INFINITY, 0usize, n / 2);
            let sort = |items: &mut [(u32, Box3)], k: usize| {
                items.sort_by(|a, b| (a.1 .0[k] + a.1 .1[k]).total_cmp(&(b.1 .0[k] + b.1 .1[k])));
            };
            for axis in 0..3 {
                sort(items, axis);
                let mut right = vec![0.0; n];
                let mut acc = items[n - 1].1;
                for i in (1..n).rev() {
                    acc = union_box(acc, items[i].1);
                    right[i] = half_area(&acc);
                }
                let mut acc = items[0].1;
                for i in 1..n {
                    let cost = half_area(&acc) * i as f64 + right[i] * (n - i) as f64;
                    if cost < best.0 {
                        best = (cost, axis, i);
                    }
                    acc = union_box(acc, items[i].1);
                }
            }
            sort(items, best.1);
            let (l, r) = items.split_at_mut(best.2);
            build(l, first, out);
            build(r, first, out);
        }
        out[me].miss = first + out.len() as u32;
    }
    let total = 2 * capacity;
    let mut out = Vec::with_capacity(total);
    let mut items: Vec<_> = spheres.iter().take(capacity).enumerate().map(|(i, s)| (i as u32, sphere_box(s))).collect();
    if !items.is_empty() {
        build(&mut items, first, &mut out);
    }
    let end = first + total as u32;
    // A point beyond every ray's reach. (An inverted box would be hit by *every* ray: the slab
    // test sorts its corners.)
    out.resize(total, ThreadEntry { bmin: [1e30; 3], leaf: 0, bmax: [1e30; 3], miss: end });
    out
}

/// Smallest / largest traversal stack compiled into the shader.
pub(super) const MIN_STACK_SIZE: u32 = 32;
pub(super) const MAX_STACK_SIZE: u32 = 128;

/// Maximum number of inner nodes on any root-to-leaf path of the flattened BVH.
/// Near-child-first traversal defers at most one sibling per inner node on the
/// current path, so this bounds the number of live stack entries.
pub(super) fn gpu_bvh_inner_depth(nodes: &[GpuBvhNode], root: u32) -> u32 {
    if root == EMPTY_CHILD || (root & LEAF_BIT) != 0 || nodes.is_empty() {
        return 0;
    }
    let mut max_depth = 0u32;
    let mut stack = vec![(root, 1u32)];
    while let Some((idx, depth)) = stack.pop() {
        max_depth = max_depth.max(depth);
        let node = &nodes[idx as usize];
        for child in [node.left_child, node.right_child] {
            if (child & LEAF_BIT) == 0 && child != EMPTY_CHILD {
                stack.push((child, depth + 1));
            }
        }
    }
    max_depth
}

/// Traversal stack size for a BVH: at least the inner-node depth, rounded up to a
/// multiple of 8, never below the tuned default of 32.
pub(super) fn stack_size_for_depth(depth: u32) -> u32 {
    depth.div_ceil(8).saturating_mul(8).clamp(MIN_STACK_SIZE, MAX_STACK_SIZE)
}
