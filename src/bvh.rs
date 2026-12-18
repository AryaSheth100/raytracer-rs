//! Bounding volume hierarchies (BVH2 and 4-wide SIMD BVH4) built with the
//! surface area heuristic (SAH).
//!
//! Testing a ray against every sphere costs O(n) per ray. A BVH wraps groups
//! of nearby spheres in axis-aligned boxes, nested into a tree, so a ray that
//! misses a box skips everything inside it. Typical cost drops to O(log n).
//!
//! Construction first builds a binary SAH BVH (`Bvh`) using 12-bucket binning
//! per axis. `Bvh4` then collapses that binary tree into a 4-wide tree where
//! each inner node stores its up to 4 child AABBs in structure-of-arrays (SoA)
//! `f32` layout (`[f32; 4]` per coordinate), allowing all 4 child boxes to be
//! tested simultaneously with SSE on `x86_64` (or a clean scalar fallback on
//! other architectures including `wasm32`). Hit children are ordered
//! front-to-back by entry distance `t` so closer hits prune farther subtrees.

use crate::scene::{Hit, Ray, Sphere};
use crate::vec3::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    pub fn of_sphere(s: &Sphere) -> Aabb {
        let r = Vec3::new(s.radius.abs(), s.radius.abs(), s.radius.abs());
        Aabb {
            min: s.center - r,
            max: s.center + r,
        }
    }

    pub fn union(self, o: Aabb) -> Aabb {
        Aabb {
            min: Vec3::new(self.min.x.min(o.min.x), self.min.y.min(o.min.y), self.min.z.min(o.min.z)),
            max: Vec3::new(self.max.x.max(o.max.x), self.max.y.max(o.max.y), self.max.z.max(o.max.z)),
        }
    }

    pub fn grow(self, p: Vec3) -> Aabb {
        self.union(Aabb { min: p, max: p })
    }

    pub fn surface_area(&self) -> f64 {
        let d = self.max - self.min;
        if d.x < 0.0 {
            return 0.0;
        }
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// Slab test: intersect the ray's parameter interval with the three pairs
    /// of axis-aligned planes. `inv` is 1/direction (infinite components are fine).
    #[inline]
    pub fn hit(&self, origin: Vec3, inv: Vec3, mut t_min: f64, mut t_max: f64) -> bool {
        for (o, i, lo, hi) in [
            (origin.x, inv.x, self.min.x, self.max.x),
            (origin.y, inv.y, self.min.y, self.max.y),
            (origin.z, inv.z, self.min.z, self.max.z),
        ] {
            let mut t0 = (lo - o) * i;
            let mut t1 = (hi - o) * i;
            if i < 0.0 {
                std::mem::swap(&mut t0, &mut t1);
            }
            // NaN (0 * inf when the origin lies on a slab plane) must not shrink the interval.
            if t0 > t_min {
                t_min = t0;
            }
            if t1 < t_max {
                t_max = t1;
            }
            if t_max < t_min {
                return false;
            }
        }
        true
    }
}

fn axis(v: Vec3, a: usize) -> f64 {
    match a {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

#[derive(Clone, Copy, Debug)]
pub enum BvhNode {
    /// Primitives `order[start..start + count]`.
    Leaf { bounds: Aabb, start: usize, count: usize },
    /// Children at indices `left` and `right`; `axis` is the split axis.
    Inner { bounds: Aabb, left: usize, right: usize, axis: usize },
}
type Node = BvhNode;

pub struct Bvh {
    nodes: Vec<Node>,
    order: Vec<usize>,
}

const BINS: usize = 12;
const MAX_LEAF: usize = 4;
const MAX_DEPTH: usize = 64;

impl Bvh {
    pub fn build(spheres: &[Sphere]) -> Bvh {
        let boxes: Vec<Aabb> = spheres.iter().map(Aabb::of_sphere).collect();
        let centers: Vec<Vec3> = spheres.iter().map(|s| s.center).collect();
        let mut bvh = Bvh {
            nodes: Vec::with_capacity(2 * spheres.len().max(1)),
            order: (0..spheres.len()).collect(),
        };
        if !spheres.is_empty() {
            bvh.build_node(&boxes, &centers, 0, spheres.len(), 0);
        }
        bvh
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[allow(dead_code)]
    pub fn nodes(&self) -> &[BvhNode] {
        &self.nodes
    }

    #[allow(dead_code)]
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    pub fn depth(&self) -> usize {
        fn d(nodes: &[Node], i: usize) -> usize {
            match nodes[i] {
                Node::Leaf { .. } => 1,
                Node::Inner { left, right, .. } => 1 + d(nodes, left).max(d(nodes, right)),
            }
        }
        if self.nodes.is_empty() { 0 } else { d(&self.nodes, 0) }
    }

    /// Every primitive index appears in exactly one leaf.
    #[cfg(test)]
    pub fn leaf_indices(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for n in &self.nodes {
            if let Node::Leaf { start, count, .. } = *n {
                out.extend_from_slice(&self.order[start..start + count]);
            }
        }
        out
    }

    fn build_node(
        &mut self,
        boxes: &[Aabb],
        centers: &[Vec3],
        start: usize,
        end: usize,
        depth: usize,
    ) -> usize {
        let idx = &mut self.order[start..end];
        let bounds = idx.iter().fold(Aabb::EMPTY, |b, &i| b.union(boxes[i]));
        let cbounds = idx.iter().fold(Aabb::EMPTY, |b, &i| b.grow(centers[i]));
        let count = end - start;
        let me = self.nodes.len();
        self.nodes.push(Node::Leaf { bounds, start, count });
        if count <= 1 || depth >= MAX_DEPTH {
            return me;
        }

        // Binned SAH over all three axes.
        let leaf_cost = count as f64;
        let mut best = (f64::INFINITY, 0usize, 0usize); // (cost, axis, split bin)
        for a in 0..3 {
            let lo = axis(cbounds.min, a);
            let extent = axis(cbounds.max, a) - lo;
            if extent <= 1e-12 {
                continue;
            }
            let mut bin_box = [Aabb::EMPTY; BINS];
            let mut bin_cnt = [0usize; BINS];
            for &i in idx.iter() {
                let b = (((axis(centers[i], a) - lo) / extent) * BINS as f64) as usize;
                let b = b.min(BINS - 1);
                bin_box[b] = bin_box[b].union(boxes[i]);
                bin_cnt[b] += 1;
            }
            // sweep: cost of splitting after bin k
            let mut left_area = [0.0; BINS - 1];
            let mut left_cnt = [0usize; BINS - 1];
            let (mut acc, mut n) = (Aabb::EMPTY, 0);
            for k in 0..BINS - 1 {
                acc = acc.union(bin_box[k]);
                n += bin_cnt[k];
                left_area[k] = acc.surface_area();
                left_cnt[k] = n;
            }
            let (mut acc, mut n) = (Aabb::EMPTY, 0);
            for k in (1..BINS).rev() {
                acc = acc.union(bin_box[k]);
                n += bin_cnt[k];
                let (ln, rn) = (left_cnt[k - 1], n);
                if ln == 0 || rn == 0 {
                    continue;
                }
                let cost = 0.125 + (left_area[k - 1] * ln as f64 + acc.surface_area() * rn as f64)
                    / bounds.surface_area().max(1e-300);
                if cost < best.0 {
                    best = (cost, a, k);
                }
            }
        }

        let (cost, a, split) = best;
        if !cost.is_finite() || (cost >= leaf_cost && count <= MAX_LEAF) {
            return me; // splitting doesn't pay off (or all centroids coincide)
        }
        let lo = axis(cbounds.min, a);
        let extent = axis(cbounds.max, a) - lo;
        let idx = &mut self.order[start..end];
        // partition in place: bins < split go left
        let mut i = 0;
        let mut j = idx.len();
        while i < j {
            let b = ((((axis(centers[idx[i]], a) - lo) / extent) * BINS as f64) as usize).min(BINS - 1);
            if b < split {
                i += 1;
            } else {
                j -= 1;
                idx.swap(i, j);
            }
        }
        let mid = start + i;
        let left = self.build_node(boxes, centers, start, mid, depth + 1);
        let right = self.build_node(boxes, centers, mid, end, depth + 1);
        self.nodes[me] = Node::Inner { bounds, left, right, axis: a };
        me
    }

    /// Closest hit in (t_min, t_max), or None.
    pub fn hit(&self, spheres: &[Sphere], ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = Vec3::new(1.0 / ray.dir.x, 1.0 / ray.dir.y, 1.0 / ray.dir.z);
        let neg = [ray.dir.x < 0.0, ray.dir.y < 0.0, ray.dir.z < 0.0];
        let mut closest = t_max;
        let mut best_idx = usize::MAX;
        let mut stack = [0usize; 128];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let n = stack[sp];
            match self.nodes[n] {
                Node::Leaf { bounds, start, count } => {
                    if !bounds.hit(ray.origin, inv, t_min, closest) {
                        continue;
                    }
                    for &k in &self.order[start..start + count] {
                        if let Some(t) = spheres[k].hit_t(ray, t_min, closest) {
                            closest = t;
                            best_idx = k;
                        }
                    }
                }
                Node::Inner { bounds, left, right, axis } => {
                    if !bounds.hit(ray.origin, inv, t_min, closest) {
                        continue;
                    }
                    // push the far child first so the near child is popped next
                    let (near, far) = if neg[axis] { (right, left) } else { (left, right) };
                    stack[sp] = far;
                    stack[sp + 1] = near;
                    sp += 2;
                }
            }
        }
        if best_idx == usize::MAX {
            None
        } else {
            Some(spheres[best_idx].make_hit(ray, closest, best_idx))
        }
    }
}

pub const EMPTY_CHILD: u32 = u32::MAX;
pub const LEAF_BIT: u32 = 0x8000_0000;

/// 4-wide BVH node storing child AABBs in structure-of-arrays (SoA) `f32` layout.
/// Aligned to 64 bytes (128 bytes total = 2 cache lines) so nodes never straddle
/// a third cache line.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Bvh4Node {
    pub min_x: [f32; 4],
    pub min_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_x: [f32; 4],
    pub max_y: [f32; 4],
    pub max_z: [f32; 4],
    /// Encoded child references:
    /// - `EMPTY_CHILD` (`u32::MAX`): unused slot
    /// - `val & LEAF_BIT != 0`: leaf index (`val & !LEAF_BIT`) in `Bvh4::leaves`
    /// - otherwise: inner node index in `Bvh4::nodes`
    pub children: [u32; 4],
}

impl Bvh4Node {
    pub const EMPTY: Self = Self {
        min_x: [f32::INFINITY; 4],
        min_y: [f32::INFINITY; 4],
        min_z: [f32::INFINITY; 4],
        max_x: [f32::NEG_INFINITY; 4],
        max_y: [f32::NEG_INFINITY; 4],
        max_z: [f32::NEG_INFINITY; 4],
        children: [EMPTY_CHILD; 4],
    };

    fn set_bounds(&mut self, slot: usize, b: Aabb) {
        let (lo, hi) = aabb_to_f32_conservative(b);
        self.min_x[slot] = lo[0];
        self.min_y[slot] = lo[1];
        self.min_z[slot] = lo[2];
        self.max_x[slot] = hi[0];
        self.max_y[slot] = hi[1];
        self.max_z[slot] = hi[2];
    }
}

#[derive(Clone, Copy, Debug)]
struct Bvh4Leaf {
    start: u32,
    count: u32,
}

/// 4-wide bounding volume hierarchy built by collapsing a binary SAH BVH.
pub struct Bvh4 {
    nodes: Vec<Bvh4Node>,
    leaves: Vec<Bvh4Leaf>,
    order: Vec<u32>,
    root: u32,
}

#[inline]
fn f64_to_f32_floor(v: f64) -> f32 {
    let f = v as f32;
    if (f as f64) > v { f.next_down() } else { f }
}

#[inline]
fn f64_to_f32_ceil(v: f64) -> f32 {
    let f = v as f32;
    if (f as f64) < v { f.next_up() } else { f }
}

/// Convert an `f64` AABB to conservative `f32` bounds with a small padding
/// margin so `f32` ray-box tests (using `f32` origin and `1/dir`) never miss
/// a sphere that the exact `f64` test would hit.
#[inline]
pub fn aabb_to_f32_conservative(b: Aabb) -> ([f32; 3], [f32; 3]) {
    let lo = [
        f64_to_f32_floor(b.min.x),
        f64_to_f32_floor(b.min.y),
        f64_to_f32_floor(b.min.z),
    ];
    let hi = [
        f64_to_f32_ceil(b.max.x),
        f64_to_f32_ceil(b.max.y),
        f64_to_f32_ceil(b.max.z),
    ];
    let pad = |x: f32| x.abs() * 1e-5_f32 + 1e-5_f32;
    (
        [lo[0] - pad(lo[0]), lo[1] - pad(lo[1]), lo[2] - pad(lo[2])],
        [hi[0] + pad(hi[0]), hi[1] + pad(hi[1]), hi[2] + pad(hi[2])],
    )
}

/// Portable scalar 4-box slab test (also used for non-x86 targets such as `wasm32`).
/// Returns `(hit_mask, t_hit)` where bit `k` of `hit_mask` is 1 iff box `k`
/// intersects `[t_min, t_max]`, and `t_hit[k]` is the clamped entry `t`.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline]
pub fn intersect4_scalar(
    node: &Bvh4Node,
    origin: [f32; 3],
    inv_dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> (u32, [f32; 4]) {
    let mut tmin = [t_min; 4];
    // Clamping +inf to f32::MAX prevents axis-parallel rays outside a slab
    // (where t0 = t1 = +inf) from passing tmin <= tmax as +inf <= +inf.
    let mut tmax = [t_max.min(f32::MAX); 4];

    let axes = [
        (origin[0], inv_dir[0], &node.min_x, &node.max_x),
        (origin[1], inv_dir[1], &node.min_y, &node.max_y),
        (origin[2], inv_dir[2], &node.min_z, &node.max_z),
    ];
    for (o, inv, min_a, max_a) in axes {
        let (lo_a, hi_a) = if inv.is_sign_negative() {
            (max_a, min_a)
        } else {
            (min_a, max_a)
        };
        for k in 0..4 {
            let t0 = (lo_a[k] - o) * inv;
            let t1 = (hi_a[k] - o) * inv;
            // NaN (0 * inf when origin lies on a slab plane) must not clobber tmin/tmax.
            if t0 > tmin[k] {
                tmin[k] = t0;
            }
            if t1 < tmax[k] {
                tmax[k] = t1;
            }
        }
    }

    let mut mask = 0u32;
    for k in 0..4 {
        if tmin[k] <= tmax[k] {
            mask |= 1 << k;
        }
    }
    (mask, tmin)
}

/// SSE 4-box slab test on `x86_64`. Tests all 4 child boxes in parallel.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn intersect4_simd(
    node: &Bvh4Node,
    origin: [f32; 3],
    inv_dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> (u32, [f32; 4]) {
    use std::arch::x86_64::*;
    // SAFETY: Baseline SSE/SSE2 is guaranteed on all x86_64 targets, and
    // Bvh4Node has align(16) so every [f32; 4] field is 16-byte aligned.
    unsafe {
        let mut tmin = _mm_set1_ps(t_min);
        let mut tmax = _mm_set1_ps(t_max.min(f32::MAX));

        macro_rules! slab {
            ($o:expr, $inv:expr, $min_arr:expr, $max_arr:expr) => {{
                let (lo_ptr, hi_ptr) = if $inv.is_sign_negative() {
                    ($max_arr.as_ptr(), $min_arr.as_ptr())
                } else {
                    ($min_arr.as_ptr(), $max_arr.as_ptr())
                };
                let ox = _mm_set1_ps($o);
                let ix = _mm_set1_ps($inv);
                let lo = _mm_load_ps(lo_ptr);
                let hi = _mm_load_ps(hi_ptr);
                let t0 = _mm_mul_ps(_mm_sub_ps(lo, ox), ix);
                let t1 = _mm_mul_ps(_mm_sub_ps(hi, ox), ix);
                // SSE maxps/minps return the second operand when the first is NaN,
                // preserving tmin/tmax when (lo - o) * inv produces 0 * inf = NaN.
                tmin = _mm_max_ps(t0, tmin);
                tmax = _mm_min_ps(t1, tmax);
            }};
        }

        slab!(origin[0], inv_dir[0], node.min_x, node.max_x);
        slab!(origin[1], inv_dir[1], node.min_y, node.max_y);
        slab!(origin[2], inv_dir[2], node.min_z, node.max_z);

        let cmp = _mm_cmple_ps(tmin, tmax);
        let mask = _mm_movemask_ps(cmp) as u32;
        let mut t_hit = [0.0f32; 4];
        _mm_storeu_ps(t_hit.as_mut_ptr(), tmin);
        (mask, t_hit)
    }
}

#[inline]
pub fn intersect4(
    node: &Bvh4Node,
    origin: [f32; 3],
    inv_dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> (u32, [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    {
        intersect4_simd(node, origin, inv_dir, t_min, t_max)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        intersect4_scalar(node, origin, inv_dir, t_min, t_max)
    }
}

impl Bvh4 {
    /// Build a 4-wide BVH by constructing a binary SAH BVH and collapsing inner nodes.
    pub fn build(spheres: &[Sphere]) -> Bvh4 {
        let bvh2 = Bvh::build(spheres);
        if bvh2.nodes.is_empty() {
            return Bvh4 {
                nodes: Vec::new(),
                leaves: Vec::new(),
                order: Vec::new(),
                root: EMPTY_CHILD,
            };
        }
        let order: Vec<u32> = bvh2.order.iter().map(|&i| i as u32).collect();
        let mut nodes = Vec::with_capacity(bvh2.nodes.len() / 2 + 1);
        let mut leaves = Vec::with_capacity(bvh2.nodes.len() / 2 + 1);
        let root = match bvh2.nodes[0] {
            Node::Leaf { start, count, .. } => {
                leaves.push(Bvh4Leaf {
                    start: start as u32,
                    count: count as u32,
                });
                LEAF_BIT
            }
            Node::Inner { .. } => Self::collapse(&bvh2.nodes, 0, &mut nodes, &mut leaves),
        };
        Bvh4 {
            nodes,
            leaves,
            order,
            root,
        }
    }

    fn collapse(
        b2_nodes: &[Node],
        b2_idx: usize,
        nodes: &mut Vec<Bvh4Node>,
        leaves: &mut Vec<Bvh4Leaf>,
    ) -> u32 {
        let Node::Inner { left, right, .. } = b2_nodes[b2_idx] else {
            unreachable!("collapse called on leaf");
        };
        let mut slots = [left, right, 0, 0];
        let mut n_slots = 2usize;

        // Expand the inner child with the largest surface area until we have 4
        // children or only leaves remain.
        while n_slots < 4 {
            let mut best_pos = None;
            let mut best_area = -1.0f64;
            for (pos, &slot) in slots[..n_slots].iter().enumerate() {
                if let Node::Inner { bounds, .. } = b2_nodes[slot] {
                    let area = bounds.surface_area();
                    if area > best_area {
                        best_area = area;
                        best_pos = Some(pos);
                    }
                }
            }
            let Some(pos) = best_pos else {
                break;
            };
            let Node::Inner { left, right, .. } = b2_nodes[slots[pos]] else {
                unreachable!();
            };
            slots[pos] = left;
            slots[n_slots] = right;
            n_slots += 1;
        }

        let me = nodes.len() as u32;
        nodes.push(Bvh4Node::EMPTY);

        let mut node = Bvh4Node::EMPTY;
        for (i, &slot) in slots[..n_slots].iter().enumerate() {
            match b2_nodes[slot] {
                Node::Leaf { bounds, start, count } => {
                    let leaf_idx = leaves.len() as u32;
                    leaves.push(Bvh4Leaf {
                        start: start as u32,
                        count: count as u32,
                    });
                    node.children[i] = LEAF_BIT | leaf_idx;
                    node.set_bounds(i, bounds);
                }
                Node::Inner { bounds, .. } => {
                    let child_idx = Self::collapse(b2_nodes, slot, nodes, leaves);
                    node.children[i] = child_idx;
                    node.set_bounds(i, bounds);
                }
            }
        }
        nodes[me as usize] = node;
        me
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    pub fn depth(&self) -> usize {
        fn d(nodes: &[Bvh4Node], cref: u32) -> usize {
            if (cref & LEAF_BIT) != 0 {
                return 1;
            }
            let node = &nodes[cref as usize];
            let mut max_d = 0;
            for &c in &node.children {
                if c != EMPTY_CHILD {
                    max_d = max_d.max(d(nodes, c));
                }
            }
            1 + max_d
        }
        if self.root == EMPTY_CHILD {
            0
        } else {
            d(&self.nodes, self.root)
        }
    }

    #[cfg(test)]
    pub fn leaf_indices(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for leaf in &self.leaves {
            let start = leaf.start as usize;
            let end = start + leaf.count as usize;
            for &k in &self.order[start..end] {
                out.push(k as usize);
            }
        }
        out
    }

    /// Closest hit in (t_min, t_max), or None.
    pub fn hit(&self, spheres: &[Sphere], ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        if self.root == EMPTY_CHILD {
            return None;
        }
        let origin_f32 = [ray.origin.x as f32, ray.origin.y as f32, ray.origin.z as f32];
        let inv_f32 = [
            (1.0 / ray.dir.x) as f32,
            (1.0 / ray.dir.y) as f32,
            (1.0 / ray.dir.z) as f32,
        ];
        let t_min_f32 = f64_to_f32_floor(t_min);
        let mut closest = t_max;
        let mut closest_f32 = f64_to_f32_ceil(closest);
        let mut best_idx = usize::MAX;

        let mut stack = [(0u32, 0.0f32); 256];
        let mut sp = 1usize;
        stack[0] = (self.root, t_min_f32);

        while sp > 0 {
            sp -= 1;
            let (cref, t_box) = stack[sp];
            if t_box > closest_f32 {
                continue;
            }
            if (cref & LEAF_BIT) != 0 {
                let leaf = &self.leaves[(cref & !LEAF_BIT) as usize];
                let start = leaf.start as usize;
                let end = start + leaf.count as usize;
                for &k in &self.order[start..end] {
                    if let Some(t) = spheres[k as usize].hit_t(ray, t_min, closest) {
                        closest = t;
                        best_idx = k as usize;
                        closest_f32 = f64_to_f32_ceil(closest);
                    }
                }
            } else {
                let node = &self.nodes[cref as usize];
                let (mask, t_hit) = intersect4(node, origin_f32, inv_f32, t_min_f32, closest_f32);
                if mask == 0 {
                    continue;
                }
                if mask.is_power_of_two() {
                    let k = mask.trailing_zeros() as usize;
                    let child = node.children[k];
                    if child != EMPTY_CHILD {
                        stack[sp] = (child, t_hit[k]);
                        sp += 1;
                    }
                    continue;
                }
                let mut hits = [(0u32, 0.0f32); 4];
                let mut count = 0usize;
                let mut m = mask;
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let child = node.children[k];
                    if child != EMPTY_CHILD {
                        hits[count] = (child, t_hit[k]);
                        count += 1;
                    }
                }
                // Order far-to-near so the nearest child sits on top of the stack.
                for i in 1..count {
                    let mut j = i;
                    while j > 0 && hits[j - 1].1 < hits[j].1 {
                        hits.swap(j - 1, j);
                        j -= 1;
                    }
                }
                for &(child, t) in &hits[..count] {
                    stack[sp] = (child, t);
                    sp += 1;
                }
            }
        }

        if best_idx == usize::MAX {
            None
        } else {
            Some(spheres[best_idx].make_hit(ray, closest, best_idx))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::scene::{Material, Scene};

    fn random_spheres(n: usize, seed: u64) -> Vec<Sphere> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| Sphere {
                center: Vec3::new(rng.range(-20.0, 20.0), rng.range(-20.0, 20.0), rng.range(-20.0, 20.0)),
                radius: rng.range(0.05, 1.5),
                material: Material::Lambertian { albedo: Vec3::new(0.5, 0.5, 0.5) },
            })
            .collect()
    }

    #[test]
    fn aabb_slab_test() {
        let b = Aabb { min: Vec3::new(-1.0, -1.0, -1.0), max: Vec3::new(1.0, 1.0, 1.0) };
        let inv = |d: Vec3| Vec3::new(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let o = Vec3::new(0.0, 0.0, 5.0);
        assert!(b.hit(o, inv(Vec3::new(0.0, 0.0, -1.0)), 0.001, f64::INFINITY));
        assert!(!b.hit(o, inv(Vec3::new(0.0, 0.0, 1.0)), 0.001, f64::INFINITY)); // pointing away
        assert!(!b.hit(o, inv(Vec3::new(1.0, 0.0, -1.0)), 0.001, f64::INFINITY)); // passes beside
        assert!(!b.hit(o, inv(Vec3::new(0.0, 0.0, -1.0)), 0.001, 3.0)); // too short
        // ray lying exactly on a face plane (0 * inf = NaN) still hits
        assert!(b.hit(Vec3::new(1.0, 0.0, 5.0), inv(Vec3::new(0.0, 0.0, -1.0)), 0.001, f64::INFINITY));
    }

    #[test]
    fn every_sphere_in_exactly_one_leaf() {
        let s = random_spheres(5000, 7);
        let bvh = Bvh::build(&s);
        let mut idx = bvh.leaf_indices();
        idx.sort_unstable();
        assert_eq!(idx, (0..5000).collect::<Vec<_>>());
        assert!(bvh.depth() < 40, "tree too deep: {}", bvh.depth());
    }

    #[test]
    fn bvh_matches_brute_force() {
        let spheres = random_spheres(3000, 11);
        let scene = Scene::with_accel(spheres, true, crate::scene::AccelMode::Bvh2);
        let mut rng = Rng::new(99);
        for _ in 0..20_000 {
            let ray = Ray {
                origin: Vec3::new(rng.range(-30.0, 30.0), rng.range(-30.0, 30.0), rng.range(-30.0, 30.0)),
                dir: rng.unit_vector(),
            };
            let a = scene.hit(&ray, 0.001, f64::INFINITY).map(|h| h.t);
            let b = scene.hit_brute_force(&ray, 0.001, f64::INFINITY).map(|h| h.t);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn bvh4_matches_brute_force() {
        let spheres = random_spheres(3000, 11);
        let scene = Scene::with_accel(spheres, true, crate::scene::AccelMode::Bvh4);
        let mut rng = Rng::new(99);
        for _ in 0..20_000 {
            let ray = Ray {
                origin: Vec3::new(rng.range(-30.0, 30.0), rng.range(-30.0, 30.0), rng.range(-30.0, 30.0)),
                dir: rng.unit_vector(),
            };
            let a = scene.hit(&ray, 0.001, f64::INFINITY).map(|h| h.t);
            let b = scene.hit_brute_force(&ray, 0.001, f64::INFINITY).map(|h| h.t);
            assert_eq!(a, b);
        }
        // Also test axis-parallel rays against brute force.
        let dirs = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];
        for dir in dirs {
            for _ in 0..500 {
                let ray = Ray {
                    origin: Vec3::new(rng.range(-25.0, 25.0), rng.range(-25.0, 25.0), rng.range(-25.0, 25.0)),
                    dir,
                };
                let a = scene.hit(&ray, 0.001, f64::INFINITY).map(|h| h.t);
                let b = scene.hit_brute_force(&ray, 0.001, f64::INFINITY).map(|h| h.t);
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn bvh4_every_sphere_in_exactly_one_leaf() {
        let s = random_spheres(5000, 7);
        let bvh4 = Bvh4::build(&s);
        let mut idx = bvh4.leaf_indices();
        idx.sort_unstable();
        assert_eq!(idx, (0..5000).collect::<Vec<_>>());
        assert!(bvh4.depth() < 25, "BVH4 tree too deep: {}", bvh4.depth());
    }

    #[test]
    fn empty_and_single() {
        assert!(Bvh::build(&[]).hit(&[], &Ray { origin: Vec3::default(), dir: Vec3::new(0.0, 0.0, 1.0) }, 0.0, 1.0).is_none());
        assert!(Bvh4::build(&[]).hit(&[], &Ray { origin: Vec3::default(), dir: Vec3::new(0.0, 0.0, 1.0) }, 0.0, 1.0).is_none());
        let one = random_spheres(1, 3);
        assert_eq!(Bvh::build(&one).node_count(), 1);
        let bvh4_one = Bvh4::build(&one);
        assert_eq!(bvh4_one.leaf_count(), 1);
        assert_eq!(bvh4_one.depth(), 1);
        let three = random_spheres(3, 5);
        let bvh4_three = Bvh4::build(&three);
        assert_eq!(bvh4_three.leaf_indices().len(), 3);
    }

    #[test]
    fn conservative_f32_rounding() {
        for v in [0.1_f64, -0.1, 1.0 + 1e-10, -1.0 - 1e-10, 1234.567890123, -1234.567890123] {
            assert!((f64_to_f32_floor(v) as f64) <= v);
            assert!((f64_to_f32_ceil(v) as f64) >= v);
        }
    }

    #[test]
    fn intersect4_scalar_basic_and_edge_cases() {
        let mut node = Bvh4Node::EMPTY;
        // Box 0: [-1, 1]^3; Box 1: [2, 4] x [-1, 1]^2; Box 2: [-1, 1]^2 x [-10, -5]; Box 3: empty
        node.min_x = [-1.0, 2.0, -1.0, f32::INFINITY];
        node.min_y = [-1.0, -1.0, -1.0, f32::INFINITY];
        node.min_z = [-1.0, -1.0, -10.0, f32::INFINITY];
        node.max_x = [1.0, 4.0, 1.0, f32::NEG_INFINITY];
        node.max_y = [1.0, 1.0, 1.0, f32::NEG_INFINITY];
        node.max_z = [1.0, 1.0, -5.0, f32::NEG_INFINITY];
        node.children = [0, 1, 2, EMPTY_CHILD];

        // Ray along -Z through (0, 0, 5): hits box 0 at t=4 and box 2 at t=10
        let inv = [1.0 / 0.0_f32, 1.0 / 0.0_f32, -1.0];
        let (mask, t_hit) = intersect4_scalar(&node, [0.0, 0.0, 5.0], inv, 0.001, f32::INFINITY);
        assert_eq!(mask, 0b0101);
        assert_eq!(t_hit[0], 4.0);
        assert_eq!(t_hit[2], 10.0);

        // Ray lying exactly on x = 1.0 face (0 * inf = NaN) still hits box 0 and box 2
        let (mask_face, _) = intersect4_scalar(&node, [1.0, 0.0, 5.0], inv, 0.001, f32::INFINITY);
        assert_eq!(mask_face, 0b0101);

        // Ray outside box 0 on parallel axis (x = -5) misses even with t_max = +inf
        let (mask_miss, _) = intersect4_scalar(&node, [-5.0, 0.0, 5.0], inv, 0.001, f32::INFINITY);
        assert_eq!(mask_miss, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn intersect4_simd_matches_scalar_random_and_edge_cases() {
        let mut rng = Rng::new(2026);

        let assert_same = |node: &Bvh4Node, origin: [f32; 3], inv: [f32; 3], t_min: f32, t_max: f32| {
            let (m_sc, t_sc) = intersect4_scalar(node, origin, inv, t_min, t_max);
            let (m_si, t_si) = intersect4_simd(node, origin, inv, t_min, t_max);
            assert_eq!(m_si, m_sc, "mask mismatch for origin={origin:?} inv={inv:?} t=[{t_min}, {t_max}]");
            for k in 0..4 {
                if (m_sc & (1 << k)) != 0 {
                    assert_eq!(
                        t_si[k].to_bits(),
                        t_sc[k].to_bits(),
                        "t_hit[{k}] mismatch: simd={} scalar={}",
                        t_si[k],
                        t_sc[k]
                    );
                }
            }
        };

        // 1. 10,000 random nodes (including empty slots) and random rays.
        for case in 0..10_000 {
            let mut node = Bvh4Node::EMPTY;
            let active = (case % 4) + 1;
            for k in 0..active {
                let x0 = rng.range(-20.0, 20.0) as f32;
                let y0 = rng.range(-20.0, 20.0) as f32;
                let z0 = rng.range(-20.0, 20.0) as f32;
                node.min_x[k] = x0;
                node.min_y[k] = y0;
                node.min_z[k] = z0;
                node.max_x[k] = x0 + rng.range(0.0, 5.0) as f32;
                node.max_y[k] = y0 + rng.range(0.0, 5.0) as f32;
                node.max_z[k] = z0 + rng.range(0.0, 5.0) as f32;
                node.children[k] = k as u32;
            }
            let origin = [
                rng.range(-25.0, 25.0) as f32,
                rng.range(-25.0, 25.0) as f32,
                rng.range(-25.0, 25.0) as f32,
            ];
            let dir = rng.unit_vector();
            let inv = [
                (1.0 / dir.x) as f32,
                (1.0 / dir.y) as f32,
                (1.0 / dir.z) as f32,
            ];
            let t_max = if case % 3 == 0 {
                f32::INFINITY
            } else {
                rng.range(0.5, 50.0) as f32
            };
            assert_same(&node, origin, inv, 0.001, t_max);
        }

        // 2. Axis-parallel rays (+0.0 and -0.0 components), grazing faces (0 * inf = NaN),
        //    degenerate zero-thickness boxes, and explicit NaN edge cases.
        let mut node = Bvh4Node::EMPTY;
        node.min_x = [-1.0, 0.0, -2.0, 1.0];
        node.min_y = [-1.0, 0.0, -2.0, 1.0];
        node.min_z = [-1.0, 0.0, -2.0, 1.0];
        node.max_x = [1.0, 0.0, 2.0, 3.0];
        node.max_y = [1.0, 0.0, 2.0, 3.0];
        node.max_z = [1.0, 0.0, 2.0, 3.0];
        node.children = [0, 1, 2, 3];

        let parallel_invs = [
            [1.0 / 0.0_f32, 1.0 / 0.0_f32, -1.0],
            [1.0 / -0.0_f32, 1.0 / -0.0_f32, 1.0],
            [1.0, 1.0 / 0.0_f32, 1.0 / -0.0_f32],
            [1.0 / -0.0_f32, -1.0, 1.0 / 0.0_f32],
        ];
        let origins = [
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 5.0],   // lies on min_x/max_x face -> 0 * inf = NaN
            [-1.0, -1.0, 5.0], // lies on corner edge -> multiple NaNs
            [0.0, 0.0, -5.0],  // hits degenerate point box [0,0]^3
            [-5.0, 0.0, 5.0],  // outside slab on parallel axis
            [f32::NAN, 0.0, 5.0],
            [0.0, f32::NAN, 0.0],
        ];
        for inv in parallel_invs {
            for origin in origins {
                assert_same(&node, origin, inv, 0.001, f32::INFINITY);
                assert_same(&node, origin, inv, 0.001, 10.0);
            }
        }
        // NaN in inv_dir
        assert_same(&node, [0.0, 0.0, 5.0], [f32::NAN, 1.0, -1.0], 0.001, f32::INFINITY);
    }
}
