//! Bounding volume hierarchies (BVH2 and 4-wide SIMD BVH4) built with the
//! surface area heuristic (SAH) over unified primitives (spheres + triangles).
//!
//! Construction builds a binary SAH BVH (`Bvh`) using 12-bucket binning per
//! axis, parallelized with `std::thread::scope` for large meshes. `Bvh4`
//! collapses that binary tree into a 4-wide tree where each inner node stores
//! its up to 4 child AABBs in structure-of-arrays (SoA) `f32` layout, allowing
//! all 4 child boxes to be tested simultaneously with SSE on `x86_64` (or a
//! portable scalar fallback).

use crate::parallel;
use crate::image::Texture;
use crate::scene::{Hit, Ray, Sphere, TriAttrib, TriGeom, WoopRay, NO_TEX};
use crate::vec3::Vec3;

/// High bit set on primitive references in `Bvh::order` / `Bvh4::order` / `Hit::prim_ref`
/// to distinguish triangles (`idx | PRIM_TRI_BIT`) from spheres (`idx`).
pub const PRIM_TRI_BIT: u32 = 0x8000_0000;
/// Bit 30 set in `Bvh::order` / `Bvh4::order` for triangles with an opacity mask (`map_d`).
/// Not included in `Hit::prim_ref` or `AreaLight::prim_ref`.
pub const PRIM_ALPHA_BIT: u32 = 0x4000_0000;
pub const PRIM_INDEX_MASK: u32 = 0x3FFF_FFFF;
pub const NO_PRIM: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

/// `f64::min`/`max` without NaN handling: a single instruction.
#[inline(always)]
fn lesser(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

#[inline(always)]
fn greater(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    #[inline]
    pub fn of_sphere(s: &Sphere) -> Aabb {
        let r = Vec3::new(s.radius.abs(), s.radius.abs(), s.radius.abs());
        Aabb {
            min: s.center - r,
            max: s.center + r,
        }
    }

    #[inline]
    pub fn of_triangle(t: &TriGeom) -> Aabb {
        Aabb {
            min: Vec3::new(
                t.p0.x.min(t.p1.x).min(t.p2.x),
                t.p0.y.min(t.p1.y).min(t.p2.y),
                t.p0.z.min(t.p1.z).min(t.p2.z),
            ),
            max: Vec3::new(
                t.p0.x.max(t.p1.x).max(t.p2.x),
                t.p0.y.max(t.p1.y).max(t.p2.y),
                t.p0.z.max(t.p1.z).max(t.p2.z),
            ),
        }
    }

    #[inline]
    pub fn union(self, o: Aabb) -> Aabb {
        Aabb {
            min: Vec3::new(lesser(self.min.x, o.min.x), lesser(self.min.y, o.min.y), lesser(self.min.z, o.min.z)),
            max: Vec3::new(greater(self.max.x, o.max.x), greater(self.max.y, o.max.y), greater(self.max.z, o.max.z)),
        }
    }

    #[inline]
    pub fn grow(self, p: Vec3) -> Aabb {
        self.union(Aabb { min: p, max: p })
    }

    #[inline]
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

#[inline]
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

impl BvhNode {
    pub fn bounds(&self) -> &Aabb {
        match self {
            BvhNode::Leaf { bounds, .. } | BvhNode::Inner { bounds, .. } => bounds,
        }
    }
}

pub struct Bvh {
    nodes: Vec<Node>,
    /// Encoded primitive references (`sphere_idx` or `tri_idx | PRIM_TRI_BIT | optional PRIM_ALPHA_BIT`).
    order: Vec<u32>,
    has_alpha: bool,
}

const BINS: usize = 12;
const MAX_LEAF: usize = 4;
const MAX_DEPTH: usize = 64;
/// Subtrees with at least this many primitives are built on their own thread.
const PAR_SUBTREE_MIN: usize = 8_192;
const PAR_MAX_DEPTH: usize = 8;
#[cfg(not(target_arch = "wasm32"))]
const PAR_BIN_MIN: usize = 65_536;
/// Up to this many primitives, sorting them is cheaper than filling bins.
const SMALL_NODE: usize = 8;

/// Everything the builder needs about a primitive. Partitioning moves these, so each node's
/// primitives are contiguous in memory.
#[derive(Clone, Copy)]
struct BuildPrim {
    bounds: Aabb,
    center: Vec3,
    prim_ref: u32,
}

/// Box of the primitives, and box of their centers.
#[derive(Clone, Copy)]
struct Extents {
    bounds: Aabb,
    centers: Aabb,
}

impl Extents {
    const EMPTY: Extents = Extents { bounds: Aabb::EMPTY, centers: Aabb::EMPTY };

    #[inline(always)]
    fn add(&mut self, p: &BuildPrim) {
        self.bounds = self.bounds.union(p.bounds);
        self.centers = self.centers.grow(p.center);
    }
}

/// Maps centers to bins along each axis (`None`: no extent along that axis).
struct Binning {
    axes: [Option<(f64, f64)>; 3],
}

impl Binning {
    fn new(centers: Aabb) -> Self {
        Self {
            axes: [0, 1, 2].map(|a| {
                let lo = axis(centers.min, a);
                let extent = axis(centers.max, a) - lo;
                (extent > 1e-12).then_some((lo, extent))
            }),
        }
    }

    #[inline(always)]
    fn bin((lo, extent): (f64, f64), center: f64) -> usize {
        ((((center - lo) / extent) * BINS as f64) as usize).min(BINS - 1)
    }
}

type Bins = [([Aabb; BINS], [usize; BINS]); 3];

fn fill_bins(prims: &[BuildPrim], binning: &Binning) -> Bins {
    let mut bins = [([Aabb::EMPTY; BINS], [0usize; BINS]); 3];
    for p in prims {
        for (a, (boxes, counts)) in bins.iter_mut().enumerate() {
            if let Some(range) = binning.axes[a] {
                let b = Binning::bin(range, axis(p.center, a));
                boxes[b] = boxes[b].union(p.bounds);
                counts[b] += 1;
            }
        }
    }
    bins
}

/// Best split as `(cost, axis, first bin of the right side)`.
type Split = (f64, usize, usize);

fn find_best_sah_split(prims: &[BuildPrim], binning: &Binning, bounds: Aabb) -> Split {
    let inv_area = 1.0 / bounds.surface_area().max(1e-300);
    let mut best = (f64::INFINITY, 0usize, 0usize);
    if prims.len() <= SMALL_NODE {
        for (a, range) in binning.axes.iter().enumerate() {
            if let Some(range) = *range {
                split_small(prims, a, range, inv_area, &mut best);
            }
        }
        return best;
    }

    #[cfg(not(target_arch = "wasm32"))]
    let bins = if prims.len() >= PAR_BIN_MIN {
        let chunks: Vec<&[BuildPrim]> = prims.chunks(PAR_BIN_MIN / 4).collect();
        let mut parts = crate::parallel::map(&chunks, |c| fill_bins(c, binning)).into_iter();
        let mut sum = parts.next().expect("at least one chunk");
        for part in parts {
            for ((boxes, counts), (b2, c2)) in sum.iter_mut().zip(&part) {
                for k in 0..BINS {
                    boxes[k] = boxes[k].union(b2[k]);
                    counts[k] += c2[k];
                }
            }
        }
        sum
    } else {
        fill_bins(prims, binning)
    };
    #[cfg(target_arch = "wasm32")]
    let bins = fill_bins(prims, binning);

    for (a, (boxes, counts)) in bins.iter().enumerate() {
        if binning.axes[a].is_some() {
            eval_bins(a, boxes, counts, inv_area, &mut best);
        }
    }
    best
}

#[inline]
fn eval_bins(a: usize, bin_box: &[Aabb; BINS], bin_cnt: &[usize; BINS], inv_area: f64, best: &mut Split) {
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
        let cost = 0.5 + (left_area[k - 1] * ln as f64 + acc.surface_area() * rn as f64) * inv_area;
        if cost < best.0 {
            *best = (cost, a, k);
        }
    }
}

/// Same result as `eval_bins` for a handful of primitives: sort them by bin and only look at
/// the places where the bin changes.
fn split_small(prims: &[BuildPrim], a: usize, range: (f64, f64), inv_area: f64, best: &mut Split) {
    let n = prims.len();
    let mut sorted = [(0usize, 0usize); SMALL_NODE];
    for (i, p) in prims.iter().enumerate() {
        let entry = (Binning::bin(range, axis(p.center, a)), i);
        let mut j = i;
        while j > 0 && sorted[j - 1].0 > entry.0 {
            sorted[j] = sorted[j - 1];
            j -= 1;
        }
        sorted[j] = entry;
    }
    let mut left_area = [0.0; SMALL_NODE];
    let mut acc = Aabb::EMPTY;
    for i in 0..n - 1 {
        acc = acc.union(prims[sorted[i].1].bounds);
        if sorted[i].0 != sorted[i + 1].0 {
            left_area[i] = acc.surface_area();
        }
    }
    let mut acc = Aabb::EMPTY;
    for i in (1..n).rev() {
        acc = acc.union(prims[sorted[i].1].bounds);
        if sorted[i - 1].0 == sorted[i].0 {
            continue;
        }
        let cost = 0.5 + (left_area[i - 1] * i as f64 + acc.surface_area() * (n - i) as f64) * inv_area;
        if cost < best.0 {
            *best = (cost, a, sorted[i].0);
        }
    }
}

/// Split `prims` in place. Returns `(axis, size of the left side, left and right extents)`,
/// or `None` if they should stay one leaf.
fn split_node(prims: &mut [BuildPrim], ext: &Extents, depth: usize) -> Option<(usize, usize, Extents, Extents)> {
    let count = prims.len();
    if count <= 1 || depth >= MAX_DEPTH {
        return None;
    }
    let binning = Binning::new(ext.centers);
    let (cost, a, split) = find_best_sah_split(prims, &binning, ext.bounds);
    if !cost.is_finite() || (cost >= count as f64 && count <= MAX_LEAF) {
        return None;
    }
    let range = binning.axes[a]?;
    let (mut left, mut right) = (Extents::EMPTY, Extents::EMPTY);
    let (mut i, mut j) = (0, count);
    while i < j {
        let p = prims[i];
        if Binning::bin(range, axis(p.center, a)) < split {
            left.add(&p);
            i += 1;
        } else {
            right.add(&p);
            j -= 1;
            prims.swap(i, j);
        }
    }
    (i != 0 && i != count).then_some((a, i, left, right))
}

fn build_subtree(prims: &mut [BuildPrim], ext: Extents, start: usize, depth: usize, out: &mut Vec<Node>) -> usize {
    let me = out.len();
    out.push(Node::Leaf { bounds: ext.bounds, start, count: prims.len() });
    if let Some((axis, mid, l_ext, r_ext)) = split_node(prims, &ext, depth) {
        let (l, r) = prims.split_at_mut(mid);
        let left = build_subtree(l, l_ext, start, depth + 1, out);
        let right = build_subtree(r, r_ext, start + mid, depth + 1, out);
        out[me] = Node::Inner { bounds: ext.bounds, left, right, axis };
    }
    me
}

/// The top of the tree, with finished subtrees (indices relative to themselves) below.
enum TopTree {
    Inner { bounds: Aabb, axis: usize, left: Box<TopTree>, right: Box<TopTree> },
    Subtree(Vec<Node>),
}

impl TopTree {
    fn build(prims: &mut [BuildPrim], ext: Extents, start: usize, depth: usize) -> TopTree {
        if cfg!(not(target_arch = "wasm32")) && prims.len() >= PAR_SUBTREE_MIN && depth < PAR_MAX_DEPTH {
            if let Some((axis, mid, l_ext, r_ext)) = split_node(prims, &ext, depth) {
                let (l, r) = prims.split_at_mut(mid);
                let (left, right) = std::thread::scope(|s| {
                    let h = s.spawn(|| TopTree::build(l, l_ext, start, depth + 1));
                    let right = TopTree::build(r, r_ext, start + mid, depth + 1);
                    (h.join().expect("BVH worker panicked"), right)
                });
                return TopTree::Inner { bounds: ext.bounds, axis, left: Box::new(left), right: Box::new(right) };
            }
        }
        let mut nodes = Vec::with_capacity(2 * prims.len());
        build_subtree(prims, ext, start, depth, &mut nodes);
        TopTree::Subtree(nodes)
    }

    fn len(&self) -> usize {
        match self {
            TopTree::Inner { left, right, .. } => 1 + left.len() + right.len(),
            TopTree::Subtree(nodes) => nodes.len(),
        }
    }

    /// The nodes in depth-first order, as if built by `build_subtree` alone.
    fn flatten(self) -> Vec<Node> {
        if let TopTree::Subtree(nodes) = self {
            return nodes;
        }
        // Single top nodes and whole subtrees, in order; top nodes get their final links here.
        let mut top_nodes = Vec::new();
        let mut order = Vec::new();
        self.collect_parts(0, &mut top_nodes, &mut order);
        let parts: Vec<&[Node]> = order
            .iter()
            .map(|p| match p {
                Part::Top(i) => std::slice::from_ref(&top_nodes[*i]),
                Part::Subtree(nodes) => nodes,
            })
            .collect();
        // Subtree links are relative to the subtree, links of single nodes to the whole tree.
        parallel::concat(&parts, |offset, n| match n {
            Node::Inner { bounds, left, right, axis } if left <= TOP_LINK => {
                Node::Inner { bounds, left: left + offset, right: right + offset, axis }
            }
            Node::Inner { bounds, left, right, axis } => {
                Node::Inner { bounds, left: left - TOP_LINK - 1, right: right - TOP_LINK - 1, axis }
            }
            leaf => leaf,
        })
    }

    fn collect_parts<'a>(&'a self, at: usize, top_nodes: &mut Vec<Node>, order: &mut Vec<Part<'a>>) {
        match self {
            TopTree::Inner { bounds, axis, left, right } => {
                let (l, r) = (at + 1, at + 1 + left.len());
                order.push(Part::Top(top_nodes.len()));
                let (l_link, r_link) = (l + TOP_LINK + 1, r + TOP_LINK + 1);
                top_nodes.push(Node::Inner { bounds: *bounds, left: l_link, right: r_link, axis: *axis });
                left.collect_parts(l, top_nodes, order);
                right.collect_parts(r, top_nodes, order);
            }
            TopTree::Subtree(nodes) => order.push(Part::Subtree(nodes)),
        }
    }
}

/// Marks links that already count from the root.
const TOP_LINK: usize = usize::MAX / 2;

enum Part<'a> {
    Top(usize),
    Subtree(&'a [Node]),
}

/// Marks inner nodes in `Bvh::topology`.
const INNER: u8 = 0x80;

fn tri_ref(i: usize, attribs: &[TriAttrib]) -> u32 {
    let alpha = attribs.get(i).is_some_and(|a| a.has_alpha && a.tex_id != NO_TEX);
    i as u32 | PRIM_TRI_BIT | if alpha { PRIM_ALPHA_BIT } else { 0 }
}

struct TopologyReader<'a> {
    topology: &'a [u8],
    tris: &'a [TriGeom],
    /// Position of the first triangle in the primitive order.
    first_tri: usize,
    next_node: usize,
    next_tri: usize,
}

impl TopologyReader<'_> {
    fn read(&mut self, nodes: &mut Vec<Node>, depth: usize) -> Option<usize> {
        let code = *self.topology.get(self.next_node)?;
        self.next_node += 1;
        let me = nodes.len();
        if code & INNER == 0 {
            let count = code as usize;
            let tris = self.tris.get(self.next_tri..self.next_tri + count).filter(|t| !t.is_empty())?;
            let bounds = tris.iter().fold(Aabb::EMPTY, |b, t| b.union(Aabb::of_triangle(t)));
            nodes.push(Node::Leaf { bounds, start: self.first_tri + self.next_tri, count });
            self.next_tri += count;
            return Some(me);
        }
        if depth >= MAX_DEPTH {
            return None;
        }
        nodes.push(Node::Leaf { bounds: Aabb::EMPTY, start: 0, count: 0 });
        let left = self.read(nodes, depth + 1)?;
        let right = self.read(nodes, depth + 1)?;
        let bounds = nodes[left].bounds().union(*nodes[right].bounds());
        nodes[me] = Node::Inner { bounds, left, right, axis: (code & !INNER).min(2) as usize };
        Some(me)
    }
}

impl Bvh {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn build(spheres: &[Sphere], tris: &[TriGeom]) -> Bvh {
        Self::build_with_attribs(spheres, tris, &[])
    }

    pub fn build_with_attribs(spheres: &[Sphere], tris: &[TriGeom], attribs: &[TriAttrib]) -> Bvh {
        let n_spheres = spheres.len();
        let n_tris = tris.len();
        let total = n_spheres + n_tris;
        if total == 0 {
            return Bvh {
                nodes: Vec::new(),
                order: Vec::new(),
                has_alpha: false,
            };
        }

        let sphere_prim = |(i, s): (usize, &Sphere)| BuildPrim {
            bounds: Aabb::of_sphere(s),
            center: s.center,
            prim_ref: i as u32,
        };
        let tri_prim = |i: usize| {
            let bounds = Aabb::of_triangle(&tris[i]);
            BuildPrim { bounds, center: (bounds.min + bounds.max) * 0.5, prim_ref: tri_ref(i, attribs) }
        };
        let mut prims: Vec<BuildPrim> = parallel::collect(total, |i| {
            if i < n_spheres { sphere_prim((i, &spheres[i])) } else { tri_prim(i - n_spheres) }
        });
        let mut ext = Extents::EMPTY;
        prims.iter().for_each(|p| ext.add(p));
        let has_alpha = prims.iter().any(|p| p.prim_ref & PRIM_TRI_BIT != 0 && p.prim_ref & PRIM_ALPHA_BIT != 0);

        let top = TopTree::build(&mut prims, ext, 0, 0);
        let nodes = top.flatten();
        Bvh {
            nodes,
            order: prims.iter().map(|p| p.prim_ref).collect(),
            has_alpha,
        }
    }

    /// Primitives in the fullest leaf.
    pub fn max_leaf(&self) -> usize {
        let count = |n: &Node| if let Node::Leaf { count, .. } = n { *count } else { 0 };
        self.nodes.iter().map(count).max().unwrap_or(0)
    }

    /// Call `f` with the primitive positions (see `order`) of every leaf whose box the ray meets
    /// before the distance `f` returned last.
    pub fn visit_leaves(&self, ray: &Ray, t_min: f64, mut t_max: f64, mut f: impl FnMut(std::ops::Range<usize>) -> f64) {
        if self.nodes.is_empty() {
            return;
        }
        let inv = Vec3::new(1.0 / ray.dir.x, 1.0 / ray.dir.y, 1.0 / ray.dir.z);
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            if !self.nodes[i].bounds().hit(ray.origin, inv, t_min, t_max) {
                continue;
            }
            match self.nodes[i] {
                Node::Leaf { start, count, .. } => t_max = f(start..start + count),
                Node::Inner { left, right, axis: a, .. } => {
                    // The nearer child is visited first.
                    stack.extend(if axis(ray.dir, a) > 0.0 { [right, left] } else { [left, right] });
                }
            }
        }
    }

    /// The tree without its boxes, one byte per node in depth-first order: the number of
    /// primitives of a leaf, or `INNER | split axis`. Together with the primitives in leaf
    /// order this is enough to restore it with `from_topology`. `None` if a leaf is too big.
    pub fn topology(&self) -> Option<Vec<u8>> {
        self.nodes
            .iter()
            .map(|n| match *n {
                Node::Leaf { count, .. } => u8::try_from(count).ok().filter(|c| *c < INNER),
                Node::Inner { axis, .. } => Some(INNER | axis as u8),
            })
            .collect()
    }

    /// Restore a tree over `tris` (which must be in leaf order) from its `topology`: one pass
    /// to compute the boxes, instead of a search for the best split at every node. Spheres
    /// get a small tree of their own, joined at the root. `None` if the data doesn't fit.
    pub fn from_topology(spheres: &[Sphere], tris: &[TriGeom], attribs: &[TriAttrib], topology: &[u8]) -> Option<Bvh> {
        let sphere_bvh = Bvh::build(spheres, &[]);
        let joined = !spheres.is_empty();
        let mut nodes = Vec::with_capacity(topology.len() + sphere_bvh.nodes.len() + 1);
        if joined {
            nodes.push(Node::Leaf { bounds: Aabb::EMPTY, start: 0, count: 0 });
            nodes.extend(sphere_bvh.nodes.iter().map(|n| match *n {
                Node::Inner { bounds, left, right, axis } => Node::Inner { bounds, left: left + 1, right: right + 1, axis },
                leaf => leaf,
            }));
        }
        let mut reader = TopologyReader { topology, tris, first_tri: spheres.len(), next_node: 0, next_tri: 0 };
        let mesh = reader.read(&mut nodes, 0)?;
        if reader.next_node != topology.len() || reader.next_tri != tris.len() {
            return None;
        }
        if joined {
            let bounds = nodes[1].bounds().union(*nodes[mesh].bounds());
            nodes[0] = Node::Inner { bounds, left: 1, right: mesh, axis: 0 };
        }
        let mut order = sphere_bvh.order;
        order.extend((0..tris.len()).map(|i| tri_ref(i, attribs)));
        let has_alpha = attribs.iter().any(|a| a.has_alpha && a.tex_id != NO_TEX);
        Some(Bvh { nodes, order, has_alpha })
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn memory_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<BvhNode>()
            + self.order.len() * std::mem::size_of::<u32>()
    }

    #[allow(dead_code)]
    pub fn nodes(&self) -> &[BvhNode] {
        &self.nodes
    }

    pub fn order(&self) -> &[u32] {
        &self.order
    }

    pub fn remap_tris(&mut self, old_to_new: &[u32]) {
        for r in &mut self.order {
            if (*r & PRIM_TRI_BIT) != 0 {
                let alpha_bit = *r & PRIM_ALPHA_BIT;
                let old = (*r & PRIM_INDEX_MASK) as usize;
                *r = old_to_new[old] | PRIM_TRI_BIT | alpha_bit;
            }
        }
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

    /// Every primitive reference appears in exactly one leaf.
    #[cfg(test)]
    pub fn leaf_indices(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for n in &self.nodes {
            if let Node::Leaf { start, count, .. } = *n {
                out.extend_from_slice(&self.order[start..start + count]);
            }
        }
        out
    }

    /// Any-hit query in `(t_min, t_max)`, returning `true` immediately on the first hit
    /// (excluding `ignore1` and `ignore2`).
    #[allow(clippy::too_many_arguments)]
    pub fn occluded(
        &self,
        spheres: &[Sphere],
        tris: &[TriGeom],
        attribs: &[TriAttrib],
        textures: &[Texture],
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore1: u32,
        ignore2: u32,
    ) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        if tris.is_empty() {
            self.occluded_inner::<false, false>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore1, ignore2,
            )
        } else if self.has_alpha {
            self.occluded_inner::<true, true>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore1, ignore2,
            )
        } else {
            self.occluded_inner::<true, false>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore1, ignore2,
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn occluded_inner<const HAS_TRIS: bool, const HAS_ALPHA: bool>(
        &self,
        spheres: &[Sphere],
        tris: &[TriGeom],
        attribs: &[TriAttrib],
        textures: &[Texture],
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore1: u32,
        ignore2: u32,
    ) -> bool {
        let inv = Vec3::new(1.0 / ray.dir.x, 1.0 / ray.dir.y, 1.0 / ray.dir.z);
        let woop = if HAS_TRIS { Some(WoopRay::new(ray)) } else { None };
        let mut stack = [0usize; 128];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let n = stack[sp];
            match self.nodes[n] {
                Node::Leaf { bounds, start, count } => {
                    if !bounds.hit(ray.origin, inv, t_min, t_max) {
                        continue;
                    }
                    for &k in &self.order[start..start + count] {
                        let prim_id = k & !PRIM_ALPHA_BIT;
                        if prim_id == ignore1 || prim_id == ignore2 {
                            continue;
                        }
                        if !HAS_TRIS || (k & PRIM_TRI_BIT) == 0 {
                            if spheres[k as usize].hit_t(ray, t_min, t_max).is_some() {
                                return true;
                            }
                        } else {
                            let ti = (k & PRIM_INDEX_MASK) as usize;
                            let wr = woop.as_ref().unwrap();
                            if HAS_ALPHA && (k & PRIM_ALPHA_BIT) != 0 {
                                if let Some((_, b0, b1)) = tris[ti].hit_woop(wr, t_min, t_max) {
                                    if attribs[ti].alpha_pass(b0, b1, textures) {
                                        return true;
                                    }
                                }
                            } else if tris[ti].hit_woop_any(wr, t_min, t_max) {
                                return true;
                            }
                        }
                    }
                }
                Node::Inner { bounds, left, right, .. } => {
                    if !bounds.hit(ray.origin, inv, t_min, t_max) {
                        continue;
                    }
                    stack[sp] = right;
                    stack[sp + 1] = left;
                    sp += 2;
                }
            }
        }
        false
    }

    /// Closest hit in (t_min, t_max), or None.
    #[allow(clippy::too_many_arguments)]
    pub fn hit(
        &self,
        spheres: &[Sphere],
        tris: &[TriGeom],
        attribs: &[TriAttrib],
        textures: &[Texture],
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore_prim: u32,
    ) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        if tris.is_empty() {
            self.hit_inner::<false, false>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore_prim,
            )
        } else if self.has_alpha {
            self.hit_inner::<true, true>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore_prim,
            )
        } else {
            self.hit_inner::<true, false>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore_prim,
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn hit_inner<const HAS_TRIS: bool, const HAS_ALPHA: bool>(
        &self,
        spheres: &[Sphere],
        tris: &[TriGeom],
        attribs: &[TriAttrib],
        textures: &[Texture],
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore_prim: u32,
    ) -> Option<Hit> {
        let inv = Vec3::new(1.0 / ray.dir.x, 1.0 / ray.dir.y, 1.0 / ray.dir.z);
        let neg = [ray.dir.x < 0.0, ray.dir.y < 0.0, ray.dir.z < 0.0];
        let woop = if HAS_TRIS { Some(WoopRay::new(ray)) } else { None };
        let mut closest = t_max;
        let mut best_prim = NO_PRIM;
        let mut best_b0 = 0.0;
        let mut best_b1 = 0.0;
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
                        let prim_id = k & !PRIM_ALPHA_BIT;
                        if HAS_TRIS && prim_id == ignore_prim {
                            continue;
                        }
                        if !HAS_TRIS || (k & PRIM_TRI_BIT) == 0 {
                            if let Some(t) = spheres[k as usize].hit_t(ray, t_min, closest) {
                                closest = t;
                                best_prim = k;
                            }
                        } else {
                            let ti = (k & PRIM_INDEX_MASK) as usize;
                            let wr = woop.as_ref().unwrap();
                            if let Some((t, b0, b1)) = tris[ti].hit_woop(wr, t_min, closest) {
                                if HAS_ALPHA
                                    && (k & PRIM_ALPHA_BIT) != 0
                                    && !attribs[ti].alpha_pass(b0, b1, textures)
                                {
                                    continue;
                                }
                                closest = t;
                                best_prim = prim_id;
                                best_b0 = b0;
                                best_b1 = b1;
                            }
                        }
                    }
                }
                Node::Inner { bounds, left, right, axis } => {
                    if !bounds.hit(ray.origin, inv, t_min, closest) {
                        continue;
                    }
                    let (near, far) = if neg[axis] { (right, left) } else { (left, right) };
                    stack[sp] = far;
                    stack[sp + 1] = near;
                    sp += 2;
                }
            }
        }
        if best_prim == NO_PRIM {
            None
        } else if !HAS_TRIS || (best_prim & PRIM_TRI_BIT) == 0 {
            Some(spheres[best_prim as usize].make_hit(ray, closest, best_prim as usize))
        } else {
            let ti = (best_prim & !PRIM_TRI_BIT) as usize;
            Some(attribs[ti].make_hit(&tris[ti], ray, closest, best_b0, best_b1, ti, textures))
        }
    }
}

pub const EMPTY_CHILD: u32 = u32::MAX;
pub const LEAF_BIT: u32 = 0x8000_0000;

/// 4-wide BVH node storing child AABBs in structure-of-arrays (SoA) `f32` layout.
/// Aligned to 64 bytes (128 bytes total = 2 cache lines).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Bvh4Node {
    pub min_x: [f32; 4],
    pub min_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_x: [f32; 4],
    pub max_y: [f32; 4],
    pub max_z: [f32; 4],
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
    has_alpha: bool,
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
/// margin so `f32` ray-box tests never miss an exact `f64` primitive hit.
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
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn build(spheres: &[Sphere], tris: &[TriGeom]) -> Bvh4 {
        Self::build_with_attribs(spheres, tris, &[])
    }

    pub fn build_with_attribs(spheres: &[Sphere], tris: &[TriGeom], attribs: &[TriAttrib]) -> Bvh4 {
        let bvh2 = Bvh::build_with_attribs(spheres, tris, attribs);
        Self::from_bvh2(bvh2)
    }

    pub fn from_bvh2(bvh2: Bvh) -> Bvh4 {
        if bvh2.nodes.is_empty() {
            return Bvh4 {
                nodes: Vec::new(),
                leaves: Vec::new(),
                order: Vec::new(),
                root: EMPTY_CHILD,
                has_alpha: false,
            };
        }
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
            order: bvh2.order,
            root,
            has_alpha: bvh2.has_alpha,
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

    pub fn order(&self) -> &[u32] {
        &self.order
    }

    pub fn remap_tris(&mut self, old_to_new: &[u32]) {
        for r in &mut self.order {
            if (*r & PRIM_TRI_BIT) != 0 {
                let alpha_bit = *r & PRIM_ALPHA_BIT;
                let old = (*r & PRIM_INDEX_MASK) as usize;
                *r = old_to_new[old] | PRIM_TRI_BIT | alpha_bit;
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<Bvh4Node>()
            + self.leaves.len() * std::mem::size_of::<Bvh4Leaf>()
            + self.order.len() * std::mem::size_of::<u32>()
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
    pub fn leaf_indices(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for leaf in &self.leaves {
            let start = leaf.start as usize;
            let end = start + leaf.count as usize;
            out.extend_from_slice(&self.order[start..end]);
        }
        out
    }

    /// Any-hit query in `(t_min, t_max)`, returning `true` immediately on the first hit
    /// (excluding `ignore1` and `ignore2`).
    #[allow(clippy::too_many_arguments)]
    pub fn occluded(
        &self,
        spheres: &[Sphere],
        tris: &[TriGeom],
        attribs: &[TriAttrib],
        textures: &[Texture],
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore1: u32,
        ignore2: u32,
    ) -> bool {
        if self.root == EMPTY_CHILD {
            return false;
        }
        if tris.is_empty() {
            self.occluded_inner::<false, false>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore1, ignore2,
            )
        } else if self.has_alpha {
            self.occluded_inner::<true, true>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore1, ignore2,
            )
        } else {
            self.occluded_inner::<true, false>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore1, ignore2,
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn occluded_inner<const HAS_TRIS: bool, const HAS_ALPHA: bool>(
        &self,
        spheres: &[Sphere],
        tris: &[TriGeom],
        attribs: &[TriAttrib],
        textures: &[Texture],
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore1: u32,
        ignore2: u32,
    ) -> bool {
        let origin_f32 = [ray.origin.x as f32, ray.origin.y as f32, ray.origin.z as f32];
        let inv_f32 = [
            (1.0 / ray.dir.x) as f32,
            (1.0 / ray.dir.y) as f32,
            (1.0 / ray.dir.z) as f32,
        ];
        let t_min_f32 = f64_to_f32_floor(t_min);
        let t_max_f32 = f64_to_f32_ceil(t_max);
        let woop = if HAS_TRIS { Some(WoopRay::new(ray)) } else { None };

        let test_leaf = |leaf_idx: usize| -> bool {
            let leaf = &self.leaves[leaf_idx];
            let start = leaf.start as usize;
            let end = start + leaf.count as usize;
            for &k in &self.order[start..end] {
                let prim_id = k & !PRIM_ALPHA_BIT;
                if prim_id == ignore1 || prim_id == ignore2 {
                    continue;
                }
                if !HAS_TRIS || (k & PRIM_TRI_BIT) == 0 {
                    if spheres[k as usize].hit_t(ray, t_min, t_max).is_some() {
                        return true;
                    }
                } else {
                    let ti = (k & PRIM_INDEX_MASK) as usize;
                    let wr = woop.as_ref().unwrap();
                    if HAS_ALPHA && (k & PRIM_ALPHA_BIT) != 0 {
                        if let Some((_, b0, b1)) = tris[ti].hit_woop(wr, t_min, t_max) {
                            if attribs[ti].alpha_pass(b0, b1, textures) {
                                return true;
                            }
                        }
                    } else if tris[ti].hit_woop_any(wr, t_min, t_max) {
                        return true;
                    }
                }
            }
            false
        };

        if (self.root & LEAF_BIT) != 0 {
            return test_leaf((self.root & !LEAF_BIT) as usize);
        }

        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = self.root;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let (mask, _) = intersect4(node, origin_f32, inv_f32, t_min_f32, t_max_f32);
            let mut m = mask;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                let child = node.children[k];
                if child == EMPTY_CHILD {
                    continue;
                }
                if (child & LEAF_BIT) != 0 {
                    if test_leaf((child & !LEAF_BIT) as usize) {
                        return true;
                    }
                } else {
                    stack[sp] = child;
                    sp += 1;
                }
            }
        }
        false
    }

    /// Closest hit in (t_min, t_max), or None.
    #[allow(clippy::too_many_arguments)]
    pub fn hit(
        &self,
        spheres: &[Sphere],
        tris: &[TriGeom],
        attribs: &[TriAttrib],
        textures: &[Texture],
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore_prim: u32,
    ) -> Option<Hit> {
        if self.root == EMPTY_CHILD {
            return None;
        }
        if tris.is_empty() {
            self.hit_inner::<false, false>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore_prim,
            )
        } else if self.has_alpha {
            self.hit_inner::<true, true>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore_prim,
            )
        } else {
            self.hit_inner::<true, false>(
                spheres, tris, attribs, textures, ray, t_min, t_max, ignore_prim,
            )
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn hit_inner<const HAS_TRIS: bool, const HAS_ALPHA: bool>(
        &self,
        spheres: &[Sphere],
        tris: &[TriGeom],
        attribs: &[TriAttrib],
        textures: &[Texture],
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore_prim: u32,
    ) -> Option<Hit> {
        let origin_f32 = [ray.origin.x as f32, ray.origin.y as f32, ray.origin.z as f32];
        let inv_f32 = [
            (1.0 / ray.dir.x) as f32,
            (1.0 / ray.dir.y) as f32,
            (1.0 / ray.dir.z) as f32,
        ];
        let t_min_f32 = f64_to_f32_floor(t_min);
        let woop = if HAS_TRIS { Some(WoopRay::new(ray)) } else { None };
        let mut closest = t_max;
        let mut closest_f32 = f64_to_f32_ceil(closest);
        let mut best_prim = NO_PRIM;
        let mut best_b0 = 0.0;
        let mut best_b1 = 0.0;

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
                    let prim_id = k & !PRIM_ALPHA_BIT;
                    if HAS_TRIS && prim_id == ignore_prim {
                        continue;
                    }
                    if !HAS_TRIS || (k & PRIM_TRI_BIT) == 0 {
                        if let Some(t) = spheres[k as usize].hit_t(ray, t_min, closest) {
                            closest = t;
                            best_prim = k;
                            closest_f32 = f64_to_f32_ceil(closest);
                        }
                    } else {
                        let ti = (k & PRIM_INDEX_MASK) as usize;
                        let wr = woop.as_ref().unwrap();
                        if let Some((t, b0, b1)) = tris[ti].hit_woop(wr, t_min, closest) {
                            if HAS_ALPHA
                                && (k & PRIM_ALPHA_BIT) != 0
                                && !attribs[ti].alpha_pass(b0, b1, textures)
                            {
                                continue;
                            }
                            closest = t;
                            best_prim = prim_id;
                            best_b0 = b0;
                            best_b1 = b1;
                            closest_f32 = f64_to_f32_ceil(closest);
                        }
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

        if best_prim == NO_PRIM {
            None
        } else if !HAS_TRIS || (best_prim & PRIM_TRI_BIT) == 0 {
            Some(spheres[best_prim as usize].make_hit(ray, closest, best_prim as usize))
        } else {
            let ti = (best_prim & !PRIM_TRI_BIT) as usize;
            Some(attribs[ti].make_hit(&tris[ti], ray, closest, best_b0, best_b1, ti, textures))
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

    fn random_triangles(n: usize, seed: u64) -> (Vec<TriGeom>, Vec<TriAttrib>) {
        let mut rng = Rng::new(seed);
        let mut geoms = Vec::with_capacity(n);
        let mut attribs = Vec::with_capacity(n);
        for _ in 0..n {
            let c = Vec3::new(rng.range(-20.0, 20.0), rng.range(-20.0, 20.0), rng.range(-20.0, 20.0));
            let e1 = Vec3::new(rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1.5, 1.5));
            let e2 = Vec3::new(rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1.5, 1.5));
            geoms.push(TriGeom { p0: c, p1: c + e1, p2: c + e2 });
            attribs.push(TriAttrib::flat(Material::Lambertian { albedo: Vec3::new(0.5, 0.5, 0.5) }));
        }
        (geoms, attribs)
    }

    #[test]
    fn aabb_slab_test() {
        let b = Aabb { min: Vec3::new(-1.0, -1.0, -1.0), max: Vec3::new(1.0, 1.0, 1.0) };
        let inv = |d: Vec3| Vec3::new(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let o = Vec3::new(0.0, 0.0, 5.0);
        assert!(b.hit(o, inv(Vec3::new(0.0, 0.0, -1.0)), 0.001, f64::INFINITY));
        assert!(!b.hit(o, inv(Vec3::new(0.0, 0.0, 1.0)), 0.001, f64::INFINITY));
        assert!(!b.hit(o, inv(Vec3::new(1.0, 0.0, -1.0)), 0.001, f64::INFINITY));
        assert!(!b.hit(o, inv(Vec3::new(0.0, 0.0, -1.0)), 0.001, 3.0));
        assert!(b.hit(Vec3::new(1.0, 0.0, 5.0), inv(Vec3::new(0.0, 0.0, -1.0)), 0.001, f64::INFINITY));
    }

    #[test]
    fn every_sphere_in_exactly_one_leaf() {
        let s = random_spheres(5000, 7);
        let bvh = Bvh::build(&s, &[]);
        let mut idx = bvh.leaf_indices();
        idx.sort_unstable();
        assert_eq!(idx, (0..5000u32).collect::<Vec<_>>());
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
            let b = scene.hit_brute_force(&ray, 0.001, f64::INFINITY, NO_PRIM).map(|h| h.t);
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
            let b = scene.hit_brute_force(&ray, 0.001, f64::INFINITY, NO_PRIM).map(|h| h.t);
            assert_eq!(a, b);
        }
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
                let b = scene.hit_brute_force(&ray, 0.001, f64::INFINITY, NO_PRIM).map(|h| h.t);
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn bvh_and_bvh4_with_mixed_spheres_and_triangles_match_brute_force() {
        let spheres = random_spheres(500, 31);
        let (geoms, attribs) = random_triangles(2500, 47);
        for mode in [crate::scene::AccelMode::Bvh2, crate::scene::AccelMode::Bvh4] {
            let scene = Scene::with_prims(
                spheres.clone(),
                geoms.clone(),
                attribs.clone(),
                Vec::new(),
                Vec::new(),
                true,
                mode,
            );
            let mut rng = Rng::new(555);
            for _ in 0..10_000 {
                let ray = Ray {
                    origin: Vec3::new(rng.range(-30.0, 30.0), rng.range(-30.0, 30.0), rng.range(-30.0, 30.0)),
                    dir: rng.unit_vector(),
                };
                let a = scene.hit(&ray, 1e-6, f64::INFINITY).map(|h| (h.t, h.prim_ref));
                let b = scene.hit_brute_force(&ray, 1e-6, f64::INFINITY, NO_PRIM).map(|h| (h.t, h.prim_ref));
                assert_eq!(a, b, "mixed BVH ({mode:?}) mismatch vs brute force");
            }
        }
    }

    #[test]
    fn occluded_matches_closest_hit_presence() {
        let spheres = random_spheres(400, 71);
        let (geoms, attribs) = random_triangles(2000, 83);
        for mode in [
            crate::scene::AccelMode::Bvh2,
            crate::scene::AccelMode::Bvh4,
            crate::scene::AccelMode::None,
        ] {
            let scene = Scene::with_prims(
                spheres.clone(),
                geoms.clone(),
                attribs.clone(),
                Vec::new(),
                Vec::new(),
                true,
                mode,
            );
            let mut rng = Rng::new(901);
            for k in 0..8_000 {
                let ray = Ray {
                    origin: Vec3::new(
                        rng.range(-25.0, 25.0),
                        rng.range(-25.0, 25.0),
                        rng.range(-25.0, 25.0),
                    ),
                    dir: rng.unit_vector(),
                };
                let t_max = if k % 3 == 0 {
                    f64::INFINITY
                } else {
                    rng.range(1.0, 30.0)
                };
                let ignore1 = if k % 4 == 0 { 0 } else { NO_PRIM };
                let closest = scene.hit_ignoring(&ray, 1e-4, t_max, ignore1);
                let occ = scene.occluded(&ray, 1e-4, t_max, ignore1, NO_PRIM);
                assert_eq!(
                    occ,
                    closest.is_some(),
                    "occluded mismatch for mode={mode:?} k={k}"
                );
            }
        }
    }

    #[test]
    fn bvh4_every_sphere_in_exactly_one_leaf() {
        let s = random_spheres(5000, 7);
        let bvh4 = Bvh4::build(&s, &[]);
        let mut idx = bvh4.leaf_indices();
        idx.sort_unstable();
        assert_eq!(idx, (0..5000u32).collect::<Vec<_>>());
        assert!(bvh4.depth() < 25, "BVH4 tree too deep: {}", bvh4.depth());
    }

    #[test]
    fn topology_restores_the_same_tree() {
        let (tris, _) = random_triangles(3000, 11);
        let built = Bvh::build(&[], &tris);
        let sorted: Vec<TriGeom> = built.order().iter().map(|r| tris[(r & PRIM_INDEX_MASK) as usize]).collect();
        let topology = built.topology().unwrap();
        let restored = Bvh::from_topology(&[], &sorted, &[], &topology).unwrap();
        assert_eq!(format!("{:?}", built.nodes()), format!("{:?}", restored.nodes()));

        // With spheres: same hits as a tree built from scratch.
        let spheres = random_spheres(40, 5);
        let joined = Bvh::from_topology(&spheres, &sorted, &[], &topology).unwrap();
        let full = Bvh::build(&spheres, &sorted);
        let attribs = vec![TriAttrib::flat(Material::Lambertian { albedo: Vec3::new(0.5, 0.5, 0.5) }); sorted.len()];
        let mut rng = Rng::new(3);
        for _ in 0..2000 {
            let origin = Vec3::new(rng.range(-12.0, 12.0), rng.range(-12.0, 12.0), rng.range(-12.0, 12.0));
            let ray = Ray { origin, dir: rng.unit_vector() };
            let t = |b: &Bvh| b.hit(&spheres, &sorted, &attribs, &[], &ray, 1e-4, f64::INFINITY, NO_PRIM).map(|h| h.t);
            assert_eq!(t(&joined), t(&full));
        }

        // Data that doesn't belong to the mesh is refused, not misread.
        assert!(Bvh::from_topology(&[], &sorted[1..], &[], &topology).is_none());
        assert!(Bvh::from_topology(&[], &sorted, &[], &topology[1..]).is_none());
        assert!(Bvh::from_topology(&[], &sorted, &[], &[INNER; 500]).is_none());
    }

    #[test]
    fn empty_and_single() {
        assert!(Bvh::build(&[], &[]).hit(&[], &[], &[], &[], &Ray { origin: Vec3::default(), dir: Vec3::new(0.0, 0.0, 1.0) }, 0.0, 1.0, NO_PRIM).is_none());
        assert!(Bvh4::build(&[], &[]).hit(&[], &[], &[], &[], &Ray { origin: Vec3::default(), dir: Vec3::new(0.0, 0.0, 1.0) }, 0.0, 1.0, NO_PRIM).is_none());
        let one = random_spheres(1, 3);
        assert_eq!(Bvh::build(&one, &[]).node_count(), 1);
        let bvh4_one = Bvh4::build(&one, &[]);
        assert_eq!(bvh4_one.leaf_count(), 1);
        assert_eq!(bvh4_one.depth(), 1);
        let three = random_spheres(3, 5);
        let bvh4_three = Bvh4::build(&three, &[]);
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
        node.min_x = [-1.0, 2.0, -1.0, f32::INFINITY];
        node.min_y = [-1.0, -1.0, -1.0, f32::INFINITY];
        node.min_z = [-1.0, -1.0, -10.0, f32::INFINITY];
        node.max_x = [1.0, 4.0, 1.0, f32::NEG_INFINITY];
        node.max_y = [1.0, 1.0, 1.0, f32::NEG_INFINITY];
        node.max_z = [1.0, 1.0, -5.0, f32::NEG_INFINITY];
        node.children = [0, 1, 2, EMPTY_CHILD];

        let inv = [1.0 / 0.0_f32, 1.0 / 0.0_f32, -1.0];
        let (mask, t_hit) = intersect4_scalar(&node, [0.0, 0.0, 5.0], inv, 0.001, f32::INFINITY);
        assert_eq!(mask, 0b0101);
        assert_eq!(t_hit[0], 4.0);
        assert_eq!(t_hit[2], 10.0);

        let (mask_face, _) = intersect4_scalar(&node, [1.0, 0.0, 5.0], inv, 0.001, f32::INFINITY);
        assert_eq!(mask_face, 0b0101);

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
            [1.0, 0.0, 5.0],
            [-1.0, -1.0, 5.0],
            [0.0, 0.0, -5.0],
            [-5.0, 0.0, 5.0],
            [f32::NAN, 0.0, 5.0],
            [0.0, f32::NAN, 0.0],
        ];
        for inv in parallel_invs {
            for origin in origins {
                assert_same(&node, origin, inv, 0.001, f32::INFINITY);
                assert_same(&node, origin, inv, 0.001, 10.0);
            }
        }
        assert_same(&node, [0.0, 0.0, 5.0], [f32::NAN, 1.0, -1.0], 0.001, f32::INFINITY);
    }

    #[test]
    fn alpha_cutout_bvh_matches_brute_force() {
        use crate::vec3::Point;
        // 2x2 alpha mask: top-left & bottom-right opaque (255), other two transparent (0)
        let mask_tex = Texture::from_rgba_srgb(
            2,
            2,
            vec![
                50, 180, 50, 255, 50, 180, 50, 0,
                50, 180, 50, 0, 50, 180, 50, 255,
            ],
        );
        let n = Vec3::new(0.0, 0.0, 1.0);
        let mat = Material::Lambertian {
            albedo: Vec3::new(1.0, 1.0, 1.0),
        };
        let geoms = vec![
            // Front alpha-cutout quad at z = 0
            TriGeom {
                p0: Point::new(-1.0, -1.0, 0.0),
                p1: Point::new(1.0, -1.0, 0.0),
                p2: Point::new(1.0, 1.0, 0.0),
            },
            TriGeom {
                p0: Point::new(-1.0, -1.0, 0.0),
                p1: Point::new(1.0, 1.0, 0.0),
                p2: Point::new(-1.0, 1.0, 0.0),
            },
            // Opaque backdrop quad at z = -2
            TriGeom {
                p0: Point::new(-2.0, -2.0, -2.0),
                p1: Point::new(2.0, -2.0, -2.0),
                p2: Point::new(2.0, 2.0, -2.0),
            },
            TriGeom {
                p0: Point::new(-2.0, -2.0, -2.0),
                p1: Point::new(2.0, 2.0, -2.0),
                p2: Point::new(-2.0, 2.0, -2.0),
            },
        ];
        let attribs = vec![
            TriAttrib {
                n0: n,
                n1: n,
                n2: n,
                uv0: [0.0, 0.0],
                uv1: [1.0, 0.0],
                uv2: [1.0, 1.0],
                material: mat,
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
                material: mat,
                tex_id: 0,
                has_alpha: true,
            },
            TriAttrib::flat(mat),
            TriAttrib::flat(mat),
        ];
        for mode in [crate::scene::AccelMode::Bvh2, crate::scene::AccelMode::Bvh4] {
            let scene = Scene::with_prims(
                Vec::new(),
                geoms.clone(),
                attribs.clone(),
                vec![mask_tex.clone()],
                Vec::new(),
                false,
                mode,
            );
            let mut rng = Rng::new(42);
            for _ in 0..2000 {
                let target = Point::new(rng.range(-1.2, 1.2), rng.range(-1.2, 1.2), 0.0);
                let origin = Point::new(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), 3.0);
                let ray = Ray {
                    origin,
                    dir: (target - origin).unit(),
                };
                let a = scene.hit(&ray, 1e-4, f64::INFINITY).map(|h| (h.t, h.prim_ref));
                let b = scene
                    .hit_brute_force(&ray, 1e-4, f64::INFINITY, NO_PRIM)
                    .map(|h| (h.t, h.prim_ref));
                assert_eq!(a, b, "alpha cutout hit mismatch for {mode:?}");
                assert_eq!(
                    scene.occluded(&ray, 1e-4, 4.0, NO_PRIM, NO_PRIM),
                    scene.occluded_brute_force(&ray, 1e-4, 4.0, NO_PRIM, NO_PRIM),
                    "alpha cutout occluded mismatch for {mode:?}"
                );
            }
            // Ray through transparent quadrant (-0.5, -0.5) passes through z=0 and hits z=-2 (t=5.0)
            let pass_ray = Ray {
                origin: Point::new(-0.5, -0.5, 3.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
            };
            let h_pass = scene.hit(&pass_ray, 1e-4, f64::INFINITY).unwrap();
            assert!((h_pass.t - 5.0).abs() < 1e-9);
            assert!(!scene.occluded(&pass_ray, 1e-4, 4.0, NO_PRIM, NO_PRIM));

            // Ray through opaque quadrant (0.5, -0.5) stops at z=0 (t=3.0)
            let block_ray = Ray {
                origin: Point::new(0.5, -0.5, 3.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
            };
            let h_block = scene.hit(&block_ray, 1e-4, f64::INFINITY).unwrap();
            assert!((h_block.t - 3.0).abs() < 1e-9);
            assert!(scene.occluded(&block_ray, 1e-4, 4.0, NO_PRIM, NO_PRIM));
        }
    }
}
