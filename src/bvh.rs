//! Bounding volume hierarchy (BVH) built with the surface area heuristic.
//!
//! Testing a ray against every sphere costs O(n) per ray. A BVH wraps groups
//! of nearby spheres in axis-aligned boxes, nested into a binary tree, so a
//! ray that misses a box skips everything inside it. Typical cost drops to
//! roughly O(log n).
//!
//! Construction uses the *surface area heuristic* (SAH): the chance that a
//! random ray hits a box is proportional to its surface area, so the best
//! split of a node minimizes  area(L)·count(L) + area(R)·count(R).
//! Candidate splits are evaluated with binning (12 buckets per axis), which
//! gives nearly the quality of an exhaustive search at a fraction of the cost.
//!
//! The tree is stored as a flat array of nodes and traversed with an
//! explicit stack, visiting the nearer child first so that the closest hit
//! found so far can prune the farther child.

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
enum Node {
    /// Primitives `order[start..start + count]`.
    Leaf { bounds: Aabb, start: usize, count: usize },
    /// Children at indices `left` and `right`; `axis` is the split axis.
    Inner { bounds: Aabb, left: usize, right: usize, axis: usize },
}

pub struct Bvh {
    nodes: Vec<Node>,
    order: Vec<usize>,
}

const BINS: usize = 12;
const MAX_LEAF: usize = 4;

impl Bvh {
    pub fn build(spheres: &[Sphere]) -> Bvh {
        let boxes: Vec<Aabb> = spheres.iter().map(Aabb::of_sphere).collect();
        let centers: Vec<Vec3> = spheres.iter().map(|s| s.center).collect();
        let mut bvh = Bvh {
            nodes: Vec::with_capacity(2 * spheres.len().max(1)),
            order: (0..spheres.len()).collect(),
        };
        if !spheres.is_empty() {
            bvh.build_node(&boxes, &centers, 0, spheres.len());
        }
        bvh
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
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

    fn build_node(&mut self, boxes: &[Aabb], centers: &[Vec3], start: usize, end: usize) -> usize {
        let idx = &mut self.order[start..end];
        let bounds = idx.iter().fold(Aabb::EMPTY, |b, &i| b.union(boxes[i]));
        let cbounds = idx.iter().fold(Aabb::EMPTY, |b, &i| b.grow(centers[i]));
        let count = end - start;
        let me = self.nodes.len();
        self.nodes.push(Node::Leaf { bounds, start, count });
        if count <= 1 {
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
        let left = self.build_node(boxes, centers, start, mid);
        let right = self.build_node(boxes, centers, mid, end);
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
        let mut best = None;
        let mut stack: Vec<usize> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(n) = stack.pop() {
            match self.nodes[n] {
                Node::Leaf { bounds, start, count } => {
                    if !bounds.hit(ray.origin, inv, t_min, closest) {
                        continue;
                    }
                    for &k in &self.order[start..start + count] {
                        if let Some(h) = spheres[k].hit(ray, t_min, closest) {
                            closest = h.t;
                            best = Some(h);
                        }
                    }
                }
                Node::Inner { bounds, left, right, axis } => {
                    if !bounds.hit(ray.origin, inv, t_min, closest) {
                        continue;
                    }
                    // push the far child first so the near child is popped next
                    let (near, far) = if neg[axis] { (right, left) } else { (left, right) };
                    stack.push(far);
                    stack.push(near);
                }
            }
        }
        best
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
        let scene = Scene::new(spheres, true);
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
    fn empty_and_single() {
        assert!(Bvh::build(&[]).hit(&[], &Ray { origin: Vec3::default(), dir: Vec3::new(0.0, 0.0, 1.0) }, 0.0, 1.0).is_none());
        let one = random_spheres(1, 3);
        assert_eq!(Bvh::build(&one).node_count(), 1);
    }
}
