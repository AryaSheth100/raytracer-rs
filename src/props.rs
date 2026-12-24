//! Props: small meshes that can move at runtime (see `physics` for how). Their triangles are
//! the last ones of the scene, in world coordinates, and are rewritten when the prop moves.
//! Each prop keeps its BVH in body coordinates, so that never needs rebuilding.

use crate::bsdf::Material;
use crate::bvh::{Aabb, Bvh, NO_PRIM, PRIM_TRI_BIT};
use crate::rng::Rng;
use crate::rigid::{Pose, RigidBody};
use crate::scene::{Hit, Ray, Scene, TriAttrib, TriGeom, WoopRay};
use crate::vec3::{Point, Vec3};
use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Clone)]
pub struct Prop {
    /// Its triangles in `Scene::tri_geoms` / `tri_attribs`.
    pub tris: Range<usize>,
    /// At rest, for physics to start from.
    pub body: RigidBody,
    pub pose: Pose,
    /// In body coordinates and BVH leaf order.
    geoms: Vec<TriGeom>,
    normals: Vec<[Vec3; 3]>,
    pub(crate) bvh: std::sync::Arc<Bvh>,
    /// All triangles lie within this distance of the centre.
    radius: f64,
}

/// A mesh about to become a prop.
pub struct PropMesh {
    pub geoms: Vec<TriGeom>,
    pub attribs: Vec<TriAttrib>,
    /// Collision spheres in the same coordinates as the mesh, and the mass (see `RigidBody`).
    pub parts: Vec<(Vec3, f64)>,
    pub mass: f64,
}

/// Most triangles of a movable mesh: all of them are moved and uploaded every frame.
pub const MAX_PROP_TRIS: usize = 60_000;

impl PropMesh {
    /// A prop from any mesh, with collision spheres fitted to its surface. Gives the mesh back
    /// if it can't move: too many triangles, cutouts, glowing parts or no volume.
    #[allow(clippy::type_complexity)]
    pub fn from_mesh(geoms: Vec<TriGeom>, attribs: Vec<TriAttrib>) -> Result<Self, (Vec<TriGeom>, Vec<TriAttrib>)> {
        let glows = |a: &TriAttrib| matches!(a.material, Material::Emissive { .. });
        let unsuitable = geoms.is_empty()
            || geoms.len() > MAX_PROP_TRIS
            || attribs.iter().any(|a| a.has_alpha || glows(a))
            || Bvh::build(&[], &geoms).max_leaf() > 8;
        if unsuitable {
            return Err((geoms, attribs));
        }
        let bounds = geoms.iter().fold(Aabb::EMPTY, |b, g| b.union(Aabb::of_triangle(g)));
        let size = bounds.max - bounds.min;
        let longest = size.x.max(size.y).max(size.z);
        let cell = longest / 6.0;
        let radius = cell * 0.5;

        // Points spread evenly over the surface, grouped into cells: position and normal.
        let areas: Vec<f64> = geoms.iter().map(|g| (g.p1 - g.p0).cross(g.p2 - g.p0).length()).collect();
        let step = areas.iter().sum::<f64>() / 12_000.0;
        let mut rng = Rng::new(1);
        let mut cells: BTreeMap<[i32; 3], Vec<(Vec3, Vec3)>> = BTreeMap::new();
        let mut owed = 0.5;
        for (g, area) in geoms.iter().zip(&areas) {
            owed += area / step;
            let normal = (g.p1 - g.p0).cross(g.p2 - g.p0) / area.max(1e-300);
            while owed >= 1.0 {
                owed -= 1.0;
                let (mut u, mut v) = (rng.next_f64(), rng.next_f64());
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let p = g.p0 + (g.p1 - g.p0) * u + (g.p2 - g.p0) * v;
                let q = (p - bounds.min) / cell;
                cells.entry([q.x as i32, q.y as i32, q.z as i32]).or_default().push((p, normal));
            }
        }
        // One sphere per cell, just inside the surface.
        let parts: Vec<(Vec3, f64)> = cells
            .values()
            .map(|points| {
                let n = points.len() as f64;
                let centre = points.iter().fold(Vec3::default(), |c, p| c + p.0) / n;
                let normal = points.iter().fold(Vec3::default(), |c, p| c + p.1) / n;
                if normal.length() < 0.2 {
                    return (centre, radius * 0.5); // both sides of something thin
                }
                let out = normal.unit();
                let top = points.iter().map(|p| (p.0 - centre).dot(out)).fold(0.0, f64::max);
                (centre + out * (top - radius), radius)
            })
            .collect();
        let volume: f64 = geoms.iter().map(|g| g.p0.dot(g.p1.cross(g.p2)) / 6.0).sum();
        let boxed = size.x * size.y * size.z;
        // Open or inside-out meshes have no meaningful volume; guess from the box.
        let volume = if volume > 0.05 * boxed && volume <= boxed { volume } else { 0.3 * boxed };
        let floor = 1e-3 * longest.powi(3);
        Ok(Self { geoms, attribs, parts, mass: volume.max(floor) / (4.0 / 3.0 * std::f64::consts::PI) })
    }

    pub fn scaled(mut self, k: f64) -> Self {
        for g in &mut self.geoms {
            (g.p0, g.p1, g.p2) = (g.p0 * k, g.p1 * k, g.p2 * k);
        }
        for p in &mut self.parts {
            *p = (p.0 * k, p.1 * k);
        }
        self.mass *= k * k * k;
        self
    }
}

fn move_geom(g: &TriGeom, f: impl Fn(Point) -> Point) -> TriGeom {
    TriGeom { p0: f(g.p0), p1: f(g.p1), p2: f(g.p2) }
}

impl Scene {
    /// Add a movable mesh at `pose` (of its own origin). Only means something once the scene is
    /// made dynamic; other scenes show it standing still.
    pub fn with_prop(mut self, mesh: PropMesh, pose: Pose) -> Scene {
        let (mut body, centre) = RigidBody::new(&mesh.parts, mesh.mass);
        body.pose = Pose { pos: pose.to_world(centre), rot: pose.rot };
        let geoms: Vec<TriGeom> = mesh.geoms.iter().map(|g| move_geom(g, |p| p - centre)).collect();
        let mut bvh = Bvh::build(&[], &geoms);
        let order: Vec<usize> = bvh.order().iter().map(|r| (r & !PRIM_TRI_BIT) as usize).collect();
        let mut old_to_new = vec![0u32; order.len()];
        order.iter().enumerate().for_each(|(new, &old)| old_to_new[old] = new as u32);
        bvh.remap_tris(&old_to_new);

        let corners = geoms.iter().flat_map(|g| [g.p0, g.p1, g.p2]);
        let radius = corners.map(|p| p.length()).fold(0.0, f64::max) * (1.0 + 1e-9);

        let start = self.tri_geoms.len();
        self.tri_geoms.extend(order.iter().map(|&i| geoms[i]));
        self.tri_attribs.extend(order.iter().map(|&i| mesh.attribs[i]));
        let mut prop = Prop {
            tris: start..self.tri_geoms.len(),
            pose: body.pose,
            body,
            geoms: self.tri_geoms[start..].to_vec(),
            normals: self.tri_attribs[start..].iter().map(|a| [a.n0, a.n1, a.n2]).collect(),
            bvh: std::sync::Arc::new(bvh),
            radius,
        };
        prop.place(prop.pose, &mut self.tri_geoms, &mut self.tri_attribs);
        self.props.push(prop);
        self
    }

    /// Number of triangles that never move (they come first).
    pub fn static_tris(&self) -> usize {
        self.props.first().map_or(self.tri_geoms.len(), |p| p.tris.start)
    }

    pub fn move_prop(&mut self, i: usize, pose: Pose) {
        self.props[i].place(pose, &mut self.tri_geoms, &mut self.tri_attribs);
    }

    pub(crate) fn hit_props(&self, ray: &Ray, t_min: f64, t_max: f64, ignore_prim: u32) -> Option<Hit> {
        let mut best = None;
        let mut closest = t_max;
        for p in &self.props {
            if let Some((ti, t, b0, b1)) = p.hit(self, ray, t_min, closest, [ignore_prim, NO_PRIM]) {
                closest = t;
                best = Some(self.tri_attribs[ti].make_hit(&self.tri_geoms[ti], ray, t, b0, b1, ti, &self.textures));
            }
        }
        best
    }

    pub(crate) fn props_occlude(&self, ray: &Ray, t_min: f64, t_max: f64, ignore: [u32; 2]) -> bool {
        self.props.iter().any(|p| p.hit(self, ray, t_min, t_max, ignore).is_some())
    }
}

impl Prop {
    fn place(&mut self, pose: Pose, geoms: &mut [TriGeom], attribs: &mut [TriAttrib]) {
        self.pose = pose;
        for (g, rest) in geoms[self.tris.clone()].iter_mut().zip(&self.geoms) {
            *g = move_geom(rest, |p| pose.to_world(p));
        }
        for (a, n) in attribs[self.tris.clone()].iter_mut().zip(&self.normals) {
            [a.n0, a.n1, a.n2] = n.map(|n| pose.rot.apply(n));
        }
    }

    /// `(triangle, t, b0, b1)` of the closest hit.
    fn hit(&self, scene: &Scene, ray: &Ray, t_min: f64, t_max: f64, ignore: [u32; 2]) -> Option<(usize, f64, f64, f64)> {
        let to_centre = self.pose.pos - ray.origin;
        let along = to_centre.dot(ray.dir) / ray.dir.dot(ray.dir);
        let miss = to_centre - ray.dir * along;
        if miss.dot(miss) > self.radius * self.radius {
            return None;
        }
        // Walk the body's BVH with the ray in body coordinates; test the world triangles.
        let back = self.pose.rot.inverse();
        let local = Ray { origin: self.pose.to_body(ray.origin), dir: back.apply(ray.dir) };
        let wr = WoopRay::new(ray);
        let mut best = None;
        let mut closest = t_max;
        self.bvh.visit_leaves(&local, t_min, t_max, |range| {
            for i in range {
                let ti = self.tris.start + i;
                if ignore.contains(&(ti as u32 | PRIM_TRI_BIT)) {
                    continue;
                }
                if let Some((t, b0, b1)) = scene.tri_geoms[ti].hit_woop(&wr, t_min, closest) {
                    closest = t;
                    best = Some((ti, t, b0, b1));
                }
            }
            closest
        });
        best
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::AccelMode;

    #[test]
    fn collision_spheres_fit_any_mesh() {
        let mat = Material::Lambertian { albedo: Vec3::new(0.5, 0.5, 0.5) };
        let shape = crate::shapes::torus_knot(1.0, 0.2, mat);
        let expected = shape.mass;
        let fitted = PropMesh::from_mesh(shape.geoms, shape.attribs).expect("a knot can move");
        assert!((fitted.mass / expected - 1.0).abs() < 0.1, "{} vs {expected}", fitted.mass);
        for g in fitted.geoms.iter().step_by(5) {
            let gap = fitted.parts.iter().map(|(p, r)| (g.p0 - *p).length() - r).fold(f64::MAX, f64::min);
            assert!((-0.17..0.12).contains(&gap), "{gap}");
        }

        // It falls onto the ground and comes to rest about as high as it is thick.
        let ground = crate::scene::Sphere { center: Point::new(0.0, -1000.0, 0.0), radius: 1000.0, material: mat };
        let scene = Scene::with_accel(vec![ground], true, AccelMode::None)
            .with_prop(fitted, Pose::at(Point::new(0.0, 2.0, 0.0)))
            .into_dynamic();
        let mut w = crate::physics::World::from_scene(&scene);
        w.rigids = scene.props.iter().map(|p| p.body.clone()).collect();
        w.wake_rigid(0);
        for _ in 0..600 {
            w.step(1.0 / 60.0, &scene);
        }
        assert!(!w.any_awake(), "never settles");
        let mut scene = scene;
        scene.move_prop(0, w.rigids[0].pose);
        let low = scene.tri_geoms.iter().flat_map(|g| [g.p0.y, g.p1.y, g.p2.y]).fold(f64::MAX, f64::min);
        assert!(low.abs() < 0.08, "lowest point at {low}");
    }

    #[test]
    fn unsuitable_meshes_stay_put() {
        let lamp = Material::Emissive { color: Vec3::new(1.0, 1.0, 1.0) };
        let shape = crate::shapes::rounded_cube(1.0, 0.1, lamp);
        assert!(PropMesh::from_mesh(shape.geoms, shape.attribs).is_err());
        let (g, a) = PropMesh::from_mesh(vec![], vec![]).err().unwrap();
        assert!(g.is_empty() && a.is_empty());
    }
}
