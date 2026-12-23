//! Props: small meshes that can move at runtime (see `physics` for how). Their triangles are
//! the last ones of the scene, in world coordinates, and are rewritten when the prop moves.
//! Each prop keeps its BVH in body coordinates, so that never needs rebuilding.

use crate::bvh::{Bvh, NO_PRIM, PRIM_TRI_BIT};
use crate::rigid::{Pose, RigidBody};
use crate::scene::{Hit, Ray, Scene, TriAttrib, TriGeom, WoopRay};
use crate::vec3::{Point, Vec3};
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
}

/// A mesh about to become a prop.
pub struct PropMesh {
    pub geoms: Vec<TriGeom>,
    pub attribs: Vec<TriAttrib>,
    /// Collision spheres in the same coordinates as the mesh, and the mass (see `RigidBody`).
    pub parts: Vec<(Vec3, f64)>,
    pub mass: f64,
}

impl PropMesh {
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
        // The mesh may stick out of its collision spheres a little.
        let reach = self.body.reach * 1.1;
        if miss.dot(miss) > reach * reach {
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

