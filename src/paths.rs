//! Recorded light paths, for showing how the renderer works: the same scattering decisions
//! as `Scene::trace`, but keeping every vertex.

use crate::bsdf::{Bsdf, Material};
use crate::bvh::{NO_PRIM, PRIM_TRI_BIT};
use crate::rng::Rng;
use crate::scene::{offset_ray_origin, sample_sphere_cone, sample_tri_light, Hit, Ray, Scene};
use crate::vec3::{Color, Point};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathEnd {
    /// Hit a lamp.
    Light,
    /// Left the scene into the sky or environment.
    Sky,
    /// Ran out of bounces or energy without finding light.
    Lost,
}

/// One path from the camera. `points[0]` is the camera; `tint[i]` is the colour the light
/// carried along segment `i` arrives with, relative to white (the path's throughput).
#[derive(Clone, Debug)]
pub struct LightPath {
    pub points: Vec<Point>,
    pub tint: Vec<Color>,
    pub end: PathEnd,
    /// Shadow rays that reached a light: (index of the vertex in `points`, point on the light
    /// or towards the sky).
    pub light_samples: Vec<(usize, Point)>,
}

impl LightPath {
    /// Whether the path brings any light back to the camera.
    pub fn found_light(&self) -> bool {
        self.end != PathEnd::Lost || !self.light_samples.is_empty()
    }
}

impl Scene {
    /// Next-event estimation at `hit`: aim at a random light (or the environment, if there are
    /// no lamps); returns the point if nothing is in the way.
    fn record_light_sample(&self, hit: &Hit, escape: f64, rng: &mut Rng) -> Option<Point> {
        let (dir, target) = if !self.lights.is_empty() {
            let light = self.sample_light(rng);
            let index = (light.prim_ref & !PRIM_TRI_BIT) as usize;
            let (dir, _) = if (light.prim_ref & PRIM_TRI_BIT) == 0 {
                let s = &self.spheres[index];
                sample_sphere_cone(hit.point, s.center, s.radius, rng)?
            } else {
                sample_tri_light(hit.point, &self.tri_geoms[index], rng)?
            };
            (dir, light.prim_ref)
        } else {
            let (dir, _, pdf) = self.env.as_ref()?.sample(rng);
            if pdf <= 0.0 {
                return None;
            }
            (dir, NO_PRIM)
        };
        if dir.dot(hit.normal) <= 0.0 || dir.dot(hit.ng) <= 0.0 {
            return None;
        }
        let ray = Ray { origin: offset_ray_origin(hit.point, hit.ng), dir };
        match self.hit_ignoring(&ray, 1e-3, f64::INFINITY, hit.prim_ref) {
            None if target == NO_PRIM => Some(ray.at(escape)),
            // Distant suns are drawn as a direction.
            Some(h) if h.prim_ref == target => Some(if h.t > escape * 4.0 { ray.at(escape) } else { h.point }),
            _ => None,
        }
    }

    /// Follow one path for up to `depth` bounces. A path that leaves the scene ends with a
    /// segment of length `escape`.
    pub fn record_path(&self, ray: &Ray, depth: u32, escape: f64, rng: &mut Rng) -> LightPath {
        let mut ray = Ray { origin: ray.origin, dir: ray.dir.unit() };
        let mut path = LightPath { points: vec![ray.origin], tint: Vec::new(), end: PathEnd::Lost, light_samples: Vec::new() };
        let mut throughput = Color::new(1.0, 1.0, 1.0);
        let mut ignore = NO_PRIM;
        let mut t_min = 1e-4;
        for _ in 0..depth {
            path.tint.push(throughput);
            let Some(hit) = self.hit_ignoring(&ray, t_min, f64::INFINITY, ignore) else {
                if self.sky || self.env.is_some() {
                    path.points.push(ray.at(escape));
                    path.end = PathEnd::Sky;
                } else {
                    path.tint.pop(); // nothing but black out there
                }
                break;
            };
            path.points.push(hit.point);
            if matches!(hit.material, Material::Emissive { .. }) {
                path.end = PathEnd::Light;
                break;
            }
            let bsdf = Bsdf::new(hit.material, hit.normal, hit.front_face);
            if !bsdf.is_delta() {
                if let Some(p) = self.record_light_sample(&hit, escape, rng) {
                    path.light_samples.push((path.points.len() - 1, p));
                }
            }
            let s = bsdf.sample(-ray.dir, rng);
            if s.pdf <= 0.0 || (s.wi.dot(hit.ng) > 0.0) != (s.wi.dot(hit.normal) > 0.0) {
                break;
            }
            throughput = throughput.hadamard(s.f * (s.wi.dot(hit.normal).abs() / s.pdf));
            if throughput.x.max(throughput.y).max(throughput.z) < 0.02 {
                break;
            }
            let is_tri = (hit.prim_ref & PRIM_TRI_BIT) != 0;
            let outward = if s.wi.dot(hit.ng) >= 0.0 { hit.ng } else { -hit.ng };
            let origin = if is_tri { offset_ray_origin(hit.point, outward) } else { hit.point };
            (ignore, t_min) = if is_tri { (hit.prim_ref, 1e-6) } else { (NO_PRIM, 1e-3) };
            ray = Ray { origin, dir: s.wi };
        }
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{cornell_mesh_camera, cornell_mesh_scene, AccelMode};
    use crate::viewer::interact_geometry::view_ray;

    #[test]
    fn paths_start_at_the_camera_and_follow_the_scene() {
        let scene = cornell_mesh_scene(AccelMode::Bvh2);
        let cam = cornell_mesh_camera(1.0);
        let mut rng = Rng::new(1);
        let (mut lit, mut long, mut sampled) = (0, 0, 0);
        for i in 0..300 {
            let ray = view_ray(&cam, 0.2 + 0.002 * i as f64, 0.6);
            let p = scene.record_path(&ray, 30, 100.0, &mut rng);
            assert_eq!(p.points[0], cam.origin);
            assert_eq!(p.points.len(), p.tint.len() + 1);
            assert_eq!(p.tint[0], Color::new(1.0, 1.0, 1.0));
            for w in p.points.windows(2) {
                let (a, b) = (w[0], w[1]);
                let d = b - a;
                // Nothing solid between two consecutive vertices.
                let blocked = scene.hit_ignoring(&Ray { origin: a, dir: d }, 1e-4, 1.0 - 1e-4, NO_PRIM);
                assert!(blocked.is_none(), "segment passes through a surface");
            }
            for &(i, q) in &p.light_samples {
                let d = q - p.points[i];
                let blocked = scene.hit_ignoring(&Ray { origin: p.points[i], dir: d }, 1e-4, 1.0 - 1e-4, NO_PRIM);
                assert!(blocked.is_none(), "shadow ray passes through a surface");
            }
            sampled += usize::from(p.found_light());
            lit += usize::from(p.end == PathEnd::Light);
            long += usize::from(p.points.len() > 4);
        }
        // Hitting the small lamp by chance is rare; aiming at it almost always works.
        assert!((1..60).contains(&lit) && long > 50 && sampled > 250, "{lit} {long} {sampled}");
    }
}
