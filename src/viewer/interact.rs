//! Direct manipulation of a dynamic scene: grab, throw and add balls, edit materials, move
//! the sun. Owns the CPU copy of the scene and keeps the GPU viewer in step with it.

use crate::bsdf::Material;
use crate::hdr::EnvMap;
use crate::physics::{Body, Held, World};
use crate::bvh::PRIM_TRI_BIT;
use crate::scene::{Camera, Ray, Scene, Sphere};
use crate::vec3::{Color, Point, Vec3};
use crate::viewer::app::ViewerApp;

/// What the pointer is over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    /// A sphere; `movable` ones can be grabbed.
    Sphere { index: usize, movable: bool },
    /// A mesh triangle (stands for everything sharing its material).
    Mesh { tri: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct Pick {
    pub target: Target,
    pub point: Point,
    pub material: Material,
}

pub struct Interaction {
    scene: Scene,
    world: World,
    /// Sphere centres at the last rendered frame.
    rendered: Vec<Point>,
    /// Drag plane of the held ball: distance along the view axis, and the grab offset.
    grab: Option<(f64, Vec3)>,
    /// Spheres of the original scene; balls added later are recycled first.
    base_spheres: usize,
    next_recycled: usize,
    max_spheres: usize,
    spawned: u32,
}

/// Ray through image position `(x, y)` in `[0, 1]`, y down (pinhole, no lens blur).
pub fn view_ray(cam: &Camera, x: f64, y: f64) -> Ray {
    let dir = cam.lower_left + cam.horizontal * x + cam.vertical * (1.0 - y) - cam.origin;
    Ray { origin: cam.origin, dir: dir.unit() }
}

/// Image position `(x, y)` in `[0, 1]` of a world point, or `None` behind the camera.
pub fn project(cam: &Camera, p: Point) -> Option<(f64, f64)> {
    let centre = cam.lower_left + cam.horizontal * 0.5 + cam.vertical * 0.5 - cam.origin;
    let d = p - cam.origin;
    let k = d.dot(centre) / centre.dot(centre);
    if k <= 1e-6 {
        return None;
    }
    let q = d / k - centre;
    let x = 0.5 + q.dot(cam.horizontal) / cam.horizontal.dot(cam.horizontal);
    let y = 0.5 + q.dot(cam.vertical) / cam.vertical.dot(cam.vertical);
    Some((x, 1.0 - y))
}

impl Interaction {
    /// `scene` must be the dynamic scene the viewer was created with.
    pub fn new(scene: Scene, max_spheres: usize) -> Self {
        let world = World::from_scene(&scene);
        let n = scene.spheres.len();
        Self {
            rendered: scene.spheres.iter().map(|s| s.center).collect(),
            scene,
            world,
            grab: None,
            base_spheres: n,
            next_recycled: n,
            max_spheres: max_spheres.max(n),
            spawned: 0,
        }
    }

    /// Switch off the scene's own distant suns (fixed emissive spheres outside the scene), so
    /// a sky with its own sun can replace them.
    pub fn remove_distant_suns(&mut self) {
        let (lo, hi) = self.scene.default_fog_bounds();
        let (centre, reach) = ((lo + hi) * 0.5, (hi - lo).length());
        for s in &mut self.scene.spheres {
            if matches!(s.material, Material::Emissive { .. }) && (s.center - centre).length() > reach {
                s.material = Material::Lambertian { albedo: Color::default() };
                s.radius *= 1e-3;
            }
        }
        self.scene.rebuild_lights();
    }

    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    pub fn world(&self) -> &World {
        &self.world
    }

    pub fn is_moving(&self) -> bool {
        self.world.any_awake()
    }

    pub fn is_holding(&self) -> bool {
        self.world.held.is_some()
    }

    pub fn pick(&self, cam: &Camera, x: f64, y: f64) -> Option<Pick> {
        let hit = self.scene.hit_ignoring(&view_ray(cam, x, y), 1e-4, f64::INFINITY, u32::MAX)?;
        let target = if (hit.prim_ref & PRIM_TRI_BIT) == 0 {
            let index = hit.prim_ref as usize;
            Target::Sphere { index, movable: !self.world.bodies[index].fixed }
        } else {
            Target::Mesh { tri: (hit.prim_ref & !PRIM_TRI_BIT) as usize }
        };
        Some(Pick { target, point: hit.point, material: self.material_of(target) })
    }

    pub fn material_of(&self, target: Target) -> Material {
        match target {
            Target::Sphere { index, .. } => self.scene.spheres[index].material,
            Target::Mesh { tri } => self.scene.tri_attribs[tri].material,
        }
    }

    /// Grab the movable ball at `(x, y)`. Returns false if there is none.
    pub fn grab(&mut self, cam: &Camera, x: f64, y: f64) -> bool {
        let Some(Pick { target: Target::Sphere { index, movable: true }, point, .. }) = self.pick(cam, x, y) else {
            return false;
        };
        let forward = (cam.at - cam.origin).unit();
        let centre = self.scene.spheres[index].center;
        self.grab = Some(((point - cam.origin).dot(forward), centre - point));
        self.world.held = Some(Held { body: index, target: centre });
        self.world.wake(index);
        true
    }

    /// Move the held ball so the grabbed point stays under the pointer.
    pub fn drag(&mut self, cam: &Camera, x: f64, y: f64) {
        if let (Some((depth, offset)), Some(held)) = (self.grab, &mut self.world.held) {
            let ray = view_ray(cam, x, y);
            let cos = ray.dir.dot((cam.at - cam.origin).unit()).max(1e-3);
            held.target = ray.origin + ray.dir * (depth / cos) + offset;
        }
    }

    /// Push the held ball away (+) or pull it closer (-), in steps of 8%.
    pub fn push_pull(&mut self, steps: f64) {
        if let Some((depth, _)) = &mut self.grab {
            *depth *= 1.08f64.powf(steps.clamp(-5.0, 5.0));
        }
    }

    /// Let go; the ball keeps the speed of the hand.
    pub fn release(&mut self) {
        self.world.held = None;
        self.grab = None;
    }

    /// Throw a new ball from the camera through `(x, y)`.
    pub fn throw_ball(&mut self, app: &mut ViewerApp, cam: &Camera, x: f64, y: f64) {
        const LOOKS: [Material; 6] = [
            Material::Metal { albedo: Color::new(1.0, 0.78, 0.34), roughness: 0.08 },
            Material::Dielectric { ior: 1.5, roughness: 0.0, dispersion: 0.0, absorption: [0.0; 3] },
            Material::Lambertian { albedo: Color::new(0.85, 0.16, 0.12) },
            Material::Emissive { color: Color::new(9.0, 6.0, 3.0) },
            Material::Metal { albedo: Color::new(0.95, 0.95, 0.97), roughness: 0.0 },
            Material::Lambertian { albedo: Color::new(0.12, 0.35, 0.8) },
        ];
        let material = LOOKS[self.spawned as usize % LOOKS.len()];
        self.spawned += 1;
        let scale = self.world.scale;
        let radius = 0.2 * scale;
        let ray = view_ray(cam, x, y);
        // Start in front of the camera, but not inside something close by.
        let clear = self
            .scene
            .hit_ignoring(&ray, 1e-4, f64::INFINITY, u32::MAX)
            .map_or(f64::INFINITY, |h| h.t);
        let start = (1.2 * scale).min((clear - radius * 1.5).max(0.0));
        let pos = ray.origin + ray.dir * start;
        let sphere = Sphere { center: pos, radius, material };
        let mut body = Body::new(pos, radius, false);
        body.awake = true;
        body.vel = ray.dir * (9.0 * scale) + Vec3::new(0.0, 1.0 * scale, 0.0);

        let index = if self.scene.spheres.len() < self.max_spheres {
            self.scene.spheres.push(sphere);
            self.world.bodies.push(body);
            self.rendered.push(pos);
            self.scene.spheres.len() - 1
        } else if self.max_spheres > self.base_spheres {
            // Full: reuse the oldest thrown ball.
            let i = self.next_recycled;
            self.next_recycled = if i + 1 < self.max_spheres { i + 1 } else { self.base_spheres };
            self.scene.spheres[i] = sphere;
            self.world.bodies[i] = body;
            self.rendered[i] = pos;
            i
        } else {
            return;
        };
        self.world.wake(index);
        self.scene.rebuild_lights();
        app.add_sphere(&self.scene);
    }

    /// Advance the physics and upload what moved. Call once per rendered frame.
    pub fn step(&mut self, app: &mut ViewerApp, dt_secs: f64) {
        if !self.world.step(dt_secs, &self.scene) {
            return;
        }
        for (s, b) in self.scene.spheres.iter_mut().zip(&self.world.bodies) {
            s.center = b.pos;
        }
        let motion: Vec<Vec3> = self.scene.spheres.iter().zip(&self.rendered).map(|(s, &old)| old - s.center).collect();
        for (r, s) in self.rendered.iter_mut().zip(&self.scene.spheres) {
            *r = s.center;
        }
        app.move_spheres(&self.scene, &motion);
    }

    /// Change the material of a sphere, or of every triangle sharing the picked one's
    /// material. Mesh surfaces cannot become lights (each emissive triangle needs its own
    /// light record); returns false then.
    pub fn set_material(&mut self, app: &mut ViewerApp, target: Target, material: Material) -> bool {
        let edited_tri = match target {
            Target::Sphere { index, .. } => {
                self.scene.spheres[index].material = material;
                None
            }
            Target::Mesh { tri } => {
                let was_light = matches!(self.scene.tri_attribs[tri].material, Material::Emissive { .. });
                if was_light || matches!(material, Material::Emissive { .. }) {
                    return false;
                }
                for (i, a) in self.scene.tri_attribs.iter_mut().enumerate() {
                    if app.renderer().shares_material(tri, i) {
                        a.material = material;
                        a.tex_id = crate::scene::NO_TEX;
                    }
                }
                Some((tri, material))
            }
        };
        self.scene.rebuild_lights();
        app.apply_scene_edit(&self.scene, edited_tri);
        true
    }

    /// Take the scene back, e.g. to rebuild the viewer with a new environment.
    pub fn into_scene(self) -> Scene {
        self.scene
    }

    /// Swap the sky. False if the viewer has no environment map of this size.
    pub fn set_env(&mut self, app: &mut ViewerApp, env: EnvMap) -> bool {
        let ok = app.update_env(&env, 1.0);
        if ok {
            self.scene.env = Some(std::sync::Arc::new(env));
            self.scene.env_intensity = 1.0;
        }
        ok
    }
}
