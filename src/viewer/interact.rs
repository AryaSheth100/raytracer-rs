//! Direct manipulation of a dynamic scene: grab, throw and add balls, edit materials, move
//! the sun. Owns the CPU copy of the scene and keeps the GPU viewer in step with it.

use crate::bsdf::Material;
use crate::hdr::EnvMap;
use crate::paths::{LightPath, PathEnd};
use crate::physics::{Body, Held, HeldRigid, World};
use crate::rigid::Pose;
use crate::rng::Rng;
use crate::bvh::PRIM_TRI_BIT;
use crate::scene::{Camera, Scene, Sphere};
use crate::vec3::{Color, Point, Vec3};
use crate::viewer::app::ViewerApp;
use crate::viewer::arrangement::Arrangement;
pub use crate::viewer::interact_geometry::{project_segment, view_ray};

/// What the pointer is over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    /// A sphere; `movable` ones can be grabbed.
    Sphere { index: usize, movable: bool },
    /// A movable mesh.
    Prop { index: usize },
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
    rendered_props: Vec<Pose>,
    /// Where things were at first, and what was edited since: see `arrangement`.
    first: (Vec<Point>, Vec<Pose>),
    edited: Vec<(Target, Material)>,
    /// Drag plane of the held ball: distance along the view axis, and the grab offset.
    grab: Option<(f64, Vec3)>,
    /// Spheres of the original scene; balls added later are recycled first.
    base_spheres: usize,
    next_recycled: usize,
    max_spheres: usize,
    spawned: u32,
    /// Light paths on display.
    paths: Vec<LightPath>,
}

impl Interaction {
    /// `scene` must be the dynamic scene the viewer was created with.
    pub fn new(scene: Scene, max_spheres: usize) -> Self {
        let mut world = World::from_scene(&scene);
        world.rigids = scene.props.iter().map(|p| p.body.clone()).collect();
        let n = scene.spheres.len();
        let centres: Vec<Point> = scene.spheres.iter().map(|s| s.center).collect();
        let poses: Vec<Pose> = scene.props.iter().map(|p| p.pose).collect();
        Self {
            first: (centres.clone(), poses.clone()),
            edited: Vec::new(),
            rendered: centres,
            rendered_props: poses,
            scene,
            world,
            grab: None,
            base_spheres: n,
            next_recycled: n,
            max_spheres: max_spheres.max(n),
            spawned: 0,
            paths: Vec::new(),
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
        self.world.held.is_some() || self.world.held_rigid.is_some()
    }

    pub fn pick(&self, cam: &Camera, x: f64, y: f64) -> Option<Pick> {
        let hit = self.scene.hit_ignoring(&view_ray(cam, x, y), 1e-4, f64::INFINITY, u32::MAX)?;
        let target = if (hit.prim_ref & PRIM_TRI_BIT) == 0 {
            let index = hit.prim_ref as usize;
            Target::Sphere { index, movable: !self.world.bodies[index].fixed }
        } else {
            let tri = (hit.prim_ref & !PRIM_TRI_BIT) as usize;
            self.target_of_triangle(tri)
        };
        Some(Pick { target, point: hit.point, material: self.material_of(target) })
    }

    pub fn material_of(&self, target: Target) -> Material {
        match target {
            Target::Sphere { index, .. } => self.scene.spheres[index].material,
            Target::Prop { index } => self.scene.tri_attribs[self.scene.props[index].tris.start].material,
            Target::Mesh { tri } => self.scene.tri_attribs[tri].material,
        }
    }

    /// Grab the ball or movable mesh at `(x, y)`. Returns false if there is none.
    pub fn grab(&mut self, cam: &Camera, x: f64, y: f64) -> bool {
        let Some(Pick { target, point, .. }) = self.pick(cam, x, y) else { return false };
        let depth = (point - cam.origin).dot((cam.at - cam.origin).unit());
        match target {
            Target::Sphere { index, movable: true } => {
                let centre = self.scene.spheres[index].center;
                self.grab = Some((depth, centre - point));
                self.world.held = Some(Held { body: index, target: centre });
                self.world.wake(index);
            }
            Target::Prop { index } => {
                let grip = self.world.rigids[index].pose.to_body(point);
                self.grab = Some((depth, Vec3::default()));
                self.world.held_rigid = Some(HeldRigid { index, grip, target: point });
                self.world.wake_rigid(index);
            }
            _ => return false,
        }
        true
    }

    /// Move what is held so the grabbed point stays under the pointer.
    pub fn drag(&mut self, cam: &Camera, x: f64, y: f64) {
        let Some((depth, offset)) = self.grab else { return };
        let ray = view_ray(cam, x, y);
        let cos = ray.dir.dot((cam.at - cam.origin).unit()).max(1e-3);
        let target = ray.origin + ray.dir * (depth / cos) + offset;
        if let Some(held) = &mut self.world.held {
            held.target = target;
        }
        if let Some(held) = &mut self.world.held_rigid {
            held.target = target;
        }
    }

    /// Push the held ball away (+) or pull it closer (-), in steps of 8%.
    pub fn push_pull(&mut self, steps: f64) {
        if let Some((depth, _)) = &mut self.grab {
            *depth *= 1.08f64.powf(steps.clamp(-5.0, 5.0));
        }
    }

    /// Let go; what was held keeps the speed of the hand.
    pub fn release(&mut self) {
        self.world.held = None;
        self.world.held_rigid = None;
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

    /// Everything that differs from the scene as it was opened.
    pub fn arrangement(&self) -> Arrangement {
        let s = &self.scene;
        let moved = |a: Point, b: Point| (a - b).length() > 1e-6;
        let mut out = Arrangement::default();
        for (i, (now, first)) in s.spheres.iter().zip(&self.first.0).enumerate() {
            if moved(now.center, *first) {
                out.balls.push((i, now.center));
            }
        }
        for (i, (now, first)) in s.props.iter().zip(&self.first.1).enumerate() {
            if now.pose != *first {
                out.props.push((i, now.pose));
            }
        }
        out.added = s.spheres[self.base_spheres..].iter().map(|b| (b.center, b.radius, b.material)).collect();
        for &(target, material) in &self.edited {
            match target {
                Target::Sphere { index, .. } if index < self.base_spheres => out.ball_materials.push((index, material)),
                Target::Sphere { .. } => {} // saved with the added ball
                Target::Prop { index } => out.mesh_materials.push((s.props[index].tris.start, material)),
                Target::Mesh { tri } => out.mesh_materials.push((tri, material)),
            }
        }
        out
    }

    /// Put things where a saved arrangement has them, at rest. Ignores what doesn't fit the
    /// scene.
    pub fn arrange(&mut self, app: &mut ViewerApp, saved: &Arrangement) {
        for &(i, pos) in &saved.balls {
            if i < self.base_spheres && !self.world.bodies[i].fixed {
                self.scene.spheres[i].center = pos;
                self.world.bodies[i].pos = pos;
            }
        }
        for &(i, pose) in &saved.props {
            if i < self.scene.props.len() {
                self.world.rigids[i].pose = pose;
                self.scene.move_prop(i, pose);
            }
        }
        for &(center, radius, material) in &saved.added {
            if self.scene.spheres.len() < self.max_spheres {
                self.scene.spheres.push(Sphere { center, radius, material });
                self.world.bodies.push(Body::new(center, radius, false));
                self.spawned += 1;
            }
        }
        self.rendered = self.scene.spheres.iter().map(|s| s.center).collect();
        self.rendered_props = self.scene.props.iter().map(|p| p.pose).collect();
        self.scene.rebuild_lights();
        app.replace_things(&self.scene);
        for &(index, material) in &saved.ball_materials {
            if index < self.base_spheres {
                self.set_material(app, Target::Sphere { index, movable: !self.world.bodies[index].fixed }, material);
            }
        }
        for &(tri, material) in &saved.mesh_materials {
            if tri < self.scene.tri_geoms.len() {
                self.set_material(app, self.target_of_triangle(tri), material);
            }
        }
    }

    fn target_of_triangle(&self, tri: usize) -> Target {
        match self.scene.props.iter().position(|p| p.tris.contains(&tri)) {
            Some(index) => Target::Prop { index },
            None => Target::Mesh { tri },
        }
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

        let mut moved = Vec::new();
        for (i, (body, last)) in self.world.rigids.iter().zip(&mut self.rendered_props).enumerate() {
            if body.pose != *last {
                moved.push((i, body.pose, *last));
                self.scene.move_prop(i, body.pose);
                *last = body.pose;
            }
        }
        app.move_props(&self.scene, &moved);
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
            Target::Mesh { .. } | Target::Prop { .. } => {
                let tri = match target {
                    Target::Prop { index } => self.scene.props[index].tris.start,
                    Target::Mesh { tri } => tri,
                    Target::Sphere { .. } => unreachable!(),
                };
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
        self.edited.retain(|(t, _)| *t != target);
        self.edited.push((target, material));
        self.scene.rebuild_lights();
        app.apply_scene_edit(&self.scene, edited_tri);
        true
    }

    /// Record `count` paths through image position `(x, y)`; returns them.
    pub fn trace_paths(&mut self, cam: &Camera, x: f64, y: f64, count: u32, depth: u32) -> &[LightPath] {
        let ray = view_ray(cam, x, y);
        let (lo, hi) = self.scene.default_fog_bounds();
        let escape = (hi - lo).length() * 0.4;
        let mut rng = Rng::new(u64::from(x.to_bits() as u32 ^ (y.to_bits() >> 20) as u32) + 1);
        self.paths = (0..count).map(|_| self.scene.record_path(&ray, depth, escape, &mut rng)).collect();
        &self.paths
    }

    pub fn clear_paths(&mut self) {
        self.paths.clear();
    }

    /// The recorded paths as seen by `cam`: per visible segment
    /// `[path, start, end, x0, y0, x1, y1, r, g, b, outcome]`, where `start`/`end` are
    /// distances along the path as a fraction of the longest path, colours are display values
    /// and `outcome` is 0 (found no light), 1 (sky), 2 (lamp) or 3 (a shadow ray that reached
    /// a light).
    pub fn project_paths(&self, cam: &Camera) -> Vec<f32> {
        let lengths = |p: &LightPath| p.points.windows(2).map(|w| (w[1] - w[0]).length()).collect::<Vec<_>>();
        let longest = self.paths.iter().map(|p| lengths(p).iter().sum::<f64>()).fold(1e-9, f64::max);
        let mut out = Vec::new();
        for (i, p) in self.paths.iter().enumerate() {
            let outcome = match p.end {
                PathEnd::Lost if p.found_light() => 2.0,
                PathEnd::Lost => 0.0,
                PathEnd::Sky => 1.0,
                PathEnd::Light => 2.0,
            };
            let mut along = 0.0;
            let mut reached = vec![0.0; p.points.len()];
            for (k, (w, len)) in p.points.windows(2).zip(lengths(p)).enumerate() {
                let (start, end) = (along / longest, (along + len) / longest);
                along += len;
                reached[k + 1] = along / longest;
                // The first segment starts at the camera itself: nothing to see until the
                // camera has moved away from where the path was recorded.
                if let Some([a, b]) = project_segment(cam, w[0], w[1]) {
                    let t = p.tint[k];
                    let peak = t.x.max(t.y).max(t.z).max(1e-6);
                    let c = (t / peak) * (0.35 + 0.65 * peak.min(1.0));
                    out.extend([i as f64, start, end, a.0, a.1, b.0, b.1, c.x.sqrt(), c.y.sqrt(), c.z.sqrt(), outcome].map(|v| v as f32));
                }
            }
            for &(k, q) in &p.light_samples {
                if let Some([a, b]) = project_segment(cam, p.points[k], q) {
                    out.extend([i as f64, reached[k], reached[k] + 0.05, a.0, a.1, b.0, b.1, 1.0, 0.86, 0.45, 3.0].map(|v| v as f32));
                }
            }
        }
        out
    }

    /// Take the scene back, e.g. to rebuild the viewer with a new environment.
    pub fn into_scene(self) -> Scene {
        self.scene
    }

    /// Swap the sky. False if the viewer has no environment map of this size.
    pub fn set_env(&mut self, app: &mut ViewerApp, env: EnvMap, intensity: f64) -> bool {
        let ok = app.update_env(&env, intensity);
        if ok {
            self.scene.env = Some(std::sync::Arc::new(env));
            self.scene.env_intensity = intensity;
        }
        ok
    }
}
