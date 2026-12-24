//! Small rigid-sphere physics for the interactive demo: spheres collide with each other and
//! with the scene's real triangle meshes (through the same BVH the path tracer uses).
//!
//! Fixed-step sequential impulses with position correction. Bodies start asleep, so a scene
//! stays exactly as authored (and keeps accumulating samples) until something touches it.

use crate::bvh::{BvhNode, PRIM_INDEX_MASK, PRIM_TRI_BIT};
use crate::rigid::RigidBody;
use crate::scene::{Accel, Scene, TriGeom};
use crate::vec3::{Point, Vec3};

const SUBSTEP: f64 = 1.0 / 240.0;
const MAX_SUBSTEPS: usize = 24;
const ITERATIONS: usize = 4;
const RESTITUTION: f64 = 0.45;
const FRICTION: f64 = 0.45;
/// Seconds of near-rest after which a body falls asleep.
const SLEEP_TIME: f64 = 0.35;

#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub pos: Point,
    pub vel: Vec3,
    pub radius: f64,
    /// Never moves (ground and wall spheres).
    pub fixed: bool,
    pub awake: bool,
    still: f64,
}

impl Body {
    pub fn new(pos: Point, radius: f64, fixed: bool) -> Self {
        Self { pos, vel: Vec3::default(), radius, fixed, awake: false, still: 0.0 }
    }
}

/// A body following the pointer.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub body: usize,
    pub target: Point,
}

/// A rigid body hanging from the pointer by the point where it was grabbed.
#[derive(Clone, Copy, Debug)]
pub struct HeldRigid {
    pub index: usize,
    /// In body coordinates.
    pub grip: Vec3,
    pub target: Point,
}

pub struct World {
    pub bodies: Vec<Body>,
    pub rigids: Vec<RigidBody>,
    pub held_rigid: Option<HeldRigid>,
    /// World units per "metre": gravity and speed thresholds scale with it.
    pub scale: f64,
    pub held: Option<Held>,
}

/// Closest point to `p` on triangle `t` (Ericson, Real-Time Collision Detection, 5.1.5).
pub fn closest_point_on_triangle(p: Point, t: &TriGeom) -> Point {
    let (a, b, c) = (t.p0, t.p1, t.p2);
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3).max(1e-300));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6).max(1e-300));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-300));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Call `f(normal, penetration)` for every triangle touching the sphere.
fn mesh_contacts(scene: &Scene, pos: Point, radius: f64, mut f: impl FnMut(Vec3, f64)) {
    let Accel::Bvh2(bvh) = scene.accel() else { return };
    let nodes = bvh.nodes();
    if nodes.is_empty() {
        return;
    }
    let outside = |lo: f64, hi: f64, c: f64| c + radius < lo || c - radius > hi;
    let mut stack = vec![0usize];
    while let Some(n) = stack.pop() {
        let b = nodes[n].bounds();
        if outside(b.min.x, b.max.x, pos.x) || outside(b.min.y, b.max.y, pos.y) || outside(b.min.z, b.max.z, pos.z) {
            continue;
        }
        match nodes[n] {
            BvhNode::Inner { left, right, .. } => stack.extend([left, right]),
            BvhNode::Leaf { start, count, .. } => {
                for &r in &bvh.order()[start..start + count] {
                    if (r & PRIM_TRI_BIT) == 0 {
                        continue;
                    }
                    let tri = &scene.tri_geoms[(r & PRIM_INDEX_MASK) as usize];
                    let d = pos - closest_point_on_triangle(pos, tri);
                    let dist = d.length();
                    if dist < radius && dist > 1e-9 {
                        f(d / dist, radius - dist);
                    }
                }
            }
        }
    }
}

const RIGID_ITERATIONS: usize = 10;
const RIGID_RESTITUTION: f64 = 0.3;
const RIGID_FRICTION: f64 = 0.5;

#[derive(Clone, Copy, Debug)]
enum Other {
    Ground,
    Ball(usize),
    Rigid(usize),
}

struct Contact {
    body: usize,
    other: Other,
    point: Point,
    /// Away from `other`.
    normal: Vec3,
    depth: f64,
    bounce: f64,
    /// Impulses so far: along the normal, and friction.
    pushed: f64,
    rubbed: Vec3,
}

impl Contact {
    fn new(body: usize, other: Other, point: Point, normal: Vec3, depth: f64) -> Self {
        Self { body, other, point, normal, depth, bounce: 0.0, pushed: 0.0, rubbed: Vec3::default() }
    }
}

/// Is a ball in contact with the body, or very nearly?
fn touches(body: &RigidBody, pos: Point, radius: f64) -> bool {
    let p = body.pose.to_body(pos);
    p.length() < body.reach + radius * 1.1 && body.parts.iter().any(|&(q, r)| (p - q).length() < (r + radius) * 1.04)
}

/// Call `f(point, normal, depth)` where a sphere overlaps the body; the normal points from
/// the sphere to the body.
fn sphere_contacts(body: &RigidBody, pos: Point, radius: f64, mut f: impl FnMut(Point, Vec3, f64)) {
    for &(part, r) in &body.parts {
        let d = body.pose.to_world(part) - pos;
        let dist = d.length();
        if dist < r + radius && dist > 1e-12 {
            let n = d / dist;
            f(pos + n * radius, n, r + radius - dist);
        }
    }
}

impl World {
    /// Bodies for every sphere of the scene. Spheres much larger than the scene's typical
    /// ones (ground, room walls, distant suns) are fixed.
    pub fn from_scene(scene: &Scene) -> Self {
        let mut radii: Vec<f64> = scene.spheres.iter().map(|s| s.radius).collect();
        radii.sort_by(f64::total_cmp);
        let typical = radii.get(radii.len() / 2).copied().unwrap_or(1.0);
        let (lo, hi) = scene.default_fog_bounds();
        let extent = (hi - lo).length();
        let limit = if scene.tri_geoms.is_empty() { typical * 12.0 } else { extent * 0.12 };
        let outside = |p: Point| {
            let m = extent * 0.5;
            p.x < lo.x - m || p.y < lo.y - m || p.z < lo.z - m || p.x > hi.x + m || p.y > hi.y + m || p.z > hi.z + m
        };
        let bodies: Vec<Body> = scene
            .spheres
            .iter()
            .map(|s| Body::new(s.center, s.radius, s.radius > limit || outside(s.center)))
            .collect();
        let mut movable: Vec<f64> = bodies.iter().filter(|b| !b.fixed).map(|b| b.radius).collect();
        movable.sort_by(f64::total_cmp);
        // A typical ball should feel ~20 cm wide; without balls, assume a
        // room about 14 m from corner to corner.
        let scale = if movable.len() >= 8 { movable[movable.len() / 2] / 0.2 } else { extent / 14.0 };
        // A single model on show is treated as something the size of a hand.
        let scale = if scene.static_tris() == 0 && !scene.props.is_empty() { extent / 0.8 } else { scale };
        Self { bodies, rigids: Vec::new(), held_rigid: None, scale: scale.max(1e-6), held: None }
    }

    pub fn any_awake(&self) -> bool {
        self.held.is_some()
            || self.held_rigid.is_some()
            || self.bodies.iter().any(|b| b.awake)
            || self.rigids.iter().any(|r| r.awake)
    }

    /// Wake a body and everything resting on it.
    pub fn wake(&mut self, i: usize) {
        let mut queue = vec![i];
        while let Some(i) = queue.pop() {
            let b = self.bodies[i];
            if b.fixed || (b.awake && b.still == 0.0) {
                continue;
            }
            self.bodies[i].awake = true;
            self.bodies[i].still = 0.0;
            for (j, o) in self.bodies.iter().enumerate() {
                if !o.fixed && !o.awake && o.pos.y > b.pos.y && (o.pos - b.pos).length() < (o.radius + b.radius) * 1.04 {
                    queue.push(j);
                }
            }
            for k in 0..self.rigids.len() {
                let r = &self.rigids[k];
                if !r.awake && r.pose.pos.y > b.pos.y && touches(r, b.pos, b.radius) {
                    self.wake_rigid(k);
                }
            }
        }
    }

    /// Wake a rigid body and everything touching it.
    pub fn wake_rigid(&mut self, k: usize) {
        self.rigids[k].still = 0.0;
        if self.rigids[k].awake {
            return;
        }
        self.rigids[k].awake = true;
        for i in 0..self.bodies.len() {
            let b = self.bodies[i];
            if !b.fixed && !b.awake && touches(&self.rigids[k], b.pos, b.radius) {
                self.wake(i);
            }
        }
        for j in 0..self.rigids.len() {
            let touching = !self.rigids[j].awake
                && self.rigids[k].parts.iter().any(|&(p, r)| touches(&self.rigids[j], self.rigids[k].pose.to_world(p), r));
            if touching {
                self.wake_rigid(j);
            }
        }
    }

    /// Advance by `dt` seconds. Returns true if anything moved.
    pub fn step(&mut self, dt: f64, scene: &Scene) -> bool {
        if !self.any_awake() || dt <= 0.0 {
            return false;
        }
        // Small bodies at high speed need shorter substeps, or they would tunnel.
        let fastest = self
            .bodies
            .iter()
            .filter(|b| b.awake)
            .map(|b| b.vel.length() / b.radius)
            .chain(self.rigids.iter().filter(|r| r.awake).map(|r| {
                let thinnest = r.parts.iter().map(|p| p.1).fold(f64::MAX, f64::min);
                (r.vel.length() + r.omega.length() * r.reach) / thinnest
            }))
            .fold(0.0, f64::max);
        let dt = dt.min(0.05);
        let n = ((dt / SUBSTEP).max(dt * fastest * 2.0).ceil() as usize).clamp(1, MAX_SUBSTEPS);
        for _ in 0..n {
            self.substep(dt / n as f64, scene);
        }
        true
    }

    fn substep(&mut self, h: f64, scene: &Scene) {
        let g = 9.81 * self.scale;
        let max_speed = 40.0 * self.scale;
        if let Some(held) = self.held {
            self.wake(held.body);
        }
        for (i, b) in self.bodies.iter_mut().enumerate() {
            if !b.awake || b.fixed {
                continue;
            }
            match self.held {
                Some(held) if held.body == i => b.vel = (held.target - b.pos) * 18.0,
                _ => {
                    b.vel.y -= g * h;
                    b.vel = b.vel * (1.0 - 0.15 * h);
                }
            }
            let speed = b.vel.length();
            if speed > max_speed {
                b.vel = b.vel * (max_speed / speed);
            }
            // Never move more than most of a radius per substep.
            let step = b.vel * h;
            let len = step.length();
            b.pos += if len > 0.8 * b.radius { step * (0.8 * b.radius / len) } else { step };
        }

        let bounce_min = 0.35 * self.scale;
        for iteration in 0..ITERATIONS {
            for i in 0..self.bodies.len() {
                if !self.bodies[i].awake {
                    continue;
                }
                for j in 0..self.bodies.len() {
                    // Awake pairs are visited once.
                    if i != j && !(self.bodies[j].awake && j < i) {
                        self.solve_pair(i, j, bounce_min, iteration == 0);
                    }
                }
                let b = self.bodies[i];
                let (mut pos, mut vel) = (b.pos, b.vel);
                mesh_contacts(scene, b.pos, b.radius, |n, depth| {
                    pos += n * (depth * 0.6);
                    let vn = vel.dot(n);
                    if vn < 0.0 {
                        let e = if iteration == 0 && vn < -bounce_min { RESTITUTION } else { 0.0 };
                        let jn = -(1.0 + e) * vn;
                        vel += n * jn;
                        let vt = vel - n * vel.dot(n);
                        let t = vt.length();
                        if t > 1e-12 {
                            vel = vel - vt * ((FRICTION * jn).min(t) / t);
                        }
                    }
                });
                self.bodies[i].pos = pos;
                self.bodies[i].vel = vel;
            }
        }

        let rest = 0.06 * self.scale;
        let held = self.held.map(|h| h.body);
        for (i, b) in self.bodies.iter_mut().enumerate() {
            if !b.awake || held == Some(i) {
                continue;
            }
            // Rolling resistance: slow bodies come to rest instead of creeping forever.
            let speed = b.vel.length();
            if speed < 6.0 * rest {
                b.vel = b.vel * (1.0 - 1.5 * h);
            }
            if speed < rest + g * h * 1.5 {
                b.still += h;
                if b.still > SLEEP_TIME {
                    b.awake = false;
                    b.vel = Vec3::default();
                }
            } else {
                b.still = 0.0;
            }
            // Fell out of the world: park it.
            if b.pos.y < -200.0 * self.scale {
                b.awake = false;
                b.vel = Vec3::default();
            }
        }
        if !self.rigids.is_empty() {
            self.move_rigids(h, scene);
        }
    }

    fn move_rigids(&mut self, h: f64, scene: &Scene) {
        let g = 9.81 * self.scale;
        if let Some(held) = self.held_rigid {
            self.wake_rigid(held.index);
        }
        for r in self.rigids.iter_mut().filter(|r| r.awake) {
            r.vel.y -= g * h;
            r.vel = r.vel * (1.0 - 0.1 * h);
            r.omega = r.omega * (1.0 - 0.4 * h);
            let limit = 40.0 * self.scale / r.vel.length().max(1e-12);
            r.vel = r.vel * limit.min(1.0);
        }
        let mut contacts = self.rigid_contacts(scene);
        let bounce_min = 0.35 * self.scale;
        for c in &mut contacts {
            let speed = self.closing_speed(c);
            c.bounce = if speed < -bounce_min { -RIGID_RESTITUTION * speed } else { 0.0 };
        }
        for _ in 0..RIGID_ITERATIONS {
            if let Some(held) = self.held_rigid {
                // The hand pulls the grabbed point towards the pointer and calms the spin.
                let r = &mut self.rigids[held.index];
                let p = r.pose.to_world(held.grip);
                let wanted = (held.target - p) * 18.0;
                for axis in [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)] {
                    let miss = (wanted - r.velocity_at(p)).dot(axis);
                    r.push(p, axis * (miss / r.mobility(p, axis)));
                }
                r.omega = r.omega * (1.0 - (3.0 * h / RIGID_ITERATIONS as f64).min(1.0));
            }
            for c in &mut contacts {
                self.solve_contact(c);
            }
        }
        for r in self.rigids.iter_mut().filter(|r| r.awake) {
            r.advance(h);
        }
        // Push overlapping bodies apart, leaving a little overlap so resting contacts persist.
        let slop = 0.002 * self.scale;
        for c in &contacts {
            let push = c.normal * ((c.depth - slop).max(0.0) * 0.2 / self.pair_mobility(c, c.normal));
            self.rigids[c.body].shift(c.point, push);
            match c.other {
                Other::Rigid(k) if self.rigids[k].awake => self.rigids[k].shift(c.point, -push),
                Other::Ball(i) => {
                    let w = self.ball_inv_mass(i);
                    self.bodies[i].pos += push * -w;
                }
                _ => {}
            }
        }

        let rest = 0.08 * self.scale;
        let held = self.held_rigid.map(|h| h.index);
        for (k, r) in self.rigids.iter_mut().enumerate() {
            if !r.awake || held == Some(k) {
                continue;
            }
            if r.vel.length() + r.omega.length() * r.reach < rest + g * h * 1.5 {
                r.still += h;
                if r.still > SLEEP_TIME {
                    r.stop();
                }
            } else {
                r.still = 0.0;
            }
            if r.pose.pos.y < -200.0 * self.scale {
                r.stop();
            }
        }
    }

    /// Everything the rigid bodies touch. Wakes sleeping things that are really hit.
    fn rigid_contacts(&mut self, scene: &Scene) -> Vec<Contact> {
        let mut out = Vec::new();
        let hit = 0.07 * self.scale;
        for k in 0..self.rigids.len() {
            for i in 0..self.bodies.len() {
                let b = self.bodies[i];
                let r = &self.rigids[k];
                if !(r.awake || b.awake) || (b.pos - r.pose.pos).length() > r.reach + b.radius {
                    continue;
                }
                let before = out.len();
                sphere_contacts(r, b.pos, b.radius, |point, normal, depth| {
                    out.push(Contact::new(k, Other::Ball(i), point, normal, depth));
                });
                if out.len() > before {
                    let fast = out[before..].iter().any(|c| self.closing_speed(c) < -hit);
                    if fast && !b.awake && !b.fixed {
                        self.wake(i);
                    }
                    if fast && !self.rigids[k].awake {
                        self.wake_rigid(k);
                    }
                }
            }
            for j in k + 1..self.rigids.len() {
                let (a, b) = (&self.rigids[k], &self.rigids[j]);
                if !(a.awake || b.awake) || (a.pose.pos - b.pose.pos).length() > a.reach + b.reach {
                    continue;
                }
                let before = out.len();
                for &(p, radius) in &b.parts {
                    let p = b.pose.to_world(p);
                    if (p - a.pose.pos).length() < a.reach + radius {
                        sphere_contacts(a, p, radius, |point, normal, depth| {
                            out.push(Contact::new(k, Other::Rigid(j), point, normal, depth));
                        });
                    }
                }
                if out[before..].iter().any(|c| self.closing_speed(c) < -hit) {
                    self.wake_rigid(k);
                    self.wake_rigid(j);
                }
            }
            let r = &self.rigids[k];
            if r.awake {
                for &(p, radius) in &r.parts {
                    let p = r.pose.to_world(p);
                    mesh_contacts(scene, p, radius, |normal, depth| {
                        out.push(Contact::new(k, Other::Ground, p - normal * radius, normal, depth));
                    });
                }
            }
        }
        // Contacts where nothing can move (one asleep, the other fixed) are of no use.
        out.retain(|c| self.pair_mobility(c, c.normal) > 0.0);
        out
    }

    fn ball_inv_mass(&self, i: usize) -> f64 {
        let b = &self.bodies[i];
        match self.held {
            _ if b.fixed || !b.awake => 0.0,
            Some(h) if h.body == i => 0.02 / b.radius.powi(3),
            _ => 1.0 / b.radius.powi(3),
        }
    }

    fn pair_mobility(&self, c: &Contact, dir: Vec3) -> f64 {
        let of = |k: usize| if self.rigids[k].awake { self.rigids[k].mobility(c.point, dir) } else { 0.0 };
        of(c.body)
            + match c.other {
                Other::Ground => 0.0,
                Other::Ball(i) => self.ball_inv_mass(i),
                Other::Rigid(k) => of(k),
            }
    }

    fn relative_velocity(&self, c: &Contact) -> Vec3 {
        self.rigids[c.body].velocity_at(c.point)
            - match c.other {
                Other::Ground => Vec3::default(),
                Other::Ball(i) => self.bodies[i].vel,
                Other::Rigid(k) => self.rigids[k].velocity_at(c.point),
            }
    }

    /// Negative while the two approach each other.
    fn closing_speed(&self, c: &Contact) -> f64 {
        self.relative_velocity(c).dot(c.normal)
    }

    fn apply(&mut self, c: &Contact, impulse: Vec3) {
        if self.rigids[c.body].awake {
            self.rigids[c.body].push(c.point, impulse);
        }
        match c.other {
            Other::Rigid(k) if self.rigids[k].awake => self.rigids[k].push(c.point, -impulse),
            Other::Ball(i) => {
                let w = self.ball_inv_mass(i);
                self.bodies[i].vel += impulse * -w;
            }
            _ => {}
        }
    }

    fn solve_contact(&mut self, c: &mut Contact) {
        // Accumulated impulses may shrink again in later rounds, but never pull.
        let push = (c.bounce - self.closing_speed(c)) / self.pair_mobility(c, c.normal);
        let total = (c.pushed + push).max(0.0);
        self.apply(c, c.normal * (total - c.pushed));
        c.pushed = total;

        let v = self.relative_velocity(c);
        let slide = v - c.normal * v.dot(c.normal);
        let speed = slide.length();
        if speed > 1e-12 {
            let dir = slide / speed;
            let mut rubbed = c.rubbed - dir * (speed / self.pair_mobility(c, dir));
            let limit = RIGID_FRICTION * c.pushed;
            let size = rubbed.length();
            if size > limit {
                rubbed = rubbed * (limit / size);
            }
            self.apply(c, rubbed - c.rubbed);
            c.rubbed = rubbed;
        }
    }

    fn solve_pair(&mut self, i: usize, j: usize, bounce_min: f64, first: bool) {
        let (a, b) = (self.bodies[i], self.bodies[j]);
        let d = b.pos - a.pos;
        let reach = a.radius + b.radius;
        let dist2 = d.dot(d);
        if dist2 >= reach * reach || dist2 < 1e-24 {
            return;
        }
        let dist = dist2.sqrt();
        let n = d / dist;
        let rel = b.vel - a.vel;
        let vn = rel.dot(n);
        // A sleeping body acts as a wall until it is really hit.
        if !b.awake && !b.fixed && vn < -0.2 * bounce_min {
            self.wake(j);
        }
        let held = self.held.map(|h| h.body);
        let inv_mass = |k: usize, body: &Body| {
            if body.fixed || !self.bodies[k].awake {
                0.0
            } else if held == Some(k) {
                0.02 / body.radius.powi(3) // the hand is strong, but not immovable
            } else {
                1.0 / body.radius.powi(3)
            }
        };
        let (wa, wb) = (inv_mass(i, &a), inv_mass(j, &b));
        let w = wa + wb;
        if w <= 0.0 {
            return;
        }
        let push = n * ((reach - dist) * 0.6 / w);
        self.bodies[i].pos = a.pos - push * wa;
        self.bodies[j].pos = b.pos + push * wb;
        if vn >= 0.0 {
            return;
        }
        let e = if first && vn < -bounce_min { RESTITUTION } else { 0.0 };
        let jn = -(1.0 + e) * vn / w;
        let mut impulse = n * jn;
        let vt = rel - n * vn;
        let t = vt.length();
        if t > 1e-12 {
            impulse = impulse - vt * ((FRICTION * jn).min(t / w * 0.3) / t);
        }
        self.bodies[i].vel = a.vel - impulse * wa;
        self.bodies[j].vel = b.vel + impulse * wb;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsdf::Material;
    use crate::scene::{AccelMode, Sphere, TriAttrib};
    use crate::vec3::Color;

    fn matte() -> Material {
        Material::Lambertian { albedo: Color::new(0.5, 0.5, 0.5) }
    }

    /// 20x20 floor at y = 0 plus spheres.
    fn floor_scene(balls: &[(f64, f64, f64, f64)]) -> Scene {
        let p = |x: f64, z: f64| Point::new(x, 0.0, z);
        let geoms = vec![
            TriGeom { p0: p(-10.0, -10.0), p1: p(-10.0, 10.0), p2: p(10.0, 10.0) },
            TriGeom { p0: p(-10.0, -10.0), p1: p(10.0, 10.0), p2: p(10.0, -10.0) },
        ];
        let attribs = vec![TriAttrib::flat(matte()); 2];
        let spheres = balls
            .iter()
            .map(|&(x, y, z, r)| Sphere { center: Point::new(x, y, z), radius: r, material: matte() })
            .collect();
        Scene::with_prims(spheres, geoms, attribs, vec![], vec![], false, AccelMode::None).into_dynamic()
    }

    fn world(scene: &Scene) -> World {
        World { scale: 1.0, ..World::from_scene(scene) }
    }

    fn run(w: &mut World, scene: &Scene, secs: f64) {
        for _ in 0..(secs * 60.0) as usize {
            w.step(1.0 / 60.0, scene);
        }
    }

    #[test]
    fn closest_point_covers_face_edges_and_vertices() {
        let t = TriGeom { p0: Point::new(0.0, 0.0, 0.0), p1: Point::new(1.0, 0.0, 0.0), p2: Point::new(0.0, 1.0, 0.0) };
        let near = |p: Point, q: Point| assert!((closest_point_on_triangle(p, &t) - q).length() < 1e-12, "{p:?}");
        near(Point::new(0.2, 0.2, 3.0), Point::new(0.2, 0.2, 0.0));
        near(Point::new(-1.0, -1.0, 1.0), Point::new(0.0, 0.0, 0.0));
        near(Point::new(0.5, -2.0, 0.0), Point::new(0.5, 0.0, 0.0));
        near(Point::new(1.0, 1.0, 0.0), Point::new(0.5, 0.5, 0.0));
        near(Point::new(3.0, -0.5, 0.0), Point::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn untouched_scene_never_moves() {
        let s = floor_scene(&[(0.0, 5.0, 0.0, 0.2)]);
        let mut w = world(&s);
        run(&mut w, &s, 1.0);
        assert_eq!(w.bodies[0].pos, Point::new(0.0, 5.0, 0.0), "floating bodies stay put until touched");
    }

    #[test]
    fn dropped_ball_bounces_then_rests_on_the_mesh() {
        let s = floor_scene(&[(0.3, 2.0, 0.1, 0.2)]);
        let mut w = world(&s);
        w.wake(0);
        let (mut bounced, mut lowest) = (false, f64::MAX);
        for _ in 0..600 {
            w.step(1.0 / 60.0, &s);
            bounced |= w.bodies[0].vel.y > 1.0;
            lowest = lowest.min(w.bodies[0].pos.y);
        }
        assert!(bounced);
        assert!(lowest > 0.12, "sank into the floor: {lowest}");
        assert!(!w.any_awake(), "should fall asleep");
        assert!((w.bodies[0].pos.y - 0.2).abs() < 0.01, "{:?}", w.bodies[0].pos);
    }

    #[test]
    fn fast_ball_does_not_tunnel_through_a_thin_floor() {
        let s = floor_scene(&[(0.0, 3.0, 0.0, 0.1)]);
        let mut w = world(&s);
        w.wake(0);
        w.bodies[0].vel = Vec3::new(3.0, -40.0, 0.0);
        run(&mut w, &s, 1.0);
        assert!(w.bodies[0].pos.y > 0.0, "{:?}", w.bodies[0].pos);
    }

    #[test]
    fn collision_transfers_momentum_and_wakes_the_target() {
        let s = floor_scene(&[(0.0, 0.2, 0.0, 0.2), (1.0, 0.2, 0.0, 0.2)]);
        let mut w = world(&s);
        w.wake(0);
        w.bodies[0].vel = Vec3::new(4.0, 0.0, 0.0);
        run(&mut w, &s, 0.5);
        assert!(w.bodies[1].pos.x > 1.2, "target did not move: {:?}", w.bodies[1].pos);
        let gap = (w.bodies[1].pos - w.bodies[0].pos).length();
        assert!(gap > 0.39, "interpenetrating: {gap}");
    }

    #[test]
    fn removing_support_wakes_what_rests_on_it() {
        let s = floor_scene(&[(0.0, 0.2, 0.0, 0.2), (0.0, 0.6, 0.0, 0.2), (3.0, 0.2, 0.0, 0.2)]);
        let mut w = world(&s);
        w.wake(0);
        assert!(w.bodies[1].awake && !w.bodies[2].awake);
    }

    #[test]
    fn held_ball_follows_the_pointer_and_keeps_its_speed_when_released() {
        let s = floor_scene(&[(0.0, 0.2, 0.0, 0.2)]);
        let mut w = world(&s);
        for i in 0..60 {
            w.held = Some(Held { body: 0, target: Point::new(i as f64 * 0.05, 1.5, 0.0) });
            w.step(1.0 / 60.0, &s);
        }
        assert!(w.bodies[0].pos.y > 1.2);
        w.held = None;
        w.step(1.0 / 60.0, &s);
        assert!(w.bodies[0].vel.x > 1.0, "throw velocity {:?}", w.bodies[0].vel);
    }

    /// A unit cube of 3x3x3 spheres; its corners and edges are exactly rounded by them.
    fn cube(pos: Point) -> RigidBody {
        let r = 1.0 / 6.0;
        let at = |i: i32| i as f64 * (0.5 - r);
        let parts: Vec<(Vec3, f64)> =
            (0..27).map(|i| (Vec3::new(at(i % 3 - 1), at(i / 3 % 3 - 1), at(i / 9 - 1)), r)).collect();
        let (mut b, _) = RigidBody::new(&parts, 0.24);
        b.pose.pos = pos;
        b
    }

    #[test]
    fn tumbling_cube_comes_to_rest_flat_on_a_side() {
        let s = floor_scene(&[]);
        let mut w = world(&s);
        let mut c = cube(Point::new(0.0, 2.0, 0.0));
        c.pose.rot = crate::rigid::Rotation::about(Vec3::new(0.6, 0.0, 0.8), 0.6);
        c.omega = Vec3::new(1.0, 2.0, 0.5);
        c.vel = Vec3::new(1.5, 0.0, 0.0);
        c.awake = true;
        w.rigids.push(c);
        let mut lowest = f64::MAX;
        for _ in 0..480 {
            w.step(1.0 / 60.0, &s);
            let r = &w.rigids[0];
            lowest = r.parts.iter().map(|&(p, q)| r.pose.to_world(p).y - q).fold(lowest, f64::min);
        }
        let r = &w.rigids[0];
        assert!(lowest > -0.06, "sank into the floor: {lowest}");
        assert!(!r.awake, "still moving: {:?} {:?}", r.vel, r.omega);
        assert!((r.pose.pos.y - 0.5).abs() < 0.02, "not flat: {:?}", r.pose);
    }

    #[test]
    fn energy_never_grows_without_a_push() {
        let s = floor_scene(&[]);
        let mut w = world(&s);
        for (i, y) in [1.0, 2.2, 3.4].into_iter().enumerate() {
            let mut c = cube(Point::new(0.1 * i as f64, y, 0.0));
            c.awake = true;
            w.rigids.push(c);
        }
        let energy = |w: &World| -> f64 {
            w.rigids.iter().map(|r| r.kinetic_energy() + 9.81 * r.pose.pos.y / r.inv_mass).sum()
        };
        let start = energy(&w);
        for _ in 0..600 {
            w.step(1.0 / 60.0, &s);
            assert!(energy(&w) < start * 1.02, "{} > {start}", energy(&w));
        }
        assert!(!w.any_awake(), "a small pile should settle");
    }

    #[test]
    fn ball_knocks_over_a_sleeping_body_and_slows_down() {
        let s = floor_scene(&[(-3.0, 0.8, 0.0, 0.3)]);
        let mut w = world(&s);
        w.rigids.push(cube(Point::new(0.0, 0.5, 0.0)));
        run(&mut w, &s, 0.5);
        assert!(!w.rigids[0].awake, "nothing touched it yet");
        w.wake(0);
        w.bodies[0].vel = Vec3::new(12.0, 1.0, 0.0);
        run(&mut w, &s, 0.4);
        assert!(w.rigids[0].pose.pos.x > 0.02, "{:?}", w.rigids[0].pose);
        assert!(w.bodies[0].vel.x < 6.0, "{:?}", w.bodies[0].vel);
    }

    #[test]
    fn removing_the_body_under_a_ball_wakes_the_ball() {
        let s = floor_scene(&[(0.0, 1.3, 0.0, 0.3)]);
        let mut w = world(&s);
        w.rigids.push(cube(Point::new(0.0, 0.5, 0.0)));
        w.wake_rigid(0);
        assert!(w.bodies[0].awake);
    }

    #[test]
    fn held_body_hangs_from_the_pointer() {
        let s = floor_scene(&[]);
        let mut w = world(&s);
        w.rigids.push(cube(Point::new(0.0, 0.5, 0.0)));
        let grip = Vec3::new(0.5, 0.5, 0.0);
        w.held_rigid = Some(HeldRigid { index: 0, grip, target: Point::new(0.0, 3.0, 0.0) });
        run(&mut w, &s, 4.0);
        let r = &w.rigids[0];
        assert!((r.pose.to_world(grip) - Point::new(0.0, 3.0, 0.0)).length() < 0.1);
        assert!(r.pose.pos.y < 2.5, "should hang below the hand: {:?}", r.pose.pos);
        w.held_rigid = None;
        run(&mut w, &s, 4.0);
        assert!(!w.any_awake() && w.rigids[0].pose.pos.y < 0.8);
    }

    /// The playground's props stand on the floor, and waking them doesn't topple the cubes.
    #[test]
    fn playground_props_start_at_rest() {
        let s = crate::scene::playground_scene(AccelMode::None).into_dynamic();
        for (i, p) in s.props.iter().enumerate() {
            let low = s.tri_geoms[p.tris.clone()].iter().flat_map(|g| [g.p0.y, g.p1.y, g.p2.y]).fold(f64::MAX, f64::min);
            let expected = if i == 4 { 0.5 } else { 0.0 };
            assert!((low - expected).abs() < 0.01, "prop {i} starts at height {low}");
        }
        let mut w = World::from_scene(&s);
        w.rigids = s.props.iter().map(|p| p.body.clone()).collect();
        let before: Vec<Point> = w.rigids.iter().map(|r| r.pose.pos).collect();
        (2..5).for_each(|i| w.wake_rigid(i));
        run(&mut w, &s, 3.0);
        for i in 2..5 {
            let moved = (w.rigids[i].pose.pos - before[i]).length();
            assert!(moved < 0.03, "cube {i} moved {moved}");
            assert!(!w.rigids[i].awake, "cube {i} never settles");
        }
    }
}
