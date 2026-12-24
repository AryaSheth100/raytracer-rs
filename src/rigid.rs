//! Rigid bodies of any shape for the interactive demo. A body collides as a cluster of
//! spheres fixed to it, so it can use the same sphere-triangle and sphere-sphere tests as the
//! balls in `physics`, but it has mass, inertia and rotation like the solid it stands for.

use crate::vec3::{Point, Vec3};

/// Unit quaternion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotation {
    w: f64,
    v: Vec3,
}

impl Rotation {
    pub const IDENTITY: Rotation = Rotation { w: 1.0, v: Vec3::new(0.0, 0.0, 0.0) };

    /// Rotation by `angle` radians about the unit vector `axis`.
    pub fn about(axis: Vec3, angle: f64) -> Self {
        Self { w: (angle * 0.5).cos(), v: axis * (angle * 0.5).sin() }
    }

    pub fn to_array(&self) -> [f64; 4] {
        [self.w, self.v.x, self.v.y, self.v.z]
    }

    /// From any multiple of `to_array`'s result; `None` for all zeros.
    pub fn from_array([w, x, y, z]: [f64; 4]) -> Option<Self> {
        let n = (w * w + x * x + y * y + z * z).sqrt();
        (n > 1e-9).then(|| Self { w: w / n, v: Vec3::new(x, y, z) / n })
    }

    pub fn apply(&self, p: Vec3) -> Vec3 {
        let t = self.v.cross(p) * 2.0;
        p + t * self.w + self.v.cross(t)
    }

    pub fn inverse(&self) -> Self {
        Self { w: self.w, v: -self.v }
    }

    /// `self` after `first`.
    pub fn after(&self, first: &Rotation) -> Self {
        let w = self.w * first.w - self.v.dot(first.v);
        let v = first.v * self.w + self.v * first.w + self.v.cross(first.v);
        let n = (w * w + v.dot(v)).sqrt();
        Self { w: w / n, v: v / n }
    }

    fn turned(&self, omega: Vec3, dt: f64) -> Self {
        let speed = omega.length();
        if speed * dt < 1e-12 {
            return *self;
        }
        Rotation::about(omega / speed, speed * dt).after(self)
    }
}

/// Position and orientation: body coordinates to world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub pos: Point,
    pub rot: Rotation,
}

impl Pose {
    pub fn at(pos: Point) -> Self {
        Self { pos, rot: Rotation::IDENTITY }
    }

    pub fn to_world(&self, p: Point) -> Point {
        self.pos + self.rot.apply(p)
    }

    pub fn to_body(&self, p: Point) -> Point {
        self.rot.inverse().apply(p - self.pos)
    }
}

/// Symmetric 3x3 matrix as columns.
type Mat3 = [Vec3; 3];

fn mul(m: &Mat3, v: Vec3) -> Vec3 {
    m[0] * v.x + m[1] * v.y + m[2] * v.z
}

fn inverse(m: &Mat3) -> Mat3 {
    let (a, b, c) = (m[0], m[1], m[2]);
    let d = 1.0 / a.dot(b.cross(c));
    let rows = [b.cross(c) * d, c.cross(a) * d, a.cross(b) * d];
    [
        Vec3::new(rows[0].x, rows[1].x, rows[2].x),
        Vec3::new(rows[0].y, rows[1].y, rows[2].y),
        Vec3::new(rows[0].z, rows[1].z, rows[2].z),
    ]
}

#[derive(Clone, Debug)]
pub struct RigidBody {
    pub pose: Pose,
    pub vel: Vec3,
    /// Angular velocity in world coordinates, radians per second.
    pub omega: Vec3,
    pub awake: bool,
    /// Collision spheres in body coordinates, whose origin is the centre of mass.
    pub parts: Vec<(Vec3, f64)>,
    /// All parts lie within this distance of the centre.
    pub reach: f64,
    pub(crate) inv_mass: f64,
    /// In body coordinates.
    inv_inertia: Mat3,
    pub(crate) still: f64,
}

impl RigidBody {
    /// `mass` in the unit of `physics` (a ball of radius r has mass r³). The parts are assumed
    /// to be spread like the mass and are re-centred on their centre of mass; returns the body
    /// and that centre.
    pub fn new(parts: &[(Vec3, f64)], mass: f64) -> (Self, Vec3) {
        assert!(!parts.is_empty() && mass > 0.0);
        let share = mass / parts.len() as f64;
        let centre = parts.iter().fold(Vec3::default(), |c, p| c + p.0) / parts.len() as f64;
        let parts: Vec<(Vec3, f64)> = parts.iter().map(|&(p, r)| (p - centre, r)).collect();
        let mut inertia = [Vec3::default(); 3];
        for &(p, r) in &parts {
            let own = p.dot(p) + 0.4 * r * r;
            inertia[0] += (Vec3::new(own, 0.0, 0.0) - p * p.x) * share;
            inertia[1] += (Vec3::new(0.0, own, 0.0) - p * p.y) * share;
            inertia[2] += (Vec3::new(0.0, 0.0, own) - p * p.z) * share;
        }
        let body = Self {
            pose: Pose::at(centre),
            vel: Vec3::default(),
            omega: Vec3::default(),
            awake: false,
            reach: parts.iter().map(|(p, r)| p.length() + r).fold(0.0, f64::max),
            parts,
            inv_mass: 1.0 / mass,
            inv_inertia: inverse(&inertia),
            still: 0.0,
        };
        (body, centre)
    }

    pub fn velocity_at(&self, p: Point) -> Vec3 {
        self.vel + self.omega.cross(p - self.pose.pos)
    }

    fn turn_response(&self, torque: Vec3) -> Vec3 {
        let r = &self.pose.rot;
        r.apply(mul(&self.inv_inertia, r.inverse().apply(torque)))
    }

    /// Change of the velocity at `p` along `n` per unit of impulse along `n` applied there.
    pub(crate) fn mobility(&self, p: Point, n: Vec3) -> f64 {
        let arm = p - self.pose.pos;
        self.inv_mass + self.turn_response(arm.cross(n)).cross(arm).dot(n)
    }

    pub(crate) fn push(&mut self, p: Point, impulse: Vec3) {
        self.vel += impulse * self.inv_mass;
        let arm = p - self.pose.pos;
        self.omega += self.turn_response(arm.cross(impulse));
    }

    /// Move without changing the velocity, as if pushed at `p`.
    pub(crate) fn shift(&mut self, p: Point, push: Vec3) {
        let arm = p - self.pose.pos;
        self.pose.pos += push * self.inv_mass;
        self.pose.rot = self.pose.rot.turned(self.turn_response(arm.cross(push)), 1.0);
    }

    pub(crate) fn advance(&mut self, dt: f64) {
        self.pose.pos += self.vel * dt;
        self.pose.rot = self.pose.rot.turned(self.omega, dt);
    }

    pub(crate) fn stop(&mut self) {
        self.vel = Vec3::default();
        self.omega = Vec3::default();
        self.awake = false;
    }

    pub fn kinetic_energy(&self) -> f64 {
        let r = &self.pose.rot;
        let w = r.inverse().apply(self.omega);
        0.5 * self.vel.dot(self.vel) / self.inv_mass + 0.5 * w.dot(mul(&inverse(&self.inv_inertia), w))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) {
        assert!((a - b).length() < 1e-9, "{a:?} != {b:?}");
    }

    #[test]
    fn rotations_compose_and_invert() {
        let quarter = Rotation::about(Vec3::new(0.0, 1.0, 0.0), std::f64::consts::FRAC_PI_2);
        close(quarter.apply(Vec3::new(1.0, 0.0, 0.0)), Vec3::new(0.0, 0.0, -1.0));
        let tilt = Rotation::about(Vec3::new(0.6, 0.0, 0.8), 0.7);
        let p = Vec3::new(0.3, -1.2, 2.0);
        close(tilt.after(&quarter).apply(p), tilt.apply(quarter.apply(p)));
        close(tilt.inverse().apply(tilt.apply(p)), p);
        let pose = Pose { pos: Vec3::new(4.0, 5.0, 6.0), rot: tilt };
        close(pose.to_body(pose.to_world(p)), p);
    }

    #[test]
    fn inertia_of_two_weights_on_a_rod() {
        // Point-like masses of 1 at x = +-2: spinning about x is easy, about y and z I = 8.
        let (mut b, centre) = RigidBody::new(&[(Vec3::new(1.0, 7.0, 0.0), 1e-3), (Vec3::new(5.0, 7.0, 0.0), 1e-3)], 2.0);
        close(centre, Vec3::new(3.0, 7.0, 0.0));
        let tip = b.pose.to_world(Vec3::new(2.0, 0.0, 0.0));
        b.push(tip, Vec3::new(0.0, 0.0, 1.0));
        close(b.vel, Vec3::new(0.0, 0.0, 0.5));
        assert!((b.omega.y + 2.0 / 8.0).abs() < 1e-6, "{:?}", b.omega);
        // Hitting one end moves it like a free mass of 1.
        assert!((b.mobility(tip, Vec3::new(0.0, 0.0, 1.0)) - 1.0).abs() < 1e-6);
        assert!((b.velocity_at(tip).z - 1.0).abs() < 1e-6);
    }

    #[test]
    fn free_spin_keeps_the_shape() {
        let (mut b, _) = RigidBody::new(&[(Vec3::new(-1.0, 0.0, 0.0), 0.2), (Vec3::new(1.0, 0.5, 0.0), 0.2)], 1.0);
        b.omega = Vec3::new(3.0, 5.0, -2.0);
        let tip = |b: &RigidBody| (b.pose.to_world(b.parts[0].0) - b.pose.pos).length();
        let before = tip(&b);
        for _ in 0..10_000 {
            b.advance(1.0 / 240.0);
        }
        assert!((tip(&b) - before).abs() < 1e-9);
    }
}
