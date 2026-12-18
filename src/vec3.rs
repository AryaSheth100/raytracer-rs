use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

/// A 3D vector used for points, directions and RGB colors.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

pub type Color = Vec3;
pub type Point = Vec3;

impl Vec3 {
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Vec3 { x, y, z }
    }
    pub fn dot(self, o: Vec3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn unit(self) -> Vec3 {
        self / self.length()
    }
    #[inline]
    pub fn get(self, axis: usize) -> f64 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
    /// Component-wise product (used to tint light by a surface color).
    pub fn hadamard(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x * o.x, self.y * o.y, self.z * o.z)
    }
    #[allow(dead_code)]
    pub fn near_zero(self) -> bool {
        self.x.abs() < 1e-8 && self.y.abs() < 1e-8 && self.z.abs() < 1e-8
    }
    /// Mirror reflection of `self` around surface normal `n`.
    pub fn reflect(self, n: Vec3) -> Vec3 {
        self - n * 2.0 * self.dot(n)
    }
    /// Refraction by Snell's law. `ratio` = n1 / n2. `self` and `n` must be unit vectors.
    #[allow(dead_code)]
    pub fn refract(self, n: Vec3, ratio: f64) -> Vec3 {
        let cos_theta = (-self).dot(n).min(1.0);
        let perp = (self + n * cos_theta) * ratio;
        let parallel = n * -(1.0 - perp.dot(perp)).abs().sqrt();
        perp + parallel
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl AddAssign for Vec3 {
    fn add_assign(&mut self, o: Vec3) {
        *self = *self + o;
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}
impl Mul<f64> for Vec3 {
    type Output = Vec3;
    fn mul(self, t: f64) -> Vec3 {
        Vec3::new(self.x * t, self.y * t, self.z * t)
    }
}
impl Div<f64> for Vec3 {
    type Output = Vec3;
    fn div(self, t: f64) -> Vec3 {
        self * (1.0 / t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_and_cross() {
        let x = Vec3::new(1.0, 0.0, 0.0);
        let y = Vec3::new(0.0, 1.0, 0.0);
        assert_eq!(x.dot(y), 0.0);
        assert_eq!(x.cross(y), Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn reflect_bounces_off_floor() {
        let v = Vec3::new(1.0, -1.0, 0.0);
        let n = Vec3::new(0.0, 1.0, 0.0);
        assert_eq!(v.reflect(n), Vec3::new(1.0, 1.0, 0.0));
    }

    #[test]
    fn refract_straight_through_when_ratio_is_one() {
        let v = Vec3::new(1.0, -1.0, 0.0).unit();
        let n = Vec3::new(0.0, 1.0, 0.0);
        let r = v.refract(n, 1.0);
        assert!((r - v).length() < 1e-12);
    }

    #[test]
    fn refract_bends_toward_normal_entering_glass() {
        let v = Vec3::new(1.0, -1.0, 0.0).unit();
        let n = Vec3::new(0.0, 1.0, 0.0);
        let r = v.refract(n, 1.0 / 1.5);
        // Snell: sin(out) = sin(45°) / 1.5
        let expected_sin = (std::f64::consts::FRAC_PI_4).sin() / 1.5;
        assert!((r.x - expected_sin).abs() < 1e-12);
        assert!((r.length() - 1.0).abs() < 1e-12);
    }
}
