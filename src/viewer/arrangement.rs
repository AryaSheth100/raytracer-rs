//! What a visitor changed about a scene, in a few bytes: moved and thrown things and edited
//! materials. Goes into shared links, so whatever comes back is checked, not trusted.

use crate::bsdf::Material;
use crate::rigid::{Pose, Rotation};
use crate::vec3::{Color, Point};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Arrangement {
    /// Index and new centre of balls that moved.
    pub balls: Vec<(usize, Point)>,
    /// Index and new pose of meshes that moved.
    pub props: Vec<(usize, Pose)>,
    /// Balls that were added: centre, radius, material.
    pub added: Vec<(Point, f64, Material)>,
    pub ball_materials: Vec<(usize, Material)>,
    /// By any triangle of the surface.
    pub mesh_materials: Vec<(usize, Material)>,
}

const VERSION: u8 = 1;

#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn count(&mut self, n: usize) {
        self.0.extend((n.min(u16::MAX as usize) as u16).to_le_bytes());
    }
    fn index(&mut self, i: usize) {
        self.0.extend((i as u32).to_le_bytes());
    }
    fn numbers(&mut self, values: &[f64]) {
        self.0.extend(values.iter().flat_map(|&v| (v as f32).to_le_bytes()));
    }
    fn point(&mut self, p: Point) {
        self.numbers(&[p.x, p.y, p.z]);
    }
    fn material(&mut self, m: Material) {
        match m {
            Material::Lambertian { albedo } => {
                self.0.push(0);
                self.point(albedo);
            }
            Material::Metal { albedo, roughness } => {
                self.0.push(1);
                self.point(albedo);
                self.numbers(&[roughness]);
            }
            Material::Dielectric { ior, roughness, dispersion, absorption } => {
                self.0.push(2);
                self.numbers(&[ior, roughness, dispersion as f64]);
                self.numbers(&absorption.map(|a| a as f64));
            }
            Material::Emissive { color } => {
                self.0.push(3);
                self.point(color);
            }
        }
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*head)
    }
    fn count(&mut self) -> Option<usize> {
        Some(u16::from_le_bytes(self.take()?) as usize)
    }
    fn index(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take()?) as usize)
    }
    /// A finite number of a sensible size.
    fn number(&mut self) -> Option<f64> {
        let v = f32::from_le_bytes(self.take()?);
        (v.is_finite() && v.abs() < 1e7).then_some(v as f64)
    }
    fn within(&mut self, lo: f64, hi: f64) -> Option<f64> {
        self.number().map(|v| v.clamp(lo, hi))
    }
    fn point(&mut self) -> Option<Point> {
        Some(Point::new(self.number()?, self.number()?, self.number()?))
    }
    fn color(&mut self, max: f64) -> Option<Color> {
        Some(Color::new(self.within(0.0, max)?, self.within(0.0, max)?, self.within(0.0, max)?))
    }
    fn material(&mut self) -> Option<Material> {
        Some(match self.take::<1>()?[0] {
            0 => Material::Lambertian { albedo: self.color(1.0)? },
            1 => Material::Metal { albedo: self.color(1.0)?, roughness: self.within(0.0, 1.0)? },
            2 => {
                let (ior, roughness) = (self.within(1.0, 4.0)?, self.within(0.0, 1.0)?);
                let dispersion = self.within(0.0, 1.0)? as f32;
                let mut absorption = [0.0f32; 3];
                for a in &mut absorption {
                    *a = self.within(0.0, 1e6)? as f32;
                }
                Material::Dielectric { ior, roughness, dispersion, absorption }
            }
            3 => Material::Emissive { color: self.color(1e4)? },
            _ => return None,
        })
    }
    fn list<T>(&mut self, mut item: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        (0..self.count()?).map(|_| item(self)).collect()
    }
}

impl Arrangement {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer(vec![VERSION]);
        w.count(self.balls.len());
        for (i, p) in &self.balls {
            w.index(*i);
            w.point(*p);
        }
        w.count(self.props.len());
        for (i, pose) in &self.props {
            w.index(*i);
            w.point(pose.pos);
            w.numbers(&pose.rot.to_array());
        }
        w.count(self.added.len());
        for (p, radius, m) in &self.added {
            w.point(*p);
            w.numbers(&[*radius]);
            w.material(*m);
        }
        for list in [&self.ball_materials, &self.mesh_materials] {
            w.count(list.len());
            for (i, m) in list {
                w.index(*i);
                w.material(*m);
            }
        }
        w.0
    }

    /// `None` if the bytes are not a complete arrangement.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader(bytes);
        if r.take::<1>()?[0] != VERSION {
            return None;
        }
        let out = Self {
            balls: r.list(|r| Some((r.index()?, r.point()?)))?,
            props: r.list(|r| {
                let (i, pos) = (r.index()?, r.point()?);
                let rot = Rotation::from_array([r.number()?, r.number()?, r.number()?, r.number()?])?;
                Some((i, Pose { pos, rot }))
            })?,
            added: r.list(|r| Some((r.point()?, r.within(1e-6, 1e3)?, r.material()?)))?,
            ball_materials: r.list(|r| Some((r.index()?, r.material()?)))?,
            mesh_materials: r.list(|r| Some((r.index()?, r.material()?)))?,
        };
        r.0.is_empty().then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Arrangement {
        let c = Color::new(0.5, 0.25, 0.125);
        Arrangement {
            balls: vec![(3, Point::new(1.0, 2.0, -3.5))],
            props: vec![(1, Pose { pos: Point::new(0.5, 0.25, 4.0), rot: Rotation::IDENTITY })],
            added: vec![(Point::new(0.0, 1.0, 0.0), 0.25, Material::Metal { albedo: c, roughness: 0.5 })],
            ball_materials: vec![
                (0, Material::Emissive { color: c * 8.0 }),
                (7, Material::Dielectric { ior: 1.5, roughness: 0.0, dispersion: 0.0, absorption: [0.0, 1.0, 2.0] }),
            ],
            mesh_materials: vec![(12, Material::Lambertian { albedo: c })],
        }
    }

    #[test]
    fn survives_the_trip() {
        assert_eq!(Arrangement::from_bytes(&sample().to_bytes()), Some(sample()));
        assert!(Arrangement::from_bytes(&Arrangement::default().to_bytes()).unwrap().is_empty());
    }

    #[test]
    fn damaged_links_are_refused() {
        let good = sample().to_bytes();
        for n in 0..good.len() {
            assert_eq!(Arrangement::from_bytes(&good[..n]), None, "cut to {n} bytes");
        }
        assert_eq!(Arrangement::from_bytes(&[&good[..], &[0]].concat()), None, "extra bytes");
        let mut nan = good.clone();
        nan[7..11].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(Arrangement::from_bytes(&nan), None);
        // Nothing random may panic.
        let mut rng = crate::rng::Rng::new(1);
        for _ in 0..20_000 {
            let mut b = good.clone();
            let i = 1 + (rng.next_f64() * (b.len() - 1) as f64) as usize;
            b[i] = (rng.next_f64() * 256.0) as u8;
            let _ = Arrangement::from_bytes(&b);
        }
    }
}
