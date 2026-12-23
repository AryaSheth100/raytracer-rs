//! Generated meshes with matching collision spheres, for `Scene::with_prop`.

use crate::bsdf::Material;
use crate::props::PropMesh;
use crate::scene::{TriAttrib, TriGeom};
use crate::vec3::Vec3;
use std::f64::consts::{PI, TAU};

/// Mass of a volume, in units where a ball of radius r has mass r³.
fn mass(volume: f64) -> f64 {
    volume / (4.0 / 3.0 * PI)
}

/// Triangulate a grid of `(position, normal)`; `normal` points out of the solid.
fn grid(nu: usize, nv: usize, material: Material, at: impl Fn(usize, usize) -> (Vec3, Vec3), out: &mut PropMesh) {
    for i in 0..nu {
        for j in 0..nv {
            let q = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
                let g = TriGeom { p0: q[a].0, p1: q[b].0, p2: q[c].0 };
                let cross = (g.p1 - g.p0).cross(g.p2 - g.p0);
                if cross.dot(cross) < 1e-24 {
                    continue;
                }
                // Counter-clockwise seen from outside: glass needs to know which side is which.
                let (g, k) = if cross.dot(q[a].1 + q[b].1 + q[c].1) > 0.0 {
                    (g, [a, b, c])
                } else {
                    (TriGeom { p0: g.p0, p1: g.p2, p2: g.p1 }, [a, c, b])
                };
                out.geoms.push(g);
                out.attribs.push(TriAttrib { n0: q[k[0]].1, n1: q[k[1]].1, n2: q[k[2]].1, ..TriAttrib::flat(material) });
            }
        }
    }
}

/// A round tube along a closed curve (`curve` has period 1).
fn tube(curve: impl Fn(f64) -> Vec3, radius: f64, steps: usize, sides: usize, parts: usize, material: Material) -> PropMesh {
    let mut out = PropMesh { geoms: Vec::new(), attribs: Vec::new(), parts: Vec::new(), mass: 0.0 };
    let tangent = |t: f64| (curve(t + 1e-4) - curve(t - 1e-4)).unit();
    // Carry the cross-section along without twisting, then spread the twist left at the end.
    let mut frames = vec![tangent(0.0).cross(Vec3::new(0.31, 0.87, 0.38)).unit()];
    for i in 1..=steps {
        let t = tangent(i as f64 / steps as f64);
        let prev = frames[i - 1];
        frames.push((prev - t * prev.dot(t)).unit());
    }
    let (first, last) = (frames[0], frames[steps]);
    let twist = last.cross(first).dot(tangent(0.0)).atan2(last.dot(first));
    let at = |i: usize, j: usize| {
        let t = i as f64 / steps as f64;
        let (u, dir) = (frames[i], tangent(t));
        let angle = j as f64 / sides as f64 * TAU + twist * t;
        let n = u * angle.cos() + dir.cross(u) * angle.sin();
        (curve(t) + n * radius, n)
    };
    grid(steps, sides, material, at, &mut out);
    let length: f64 = (0..steps).map(|i| (curve((i + 1) as f64 / steps as f64) - curve(i as f64 / steps as f64)).length()).sum();
    out.mass = mass(length * PI * radius * radius);
    out.parts = (0..parts).map(|i| (curve(i as f64 / parts as f64), radius)).collect();
    out
}

/// Ring in the xz plane.
pub fn torus(ring_radius: f64, tube_radius: f64, material: Material) -> PropMesh {
    let curve = |t: f64| Vec3::new((t * TAU).cos() * ring_radius, 0.0, (t * TAU).sin() * ring_radius);
    let parts = (TAU * ring_radius / tube_radius).ceil().clamp(12.0, 40.0) as usize;
    tube(curve, tube_radius, 72, 24, parts, material)
}

/// Trefoil knot, about `size` in radius.
pub fn torus_knot(size: f64, tube_radius: f64, material: Material) -> PropMesh {
    let curve = move |t: f64| {
        let a = t * TAU;
        let r = 2.0 + (3.0 * a).cos();
        Vec3::new(r * (2.0 * a).cos(), (3.0 * a).sin(), r * (2.0 * a).sin()) * (size / 3.0)
    };
    tube(curve, tube_radius, 180, 16, 44, material)
}

/// Cube of the given half size with rounded edges.
pub fn rounded_cube(half: f64, round: f64, material: Material) -> PropMesh {
    let mut out = PropMesh { geoms: Vec::new(), attribs: Vec::new(), parts: Vec::new(), mass: 0.0 };
    const ARC: usize = 6;
    // Grid lines: dense over the rounded edges, one step across the flat part. `tan` places
    // them at equal angles.
    let lines: Vec<f64> = (0..=ARC)
        .map(|i| -half + round * (1.0 - (PI / 4.0 * (1.0 - i as f64 / ARC as f64)).tan()))
        .chain((0..=ARC).map(|i| half - round * (1.0 - (PI / 4.0 * i as f64 / ARC as f64).tan())))
        .collect();
    let inner = half - round;
    for face in 0..6 {
        let side = if face % 2 == 0 { half } else { -half };
        let at = |i: usize, j: usize| {
            let (u, v) = (lines[i], lines[j]);
            let p = match face / 2 {
                0 => Vec3::new(side, u, v),
                1 => Vec3::new(u, side, v),
                _ => Vec3::new(u, v, side),
            };
            let core = Vec3::new(p.x.clamp(-inner, inner), p.y.clamp(-inner, inner), p.z.clamp(-inner, inner));
            let n = (p - core).unit();
            (core + n * round, n)
        };
        grid(lines.len() - 1, lines.len() - 1, material, at, &mut out);
    }
    // Corner spheres match the rounding exactly; the others keep things from entering a face.
    let k = ((half / round).ceil() as i32).clamp(2, 4);
    let at = |i: i32| inner * (2 * i - (k - 1)) as f64 / (k - 1) as f64;
    for i in 0..k * k * k {
        let c = [i % k, i / k % k, i / (k * k)];
        if c.iter().any(|&x| x == 0 || x == k - 1) {
            out.parts.push((Vec3::new(at(c[0]), at(c[1]), at(c[2])), round));
        }
    }
    out.mass = mass((2.0 * half).powi(3));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Volume enclosed by a closed, outward-facing mesh.
    fn volume(m: &PropMesh) -> f64 {
        m.geoms.iter().map(|g| g.p0.dot(g.p1.cross(g.p2)) / 6.0).sum()
    }

    #[test]
    fn meshes_are_closed_and_face_outwards() {
        let mat = Material::Lambertian { albedo: Vec3::new(0.5, 0.5, 0.5) };
        for (name, m) in [("torus", torus(1.0, 0.3, mat)), ("knot", torus_knot(1.0, 0.18, mat)), ("cube", rounded_cube(0.5, 0.1, mat))] {
            // The volume of a closed mesh doesn't depend on where the origin is.
            let v = volume(&m);
            let moved: f64 = m.geoms.iter().map(|g| {
                let o = Vec3::new(3.0, -2.0, 5.0);
                (g.p0 + o).dot((g.p1 + o).cross(g.p2 + o)) / 6.0
            }).sum();
            assert!(v > 0.0 && (v - moved).abs() < 1e-6 * v.max(1.0), "{name}: {v} {moved}");
            let expected = m.mass * 4.0 / 3.0 * PI;
            assert!((v / expected - 1.0).abs() < 0.06, "{name}: {v} vs {expected}");
            for (g, a) in m.geoms.iter().zip(&m.attribs) {
                assert!((g.p1 - g.p0).cross(g.p2 - g.p0).unit().dot(a.n0) > 0.5, "{name}");
            }
            // Collision spheres neither stick out nor leave the surface far away.
            for g in m.geoms.iter().step_by(7) {
                let gap = m.parts.iter().map(|(p, r)| (g.p0 - *p).length() - r).fold(f64::MAX, f64::min);
                assert!((-1e-3..0.12).contains(&gap), "{name}: {gap}");
            }
        }
    }
}
