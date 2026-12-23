//! The light list, and sampling directions towards lights.

use super::*;

/// Build power-proportional selection CDF over all emissive spheres and triangles.
pub(super) fn build_lights(
    spheres: &[Sphere],
    tri_geoms: &[TriGeom],
    tri_attribs: &[TriAttrib],
) -> (Vec<AreaLight>, Vec<f64>, Vec<f64>) {
    let mut prob_by_sphere = vec![0.0; spheres.len()];
    let mut prob_by_tri = vec![0.0; tri_geoms.len()];
    let mut raw = Vec::new();
    let mut total_power = 0.0;

    for (idx, s) in spheres.iter().enumerate() {
        if let Material::Emissive { color } = s.material {
            let luma = (0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z).max(0.0);
            let power = 4.0 * PI * PI * s.radius * s.radius * luma;
            if power > 0.0 {
                total_power += power;
                raw.push((idx as u32, power));
            }
        }
    }
    for (idx, (g, a)) in tri_geoms.iter().zip(tri_attribs.iter()).enumerate() {
        if let Material::Emissive { color } = a.material {
            let luma = (0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z).max(0.0);
            let (area, _) = g.area_and_normal();
            let power = PI * area * luma;
            if power > 0.0 {
                total_power += power;
                raw.push(((idx as u32) | PRIM_TRI_BIT, power));
            }
        }
    }

    if total_power <= 0.0 {
        return (Vec::new(), prob_by_sphere, prob_by_tri);
    }
    let mut lights = Vec::with_capacity(raw.len());
    let mut acc = 0.0;
    for (prim_ref, power) in raw {
        let p = power / total_power;
        acc += p;
        if (prim_ref & PRIM_TRI_BIT) == 0 {
            prob_by_sphere[prim_ref as usize] = p;
        } else {
            prob_by_tri[(prim_ref & !PRIM_TRI_BIT) as usize] = p;
        }
        lights.push(AreaLight {
            prim_ref,
            select_prob: p,
            cdf: acc,
        });
    }
    if let Some(last) = lights.last_mut() {
        last.cdf = 1.0;
    }
    (lights, prob_by_sphere, prob_by_tri)
}

/// Uniformly sample a point on triangle `tri` and convert area PDF to solid-angle PDF.
pub fn sample_tri_light(origin: Point, tri: &TriGeom, rng: &mut Rng) -> Option<(Vec3, f64)> {
    let (area, ng) = tri.area_and_normal();
    if area <= 0.0 {
        return None;
    }
    let r1 = rng.next_f64();
    let r2 = rng.next_f64();
    let su = r1.sqrt();
    let b0 = 1.0 - su;
    let b1 = r2 * su;
    let b2 = 1.0 - b0 - b1;
    let lp = tri.p0 * b0 + tri.p1 * b1 + tri.p2 * b2;

    let to_light = lp - origin;
    let dist_sq = to_light.dot(to_light);
    if dist_sq <= 1e-12 {
        return None;
    }
    let dir = to_light / dist_sq.sqrt();
    let cos_light = dir.dot(ng).abs();
    if cos_light <= 1e-8 {
        return None;
    }
    let pdf = dist_sq / (area * cos_light);
    Some((dir, pdf))
}

#[inline]
pub fn tri_light_pdf_on_hit(origin: Point, hit_point: Point, ng_light: Vec3, area: f64) -> f64 {
    if area <= 0.0 {
        return 0.0;
    }
    let d = hit_point - origin;
    let dist_sq = d.dot(d);
    if dist_sq <= 1e-12 {
        return 0.0;
    }
    let dir = d / dist_sq.sqrt();
    let cos_light = dir.dot(ng_light).abs();
    if cos_light <= 1e-8 {
        return 0.0;
    }
    dist_sq / (area * cos_light)
}

/// Sample a direction uniformly inside the cone subtended by sphere `(center, radius)` from `origin`.
pub fn sample_sphere_cone(
    origin: Point,
    center: Point,
    radius: f64,
    rng: &mut Rng,
) -> Option<(Vec3, f64)> {
    let to_center = center - origin;
    let dist_sq = to_center.dot(to_center);
    let r2 = radius * radius;
    if dist_sq <= r2 {
        return None;
    }
    let dist = dist_sq.sqrt();
    let sin_theta_max_sq = (r2 / dist_sq).min(1.0);
    let cos_theta_max = (1.0 - sin_theta_max_sq).max(0.0).sqrt();
    let one_minus_cos = sin_theta_max_sq / (1.0 + cos_theta_max);
    if one_minus_cos <= 0.0 {
        return None;
    }

    let u1 = rng.next_f64();
    let u2 = rng.next_f64();
    let cos_theta = 1.0 - u1 * one_minus_cos;
    let sin_theta = (u1 * one_minus_cos * (2.0 - u1 * one_minus_cos))
        .max(0.0)
        .sqrt();
    let phi = TAU * u2;

    let w = to_center / dist;
    let frame = Bsdf::new(
        Material::Lambertian {
            albedo: Color::default(),
        },
        w,
        true,
    );
    let dir = (frame.tangent * (phi.cos() * sin_theta)
        + frame.bitangent * (phi.sin() * sin_theta)
        + w * cos_theta)
        .unit();
    let pdf = 1.0 / (TAU * one_minus_cos);
    Some((dir, pdf))
}

#[allow(dead_code)]
pub fn sphere_cone_pdf(origin: Point, center: Point, radius: f64, dir: Vec3) -> f64 {
    let to_center = center - origin;
    let dist_sq = to_center.dot(to_center);
    let r2 = radius * radius;
    if dist_sq <= r2 {
        return 0.0;
    }
    let dist = dist_sq.sqrt();
    let sin_theta_max_sq = (r2 / dist_sq).min(1.0);
    let cos_theta_max = (1.0 - sin_theta_max_sq).max(0.0).sqrt();
    let w = to_center / dist;
    if dir.dot(w) < cos_theta_max - 1e-9 {
        return 0.0;
    }
    let one_minus_cos = sin_theta_max_sq / (1.0 + cos_theta_max);
    if one_minus_cos <= 0.0 {
        return 0.0;
    }
    1.0 / (TAU * one_minus_cos)
}

#[inline]
pub(super) fn sphere_cone_pdf_on_hit(origin: Point, center: Point, radius: f64) -> f64 {
    let to_center = center - origin;
    let dist_sq = to_center.dot(to_center);
    let r2 = radius * radius;
    if dist_sq <= r2 {
        return 0.0;
    }
    let sin_theta_max_sq = (r2 / dist_sq).min(1.0);
    let cos_theta_max = (1.0 - sin_theta_max_sq).max(0.0).sqrt();
    let one_minus_cos = sin_theta_max_sq / (1.0 + cos_theta_max);
    if one_minus_cos <= 0.0 {
        0.0
    } else {
        1.0 / (TAU * one_minus_cos)
    }
}
