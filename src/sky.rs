//! Physically based sun and sky as an environment map: single scattering (Rayleigh + Mie)
//! through Earth's atmosphere, so noon is blue and sunsets are red without any hand-picked
//! colours. The sun is part of the map and is importance sampled like the rest of it.

use crate::hdr::EnvMap;
use crate::vec3::{Color, Vec3};
use std::f64::consts::PI;

pub const SKY_WIDTH: usize = 512;
pub const SKY_HEIGHT: usize = 256;
/// The smooth sky is computed at 1/8 resolution and interpolated; only the sun needs more.
const COARSE: usize = 8;

const GROUND: f64 = 6.360e6;
const TOP: f64 = 6.420e6;
const RAYLEIGH: [f64; 3] = [5.8e-6, 13.5e-6, 33.1e-6];
const MIE: f64 = 7.0e-6;
/// Ozone absorption per metre at its peak (a layer 10-40 km up). Without it the horizon
/// opposite a low sun turns olive green.
const OZONE: [f64; 3] = [0.650e-6, 1.881e-6, 0.085e-6];
const RAYLEIGH_HEIGHT: f64 = 7994.0;
const MIE_HEIGHT: f64 = 1200.0;
/// Radius of the sun's disc (a bit larger than the real 0.27 degrees so that it covers
/// whole texels; its total power is unchanged).
const SUN_RADIUS: f64 = 0.6 * PI / 180.0;

/// Direction towards the sun at `hour` (6 = sunrise in +x, 12 = highest, 18 = sunset).
pub fn sun_direction(hour: f64) -> Vec3 {
    let a = (hour - 6.0) / 12.0 * PI;
    Vec3::new(a.cos(), a.sin() * 0.9, a.sin() * 0.43 + 0.12).unit()
}

fn exit_distance(o: Vec3, d: Vec3, radius: f64) -> Option<f64> {
    let b = o.dot(d);
    let disc = b * b - (o.dot(o) - radius * radius);
    (disc >= 0.0).then(|| -b + disc.sqrt())
}

fn hits_ground(o: Vec3, d: Vec3) -> bool {
    let b = o.dot(d);
    b < 0.0 && b * b - (o.dot(o) - GROUND * GROUND) > 0.0
}

fn ozone_density(h: f64) -> f64 {
    (1.0 - (h - 25_000.0).abs() / 15_000.0).max(0.0)
}

/// Optical depth (Rayleigh, Mie, ozone) from `o` to the top of the atmosphere.
fn depth_to_space(o: Vec3, d: Vec3) -> (f64, f64, f64) {
    const STEPS: usize = 8;
    let len = exit_distance(o, d, TOP).unwrap_or(0.0);
    let ds = len / STEPS as f64;
    let (mut r, mut m, mut z) = (0.0, 0.0, 0.0);
    for i in 0..STEPS {
        let h = ((o + d * ((i as f64 + 0.5) * ds)).length() - GROUND).max(0.0);
        r += (-h / RAYLEIGH_HEIGHT).exp() * ds;
        m += (-h / MIE_HEIGHT).exp() * ds;
        z += ozone_density(h) * ds;
    }
    (r, m, z)
}

fn transmittance(r: f64, m: f64, z: f64) -> [f64; 3] {
    std::array::from_fn(|k| (-(RAYLEIGH[k] * r + 1.1 * MIE * m + OZONE[k] * z)).exp())
}

/// Sky radiance towards `dir` (sun irradiance 1 above the atmosphere).
fn sky_radiance(dir: Vec3, sun: Vec3) -> [f64; 3] {
    const STEPS: usize = 16;
    let o = Vec3::new(0.0, GROUND + 200.0, 0.0);
    let dir = Vec3::new(dir.x, dir.y.max(0.004), dir.z).unit();
    let ds = exit_distance(o, dir, TOP).unwrap_or(0.0) / STEPS as f64;
    let mu = dir.dot(sun);
    let phase_r = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
    let g: f64 = 0.76;
    let phase_m = 3.0 / (8.0 * PI) * ((1.0 - g * g) * (1.0 + mu * mu))
        / ((2.0 + g * g) * (1.0 + g * g - 2.0 * g * mu).powf(1.5));
    let (mut dr, mut dm, mut dz) = (0.0, 0.0, 0.0);
    let mut out = [0.0; 3];
    for i in 0..STEPS {
        let p = o + dir * ((i as f64 + 0.5) * ds);
        let h = (p.length() - GROUND).max(0.0);
        let (hr, hm) = ((-h / RAYLEIGH_HEIGHT).exp() * ds, (-h / MIE_HEIGHT).exp() * ds);
        dr += hr;
        dm += hm;
        dz += ozone_density(h) * ds;
        if hits_ground(p, sun) {
            continue; // this part of the air is in Earth's shadow
        }
        let (lr, lm, lz) = depth_to_space(p, sun);
        // Along the view ray, light scattered out is largely replaced by light scattered in
        // (multiple scattering), so only part of the Rayleigh loss counts. Without this, long
        // paths near the horizon lose all blue and turn yellow even at noon.
        let vr = 0.3 * dr;
        let t = transmittance(vr + lr, dm + lm, dz + lz);
        // Light scattered more than once, roughly: isotropic, from the air's own average sky.
        let up = transmittance(vr + 0.35 * lr, dm + 0.35 * lm, dz + 0.35 * lz);
        for k in 0..3 {
            out[k] += t[k] * (RAYLEIGH[k] * phase_r * hr + MIE * phase_m * hm)
                + 0.22 * up[k] * (RAYLEIGH[k] * hr + MIE * hm) / (4.0 * PI);
        }
    }
    out
}

/// Environment map for `hour`. Brightness is partly adapted, like an eye or camera would:
/// dusk is darker than noon, but not by the real factor of hundreds.
pub fn sun_sky(hour: f64) -> EnvMap {
    let sun = sun_direction(hour);
    let (w, h) = (SKY_WIDTH, SKY_HEIGHT);
    let (cw, ch) = (w / COARSE, h / COARSE);
    let direction = |u: f64, v: f64| EnvMap::uv_to_dir(u, v).0;

    let mut coarse = vec![[0.0f64; 3]; cw * (ch + 1)];
    for y in 0..=ch {
        for x in 0..cw {
            coarse[y * cw + x] = sky_radiance(direction(x as f64 / cw as f64, y as f64 / ch as f64), sun);
        }
    }

    let o = Vec3::new(0.0, GROUND + 200.0, 0.0);
    let sun_colour = if hits_ground(o, sun) {
        [0.0; 3]
    } else {
        let (r, m, z) = depth_to_space(o, sun);
        transmittance(r, m, z)
    };
    // Irradiance on the ground, to choose the exposure and the ground colour.
    let mut sky_irr = [0.0f64; 3];
    for y in 0..ch / 2 {
        let theta = (y as f64 + 0.5) / ch as f64 * PI;
        let weight = theta.sin() * theta.cos() * (PI / ch as f64) * (2.0 * PI / cw as f64);
        for x in 0..cw {
            for k in 0..3 {
                sky_irr[k] += coarse[y * cw + x][k] * weight;
            }
        }
    }
    let sun_up = sun.y.max(0.0);
    let irr: [f64; 3] = std::array::from_fn(|k| sky_irr[k] + sun_colour[k] * sun_up);
    let luma = 0.2126 * irr[0] + 0.7152 * irr[1] + 0.0722 * irr[2];
    let exposure = 3.4 * (luma / 0.8).max(1e-5).powf(-0.62);

    let mut covered = Vec::new();
    let mut solid = 0.0;
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        let v = (y as f64 + 0.5) / h as f64;
        let texel = (v * PI).sin() * (PI / h as f64) * (2.0 * PI / w as f64);
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64;
            let dir = direction(u, v);
            let c: [f64; 3] = if v > 0.5 {
                // Ground: a matte grey-brown plain lit by the sky and sun.
                // It fades into the horizon's haze with distance.
                let g = [0.30, 0.27, 0.23];
                let haze = (-(v - 0.5) * 38.0).exp();
                let fx = u * cw as f64;
                let row = &coarse[(ch / 2) * cw..][..cw];
                let (a, b, t) = (row[fx as usize % cw], row[(fx as usize + 1) % cw], fx.fract());
                std::array::from_fn(|k| irr[k] * g[k] / PI * (1.0 - haze) + (a[k] * (1.0 - t) + b[k] * t) * haze)
            } else {
                let (fx, fy) = (u * cw as f64, v * ch as f64);
                let (x0, y0) = (fx as usize, fy as usize);
                let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
                let at = |x: usize, y: usize| coarse[y.min(ch) * cw + x % cw];
                let (a, b, c, d) = (at(x0, y0), at(x0 + 1, y0), at(x0, y0 + 1), at(x0 + 1, y0 + 1));
                std::array::from_fn(|k| {
                    (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty
                })
            };
            if v <= 0.5 && dir.dot(sun) > SUN_RADIUS.cos() {
                covered.push(y * w + x);
                solid += texel;
            }
            pixels.push(Color::new(c[0], c[1], c[2]) * exposure);
        }
    }
    let sun_scale = if solid > 0.0 { exposure / solid } else { 0.0 };
    for i in covered {
        pixels[i] += Color::new(sun_colour[0], sun_colour[1], sun_colour[2]) * sun_scale;
    }
    EnvMap::from_pixels(w, h, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zenith(hour: f64) -> Color {
        sun_sky(hour).pixels[SKY_WIDTH / 2]
    }

    fn brightest(env: &EnvMap) -> Color {
        *env.pixels.iter().max_by(|a, b| a.x.total_cmp(&b.x)).unwrap()
    }

    #[test]
    fn noon_sky_is_blue_and_sunset_sun_is_red() {
        let z = zenith(12.0);
        assert!(z.z > 1.5 * z.x, "noon zenith {z:?}");
        let (noon, dusk) = (brightest(&sun_sky(12.0)), brightest(&sun_sky(17.7)));
        assert!(noon.z / noon.x > 0.6, "noon sun {noon:?}");
        assert!(dusk.z / dusk.x < 0.25, "sunset sun {dusk:?}");
    }

    #[test]
    fn brightness_is_finite_and_falls_towards_night() {
        let mean = |h: f64| {
            let e = sun_sky(h);
            assert!(e.pixels.iter().all(|c| c.x.is_finite() && c.x >= 0.0 && c.z.is_finite()));
            e.pixels.iter().map(|c| c.y).sum::<f64>() / e.pixels.len() as f64
        };
        let (noon, dusk, night) = (mean(12.0), mean(17.8), mean(19.0));
        assert!(noon > dusk && dusk > night, "{noon} {dusk} {night}");
    }

    #[test]
    fn sun_follows_the_clock() {
        assert!(sun_direction(6.0).y.abs() < 1e-9 && sun_direction(18.0).y.abs() < 1e-9);
        assert!(sun_direction(12.0).y > 0.85);
        assert!(sun_direction(8.0).x > 0.0 && sun_direction(16.0).x < 0.0);
    }
}
