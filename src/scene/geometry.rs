//! Rays, triangles, spheres and hits, and the fog medium.

use super::*;

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Point,
    pub dir: Vec3,
}

impl Ray {
    pub fn at(&self, t: f64) -> Point {
        self.origin + self.dir * t
    }
}

/// Precomputed ray data for Woop, Benthin, Wald (2013) watertight ray/triangle intersection.
#[derive(Clone, Copy, Debug)]
pub struct WoopRay {
    pub origin: Point,
    pub kx: usize,
    pub ky: usize,
    pub kz: usize,
    pub sx: f64,
    pub sy: f64,
    pub sz: f64,
}

impl WoopRay {
    #[inline]
    pub fn new(ray: &Ray) -> Self {
        let ax = ray.dir.x.abs();
        let ay = ray.dir.y.abs();
        let az = ray.dir.z.abs();
        let kz = if ax > ay && ax > az {
            0
        } else if ay > az {
            1
        } else {
            2
        };
        let mut kx = kz + 1;
        if kx == 3 {
            kx = 0;
        }
        let mut ky = kx + 1;
        if ky == 3 {
            ky = 0;
        }
        let dz = ray.dir.get(kz);
        if dz < 0.0 {
            std::mem::swap(&mut kx, &mut ky);
        }
        let sz = 1.0 / dz;
        let sx = ray.dir.get(kx) * sz;
        let sy = ray.dir.get(ky) * sz;
        Self {
            origin: ray.origin,
            kx,
            ky,
            kz,
            sx,
            sy,
            sz,
        }
    }
}

/// Hot geometry data for a triangle (kept separate from shading attributes for BVH cache locality).
#[derive(Clone, Copy, Debug)]
pub struct TriGeom {
    pub p0: Point,
    pub p1: Point,
    pub p2: Point,
}

impl TriGeom {
    /// Watertight ray/triangle intersection (Woop, Benthin, Wald 2013).
    /// Returns `(t, b0, b1)` where hit point = `b0*p0 + b1*p1 + (1-b0-b1)*p2`.
    #[inline]
    pub fn hit_woop(&self, wr: &WoopRay, t_min: f64, t_max: f64) -> Option<(f64, f64, f64)> {
        let a = self.p0 - wr.origin;
        let b = self.p1 - wr.origin;
        let c = self.p2 - wr.origin;

        let ax = a.get(wr.kx) - wr.sx * a.get(wr.kz);
        let ay = a.get(wr.ky) - wr.sy * a.get(wr.kz);
        let bx = b.get(wr.kx) - wr.sx * b.get(wr.kz);
        let by = b.get(wr.ky) - wr.sy * b.get(wr.kz);
        let cx = c.get(wr.kx) - wr.sx * c.get(wr.kz);
        let cy = c.get(wr.ky) - wr.sy * c.get(wr.kz);

        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;

        if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
            return None;
        }

        let det = u + v + w;
        if det == 0.0 {
            return None;
        }

        let az = wr.sz * a.get(wr.kz);
        let bz = wr.sz * b.get(wr.kz);
        let cz = wr.sz * c.get(wr.kz);
        let t_scaled = u * az + v * bz + w * cz;

        if det > 0.0 {
            if t_scaled <= t_min * det || t_scaled >= t_max * det {
                return None;
            }
        } else if t_scaled >= t_min * det || t_scaled <= t_max * det {
            return None;
        }

        let inv_det = 1.0 / det;
        Some((t_scaled * inv_det, u * inv_det, v * inv_det))
    }

    /// Any-hit watertight ray/triangle test in `(t_min, t_max)` without division.
    #[inline]
    pub fn hit_woop_any(&self, wr: &WoopRay, t_min: f64, t_max: f64) -> bool {
        let a = self.p0 - wr.origin;
        let b = self.p1 - wr.origin;
        let c = self.p2 - wr.origin;

        let ax = a.get(wr.kx) - wr.sx * a.get(wr.kz);
        let ay = a.get(wr.ky) - wr.sy * a.get(wr.kz);
        let bx = b.get(wr.kx) - wr.sx * b.get(wr.kz);
        let by = b.get(wr.ky) - wr.sy * b.get(wr.kz);
        let cx = c.get(wr.kx) - wr.sx * c.get(wr.kz);
        let cy = c.get(wr.ky) - wr.sy * c.get(wr.kz);

        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;

        if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
            return false;
        }

        let det = u + v + w;
        if det == 0.0 {
            return false;
        }

        let az = wr.sz * a.get(wr.kz);
        let bz = wr.sz * b.get(wr.kz);
        let cz = wr.sz * c.get(wr.kz);
        let t_scaled = u * az + v * bz + w * cz;

        if det > 0.0 {
            t_scaled > t_min * det && t_scaled < t_max * det
        } else {
            t_scaled < t_min * det && t_scaled > t_max * det
        }
    }

    #[inline]
    pub fn area_and_normal(&self) -> (f64, Vec3) {
        let cross = (self.p1 - self.p0).cross(self.p2 - self.p0);
        let len = cross.length();
        if len > 1e-24 {
            (0.5 * len, cross / len)
        } else {
            (0.0, Vec3::new(0.0, 1.0, 0.0))
        }
    }
}

/// Cold shading attributes for a triangle (fetched only for the closest winning hit).
#[derive(Clone, Copy, Debug)]
pub struct TriAttrib {
    pub n0: Vec3,
    pub n1: Vec3,
    pub n2: Vec3,
    pub uv0: [f64; 2],
    pub uv1: [f64; 2],
    pub uv2: [f64; 2],
    pub material: Material,
    pub tex_id: u32,
    pub has_alpha: bool,
}

impl TriAttrib {
    pub fn flat(material: Material) -> Self {
        Self {
            n0: Vec3::default(),
            n1: Vec3::default(),
            n2: Vec3::default(),
            uv0: [0.0, 0.0],
            uv1: [0.0, 0.0],
            uv2: [0.0, 0.0],
            material,
            tex_id: NO_TEX,
            has_alpha: false,
        }
    }

    /// Returns `true` if the hit passes the alpha cutout test (`alpha >= 0.5`).
    #[inline]
    pub fn alpha_pass(&self, b0: f64, b1: f64, textures: &[Texture]) -> bool {
        if !self.has_alpha || self.tex_id == NO_TEX {
            return true;
        }
        let b2 = 1.0 - b0 - b1;
        let u = self.uv0[0] * b0 + self.uv1[0] * b1 + self.uv2[0] * b2;
        let v = self.uv0[1] * b0 + self.uv1[1] * b1 + self.uv2[1] * b2;
        textures[self.tex_id as usize].sample_alpha_bilinear(u, v) >= 0.5
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn make_hit(
        &self,
        geom: &TriGeom,
        ray: &Ray,
        t: f64,
        b0: f64,
        b1: f64,
        tri_idx: usize,
        textures: &[Texture],
    ) -> Hit {
        let b2 = 1.0 - b0 - b1;
        let point = geom.p0 * b0 + geom.p1 * b1 + geom.p2 * b2;
        let ng_raw = (geom.p1 - geom.p0).cross(geom.p2 - geom.p0);
        let ng_len2 = ng_raw.dot(ng_raw);
        let ng_unit = if ng_len2 > 1e-30 {
            ng_raw / ng_len2.sqrt()
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let front_face = ray.dir.dot(ng_unit) < 0.0;
        let ng = if front_face { ng_unit } else { -ng_unit };

        let n_interp = self.n0 * b0 + self.n1 * b1 + self.n2 * b2;
        let n_len2 = n_interp.dot(n_interp);
        let mut ns = if n_len2 > 1e-24 {
            n_interp / n_len2.sqrt()
        } else {
            ng
        };
        if ns.dot(ng) < 0.0 {
            ns = -ns;
        }
        let ns = shading_normal_guard(ns, ng, ray);

        let mut mat = self.material;
        if self.tex_id != NO_TEX {
            let u = self.uv0[0] * b0 + self.uv1[0] * b1 + self.uv2[0] * b2;
            let v = self.uv0[1] * b0 + self.uv1[1] * b1 + self.uv2[1] * b2;
            let tc = textures[self.tex_id as usize].sample_bilinear(u, v);
            mat = match mat {
                Material::Lambertian { albedo } => Material::Lambertian {
                    albedo: albedo.hadamard(tc),
                },
                Material::Metal { albedo, roughness } => Material::Metal {
                    albedo: albedo.hadamard(tc),
                    roughness,
                },
                other => other,
            };
        }

        Hit {
            t,
            point,
            normal: ns,
            ng,
            front_face,
            material: mat,
            prim_ref: (tri_idx as u32) | PRIM_TRI_BIT,
        }
    }
}

/// Homogeneous participating medium (fog) confined to an axis-aligned box.
/// Extinction `sigma_t` (per world unit) is grey; `albedo` = sigma_s / sigma_t per channel;
/// `g` is the Henyey-Greenstein anisotropy (0 isotropic, > 0 forward scattering).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fog {
    pub sigma_t: f64,
    pub albedo: Color,
    pub g: f64,
    pub min: Point,
    pub max: Point,
}

impl Fog {
    /// Overlap `[a, b]` of the ray segment `[t0, t1]` with the fog box (slab test), if any.
    pub fn overlap(&self, o: Point, d: Vec3, t0: f64, t1: f64) -> Option<(f64, f64)> {
        let (mut a, mut b) = (t0, t1);
        for (oi, di, lo, hi) in [
            (o.x, d.x, self.min.x, self.max.x),
            (o.y, d.y, self.min.y, self.max.y),
            (o.z, d.z, self.min.z, self.max.z),
        ] {
            if di.abs() < 1e-300 {
                if oi < lo || oi > hi {
                    return None;
                }
                continue;
            }
            let (mut ta, mut tb) = ((lo - oi) / di, (hi - oi) / di);
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            a = a.max(ta);
            b = b.min(tb);
        }
        (a < b).then_some((a, b))
    }

    /// Transmittance along `[t0, t1]` of the ray.
    pub fn transmittance(&self, o: Point, d: Vec3, t0: f64, t1: f64) -> f64 {
        self.overlap(o, d, t0, t1)
            .map_or(1.0, |(a, b)| (-self.sigma_t * (b - a)).exp())
    }
}

/// Placeholder wavelengths for the RGB instantiation of `trace_inner` (never read).
pub(super) static RGB_WAVELENGTHS: std::sync::LazyLock<crate::spectral::Wavelengths> =
    std::sync::LazyLock::new(|| crate::spectral::Wavelengths::sample(0.5));

/// Henyey-Greenstein phase function for the angle between the propagation directions
/// (`cos_theta = dot(incoming propagation dir, outgoing dir)`).
#[inline]
pub fn hg_phase(cos_theta: f64, g: f64) -> f64 {
    let denom = 1.0 + g * g - 2.0 * g * cos_theta;
    (1.0 - g * g) / (4.0 * std::f64::consts::PI * denom * denom.max(1e-300).sqrt())
}

/// Sample a direction from Henyey-Greenstein around `dir` (exact inverse CDF).
/// Returns `(wi, pdf)`; the phase/pdf weight is exactly 1.
pub fn hg_sample(dir: Vec3, g: f64, u1: f64, u2: f64) -> (Vec3, f64) {
    let cos_theta = if g.abs() < 1e-3 {
        1.0 - 2.0 * u1
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = 2.0 * std::f64::consts::PI * u2;
    let w = dir.unit();
    let a = if w.x.abs() > 0.9 { Vec3::new(0.0, 1.0, 0.0) } else { Vec3::new(1.0, 0.0, 0.0) };
    let t = w.cross(a).unit();
    let b = w.cross(t);
    let wi = (t * (phi.cos() * sin_theta) + b * (phi.sin() * sin_theta) + w * cos_theta).unit();
    (wi, hg_phase(cos_theta, g))
}

/// Prevent grazing-silhouette black faces where the shading normal tilts away from `wo`:
/// bend it toward the geometric normal `ng` (both already facing the incoming ray).
#[inline]
pub fn shading_normal_guard(ns: Vec3, ng: Vec3, ray: &Ray) -> Vec3 {
    let ray_len = ray.dir.length();
    let wo = if ray_len > 0.0 { -ray.dir / ray_len } else { ng };
    let dot_wo_ns = wo.dot(ns);
    if dot_wo_ns >= 1e-4 {
        return ns;
    }
    let dot_wo_ng = wo.dot(ng);
    if dot_wo_ng > 1e-4 {
        let alpha = ((1e-4 - dot_wo_ns) / (dot_wo_ng - dot_wo_ns)).clamp(0.0, 1.0);
        let blended = ns * (1.0 - alpha) + ng * alpha;
        let bl2 = blended.dot(blended);
        if bl2 > 1e-24 { blended / bl2.sqrt() } else { ng }
    } else {
        ng
    }
}

/// Height-map gradient scale: one-texel height differences are small (8-bit data), so they
/// are amplified before tilting the normal. `BumpMap::strength` multiplies this.
pub const BUMP_HEIGHT_SCALE: f64 = 4.0;

/// Perturb shading normal `ns` with a bump (height) or tangent-space normal map. The tangent
/// frame comes from the triangle's position and UV derivatives (no stored tangents); `ns` is
/// already oriented toward the incoming ray. Shared by the CPU path and mirrored in WGSL.
pub fn bump_shading_normal(
    ns: Vec3,
    geom: &TriGeom,
    attr: &TriAttrib,
    uv: [f64; 2],
    bump: &BumpMap,
    tex: &Texture,
) -> Vec3 {
    let dp1 = geom.p1 - geom.p0;
    let dp2 = geom.p2 - geom.p0;
    let (du1, dv1) = (attr.uv1[0] - attr.uv0[0], attr.uv1[1] - attr.uv0[1]);
    let (du2, dv2) = (attr.uv2[0] - attr.uv0[0], attr.uv2[1] - attr.uv0[1]);
    let det = du1 * dv2 - dv1 * du2;
    if det.abs() < 1e-20 {
        return ns;
    }
    let r = 1.0 / det;
    let t_raw = (dp1 * dv2 - dp2 * dv1) * r;
    let b_raw = (dp2 * du1 - dp1 * du2) * r;
    let t_orth = t_raw - ns * ns.dot(t_raw);
    let tl2 = t_orth.dot(t_orth);
    if tl2 < 1e-30 {
        return ns;
    }
    let t = t_orth / tl2.sqrt();
    let mut b = ns.cross(t);
    if b.dot(b_raw) < 0.0 {
        b = -b;
    }
    // Strength is stored in 1/16 steps on the GPU (7 bits); quantize identically here.
    let strength = (bump.strength * 16.0).round().clamp(0.0, 127.0) / 16.0;
    let n = match bump.kind {
        BumpKind::Normal => {
            let c = tex.sample_raw_bilinear(uv[0], uv[1]);
            let x = (c[0] * 2.0 - 1.0) * strength;
            let y = (c[1] * 2.0 - 1.0) * strength;
            let z = c[2] * 2.0 - 1.0;
            t * x + b * y + ns * z
        }
        BumpKind::Height => {
            let h = |u: f64, v: f64| {
                let c = tex.sample_raw_bilinear(u, v);
                0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            };
            let du = 1.0 / tex.width.max(1) as f64;
            let dv = 1.0 / tex.height.max(1) as f64;
            let h0 = h(uv[0], uv[1]);
            let k = strength * BUMP_HEIGHT_SCALE;
            ns - (t * (h(uv[0] + du, uv[1]) - h0) + b * (h(uv[0], uv[1] + dv) - h0)) * k
        }
    };
    let l2 = n.dot(n);
    if l2 > 1e-24 && l2.is_finite() { n / l2.sqrt() } else { ns }
}

/// Wächter & Binder (Ray Tracing Gems Ch. 6) scale-adaptive self-intersection offset.
#[inline]
pub fn offset_ray_origin(p: Point, n_out: Vec3) -> Point {
    const ORIGIN: f64 = 1.0 / 32.0;
    const FLOAT_SCALE: f64 = 1e-8;
    const INT_SCALE: f64 = 65536.0;
    #[inline]
    fn shift(x: f64, ni: f64) -> f64 {
        if x.abs() < ORIGIN {
            x + FLOAT_SCALE * ni
        } else {
            let bits = x.to_bits() as i64;
            let delta = (INT_SCALE * ni) as i64;
            let next = if x < 0.0 { bits - delta } else { bits + delta };
            f64::from_bits(next as u64)
        }
    }
    Point::new(
        shift(p.x, n_out.x),
        shift(p.y, n_out.y),
        shift(p.z, n_out.z),
    )
}

#[derive(Clone, Copy)]
pub struct Hit {
    #[allow(dead_code)]
    pub t: f64,
    pub point: Point,
    pub normal: Vec3, // shading normal (faces incoming ray)
    pub ng: Vec3,     // geometric normal (faces incoming ray)
    pub front_face: bool,
    pub material: Material,
    pub prim_ref: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Sphere {
    pub center: Point,
    pub radius: f64,
    pub material: Material,
}

impl Sphere {
    /// Solve |origin + t·dir − center|² = r² for the nearest t in (t_min, t_max).
    #[inline]
    pub fn hit_t(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<f64> {
        let oc = ray.origin - self.center;
        let a = ray.dir.dot(ray.dir);
        let half_b = oc.dot(ray.dir);
        let c = oc.dot(oc) - self.radius * self.radius;
        let disc = half_b * half_b - a * c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let mut t = (-half_b - sqrt_d) / a;
        if t <= t_min || t >= t_max {
            t = (-half_b + sqrt_d) / a;
            if t <= t_min || t >= t_max {
                return None;
            }
        }
        Some(t)
    }

    /// Construct full surface `Hit` data once the closest `t` is known.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn make_hit(&self, ray: &Ray, t: f64, sphere_idx: usize) -> Hit {
        let point = ray.at(t);
        let outward = (point - self.center) / self.radius;
        let front_face = ray.dir.dot(outward) < 0.0;
        let n = if front_face { outward } else { -outward };
        Hit {
            t,
            point,
            normal: n,
            ng: n,
            front_face,
            material: self.material,
            prim_ref: sphere_idx as u32,
        }
    }

    #[allow(dead_code)]
    pub fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        self.hit_t(ray, t_min, t_max)
            .map(|t| self.make_hit(ray, t, 0))
    }
}
