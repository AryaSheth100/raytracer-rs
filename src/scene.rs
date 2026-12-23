use crate::bsdf::{power_heuristic, Bsdf};
use crate::bvh::{Bvh, Bvh4, NO_PRIM, PRIM_INDEX_MASK, PRIM_TRI_BIT};
use crate::denoise::{compute_spatial_variance_cpu, luminance, AovBuffers, DenoiseConfig};
use crate::hdr::EnvMap;
use crate::image::{BumpKind, BumpMap, Texture};
use crate::json::{parse_json, JsonValue};
use crate::parallel;
use crate::obj::{load_obj, parse_obj_with_assets, transform_triangles, ObjTriangle};
use crate::rng::Rng;
use crate::vec3::{Color, Point, Vec3};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::path::Path;
use std::sync::Arc;

pub use crate::bsdf::Material;

pub const NO_TEX: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelMode {
    Bvh4,
    Bvh2,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Integrator {
    Naive,
    Nee,
    Mis,
}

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
static RGB_WAVELENGTHS: std::sync::LazyLock<crate::spectral::Wavelengths> =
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

#[derive(Clone, Copy, Debug)]
pub struct AreaLight {
    pub prim_ref: u32,
    pub select_prob: f64,
    pub cdf: f64,
}

pub enum Accel {
    Bvh4(Bvh4),
    Bvh2(Bvh),
    None,
}

pub struct Scene {
    pub spheres: Vec<Sphere>,
    pub tri_geoms: Vec<TriGeom>,
    pub tri_attribs: Vec<TriAttrib>,
    pub textures: Vec<Texture>,
    pub texture_paths: Vec<String>,
    /// Optional bump/normal map per base texture (indexed like `textures`; may be empty).
    pub texture_bumps: Vec<Option<BumpMap>>,
    /// Optional homogeneous fog box (participating medium).
    pub fog: Option<Fog>,
    /// Hero-wavelength spectral transport (see `spectral`); needed for dispersive glass.
    pub spectral: bool,
    /// Spheres may move and change at runtime: they are kept out of the BVH (see
    /// `into_dynamic`).
    pub dynamic: bool,
    /// Movable meshes; their triangles come last.
    pub props: Vec<crate::props::Prop>,
    pub sky: bool,
    pub env: Option<Arc<EnvMap>>,
    pub env_intensity: f64,
    pub integrator: Integrator,
    pub lights: Vec<AreaLight>,
    pub(crate) light_prob_by_sphere: Vec<f64>,
    pub(crate) light_prob_by_tri: Vec<f64>,
    accel: Accel,
    /// `Bvh::topology` over `tri_geoms`, if the file came with one.
    mesh_topology: Option<Vec<u8>>,
    pub bvh_build_secs: f64,
}

pub struct ExportConfig<'a> {
    pub name: &'a str,
    pub width: usize,
    pub height: usize,
    pub samples: u32,
    pub depth: u32,
    pub env_path: Option<&'a str>,
}

impl Scene {
    #[allow(dead_code)]
    pub fn new(spheres: Vec<Sphere>, sky: bool) -> Scene {
        Self::with_accel(spheres, sky, AccelMode::Bvh4)
    }

    pub fn with_accel(spheres: Vec<Sphere>, sky: bool, mode: AccelMode) -> Scene {
        Self::with_prims(
            spheres,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            sky,
            mode,
        )
    }

    pub fn with_prims(
        spheres: Vec<Sphere>,
        tri_geoms: Vec<TriGeom>,
        tri_attribs: Vec<TriAttrib>,
        textures: Vec<Texture>,
        texture_paths: Vec<String>,
        sky: bool,
        mode: AccelMode,
    ) -> Scene {
        Self::with_sorted_prims(spheres, tri_geoms, tri_attribs, textures, texture_paths, sky, mode, None)
    }

    /// `with_prims`, but if the triangles are in the leaf order of a BVH built earlier, its
    /// `Bvh::topology` saves building it again.
    #[allow(clippy::too_many_arguments)]
    pub fn with_sorted_prims(
        spheres: Vec<Sphere>,
        mut tri_geoms: Vec<TriGeom>,
        mut tri_attribs: Vec<TriAttrib>,
        textures: Vec<Texture>,
        texture_paths: Vec<String>,
        sky: bool,
        mode: AccelMode,
        mut mesh_topology: Option<Vec<u8>>,
    ) -> Scene {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();
        let restored = match (&mesh_topology, mode) {
            (Some(t), AccelMode::Bvh2 | AccelMode::Bvh4) => Bvh::from_topology(&spheres, &tri_geoms, &tri_attribs, t),
            _ => None,
        };
        let is_restored = restored.is_some();
        let build = || restored.unwrap_or_else(|| Bvh::build_with_attribs(&spheres, &tri_geoms, &tri_attribs));
        let mut accel = match mode {
            AccelMode::Bvh4 => Accel::Bvh4(Bvh4::from_bvh2(build())),
            AccelMode::Bvh2 => Accel::Bvh2(build()),
            AccelMode::None => Accel::None,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let bvh_build_secs = t0.elapsed().as_secs_f64();
        #[cfg(target_arch = "wasm32")]
        let bvh_build_secs = 0.0;

        if tri_geoms.len() > 1 && !is_restored && !matches!(accel, Accel::None) {
            mesh_topology = None; // describes another order
            let order_opt = match &accel {
                Accel::Bvh4(b) => Some(b.order()),
                Accel::Bvh2(b) => Some(b.order()),
                Accel::None => None,
            };
            if let Some(order) = order_opt {
                let n_tris = tri_geoms.len();
                let mut old_to_new = vec![0u32; n_tris];
                let sorted: Vec<u32> =
                    order.iter().filter(|&r| r & PRIM_TRI_BIT != 0).map(|r| r & PRIM_INDEX_MASK).collect();
                debug_assert_eq!(sorted.len(), n_tris);
                for (new, &old) in sorted.iter().enumerate() {
                    old_to_new[old as usize] = new as u32;
                }
                tri_geoms = parallel::collect(n_tris, |i| tri_geoms[sorted[i] as usize]);
                tri_attribs = parallel::collect(n_tris, |i| tri_attribs[sorted[i] as usize]);
                match &mut accel {
                    Accel::Bvh4(b) => b.remap_tris(&old_to_new),
                    Accel::Bvh2(b) => b.remap_tris(&old_to_new),
                    Accel::None => {}
                }
            }
        }

        let (lights, light_prob_by_sphere, light_prob_by_tri) =
            build_lights(&spheres, &tri_geoms, &tri_attribs);
        Scene {
            spheres,
            tri_geoms,
            tri_attribs,
            textures,
            texture_paths,
            texture_bumps: Vec::new(),
            mesh_topology,
            fog: None,
            spectral: false,
            dynamic: false,
            props: Vec::new(),
            sky,
            env: None,
            env_intensity: 1.0,
            integrator: Integrator::Mis,
            lights,
            light_prob_by_sphere,
            light_prob_by_tri,
            accel,
            bvh_build_secs,
        }
    }

    /// The same scene with a BVH over everything, props included. They can't move any more then.
    pub fn rebuilt(self, accel: AccelMode) -> Scene {
        if matches!(accel, AccelMode::None) {
            return self;
        }
        let base = Scene::with_prims(
            self.spheres,
            self.tri_geoms,
            self.tri_attribs,
            self.textures,
            self.texture_paths,
            self.sky,
            accel,
        );
        Scene {
            texture_bumps: self.texture_bumps,
            fog: self.fog,
            spectral: self.spectral,
            env: self.env,
            env_intensity: self.env_intensity,
            integrator: self.integrator,
            ..base
        }
    }

    /// Make the spheres movable: the BVH2 is built over the triangles only and the spheres
    /// are handled separately, so moving them never touches the (possibly huge) mesh BVH.
    pub fn into_dynamic(mut self) -> Scene {
        // Building a BVH has reordered the triangles: props are then part of the static mesh.
        if !matches!(self.accel, Accel::None) {
            self.props.clear();
        }
        let n = self.static_tris();
        let (prop_geoms, prop_attribs) = (self.tri_geoms.split_off(n), self.tri_attribs.split_off(n));
        let mode = if self.tri_geoms.is_empty() { AccelMode::None } else { AccelMode::Bvh2 };
        let mut base = Scene::with_sorted_prims(
            Vec::new(),
            self.tri_geoms,
            self.tri_attribs,
            self.textures,
            self.texture_paths,
            self.sky,
            mode,
            self.mesh_topology,
        );
        base.tri_geoms.extend(prop_geoms);
        base.tri_attribs.extend(prop_attribs);
        let mut scene = Scene {
            props: self.props,
            spheres: self.spheres,
            texture_bumps: self.texture_bumps,
            fog: self.fog,
            spectral: self.spectral,
            dynamic: true,
            env: self.env,
            env_intensity: self.env_intensity,
            integrator: self.integrator,
            ..base
        };
        scene.rebuild_lights();
        scene
    }

    /// Recompute the light list after spheres or materials changed.
    pub fn rebuild_lights(&mut self) {
        (self.lights, self.light_prob_by_sphere, self.light_prob_by_tri) =
            build_lights(&self.spheres, &self.tri_geoms, &self.tri_attribs);
    }

    /// Add a homogeneous fog box. `bounds = None` uses `default_fog_bounds`.
    pub fn with_fog(mut self, sigma_t: f64, albedo: Color, g: f64, bounds: Option<(Point, Point)>) -> Scene {
        let (min, max) = bounds.unwrap_or_else(|| self.default_fog_bounds());
        self.fog = (sigma_t > 0.0).then_some(Fog { sigma_t, albedo, g: g.clamp(-0.95, 0.95), min, max });
        self
    }

    /// Fog specified by optical depth `tau` across the default fog box's diagonal (scale
    /// independent: tau = 1 means light crossing the whole box keeps e^-1 = 37%).
    pub fn with_fog_optical_depth(self, tau: f64, albedo: Color, g: f64) -> Scene {
        let (lo, hi) = self.default_fog_bounds();
        let diag = (hi - lo).length().max(1e-9);
        self.with_fog(tau / diag, albedo, g, Some((lo, hi)))
    }

    /// Fog from optical depth over given bounds (used by viewers that keep the bounds).
    pub fn fog_from_optical_depth(tau: f64, albedo: Color, g: f64, bounds: (Point, Point)) -> Option<Fog> {
        let diag = (bounds.1 - bounds.0).length().max(1e-9);
        (tau > 0.0).then_some(Fog { sigma_t: tau / diag, albedo, g: g.clamp(-0.95, 0.95), min: bounds.0, max: bounds.1 })
    }

    /// Default fog region: the bounds of all triangles plus spheres smaller than 100 units,
    /// so huge "ground" spheres and the distant sun sphere don't blow up the box (infinite
    /// fog would also block all sky light).
    pub fn default_fog_bounds(&self) -> (Point, Point) {
        let mut lo = Point::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut hi = Point::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut grow = |p: Point| {
            lo = Point::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Point::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        };
        match &self.accel {
            // A dynamic scene's BVH holds exactly the triangles.
            Accel::Bvh2(b) if self.dynamic && b.node_count() > 0 => {
                grow(b.nodes()[0].bounds().min);
                grow(b.nodes()[0].bounds().max);
            }
            _ => self.tri_geoms.iter().for_each(|g| [g.p0, g.p1, g.p2].into_iter().for_each(&mut grow)),
        }
        for s in self.spheres.iter().filter(|s| s.radius < 100.0) {
            let r = Vec3::new(s.radius, s.radius, s.radius);
            grow(s.center - r);
            grow(s.center + r);
        }
        if lo.x > hi.x {
            return (Point::new(-1.0, -1.0, -1.0), Point::new(1.0, 1.0, 1.0));
        }
        (lo, hi)
    }

    /// Attach bump/normal maps to base textures (indexed like `textures`).
    pub fn with_texture_bumps(mut self, bumps: Vec<Option<BumpMap>>) -> Scene {
        self.texture_bumps = bumps;
        self
    }

    /// Bump/normal map attached to a triangle's base texture, if any.
    pub fn bump_for_tri(&self, ti: usize) -> Option<&BumpMap> {
        let a = self.tri_attribs.get(ti)?;
        let tex = a.tex_id;
        // Dielectric records reuse the GPU bump word for dispersion; glass is never bumped.
        if tex == NO_TEX || matches!(a.material, Material::Dielectric { .. }) {
            return None;
        }
        self.texture_bumps.get(tex as usize)?.as_ref()
    }

    /// Re-derive a triangle hit's shading normal with its bump/normal map (CPU path).
    fn apply_bump(&self, mut hit: Hit, ray: &Ray) -> Hit {
        if hit.prim_ref == NO_PRIM || (hit.prim_ref & PRIM_TRI_BIT) == 0 {
            return hit;
        }
        let ti = (hit.prim_ref & !PRIM_TRI_BIT) as usize;
        let Some(bump) = self.bump_for_tri(ti) else {
            return hit;
        };
        let (g, a) = (&self.tri_geoms[ti], &self.tri_attribs[ti]);
        // Barycentrics of the hit point (same interpolation as make_hit).
        let (e1, e2, ep) = (g.p1 - g.p0, g.p2 - g.p0, hit.point - g.p0);
        let (d00, d01, d11) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
        let (d20, d21) = (ep.dot(e1), ep.dot(e2));
        let den = d00 * d11 - d01 * d01;
        if den.abs() < 1e-30 {
            return hit;
        }
        let b1 = (d11 * d20 - d01 * d21) / den;
        let b2 = (d00 * d21 - d01 * d20) / den;
        let b0 = 1.0 - b1 - b2;
        let n_interp = a.n0 * b0 + a.n1 * b1 + a.n2 * b2;
        let n_len2 = n_interp.dot(n_interp);
        let mut ns = if n_len2 > 1e-24 { n_interp / n_len2.sqrt() } else { hit.ng };
        if ns.dot(hit.ng) < 0.0 {
            ns = -ns;
        }
        let uv = [
            a.uv0[0] * b0 + a.uv1[0] * b1 + a.uv2[0] * b2,
            a.uv0[1] * b0 + a.uv1[1] * b1 + a.uv2[1] * b2,
        ];
        let ns = bump_shading_normal(ns, g, a, uv, bump, &self.textures[bump.tex]);
        hit.normal = shading_normal_guard(ns, hit.ng, ray);
        hit
    }

    pub fn with_env(mut self, env: Option<Arc<EnvMap>>, intensity: f64) -> Scene {
        self.env = env;
        self.env_intensity = intensity;
        self
    }

    pub fn with_integrator(mut self, integrator: Integrator) -> Scene {
        self.integrator = integrator;
        self
    }

    #[allow(dead_code)]
    pub fn without_bvh(mut self) -> Scene {
        self.accel = Accel::None;
        self
    }

    pub fn accel(&self) -> &Accel {
        &self.accel
    }

    #[allow(dead_code)]
    pub fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        self.hit_ignoring(ray, t_min, t_max, NO_PRIM)
    }

    #[inline]
    pub fn hit_ignoring(&self, ray: &Ray, t_min: f64, t_max: f64, ignore_prim: u32) -> Option<Hit> {
        let hit = self.hit_ignoring_raw(ray, t_min, t_max, ignore_prim);
        if self.texture_bumps.is_empty() {
            hit
        } else {
            hit.map(|h| self.apply_bump(h, ray))
        }
    }

    #[inline]
    fn hit_ignoring_raw(&self, ray: &Ray, t_min: f64, t_max: f64, ignore_prim: u32) -> Option<Hit> {
        if self.dynamic {
            return self.hit_dynamic(ray, t_min, t_max, ignore_prim);
        }
        self.hit_accel(ray, t_min, t_max, ignore_prim)
    }

    /// Dynamic scenes: triangles through the BVH, spheres (a few hundred at most) directly.
    fn hit_dynamic(&self, ray: &Ray, t_min: f64, t_max: f64, ignore_prim: u32) -> Option<Hit> {
        let mut best = if self.static_tris() == 0 { None } else { self.hit_accel(ray, t_min, t_max, ignore_prim) };
        if !self.props.is_empty() {
            best = self.hit_props(ray, t_min, best.as_ref().map_or(t_max, |h| h.t), ignore_prim).or(best);
        }
        let mut closest = best.as_ref().map_or(t_max, |h| h.t);
        let mut sphere = None;
        for (i, s) in self.spheres.iter().enumerate() {
            if i as u32 != ignore_prim {
                if let Some(t) = s.hit_t(ray, t_min, closest) {
                    closest = t;
                    sphere = Some(i);
                }
            }
        }
        if let Some(i) = sphere {
            best = Some(self.spheres[i].make_hit(ray, closest, i));
        }
        best
    }

    #[inline]
    fn hit_accel(&self, ray: &Ray, t_min: f64, t_max: f64, ignore_prim: u32) -> Option<Hit> {
        match &self.accel {
            Accel::Bvh4(b) => b.hit(
                &self.spheres,
                &self.tri_geoms,
                &self.tri_attribs,
                &self.textures,
                ray,
                t_min,
                t_max,
                ignore_prim,
            ),
            Accel::Bvh2(b) => b.hit(
                &self.spheres,
                &self.tri_geoms,
                &self.tri_attribs,
                &self.textures,
                ray,
                t_min,
                t_max,
                ignore_prim,
            ),
            Accel::None => self.hit_brute_force(ray, t_min, t_max, ignore_prim),
        }
    }

    #[inline]
    pub fn occluded(
        &self,
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore1: u32,
        ignore2: u32,
    ) -> bool {
        if self.dynamic
            && self.spheres.iter().enumerate().any(|(i, s)| {
                let i = i as u32;
                i != ignore1 && i != ignore2 && s.hit_t(ray, t_min, t_max).is_some()
            })
        {
            return true;
        }
        if self.dynamic {
            if self.props_occlude(ray, t_min, t_max, [ignore1, ignore2]) {
                return true;
            }
            if self.static_tris() == 0 {
                return false;
            }
        }
        match &self.accel {
            Accel::Bvh4(b) => b.occluded(
                &self.spheres,
                &self.tri_geoms,
                &self.tri_attribs,
                &self.textures,
                ray,
                t_min,
                t_max,
                ignore1,
                ignore2,
            ),
            Accel::Bvh2(b) => b.occluded(
                &self.spheres,
                &self.tri_geoms,
                &self.tri_attribs,
                &self.textures,
                ray,
                t_min,
                t_max,
                ignore1,
                ignore2,
            ),
            Accel::None => self.occluded_brute_force(ray, t_min, t_max, ignore1, ignore2),
        }
    }

    /// Any-hit brute-force check: O(n) worst case, early-exit on first hit.
    pub fn occluded_brute_force(
        &self,
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore1: u32,
        ignore2: u32,
    ) -> bool {
        for (idx, s) in self.spheres.iter().enumerate() {
            let pref = idx as u32;
            if pref == ignore1 || pref == ignore2 {
                continue;
            }
            if s.hit_t(ray, t_min, t_max).is_some() {
                return true;
            }
        }
        if !self.tri_geoms.is_empty() {
            let wr = WoopRay::new(ray);
            for (idx, tri) in self.tri_geoms.iter().enumerate() {
                let pref = (idx as u32) | PRIM_TRI_BIT;
                if pref == ignore1 || pref == ignore2 {
                    continue;
                }
                let attr = &self.tri_attribs[idx];
                if attr.has_alpha && attr.tex_id != NO_TEX {
                    if let Some((_, b0, b1)) = tri.hit_woop(&wr, t_min, t_max) {
                        if attr.alpha_pass(b0, b1, &self.textures) {
                            return true;
                        }
                    }
                } else if tri.hit_woop_any(&wr, t_min, t_max) {
                    return true;
                }
            }
        }
        false
    }

    /// Test every sphere and triangle: O(n) per ray.
    pub fn hit_brute_force(
        &self,
        ray: &Ray,
        t_min: f64,
        t_max: f64,
        ignore_prim: u32,
    ) -> Option<Hit> {
        let mut closest = t_max;
        let mut best_prim = NO_PRIM;
        let mut best_b0 = 0.0;
        let mut best_b1 = 0.0;

        for (idx, s) in self.spheres.iter().enumerate() {
            let pref = idx as u32;
            if pref == ignore_prim {
                continue;
            }
            if let Some(t) = s.hit_t(ray, t_min, closest) {
                closest = t;
                best_prim = pref;
            }
        }
        if !self.tri_geoms.is_empty() {
            let wr = WoopRay::new(ray);
            for (idx, tri) in self.tri_geoms.iter().enumerate() {
                let pref = (idx as u32) | PRIM_TRI_BIT;
                if pref == ignore_prim {
                    continue;
                }
                if let Some((t, b0, b1)) = tri.hit_woop(&wr, t_min, closest) {
                    if !self.tri_attribs[idx].alpha_pass(b0, b1, &self.textures) {
                        continue;
                    }
                    closest = t;
                    best_prim = pref;
                    best_b0 = b0;
                    best_b1 = b1;
                }
            }
        }

        if best_prim == NO_PRIM {
            None
        } else if (best_prim & PRIM_TRI_BIT) == 0 {
            Some(self.spheres[best_prim as usize].make_hit(ray, closest, best_prim as usize))
        } else {
            let ti = (best_prim & !PRIM_TRI_BIT) as usize;
            Some(self.tri_attribs[ti].make_hit(
                &self.tri_geoms[ti],
                ray,
                closest,
                best_b0,
                best_b1,
                ti,
                &self.textures,
            ))
        }
    }

    /// Next-event estimation from a scattering point inside the fog: one light sample and
    /// one environment sample, each weighted by the phase function, shadow-ray transmittance
    /// and MIS against phase sampling. The caller multiplies by the path throughput.
    fn medium_nee<const SPECTRAL: bool>(
        &self,
        p: Point,
        dir: Vec3,
        fog: &Fog,
        rng: &mut Rng,
        ray_count: &mut u64,
        wl: &crate::spectral::Wavelengths,
    ) -> Color {
        let up = |c: Color| if SPECTRAL { wl.upsample(c) } else { c };
        let mut out = Color::default();
        if !self.lights.is_empty() {
            let light = self.sample_light(rng);
            let sampled = if (light.prim_ref & PRIM_TRI_BIT) == 0 {
                let sp = &self.spheres[light.prim_ref as usize];
                let Material::Emissive { color: le } = sp.material else { unreachable!() };
                sample_sphere_cone(p, sp.center, sp.radius, rng).map(|(wi, pdf)| (wi, pdf, le))
            } else {
                let ti = (light.prim_ref & !PRIM_TRI_BIT) as usize;
                let Material::Emissive { color: le } = self.tri_attribs[ti].material else { unreachable!() };
                sample_tri_light(p, &self.tri_geoms[ti], rng).map(|(wi, pdf)| (wi, pdf, le))
            };
            if let Some((wi, light_pdf, le)) = sampled {
                let phase = hg_phase(dir.dot(wi), fog.g);
                let shadow = Ray { origin: p, dir: wi };
                let t_light = if (light.prim_ref & PRIM_TRI_BIT) == 0 {
                    self.spheres[light.prim_ref as usize].hit_t(&shadow, 1e-6, f64::INFINITY)
                } else {
                    let lti = (light.prim_ref & !PRIM_TRI_BIT) as usize;
                    self.tri_geoms[lti]
                        .hit_woop(&WoopRay::new(&shadow), 1e-6, f64::INFINITY)
                        .map(|(t, _, _)| t)
                };
                if let Some(t_l) = t_light {
                    *ray_count += 1;
                    if !self.occluded(&shadow, 1e-6, t_l, NO_PRIM, light.prim_ref) {
                        let p_light = light.select_prob * light_pdf;
                        let w = if self.integrator == Integrator::Mis { power_heuristic(p_light, phase) } else { 1.0 };
                        let tr = fog.transmittance(p, wi, 0.0, t_l);
                        out += up(le) * (phase * tr * w / p_light);
                    }
                }
            }
        }
        if let Some(ref env) = self.env {
            let (wi, le_raw, env_pdf) = env.sample(rng);
            if env_pdf > 0.0 {
                *ray_count += 1;
                let shadow = Ray { origin: p, dir: wi };
                if !self.occluded(&shadow, 1e-6, f64::INFINITY, NO_PRIM, NO_PRIM) {
                    let phase = hg_phase(dir.dot(wi), fog.g);
                    let w = if self.integrator == Integrator::Mis { power_heuristic(env_pdf, phase) } else { 1.0 };
                    let tr = fog.transmittance(p, wi, 0.0, f64::INFINITY);
                    out += up(le_raw * self.env_intensity) * (phase * tr * w / env_pdf);
                }
            }
        }
        out
    }

    /// True if any surface is dispersive glass (spectral mode then matters).
    pub fn has_dispersion(&self) -> bool {
        let disp = |m: &Material| matches!(m, Material::Dielectric { dispersion, .. } if *dispersion > 0.0);
        self.spheres.iter().any(|s| disp(&s.material)) || self.tri_attribs.iter().any(|a| disp(&a.material))
    }

    /// Enable/disable spectral transport. `None` = automatic (on iff the scene has
    /// dispersive glass, so RGB scenes keep the faster RGB path).
    pub fn with_spectral(mut self, mode: Option<bool>) -> Self {
        self.spectral = mode.unwrap_or_else(|| self.has_dispersion());
        self
    }

    pub(crate) fn sample_light(&self, rng: &mut Rng) -> AreaLight {
        if self.lights.len() == 1 {
            return self.lights[0];
        }
        let u = rng.next_f64();
        let idx = self.lights.partition_point(|l| l.cdf < u);
        self.lights[idx.min(self.lights.len() - 1)]
    }

    /// Iterative BSDF path tracer with NEE, MIS (power heuristic), and unbiased Russian roulette.
    pub fn trace_counted_with_aov(
        &self,
        ray: &Ray,
        depth: u32,
        rng: &mut Rng,
        ray_count: &mut u64,
    ) -> (Color, SampleAov) {
        if self.spectral {
            let wl = crate::spectral::Wavelengths::sample(rng.next_f64());
            let (l, aov) = if self.tri_geoms.is_empty() {
                self.trace_inner::<false, false, true>(ray, depth, rng, ray_count, &wl)
            } else {
                self.trace_inner::<true, false, true>(ray, depth, rng, ray_count, &wl)
            };
            return (wl.to_rgb(l), aov);
        }
        let wl = &RGB_WAVELENGTHS;
        if self.tri_geoms.is_empty() {
            self.trace_inner::<false, false, false>(ray, depth, rng, ray_count, wl)
        } else {
            self.trace_inner::<true, false, false>(ray, depth, rng, ray_count, wl)
        }
    }

    /// Trace path skipping primary-hit area-light NEE (already shaded by ReSTIR DI).
    pub(crate) fn trace_counted_with_aov_restir_indirect(
        &self,
        ray: &Ray,
        depth: u32,
        rng: &mut Rng,
        ray_count: &mut u64,
    ) -> (Color, SampleAov) {
        let wl = &RGB_WAVELENGTHS;
        if self.tri_geoms.is_empty() {
            self.trace_inner::<false, true, false>(ray, depth, rng, ray_count, wl)
        } else {
            self.trace_inner::<true, true, false>(ray, depth, rng, ray_count, wl)
        }
    }

    #[inline(always)]
    fn trace_inner<const HAS_TRIS: bool, const RESTIR_SKIP_PRIMARY_NEE: bool, const SPECTRAL: bool>(
        &self,
        ray: &Ray,
        depth: u32,
        rng: &mut Rng,
        ray_count: &mut u64,
        wl: &crate::spectral::Wavelengths,
    ) -> (Color, SampleAov) {
        // In spectral mode the three Color slots hold radiance at wl.lambda[0..3]; every
        // RGB quantity entering the path goes through `up`.
        let up = |c: Color| if SPECTRAL { wl.upsample(c) } else { c };
        let mut companions_alive = SPECTRAL;
        // Absorption σa of the glass interior the path is currently in (zero = outside).
        let mut medium_sigma = Color::default();
        let attenuate = |sigma: Color, d: f64| {
            Color::new((-sigma.x * d).exp(), (-sigma.y * d).exp(), (-sigma.z * d).exp())
        };
        let mut cur_ray = Ray {
            origin: ray.origin,
            dir: ray.dir.unit(),
        };
        let mut cur_ignore = NO_PRIM;
        let mut cur_t_min = if HAS_TRIS { 1e-4 } else { 0.001 };
        let mut radiance = Color::default();
        let mut throughput = Color::new(1.0, 1.0, 1.0);
        let mut prev_bsdf_pdf = 0.0f64;
        let mut prev_specular = true;
        let mut prev_hit_point = cur_ray.origin;
        let mut restir_handled_primary = false;

        let mut aov = SampleAov::default();
        let mut aov_recorded = false;
        let mut aov_throughput = Color::new(1.0, 1.0, 1.0);
        let mut aov_dist = 0.0f64;

        for bounce in 0..depth {
            *ray_count += 1;
            let hit_opt = self.hit_ignoring(&cur_ray, cur_t_min, f64::INFINITY, cur_ignore);

            // Participating medium: free-flight sampling inside the fog box. With analog
            // sampling (distance pdf = sigma_t * T), passing through unscattered has weight 1
            // and a scattering event has weight sigma_s / sigma_t = albedo.
            if let Some(fog) = self.fog {
                let t_hit = hit_opt.as_ref().map_or(f64::INFINITY, |h| h.t);
                if let Some((a, b)) = fog.overlap(cur_ray.origin, cur_ray.dir, cur_t_min.max(0.0), t_hit) {
                    let ts = a - (1.0 - rng.next_f64()).ln() / fog.sigma_t;
                    if ts < b {
                        let p = cur_ray.origin + cur_ray.dir * ts;
                        if !aov_recorded {
                            aov.albedo = aov_throughput.hadamard(fog.albedo);
                            aov.normal = Vec3::default();
                            aov.depth = aov_dist + ts;
                            aov_recorded = true;
                        }
                        aov_dist += ts;
                        if medium_sigma != Color::default() {
                            throughput = throughput.hadamard(attenuate(medium_sigma, ts));
                        }
                        throughput = throughput.hadamard(up(fog.albedo));
                        if self.integrator != Integrator::Naive {
                            radiance += throughput.hadamard(self.medium_nee::<SPECTRAL>(p, cur_ray.dir, &fog, rng, ray_count, wl));
                        }
                        if bounce + 1 == depth {
                            break;
                        }
                        let (wi, pdf) = hg_sample(cur_ray.dir, fog.g, rng.next_f64(), rng.next_f64());
                        if throughput.x <= 0.0 && throughput.y <= 0.0 && throughput.z <= 0.0 {
                            break;
                        }
                        if bounce >= 3 {
                            let q = throughput.x.max(throughput.y).max(throughput.z).min(0.95);
                            if rng.next_f64() >= q {
                                break;
                            }
                            throughput = throughput / q;
                        }
                        prev_bsdf_pdf = pdf;
                        prev_specular = false;
                        prev_hit_point = p;
                        cur_ray = Ray { origin: p, dir: wi };
                        cur_ignore = NO_PRIM;
                        cur_t_min = 1e-6;
                        continue;
                    }
                }
            }

            let Some(hit) = hit_opt
            else {
                let bg = self.background(&cur_ray);
                if !aov_recorded {
                    aov.albedo = aov_throughput.hadamard(bg);
                    aov.normal = Vec3::default();
                    aov.depth = 0.0;
                }
                let w = if bounce == 0 || prev_specular {
                    1.0
                } else if let Some(ref env) = self.env {
                    match self.integrator {
                        Integrator::Naive => 1.0,
                        Integrator::Nee => 0.0,
                        Integrator::Mis => {
                            let p_env = env.pdf(cur_ray.dir);
                            power_heuristic(prev_bsdf_pdf, p_env)
                        }
                    }
                } else {
                    1.0
                };
                radiance += throughput.hadamard(up(bg)) * w;
                break;
            };

            aov_dist += hit.t;
            let is_tri = HAS_TRIS && (hit.prim_ref & PRIM_TRI_BIT) != 0;
            if medium_sigma != Color::default() {
                // Beer-Lambert through the glass interior up to this hit.
                throughput = throughput.hadamard(attenuate(medium_sigma, hit.t));
            }

            if let Material::Emissive { color } = hit.material {
                if !aov_recorded {
                    aov.albedo = aov_throughput.hadamard(color);
                    aov.normal = hit.normal;
                    aov.depth = aov_dist;
                }
                let w = if bounce == 0 || prev_specular {
                    1.0
                } else {
                    match self.integrator {
                        Integrator::Naive => 1.0,
                        Integrator::Nee => 0.0,
                        Integrator::Mis => {
                            if !is_tri {
                                let si = hit.prim_ref as usize;
                                let p_sel = self.light_prob_by_sphere[si];
                                if p_sel <= 0.0 {
                                    1.0
                                } else if restir_handled_primary && bounce == 1 {
                                    0.0
                                } else {
                                    let sp = &self.spheres[si];
                                    let p_cone = sphere_cone_pdf_on_hit(
                                        prev_hit_point,
                                        sp.center,
                                        sp.radius,
                                    );
                                    power_heuristic(prev_bsdf_pdf, p_sel * p_cone)
                                }
                            } else {
                                let ti = (hit.prim_ref & !PRIM_TRI_BIT) as usize;
                                let p_sel = self.light_prob_by_tri[ti];
                                if p_sel <= 0.0 {
                                    1.0
                                } else if restir_handled_primary && bounce == 1 {
                                    0.0
                                } else {
                                    let (area, ng_light) = self.tri_geoms[ti].area_and_normal();
                                    let p_area = tri_light_pdf_on_hit(
                                        prev_hit_point,
                                        hit.point,
                                        ng_light,
                                        area,
                                    );
                                    power_heuristic(prev_bsdf_pdf, p_sel * p_area)
                                }
                            }
                        }
                    }
                };
                radiance += throughput.hadamard(up(color)) * w;
                break;
            }

            let wo = -cur_ray.dir;
            let shade_mat = if SPECTRAL {
                match hit.material {
                    Material::Lambertian { albedo } => Material::Lambertian { albedo: up(albedo) },
                    Material::Metal { albedo, roughness } => Material::Metal { albedo: up(albedo), roughness },
                    Material::Dielectric { ior, roughness, dispersion, absorption } if dispersion > 0.0 => {
                        // Each wavelength refracts differently: keep only the hero (x3).
                        if companions_alive {
                            throughput = Color::new(throughput.x * 3.0, 0.0, 0.0);
                            companions_alive = false;
                        }
                        Material::Dielectric {
                            ior: crate::spectral::cauchy_ior(ior, dispersion as f64, wl.lambda[0]),
                            roughness,
                            dispersion,
                            absorption,
                        }
                    }
                    m => m,
                }
            } else {
                hit.material
            };
            let bsdf = Bsdf::new(shade_mat, hit.normal, hit.front_face);
            let is_delta = bsdf.is_delta();

            if !aov_recorded && !is_delta {
                let hit_albedo = match hit.material {
                    Material::Lambertian { albedo } => albedo,
                    Material::Metal { albedo, .. } => albedo,
                    Material::Dielectric { .. } => Color::new(1.0, 1.0, 1.0),
                    Material::Emissive { color } => color,
                };
                aov.albedo = aov_throughput.hadamard(hit_albedo);
                aov.normal = hit.normal;
                aov.depth = aov_dist;
                aov_recorded = true;
            }

            // Next-event estimation for non-delta BSDFs
            let skip_light_nee =
                RESTIR_SKIP_PRIMARY_NEE && bounce == 0 && restir_handles_material(hit.material);
            if skip_light_nee {
                restir_handled_primary = true;
            }
            if self.integrator != Integrator::Naive && !is_delta {
                if !self.lights.is_empty() && !skip_light_nee {
                    let light = self.sample_light(rng);
                    let sampled = if !HAS_TRIS || (light.prim_ref & PRIM_TRI_BIT) == 0 {
                        let sp = &self.spheres[light.prim_ref as usize];
                        let Material::Emissive { color: le } = sp.material else {
                            unreachable!();
                        };
                        sample_sphere_cone(hit.point, sp.center, sp.radius, rng)
                            .map(|(wi, pdf)| (wi, pdf, le))
                    } else {
                        let ti = (light.prim_ref & !PRIM_TRI_BIT) as usize;
                        let Material::Emissive { color: le } = self.tri_attribs[ti].material else {
                            unreachable!();
                        };
                        sample_tri_light(hit.point, &self.tri_geoms[ti], rng)
                            .map(|(wi, pdf)| (wi, pdf, le))
                    };

                    if let Some((wi, light_pdf, le)) = sampled {
                        let same_side = !HAS_TRIS || (wi.dot(hit.ng) > 0.0) == (wi.dot(hit.normal) > 0.0);
                        if same_side {
                            let f = bsdf.eval(wo, wi);
                            let cos_i = wi.dot(hit.normal).abs();
                            if cos_i > 0.0 && (f.x > 0.0 || f.y > 0.0 || f.z > 0.0) {
                                *ray_count += 1;
                                let (shadow_origin, shadow_t_min, shadow_ignore) = if is_tri {
                                    let n_out = if wi.dot(hit.ng) >= 0.0 {
                                        hit.ng
                                    } else {
                                        -hit.ng
                                    };
                                    (offset_ray_origin(hit.point, n_out), 1e-6, hit.prim_ref)
                                } else {
                                    (hit.point, 0.001, NO_PRIM)
                                };
                                let shadow = Ray {
                                    origin: shadow_origin,
                                    dir: wi,
                                };
                                let t_light = if !HAS_TRIS || (light.prim_ref & PRIM_TRI_BIT) == 0 {
                                    self.spheres[light.prim_ref as usize].hit_t(
                                        &shadow,
                                        shadow_t_min,
                                        f64::INFINITY,
                                    )
                                } else {
                                    let lti = (light.prim_ref & !PRIM_TRI_BIT) as usize;
                                    let wr_l = WoopRay::new(&shadow);
                                    self.tri_geoms[lti]
                                        .hit_woop(&wr_l, shadow_t_min, f64::INFINITY)
                                        .map(|(t, _, _)| t)
                                };
                                if let Some(t_l) = t_light {
                                    if !self.occluded(
                                        &shadow,
                                        shadow_t_min,
                                        t_l,
                                        shadow_ignore,
                                        light.prim_ref,
                                    ) {
                                        let p_light = light.select_prob * light_pdf;
                                        let w = match self.integrator {
                                            Integrator::Mis => {
                                                power_heuristic(p_light, bsdf.pdf(wo, wi))
                                            }
                                            Integrator::Nee => 1.0,
                                            Integrator::Naive => 0.0,
                                        };
                                        let tr = self.fog.map_or(1.0, |fg| {
                                            fg.transmittance(shadow.origin, wi, shadow_t_min, t_l)
                                        });
                                        radiance += throughput.hadamard(f).hadamard(up(le))
                                            * (cos_i * w * tr / p_light);
                                    }
                                }
                            }
                        }
                    }
                }

                if let Some(ref env) = self.env {
                    let (wi, le_raw, env_pdf) = env.sample(rng);
                    if env_pdf > 0.0
                        && (!HAS_TRIS || (wi.dot(hit.ng) > 0.0) == (wi.dot(hit.normal) > 0.0))
                    {
                        let f = bsdf.eval(wo, wi);
                        let cos_i = wi.dot(hit.normal).abs();
                        if cos_i > 0.0 && (f.x > 0.0 || f.y > 0.0 || f.z > 0.0) {
                            *ray_count += 1;
                            let (shadow_origin, shadow_t_min, shadow_ignore) = if is_tri {
                                let n_out = if wi.dot(hit.ng) >= 0.0 {
                                    hit.ng
                                } else {
                                    -hit.ng
                                };
                                (offset_ray_origin(hit.point, n_out), 1e-6, hit.prim_ref)
                            } else {
                                (hit.point, 0.001, NO_PRIM)
                            };
                            let shadow = Ray {
                                origin: shadow_origin,
                                dir: wi,
                            };
                            if !self.occluded(
                                &shadow,
                                shadow_t_min,
                                f64::INFINITY,
                                shadow_ignore,
                                NO_PRIM,
                            ) {
                                let le = up(le_raw * self.env_intensity);
                                let w = match self.integrator {
                                    Integrator::Mis => power_heuristic(env_pdf, bsdf.pdf(wo, wi)),
                                    Integrator::Nee => 1.0,
                                    Integrator::Naive => 0.0,
                                };
                                let tr = self.fog.map_or(1.0, |fg| {
                                    fg.transmittance(shadow.origin, wi, shadow_t_min, f64::INFINITY)
                                });
                                radiance += throughput.hadamard(f).hadamard(le)
                                    * (cos_i * w * tr / env_pdf);
                            }
                        }
                    }
                }
            }

            if bounce + 1 == depth {
                break;
            }

            let sample = bsdf.sample(wo, rng);
            if sample.pdf <= 0.0 {
                break;
            }
            if HAS_TRIS && (sample.wi.dot(hit.ng) > 0.0) != (sample.wi.dot(hit.normal) > 0.0) {
                break;
            }
            let cos_i = sample.wi.dot(hit.normal).abs();
            let bsdf_weight = sample.f * (cos_i / sample.pdf);
            if !aov_recorded && matches!(hit.material, Material::Metal { .. }) {
                // The AOV stays RGB: in spectral mode approximate the mirror tint by the albedo.
                aov_throughput = match (SPECTRAL, hit.material) {
                    (true, Material::Metal { albedo, .. }) => aov_throughput.hadamard(albedo),
                    _ => aov_throughput.hadamard(bsdf_weight),
                };
            }
            throughput = throughput.hadamard(bsdf_weight);
            if throughput.x <= 0.0 && throughput.y <= 0.0 && throughput.z <= 0.0 {
                break;
            }
            // Refraction through glass enters (front face) or leaves (back face) its medium.
            if let Material::Dielectric { absorption: a, .. } = hit.material {
                if (sample.wi.dot(hit.ng) > 0.0) != (wo.dot(hit.ng) > 0.0) {
                    medium_sigma = if hit.front_face {
                        up(Color::new(a[0] as f64, a[1] as f64, a[2] as f64))
                    } else {
                        Color::default()
                    };
                }
            }

            if bounce >= 3 {
                let p = throughput.x.max(throughput.y).max(throughput.z).min(0.95);
                if rng.next_f64() >= p {
                    break;
                }
                throughput = throughput / p;
            }

            prev_bsdf_pdf = sample.pdf;
            prev_specular = sample.is_specular;
            prev_hit_point = hit.point;
            if is_tri {
                let n_out = if sample.wi.dot(hit.ng) >= 0.0 {
                    hit.ng
                } else {
                    -hit.ng
                };
                cur_ray = Ray {
                    origin: offset_ray_origin(hit.point, n_out),
                    dir: sample.wi,
                };
                cur_ignore = hit.prim_ref;
                cur_t_min = 1e-6;
            } else {
                cur_ray = Ray {
                    origin: hit.point,
                    dir: sample.wi,
                };
                cur_ignore = NO_PRIM;
                cur_t_min = 0.001;
            }
        }

        (radiance, aov)
    }

    pub fn trace_counted(&self, ray: &Ray, depth: u32, rng: &mut Rng, ray_count: &mut u64) -> Color {
        self.trace_counted_with_aov(ray, depth, rng, ray_count).0
    }

    #[allow(dead_code)]
    pub fn trace(&self, ray: &Ray, depth: u32, rng: &mut Rng) -> Color {
        let mut count = 0;
        self.trace_counted(ray, depth, rng, &mut count)
    }

    /// Export scene and camera description as JSON for independent reference renderers.
    /// If triangles are present, writes per-material `.obj` mesh files next to `json_path`
    /// (or into `.` when `out_dir` is None).
    pub fn to_json_with_meshes(
        &self,
        cam: &Camera,
        cfg: &ExportConfig<'_>,
        json_path: Option<&Path>,
    ) -> std::io::Result<String> {
        use std::fmt::Write;
        let mut out = String::with_capacity(2048);
        let integrator_str = match self.integrator {
            Integrator::Naive => "naive",
            Integrator::Nee => "nee",
            Integrator::Mis => "mis",
        };
        let env_json = match cfg.env_path {
            Some(p) => format!("\"{}\"", p.replace('\\', "\\\\").replace('"', "\\\"")),
            None => "null".to_string(),
        };
        let mat_to_json = |m: Material, tex_id: u32| -> String {
            let tex_str = if tex_id != NO_TEX {
                self.texture_paths
                    .get(tex_id as usize)
                    .map(|p| format!(", \"texture\": \"{}\"", p.replace('\\', "\\\\").replace('"', "\\\"")))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            match m {
                Material::Lambertian { albedo } => format!(
                    "{{\"type\": \"lambertian\", \"albedo\": [{}, {}, {}]{tex_str}}}",
                    albedo.x, albedo.y, albedo.z
                ),
                Material::Metal { albedo, roughness } => format!(
                    "{{\"type\": \"metal\", \"albedo\": [{}, {}, {}], \"roughness\": {roughness}{tex_str}}}",
                    albedo.x, albedo.y, albedo.z
                ),
                Material::Dielectric { ior, roughness, dispersion, absorption: a } => {
                    let mut extra = String::new();
                    if dispersion > 0.0 {
                        extra += &format!(", \"dispersion\": {dispersion}");
                    }
                    if a.iter().any(|&v| v > 0.0) {
                        extra += &format!(", \"absorption\": [{}, {}, {}]", a[0], a[1], a[2]);
                    }
                    format!("{{\"type\": \"dielectric\", \"ior\": {ior}, \"roughness\": {roughness}{extra}}}")
                }
                Material::Emissive { color } => format!(
                    "{{\"type\": \"emissive\", \"color\": [{}, {}, {}]}}",
                    color.x, color.y, color.z
                ),
            }
        };

        writeln!(out, "{{").unwrap();
        writeln!(out, "  \"scene\": \"{}\",", cfg.name).unwrap();
        writeln!(out, "  \"width\": {},", cfg.width).unwrap();
        writeln!(out, "  \"height\": {},", cfg.height).unwrap();
        writeln!(out, "  \"samples\": {},", cfg.samples).unwrap();
        writeln!(out, "  \"depth\": {},", cfg.depth).unwrap();
        writeln!(out, "  \"integrator\": \"{integrator_str}\",").unwrap();
        writeln!(out, "  \"sky\": {},", self.sky).unwrap();
        writeln!(out, "  \"env\": {env_json},").unwrap();
        writeln!(out, "  \"env_intensity\": {},", self.env_intensity).unwrap();
        writeln!(out, "  \"camera\": {{").unwrap();
        writeln!(out, "    \"from\": [{}, {}, {}],", cam.origin.x, cam.origin.y, cam.origin.z).unwrap();
        writeln!(out, "    \"at\": [{}, {}, {}],", cam.at.x, cam.at.y, cam.at.z).unwrap();
        writeln!(out, "    \"up\": [0.0, 1.0, 0.0],").unwrap();
        writeln!(out, "    \"vfov_deg\": {},", cam.vfov_deg).unwrap();
        writeln!(out, "    \"aspect\": {},", cam.aspect).unwrap();
        writeln!(out, "    \"aperture\": {}", cam.aperture).unwrap();
        writeln!(out, "  }},").unwrap();
        writeln!(out, "  \"spheres\": [").unwrap();
        for (idx, sp) in self.spheres.iter().enumerate() {
            let comma = if idx + 1 < self.spheres.len() { "," } else { "" };
            let mat_json = mat_to_json(sp.material, NO_TEX);
            writeln!(
                out,
                "    {{\"center\": [{}, {}, {}], \"radius\": {}, \"material\": {mat_json}}}{comma}",
                sp.center.x, sp.center.y, sp.center.z, sp.radius
            )
            .unwrap();
        }
        writeln!(out, "  ],").unwrap();

        // Group triangles by material key and export OBJ files for Mitsuba validation.
        let mut group_map: HashMap<String, usize> = HashMap::new();
        let mut groups: Vec<(Material, u32, Vec<usize>)> = Vec::new();
        for (ti, ta) in self.tri_attribs.iter().enumerate() {
            let key = mat_to_json(ta.material, ta.tex_id);
            if let Some(&g) = group_map.get(&key) {
                groups[g].2.push(ti);
            } else {
                let g = groups.len();
                group_map.insert(key, g);
                groups.push((ta.material, ta.tex_id, vec![ti]));
            }
        }

        writeln!(out, "  \"meshes\": [").unwrap();
        if let Some(jp) = json_path {
            let parent = jp.parent().unwrap_or_else(|| Path::new("."));
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
            let stem = jp.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
            for (gi, (mat, tex_id, indices)) in groups.iter().enumerate() {
                let obj_name = format!("{stem}_mesh_{gi}.obj");
                let obj_path = parent.join(&obj_name);
                let mut obj_out = std::io::BufWriter::new(std::fs::File::create(&obj_path)?);
                use std::io::Write as IoWrite;
                let has_normals = indices.iter().any(|&ti| {
                    let a = &self.tri_attribs[ti];
                    a.n0.dot(a.n0) > 1e-12 || a.n1.dot(a.n1) > 1e-12 || a.n2.dot(a.n2) > 1e-12
                });
                let has_uvs = *tex_id != NO_TEX;
                for (k, &ti) in indices.iter().enumerate() {
                    let g = &self.tri_geoms[ti];
                    let a = &self.tri_attribs[ti];
                    writeln!(obj_out, "v {} {} {}", g.p0.x, g.p0.y, g.p0.z)?;
                    writeln!(obj_out, "v {} {} {}", g.p1.x, g.p1.y, g.p1.z)?;
                    writeln!(obj_out, "v {} {} {}", g.p2.x, g.p2.y, g.p2.z)?;
                    if has_uvs {
                        writeln!(obj_out, "vt {} {}", a.uv0[0], a.uv0[1])?;
                        writeln!(obj_out, "vt {} {}", a.uv1[0], a.uv1[1])?;
                        writeln!(obj_out, "vt {} {}", a.uv2[0], a.uv2[1])?;
                    }
                    if has_normals {
                        let (_, ng) = g.area_and_normal();
                        let n0 = if a.n0.dot(a.n0) > 1e-12 { a.n0 } else { ng };
                        let n1 = if a.n1.dot(a.n1) > 1e-12 { a.n1 } else { ng };
                        let n2 = if a.n2.dot(a.n2) > 1e-12 { a.n2 } else { ng };
                        writeln!(obj_out, "vn {} {} {}", n0.x, n0.y, n0.z)?;
                        writeln!(obj_out, "vn {} {} {}", n1.x, n1.y, n1.z)?;
                        writeln!(obj_out, "vn {} {} {}", n2.x, n2.y, n2.z)?;
                    }
                    let base = k * 3 + 1;
                    match (has_uvs, has_normals) {
                        (true, true) => writeln!(
                            obj_out,
                            "f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2}",
                            base,
                            base + 1,
                            base + 2
                        )?,
                        (true, false) => writeln!(
                            obj_out,
                            "f {0}/{0} {1}/{1} {2}/{2}",
                            base,
                            base + 1,
                            base + 2
                        )?,
                        (false, true) => writeln!(
                            obj_out,
                            "f {0}//{0} {1}//{1} {2}//{2}",
                            base,
                            base + 1,
                            base + 2
                        )?,
                        (false, false) => writeln!(obj_out, "f {} {} {}", base, base + 1, base + 2)?,
                    }
                }
                let comma = if gi + 1 < groups.len() { "," } else { "" };
                let obj_str = obj_path.to_string_lossy().replace('\\', "\\\\").replace('"', "\\\"");
                writeln!(
                    out,
                    "    {{\"obj\": \"{obj_str}\", \"face_normals\": {}, \"material\": {}}}{comma}",
                    !has_normals,
                    mat_to_json(*mat, *tex_id)
                )
                .unwrap();
            }
        }
        writeln!(out, "  ]").unwrap();
        writeln!(out, "}}").unwrap();
        Ok(out)
    }

    #[allow(dead_code)]
    pub fn to_json(&self, cam: &Camera, cfg: &ExportConfig<'_>) -> String {
        self.to_json_with_meshes(cam, cfg, None).unwrap()
    }

    fn background(&self, ray: &Ray) -> Color {
        if let Some(ref env) = self.env {
            return env.eval(ray.dir.unit()) * self.env_intensity;
        }
        if !self.sky {
            return Color::default();
        }
        let t = 0.5 * (ray.dir.unit().y + 1.0);
        Color::new(1.0, 1.0, 1.0) * (1.0 - t) + Color::new(0.5, 0.7, 1.0) * t
    }
}

/// Build power-proportional selection CDF over all emissive spheres and triangles.
fn build_lights(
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
fn sphere_cone_pdf_on_hit(origin: Point, center: Point, radius: f64) -> f64 {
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

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub origin: Point,
    pub at: Point,
    pub vfov_deg: f64,
    pub aspect: f64,
    pub aperture: f64,
    pub lower_left: Point,
    pub horizontal: Vec3,
    pub vertical: Vec3,
    pub u: Vec3,
    pub v: Vec3,
    pub lens_radius: f64,
}

impl Camera {
    pub fn new(from: Point, at: Point, vfov_deg: f64, aspect: f64, aperture: f64) -> Camera {
        let h = (vfov_deg.to_radians() / 2.0).tan();
        let view_h = 2.0 * h;
        let view_w = aspect * view_h;
        let w = (from - at).unit();
        let u = Vec3::new(0.0, 1.0, 0.0).cross(w).unit();
        let v = w.cross(u);
        let focus = (from - at).length();
        let horizontal = u * view_w * focus;
        let vertical = v * view_h * focus;
        Camera {
            origin: from,
            at,
            vfov_deg,
            aspect,
            aperture,
            lower_left: from - horizontal / 2.0 - vertical / 2.0 - w * focus,
            horizontal,
            vertical,
            u,
            v,
            lens_radius: aperture / 2.0,
        }
    }

    pub fn without_dof(mut self) -> Camera {
        self.aperture = 0.0;
        self.lens_radius = 0.0;
        self
    }

    pub fn ray(&self, s: f64, t: f64, rng: &mut Rng) -> Ray {
        let rd = rng.in_unit_disk() * self.lens_radius;
        let offset = self.u * rd.x + self.v * rd.y;
        Ray {
            origin: self.origin + offset,
            dir: self.lower_left + self.horizontal * s + self.vertical * t - self.origin - offset,
        }
    }
}

// ---------------------------------------------------------------------------
// Built-in procedural scenes
// ---------------------------------------------------------------------------

pub fn demo_scene(seed: u64, accel: AccelMode) -> Scene {
    let mut rng = Rng::new(seed);
    let mut spheres = vec![Sphere {
        center: Vec3::new(0.0, -1000.0, 0.0),
        radius: 1000.0,
        material: Material::Lambertian {
            albedo: Color::new(0.5, 0.5, 0.5),
        },
    }];
    for a in -6..6 {
        for b in -6..6 {
            let center = Vec3::new(
                a as f64 + 0.8 * rng.next_f64(),
                0.2,
                b as f64 + 0.8 * rng.next_f64(),
            );
            if (center - Vec3::new(4.0, 0.2, 0.0)).length() < 0.9 {
                continue;
            }
            let pick = rng.next_f64();
            let material = if pick < 0.7 {
                let c = Color::new(rng.next_f64(), rng.next_f64(), rng.next_f64());
                Material::Lambertian {
                    albedo: c.hadamard(c),
                }
            } else if pick < 0.85 {
                let fuzz = rng.range(0.0, 0.4);
                Material::Metal {
                    albedo: Color::new(
                        rng.range(0.5, 1.0),
                        rng.range(0.5, 1.0),
                        rng.range(0.5, 1.0),
                    ),
                    roughness: fuzz.sqrt(),
                }
            } else if pick < 0.95 {
                Material::Dielectric {
                    ior: 1.5,
                    roughness: 0.0,
                    dispersion: 0.0,
                    absorption: [0.0; 3],
                }
            } else {
                Material::Emissive {
                    color: Color::new(4.0, 3.2, 2.0),
                }
            };
            spheres.push(Sphere {
                center,
                radius: 0.2,
                material,
            });
        }
    }
    spheres.push(Sphere {
        center: Vec3::new(0.0, 1.0, 0.0),
        radius: 1.0,
        material: Material::Dielectric {
            ior: 1.5,
            roughness: 0.0,
            dispersion: 0.0,
            absorption: [0.0; 3],
        },
    });
    spheres.push(Sphere {
        center: Vec3::new(-4.0, 1.0, 0.0),
        radius: 1.0,
        material: Material::Lambertian {
            albedo: Color::new(0.4, 0.2, 0.1),
        },
    });
    spheres.push(Sphere {
        center: Vec3::new(4.0, 1.0, 0.0),
        radius: 1.0,
        material: Material::Metal {
            albedo: Color::new(0.7, 0.6, 0.5),
            roughness: 0.0,
        },
    });
    Scene::with_accel(spheres, true, accel)
}

pub fn demo_camera(aspect: f64) -> Camera {
    Camera::new(
        Vec3::new(13.0, 2.0, 3.0),
        Vec3::new(0.0, 0.0, 0.0),
        20.0,
        aspect,
        0.1,
    )
}

pub fn field_scene(n: usize, seed: u64, accel: AccelMode) -> Scene {
    let mut rng = Rng::new(seed);
    let mut spheres = vec![Sphere {
        center: Vec3::new(0.0, -1000.0, 0.0),
        radius: 1000.0,
        material: Material::Lambertian {
            albedo: Color::new(0.5, 0.5, 0.5),
        },
    }];
    let side = (n as f64).sqrt().ceil() as usize;
    let spacing = 24.0 / side as f64;
    for k in 0..n {
        let (a, b) = (k / side, k % side);
        let x = -12.0 + (a as f64 + 0.5 + 0.3 * (rng.next_f64() - 0.5)) * spacing;
        let z = -12.0 + (b as f64 + 0.5 + 0.3 * (rng.next_f64() - 0.5)) * spacing;
        let r = 0.35 * spacing;
        let material = if rng.next_f64() < 0.8 {
            let c = Color::new(rng.next_f64(), rng.next_f64(), rng.next_f64());
            Material::Lambertian {
                albedo: c.hadamard(c),
            }
        } else {
            Material::Metal {
                albedo: Color::new(0.8, 0.8, 0.8),
                roughness: 0.1_f64.sqrt(),
            }
        };
        spheres.push(Sphere {
            center: Vec3::new(x, r, z),
            radius: r,
            material,
        });
    }
    spheres.push(Sphere {
        center: Vec3::new(0.0, 1.0, 0.0),
        radius: 1.0,
        material: Material::Dielectric {
            ior: 1.5,
            roughness: 0.0,
            dispersion: 0.0,
            absorption: [0.0; 3],
        },
    });
    Scene::with_accel(spheres, true, accel)
}

pub fn field_camera(aspect: f64) -> Camera {
    Camera::new(
        Vec3::new(9.0, 4.0, 9.0),
        Vec3::new(0.0, 0.5, 0.0),
        35.0,
        aspect,
        0.05,
    )
}

fn cornell_base_spheres() -> Vec<Sphere> {
    let r = 1000.0;
    vec![
        Sphere {
            center: Vec3::new(-2.5 - r, 2.5, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.65, 0.05, 0.05),
            },
        },
        Sphere {
            center: Vec3::new(2.5 + r, 2.5, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.12, 0.45, 0.15),
            },
        },
        Sphere {
            center: Vec3::new(0.0, 2.5, -5.0 - r),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        Sphere {
            center: Vec3::new(0.0, -r, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        Sphere {
            center: Vec3::new(0.0, 5.0 + r, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        Sphere {
            center: Vec3::new(0.0, 4.65, -2.5),
            radius: 0.25,
            material: Material::Emissive {
                color: Color::new(110.0, 92.0, 72.0),
            },
        },
    ]
}

pub fn cornell_scene(accel: AccelMode) -> Scene {
    let mut spheres = cornell_base_spheres();
    spheres.push(Sphere {
        center: Vec3::new(-1.05, 0.9, -3.2),
        radius: 0.9,
        material: Material::Metal {
            albedo: Color::new(0.95, 0.76, 0.45),
            roughness: 0.22,
        },
    });
    spheres.push(Sphere {
        center: Vec3::new(1.05, 0.9, -2.1),
        radius: 0.9,
        material: Material::Dielectric {
            ior: 1.5,
            roughness: 0.0,
            dispersion: 0.0,
            absorption: [0.0; 3],
        },
    });
    Scene::with_accel(spheres, false, accel)
}

pub fn cornell_camera(aspect: f64) -> Camera {
    Camera::new(
        Vec3::new(0.0, 2.5, 4.3),
        Vec3::new(0.0, 2.45, -2.5),
        42.0,
        aspect,
        0.0,
    )
}

pub fn cornell_diffuse_scene(accel: AccelMode) -> Scene {
    let mut spheres = cornell_base_spheres();
    spheres.push(Sphere {
        center: Vec3::new(-1.05, 0.9, -3.2),
        radius: 0.9,
        material: Material::Lambertian {
            albedo: Color::new(0.73, 0.73, 0.73),
        },
    });
    spheres.push(Sphere {
        center: Vec3::new(1.05, 0.9, -2.1),
        radius: 0.9,
        material: Material::Lambertian {
            albedo: Color::new(0.73, 0.73, 0.73),
        },
    });
    Scene::with_accel(spheres, false, accel)
}

fn push_quad(
    geoms: &mut Vec<TriGeom>,
    attribs: &mut Vec<TriAttrib>,
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    mat: Material,
) {
    geoms.push(TriGeom { p0, p1, p2 });
    attribs.push(TriAttrib::flat(mat));
    geoms.push(TriGeom { p0, p1: p2, p2: p3 });
    attribs.push(TriAttrib::flat(mat));
}

fn push_box(
    geoms: &mut Vec<TriGeom>,
    attribs: &mut Vec<TriAttrib>,
    lo: Point,
    hi: Point,
    mat: Material,
) {
    // -Y, +Y
    push_quad(
        geoms,
        attribs,
        Point::new(lo.x, lo.y, lo.z),
        Point::new(hi.x, lo.y, lo.z),
        Point::new(hi.x, lo.y, hi.z),
        Point::new(lo.x, lo.y, hi.z),
        mat,
    );
    push_quad(
        geoms,
        attribs,
        Point::new(lo.x, hi.y, hi.z),
        Point::new(hi.x, hi.y, hi.z),
        Point::new(hi.x, hi.y, lo.z),
        Point::new(lo.x, hi.y, lo.z),
        mat,
    );
    // -Z, +Z
    push_quad(
        geoms,
        attribs,
        Point::new(hi.x, lo.y, lo.z),
        Point::new(lo.x, lo.y, lo.z),
        Point::new(lo.x, hi.y, lo.z),
        Point::new(hi.x, hi.y, lo.z),
        mat,
    );
    push_quad(
        geoms,
        attribs,
        Point::new(lo.x, lo.y, hi.z),
        Point::new(hi.x, lo.y, hi.z),
        Point::new(hi.x, hi.y, hi.z),
        Point::new(lo.x, hi.y, hi.z),
        mat,
    );
    // -X, +X
    push_quad(
        geoms,
        attribs,
        Point::new(lo.x, lo.y, lo.z),
        Point::new(lo.x, lo.y, hi.z),
        Point::new(lo.x, hi.y, hi.z),
        Point::new(lo.x, hi.y, lo.z),
        mat,
    );
    push_quad(
        geoms,
        attribs,
        Point::new(hi.x, lo.y, hi.z),
        Point::new(hi.x, lo.y, lo.z),
        Point::new(hi.x, hi.y, lo.z),
        Point::new(hi.x, hi.y, hi.z),
        mat,
    );
}

/// Push triangle (a, b, c) wound so its geometric normal points away from `inside`.
fn push_tri_outward(
    geoms: &mut Vec<TriGeom>,
    attribs: &mut Vec<TriAttrib>,
    a: Point,
    b: Point,
    c: Point,
    inside: Point,
    mat: Material,
) {
    let n = (b - a).cross(c - a);
    let (b, c) = if n.dot(a - inside) < 0.0 { (c, b) } else { (b, c) };
    geoms.push(TriGeom { p0: a, p1: b, p2: c });
    attribs.push(TriAttrib::flat(mat));
}

/// Closed upright triangular prism: equilateral cross-section of side `side` in the x-z
/// plane centred at (`cx`, `cz`) with one apex pointing towards +z (the camera), extruded
/// over y in [`y0`, `y1`].
#[allow(clippy::too_many_arguments)]
fn push_prism(
    geoms: &mut Vec<TriGeom>,
    attribs: &mut Vec<TriAttrib>,
    cx: f64,
    cz: f64,
    side: f64,
    y0: f64,
    y1: f64,
    mat: Material,
) {
    let r = side / 3f64.sqrt(); // circumradius
    let xz: [(f64, f64); 3] = std::array::from_fn(|i| {
        let a = std::f64::consts::FRAC_PI_2 + i as f64 * 2.0 * std::f64::consts::PI / 3.0;
        (cx + r * a.cos(), cz + r * a.sin())
    });
    let inside = Point::new(cx, 0.5 * (y0 + y1), cz);
    let v = |i: usize, y: f64| Point::new(xz[i].0, y, xz[i].1);
    for i in 0..3 {
        let j = (i + 1) % 3;
        push_tri_outward(geoms, attribs, v(i, y0), v(j, y0), v(j, y1), inside, mat);
        push_tri_outward(geoms, attribs, v(i, y0), v(j, y1), v(i, y1), inside, mat);
    }
    push_tri_outward(geoms, attribs, v(0, y0), v(1, y0), v(2, y0), inside, mat);
    push_tri_outward(geoms, attribs, v(0, y1), v(1, y1), v(2, y1), inside, mat);
}

/// Hour of the playground's default sun and sky (see `sky::sun_sky`): late afternoon.
pub const PLAYGROUND_HOUR: f64 = 16.4;

/// Interactive playground: a pyramid of glass, metal, matte and glowing balls on a plinth
/// in an open studio, with loose balls around it. Everything round can be grabbed and thrown.
pub fn playground_scene(accel: AccelMode) -> Scene {
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();
    let matte = |r: f64, g: f64, b: f64| Material::Lambertian { albedo: Color::new(r, g, b) };
    let metal = |r: f64, g: f64, b: f64, roughness: f64| Material::Metal { albedo: Color::new(r, g, b), roughness };
    let glass = Material::Dielectric { ior: 1.5, roughness: 0.0, dispersion: 0.0, absorption: [0.0; 3] };
    let lamp = |r: f64, g: f64, b: f64| Material::Emissive { color: Color::new(r, g, b) };
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-14.0, 0.0, -14.0),
        Point::new(-14.0, 0.0, 14.0),
        Point::new(14.0, 0.0, 14.0),
        Point::new(14.0, 0.0, -14.0),
        matte(0.42, 0.42, 0.45),
    );
    let mut block = |lo: [f64; 3], hi: [f64; 3], m: Material| {
        push_box(&mut geoms, &mut attribs, Point::new(lo[0], lo[1], lo[2]), Point::new(hi[0], hi[1], hi[2]), m);
    };
    block([-1.5, 0.0, -1.5], [1.5, 0.35, 1.5], matte(0.75, 0.73, 0.7));
    // Low walls keep thrown balls on stage.
    block([-6.0, 0.0, -5.2], [6.0, 1.1, -5.0], matte(0.62, 0.2, 0.16));
    block([-6.2, 0.0, -5.2], [-6.0, 0.55, 4.0], matte(0.75, 0.73, 0.7));
    block([6.0, 0.0, -5.2], [6.2, 0.55, 4.0], matte(0.75, 0.73, 0.7));

    let mut spheres = Vec::new();
    let mut ball = |x: f64, y: f64, z: f64, radius: f64, material: Material| {
        spheres.push(Sphere { center: Point::new(x, y, z), radius, material });
    };
    // Square pyramid: each layer sits in the hollows of the one below.
    let r = 0.3;
    let palette = [
        metal(1.0, 0.78, 0.34, 0.08),
        glass,
        matte(0.85, 0.16, 0.12),
        metal(0.95, 0.95, 0.97, 0.0),
        matte(0.12, 0.35, 0.8),
        glass,
        metal(0.95, 0.6, 0.45, 0.2),
        matte(0.95, 0.65, 0.1),
    ];
    let mut k = 0;
    for layer in 0..4 {
        let n = 4 - layer;
        for i in 0..n {
            for j in 0..n {
                let off = |a: usize| (a as f64 - (n as f64 - 1.0) * 0.5) * 2.0 * r;
                let y = 0.35 + r + layer as f64 * r * std::f64::consts::SQRT_2;
                let m = if layer == 3 { lamp(9.0, 6.5, 3.6) } else { palette[(k * 5 + layer) % palette.len()] };
                ball(off(i), y, off(j), r, m);
                k += 1;
            }
        }
    }
    ball(-3.1, 0.75, 0.4, 0.75, metal(0.95, 0.95, 0.97, 0.0));
    ball(3.0, 0.6, 0.9, 0.6, glass);
    ball(2.1, 0.3, 2.3, 0.3, lamp(2.0, 5.0, 9.0));
    ball(-1.6, 0.25, 2.6, 0.25, matte(0.15, 0.65, 0.35));
    ball(-2.3, 0.3, 2.0, 0.3, metal(1.0, 0.78, 0.34, 0.25));
    ball(0.4, 0.22, 2.9, 0.22, matte(0.9, 0.9, 0.9));
    ball(4.2, 0.35, -1.6, 0.35, lamp(8.0, 2.2, 5.0));
    ball(-4.4, 0.4, -2.0, 0.4, matte(0.6, 0.2, 0.7));

    use crate::rigid::{Pose, Rotation};
    use crate::shapes::{rounded_cube, torus, torus_knot};
    let place = |x: f64, y: f64, z: f64, axis: Vec3, degrees: f64| Pose {
        pos: Point::new(x, y, z),
        rot: Rotation::about(axis, degrees.to_radians()),
    };
    let (up, side) = (Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
    let cube = |m: Material| rounded_cube(0.25, 0.05, m);
    Scene::with_prims(spheres, geoms, attribs, Vec::new(), Vec::new(), true, AccelMode::None)
        .with_prop(torus_knot(0.46, 0.092, metal(1.0, 0.71, 0.29, 0.12)), place(1.15, 0.5315, 3.0, side, 80.0))
        .with_prop(torus(0.5, 0.09, glass), place(2.1, 0.09, 2.3, up, 0.0))
        .with_prop(cube(matte(0.1, 0.5, 0.55)), place(-0.95, 0.25, 3.55, up, 24.0))
        .with_prop(cube(matte(0.93, 0.9, 0.84)), place(-0.3, 0.25, 3.75, up, 4.0))
        .with_prop(cube(metal(0.95, 0.6, 0.45, 0.2)), place(-0.6, 0.75, 3.65, up, 40.0))
        .rebuilt(accel)
}

pub fn playground_camera(aspect: f64) -> Camera {
    Camera::new(Vec3::new(3.0, 1.75, 7.6), Vec3::new(-0.1, 1.05, 0.0), 36.0, aspect, 0.0)
}

/// Dispersion showcase: an upright SF11 flint-glass prism (n_d = 1.785, Cauchy B = 0.016 µm²,
/// i.e. n_F − n_C ≈ 0.0305 like the real glass) and a glass ball of the same flint in front of
/// a dark wall with thin, bright light strips. Seen through the glass each white strip is
/// spread into a spectrum, and the strips cast caustics with coloured fringes. Renders
/// spectrally (see `spectral`).
pub fn prism_scene(accel: AccelMode) -> Scene {
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();
    let floor = Material::Lambertian { albedo: Color::new(0.5, 0.5, 0.5) };
    let wall = Material::Lambertian { albedo: Color::new(0.12, 0.12, 0.13) };
    let flint = Material::Dielectric { ior: 1.785, roughness: 0.0, dispersion: 0.016, absorption: [0.0; 3] };
    let strip = Material::Emissive { color: Color::new(8.0, 8.0, 8.0) };
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-8.0, 0.0, -2.5),
        Point::new(-8.0, 0.0, 6.0),
        Point::new(8.0, 0.0, 6.0),
        Point::new(8.0, 0.0, -2.5),
        floor,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-8.0, 0.0, -2.5),
        Point::new(8.0, 0.0, -2.5),
        Point::new(8.0, 5.0, -2.5),
        Point::new(-8.0, 5.0, -2.5),
        wall,
    );
    // Seven thin vertical light strips just in front of the back wall.
    for i in 0..7 {
        let x = -1.8 + 0.6 * i as f64;
        push_quad(
            &mut geoms,
            &mut attribs,
            Point::new(x - 0.03, 0.15, -2.45),
            Point::new(x + 0.03, 0.15, -2.45),
            Point::new(x + 0.03, 2.6, -2.45),
            Point::new(x - 0.03, 2.6, -2.45),
            strip,
        );
    }
    push_prism(&mut geoms, &mut attribs, -0.75, 0.2, 0.9, 0.0, 1.5, flint);
    let spheres = vec![
        Sphere { center: Point::new(0.85, 0.55, 0.3), radius: 0.55, material: flint },
        // Dim fill high above so the floor and objects read.
        Sphere {
            center: Point::new(0.0, 9.0, 4.0),
            radius: 2.0,
            material: Material::Emissive { color: Color::new(0.25, 0.25, 0.28) },
        },
    ];
    Scene::with_prims(spheres, geoms, attribs, Vec::new(), Vec::new(), false, accel)
}

pub fn prism_camera(aspect: f64) -> Camera {
    Camera::new(Vec3::new(0.0, 1.15, 4.3), Vec3::new(0.0, 0.75, 0.0), 38.0, aspect, 0.0)
}

/// Tinted-glass test scene (spheres and a triangle box with interior absorption over a
/// floor, sphere light + sky); used by the CPU/GPU parity tests.
#[cfg(all(test, feature = "gpu"))]
pub(crate) fn tinted_glass_test_scene(accel: AccelMode) -> Scene {
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();
    let floor = Material::Lambertian { albedo: Color::new(0.7, 0.7, 0.7) };
    let amber = Material::Dielectric { ior: 1.5, roughness: 0.0, dispersion: 0.0, absorption: [0.1, 0.6, 1.6] };
    let teal = Material::Dielectric { ior: 1.45, roughness: 0.15, dispersion: 0.0, absorption: [1.4, 0.3, 0.5] };
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-4.0, 0.0, -4.0),
        Point::new(-4.0, 0.0, 4.0),
        Point::new(4.0, 0.0, 4.0),
        Point::new(4.0, 0.0, -4.0),
        floor,
    );
    push_box(&mut geoms, &mut attribs, Point::new(0.3, 0.0, -0.6), Point::new(1.3, 1.2, 0.4), teal);
    let spheres = vec![
        Sphere { center: Point::new(-0.8, 0.7, 0.0), radius: 0.7, material: amber },
        Sphere {
            center: Point::new(-1.5, 3.5, 2.0),
            radius: 0.5,
            material: Material::Emissive { color: Color::new(12.0, 12.0, 12.0) },
        },
    ];
    Scene::with_prims(spheres, geoms, attribs, Vec::new(), Vec::new(), true, accel)
}

#[cfg(all(test, feature = "gpu"))]
pub(crate) fn tinted_glass_test_camera(aspect: f64) -> Camera {
    Camera::new(Vec3::new(0.0, 1.6, 4.5), Vec3::new(0.0, 0.6, 0.0), 40.0, aspect, 0.0)
}

/// Classic Cornell box built from triangles using the published Cornell Program of
/// Computer Graphics dataset (555×548.8×559.2 mm room, two boxes, ceiling quad area light).
pub fn cornell_mesh_scene(accel: AccelMode) -> Scene {
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();

    let white = Material::Lambertian {
        albedo: Color::new(0.725, 0.71, 0.68),
    };
    let red = Material::Lambertian {
        albedo: Color::new(0.63, 0.065, 0.05),
    };
    let green = Material::Lambertian {
        albedo: Color::new(0.14, 0.45, 0.091),
    };
    let light = Material::Emissive {
        color: Color::new(17.0, 12.0, 4.0),
    };

    // Floor (y = 0, normal +Y)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(552.8, 0.0, 0.0),
        Point::new(0.0, 0.0, 0.0),
        Point::new(0.0, 0.0, 559.2),
        Point::new(549.6, 0.0, 559.2),
        white,
    );

    // Ceiling (y = 548.8, normal -Y), split around the quad light opening [213..343] x [227..332]
    // so there is zero z-fighting with the emissive quad.
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(556.0, 548.8, 0.0),
        Point::new(556.0, 548.8, 227.0),
        Point::new(0.0, 548.8, 227.0),
        Point::new(0.0, 548.8, 0.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(556.0, 548.8, 332.0),
        Point::new(556.0, 548.8, 559.2),
        Point::new(0.0, 548.8, 559.2),
        Point::new(0.0, 548.8, 332.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(556.0, 548.8, 227.0),
        Point::new(556.0, 548.8, 332.0),
        Point::new(343.0, 548.8, 332.0),
        Point::new(343.0, 548.8, 227.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(213.0, 548.8, 227.0),
        Point::new(213.0, 548.8, 332.0),
        Point::new(0.0, 548.8, 332.0),
        Point::new(0.0, 548.8, 227.0),
        white,
    );

    // Ceiling area light (y = 548.8, normal -Y pointing into the box for Mitsuba area emitter)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(343.0, 548.8, 227.0),
        Point::new(343.0, 548.8, 332.0),
        Point::new(213.0, 548.8, 332.0),
        Point::new(213.0, 548.8, 227.0),
        light,
    );

    // Back wall (z = 559.2, normal -Z)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(549.6, 0.0, 559.2),
        Point::new(0.0, 0.0, 559.2),
        Point::new(0.0, 548.8, 559.2),
        Point::new(556.0, 548.8, 559.2),
        white,
    );

    // Right wall (x = 0, green)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(0.0, 0.0, 559.2),
        Point::new(0.0, 0.0, 0.0),
        Point::new(0.0, 548.8, 0.0),
        Point::new(0.0, 548.8, 559.2),
        green,
    );

    // Left wall (x ~ 555, red)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(552.8, 0.0, 0.0),
        Point::new(549.6, 0.0, 559.2),
        Point::new(556.0, 548.8, 559.2),
        Point::new(556.0, 548.8, 0.0),
        red,
    );

    // Short box (right side in camera view)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(130.0, 165.0, 65.0),
        Point::new(82.0, 165.0, 225.0),
        Point::new(240.0, 165.0, 272.0),
        Point::new(290.0, 165.0, 114.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(290.0, 0.0, 114.0),
        Point::new(290.0, 165.0, 114.0),
        Point::new(240.0, 165.0, 272.0),
        Point::new(240.0, 0.0, 272.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(130.0, 0.0, 65.0),
        Point::new(130.0, 165.0, 65.0),
        Point::new(290.0, 165.0, 114.0),
        Point::new(290.0, 0.0, 114.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(82.0, 0.0, 225.0),
        Point::new(82.0, 165.0, 225.0),
        Point::new(130.0, 165.0, 65.0),
        Point::new(130.0, 0.0, 65.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(240.0, 0.0, 272.0),
        Point::new(240.0, 165.0, 272.0),
        Point::new(82.0, 165.0, 225.0),
        Point::new(82.0, 0.0, 225.0),
        white,
    );

    // Tall box (left side in camera view)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(423.0, 330.0, 247.0),
        Point::new(265.0, 330.0, 296.0),
        Point::new(314.0, 330.0, 456.0),
        Point::new(472.0, 330.0, 406.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(423.0, 0.0, 247.0),
        Point::new(423.0, 330.0, 247.0),
        Point::new(472.0, 330.0, 406.0),
        Point::new(472.0, 0.0, 406.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(472.0, 0.0, 406.0),
        Point::new(472.0, 330.0, 406.0),
        Point::new(314.0, 330.0, 456.0),
        Point::new(314.0, 0.0, 456.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(314.0, 0.0, 456.0),
        Point::new(314.0, 330.0, 456.0),
        Point::new(265.0, 330.0, 296.0),
        Point::new(265.0, 0.0, 296.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(265.0, 0.0, 296.0),
        Point::new(265.0, 330.0, 296.0),
        Point::new(423.0, 330.0, 247.0),
        Point::new(423.0, 0.0, 247.0),
        white,
    );

    Scene::with_prims(Vec::new(), geoms, attribs, Vec::new(), Vec::new(), false, accel)
}

pub fn cornell_mesh_camera(aspect: f64) -> Camera {
    let vfov_deg = 2.0 * (0.025f64 / (2.0 * 0.035)).atan().to_degrees();
    Camera::new(
        Vec3::new(278.0, 273.0, -800.0),
        Vec3::new(278.0, 273.0, 0.0),
        vfov_deg,
        aspect,
        0.0,
    )
}

pub fn diffuse_env_scene(accel: AccelMode) -> Scene {
    let spheres = vec![Sphere {
        center: Vec3::new(0.0, 0.0, 0.0),
        radius: 1.0,
        material: Material::Lambertian {
            albedo: Color::new(0.7, 0.7, 0.7),
        },
    }];
    Scene::with_accel(spheres, false, accel)
}

pub fn diffuse_env_camera(aspect: f64) -> Camera {
    Camera::new(
        Vec3::new(0.0, 0.0, 3.6),
        Vec3::new(0.0, 0.0, 0.0),
        40.0,
        aspect,
        0.0,
    )
}

pub fn materials_scene(accel: AccelMode) -> Scene {
    let mut spheres = vec![Sphere {
        center: Vec3::new(0.0, -1000.0, 0.0),
        radius: 1000.0,
        material: Material::Lambertian {
            albedo: Color::new(0.35, 0.35, 0.38),
        },
    }];

    let xs = [-3.25, -1.95, -0.65, 0.65, 1.95, 3.25];
    let metal_rough = [0.0, 0.12, 0.25, 0.42, 0.65, 0.9];
    let glass_rough = [0.0, 0.08, 0.18, 0.32, 0.50, 0.75];

    for (&x, &r) in xs.iter().zip(metal_rough.iter()) {
        spheres.push(Sphere {
            center: Vec3::new(x, 0.55, -0.8),
            radius: 0.55,
            material: Material::Metal {
                albedo: Color::new(0.95, 0.72, 0.44),
                roughness: r,
            },
        });
    }
    for (&x, &r) in xs.iter().zip(glass_rough.iter()) {
        spheres.push(Sphere {
            center: Vec3::new(x, 0.55, 0.85),
            radius: 0.55,
            material: Material::Dielectric {
                ior: 1.5,
                roughness: r,
                dispersion: 0.0,
                absorption: [0.0; 3],
            },
        });
    }

    Scene::with_accel(spheres, true, accel)
}

pub fn materials_camera(aspect: f64) -> Camera {
    Camera::new(
        Vec3::new(0.0, 2.8, 8.4),
        Vec3::new(0.0, 0.65, 0.0),
        34.0,
        aspect,
        0.0,
    )
}

pub(crate) fn restir_handles_material(mat: Material) -> bool {
    match mat {
        Material::Lambertian { .. } => true,
        Material::Metal { roughness, .. } => roughness >= 0.35,
        Material::Dielectric { .. } | Material::Emissive { .. } => false,
    }
}

/// Built-in ReSTIR DI showcase scene: an architectural night courtyard / colonnade
/// lit by several hundred small emissive spheres and quad panels of varied colors.
pub fn many_lights_scene(accel: AccelMode) -> Scene {
    let mut rng = Rng::new(4040);
    let mut spheres = Vec::new();
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();

    let floor_mat = Material::Lambertian {
        albedo: Color::new(0.36, 0.37, 0.41),
    };
    let wall_mat = Material::Lambertian {
        albedo: Color::new(0.28, 0.29, 0.33),
    };
    let pillar_mat = Material::Lambertian {
        albedo: Color::new(0.46, 0.45, 0.44),
    };
    let metal_mat = Material::Metal {
        albedo: Color::new(0.75, 0.72, 0.68),
        roughness: 0.38,
    };

    // Floor (y = 0)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-16.0, 0.0, 18.0),
        Point::new(16.0, 0.0, 18.0),
        Point::new(16.0, 0.0, -18.0),
        Point::new(-16.0, 0.0, -18.0),
        floor_mat,
    );

    // Back wall (z = -18), left wall (x = -15), right wall (x = 15)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-15.0, 0.0, -18.0),
        Point::new(15.0, 0.0, -18.0),
        Point::new(15.0, 9.5, -18.0),
        Point::new(-15.0, 9.5, -18.0),
        wall_mat,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-15.0, 0.0, 18.0),
        Point::new(-15.0, 0.0, -18.0),
        Point::new(-15.0, 9.5, -18.0),
        Point::new(-15.0, 9.5, 18.0),
        wall_mat,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(15.0, 0.0, -18.0),
        Point::new(15.0, 0.0, 18.0),
        Point::new(15.0, 9.5, 18.0),
        Point::new(15.0, 9.5, -18.0),
        wall_mat,
    );

    // Colonnade pillars along x = -7.5 and x = 7.5
    let pillar_zs = [-14.0, -8.0, -2.0, 4.0, 10.0];
    for &pz in &pillar_zs {
        for &px in &[-7.5, 7.5] {
            push_box(
                &mut geoms,
                &mut attribs,
                Point::new(px - 0.55, 0.0, pz - 0.55),
                Point::new(px + 0.55, 7.5, pz + 0.55),
                pillar_mat,
            );
        }
    }

    // Crossbeams spanning between left and right colonnade pillars
    for &pz in &pillar_zs {
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(-8.05, 7.5, pz - 0.45),
            Point::new(8.05, 8.2, pz + 0.45),
            pillar_mat,
        );
    }

    // Central plinths and hero objects (matte, metal, glass)
    let plinth_zs = [-10.0, -4.0, 2.0, 8.0];
    for (idx, &pz) in plinth_zs.iter().enumerate() {
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(-1.1, 0.0, pz - 1.1),
            Point::new(1.1, 0.85, pz + 1.1),
            if idx % 2 == 0 { pillar_mat } else { metal_mat },
        );
        let obj_mat = match idx % 3 {
            0 => Material::Metal {
                albedo: Color::new(0.92, 0.74, 0.46),
                roughness: 0.16,
            },
            1 => Material::Dielectric {
                ior: 1.5,
                roughness: 0.02,
                dispersion: 0.0,
                absorption: [0.0; 3],
            },
            _ => Material::Lambertian {
                albedo: Color::new(0.75, 0.73, 0.70),
            },
        };
        spheres.push(Sphere {
            center: Point::new(0.0, 1.55, pz),
            radius: 0.7,
            material: obj_mat,
        });
    }

    // Covered side arcade roofs (y = 4.8..5.15) + bay partition baffles so side lights are locally occluded
    for &sign in &[-1.0, 1.0] {
        let (x0, x1) = if sign < 0.0 {
            (-14.95, -7.85)
        } else {
            (7.85, 14.95)
        };
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(x0, 4.8, -17.5),
            Point::new(x1, 5.15, 15.5),
            wall_mat,
        );
    }
    for &pz in &[-12.5, -6.5, -0.5, 5.5, 11.5] {
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(-14.95, 0.0, pz - 0.22),
            Point::new(-8.1, 4.8, pz + 0.22),
            pillar_mat,
        );
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(8.1, 0.0, pz - 0.22),
            Point::new(14.95, 4.8, pz + 0.22),
            metal_mat,
        );
    }

    let palette = [
        Color::new(24.0, 14.0, 4.5),  // warm amber
        Color::new(4.0, 18.0, 24.0),  // cyan
        Color::new(24.0, 5.0, 13.0),  // magenta
        Color::new(6.0, 22.0, 10.0),  // emerald
        Color::new(26.0, 9.0, 5.5),   // coral
        Color::new(14.0, 10.0, 26.0), // violet
        Color::new(22.0, 20.0, 16.0), // warm white
        Color::new(25.0, 19.0, 4.0),  // gold
    ];

    // 1) Emissive quads kept >= 0.35m from adjacent diffuse surfaces to avoid 1/d^2 singularities:
    // Back wall marquee grid: 10 cols x 4 rows = 40 quads (80 tris)
    for row in 0..4 {
        for col in 0..10 {
            let cx = -12.8 + col as f64 * 2.84;
            let cy = 1.2 + row as f64 * 1.9;
            let hw = 0.28 + 0.14 * rng.next_f64();
            let hh = 0.20 + 0.12 * rng.next_f64();
            let c = palette[(row * 10 + col) % palette.len()] * (0.7 + 0.6 * rng.next_f64());
            push_quad(
                &mut geoms,
                &mut attribs,
                Point::new(cx - hw, cy - hh, -17.35),
                Point::new(cx + hw, cy - hh, -17.35),
                Point::new(cx + hw, cy + hh, -17.35),
                Point::new(cx - hw, cy + hh, -17.35),
                Material::Emissive { color: c },
            );
        }
    }

    // Left and right alcove signage panels (5 bays x 3 cols x 3 tiers x 2 sides = 90 quads = 180 tris)
    for side in 0..2 {
        let wx = if side == 0 { -14.35 } else { 14.35 };
        for bay in 0..5 {
            let bay_z0 = -15.5 + bay as f64 * 6.0;
            for sub in 0..3 {
                let cz = bay_z0 + (sub as f64 - 1.0) * 1.5;
                for tier in 0..3 {
                    let cy = match tier {
                        0 => 1.35,
                        1 => 3.25,
                        _ => 6.35,
                    };
                    let hz = 0.24 + 0.10 * rng.next_f64();
                    let hh = 0.16 + 0.10 * rng.next_f64();
                    let c = palette[(side * 5 + bay * 7 + sub + tier * 3) % palette.len()]
                        * (0.8 + 0.7 * rng.next_f64());
                    if side == 0 {
                        push_quad(
                            &mut geoms,
                            &mut attribs,
                            Point::new(wx, cy - hh, cz + hz),
                            Point::new(wx, cy - hh, cz - hz),
                            Point::new(wx, cy + hh, cz - hz),
                            Point::new(wx, cy + hh, cz + hz),
                            Material::Emissive { color: c },
                        );
                    } else {
                        push_quad(
                            &mut geoms,
                            &mut attribs,
                            Point::new(wx, cy - hh, cz - hz),
                            Point::new(wx, cy - hh, cz + hz),
                            Point::new(wx, cy + hh, cz + hz),
                            Point::new(wx, cy + hh, cz - hz),
                            Material::Emissive { color: c },
                        );
                    }
                }
            }
        }
    }

    // Raised walkway lantern signs (24 quads = 48 tris) above low matte bollards
    for i in 0..12 {
        let cz = -15.5 + i as f64 * 2.8;
        for &cx in &[-4.4, 4.4] {
            push_box(
                &mut geoms,
                &mut attribs,
                Point::new(cx - 0.16, 0.0, cz - 0.16),
                Point::new(cx + 0.16, 0.42, cz + 0.16),
                pillar_mat,
            );
            let c = palette[(i + if cx > 0.0 { 3 } else { 0 }) % palette.len()] * 0.9;
            push_quad(
                &mut geoms,
                &mut attribs,
                Point::new(cx - 0.18, 0.72, cz),
                Point::new(cx + 0.18, 0.72, cz),
                Point::new(cx + 0.18, 1.06, cz),
                Point::new(cx - 0.18, 1.06, cz),
                Material::Emissive { color: c },
            );
        }
    }

    // 2) Emissive spheres (~240 small spheres):
    // Catenary string lights across the courtyard
    for (row_idx, &pz) in [-14.0, -11.0, -8.0, -5.0, -2.0, 1.0, 4.0, 7.0, 10.0]
        .iter()
        .enumerate()
    {
        for k in 0..12 {
            let frac = (k as f64 + 0.5) / 12.0;
            let x = -6.6 + frac * 13.2;
            let sag = 1.4 * 4.0 * frac * (1.0 - frac);
            let y = 5.4 - sag + 0.15 * (rng.next_f64() - 0.5);
            let z = pz + 0.25 * (rng.next_f64() - 0.5);
            let c = palette[(row_idx * 3 + k) % palette.len()] * (0.85 + 0.5 * rng.next_f64());
            spheres.push(Sphere {
                center: Point::new(x, y, z),
                radius: 0.11,
                material: Material::Emissive { color: c },
            });
        }
    }

    // Low bollard & floating lantern orbs distributed around the courtyard and aisles
    for k in 0..132 {
        let lane = k % 4;
        let x = match lane {
            0 => -13.2 + 3.2 * rng.next_f64(),
            1 => -5.8 + 3.2 * rng.next_f64(),
            2 => 2.6 + 3.2 * rng.next_f64(),
            _ => 10.0 + 3.2 * rng.next_f64(),
        };
        let mut z = -16.5 + 31.0 * rng.next_f64();
        let mut y_final = 0.75 + 2.8 * rng.next_f64();
        if lane == 0 || lane == 3 {
            for &pz in &[-12.5, -6.5, -0.5, 5.5, 11.5] {
                if (z - pz).abs() < 0.75 {
                    z = pz + if z >= pz { 0.85 } else { -0.85 };
                }
            }
            if y_final > 4.2 {
                y_final = 4.2;
            }
        }
        let r = 0.085 + 0.04 * rng.next_f64();
        let c = palette[k % palette.len()] * (0.8 + 0.6 * rng.next_f64());
        spheres.push(Sphere {
            center: Point::new(x, y_final, z),
            radius: r,
            material: Material::Emissive { color: c },
        });
    }

    Scene::with_prims(spheres, geoms, attribs, Vec::new(), Vec::new(), false, accel)
}

pub fn many_lights_camera(aspect: f64) -> Camera {
    Camera::new(
        Vec3::new(0.0, 4.1, 16.2),
        Vec3::new(0.0, 1.9, -3.0),
        46.0,
        aspect,
        0.0,
    )
}

// ---------------------------------------------------------------------------
// JSON scene file loader (`--scene-file path`)
// ---------------------------------------------------------------------------

pub struct LoadedSceneFile {
    pub scene: Scene,
    pub camera: Camera,
    pub env_path: Option<String>,
    pub env_intensity: f64,
    pub exposure_ev: Option<f64>,
}

pub struct LoadedSceneData {
    pub scene: Scene,
    pub camera: Camera,
    pub env: Option<Arc<EnvMap>>,
    pub env_path: Option<String>,
    pub env_intensity: f64,
    pub exposure_ev: Option<f64>,
}

pub(crate) fn parse_material_json(v: &JsonValue) -> Result<Material, String> {
    let mtype = v
        .get("type")
        .ok_or("material missing 'type'")?
        .as_str()?;
    match mtype {
        "lambertian" | "diffuse" => {
            let a = v
                .get("albedo")
                .ok_or("lambertian missing 'albedo'")?
                .as_vec3()?;
            Ok(Material::Lambertian {
                albedo: Color::new(a[0], a[1], a[2]),
            })
        }
        "metal" => {
            let a = v
                .get("albedo")
                .ok_or("metal missing 'albedo'")?
                .as_vec3()?;
            let roughness = v.get("roughness").map_or(Ok(0.0), |r| r.as_f64())?;
            Ok(Material::Metal {
                albedo: Color::new(a[0], a[1], a[2]),
                roughness,
            })
        }
        "dielectric" | "glass" => {
            let ior = v.get("ior").map_or(Ok(1.5), |x| x.as_f64())?;
            let roughness = v.get("roughness").map_or(Ok(0.0), |r| r.as_f64())?;
            let mut ior = ior;
            let mut dispersion = v.get("dispersion").map_or(Ok(0.0), |d| d.as_f64())?.max(0.0) as f32;
            // Real glass data: "sellmeier": {"b": [B1, B2, B3], "c": [C1, C2, C3]} (C in µm²),
            // fitted to the two-term Cauchy form the renderer uses (overrides ior/dispersion).
            if let Some(sm) = v.get("sellmeier") {
                let b = sm.get("b").ok_or("sellmeier needs \"b\"")?.as_vec3()?;
                let c = sm.get("c").ok_or("sellmeier needs \"c\"")?.as_vec3()?;
                let (n_d, b_cauchy, _err) = crate::spectral::cauchy_from_sellmeier(b, c);
                ior = n_d;
                dispersion = b_cauchy.max(0.0) as f32;
            }
            // Interior absorption σa per unit length (RGB), e.g. "absorption": [0.0, 0.4, 1.2].
            let absorption = match v.get("absorption") {
                Some(a) => {
                    let a = a.as_vec3()?;
                    [a[0].max(0.0) as f32, a[1].max(0.0) as f32, a[2].max(0.0) as f32]
                }
                None => [0.0; 3],
            };
            Ok(Material::Dielectric { ior, roughness, dispersion, absorption })
        }
        "emissive" => {
            let c = v
                .get("color")
                .ok_or("emissive missing 'color'")?
                .as_vec3()?;
            Ok(Material::Emissive {
                color: Color::new(c[0], c[1], c[2]),
            })
        }
        other => Err(format!("unknown material type {other:?}")),
    }
}

fn resolve_asset_path(base_dir: &Path, rel: &str) -> std::path::PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() || p.exists() {
        return p.to_path_buf();
    }
    base_dir.join(p)
}

/// Normalize a path relative to `base_dir` without touching the filesystem.
fn join_normalized(base_dir: &Path, rel: &str) -> std::path::PathBuf {
    let rel_p = Path::new(rel);
    let combined = if rel_p.is_absolute() {
        rel_p.to_path_buf()
    } else {
        base_dir.join(rel_p)
    };
    let mut out = std::path::PathBuf::new();
    for comp in combined.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push(comp);
                }
            }
            c => out.push(c),
        }
    }
    out
}

/// Load a scene description JSON file (`--scene-file path`).
pub fn load_scene_file(
    path: &Path,
    aspect: f64,
    accel: AccelMode,
) -> Result<LoadedSceneFile, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read scene file {}: {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let loaded = load_scene_from_bytes_inner(&text, base_dir, aspect, accel, false, &mut |p| {
        let resolved = if p.exists() {
            p.to_path_buf()
        } else {
            resolve_asset_path(base_dir, &p.to_string_lossy())
        };
        if resolved.exists() {
            std::fs::read(&resolved)
                .map(Some)
                .map_err(|e| format!("failed to read {}: {e}", resolved.display()))
        } else {
            Ok(None)
        }
    })?;
    let env_path = loaded
        .env_path
        .map(|rel| resolve_asset_path(base_dir, &rel).to_string_lossy().into_owned());
    Ok(LoadedSceneFile {
        scene: loaded.scene,
        camera: loaded.camera,
        env_path,
        env_intensity: loaded.env_intensity,
        exposure_ev: loaded.exposure_ev,
    })
}

/// A presentable scene for a single model (e.g. a glTF file dropped onto the web demo): the
/// mesh, a large matte ground just below it, and a camera framing its bounding box from the
/// front-right. Lighting comes from the environment the caller attaches.
pub fn showcase_scene_from_mesh(
    mesh: crate::obj::ObjMesh,
    aspect: f64,
    accel: AccelMode,
) -> Result<(Scene, Camera), String> {
    let (lo, hi) = crate::gltf::mesh_bounds(&mesh).ok_or("model contains no triangles")?;
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(1e-4);
    let vfov = 32.0f64;
    // Fit the bounding sphere vertically (and horizontally for narrow viewports).
    let half_v = (vfov.to_radians() * 0.5).tan();
    let half = half_v.min(half_v * aspect);
    let distance = radius / (half.atan().sin()) * 1.12;
    let dir = Vec3::new(0.55, 0.32, 1.0).unit();
    let camera = Camera::new(center + dir * distance, center, vfov, aspect, 0.0);

    let mut tri_geoms = Vec::with_capacity(mesh.triangles.len());
    let mut tri_attribs = Vec::with_capacity(mesh.triangles.len());
    for t in mesh.triangles {
        tri_geoms.push(TriGeom { p0: t.p0, p1: t.p1, p2: t.p2 });
        tri_attribs.push(TriAttrib {
            n0: t.n0,
            n1: t.n1,
            n2: t.n2,
            uv0: t.uv0,
            uv1: t.uv1,
            uv2: t.uv2,
            material: t.material,
            tex_id: t.tex_id.map_or(NO_TEX, |i| i as u32),
            has_alpha: t.has_alpha,
        });
    }
    // Ground: a huge sphere whose top touches the model's lowest point (radius relative to
    // the model so f32 precision stays fine for tiny and huge models alike).
    let ground_r = radius * 400.0;
    let spheres = vec![Sphere {
        center: Point::new(center.x, lo.y - ground_r, center.z),
        radius: ground_r,
        material: Material::Lambertian { albedo: Color::new(0.55, 0.55, 0.57) },
    }];
    let bumps = mesh.texture_bumps;
    let scene = Scene::with_prims(
        spheres,
        tri_geoms,
        tri_attribs,
        mesh.textures,
        mesh.texture_paths,
        true,
        accel,
    )
    .with_texture_bumps(bumps);
    Ok((scene, camera))
}

/// Load a scene from JSON text + a caller-provided asset byte loader (no filesystem access).
pub fn load_scene_from_bytes<F>(
    json_text: &str,
    base_dir: &Path,
    aspect: f64,
    accel: AccelMode,
    mut load_asset: F,
) -> Result<LoadedSceneData, String>
where
    F: FnMut(&Path) -> Result<Option<Vec<u8>>, String>,
{
    load_scene_from_bytes_inner(json_text, base_dir, aspect, accel, true, &mut load_asset)
}

type AssetLoader<'a> = dyn FnMut(&Path) -> Result<Option<Vec<u8>>, String> + 'a;

fn append<T>(all: &mut Vec<T>, new: Vec<T>) {
    if all.is_empty() {
        *all = new;
    } else {
        all.extend(new);
    }
}

fn load_scene_from_bytes_inner(
    text: &str,
    base_dir: &Path,
    aspect: f64,
    accel: AccelMode,
    load_env_bytes: bool,
    load_asset: &mut AssetLoader<'_>,
) -> Result<LoadedSceneData, String> {
    let root = parse_json(text)?;

    let sky = root.get("sky").map_or(Ok(true), |v| v.as_bool())?;
    let env_intensity = root
        .get("env_intensity")
        .map_or(Ok(1.0), |v| v.as_f64())?;
    let exposure_ev = match root.get("exposure_ev") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_f64()?),
    };
    let env_path = match root.get("env") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_str()?.to_string()),
    };
    let env = if load_env_bytes {
        if let Some(ref rel) = env_path {
            let resolved = join_normalized(base_dir, rel);
            let bytes = load_asset(&resolved)?
                .ok_or_else(|| format!("missing HDR env asset {}", resolved.display()))?;
            Some(Arc::new(EnvMap::parse_hdr(&bytes)?))
        } else {
            None
        }
    } else {
        None
    };

    let cam_obj = root.get("camera").ok_or("scene file missing 'camera'")?;
    let from = cam_obj.get("from").ok_or("camera missing 'from'")?.as_vec3()?;
    let at = cam_obj.get("at").ok_or("camera missing 'at'")?.as_vec3()?;
    let vfov = match cam_obj.get("vfov").or_else(|| cam_obj.get("vfov_deg")) {
        Some(v) => v.as_f64()?,
        None => 40.0,
    };
    let aperture = cam_obj.get("aperture").map_or(Ok(0.0), |v| v.as_f64())?;
    let camera = Camera::new(
        Vec3::new(from[0], from[1], from[2]),
        Vec3::new(at[0], at[1], at[2]),
        vfov,
        aspect,
        aperture,
    );

    let mut spheres = Vec::new();
    if let Some(sp_arr) = root.get("spheres") {
        for item in sp_arr.as_array()? {
            let c = item.get("center").ok_or("sphere missing 'center'")?.as_vec3()?;
            let r = item.get("radius").ok_or("sphere missing 'radius'")?.as_f64()?;
            let mat = parse_material_json(item.get("material").ok_or("sphere missing 'material'")?)?;
            spheres.push(Sphere {
                center: Point::new(c[0], c[1], c[2]),
                radius: r,
                material: mat,
            });
        }
    }

    if let Some(sun) = root.get("sun") {
        let dir = sun.get("dir").ok_or("sun missing 'dir'")?.as_vec3()?;
        let col = sun.get("color").ok_or("sun missing 'color'")?.as_vec3()?;
        let dist = sun.get("distance").map_or(Ok(20_000.0), |v| v.as_f64())?;
        let ang_deg = sun.get("radius_deg").map_or(Ok(0.55), |v| v.as_f64())?;
        let d_unit = Vec3::new(dir[0], dir[1], dir[2]).unit();
        let radius = dist * ang_deg.to_radians().tan();
        spheres.push(Sphere {
            center: d_unit * dist,
            radius,
            material: Material::Emissive {
                color: Color::new(col[0], col[1], col[2]),
            },
        });
    }

    let mut tri_geoms = Vec::new();
    let mut tri_attribs = Vec::new();
    let mut textures: Vec<Texture> = Vec::new();
    let mut texture_paths: Vec<String> = Vec::new();
    let mut texture_bumps: Vec<Option<BumpMap>> = Vec::new();

    if let Some(mesh_arr) = root.get("meshes") {
        for item in mesh_arr.as_array()? {
            let obj_rel = item
                .get("obj")
                .or_else(|| item.get("gltf"))
                .ok_or("mesh missing 'obj' (or 'gltf')")?
                .as_str()?;
            let obj_path = join_normalized(base_dir, obj_rel);
            let lower = obj_rel.to_ascii_lowercase();
            let is_gltf = lower.ends_with(".glb") || lower.ends_with(".gltf");
            let mut mesh = if is_gltf {
                let resolved = if load_env_bytes {
                    obj_path.clone()
                } else {
                    resolve_asset_path(base_dir, obj_rel)
                };
                let bytes = load_asset(&resolved)?
                    .ok_or_else(|| format!("missing glTF asset {}", resolved.display()))?;
                let dir = resolved.parent().unwrap_or(base_dir).to_path_buf();
                crate::gltf::parse_gltf(&bytes, &dir, &mut |p| load_asset(p), &[])?
            } else if load_env_bytes {
                let obj_bytes = load_asset(&obj_path)?
                    .ok_or_else(|| format!("missing OBJ asset {}", obj_path.display()))?;
                let obj_dir = obj_path.parent().unwrap_or(base_dir);
                parse_obj_with_assets(&obj_bytes, obj_dir, |p| load_asset(p))?
            } else {
                let resolved = resolve_asset_path(base_dir, obj_rel);
                load_obj(&resolved)?
            };

            let translate = match item.get("translate") {
                Some(v) => {
                    let a = v.as_vec3()?;
                    Vec3::new(a[0], a[1], a[2])
                }
                None => Vec3::default(),
            };
            let rotate_deg = match item.get("rotate_deg") {
                Some(v) => {
                    let a = v.as_vec3()?;
                    Vec3::new(a[0], a[1], a[2])
                }
                None => Vec3::default(),
            };
            let scale = match item.get("scale") {
                Some(JsonValue::Number(s)) => Vec3::new(*s, *s, *s),
                Some(v) => {
                    let a = v.as_vec3()?;
                    Vec3::new(a[0], a[1], a[2])
                }
                None => Vec3::new(1.0, 1.0, 1.0),
            };
            if translate != Vec3::default()
                || rotate_deg != Vec3::default()
                || scale != Vec3::new(1.0, 1.0, 1.0)
            {
                transform_triangles(&mut mesh.triangles, translate, rotate_deg, scale);
            }

            let mat_override = match item.get("material") {
                Some(m) => Some(parse_material_json(m)?),
                None => None,
            };

            let mut skip_mats = std::collections::HashSet::new();
            if let Some(arr) = item.get("skip_materials") {
                for s in arr.as_array()? {
                    skip_mats.insert(s.as_str()?.to_string());
                }
            }
            let mut per_mat_overrides: std::collections::HashMap<String, Material> =
                std::collections::HashMap::new();
            if let Some(obj) = item.get("material_overrides") {
                for (k, v) in obj.as_object()? {
                    per_mat_overrides.insert(k.clone(), parse_material_json(v)?);
                }
            }

            let tex_offset = if mat_override.is_none() {
                let off = textures.len();
                let n_tex = mesh.textures.len();
                textures.extend(mesh.textures);
                texture_paths.extend(mesh.texture_paths);
                // Keep the bump table aligned with `textures`, shifting bump texture ids.
                texture_bumps.resize(off, None);
                if mesh.texture_bumps.is_empty() {
                    texture_bumps.resize(off + n_tex, None);
                } else {
                    texture_bumps.extend(
                        mesh.texture_bumps
                            .into_iter()
                            .map(|b| b.map(|bm| BumpMap { tex: bm.tex + off, ..bm })),
                    );
                }
                off
            } else {
                0
            };

            let mat_names = mesh.material_names;
            let mat_name = |t: &ObjTriangle| t.mat_id.and_then(|id| mat_names.get(id)).map(String::as_str);
            let mut tris = mesh.triangles;
            if !skip_mats.is_empty() {
                tris.retain(|t| !mat_name(t).is_some_and(|n| skip_mats.contains(n)));
            }
            // The first mesh (usually the only one) needs no copying together.
            append(&mut tri_geoms, parallel::collect(tris.len(), |i| {
                let ObjTriangle { p0, p1, p2, .. } = tris[i];
                TriGeom { p0, p1, p2 }
            }));
            append(&mut tri_attribs, parallel::collect(tris.len(), |i| {
                let t = &tris[i];
                let replaced = mat_override.or_else(|| mat_name(t).and_then(|n| per_mat_overrides.get(n).copied()));
                let (material, tex_id, has_alpha) = match replaced {
                    Some(m) => (m, NO_TEX, false),
                    None => (t.material, t.tex_id.map_or(NO_TEX, |id| (id + tex_offset) as u32), t.has_alpha),
                };
                TriAttrib {
                    n0: t.n0,
                    n1: t.n1,
                    n2: t.n2,
                    uv0: t.uv0,
                    uv1: t.uv1,
                    uv2: t.uv2,
                    material,
                    tex_id,
                    has_alpha,
                }
            }));
        }
    }

    let has_bumps = texture_bumps.iter().any(Option::is_some);
    texture_bumps.resize(textures.len(), None);
    let mut scene = Scene::with_prims(
        spheres,
        tri_geoms,
        tri_attribs,
        textures,
        texture_paths,
        sky,
        accel,
    );
    if has_bumps {
        scene = scene.with_texture_bumps(texture_bumps);
    }
    if env.is_some() {
        scene = scene.with_env(env.clone(), env_intensity);
    }
    Ok(LoadedSceneData {
        scene,
        camera,
        env,
        env_path,
        env_intensity,
        exposure_ev,
    })
}

/// Per-sample first-non-delta auxiliary features.
#[derive(Clone, Copy, Debug, Default)]
pub struct SampleAov {
    pub albedo: Color,
    pub normal: Vec3,
    pub depth: f64,
}

pub fn render_cpu(
    scene: &Scene,
    cam: &Camera,
    w: usize,
    h: usize,
    samples: u32,
    depth: u32,
    threads: usize,
) -> (Vec<Color>, u64) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        let mut pixels = vec![Color::default(); w * h];
        let mut local_rays = 0u64;
        for j in 0..h {
            let mut rng = Rng::new(j as u64 + 1);
            let row = &mut pixels[j * w..(j + 1) * w];
            for (i, dst) in row.iter_mut().enumerate() {
                let mut c = Color::default();
                for _ in 0..samples {
                    let u = (i as f64 + rng.next_f64()) / w as f64;
                    let v = ((h - 1 - j) as f64 + rng.next_f64()) / h as f64;
                    c += scene.trace_counted(
                        &cam.ray(u, v, &mut rng),
                        depth,
                        &mut rng,
                        &mut local_rays,
                    );
                }
                *dst = c / samples.max(1) as f64;
            }
        }
        (pixels, local_rays)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        let mut pixels = vec![Color::default(); w * h];
        let next_row = AtomicUsize::new(0);
        let total_rays = AtomicU64::new(0);
        let rows: Vec<std::sync::Mutex<&mut [Color]>> =
            pixels.chunks_mut(w).map(std::sync::Mutex::new).collect();

        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut local_rays = 0u64;
                    loop {
                        let j = next_row.fetch_add(1, Ordering::Relaxed);
                        if j >= h {
                            break;
                        }
                        let mut rng = Rng::new(j as u64 + 1);
                        let mut row = rows[j].lock().unwrap();
                        for i in 0..w {
                            let mut c = Color::default();
                            for _ in 0..samples {
                                let u = (i as f64 + rng.next_f64()) / w as f64;
                                let v = ((h - 1 - j) as f64 + rng.next_f64()) / h as f64;
                                c += scene.trace_counted(
                                    &cam.ray(u, v, &mut rng),
                                    depth,
                                    &mut rng,
                                    &mut local_rays,
                                );
                            }
                            row[i] = c / samples.max(1) as f64;
                        }
                    }
                    total_rays.fetch_add(local_rays, Ordering::Relaxed);
                });
            }
        });
        drop(rows);
        (pixels, total_rays.load(Ordering::Relaxed))
    }
}

pub fn render_cpu_with_aovs(
    scene: &Scene,
    cam: &Camera,
    w: usize,
    h: usize,
    samples: u32,
    depth: u32,
    threads: usize,
) -> (AovBuffers, u64) {
    #[derive(Clone, Copy, Default)]
    struct PixelAccum {
        color: Color,
        albedo: Color,
        normal: Vec3,
        depth: f64,
        variance: f64,
    }

    let mut accum = vec![PixelAccum::default(); w * h];
    let total_rays_val: u64;

    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        let mut local_rays = 0u64;
        for j in 0..h {
            let mut rng = Rng::new(j as u64 + 1);
            let row = &mut accum[j * w..(j + 1) * w];
            for (i, dst) in row.iter_mut().enumerate() {
                let mut c_sum = Color::default();
                let mut a_sum = Color::default();
                let mut n_sum = Vec3::default();
                let mut d_sum = 0.0;
                let mut luma_mean = 0.0;
                let mut luma_m2 = 0.0;
                for sample_idx in 0..samples {
                    let u = (i as f64 + rng.next_f64()) / w as f64;
                    let v = ((h - 1 - j) as f64 + rng.next_f64()) / h as f64;
                    let (c, aov) = scene.trace_counted_with_aov(
                        &cam.ray(u, v, &mut rng),
                        depth,
                        &mut rng,
                        &mut local_rays,
                    );
                    c_sum += c;
                    a_sum += aov.albedo;
                    n_sum += aov.normal;
                    d_sum += aov.depth;
                    let y = luminance(c);
                    let n = (sample_idx + 1) as f64;
                    let delta = y - luma_mean;
                    luma_mean += delta / n;
                    let delta2 = y - luma_mean;
                    luma_m2 += delta * delta2;
                }
                let inv = 1.0 / samples.max(1) as f64;
                let var = if samples >= 2 {
                    (luma_m2 / (samples as f64 * (samples - 1) as f64)).max(0.0)
                } else {
                    0.0
                };
                *dst = PixelAccum {
                    color: c_sum * inv,
                    albedo: a_sum * inv,
                    normal: n_sum * inv,
                    depth: d_sum * inv,
                    variance: var,
                };
            }
        }
        total_rays_val = local_rays;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        let next_row = AtomicUsize::new(0);
        let total_rays = AtomicU64::new(0);
        let rows: Vec<std::sync::Mutex<&mut [PixelAccum]>> =
            accum.chunks_mut(w).map(std::sync::Mutex::new).collect();

        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut local_rays = 0u64;
                    loop {
                        let j = next_row.fetch_add(1, Ordering::Relaxed);
                        if j >= h {
                            break;
                        }
                        let mut rng = Rng::new(j as u64 + 1);
                        let mut row = rows[j].lock().unwrap();
                        for i in 0..w {
                            let mut c_sum = Color::default();
                            let mut a_sum = Color::default();
                            let mut n_sum = Vec3::default();
                            let mut d_sum = 0.0;
                            let mut luma_mean = 0.0;
                            let mut luma_m2 = 0.0;

                            for sample_idx in 0..samples {
                                let u = (i as f64 + rng.next_f64()) / w as f64;
                                let v = ((h - 1 - j) as f64 + rng.next_f64()) / h as f64;
                                let (c, aov) = scene.trace_counted_with_aov(
                                    &cam.ray(u, v, &mut rng),
                                    depth,
                                    &mut rng,
                                    &mut local_rays,
                                );
                                c_sum += c;
                                a_sum += aov.albedo;
                                n_sum += aov.normal;
                                d_sum += aov.depth;

                                let y = luminance(c);
                                let n = (sample_idx + 1) as f64;
                                let delta = y - luma_mean;
                                luma_mean += delta / n;
                                let delta2 = y - luma_mean;
                                luma_m2 += delta * delta2;
                            }

                            let inv = 1.0 / samples.max(1) as f64;
                            let var = if samples >= 2 {
                                (luma_m2 / (samples as f64 * (samples - 1) as f64)).max(0.0)
                            } else {
                                0.0
                            };
                            row[i] = PixelAccum {
                                color: c_sum * inv,
                                albedo: a_sum * inv,
                                normal: n_sum * inv,
                                depth: d_sum * inv,
                                variance: var,
                            };
                        }
                    }
                    total_rays.fetch_add(local_rays, Ordering::Relaxed);
                });
            }
        });
        drop(rows);
        total_rays_val = total_rays.load(Ordering::Relaxed);
    }

    let n_px = w * h;
    let mut color = Vec::with_capacity(n_px);
    let mut albedo = Vec::with_capacity(n_px);
    let mut normal = Vec::with_capacity(n_px);
    let mut linear_depth = Vec::with_capacity(n_px);
    let mut variance = Vec::with_capacity(n_px);
    for px in accum {
        color.push(px.color);
        albedo.push(px.albedo);
        normal.push(px.normal);
        linear_depth.push(px.depth);
        variance.push(px.variance);
    }

    let mut aovs = AovBuffers {
        width: w,
        height: h,
        color,
        albedo,
        normal,
        depth: linear_depth,
        variance,
    };

    if samples < 2 {
        aovs.variance = compute_spatial_variance_cpu(&aovs, &DenoiseConfig::default(), threads);
    }

    (aovs, total_rays_val)
}

#[allow(dead_code)]
pub fn schlick(cos: f64, ratio: f64) -> f64 {
    let r0 = ((1.0 - ratio) / (1.0 + ratio)).powi(2);
    r0 + (1.0 - r0) * (1.0 - cos).powi(5)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere() -> Sphere {
        Sphere {
            center: Vec3::new(0.0, 0.0, -5.0),
            radius: 1.0,
            material: Material::Lambertian {
                albedo: Color::default(),
            },
        }
    }

    #[test]
    fn ray_hits_sphere_front() {
        let r = Ray {
            origin: Vec3::default(),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        let h = sphere().hit(&r, 0.001, f64::INFINITY).unwrap();
        assert!((h.t - 4.0).abs() < 1e-12);
        assert!(h.front_face);
        assert_eq!(h.normal, Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn ray_misses_sphere() {
        let r = Ray {
            origin: Vec3::default(),
            dir: Vec3::new(0.0, 1.0, -1.0),
        };
        assert!(sphere().hit(&r, 0.001, f64::INFINITY).is_none());
    }

    #[test]
    fn ray_from_inside_hits_back_face() {
        let r = Ray {
            origin: Vec3::new(0.0, 0.0, -5.0),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        let h = sphere().hit(&r, 0.001, f64::INFINITY).unwrap();
        assert!(!h.front_face);
        assert_eq!(h.normal, Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn scene_returns_closest_hit() {
        let mut far = sphere();
        far.center.z = -10.0;
        let scene = Scene::new(vec![far, sphere()], true);
        let r = Ray {
            origin: Vec3::default(),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        assert!((scene.hit(&r, 0.001, f64::INFINITY).unwrap().t - 4.0).abs() < 1e-12);
    }

    #[test]
    fn schlick_grazing_angles_reflect_everything() {
        assert!((schlick(0.0, 1.0 / 1.5) - 1.0).abs() < 1e-12);
        assert!(schlick(1.0, 1.0 / 1.5) < 0.05);
    }

    #[test]
    fn trace_counted_counts_primary_and_bounces() {
        let mut s = sphere();
        s.material = Material::Lambertian {
            albedo: Color::new(0.5, 0.5, 0.5),
        };
        let scene = Scene::new(vec![s], true);
        let mut rng = Rng::new(1);
        let miss_ray = Ray {
            origin: Vec3::default(),
            dir: Vec3::new(0.0, 1.0, 0.0),
        };
        let mut count = 0;
        let _ = scene.trace_counted(&miss_ray, 5, &mut rng, &mut count);
        assert_eq!(count, 1);

        let hit_ray = Ray {
            origin: Vec3::default(),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        let mut hit_count = 0;
        let _ = scene.trace_counted(&hit_ray, 5, &mut rng, &mut hit_count);
        assert_eq!(hit_count, 2);

        let mut zero_count = 0;
        let c = scene.trace_counted(&hit_ray, 0, &mut rng, &mut zero_count);
        assert_eq!(zero_count, 0);
        assert_eq!(c, Color::default());
    }

    #[test]
    fn sphere_cone_sampling_hits_sphere_and_integrates_to_one() {
        let origin = Vec3::new(0.0, 0.0, 0.0);
        let center = Vec3::new(1.5, 2.0, -4.0);
        let radius = 0.75;
        let s = Sphere {
            center,
            radius,
            material: Material::Emissive {
                color: Color::new(1.0, 1.0, 1.0),
            },
        };
        let mut rng = Rng::new(2025);
        for _ in 0..5000 {
            let (dir, pdf) = sample_sphere_cone(origin, center, radius, &mut rng).unwrap();
            let ray = Ray { origin, dir };
            assert!(
                s.hit_t(&ray, 0.001, f64::INFINITY).is_some(),
                "cone sample missed sphere: dir={dir:?}"
            );
            let lookup_pdf = sphere_cone_pdf(origin, center, radius, dir);
            assert!(
                (pdf - lookup_pdf).abs() < 1e-9,
                "cone pdf mismatch: {pdf} vs {lookup_pdf}"
            );
        }

        let n = 200_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let dir = rng.unit_vector();
            sum += sphere_cone_pdf(origin, center, radius, dir);
        }
        let integral = 4.0 * PI * sum / n as f64;
        assert!(
            (integral - 1.0).abs() < 0.03,
            "sphere cone pdf integral was {integral} (expected ~1.0)"
        );
    }

    #[test]
    fn triangle_light_pdf_integrates_to_one_over_sphere() {
        let tri = TriGeom {
            p0: Point::new(-1.0, 3.0, -1.0),
            p1: Point::new(1.5, 3.0, -0.5),
            p2: Point::new(0.2, 3.2, 1.4),
        };
        let (area, ng) = tri.area_and_normal();
        let origin = Point::new(0.3, 0.0, 0.2);
        let mut rng = Rng::new(12345);

        // Every sampled direction must hit the triangle and have matching solid-angle PDF.
        for _ in 0..5000 {
            let (dir, pdf) = sample_tri_light(origin, &tri, &mut rng).unwrap();
            let wr = WoopRay::new(&Ray { origin, dir });
            let (t, b0, b1) = tri.hit_woop(&wr, 1e-6, f64::INFINITY).unwrap();
            let hp = origin + dir * t;
            let lookup_pdf = tri_light_pdf_on_hit(origin, hp, ng, area);
            assert!(
                (pdf - lookup_pdf).abs() < 1e-6 * pdf.max(1.0),
                "tri light pdf mismatch: {pdf} vs {lookup_pdf} (b={b0},{b1})"
            );
        }

        // Monte Carlo integral of solid-angle PDF over the sphere = 4*pi * E[pdf * 1_hit].
        let n = 400_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let dir = rng.unit_vector();
            let wr = WoopRay::new(&Ray { origin, dir });
            if let Some((t, _, _)) = tri.hit_woop(&wr, 1e-6, f64::INFINITY) {
                sum += tri_light_pdf_on_hit(origin, origin + dir * t, ng, area);
            }
        }
        let integral = 4.0 * PI * sum / n as f64;
        assert!(
            (integral - 1.0).abs() < 0.03,
            "triangle light pdf integral was {integral} (expected ~1.0)"
        );
    }

    #[test]
    fn watertight_closed_box_edges_and_vertices_never_leak() {
        // Closed triangulated unit cube [-1, 1]^3 with shared vertices and diagonal edges.
        let mat = Material::Lambertian {
            albedo: Color::new(0.5, 0.5, 0.5),
        };
        let corners = [
            Point::new(-1.0, -1.0, -1.0),
            Point::new(1.0, -1.0, -1.0),
            Point::new(1.0, 1.0, -1.0),
            Point::new(-1.0, 1.0, -1.0),
            Point::new(-1.0, -1.0, 1.0),
            Point::new(1.0, -1.0, 1.0),
            Point::new(1.0, 1.0, 1.0),
            Point::new(-1.0, 1.0, 1.0),
        ];
        let faces = [
            [0, 1, 2, 3], // back
            [4, 7, 6, 5], // front
            [0, 4, 5, 1], // bottom
            [3, 2, 6, 7], // top
            [0, 3, 7, 4], // left
            [1, 5, 6, 2], // right
        ];
        let mut geoms = Vec::new();
        let mut attribs = Vec::new();
        for f in faces {
            push_quad(
                &mut geoms,
                &mut attribs,
                corners[f[0]],
                corners[f[1]],
                corners[f[2]],
                corners[f[3]],
                mat,
            );
        }
        let scene = Scene::with_prims(
            Vec::new(),
            geoms,
            attribs,
            Vec::new(),
            Vec::new(),
            false,
            AccelMode::Bvh4,
        );

        // Shoot rays from random interior and exterior origins directly at shared vertices,
        // shared cube edges, and shared face-diagonal edges (with small ULP perturbations).
        let mut rng = Rng::new(7777);
        let mut targets = corners.to_vec();
        for f in faces {
            // Face diagonal midpoints and cube edge midpoints
            targets.push((corners[f[0]] + corners[f[2]]) * 0.5);
            targets.push((corners[f[0]] + corners[f[1]]) * 0.5);
            targets.push((corners[f[1]] + corners[f[2]]) * 0.5);
            targets.push((corners[f[0]] + corners[f[2]]) * 0.25 + corners[f[1]] * 0.5);
        }

        for _ in 0..200 {
            let origin = Point::new(
                rng.range(-0.8, 0.8),
                rng.range(-0.8, 0.8),
                rng.range(-0.8, 0.8),
            );
            for &tgt in &targets {
                let base_dir = (tgt - origin).unit();
                for eps in [-1e-15, 0.0, 1e-15, -1e-7, 1e-7] {
                    let dir = (base_dir + Vec3::new(eps, -eps * 0.5, eps * 0.25)).unit();
                    let ray = Ray { origin, dir };
                    assert!(
                        scene.hit(&ray, 1e-6, f64::INFINITY).is_some(),
                        "ray from inside closed mesh leaked at target {tgt:?} (eps={eps})"
                    );
                }
            }
        }
    }

    fn bump_test_tri() -> (TriGeom, TriAttrib) {
        let n = Vec3::new(0.0, 1.0, 0.0);
        let g = TriGeom { p0: Point::new(0.0, 0.0, 0.0), p1: Point::new(1.0, 0.0, 0.0), p2: Point::new(0.0, 0.0, -1.0) };
        let mut a = TriAttrib::flat(Material::Lambertian { albedo: Color::new(1.0, 1.0, 1.0) });
        a.n0 = n;
        a.n1 = n;
        a.n2 = n;
        // u along +x, v along -z: tangent = +x, bitangent = -z.
        a.uv0 = [0.0, 0.0];
        a.uv1 = [1.0, 0.0];
        a.uv2 = [0.0, 1.0];
        (g, a)
    }

    fn solid(rgb: [u8; 3]) -> Texture {
        Texture::from_rgba_srgb(2, 2, [rgb[0], rgb[1], rgb[2], 255].repeat(4))
    }

    #[test]
    fn normal_map_flat_is_identity_and_tilt_follows_tangent() {
        let (g, a) = bump_test_tri();
        let ns = Vec3::new(0.0, 1.0, 0.0);
        let nm = |tex: &Texture| {
            bump_shading_normal(ns, &g, &a, [0.3, 0.3], &BumpMap { tex: 0, kind: BumpKind::Normal, strength: 1.0 }, tex)
        };
        // (128,128,255) is the "no change" normal (up to 8-bit rounding).
        assert!((nm(&solid([128, 128, 255])) - ns).length() < 0.01);
        // +X in tangent space tilts toward the tangent (+x world).
        let tilted = nm(&solid([255, 128, 128]));
        assert!(tilted.x > 0.9 && tilted.y.abs() < 0.1, "{tilted:?}");
        // +Y tilts toward the bitangent (increasing v = -z world here).
        let tilted_y = nm(&solid([128, 255, 128]));
        assert!(tilted_y.z < -0.9, "{tilted_y:?}");
    }

    #[test]
    fn height_map_constant_is_identity_and_ramp_tilts_against_slope() {
        let (g, a) = bump_test_tri();
        let ns = Vec3::new(0.0, 1.0, 0.0);
        let hm = |tex: &Texture| {
            bump_shading_normal(ns, &g, &a, [0.25, 0.25], &BumpMap { tex: 0, kind: BumpKind::Height, strength: 1.0 }, tex)
        };
        assert!((hm(&solid([90, 90, 90])) - ns).length() < 1e-9);
        // Height increasing with u (texture x): the normal tilts toward -u (= -x world).
        let ramp = Texture::from_rgba_srgb(4, 1, vec![0, 0, 0, 255, 80, 80, 80, 255, 160, 160, 160, 255, 240, 240, 240, 255]);
        let n = hm(&ramp);
        assert!(n.x < -0.1 && n.y > 0.0, "{n:?}");
    }

    #[test]
    fn shading_normal_grazing_bend_prevents_black_face() {
        let geom = TriGeom {
            p0: Point::new(0.0, 0.0, 0.0),
            p1: Point::new(1.0, 0.0, 0.0),
            p2: Point::new(0.0, 0.0, 1.0),
        };
        // Vertex normals tilted strongly away from +X so wo=(1,0.01,0) has dot(wo, ns) < 0
        let n_tilted = Vec3::new(-0.8, 0.6, 0.0).unit();
        let attrib = TriAttrib {
            n0: n_tilted,
            n1: n_tilted,
            n2: n_tilted,
            uv0: [0.0, 0.0],
            uv1: [1.0, 0.0],
            uv2: [0.0, 1.0],
            material: Material::Lambertian {
                albedo: Color::new(0.8, 0.8, 0.8),
            },
            tex_id: NO_TEX,
            has_alpha: false,
        };
        let ray = Ray {
            origin: Point::new(1.0, 0.05, 0.2),
            dir: Vec3::new(-1.0, -0.05, 0.0).unit(),
        };
        let hit = attrib.make_hit(&geom, &ray, 1.0, 0.3, 0.3, 0, &[]);
        let wo = -ray.dir;
        assert!(
            wo.dot(hit.normal) >= 1e-4 - 1e-12,
            "grazing shading normal should stay in wo hemisphere: dot={}",
            wo.dot(hit.normal)
        );
    }

    #[test]
    fn fog_overlap_and_transmittance() {
        let fog = Fog {
            sigma_t: 0.5,
            albedo: Color::new(1.0, 1.0, 1.0),
            g: 0.0,
            min: Point::new(-1.0, -1.0, -1.0),
            max: Point::new(1.0, 1.0, 1.0),
        };
        let o = Point::new(-3.0, 0.0, 0.0);
        let d = Vec3::new(1.0, 0.0, 0.0);
        assert_eq!(fog.overlap(o, d, 0.0, f64::INFINITY), Some((2.0, 4.0)));
        assert_eq!(fog.overlap(o, d, 0.0, 3.0), Some((2.0, 3.0)), "clipped by a closer hit");
        assert_eq!(fog.overlap(o, Vec3::new(0.0, 1.0, 0.0), 0.0, f64::INFINITY), None, "misses the box");
        assert!((fog.transmittance(o, d, 0.0, f64::INFINITY) - (-1.0f64).exp()).abs() < 1e-12);
        assert_eq!(fog.transmittance(o, -d, 0.0, f64::INFINITY), 1.0);
    }

    #[test]
    fn hg_phase_normalized_and_sampling_matches_pdf() {
        let mut rng = Rng::new(5);
        for g in [-0.6, 0.0, 0.3, 0.8] {
            // Integral over the sphere = 1 (uniform-sphere Monte Carlo).
            let n = 200_000;
            let mut sum = 0.0;
            for _ in 0..n {
                let cos_t = 1.0 - 2.0 * rng.next_f64();
                sum += hg_phase(cos_t, g) * 4.0 * std::f64::consts::PI;
            }
            assert!((sum / n as f64 - 1.0).abs() < 0.02, "g={g}: integral {}", sum / n as f64);
            // Sampled directions: pdf equals the phase value and mean cosine equals g.
            let dir = Vec3::new(0.3, -0.5, 0.8).unit();
            let mut mean_cos = 0.0;
            for _ in 0..n {
                let (wi, pdf) = hg_sample(dir, g, rng.next_f64(), rng.next_f64());
                let c = dir.dot(wi);
                assert!((pdf - hg_phase(c, g)).abs() < 1e-9 * pdf.max(1.0));
                mean_cos += c;
            }
            assert!((mean_cos / n as f64 - g).abs() < 0.01, "g={g}: mean cos {}", mean_cos / n as f64);
        }
    }

    /// Non-absorbing fog (albedo 1) under uniform unit illumination must stay at radiance 1:
    /// scattering only redistributes light (white furnace for the medium code paths).
    #[test]
    fn fog_white_furnace_conserves_energy() {
        let env = Arc::new(EnvMap::from_pixels(16, 8, vec![Color::new(1.0, 1.0, 1.0); 16 * 8]));
        let cam = Camera::new(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 0.0), 35.0, 1.0, 0.0);
        for &integrator in &[Integrator::Naive, Integrator::Nee, Integrator::Mis] {
            let scene = Scene::with_accel(vec![], false, AccelMode::Bvh4)
                .with_env(Some(env.clone()), 1.0)
                .with_integrator(integrator)
                .with_fog(
                    1.5,
                    Color::new(1.0, 1.0, 1.0),
                    0.4,
                    Some((Point::new(-1.0, -1.0, -1.0), Point::new(1.0, 1.0, 1.0))),
                );
            let (pixels, _) = render_cpu(&scene, &cam, 8, 8, 2048, 64, 4);
            let mean = pixels.iter().map(|c| (c.x + c.y + c.z) / 3.0).sum::<f64>() / pixels.len() as f64;
            assert!((mean - 1.0).abs() < 0.02, "{integrator:?}: furnace mean {mean}");
        }
    }

    /// Index-matched (ior 1) glass with interior absorption in front of an emitter: no
    /// refraction or Fresnel, so radiance = Le * exp(-σa * chord) exactly (Beer-Lambert),
    /// in RGB and spectral mode.
    #[test]
    fn glass_absorption_follows_beer_lambert() {
        let le = 2.0;
        let sigma = [0.2f32, 0.5, 1.0];
        // Very narrow field of view: every pixel's ray crosses the sphere almost through
        // its centre, so the chord is 2r = 2.
        let cam = Camera::new(Vec3::new(0.0, 0.0, 6.0), Vec3::new(0.0, 0.0, 0.0), 0.5, 1.0, 0.0);
        for spectral in [false, true] {
            let scene = Scene::with_accel(
                vec![
                    Sphere {
                        center: Vec3::new(0.0, 0.0, 0.0),
                        radius: 1.0,
                        material: Material::Dielectric { ior: 1.0, roughness: 0.0, dispersion: 0.0, absorption: sigma },
                    },
                    Sphere {
                        center: Vec3::new(0.0, 0.0, -200.0),
                        radius: 150.0,
                        material: Material::Emissive { color: Color::new(le, le, le) },
                    },
                ],
                false,
                AccelMode::Bvh4,
            )
            .with_spectral(Some(spectral));
            let (px, _) = render_cpu(&scene, &cam, 4, 4, 1024, 8, 4);
            let m = px.iter().fold(Color::default(), |a, c| a + *c) / px.len() as f64;
            let expect = if spectral {
                // Absorption is non-linear, so the spectral reference integrates
                // exp(-σ(λ)·2) over wavelength with the same Smits-upsampled σ(λ).
                let s = Color::new(sigma[0] as f64, sigma[1] as f64, sigma[2] as f64);
                let n = 4700;
                let dl = (crate::spectral::LAMBDA_MAX - crate::spectral::LAMBDA_MIN) / n as f64;
                let mut acc = Color::default();
                for i in 0..n {
                    let l = crate::spectral::LAMBDA_MIN + (i as f64 + 0.5) * dl;
                    let sl = crate::spectral::smits_value(s, &crate::spectral::smits_basis_at(l));
                    acc += crate::spectral::rgb_weight(l) * (le * (-2.0 * sl).exp() * dl);
                }
                [acc.x, acc.y, acc.z]
            } else {
                sigma.map(|s| le * (-2.0 * s as f64).exp())
            };
            // RGB is exact; spectral leaves only wavelength-sampling noise.
            let tol = if spectral { 0.02 } else { 1e-3 };
            for (got, want) in [(m.x, expect[0]), (m.y, expect[1]), (m.z, expect[2])] {
                assert!((got - want).abs() < tol * want.max(0.1), "spectral={spectral}: {m:?} vs {expect:?}");
            }
        }
    }

    /// Thicker glass absorbs more: the same tinted material looks more saturated through a
    /// big sphere than through a small one (a per-object medium, not a surface tint).
    #[test]
    fn glass_absorption_depends_on_thickness() {
        let sigma = [0.05f32, 0.4, 0.9];
        let mat = Material::Dielectric { ior: 1.0, roughness: 0.0, dispersion: 0.0, absorption: sigma };
        let le = Material::Emissive { color: Color::new(1.0, 1.0, 1.0) };
        let cam = Camera::new(Vec3::new(0.0, 0.0, 8.0), Vec3::new(0.0, 0.0, 0.0), 0.4, 1.0, 0.0);
        let blue_ratio = |r: f64| {
            let scene = Scene::with_accel(
                vec![
                    Sphere { center: Vec3::new(0.0, 0.0, 0.0), radius: r, material: mat },
                    Sphere { center: Vec3::new(0.0, 0.0, -200.0), radius: 150.0, material: le },
                ],
                false,
                AccelMode::Bvh4,
            );
            let (px, _) = render_cpu(&scene, &cam, 2, 2, 64, 8, 2);
            let m = px.iter().fold(Color::default(), |a, c| a + *c) / px.len() as f64;
            m.z / m.x
        };
        let (thin, thick) = (blue_ratio(0.25), blue_ratio(1.5));
        assert!(thick < 0.5 * thin, "blue/red through thin {thin} vs thick {thick}");
    }

    /// Spectral transport of a scene without dispersion reproduces the RGB render
    /// (Smits upsampling round-trips colours within ~1-3%, interreflections compound it).
    #[test]
    fn spectral_matches_rgb_without_dispersion() {
        let (w, h) = (32, 24);
        let cam = cornell_camera(w as f64 / h as f64);
        let rgb = cornell_scene(AccelMode::Bvh4);
        assert!(!rgb.has_dispersion());
        let spec = cornell_scene(AccelMode::Bvh4).with_spectral(Some(true));
        let mean = |sc: &Scene| {
            let (px, _) = render_cpu(sc, &cam, w, h, 1024, 16, 8);
            let n = px.len() as f64;
            px.iter().fold(Color::default(), |a, c| a + *c) / n
        };
        let (a, b) = (mean(&rgb), mean(&spec));
        for (x, y) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
            assert!((x - y).abs() < 0.04 * x.max(1e-3), "rgb {a:?} vs spectral {b:?}");
        }
    }

    /// Albedo-1 diffuse sphere in a uniform white environment stays at 1 in spectral mode.
    #[test]
    fn spectral_white_furnace() {
        let env = Arc::new(EnvMap::from_pixels(16, 8, vec![Color::new(1.0, 1.0, 1.0); 16 * 8]));
        let cam = Camera::new(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 0.0), 25.0, 1.0, 0.0);
        let scene = Scene::with_accel(
            vec![Sphere {
                center: Vec3::new(0.0, 0.0, 0.0),
                radius: 1.0,
                material: Material::Lambertian { albedo: Color::new(1.0, 1.0, 1.0) },
            }],
            false,
            AccelMode::Bvh4,
        )
        .with_env(Some(env), 1.0)
        .with_spectral(Some(true));
        let (px, _) = render_cpu(&scene, &cam, 8, 8, 2048, 64, 4);
        let m = px.iter().fold(Color::default(), |a, c| a + *c) / px.len() as f64;
        for v in [m.x, m.y, m.z] {
            assert!((v - 1.0).abs() < 0.02, "furnace {m:?}");
        }
    }

    /// Dispersive glass splits white light into colour; the same glass without dispersion
    /// leaves the (all-grey) prism scene grey. Spectral mode turns on automatically.
    #[test]
    fn dispersion_creates_colour() {
        let (w, h) = (64, 36);
        let cam = prism_camera(w as f64 / h as f64);
        let disp = prism_scene(AccelMode::Bvh4).with_spectral(None);
        assert!(disp.spectral && disp.has_dispersion());
        let mut flat = prism_scene(AccelMode::Bvh4);
        let undisperse = |m: &mut Material| {
            if let Material::Dielectric { dispersion, .. } = m {
                *dispersion = 0.0;
            }
        };
        flat.spheres.iter_mut().for_each(|s| undisperse(&mut s.material));
        flat.tri_attribs.iter_mut().for_each(|a| undisperse(&mut a.material));
        let flat = flat.with_spectral(Some(true));
        assert!(!flat.has_dispersion());
        // Most saturated 4x4 block average: the rainbow is local, and averaging blocks
        // cancels most of the per-pixel colour noise of wavelength sampling.
        let chroma = |sc: &Scene| {
            let (px, _) = render_cpu(sc, &cam, w, h, 512, 12, 8);
            let mut best = 0.0f64;
            for by in 0..h / 4 {
                for bx in 0..w / 4 {
                    let mut c = Color::default();
                    for y in 0..4 {
                        for x in 0..4 {
                            let p = px[(by * 4 + y) * w + bx * 4 + x];
                            c += Color::new(p.x.min(1.0), p.y.min(1.0), p.z.min(1.0)) / 16.0;
                        }
                    }
                    best = best.max(c.x.max(c.y).max(c.z) - c.x.min(c.y).min(c.z));
                }
            }
            best
        };
        let (cd, cf) = (chroma(&disp), chroma(&flat));
        assert!(cd > 4.0 * cf && cd > 0.05, "chroma with dispersion {cd} vs without {cf}");
    }

    /// Dispersion and absorption survive JSON export -> parse; Sellmeier data is fitted.
    #[test]
    fn dielectric_json_round_trip_and_sellmeier() {
        let m = Material::Dielectric { ior: 1.7, roughness: 0.1, dispersion: 0.016, absorption: [0.5, 1.0, 2.0] };
        let scene = Scene::with_accel(
            vec![Sphere { center: Vec3::new(0.0, 0.0, 0.0), radius: 1.0, material: m }],
            false,
            AccelMode::Bvh4,
        );
        let cam = Camera::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, 0.0), 40.0, 1.0, 0.0);
        let json = scene.to_json(
            &cam,
            &ExportConfig { name: "glass", width: 64, height: 64, samples: 16, depth: 8, env_path: None },
        );
        let loaded = load_scene_from_bytes(&json, Path::new("."), 1.0, AccelMode::Bvh4, |_| Ok(None)).unwrap();
        let Material::Dielectric { ior, roughness, dispersion, absorption } = loaded.scene.spheres[0].material else {
            panic!("not glass after round trip");
        };
        assert_eq!((ior, roughness, dispersion, absorption), (1.7, 0.1, 0.016, [0.5, 1.0, 2.0]));

        let v = crate::json::parse_json(
            r#"{"type": "glass", "sellmeier": {"b": [1.03961212, 0.231792344, 1.01046945],
                "c": [0.00600069867, 0.0200179144, 103.560653]}}"#,
        )
        .unwrap();
        let Material::Dielectric { ior, dispersion, .. } = parse_material_json(&v).unwrap() else {
            panic!("not glass");
        };
        assert!((ior - 1.5168).abs() < 3e-4 && dispersion > 0.003 && dispersion < 0.006, "{ior} {dispersion}");
    }

    #[test]
    fn spectral_auto_mode_follows_dispersion() {
        assert!(!cornell_scene(AccelMode::Bvh4).with_spectral(None).spectral);
        assert!(prism_scene(AccelMode::Bvh4).with_spectral(None).spectral);
        assert!(cornell_scene(AccelMode::Bvh4).with_spectral(Some(true)).spectral);
        assert!(!prism_scene(AccelMode::Bvh4).with_spectral(Some(false)).spectral);
    }

    /// Purely absorbing fog in front of an emitter: radiance = Le * exp(-sigma_t * d)
    /// (Beer-Lambert), for every integrator.
    #[test]
    fn fog_absorption_follows_beer_lambert() {
        let le = 3.0;
        let cam = Camera::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, 0.0), 10.0, 1.0, 0.0);
        for &integrator in &[Integrator::Naive, Integrator::Mis] {
            let scene = Scene::with_accel(
                vec![Sphere {
                    center: Vec3::new(0.0, 0.0, -100.0),
                    radius: 90.0,
                    material: Material::Emissive { color: Color::new(le, le, le) },
                }],
                false,
                AccelMode::Bvh4,
            )
            .with_integrator(integrator)
            .with_fog(
                0.4,
                Color::new(0.0, 0.0, 0.0),
                0.0,
                Some((Point::new(-50.0, -50.0, -2.0), Point::new(50.0, 50.0, 2.0))),
            );
            let (pixels, _) = render_cpu(&scene, &cam, 4, 4, 4096, 4, 4);
            let mean = pixels.iter().map(|c| c.x).sum::<f64>() / pixels.len() as f64;
            let expected = le * (-0.4f64 * 4.0).exp(); // 4 units of fog along the view axis
            assert!((mean - expected).abs() < 0.03 * expected, "{integrator:?}: {mean} vs {expected}");
        }
    }

    #[test]
    fn white_furnace_lambertian_energy_conservation() {
        let env = Arc::new(EnvMap::from_pixels(
            16,
            8,
            vec![Color::new(1.0, 1.0, 1.0); 16 * 8],
        ));
        let cam = Camera::new(
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::new(0.0, 0.0, 0.0),
            35.0,
            1.0,
            0.0,
        );
        for &integrator in &[Integrator::Naive, Integrator::Nee, Integrator::Mis] {
            let scene = Scene::with_accel(
                vec![Sphere {
                    center: Vec3::new(0.0, 0.0, 0.0),
                    radius: 1.0,
                    material: Material::Lambertian {
                        albedo: Color::new(1.0, 1.0, 1.0),
                    },
                }],
                false,
                AccelMode::Bvh4,
            )
            .with_env(Some(env.clone()), 1.0)
            .with_integrator(integrator);

            let (pixels, _) = render_cpu(&scene, &cam, 8, 8, 1024, 10, 4);
            for (idx, p) in pixels.iter().enumerate() {
                assert!(
                    (p.x - 1.0).abs() < 0.12 && (p.y - 1.0).abs() < 0.12 && (p.z - 1.0).abs() < 0.12,
                    "white furnace failed for {integrator:?} at pixel {idx}: {p:?}"
                );
            }
            let mean: Color = pixels.iter().copied().fold(Color::default(), |a, b| a + b)
                / pixels.len() as f64;
            assert!(
                (mean.x - 1.0).abs() < 0.02
                    && (mean.y - 1.0).abs() < 0.02
                    && (mean.z - 1.0).abs() < 0.02,
                "white furnace mean failed for {integrator:?}: {mean:?}"
            );
        }
    }

    #[test]
    fn cornell_naive_vs_mis_converge_to_same_mean() {
        let (w, h) = (64usize, 36usize);
        let aspect = w as f64 / h as f64;
        let cam = cornell_camera(aspect);

        let scene_mis = cornell_scene(AccelMode::Bvh4).with_integrator(Integrator::Mis);
        let scene_naive = cornell_scene(AccelMode::Bvh4).with_integrator(Integrator::Naive);

        let (px_mis, _) = render_cpu(&scene_mis, &cam, w, h, 256, 20, 8);
        let (px_naive, _) = render_cpu(&scene_naive, &cam, w, h, 2048, 20, 8);

        let mean = |px: &[Color]| {
            px.iter().copied().fold(Color::default(), |a, b| a + b) / px.len() as f64
        };
        let m_mis = mean(&px_mis);
        let m_naive = mean(&px_naive);
        let dx = (m_mis.x - m_naive.x).abs();
        let dy = (m_mis.y - m_naive.y).abs();
        let dz = (m_mis.z - m_naive.z).abs();
        assert!(
            dx < 0.03 && dy < 0.03 && dz < 0.03,
            "cornell naive vs mis mean diverged: mis={m_mis:?}, naive={m_naive:?}, diff=({dx}, {dy}, {dz})"
        );
    }

    #[test]
    fn cornell_mesh_naive_vs_mis_converge_to_same_mean() {
        let (w, h) = (48usize, 48usize);
        let cam = cornell_mesh_camera(w as f64 / h as f64);

        let scene_mis = cornell_mesh_scene(AccelMode::Bvh4).with_integrator(Integrator::Mis);
        let scene_naive = cornell_mesh_scene(AccelMode::Bvh4).with_integrator(Integrator::Naive);

        let (px_mis, _) = render_cpu(&scene_mis, &cam, w, h, 128, 16, 8);
        let (px_naive, _) = render_cpu(&scene_naive, &cam, w, h, 1024, 16, 8);

        let mean = |px: &[Color]| {
            px.iter().copied().fold(Color::default(), |a, b| a + b) / px.len() as f64
        };
        let m_mis = mean(&px_mis);
        let m_naive = mean(&px_naive);
        assert!(
            (m_mis.x - m_naive.x).abs() < 0.03
                && (m_mis.y - m_naive.y).abs() < 0.03
                && (m_mis.z - m_naive.z).abs() < 0.03,
            "cornell-mesh naive vs mis diverged: mis={m_mis:?} vs naive={m_naive:?}"
        );
    }

    #[test]
    fn scene_export_json_contains_camera_and_materials() {
        let cam = cornell_camera(16.0 / 9.0);
        let scene = cornell_scene(AccelMode::Bvh4);
        let json = scene.to_json(
            &cam,
            &ExportConfig {
                name: "cornell",
                width: 320,
                height: 180,
                samples: 64,
                depth: 30,
                env_path: Some("assets/venice_sunset_1k.hdr"),
            },
        );
        assert!(json.contains("\"scene\": \"cornell\""));
        assert!(json.contains("\"vfov_deg\": 42"));
        assert!(json.contains("\"type\": \"lambertian\""));
        assert!(json.contains("\"type\": \"metal\""));
        assert!(json.contains("\"type\": \"dielectric\""));
        assert!(json.contains("\"type\": \"emissive\""));
        assert!(json.contains("\"env\": \"assets/venice_sunset_1k.hdr\""));
    }

    #[test]
    fn subpixel_uv_covers_unit_square_without_off_by_one_shift() {
        let cam = Camera::new(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(0.0, 0.0, 0.0),
            45.0,
            1.0,
            0.0,
        );
        let scene = Scene::with_accel(
            vec![Sphere {
                center: Vec3::new(0.0, 0.0, 0.0),
                radius: 1.0,
                material: Material::Emissive {
                    color: Color::new(1.0, 1.0, 1.0),
                },
            }],
            false,
            AccelMode::Bvh4,
        );
        let (px, _) = render_cpu(&scene, &cam, 4, 4, 512, 2, 2);
        let tl = px[0].x;
        let tr = px[3].x;
        let bl = px[3 * 4].x;
        let br = px[3 * 4 + 3].x;
        assert!(
            (tl - tr).abs() < 0.05 && (tl - bl).abs() < 0.05 && (tl - br).abs() < 0.05,
            "camera pixel symmetry broken: tl={tl}, tr={tr}, bl={bl}, br={br}"
        );
    }

    #[test]
    fn aov_sanity_lambertian_sky_and_specular_chain() {
        let alb = Color::new(0.35, 0.65, 0.25);
        let cam = Camera::new(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(0.0, 0.0, 0.0),
            45.0,
            16.0 / 9.0,
            0.0,
        );
        let scene = Scene::with_accel(
            vec![Sphere {
                center: Vec3::new(0.0, 0.0, 0.0),
                radius: 1.0,
                material: Material::Lambertian { albedo: alb },
            }],
            true,
            AccelMode::Bvh4,
        );
        let (aovs, _) = render_cpu_with_aovs(&scene, &cam, 32, 18, 1, 8, 2);
        let center = 9 * 32 + 16;
        assert!((aovs.albedo[center] - alb).length() < 1e-12);
        assert!((aovs.normal[center].length() - 1.0).abs() < 1e-12);
        assert!(aovs.depth[center] > 2.9 && aovs.depth[center] < 3.2);

        assert_eq!(aovs.normal[0], Vec3::default());
        assert_eq!(aovs.depth[0], 0.0);
        assert!(aovs.albedo[0].x > 0.4 && aovs.albedo[0].z > 0.6);

        let wall_alb = Color::new(0.2, 0.7, 0.4);
        let chain_scene = Scene::with_accel(
            vec![
                Sphere {
                    center: Vec3::new(0.0, 0.0, 0.0),
                    radius: 1.0,
                    material: Material::Dielectric {
                        ior: 1.5,
                        roughness: 0.0,
                        dispersion: 0.0,
                        absorption: [0.0; 3],
                    },
                },
                Sphere {
                    center: Vec3::new(0.0, 0.0, -1003.0),
                    radius: 1000.0,
                    material: Material::Lambertian { albedo: wall_alb },
                },
            ],
            true,
            AccelMode::Bvh4,
        );
        let mut rng = Rng::new(7);
        let mut rays = 0u64;
        let ray = Ray {
            origin: Vec3::new(0.0, 0.0, 4.0),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        let (_c, chain_aov) = chain_scene.trace_counted_with_aov(&ray, 10, &mut rng, &mut rays);
        assert!((chain_aov.albedo - wall_alb).length() < 1e-6);
        assert!((chain_aov.normal - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-6);
        assert!(chain_aov.depth > 6.5);
    }

    #[test]
    fn load_scene_from_bytes_loads_obj_mtl_and_tex_without_fs() {
        let json = r#"{
            "sky": true,
            "camera": { "from": [0.0, 0.5, 3.0], "at": [0.0, 0.0, 0.0], "vfov": 45.0 },
            "meshes": [{ "obj": "tri.obj" }]
        }"#;
        let obj = b"mtllib tri.mtl\nusemtl m0\nv -1 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0.5 1\nf 1/1 2/2 3/3\n";
        let mtl = b"newmtl m0\nKd 1 1 1\nmap_Kd tex.ppm\n";
        let mut ppm = b"P6\n1 1\n255\n".to_vec();
        ppm.extend_from_slice(&[200, 100, 50]);

        let loaded = load_scene_from_bytes(json, Path::new("virtual"), 16.0 / 9.0, AccelMode::Bvh2, |p| {
            let s = p.to_string_lossy();
            if s.ends_with("tri.obj") {
                Ok(Some(obj.to_vec()))
            } else if s.ends_with("tri.mtl") {
                Ok(Some(mtl.to_vec()))
            } else if s.ends_with("tex.ppm") {
                Ok(Some(ppm.clone()))
            } else {
                Ok(None)
            }
        })
        .unwrap();

        assert_eq!(loaded.scene.tri_geoms.len(), 1);
        assert_eq!(loaded.scene.textures.len(), 1);
        assert!(loaded.env.is_none());
    }
}
