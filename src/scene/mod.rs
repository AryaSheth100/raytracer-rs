mod builtin;
mod geometry;
mod load;
mod render;
mod sampling;
#[cfg(test)]
mod tests;

pub use builtin::*;
pub use geometry::*;
pub use load::*;
pub use render::*;
pub use sampling::*;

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
