use crate::bsdf::{power_heuristic, Bsdf};
use crate::bvh::{Bvh, Bvh4};
use crate::denoise::{compute_spatial_variance_cpu, luminance, AovBuffers, DenoiseConfig};
use crate::hdr::EnvMap;
use crate::rng::Rng;
use crate::vec3::{Color, Point, Vec3};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

pub use crate::bsdf::Material;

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

pub struct Hit {
    #[allow(dead_code)]
    pub t: f64,
    pub point: Point,
    pub normal: Vec3, // always points against the incoming ray
    pub front_face: bool,
    pub material: Material,
    pub sphere_idx: usize,
}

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
    pub fn make_hit(&self, ray: &Ray, t: f64, sphere_idx: usize) -> Hit {
        let point = ray.at(t);
        let outward = (point - self.center) / self.radius;
        let front_face = ray.dir.dot(outward) < 0.0;
        Hit {
            t,
            point,
            normal: if front_face { outward } else { -outward },
            front_face,
            material: self.material,
            sphere_idx,
        }
    }

    /// Solve |origin + t·dir − center|² = r² for the nearest t in (t_min, t_max).
    #[allow(dead_code)]
    pub fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        self.hit_t(ray, t_min, t_max)
            .map(|t| self.make_hit(ray, t, 0))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SphereLight {
    pub sphere_idx: usize,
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
    pub sky: bool,
    pub env: Option<Arc<EnvMap>>,
    pub env_intensity: f64,
    pub integrator: Integrator,
    pub lights: Vec<SphereLight>,
    light_prob_by_sphere: Vec<f64>,
    accel: Accel,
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
    /// Build a scene and its default 4-wide bounding volume hierarchy (BVH4).
    #[allow(dead_code)]
    pub fn new(spheres: Vec<Sphere>, sky: bool) -> Scene {
        Self::with_accel(spheres, sky, AccelMode::Bvh4)
    }

    /// Build a scene with the requested acceleration structure.
    pub fn with_accel(spheres: Vec<Sphere>, sky: bool, mode: AccelMode) -> Scene {
        let (lights, light_prob_by_sphere) = build_lights(&spheres);
        let accel = match mode {
            AccelMode::Bvh4 => Accel::Bvh4(Bvh4::build(&spheres)),
            AccelMode::Bvh2 => Accel::Bvh2(Bvh::build(&spheres)),
            AccelMode::None => Accel::None,
        };
        Scene {
            spheres,
            sky,
            env: None,
            env_intensity: 1.0,
            integrator: Integrator::Mis,
            lights,
            light_prob_by_sphere,
            accel,
        }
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

    /// Same scene without acceleration (every ray tests every sphere); for benchmarks.
    #[allow(dead_code)]
    pub fn without_bvh(mut self) -> Scene {
        self.accel = Accel::None;
        self
    }

    pub fn accel(&self) -> &Accel {
        &self.accel
    }

    pub fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        match &self.accel {
            Accel::Bvh4(b) => b.hit(&self.spheres, ray, t_min, t_max),
            Accel::Bvh2(b) => b.hit(&self.spheres, ray, t_min, t_max),
            Accel::None => self.hit_brute_force(ray, t_min, t_max),
        }
    }

    /// Test every sphere: O(n) per ray.
    pub fn hit_brute_force(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        let mut closest = t_max;
        let mut best_idx = usize::MAX;
        for (idx, s) in self.spheres.iter().enumerate() {
            if let Some(t) = s.hit_t(ray, t_min, closest) {
                closest = t;
                best_idx = idx;
            }
        }
        if best_idx == usize::MAX {
            None
        } else {
            Some(self.spheres[best_idx].make_hit(ray, closest, best_idx))
        }
    }

    fn sample_light(&self, rng: &mut Rng) -> SphereLight {
        if self.lights.len() == 1 {
            return self.lights[0];
        }
        let u = rng.next_f64();
        for &l in &self.lights {
            if u <= l.cdf {
                return l;
            }
        }
        *self.lights.last().unwrap()
    }

    /// Iterative BSDF path tracer with NEE, MIS (power heuristic), and unbiased Russian roulette.
    /// Increments `ray_count` by every ray traced (primary, bounce, and shadow rays).
    /// Also returns per-sample first-non-delta AOVs (albedo, world-space normal, linear depth).
    pub fn trace_counted_with_aov(
        &self,
        ray: &Ray,
        depth: u32,
        rng: &mut Rng,
        ray_count: &mut u64,
    ) -> (Color, SampleAov) {
        let mut cur_ray = Ray {
            origin: ray.origin,
            dir: ray.dir.unit(),
        };
        let mut radiance = Color::default();
        let mut throughput = Color::new(1.0, 1.0, 1.0);
        let mut prev_bsdf_pdf = 0.0f64;
        let mut prev_specular = true;
        let mut prev_hit_point = cur_ray.origin;

        let mut aov = SampleAov::default();
        let mut aov_recorded = false;
        let mut aov_throughput = Color::new(1.0, 1.0, 1.0);
        let mut aov_dist = 0.0f64;

        for bounce in 0..depth {
            *ray_count += 1;
            // t_min of 0.001 avoids "shadow acne" from re-hitting the same surface.
            let Some(hit) = self.hit(&cur_ray, 0.001, f64::INFINITY) else {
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
                radiance += throughput.hadamard(bg) * w;
                break;
            };

            aov_dist += hit.t;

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
                            let p_sel = self.light_prob_by_sphere[hit.sphere_idx];
                            if p_sel <= 0.0 {
                                1.0
                            } else {
                                let sp = &self.spheres[hit.sphere_idx];
                                let p_cone =
                                    sphere_cone_pdf_on_hit(prev_hit_point, sp.center, sp.radius);
                                power_heuristic(prev_bsdf_pdf, p_sel * p_cone)
                            }
                        }
                    }
                };
                radiance += throughput.hadamard(color) * w;
                break;
            }

            let wo = -cur_ray.dir;
            let bsdf = Bsdf::new(hit.material, hit.normal, hit.front_face);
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
            if self.integrator != Integrator::Naive && !is_delta {
                if !self.lights.is_empty() {
                    let light = self.sample_light(rng);
                    let sp = &self.spheres[light.sphere_idx];
                    if let Some((wi, cone_pdf)) =
                        sample_sphere_cone(hit.point, sp.center, sp.radius, rng)
                    {
                        let f = bsdf.eval(wo, wi);
                        let cos_i = wi.dot(hit.normal).abs();
                        if cos_i > 0.0 && (f.x > 0.0 || f.y > 0.0 || f.z > 0.0) {
                            *ray_count += 1;
                            let shadow = Ray {
                                origin: hit.point,
                                dir: wi,
                            };
                            if let Some(sh) = self.hit(&shadow, 0.001, f64::INFINITY) {
                                if sh.sphere_idx == light.sphere_idx {
                                    if let Material::Emissive { color: le } = sp.material {
                                        let p_light = light.select_prob * cone_pdf;
                                        let w = match self.integrator {
                                            Integrator::Mis => {
                                                power_heuristic(p_light, bsdf.pdf(wo, wi))
                                            }
                                            Integrator::Nee => 1.0,
                                            Integrator::Naive => 0.0,
                                        };
                                        radiance += throughput.hadamard(f).hadamard(le)
                                            * (cos_i * w / p_light);
                                    }
                                }
                            }
                        }
                    }
                }

                if let Some(ref env) = self.env {
                    let (wi, le_raw, env_pdf) = env.sample(rng);
                    if env_pdf > 0.0 {
                        let f = bsdf.eval(wo, wi);
                        let cos_i = wi.dot(hit.normal).abs();
                        if cos_i > 0.0 && (f.x > 0.0 || f.y > 0.0 || f.z > 0.0) {
                            *ray_count += 1;
                            let shadow = Ray {
                                origin: hit.point,
                                dir: wi,
                            };
                            if self.hit(&shadow, 0.001, f64::INFINITY).is_none() {
                                let le = le_raw * self.env_intensity;
                                let w = match self.integrator {
                                    Integrator::Mis => power_heuristic(env_pdf, bsdf.pdf(wo, wi)),
                                    Integrator::Nee => 1.0,
                                    Integrator::Naive => 0.0,
                                };
                                radiance +=
                                    throughput.hadamard(f).hadamard(le) * (cos_i * w / env_pdf);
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
            let cos_i = sample.wi.dot(hit.normal).abs();
            let bsdf_weight = sample.f * (cos_i / sample.pdf);
            if !aov_recorded && matches!(hit.material, Material::Metal { .. }) {
                aov_throughput = aov_throughput.hadamard(bsdf_weight);
            }
            throughput = throughput.hadamard(bsdf_weight);
            if throughput.x <= 0.0 && throughput.y <= 0.0 && throughput.z <= 0.0 {
                break;
            }

            // Unbiased Russian roulette after 3 bounces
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
            cur_ray = Ray {
                origin: hit.point,
                dir: sample.wi,
            };
        }

        (radiance, aov)
    }

    /// Iterative BSDF path tracer with NEE, MIS (power heuristic), and unbiased Russian roulette.
    /// Increments `ray_count` by every ray traced (primary, bounce, and shadow rays).
    pub fn trace_counted(&self, ray: &Ray, depth: u32, rng: &mut Rng, ray_count: &mut u64) -> Color {
        self.trace_counted_with_aov(ray, depth, rng, ray_count).0
    }

    /// Follow a ray through up to `depth` bounces and return the light it carries.
    #[allow(dead_code)]
    pub fn trace(&self, ray: &Ray, depth: u32, rng: &mut Rng) -> Color {
        let mut count = 0;
        self.trace_counted(ray, depth, rng, &mut count)
    }

    /// Export scene and camera description as JSON for independent reference renderers.
    pub fn to_json(&self, cam: &Camera, cfg: &ExportConfig<'_>) -> String {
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
        writeln!(
            out,
            "    \"from\": [{}, {}, {}],",
            cam.origin.x, cam.origin.y, cam.origin.z
        )
        .unwrap();
        writeln!(out, "    \"at\": [{}, {}, {}],", cam.at.x, cam.at.y, cam.at.z).unwrap();
        writeln!(out, "    \"up\": [0.0, 1.0, 0.0],").unwrap();
        writeln!(out, "    \"vfov_deg\": {},", cam.vfov_deg).unwrap();
        writeln!(out, "    \"aspect\": {},", cam.aspect).unwrap();
        writeln!(out, "    \"aperture\": {}", cam.aperture).unwrap();
        writeln!(out, "  }},").unwrap();
        writeln!(out, "  \"spheres\": [").unwrap();
        for (idx, sp) in self.spheres.iter().enumerate() {
            let comma = if idx + 1 < self.spheres.len() { "," } else { "" };
            let mat_json = match sp.material {
                Material::Lambertian { albedo } => format!(
                    "{{\"type\": \"lambertian\", \"albedo\": [{}, {}, {}]}}",
                    albedo.x, albedo.y, albedo.z
                ),
                Material::Metal { albedo, roughness } => format!(
                    "{{\"type\": \"metal\", \"albedo\": [{}, {}, {}], \"roughness\": {roughness}}}",
                    albedo.x, albedo.y, albedo.z
                ),
                Material::Dielectric { ior, roughness } => {
                    format!("{{\"type\": \"dielectric\", \"ior\": {ior}, \"roughness\": {roughness}}}")
                }
                Material::Emissive { color } => format!(
                    "{{\"type\": \"emissive\", \"color\": [{}, {}, {}]}}",
                    color.x, color.y, color.z
                ),
            };
            writeln!(
                out,
                "    {{\"center\": [{}, {}, {}], \"radius\": {}, \"material\": {mat_json}}}{comma}",
                sp.center.x, sp.center.y, sp.center.z, sp.radius
            )
            .unwrap();
        }
        writeln!(out, "  ]").unwrap();
        writeln!(out, "}}").unwrap();
        out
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

/// Build power-proportional selection CDF over all emissive spheres in `spheres`.
fn build_lights(spheres: &[Sphere]) -> (Vec<SphereLight>, Vec<f64>) {
    let mut prob_by_sphere = vec![0.0; spheres.len()];
    let mut raw = Vec::new();
    let mut total_power = 0.0;
    for (idx, s) in spheres.iter().enumerate() {
        if let Material::Emissive { color } = s.material {
            let luma = (0.2126 * color.x + 0.7152 * color.y + 0.0722 * color.z).max(0.0);
            let power = 4.0 * PI * PI * s.radius * s.radius * luma;
            if power > 0.0 {
                total_power += power;
                raw.push((idx, power));
            }
        }
    }
    if total_power <= 0.0 {
        return (Vec::new(), prob_by_sphere);
    }
    let mut lights = Vec::with_capacity(raw.len());
    let mut acc = 0.0;
    for (idx, power) in raw {
        let p = power / total_power;
        acc += p;
        prob_by_sphere[idx] = p;
        lights.push(SphereLight {
            sphere_idx: idx,
            select_prob: p,
            cdf: acc,
        });
    }
    if let Some(last) = lights.last_mut() {
        last.cdf = 1.0;
    }
    (lights, prob_by_sphere)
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
    // 1 - cos(theta_max) = sin^2(theta_max) / (1 + cos(theta_max)) avoids cancellation for small lights.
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

/// Solid-angle PDF of uniform cone sampling for a sphere light from `origin` along `dir`.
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

    /// Ray through image coordinates (s, t) in [0,1]². Jittering the origin
    /// across a lens disk produces depth of field.
    pub fn ray(&self, s: f64, t: f64, rng: &mut Rng) -> Ray {
        let rd = rng.in_unit_disk() * self.lens_radius;
        let offset = self.u * rd.x + self.v * rd.y;
        Ray {
            origin: self.origin + offset,
            dir: self.lower_left + self.horizontal * s + self.vertical * t - self.origin - offset,
        }
    }
}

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

/// A stress-test scene: a dense field of `n` small spheres. Without the BVH
/// every ray would test all of them.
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
        // Left wall (red)
        Sphere {
            center: Vec3::new(-2.5 - r, 2.5, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.65, 0.05, 0.05),
            },
        },
        // Right wall (green)
        Sphere {
            center: Vec3::new(2.5 + r, 2.5, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.12, 0.45, 0.15),
            },
        },
        // Back wall (white)
        Sphere {
            center: Vec3::new(0.0, 2.5, -5.0 - r),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        // Floor (white)
        Sphere {
            center: Vec3::new(0.0, -r, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        // Ceiling (white)
        Sphere {
            center: Vec3::new(0.0, 5.0 + r, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        // Small ceiling sphere light
        Sphere {
            center: Vec3::new(0.0, 4.65, -2.5),
            radius: 0.25,
            material: Material::Emissive {
                color: Color::new(110.0, 92.0, 72.0),
            },
        },
    ]
}

/// Smallpt-style Cornell box built from large spheres, with one small emissive
/// sphere light, a rough GGX metal ball, and a glass ball.
pub fn cornell_scene(accel: AccelMode) -> Scene {
    let mut spheres = cornell_base_spheres();
    // Rough GGX metal ball
    spheres.push(Sphere {
        center: Vec3::new(-1.05, 0.9, -3.2),
        radius: 0.9,
        material: Material::Metal {
            albedo: Color::new(0.95, 0.76, 0.45),
            roughness: 0.22,
        },
    });
    // Glass ball
    spheres.push(Sphere {
        center: Vec3::new(1.05, 0.9, -2.1),
        radius: 0.9,
        material: Material::Dielectric {
            ior: 1.5,
            roughness: 0.0,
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

/// Diffuse-only variant of the Cornell box (no metal or glass spheres).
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

/// Simple diffuse sphere lit by an HDR environment map (for HDRI validation).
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

/// GGX materials showcase: a row of rough metals and a row of rough dielectrics
/// with increasing roughness, designed to be lit by an HDR environment map.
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

/// Per-sample first-non-delta auxiliary features.
#[derive(Clone, Copy, Debug, Default)]
pub struct SampleAov {
    pub albedo: Color,
    pub normal: Vec3,
    pub depth: f64,
}

/// Render the image in parallel across CPU threads. Returns the pixel buffer
/// (linear RGB) and total rays traced (primary, bounce, and shadow rays).
pub fn render_cpu(
    scene: &Scene,
    cam: &Camera,
    w: usize,
    h: usize,
    samples: u32,
    depth: u32,
    threads: usize,
) -> (Vec<Color>, u64) {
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

/// Render the image alongside first-hit AOVs (albedo, world-space normal, linear depth)
/// and per-pixel luminance variance (Welford online for `samples >= 2`, 3x3 bilateral
/// spatial variance fallback for `samples < 2`).
pub fn render_cpu_with_aovs(
    scene: &Scene,
    cam: &Camera,
    w: usize,
    h: usize,
    samples: u32,
    depth: u32,
    threads: usize,
) -> (AovBuffers, u64) {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    #[derive(Clone, Copy, Default)]
    struct PixelAccum {
        color: Color,
        albedo: Color,
        normal: Vec3,
        depth: f64,
        variance: f64,
    }

    let mut accum = vec![PixelAccum::default(); w * h];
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

    (aovs, total_rays.load(Ordering::Relaxed))
}

/// Schlick's approximation of how much light glass reflects at a given angle.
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
        assert_eq!(hit_count, 2); // primary ray + 1 bounce into sky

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

        // Monte Carlo integral over the full sphere = 4*pi * E[pdf(uniform_dir)] ~ 1.0.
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
        // Regression test: pixel sampling must divide by (w, h), not (w-1, h-1),
        // so that u, v stay in [0, 1) and match standard box-filter pixel centers.
        // Place a camera looking at -Z with an orthographic-like check on pixel (w-1, 0)
        // vs a symmetric scene: left half white, right half black? Better: check a
        // tiny 2x2 render of a centered white emissive sphere where symmetric pixels
        // (0,0), (1,0), (0,1), (1,1) must all have identical expected radiance.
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
        // Top-left (0,0) and bottom-right (3,3) must match by symmetry!
        // With the old (w-1) bug, pixel (3,0) mapped outside [0,1) and broke symmetry.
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
        // 1. Lambertian sphere centered at origin, sky background enabled.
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
        // Center pixel (16, 9) hits the Lambertian sphere
        let center = 9 * 32 + 16;
        assert!(
            (aovs.albedo[center] - alb).length() < 1e-12,
            "Lambertian albedo mismatch: {:?}",
            aovs.albedo[center]
        );
        assert!(
            (aovs.normal[center].length() - 1.0).abs() < 1e-12,
            "hit normal not unit length: {:?}",
            aovs.normal[center]
        );
        assert!(aovs.depth[center] > 2.9 && aovs.depth[center] < 3.2);

        // Corner pixel (0, 0) misses sphere -> sky (normal = 0, depth = 0, albedo = sky)
        assert_eq!(aovs.normal[0], Vec3::default());
        assert_eq!(aovs.depth[0], 0.0);
        assert!(aovs.albedo[0].x > 0.4 && aovs.albedo[0].z > 0.6);

        // 2. Specular chain: delta glass sphere in front of a large Lambertian wall.
        let wall_alb = Color::new(0.2, 0.7, 0.4);
        let chain_scene = Scene::with_accel(
            vec![
                Sphere {
                    center: Vec3::new(0.0, 0.0, 0.0),
                    radius: 1.0,
                    material: Material::Dielectric {
                        ior: 1.5,
                        roughness: 0.0,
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
        // Ray straight through the center of the glass sphere refracts straight into the wall
        let ray = Ray {
            origin: Vec3::new(0.0, 0.0, 4.0),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        let (_c, chain_aov) = chain_scene.trace_counted_with_aov(&ray, 10, &mut rng, &mut rays);
        assert!(
            (chain_aov.albedo - wall_alb).length() < 1e-6,
            "glass chain should record behind-wall albedo {wall_alb:?}, got {:?}",
            chain_aov.albedo
        );
        assert!(
            (chain_aov.normal - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-6,
            "glass chain should record wall normal, got {:?}",
            chain_aov.normal
        );
        assert!(chain_aov.depth > 6.5);
    }
}
