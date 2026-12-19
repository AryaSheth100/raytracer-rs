//! ReSTIR DI (Bitterli et al. 2020) reservoir math, unbiased combination variants
//! (Talbot MIS, Pairwise MIS, and 1/Z visibility-aware), and zero-dependency CPU
//! reference implementation.

use crate::bsdf::Bsdf;
use crate::bvh::{NO_PRIM, PRIM_TRI_BIT};
use crate::denoise::{compute_spatial_variance_cpu, luminance, AovBuffers, DenoiseConfig};
use crate::rng::Rng;
use crate::scene::{
    offset_ray_origin, restir_handles_material, Camera, Hit, Integrator, Material, Ray, Scene,
};
use crate::vec3::{Color, Point, Vec3};
use std::f64::consts::TAU;

pub const RESTIR_MCAND: u32 = 32;
pub const RESTIR_MAX_M_FACTOR: u32 = 20;
pub const RESTIR_SPATIAL_K: usize = 4;
pub const RESTIR_SPATIAL_RADIUS: f64 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightSample {
    pub light_idx: u32,
    /// For triangle lights: barycentric `(b0, b1)` with `b2 = 1 - b0 - b1`.
    /// For sphere lights: octahedral-encoded outward unit normal on the sphere.
    pub uv: [f64; 2],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Reservoir {
    pub sample: Option<LightSample>,
    pub w_sum: f64,
    pub m: u32,
    pub w: f64,
}

impl Reservoir {
    /// Streaming RIS update (Chao's weighted reservoir sampling).
    /// Increments `m` by `m_inc`, adds `weight` to `w_sum`, and replaces `sample`
    /// with probability `weight / w_sum`.
    #[inline]
    pub fn update(&mut self, sample: LightSample, weight: f64, m_inc: u32, u: f64) -> bool {
        self.m = self.m.saturating_add(m_inc);
        if !(weight > 0.0 && weight.is_finite()) {
            return false;
        }
        self.w_sum += weight;
        if self.sample.is_none() || u * self.w_sum < weight {
            self.sample = Some(sample);
            true
        } else {
            false
        }
    }

    /// Finalize unbiased contribution weight `W = (w_sum / m) / p_hat` for initial RIS.
    #[inline]
    pub fn finalize_ris(&mut self, p_hat: f64) {
        if self.sample.is_some() && self.m > 0 && p_hat > 0.0 {
            self.w = (self.w_sum / self.m as f64) / p_hat;
        } else {
            self.w = 0.0;
        }
    }

    /// Finalize unbiased contribution weight `W = w_sum / p_hat` when MIS weights `m_s`
    /// already sum to 1 across combined reservoirs.
    #[inline]
    pub fn finalize_mis(&mut self, p_hat: f64) {
        if self.sample.is_some() && self.m > 0 && p_hat > 0.0 {
            self.w = self.w_sum / p_hat;
        } else {
            self.w = 0.0;
        }
    }
}

/// Unbiased Talbot MIS combination (Bitterli et al. 2020, balance heuristic).
///
/// `target_eval(domain_idx, sample)` must return the visibility-aware target
/// `p_hat_vis(sample | domain_idx)` (0 if occluded or zero contribution).
/// Every input reservoir `reservoirs[s]` must be unbiased for `target_eval(s, .)`.
pub fn combine_talbot<F>(reservoirs: &[Reservoir], mut target_eval: F, rng: &mut Rng) -> Reservoir
where
    F: FnMut(usize, LightSample) -> f64,
{
    let mut out = Reservoir::default();
    let mut m_total = 0u32;
    for (s, r) in reservoirs.iter().enumerate() {
        m_total = m_total.saturating_add(r.m);
        let Some(y) = r.sample else {
            continue;
        };
        if r.m == 0 || r.w <= 0.0 {
            continue;
        }
        let p_p = target_eval(0, y);
        if p_p <= 0.0 {
            continue;
        }
        let mut denom = 0.0;
        let mut num = 0.0;
        for (j, rj) in reservoirs.iter().enumerate() {
            if rj.m == 0 {
                continue;
            }
            let p_j = if j == 0 { p_p } else { target_eval(j, y) };
            let term = rj.m as f64 * p_j;
            denom += term;
            if j == s {
                num = term;
            }
        }
        if denom > 0.0 && num > 0.0 {
            let m_s = num / denom;
            let weight = m_s * p_p * r.w;
            out.update(y, weight, 0, rng.next_f64());
        }
    }
    out.m = m_total;
    if let Some(y) = out.sample {
        let p_p = target_eval(0, y);
        out.finalize_mis(p_p);
    }
    out
}

/// Unbiased Visibility-Aware Pairwise MIS combination (Bitterli 2022 / Wyman et al. 2023).
///
/// Combines central reservoir `reservoirs[0]` with `k` neighbor reservoirs `reservoirs[1..]`.
/// Requires only `O(k)` target/visibility evaluations instead of `O(k^2)` while remaining
/// strictly unbiased (`sum_s m_s(y) == 1` identically) and matching symmetric `1/(k+1)`
/// balance heuristic on uniform domains.
pub fn combine_pairwise<F>(reservoirs: &[Reservoir], mut target_eval: F, rng: &mut Rng) -> Reservoir
where
    F: FnMut(usize, LightSample) -> f64,
{
    if reservoirs.is_empty() {
        return Reservoir::default();
    }
    if reservoirs.len() == 1 {
        return reservoirs[0];
    }

    let k = (reservoirs.len() - 1) as f64;
    let r0 = reservoirs[0];
    let mut out = Reservoir::default();
    let mut m_total = r0.m;

    let mut m0_sum = 0.0;
    let p0_y0 = r0
        .sample
        .filter(|_| r0.m > 0 && r0.w > 0.0)
        .map(|y0| target_eval(0, y0))
        .unwrap_or(0.0);

    for (j, rj) in reservoirs.iter().enumerate().skip(1) {
        m_total = m_total.saturating_add(rj.m);

        // Canonical sample contribution against neighbor j
        if p0_y0 > 0.0 && r0.m > 0 {
            let y0 = r0.sample.unwrap();
            let pj_y0 = if rj.m > 0 { target_eval(j, y0) } else { 0.0 };
            let c0 = r0.m as f64 * p0_y0;
            let cj = k * rj.m as f64 * pj_y0;
            if c0 + cj > 0.0 {
                m0_sum += c0 / (c0 + cj);
            }
        }

        // Neighbor j sample contribution against canonical pixel 0
        if let Some(yj) = rj.sample {
            if rj.m > 0 && rj.w > 0.0 {
                let p0_yj = target_eval(0, yj);
                if p0_yj > 0.0 {
                    let pj_yj = target_eval(j, yj);
                    let cj = k * rj.m as f64 * pj_yj;
                    let c0 = r0.m as f64 * p0_yj;
                    if cj + c0 > 0.0 {
                        let m_j = (1.0 / k) * (cj / (cj + c0));
                        let weight = m_j * p0_yj * rj.w;
                        out.update(yj, weight, 0, rng.next_f64());
                    }
                }
            }
        }
    }

    if p0_y0 > 0.0 && m0_sum > 0.0 {
        let m_0 = m0_sum / k;
        let weight = m_0 * p0_y0 * r0.w;
        out.update(r0.sample.unwrap(), weight, 0, rng.next_f64());
    }

    out.m = m_total;
    if let Some(y) = out.sample {
        let p_p = target_eval(0, y);
        out.finalize_mis(p_p);
    }
    out
}

/// Unbiased 1/Z visibility-aware reservoir combination (Bitterli et al. 2020, Algorithm 6).
///
/// Picks the combined sample first using `w_s = p_hat_0(Y_s) * R_s.W * R_s.M`, then
/// divides by `Z = sum_j M_j * I(p_hat_vis_j(Y) > 0)` for the winning sample `Y` only.
pub fn combine_1_over_z<F>(reservoirs: &[Reservoir], mut target_eval: F, rng: &mut Rng) -> Reservoir
where
    F: FnMut(usize, LightSample) -> f64,
{
    let mut out = Reservoir::default();
    let mut m_total = 0u32;
    for r in reservoirs {
        m_total = m_total.saturating_add(r.m);
        let Some(y) = r.sample else {
            continue;
        };
        if r.m == 0 || r.w <= 0.0 {
            continue;
        }
        let p_p = target_eval(0, y);
        if p_p > 0.0 {
            let weight = p_p * r.w * (r.m as f64);
            out.update(y, weight, 0, rng.next_f64());
        }
    }
    out.m = m_total;
    if let Some(y) = out.sample {
        let p_p = target_eval(0, y);
        let mut z = 0u32;
        for (j, rj) in reservoirs.iter().enumerate() {
            if rj.m > 0 && target_eval(j, y) > 0.0 {
                z = z.saturating_add(rj.m);
            }
        }
        if p_p > 0.0 && z > 0 {
            out.w = (out.w_sum / z as f64) / p_p;
        } else {
            out.w = 0.0;
        }
    }
    out
}

#[inline]
pub fn oct_encode(n: Vec3) -> [f64; 2] {
    let denom = n.x.abs() + n.y.abs() + n.z.abs();
    if denom <= 1e-30 {
        return [0.0, 0.0];
    }
    let mut px = n.x / denom;
    let mut py = n.y / denom;
    if n.z < 0.0 {
        let sx = if px >= 0.0 { 1.0 } else { -1.0 };
        let sy = if py >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - py.abs()) * sx;
        let ny = (1.0 - px.abs()) * sy;
        px = nx;
        py = ny;
    }
    [px, py]
}

#[inline]
pub fn oct_decode(p: [f64; 2]) -> Vec3 {
    let mut x = p[0];
    let mut y = p[1];
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let ox = x;
        let oy = y;
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        x = (1.0 - oy.abs()) * sx;
        y = (1.0 - ox.abs()) * sy;
    }
    Vec3::new(x, y, z).unit()
}

// ---------------------------------------------------------------------------
// CPU Reference ReSTIR DI Implementation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CpuSurface {
    valid: bool,
    hit: Hit,
    wo: Vec3,
    depth: f64,
    is_tri: bool,
}

impl Default for CpuSurface {
    fn default() -> Self {
        Self {
            valid: false,
            hit: Hit {
                t: 0.0,
                point: Point::default(),
                normal: Vec3::default(),
                ng: Vec3::default(),
                front_face: true,
                material: Material::Lambertian {
                    albedo: Color::default(),
                },
                prim_ref: NO_PRIM,
            },
            wo: Vec3::default(),
            depth: 0.0,
            is_tri: false,
        }
    }
}

struct LightPointEval {
    contrib: Color,
    p_hat: f64,
    light_pos: Point,
    light_prim_ref: u32,
}

fn eval_light_sample(scene: &Scene, surf: &CpuSurface, ls: LightSample) -> Option<LightPointEval> {
    if !surf.valid || (ls.light_idx as usize) >= scene.lights.len() {
        return None;
    }
    let light = scene.lights[ls.light_idx as usize];
    let is_tri_light = (light.prim_ref & PRIM_TRI_BIT) != 0;

    let (light_pos, n_light, le, is_sphere_light) = if !is_tri_light {
        let sp = &scene.spheres[light.prim_ref as usize];
        let Material::Emissive { color } = sp.material else {
            return None;
        };
        let nl = oct_decode(ls.uv);
        (sp.center + nl * sp.radius, nl, color, true)
    } else {
        let lti = (light.prim_ref & !PRIM_TRI_BIT) as usize;
        let tri = &scene.tri_geoms[lti];
        let Material::Emissive { color } = scene.tri_attribs[lti].material else {
            return None;
        };
        let (_, nl) = tri.area_and_normal();
        let b0 = ls.uv[0];
        let b1 = ls.uv[1];
        let b2 = 1.0 - b0 - b1;
        let pos = tri.p0 * b0 + tri.p1 * b1 + tri.p2 * b2;
        (pos, nl, color, false)
    };

    let to_light = light_pos - surf.hit.point;
    let dist_sq = to_light.dot(to_light);
    if dist_sq <= 1e-12 {
        return None;
    }
    let dist = dist_sq.sqrt();
    let wi = to_light / dist;

    let cos_l = if is_sphere_light {
        let c = (-wi).dot(n_light);
        if c <= 1e-6 {
            return None;
        }
        c
    } else {
        let c = wi.dot(n_light).abs();
        if c <= 1e-6 {
            return None;
        }
        c
    };

    if (wi.dot(surf.hit.ng) > 0.0) != (wi.dot(surf.hit.normal) > 0.0) {
        return None;
    }

    let cos_x = wi.dot(surf.hit.normal).abs();
    if cos_x <= 1e-6 {
        return None;
    }

    let bsdf = Bsdf::new(surf.hit.material, surf.hit.normal, surf.hit.front_face);
    let f = bsdf.eval(surf.wo, wi);
    if f.x <= 0.0 && f.y <= 0.0 && f.z <= 0.0 {
        return None;
    }

    let geom = (cos_x * cos_l) / dist_sq;
    let contrib = f.hadamard(le) * geom;
    let p_hat = luminance(contrib);
    if p_hat <= 0.0 {
        return None;
    }

    Some(LightPointEval {
        contrib,
        p_hat,
        light_pos,
        light_prim_ref: light.prim_ref,
    })
}

fn light_sample_visible(
    scene: &Scene,
    surf: &CpuSurface,
    light_pos: Point,
    light_prim_ref: u32,
    ray_count: &mut u64,
) -> bool {
    let to_light = light_pos - surf.hit.point;
    let d2 = to_light.dot(to_light);
    if d2 <= 1e-12 {
        return false;
    }
    let wi_hint = to_light / d2.sqrt();
    let (shadow_origin, shadow_t_min, shadow_ignore) = if surf.is_tri {
        let n_out = if wi_hint.dot(surf.hit.ng) >= 0.0 {
            surf.hit.ng
        } else {
            -surf.hit.ng
        };
        (
            offset_ray_origin(surf.hit.point, n_out),
            1e-6,
            surf.hit.prim_ref,
        )
    } else {
        (surf.hit.point, 0.001, NO_PRIM)
    };
    let delta = light_pos - shadow_origin;
    let dist = delta.length();
    if dist <= shadow_t_min {
        return false;
    }
    let dir = delta / dist;
    *ray_count += 1;
    !scene.occluded(
        &Ray {
            origin: shadow_origin,
            dir,
        },
        shadow_t_min,
        dist,
        shadow_ignore,
        light_prim_ref,
    )
}

fn draw_light_candidate(
    scene: &Scene,
    surf: &CpuSurface,
    rng: &mut Rng,
) -> Option<(LightSample, f64)> {
    let u = rng.next_f64();
    let light_idx = if scene.lights.len() == 1 {
        0
    } else {
        scene
            .lights
            .partition_point(|l| l.cdf < u)
            .min(scene.lights.len() - 1)
    };
    let light = scene.lights[light_idx];
    if (light.prim_ref & PRIM_TRI_BIT) == 0 {
        let sp = &scene.spheres[light.prim_ref as usize];
        let to_surf = surf.hit.point - sp.center;
        let dist = to_surf.length();
        if sp.radius <= 0.0 || dist <= sp.radius * (1.0 + 1e-6) {
            return None;
        }
        // Sample uniformly by surface area on the visible spherical cap dot(nl, w) in [r/d, 1]
        // so p_area stays bounded (no 1/cos_l singularity when reused across pixels/frames).
        let w = to_surf / dist;
        let min_z = sp.radius / dist;
        let z = min_z + (1.0 - min_z) * rng.next_f64();
        let sin_t = (1.0 - z * z).max(0.0).sqrt();
        let phi = TAU * rng.next_f64();
        let s = if w.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (s + w.z);
        let b = w.x * w.y * a;
        let u_ax = Vec3::new(1.0 + s * w.x * w.x * a, s * b, -s * w.x);
        let v_ax = Vec3::new(b, s + w.y * w.y * a, -w.y);
        let nl = (u_ax * (phi.cos() * sin_t) + v_ax * (phi.sin() * sin_t) + w * z).unit();
        let cap_area = TAU * sp.radius * sp.radius * (1.0 - min_z);
        let p_area = light.select_prob / cap_area;
        if p_area <= 0.0 {
            return None;
        }
        Some((
            LightSample {
                light_idx: light_idx as u32,
                uv: oct_encode(nl),
            },
            p_area,
        ))
    } else {
        let lti = (light.prim_ref & !PRIM_TRI_BIT) as usize;
        let tri = &scene.tri_geoms[lti];
        let (area, _) = tri.area_and_normal();
        if area <= 0.0 {
            return None;
        }
        let r1 = rng.next_f64();
        let r2 = rng.next_f64();
        let su = r1.sqrt();
        let b0 = 1.0 - su;
        let b1 = r2 * su;
        let p_area = light.select_prob / area;
        Some((
            LightSample {
                light_idx: light_idx as u32,
                uv: [b0, b1],
            },
            p_area,
        ))
    }
}

fn spatial_neighbor_coord(
    px: usize,
    py: usize,
    w: usize,
    h: usize,
    rng: &mut Rng,
) -> Option<(usize, usize)> {
    let r = RESTIR_SPATIAL_RADIUS * rng.next_f64().sqrt();
    let ang = TAU * rng.next_f64();
    let qx = (px as f64 + 0.5 + r * ang.cos()).floor() as isize;
    let qy = (py as f64 + 0.5 + r * ang.sin()).floor() as isize;
    if qx >= 0 && qy >= 0 && (qx as usize) < w && (qy as usize) < h {
        Some((qx as usize, qy as usize))
    } else {
        None
    }
}

fn surfaces_compatible(a: &CpuSurface, b: &CpuSurface) -> bool {
    if !a.valid || !b.valid {
        return false;
    }
    if a.hit.normal.dot(b.hit.normal) < 0.85 {
        return false;
    }
    let max_d = a.depth.max(b.depth);
    (a.depth - b.depth).abs() <= 0.1 * max_d + 1e-4
}

pub fn render_cpu_restir(
    scene: &Scene,
    cam: &Camera,
    w: usize,
    h: usize,
    samples: u32,
    depth: u32,
    threads: usize,
) -> (Vec<Color>, u64) {
    let (aovs, rays) = render_cpu_restir_with_aovs(scene, cam, w, h, samples, depth, threads);
    (aovs.color, rays)
}

/// Trace a single primary ray using M_cand=32 RIS + 1 shadow ray for primary-vertex direct
/// lighting plus indirect bounces (used by stateless per-row WASM workers).
pub fn trace_pixel_ris_restir(
    scene: &Scene,
    ray: &Ray,
    depth: u32,
    rng: &mut Rng,
    ray_count: &mut u64,
) -> (Color, crate::scene::SampleAov) {
    // ReSTIR's reservoirs don't model fog transmittance: use the regular integrator.
    if scene.lights.is_empty() || scene.integrator == Integrator::Naive || scene.fog.is_some() || scene.spectral {
        return scene.trace_counted_with_aov(ray, depth, rng, ray_count);
    }
    let has_tris = !scene.tri_geoms.is_empty();
    let t_min_prim = if has_tris { 1e-4 } else { 0.001 };
    let unit_ray = Ray {
        origin: ray.origin,
        dir: ray.dir.unit(),
    };
    *ray_count += 1;
    let mut c_di = Color::default();
    if let Some(hit) = scene.hit_ignoring(&unit_ray, t_min_prim, f64::INFINITY, NO_PRIM) {
        let is_delta = Bsdf::new(hit.material, hit.normal, hit.front_face).is_delta();
        if !matches!(hit.material, Material::Emissive { .. })
            && !is_delta
            && restir_handles_material(hit.material)
        {
            let surf = CpuSurface {
                valid: true,
                is_tri: has_tris && (hit.prim_ref & PRIM_TRI_BIT) != 0,
                wo: -unit_ray.dir,
                depth: hit.t,
                hit,
            };
            let mut r0 = Reservoir::default();
            let mut best_ev: Option<LightPointEval> = None;
            for _ in 0..RESTIR_MCAND {
                if let Some((ls, p_area)) = draw_light_candidate(scene, &surf, rng) {
                    if let Some(ev) = eval_light_sample(scene, &surf, ls) {
                        let weight = ev.p_hat / p_area;
                        if r0.update(ls, weight, 1, rng.next_f64()) {
                            best_ev = Some(ev);
                        }
                    } else {
                        r0.m += 1;
                    }
                } else {
                    r0.m += 1;
                }
            }
            if let Some(ev) = best_ev {
                r0.finalize_ris(ev.p_hat);
                if r0.w > 0.0
                    && light_sample_visible(
                        scene,
                        &surf,
                        ev.light_pos,
                        ev.light_prim_ref,
                        ray_count,
                    )
                {
                    c_di = ev.contrib * r0.w;
                }
            }
        }
    }
    let (c_ind, aov) = scene.trace_counted_with_aov_restir_indirect(ray, depth, rng, ray_count);
    (c_ind + c_di, aov)
}

pub fn render_cpu_restir_with_aovs(
    scene: &Scene,
    cam: &Camera,
    w: usize,
    h: usize,
    samples: u32,
    depth: u32,
    threads: usize,
) -> (AovBuffers, u64) {
    // ReSTIR's reservoirs don't model fog transmittance: use the regular integrator.
    if scene.lights.is_empty() || scene.integrator == Integrator::Naive || scene.fog.is_some() || scene.spectral {
        return crate::scene::render_cpu_with_aovs(scene, cam, w, h, samples, depth, threads);
    }

    let n_px = w * h;
    let has_tris = !scene.tri_geoms.is_empty();
    let t_min_prim = if has_tris { 1e-4 } else { 0.001 };

    let mut color_sum = vec![Color::default(); n_px];
    let mut albedo_sum = vec![Color::default(); n_px];
    let mut normal_sum = vec![Vec3::default(); n_px];
    let mut depth_sum = vec![0.0f64; n_px];
    let mut luma_mean = vec![0.0f64; n_px];
    let mut luma_m2 = vec![0.0f64; n_px];

    let mut curr_surfs = vec![CpuSurface::default(); n_px];
    let mut prev_surfs = vec![CpuSurface::default(); n_px];
    let mut res_a = vec![Reservoir::default(); n_px];
    let mut res_b = vec![Reservoir::default(); n_px];
    let mut res_prev = vec![Reservoir::default(); n_px];
    let mut rays = vec![
        Ray {
            origin: Point::default(),
            dir: Vec3::default()
        };
        n_px
    ];

    let mut total_rays = 0u64;
    let max_m = RESTIR_MCAND * RESTIR_MAX_M_FACTOR;

    for sample_idx in 0..samples {
        // 1. Primary hit + Initial RIS candidates + 1 visibility check
        let step_rays = run_rows_3(
            h,
            w,
            threads,
            &mut rays,
            &mut curr_surfs,
            &mut res_a,
            |j, rays_row, surfs_row, res_row| {
                let mut local_rays = 0u64;
                for i in 0..w {
                    let p = j * w + i;
                    let mut rng = Rng::new(
                        ((sample_idx as u64 + 1) * 0x9E37_79B9_7F4A_7C15) ^ (p as u64 + 1),
                    );
                    let u = (i as f64 + rng.next_f64()) / w as f64;
                    let v = ((h - 1 - j) as f64 + rng.next_f64()) / h as f64;
                    let ray = cam.ray(u, v, &mut rng);
                    rays_row[i] = ray;
                    let unit_ray = Ray {
                        origin: ray.origin,
                        dir: ray.dir.unit(),
                    };
                    local_rays += 1;
                    let hit_opt = scene.hit_ignoring(&unit_ray, t_min_prim, f64::INFINITY, NO_PRIM);
                    let mut surf = CpuSurface::default();
                    let mut r0 = Reservoir::default();
                    if let Some(hit) = hit_opt {
                        let is_delta =
                            Bsdf::new(hit.material, hit.normal, hit.front_face).is_delta();
                        if !matches!(hit.material, Material::Emissive { .. })
                            && !is_delta
                            && restir_handles_material(hit.material)
                        {
                            surf = CpuSurface {
                                valid: true,
                                is_tri: has_tris && (hit.prim_ref & PRIM_TRI_BIT) != 0,
                                wo: -unit_ray.dir,
                                depth: hit.t,
                                hit,
                            };
                            for _ in 0..RESTIR_MCAND {
                                if let Some((ls, p_area)) =
                                    draw_light_candidate(scene, &surf, &mut rng)
                                {
                                    if let Some(ev) = eval_light_sample(scene, &surf, ls) {
                                        let weight = ev.p_hat / p_area;
                                        r0.update(ls, weight, 1, rng.next_f64());
                                    } else {
                                        r0.m += 1;
                                    }
                                } else {
                                    r0.m += 1;
                                }
                            }
                            if let Some(y0) = r0.sample {
                                if let Some(ev) = eval_light_sample(scene, &surf, y0) {
                                    r0.finalize_ris(ev.p_hat);
                                    if r0.w > 0.0
                                        && !light_sample_visible(
                                            scene,
                                            &surf,
                                            ev.light_pos,
                                            ev.light_prim_ref,
                                            &mut local_rays,
                                        )
                                    {
                                        r0.w = 0.0;
                                    }
                                } else {
                                    r0.w = 0.0;
                                }
                            }
                        }
                    }
                    surfs_row[i] = surf;
                    res_row[i] = r0;
                }
                local_rays
            },
        );
        total_rays += step_rays;

        // 2. Temporal reuse (still camera across samples)
        if sample_idx > 0 {
            let t_rays = run_rows_1(h, w, threads, &mut res_b, |j, res_row| {
                let mut local_rays = 0u64;
                for (i, slot) in res_row.iter_mut().enumerate() {
                    let p = j * w + i;
                    let curr = &curr_surfs[p];
                    let prev = &prev_surfs[p];
                    if !surfaces_compatible(curr, prev) || res_prev[p].m == 0 {
                        *slot = res_a[p];
                        continue;
                    }
                    let mut rp = res_prev[p];
                    rp.m = rp.m.min(max_m);
                    let mut rng = Rng::new(
                        ((sample_idx as u64 + 17) * 0xBF58_476D_1CE4_E5B9) ^ (p as u64 + 1),
                    );
                    let mut combined = combine_talbot(
                        &[res_a[p], rp],
                        |dom, ls| {
                            let s_ref = if dom == 0 { curr } else { prev };
                            let Some(ev) = eval_light_sample(scene, s_ref, ls) else {
                                return 0.0;
                            };
                            let vis = light_sample_visible(
                                scene,
                                s_ref,
                                ev.light_pos,
                                ev.light_prim_ref,
                                &mut local_rays,
                            );
                            if vis {
                                ev.p_hat
                            } else {
                                0.0
                            }
                        },
                        &mut rng,
                    );
                    combined.m = combined.m.min(max_m);
                    *slot = combined;
                }
                local_rays
            });
            total_rays += t_rays;
            std::mem::swap(&mut res_a, &mut res_b);
        }

        // 3. Spatial reuse (Pairwise MIS, k = 4 neighbors)
        let s_rays = run_rows_1(h, w, threads, &mut res_b, |j, res_row| {
            let mut local_rays = 0u64;
            for (i, slot) in res_row.iter_mut().enumerate() {
                let p = j * w + i;
                let curr = &curr_surfs[p];
                if !curr.valid {
                    *slot = Reservoir::default();
                    continue;
                }
                let mut rng = Rng::new(
                    ((sample_idx as u64 + 53) * 0x94D0_49BB_1331_11EB) ^ (p as u64 + 1),
                );
                let mut group_res = Vec::with_capacity(RESTIR_SPATIAL_K + 1);
                let mut group_surfs = Vec::with_capacity(RESTIR_SPATIAL_K + 1);
                group_res.push(res_a[p]);
                group_surfs.push(*curr);

                for _ in 0..RESTIR_SPATIAL_K {
                    if let Some((qx, qy)) = spatial_neighbor_coord(i, j, w, h, &mut rng) {
                        let q = qy * w + qx;
                        if surfaces_compatible(curr, &curr_surfs[q]) && res_a[q].m > 0 {
                            group_res.push(res_a[q]);
                            group_surfs.push(curr_surfs[q]);
                        }
                    }
                }
                if group_res.len() == 1 {
                    *slot = res_a[p];
                    continue;
                }
                let mut combined = combine_pairwise(
                    &group_res,
                    |dom, ls| {
                        let s_ref = &group_surfs[dom];
                        let Some(ev) = eval_light_sample(scene, s_ref, ls) else {
                            return 0.0;
                        };
                        let vis = light_sample_visible(
                            scene,
                            s_ref,
                            ev.light_pos,
                            ev.light_prim_ref,
                            &mut local_rays,
                        );
                        if vis {
                            ev.p_hat
                        } else {
                            0.0
                        }
                    },
                    &mut rng,
                );
                combined.m = combined.m.min(max_m);
                *slot = combined;
            }
            local_rays
        });
        total_rays += s_rays;

        // 4. Shade primary DI + indirect path
        let mut shade_out = vec![(Color::default(), Color::default(), Vec3::default(), 0.0f64); n_px];
        let shade_rays = run_rows_1(h, w, threads, &mut shade_out, |j, out_row| {
            let mut local_rays = 0u64;
            for (i, slot) in out_row.iter_mut().enumerate() {
                let p = j * w + i;
                let mut rng = Rng::new(
                    ((sample_idx as u64 + 97) * 0x517C_C1B7_2722_0A95) ^ (p as u64 + 1),
                );
                let (c_ind, aov) = scene.trace_counted_with_aov_restir_indirect(
                    &rays[p],
                    depth,
                    &mut rng,
                    &mut local_rays,
                );
                let mut c_di = Color::default();
                let surf = &curr_surfs[p];
                let r = res_b[p];
                if surf.valid && r.w > 0.0 {
                    if let Some(y) = r.sample {
                        if let Some(ev) = eval_light_sample(scene, surf, y) {
                            c_di = ev.contrib * r.w;
                        }
                    }
                }
                let c = c_ind + c_di;
                *slot = (c, aov.albedo, aov.normal, aov.depth);
            }
            local_rays
        });
        total_rays += shade_rays;

        let n = (sample_idx + 1) as f64;
        for (p, (c, alb, nrm, d)) in shade_out.into_iter().enumerate() {
            color_sum[p] += c;
            albedo_sum[p] += alb;
            normal_sum[p] += nrm;
            depth_sum[p] += d;
            let y = luminance(c);
            let delta = y - luma_mean[p];
            luma_mean[p] += delta / n;
            let delta2 = y - luma_mean[p];
            luma_m2[p] += delta * delta2;
        }

        std::mem::swap(&mut res_prev, &mut res_b);
        std::mem::swap(&mut prev_surfs, &mut curr_surfs);
    }

    let inv = 1.0 / samples.max(1) as f64;
    let var_denom = if samples >= 2 {
        (samples as f64) * ((samples - 1) as f64)
    } else {
        1.0
    };
    let mut aovs = AovBuffers {
        width: w,
        height: h,
        color: color_sum.into_iter().map(|c| c * inv).collect(),
        albedo: albedo_sum.into_iter().map(|c| c * inv).collect(),
        normal: normal_sum.into_iter().map(|n| n * inv).collect(),
        depth: depth_sum.into_iter().map(|d| d * inv).collect(),
        variance: luma_m2
            .into_iter()
            .map(|m2| if samples >= 2 { (m2 / var_denom).max(0.0) } else { 0.0 })
            .collect(),
    };
    if samples < 2 {
        aovs.variance = compute_spatial_variance_cpu(&aovs, &DenoiseConfig::default(), threads);
    }
    (aovs, total_rays)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_rows_1<A: Send, F>(h: usize, w: usize, threads: usize, buf_a: &mut [A], f: F) -> u64
where
    F: Fn(usize, &mut [A]) -> u64 + Sync,
{
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    let next_row = AtomicUsize::new(0);
    let total = AtomicU64::new(0);
    let rows_a: Vec<std::sync::Mutex<&mut [A]>> =
        buf_a.chunks_mut(w).map(std::sync::Mutex::new).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let mut acc = 0u64;
                loop {
                    let j = next_row.fetch_add(1, Ordering::Relaxed);
                    if j >= h {
                        break;
                    }
                    let mut ra = rows_a[j].lock().unwrap();
                    acc += f(j, &mut ra);
                }
                total.fetch_add(acc, Ordering::Relaxed);
            });
        }
    });
    total.load(Ordering::Relaxed)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_rows_3<A: Send, B: Send, C: Send, F>(
    h: usize,
    w: usize,
    threads: usize,
    buf_a: &mut [A],
    buf_b: &mut [B],
    buf_c: &mut [C],
    f: F,
) -> u64
where
    F: Fn(usize, &mut [A], &mut [B], &mut [C]) -> u64 + Sync,
{
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    let next_row = AtomicUsize::new(0);
    let total = AtomicU64::new(0);
    let rows_a: Vec<std::sync::Mutex<&mut [A]>> =
        buf_a.chunks_mut(w).map(std::sync::Mutex::new).collect();
    let rows_b: Vec<std::sync::Mutex<&mut [B]>> =
        buf_b.chunks_mut(w).map(std::sync::Mutex::new).collect();
    let rows_c: Vec<std::sync::Mutex<&mut [C]>> =
        buf_c.chunks_mut(w).map(std::sync::Mutex::new).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let mut acc = 0u64;
                loop {
                    let j = next_row.fetch_add(1, Ordering::Relaxed);
                    if j >= h {
                        break;
                    }
                    let mut ra = rows_a[j].lock().unwrap();
                    let mut rb = rows_b[j].lock().unwrap();
                    let mut rc = rows_c[j].lock().unwrap();
                    acc += f(j, &mut ra, &mut rb, &mut rc);
                }
                total.fetch_add(acc, Ordering::Relaxed);
            });
        }
    });
    total.load(Ordering::Relaxed)
}

#[cfg(target_arch = "wasm32")]
fn run_rows_1<A, F>(h: usize, w: usize, _threads: usize, buf_a: &mut [A], f: F) -> u64
where
    F: Fn(usize, &mut [A]) -> u64,
{
    let mut total = 0u64;
    for j in 0..h {
        total += f(j, &mut buf_a[j * w..(j + 1) * w]);
    }
    total
}

#[cfg(target_arch = "wasm32")]
fn run_rows_3<A, B, C, F>(
    h: usize,
    w: usize,
    _threads: usize,
    buf_a: &mut [A],
    buf_b: &mut [B],
    buf_c: &mut [C],
    f: F,
) -> u64
where
    F: Fn(usize, &mut [A], &mut [B], &mut [C]) -> u64,
{
    let mut total = 0u64;
    for j in 0..h {
        total += f(
            j,
            &mut buf_a[j * w..(j + 1) * w],
            &mut buf_b[j * w..(j + 1) * w],
            &mut buf_c[j * w..(j + 1) * w],
        );
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{
        cornell_mesh_camera, cornell_mesh_scene, many_lights_camera, many_lights_scene,
        render_cpu, AccelMode,
    };

    #[test]
    fn oct_encode_decode_roundtrip() {
        let mut rng = Rng::new(77);
        for _ in 0..500 {
            let z = rng.next_f64() * 2.0 - 1.0;
            let phi = rng.next_f64() * TAU;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let v = Vec3::new(r * phi.cos(), r * phi.sin(), z).unit();
            let enc = oct_encode(v);
            let dec = oct_decode(enc);
            assert!((v - dec).length() < 1e-12, "v={v:?} dec={dec:?}");
        }
    }

    #[test]
    fn streaming_ris_picks_proportional_to_weights_and_is_unbiased() {
        // 1) Exact Chao streaming WRS: fixed weights [w_0, w_1, w_2, w_3] fed sequentially
        // must pick item i with exact probability w_i / sum(w).
        let weights = [1.0, 3.0, 0.5, 5.5];
        let w_total: f64 = weights.iter().sum();
        let trials = 40_000;
        let mut rng = Rng::new(12345);
        let mut counts = [0usize; 4];
        for _ in 0..trials {
            let mut r = Reservoir::default();
            for (idx, &w) in weights.iter().enumerate() {
                r.update(
                    LightSample {
                        light_idx: idx as u32,
                        uv: [0.0, 0.0],
                    },
                    w,
                    1,
                    rng.next_f64(),
                );
            }
            counts[r.sample.unwrap().light_idx as usize] += 1;
        }
        for i in 0..4 {
            let emp = counts[i] as f64 / trials as f64;
            let expected = weights[i] / w_total;
            assert!(
                (emp - expected).abs() < 0.01,
                "streaming WRS item {i}: emp={emp:.4}, expected={expected:.4}"
            );
        }

        // 2) RIS with proposal p != f: unbiased expectation E[f(Y) * W] == sum f(i),
        // and high-M_cand asymptotic distribution converges to f(i) / sum f.
        let f_vals = [1.0, 3.0, 0.5, 5.5];
        let p_vals = [0.4, 0.2, 0.3, 0.1];
        let target_sum: f64 = f_vals.iter().sum();
        let m_cand = 256;
        let ris_trials = 20_000;
        let mut est_sum = 0.0;
        let mut ris_counts = [0usize; 4];

        for _ in 0..ris_trials {
            let mut r = Reservoir::default();
            for _ in 0..m_cand {
                let u = rng.next_f64();
                let mut acc = 0.0;
                let mut idx = 0;
                for (k, &p) in p_vals.iter().enumerate() {
                    acc += p;
                    if u < acc {
                        idx = k;
                        break;
                    }
                }
                let weight = f_vals[idx] / p_vals[idx];
                r.update(
                    LightSample {
                        light_idx: idx as u32,
                        uv: [0.0, 0.0],
                    },
                    weight,
                    1,
                    rng.next_f64(),
                );
            }
            let y = r.sample.unwrap().light_idx as usize;
            r.finalize_ris(f_vals[y]);
            est_sum += f_vals[y] * r.w;
            ris_counts[y] += 1;
        }

        let est_mean = est_sum / ris_trials as f64;
        assert!(
            (est_mean - target_sum).abs() < 0.05,
            "RIS estimator biased: got {est_mean}, expected {target_sum}"
        );
        for i in 0..4 {
            let emp = ris_counts[i] as f64 / ris_trials as f64;
            let expected = f_vals[i] / target_sum;
            assert!(
                (emp - expected).abs() < 0.015,
                "RIS M={m_cand} item {i}: emp={emp:.4}, expected={expected:.4}"
            );
        }
    }

    /// Generate synthetic multi-domain unbiased reservoirs and test all three combination rules.
    fn run_combination_monte_carlo(mode: &str) {
        // 4 lights, 5 domains (pixel 0 + 4 neighbors), varied visibility masks and target p_hat
        let light_f = [2.4, 5.1, 0.9, 3.6];
        let true_integral: f64 = light_f.iter().sum(); // pixel 0 integrand (vis_0 = [1,1,1,1] below)
        // Pixel 0 sees all 4 lights; neighbors see subsets and have skewed target functions!
        let p_hat: [[f64; 4]; 5] = [
            [2.4, 5.1, 0.9, 3.6], // domain 0 (canonical pixel)
            [0.0, 4.0, 2.0, 1.0], // domain 1 (occluded from light 0)
            [3.0, 0.0, 1.5, 4.0], // domain 2 (occluded from light 1)
            [1.0, 2.0, 0.0, 2.5], // domain 3 (occluded from light 2)
            [0.5, 3.5, 1.2, 0.0], // domain 4 (occluded from light 3)
        ];
        let m_counts = [8u32, 32, 16, 40, 24];

        let mut rng = Rng::new(98765);
        let trials = 60_000;
        let mut sum_est = 0.0;

        for _ in 0..trials {
            let mut reservoirs = Vec::with_capacity(5);
            for d in 0..5 {
                let mut r = Reservoir::default();
                for _ in 0..m_counts[d] {
                    // Uniform proposal over 4 lights (p = 0.25)
                    let idx = ((rng.next_f64() * 4.0) as usize).min(3);
                    let w = p_hat[d][idx] / 0.25;
                    r.update(
                        LightSample {
                            light_idx: idx as u32,
                            uv: [0.0, 0.0],
                        },
                        w,
                        1,
                        rng.next_f64(),
                    );
                }
                if let Some(y) = r.sample {
                    r.finalize_ris(p_hat[d][y.light_idx as usize]);
                }
                reservoirs.push(r);
            }

            let eval = |dom: usize, ls: LightSample| p_hat[dom][ls.light_idx as usize];
            let combined = match mode {
                "talbot" => combine_talbot(&reservoirs, eval, &mut rng),
                "pairwise" => combine_pairwise(&reservoirs, eval, &mut rng),
                "1_over_z" => combine_1_over_z(&reservoirs, eval, &mut rng),
                _ => unreachable!(),
            };
            if let Some(y) = combined.sample {
                sum_est += light_f[y.light_idx as usize] * combined.w;
            }
        }

        let est = sum_est / trials as f64;
        assert!(
            (est - true_integral).abs() < 0.08,
            "{mode} combination biased: got {est:.4}, expected {true_integral:.4}"
        );
    }

    #[test]
    fn talbot_mis_combination_is_unbiased() {
        run_combination_monte_carlo("talbot");
    }

    #[test]
    fn pairwise_mis_combination_is_unbiased() {
        run_combination_monte_carlo("pairwise");
    }

    #[test]
    fn one_over_z_combination_is_unbiased() {
        run_combination_monte_carlo("1_over_z");
    }

    #[test]
    fn cpu_restir_matches_mis_mean_on_cornell_mesh_and_many_lights() {
        let w = 48;
        let h = 27;
        let aspect = w as f64 / h as f64;

        for (name, scene, cam, mis_spp, restir_spp, tol) in [
            (
                "cornell-mesh",
                cornell_mesh_scene(AccelMode::Bvh4),
                cornell_mesh_camera(aspect),
                128,
                32,
                0.015,
            ),
            (
                "many-lights",
                many_lights_scene(AccelMode::Bvh4),
                many_lights_camera(aspect),
                2048,
                128,
                0.025,
            ),
        ] {
            let (mis_img, _) = render_cpu(&scene, &cam, w, h, mis_spp, 8, 8);
            let (restir_img, _) = render_cpu_restir(&scene, &cam, w, h, restir_spp, 8, 8);
            let mean = |img: &[Color]| {
                let sum = img.iter().copied().fold(Color::default(), |a, b| a + b);
                sum / img.len() as f64
            };
            let m_mis = mean(&mis_img);
            let m_res = mean(&restir_img);
            let diff = (m_mis - m_res).length();
            assert!(
                diff < tol,
                "{name}: CPU MIS mean {m_mis:?} vs ReSTIR mean {m_res:?} (diff={diff:.4} >= {tol})"
            );
        }
    }
}
