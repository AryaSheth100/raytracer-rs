use crate::rng::Rng;
use crate::vec3::{Color, Vec3};
use std::f64::consts::{PI, TAU};

const DELTA_ROUGHNESS: f64 = 1e-3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Material {
    /// Matte surface that scatters light with a cosine-weighted Lambertian BRDF.
    Lambertian { albedo: Color },
    /// Microfacet conductor (GGX + Schlick Fresnel with `F0 = albedo`); roughness = 0 is a mirror.
    Metal { albedo: Color, roughness: f64 },
    /// Microfacet dielectric (Walter et al. 2007 GGX); roughness = 0 is perfect glass.
    /// `ior` is the index at the sodium d-line (587.6 nm). `dispersion` is Cauchy's B
    /// coefficient in µm² (0 = non-dispersive; BK7 ≈ 0.0042, dense flint ≈ 0.012):
    /// n(λ) = ior + B·(1/λ² − 1/λ_d²). Dispersive glass makes paths spectral (see `spectral`).
    ///
    /// `absorption` is the interior medium's absorption coefficient σa per unit length (RGB;
    /// all zero = clear glass): light travelling a distance d inside is attenuated by
    /// exp(−σa·d) (Beer–Lambert), so thick parts look more saturated than thin ones.
    /// Stored as f32 so `Material` (copied into every triangle) stays 40 bytes.
    Dielectric { ior: f64, roughness: f64, dispersion: f32, absorption: [f32; 3] },
    /// Light source emitting constant radiance.
    Emissive { color: Color },
}

#[derive(Clone, Copy, Debug)]
pub struct BsdfSample {
    pub wi: Vec3,
    pub f: Color,
    pub pdf: f64,
    pub is_specular: bool,
}

/// Local shading frame and BSDF evaluator/sampler at a surface hit point.
/// `normal` always faces the outgoing direction `wo` (`dot(wo, normal) >= 0`).
pub struct Bsdf {
    pub material: Material,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub bitangent: Vec3,
    pub front_face: bool,
}

impl Bsdf {
    /// Build a BSDF with a branchless orthonormal basis (Duff et al. 2017).
    pub fn new(material: Material, normal: Vec3, front_face: bool) -> Self {
        let sign = if normal.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + normal.z);
        let b = normal.x * normal.y * a;
        let tangent = Vec3::new(
            1.0 + sign * normal.x * normal.x * a,
            sign * b,
            -sign * normal.x,
        );
        let bitangent = Vec3::new(b, sign + normal.y * normal.y * a, -normal.y);
        Self {
            material,
            normal,
            tangent,
            bitangent,
            front_face,
        }
    }

    #[inline]
    fn to_local(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            v.dot(self.tangent),
            v.dot(self.bitangent),
            v.dot(self.normal),
        )
    }

    #[inline]
    fn to_world(&self, v: Vec3) -> Vec3 {
        self.tangent * v.x + self.bitangent * v.y + self.normal * v.z
    }

    /// True if the BSDF is a Dirac delta distribution (must skip NEE/MIS).
    pub fn is_delta(&self) -> bool {
        match self.material {
            Material::Metal { roughness, .. } => roughness < DELTA_ROUGHNESS,
            Material::Dielectric { roughness, .. } => roughness < DELTA_ROUGHNESS,
            Material::Lambertian { .. } | Material::Emissive { .. } => false,
        }
    }

    /// Sample an incoming direction `wi` given outgoing `wo` (world space, unit).
    pub fn sample(&self, wo: Vec3, rng: &mut Rng) -> BsdfSample {
        let wo_l = self.to_local(wo);
        if wo_l.z <= 1e-8 {
            return BsdfSample {
                wi: self.normal,
                f: Color::default(),
                pdf: 0.0,
                is_specular: false,
            };
        }

        match self.material {
            Material::Lambertian { albedo } => {
                // Malley's method: uniform disk projected onto hemisphere -> cos(theta)/pi.
                let u1 = rng.next_f64();
                let u2 = rng.next_f64();
                let r = u1.sqrt();
                let phi = TAU * u2;
                let z = (1.0 - u1).max(0.0).sqrt();
                let wi_l = Vec3::new(r * phi.cos(), r * phi.sin(), z);
                if wi_l.z <= 1e-8 {
                    return BsdfSample {
                        wi: self.normal,
                        f: Color::default(),
                        pdf: 0.0,
                        is_specular: false,
                    };
                }
                BsdfSample {
                    wi: self.to_world(wi_l).unit(),
                    f: albedo / PI,
                    pdf: wi_l.z / PI,
                    is_specular: false,
                }
            }
            Material::Metal { albedo, roughness } => {
                if roughness < DELTA_ROUGHNESS {
                    let wi_l = Vec3::new(-wo_l.x, -wo_l.y, wo_l.z);
                    let f = schlick_color(wo_l.z, albedo) / wi_l.z.max(1e-8);
                    return BsdfSample {
                        wi: self.to_world(wi_l).unit(),
                        f,
                        pdf: 1.0,
                        is_specular: true,
                    };
                }
                let alpha = roughness * roughness;
                let h = sample_ggx_vndf(wo_l, alpha, rng.next_f64(), rng.next_f64());
                let wi_l = (-wo_l).reflect(h);
                if wi_l.z <= 1e-8 {
                    return BsdfSample {
                        wi: self.normal,
                        f: Color::default(),
                        pdf: 0.0,
                        is_specular: false,
                    };
                }
                let f = eval_ggx_metal_local(wo_l, wi_l, albedo, alpha);
                let pdf = pdf_ggx_metal_local(wo_l, wi_l, alpha);
                BsdfSample {
                    wi: self.to_world(wi_l).unit(),
                    f,
                    pdf,
                    is_specular: false,
                }
            }
            Material::Dielectric { ior, roughness, .. } => {
                let (eta_o, eta_i) = if self.front_face {
                    (1.0, ior)
                } else {
                    (ior, 1.0)
                };
                let eta = eta_o / eta_i;

                if roughness < DELTA_ROUGHNESS {
                    let f_r = fresnel_dielectric(wo_l.z, eta_o, eta_i);
                    if rng.next_f64() < f_r {
                        let wi_l = Vec3::new(-wo_l.x, -wo_l.y, wo_l.z);
                        let pdf = f_r.max(1e-12);
                        return BsdfSample {
                            wi: self.to_world(wi_l).unit(),
                            f: Color::new(f_r, f_r, f_r) / wi_l.z.max(1e-8),
                            pdf,
                            is_specular: true,
                        };
                    } else {
                        let sin_o_sq = (1.0 - wo_l.z * wo_l.z).max(0.0);
                        let sin_t_sq = eta * eta * sin_o_sq;
                        if sin_t_sq >= 1.0 {
                            let wi_l = Vec3::new(-wo_l.x, -wo_l.y, wo_l.z);
                            return BsdfSample {
                                wi: self.to_world(wi_l).unit(),
                                f: Color::new(1.0, 1.0, 1.0) / wi_l.z.max(1e-8),
                                pdf: 1.0,
                                is_specular: true,
                            };
                        }
                        let cos_t = (1.0 - sin_t_sq).sqrt();
                        let wi_l = Vec3::new(-eta * wo_l.x, -eta * wo_l.y, -cos_t);
                        let t_prob = (1.0 - f_r).max(1e-12);
                        // Radiance scaling (eta_o / eta_i)^2 for adjoint transport.
                        let scale = (1.0 - f_r) * eta * eta / cos_t.max(1e-8);
                        return BsdfSample {
                            wi: self.to_world(wi_l).unit(),
                            f: Color::new(scale, scale, scale),
                            pdf: t_prob,
                            is_specular: true,
                        };
                    }
                }

                let alpha = roughness * roughness;
                let h = sample_ggx_vndf(wo_l, alpha, rng.next_f64(), rng.next_f64());
                let cos_oh = wo_l.dot(h).clamp(0.0, 1.0);
                let f_r = fresnel_dielectric(cos_oh, eta_o, eta_i);
                let wi_l = if rng.next_f64() < f_r {
                    let r = (-wo_l).reflect(h);
                    if r.z <= 1e-8 {
                        return BsdfSample {
                            wi: self.normal,
                            f: Color::default(),
                            pdf: 0.0,
                            is_specular: false,
                        };
                    }
                    r
                } else {
                    let sin_t_sq = eta * eta * (1.0 - cos_oh * cos_oh).max(0.0);
                    if sin_t_sq >= 1.0 {
                        return BsdfSample {
                            wi: self.normal,
                            f: Color::default(),
                            pdf: 0.0,
                            is_specular: false,
                        };
                    }
                    let cos_ih = -(1.0 - sin_t_sq).sqrt();
                    let t = h * (eta * cos_oh + cos_ih) - wo_l * eta;
                    if t.z >= -1e-8 {
                        return BsdfSample {
                            wi: self.normal,
                            f: Color::default(),
                            pdf: 0.0,
                            is_specular: false,
                        };
                    }
                    t.unit()
                };

                let f = eval_ggx_dielectric_local(wo_l, wi_l, eta_o, eta_i, alpha);
                let pdf = pdf_ggx_dielectric_local(wo_l, wi_l, eta_o, eta_i, alpha);
                BsdfSample {
                    wi: self.to_world(wi_l).unit(),
                    f,
                    pdf,
                    is_specular: false,
                }
            }
            Material::Emissive { .. } => BsdfSample {
                wi: self.normal,
                f: Color::default(),
                pdf: 0.0,
                is_specular: false,
            },
        }
    }

    /// Evaluate `f(wo, wi)` for non-delta BSDFs (world space, unit vectors).
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> Color {
        let wo_l = self.to_local(wo);
        let wi_l = self.to_local(wi);
        if wo_l.z <= 1e-8 {
            return Color::default();
        }
        match self.material {
            Material::Lambertian { albedo } => {
                if wi_l.z > 1e-8 {
                    albedo / PI
                } else {
                    Color::default()
                }
            }
            Material::Metal { albedo, roughness } => {
                if roughness < DELTA_ROUGHNESS || wi_l.z <= 1e-8 {
                    return Color::default();
                }
                eval_ggx_metal_local(wo_l, wi_l, albedo, roughness * roughness)
            }
            Material::Dielectric { ior, roughness, .. } => {
                if roughness < DELTA_ROUGHNESS {
                    return Color::default();
                }
                let (eta_o, eta_i) = if self.front_face {
                    (1.0, ior)
                } else {
                    (ior, 1.0)
                };
                eval_ggx_dielectric_local(wo_l, wi_l, eta_o, eta_i, roughness * roughness)
            }
            Material::Emissive { .. } => Color::default(),
        }
    }

    /// Evaluate the sampling PDF `p(wo -> wi)` with respect to solid angle.
    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f64 {
        let wo_l = self.to_local(wo);
        let wi_l = self.to_local(wi);
        if wo_l.z <= 1e-8 {
            return 0.0;
        }
        match self.material {
            Material::Lambertian { .. } => {
                if wi_l.z > 1e-8 {
                    wi_l.z / PI
                } else {
                    0.0
                }
            }
            Material::Metal { roughness, .. } => {
                if roughness < DELTA_ROUGHNESS || wi_l.z <= 1e-8 {
                    return 0.0;
                }
                pdf_ggx_metal_local(wo_l, wi_l, roughness * roughness)
            }
            Material::Dielectric { ior, roughness, .. } => {
                if roughness < DELTA_ROUGHNESS {
                    return 0.0;
                }
                let (eta_o, eta_i) = if self.front_face {
                    (1.0, ior)
                } else {
                    (ior, 1.0)
                };
                pdf_ggx_dielectric_local(wo_l, wi_l, eta_o, eta_i, roughness * roughness)
            }
            Material::Emissive { .. } => 0.0,
        }
    }
}

/// Veach's power heuristic (beta = 2), overflow-safe.
#[inline]
pub fn power_heuristic(pdf_a: f64, pdf_b: f64) -> f64 {
    if pdf_a <= 0.0 {
        return 0.0;
    }
    let r = pdf_b / pdf_a;
    1.0 / (1.0 + r * r)
}

/// Schlick Fresnel approximation for conductors (`F0` = normal-incidence reflectance).
#[inline]
pub fn schlick_color(cos_theta: f64, f0: Color) -> Color {
    let x = (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5);
    Color::new(
        f0.x + (1.0 - f0.x) * x,
        f0.y + (1.0 - f0.y) * x,
        f0.z + (1.0 - f0.z) * x,
    )
}

/// Exact unpolarized dielectric Fresnel reflectance (handles TIR automatically).
#[inline]
pub fn fresnel_dielectric(cos_theta_i: f64, eta_i: f64, eta_t: f64) -> f64 {
    let cos_i = cos_theta_i.clamp(0.0, 1.0);
    let sin_i_sq = (1.0 - cos_i * cos_i).max(0.0);
    let eta = eta_i / eta_t;
    let sin_t_sq = eta * eta * sin_i_sq;
    if sin_t_sq >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin_t_sq).sqrt();
    let r_par = (eta_t * cos_i - eta_i * cos_t) / (eta_t * cos_i + eta_i * cos_t);
    let r_perp = (eta_i * cos_i - eta_t * cos_t) / (eta_i * cos_i + eta_t * cos_t);
    0.5 * (r_par * r_par + r_perp * r_perp)
}

/// Isotropic GGX normal distribution function `D(h)`.
#[inline]
fn ggx_d(h: Vec3, alpha: f64) -> f64 {
    if h.z <= 0.0 {
        return 0.0;
    }
    let a2 = alpha * alpha;
    let denom = h.z * h.z * (a2 - 1.0) + 1.0;
    a2 / (PI * denom * denom)
}

/// Smith masking auxiliary function `Lambda(v)` for isotropic GGX.
#[inline]
fn ggx_lambda(v: Vec3, alpha: f64) -> f64 {
    let abs_vz = v.z.abs();
    if abs_vz < 1e-8 {
        return 1e8;
    }
    let a2 = alpha * alpha;
    let sin2 = (1.0 - abs_vz * abs_vz).max(0.0);
    let root = (abs_vz * abs_vz + a2 * sin2).sqrt();
    (root - abs_vz) / (2.0 * abs_vz)
}

/// Single-direction Smith masking `G1(v) = 1 / (1 + Lambda(v))`.
#[inline]
fn ggx_g1(v: Vec3, alpha: f64) -> f64 {
    let abs_vz = v.z.abs();
    if abs_vz < 1e-8 {
        return 0.0;
    }
    1.0 / (1.0 + ggx_lambda(v, alpha))
}

/// Height-correlated Smith masking-shadowing `G2(wo, wi) = 1 / (1 + Lambda(wo) + Lambda(wi))`.
#[inline]
fn ggx_g2(wo: Vec3, wi: Vec3, alpha: f64) -> f64 {
    if wo.z.abs() < 1e-8 || wi.z.abs() < 1e-8 {
        return 0.0;
    }
    1.0 / (1.0 + ggx_lambda(wo, alpha) + ggx_lambda(wi, alpha))
}

/// Heitz (2018) "Sampling the GGX Distribution of Visible Normals".
fn sample_ggx_vndf(wo: Vec3, alpha: f64, u1: f64, u2: f64) -> Vec3 {
    let vh = Vec3::new(alpha * wo.x, alpha * wo.y, wo.z).unit();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 1e-12 {
        Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt()
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let t2 = vh.cross(t1);

    let r = u1.sqrt();
    let phi = TAU * u2;
    let p1 = r * phi.cos();
    let mut p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;

    let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).unit()
}

fn eval_ggx_metal_local(wo: Vec3, wi: Vec3, albedo: Color, alpha: f64) -> Color {
    if wo.z <= 1e-8 || wi.z <= 1e-8 {
        return Color::default();
    }
    let h_raw = wo + wi;
    if h_raw.dot(h_raw) < 1e-16 {
        return Color::default();
    }
    let h = h_raw.unit();
    let d = ggx_d(h, alpha);
    let g = ggx_g2(wo, wi, alpha);
    let f = schlick_color(wo.dot(h), albedo);
    f * (d * g / (4.0 * wo.z * wi.z))
}

fn pdf_ggx_metal_local(wo: Vec3, wi: Vec3, alpha: f64) -> f64 {
    if wo.z <= 1e-8 || wi.z <= 1e-8 {
        return 0.0;
    }
    let h_raw = wo + wi;
    if h_raw.dot(h_raw) < 1e-16 {
        return 0.0;
    }
    let h = h_raw.unit();
    ggx_g1(wo, alpha) * ggx_d(h, alpha) / (4.0 * wo.z)
}

fn eval_ggx_dielectric_local(
    wo: Vec3,
    wi: Vec3,
    eta_o: f64,
    eta_i: f64,
    alpha: f64,
) -> Color {
    if wo.z <= 1e-8 || wi.z.abs() <= 1e-8 {
        return Color::default();
    }
    if wi.z > 0.0 {
        let h_raw = wo + wi;
        if h_raw.dot(h_raw) < 1e-16 {
            return Color::default();
        }
        let h = h_raw.unit();
        let f_r = fresnel_dielectric(wo.dot(h), eta_o, eta_i);
        let val = ggx_d(h, alpha) * ggx_g2(wo, wi, alpha) * f_r / (4.0 * wo.z * wi.z);
        Color::new(val, val, val)
    } else {
        let h_raw = -(wo * eta_o + wi * eta_i);
        if h_raw.dot(h_raw) < 1e-16 {
            return Color::default();
        }
        let mut h = h_raw.unit();
        if h.z < 0.0 {
            h = -h;
        }
        let cos_oh = wo.dot(h);
        let cos_ih = wi.dot(h);
        if cos_oh <= 0.0 || cos_ih >= 0.0 {
            return Color::default();
        }
        let denom = eta_o * cos_oh + eta_i * cos_ih;
        if denom.abs() < 1e-8 {
            return Color::default();
        }
        let f_r = fresnel_dielectric(cos_oh, eta_o, eta_i);
        let d = ggx_d(h, alpha);
        let g = ggx_g2(wo, wi, alpha);
        // Walter et al. (2007) Eq. 21 (radiance transport: eta_o^2 in numerator)
        let val = (cos_oh * (-cos_ih)) / (wo.z * (-wi.z))
            * (eta_o * eta_o * (1.0 - f_r) * g * d)
            / (denom * denom);
        Color::new(val, val, val)
    }
}

fn pdf_ggx_dielectric_local(
    wo: Vec3,
    wi: Vec3,
    eta_o: f64,
    eta_i: f64,
    alpha: f64,
) -> f64 {
    if wo.z <= 1e-8 || wi.z.abs() <= 1e-8 {
        return 0.0;
    }
    if wi.z > 0.0 {
        let h_raw = wo + wi;
        if h_raw.dot(h_raw) < 1e-16 {
            return 0.0;
        }
        let h = h_raw.unit();
        let f_r = fresnel_dielectric(wo.dot(h), eta_o, eta_i);
        f_r * ggx_g1(wo, alpha) * ggx_d(h, alpha) / (4.0 * wo.z)
    } else {
        let h_raw = -(wo * eta_o + wi * eta_i);
        if h_raw.dot(h_raw) < 1e-16 {
            return 0.0;
        }
        let mut h = h_raw.unit();
        if h.z < 0.0 {
            h = -h;
        }
        let cos_oh = wo.dot(h);
        let cos_ih = wi.dot(h);
        if cos_oh <= 0.0 || cos_ih >= 0.0 {
            return 0.0;
        }
        let denom = eta_o * cos_oh + eta_i * cos_ih;
        if denom.abs() < 1e-8 {
            return 0.0;
        }
        let f_r = fresnel_dielectric(cos_oh, eta_o, eta_i);
        let dwh_dwi = (eta_i * eta_i * (-cos_ih)) / (denom * denom);
        let vndf_pdf = ggx_g1(wo, alpha) * cos_oh * ggx_d(h, alpha) / wo.z;
        (1.0 - f_r) * vndf_pdf * dwh_dwi
    }
}

#[cfg(test)]
mod size_probe {
    /// `Material` is copied into every triangle; dispersion/absorption must not grow it.
    #[test]
    fn material_stays_40_bytes() {
        assert_eq!(std::mem::size_of::<super::Material>(), 40);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggx_vndf_pdf_integrates_to_one_over_hemisphere() {
        let n = Vec3::new(0.2, 0.9, -0.3).unit();
        let mut rng = Rng::new(123);
        for &roughness in &[0.25, 0.5, 0.8] {
            let alpha = roughness * roughness;
            let bsdf = Bsdf::new(
                Material::Metal {
                    albedo: Color::new(0.9, 0.8, 0.7),
                    roughness,
                },
                n,
                true,
            );
            let wo = (n * 0.8 + bsdf.tangent * 0.4 + bsdf.bitangent * 0.2).unit();
            let wo_l = bsdf.to_local(wo);

            // 1. Check VNDF D_{wo}(h) integrates to 1.0 over the upper hemisphere of h.
            let samples = 400_000;
            let mut sum_vndf = 0.0;
            let mut sum_wi_pdf = 0.0;
            for _ in 0..samples {
                let z = rng.next_f64();
                let r = (1.0 - z * z).max(0.0).sqrt();
                let phi = TAU * rng.next_f64();
                let dir_l = Vec3::new(r * phi.cos(), r * phi.sin(), z);
                let cos_oh = wo_l.dot(dir_l).max(0.0);
                sum_vndf += ggx_g1(wo_l, alpha) * cos_oh * ggx_d(dir_l, alpha) / wo_l.z;
                let wi = bsdf.to_world(dir_l).unit();
                sum_wi_pdf += bsdf.pdf(wo, wi);
            }
            let vndf_integral = (2.0 * PI) * sum_vndf / samples as f64;
            assert!(
                (vndf_integral - 1.0).abs() < 0.015,
                "VNDF D_wo(h) integral for roughness={roughness} was {vndf_integral} (expected 1.0)"
            );

            // 2. Reflected BSDF pdf integrates to the fraction of VNDF samples that stay above horizon.
            let sample_n = 100_000;
            let mut accepted = 0usize;
            for _ in 0..sample_n {
                if bsdf.sample(wo, &mut rng).pdf > 0.0 {
                    accepted += 1;
                }
            }
            let accept_rate = accepted as f64 / sample_n as f64;
            let wi_integral = (2.0 * PI) * sum_wi_pdf / samples as f64;
            assert!(
                (wi_integral - accept_rate).abs() < 0.02,
                "GGX pdf integral={wi_integral} vs accept_rate={accept_rate} for roughness={roughness}"
            );
        }
    }

    #[test]
    fn ggx_sample_matches_eval_and_pdf_separately() {
        let n = Vec3::new(0.0, 1.0, 0.0);
        let mut rng = Rng::new(456);
        let materials = [
            Material::Lambertian {
                albedo: Color::new(0.7, 0.4, 0.2),
            },
            Material::Metal {
                albedo: Color::new(0.95, 0.7, 0.4),
                roughness: 0.25,
            },
            Material::Dielectric {
                ior: 1.5,
                roughness: 0.3,
                dispersion: 0.0,
                absorption: [0.0; 3],
            },
        ];
        for &mat in &materials {
            for &front in &[true, false] {
                let bsdf = Bsdf::new(mat, n, front);
                let wo = Vec3::new(0.4, 0.7, -0.3).unit();
                for _ in 0..500 {
                    let s = bsdf.sample(wo, &mut rng);
                    if s.pdf <= 0.0 {
                        continue;
                    }
                    let eval_f = bsdf.eval(wo, s.wi);
                    let eval_pdf = bsdf.pdf(wo, s.wi);
                    assert!(
                        (s.pdf - eval_pdf).abs() < 1e-9,
                        "pdf mismatch: sample={} vs pdf()={}",
                        s.pdf,
                        eval_pdf
                    );
                    let ratio_sample = s.f / s.pdf;
                    let ratio_eval = eval_f / eval_pdf;
                    assert!(
                        (ratio_sample - ratio_eval).length() < 1e-9,
                        "f/pdf mismatch: {ratio_sample:?} vs {ratio_eval:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn ggx_reflection_reciprocity() {
        let n = Vec3::new(-0.1, 0.95, 0.3).unit();
        let mut rng = Rng::new(789);
        let mats = [
            Material::Metal {
                albedo: Color::new(0.9, 0.6, 0.3),
                roughness: 0.3,
            },
            Material::Dielectric {
                ior: 1.5,
                roughness: 0.4,
                dispersion: 0.0,
                absorption: [0.0; 3],
            },
        ];
        for &mat in &mats {
            let bsdf = Bsdf::new(mat, n, true);
            for _ in 0..500 {
                let rand_hemi = |rng: &mut Rng| {
                    let z = rng.range(0.05, 1.0);
                    let r = (1.0 - z * z).sqrt();
                    let phi = TAU * rng.next_f64();
                    (bsdf.tangent * (r * phi.cos())
                        + bsdf.bitangent * (r * phi.sin())
                        + bsdf.normal * z)
                        .unit()
                };
                let wo = rand_hemi(&mut rng);
                let wi = rand_hemi(&mut rng);
                let f1 = bsdf.eval(wo, wi);
                let f2 = bsdf.eval(wi, wo);
                assert!(
                    (f1 - f2).length() < 1e-11,
                    "reciprocity violated: f(wo,wi)={f1:?} vs f(wi,wo)={f2:?}"
                );
            }
        }
    }

    #[test]
    fn rough_dielectric_pdf_integrates_to_one_over_sphere() {
        let n = Vec3::new(0.0, 1.0, 0.0);
        let mut rng = Rng::new(321);
        for &front in &[true, false] {
            let bsdf = Bsdf::new(
                Material::Dielectric {
                    ior: 1.5,
                    roughness: 0.35,
                    dispersion: 0.0,
                    absorption: [0.0; 3],
                },
                n,
                front,
            );
            let wo = Vec3::new(0.3, 0.85, 0.2).unit();
            let samples = 500_000;
            let mut sum = 0.0;
            for _ in 0..samples {
                let z = rng.range(-1.0, 1.0);
                let r = (1.0 - z * z).max(0.0).sqrt();
                let phi = TAU * rng.next_f64();
                let wi = Vec3::new(r * phi.cos(), z, r * phi.sin());
                sum += bsdf.pdf(wo, wi);
            }
            let integral = (4.0 * PI) * sum / samples as f64;
            assert!(
                (integral - 1.0).abs() < 0.03,
                "rough dielectric sphere integral (front={front}) was {integral}"
            );
        }
    }

    #[test]
    fn zero_roughness_degenerates_to_delta_specular() {
        let n = Vec3::new(0.0, 1.0, 0.0);
        let mut rng = Rng::new(11);
        let metal = Bsdf::new(
            Material::Metal {
                albedo: Color::new(0.8, 0.7, 0.6),
                roughness: 0.0,
            },
            n,
            true,
        );
        assert!(metal.is_delta());
        let wo = Vec3::new(1.0, 1.0, 0.0).unit();
        let s = metal.sample(wo, &mut rng);
        assert!(s.is_specular);
        assert!((s.wi - Vec3::new(-1.0, 1.0, 0.0).unit()).length() < 1e-12);
        assert_eq!(metal.eval(wo, s.wi), Color::default());
        assert_eq!(metal.pdf(wo, s.wi), 0.0);

        let glass = Bsdf::new(
            Material::Dielectric {
                ior: 1.5,
                roughness: 0.0,
                dispersion: 0.0,
                absorption: [0.0; 3],
            },
            n,
            true,
        );
        assert!(glass.is_delta());
        let gs = glass.sample(wo, &mut rng);
        assert!(gs.is_specular);
        assert!(gs.wi.length() > 0.99);
    }
}
