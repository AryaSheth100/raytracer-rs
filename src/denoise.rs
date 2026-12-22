//! Edge-avoiding À-trous wavelet denoiser (Dammertz et al. 2010) with
//! SVGF-style variance-guided luminance weights (Schied et al. 2017).

use crate::vec3::{Color, Vec3};

pub const ALBEDO_EPS: f64 = 1e-3;
pub const B3_WEIGHTS: [f64; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiseMode {
    None,
    Atrous,
}

#[derive(Clone, Copy, Debug)]
pub struct DenoiseConfig {
    pub iterations: u32,
    pub sigma_normal: f64,
    pub sigma_depth: f64,
    pub sigma_albedo: f64,
    pub sigma_luma: f64,
    /// Optional 3x3 outlier clamp (`mean_8 + k * std_8 + 0.05`) in demodulated
    /// space. Disabled (`None`) by default so highlights/caustics are unbiased.
    pub firefly_threshold: Option<f64>,
    /// Blend the filtered image back towards the noisy input where the filter's estimated
    /// blur (bias) outweighs the input's noise (see `blend_weight`). Keeps glossy
    /// reflections sharp and lets the result converge to the unfiltered image.
    pub detail_recovery: bool,
}

/// Samples per pixel from which `detail_recovery` is applied: below this the per-pixel
/// variance estimate is too unreliable and noise leaks back in (measured on six scenes).
pub const RECOVERY_MIN_SPP: u32 = 8;
/// The interactive viewers suppress fireflies only below this many samples, so the
/// accumulated image still converges to the unbiased result.
pub const VIEWER_FIREFLY_MAX_SPP: u32 = 64;

/// Radius of the window over which the filter's bias is estimated.
pub const RECOVERY_RADIUS: i32 = 3;
/// Excess of the mean squared residual over the noise variance that counts as bias. Above 1
/// because both are noisy estimates; without the margin plain noise leaks back in.
pub const RECOVERY_NOISE_MARGIN: f64 = 1.5;

/// Weight of the noisy input when combining it with the filtered image.
///
/// Over a small window, E[(filtered - noisy)^2] = bias^2 + noise variance (the filtered
/// image's own noise is small). Subtracting the known variance leaves the bias, and the
/// combination with the least mean squared error weights the noisy input by
/// bias^2 / (bias^2 + variance).
#[inline]
pub fn blend_weight(mean_sq_residual: f64, mean_variance: f64) -> f64 {
    let bias_sq = (mean_sq_residual - RECOVERY_NOISE_MARGIN * mean_variance).max(0.0);
    bias_sq / (bias_sq + mean_variance + 1e-12)
}

impl Default for DenoiseConfig {
    fn default() -> Self {
        Self {
            iterations: 5,
            sigma_normal: 0.2,
            sigma_depth: 1.0,
            sigma_albedo: 0.2,
            sigma_luma: 4.0,
            firefly_threshold: None,
            detail_recovery: true,
        }
    }
}

impl DenoiseConfig {
    /// This configuration for an image with `spp` samples per pixel.
    pub fn for_spp(self, spp: u32) -> Self {
        Self { detail_recovery: self.detail_recovery && spp >= RECOVERY_MIN_SPP, ..self }
    }

    /// Settings of the interactive viewers: also suppress fireflies while samples are few.
    pub fn viewer(self, spp: u32) -> Self {
        let firefly_threshold = if spp < VIEWER_FIREFLY_MAX_SPP { Some(4.0) } else { self.firefly_threshold };
        Self { firefly_threshold, ..self }.for_spp(spp)
    }
}

/// Linear per-pixel color and auxiliary feature buffers (AOVs) in top-to-bottom row order.
pub struct AovBuffers {
    pub width: usize,
    pub height: usize,
    pub color: Vec<Color>,
    pub albedo: Vec<Color>,
    pub normal: Vec<Vec3>,
    pub depth: Vec<f64>,
    /// Per-pixel variance of the pixel mean luminance `Var(mean_luma)`.
    pub variance: Vec<f64>,
}

#[inline]
pub fn luminance(c: Color) -> f64 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

#[inline]
fn demod_channel(c: f64, a: f64) -> f64 {
    c / a.max(ALBEDO_EPS)
}

#[inline]
fn remod_channel(c: f64, a: f64) -> f64 {
    c * a.max(ALBEDO_EPS)
}

#[inline]
fn demodulate_color(c: Color, a: Color) -> Color {
    Color::new(
        demod_channel(c.x, a.x),
        demod_channel(c.y, a.y),
        demod_channel(c.z, a.z),
    )
}

#[inline]
fn remodulate_color(c: Color, a: Color) -> Color {
    Color::new(
        remod_channel(c.x, a.x),
        remod_channel(c.y, a.y),
        remod_channel(c.z, a.z),
    )
}

#[inline]
fn demodulate_variance(var: f64, albedo: Color) -> f64 {
    let a_luma = luminance(albedo);
    if a_luma > ALBEDO_EPS {
        var / (a_luma * a_luma)
    } else {
        var
    }
}

/// Run a row-parallel closure over `out` split evenly across `threads`.
fn parallel_rows<T: Send>(out: &mut [T], w: usize, h: usize, threads: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if h == 0 || w == 0 {
        return;
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        f(0, out);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let workers = threads.max(1).min(h);
        if workers == 1 {
            f(0, out);
            return;
        }
        let chunk_rows = h.div_ceil(workers);
        std::thread::scope(|s| {
            for (chunk_idx, chunk) in out.chunks_mut(chunk_rows * w).enumerate() {
                let start_y = chunk_idx * chunk_rows;
                let f_ref = &f;
                s.spawn(move || f_ref(start_y, chunk));
            }
        });
    }
}

/// Estimate per-pixel luminance variance from a 3x3 bilateral neighborhood
/// (used when `samples < 2`, where sample-to-sample variance is unavailable).
pub fn compute_spatial_variance_cpu(
    aovs: &AovBuffers,
    cfg: &DenoiseConfig,
    threads: usize,
) -> Vec<f64> {
    let (w, h) = (aovs.width, aovs.height);
    let mut out = vec![0.0; w * h];
    let sigma_n_sq = cfg.sigma_normal * cfg.sigma_normal;
    let sigma_a_sq = cfg.sigma_albedo * cfg.sigma_albedo;

    parallel_rows(&mut out, w, h, threads, |start_y, chunk| {
        let rows = chunk.len() / w;
        for ly in 0..rows {
            let y = start_y + ly;
            for x in 0..w {
                let p = y * w + x;
                let n_p = aovs.normal[p];
                let z_p = aovs.depth[p];
                let a_p = aovs.albedo[p];

                let mut sum_w = 0.0;
                let mut sum_y = 0.0;
                let mut sum_y2 = 0.0;

                for dy in -1i32..=1 {
                    let qy = y as i32 + dy;
                    if qy < 0 || qy >= h as i32 {
                        continue;
                    }
                    for dx in -1i32..=1 {
                        let qx = x as i32 + dx;
                        if qx < 0 || qx >= w as i32 {
                            continue;
                        }
                        let q = qy as usize * w + qx as usize;
                        let w_edge = if dx == 0 && dy == 0 {
                            1.0
                        } else {
                            let dn = n_p - aovs.normal[q];
                            let wn = (-dn.dot(dn) / sigma_n_sq).exp();
                            let dz = (z_p - aovs.depth[q]).abs();
                            let wz = (-dz / (cfg.sigma_depth * (0.05 * z_p + 1e-4))).exp();
                            let da = a_p - aovs.albedo[q];
                            let wa = (-da.dot(da) / sigma_a_sq).exp();
                            wn * wz * wa
                        };
                        let lq = luminance(aovs.color[q]);
                        sum_w += w_edge;
                        sum_y += w_edge * lq;
                        sum_y2 += w_edge * lq * lq;
                    }
                }
                let mean = sum_y / sum_w;
                let mean2 = sum_y2 / sum_w;
                chunk[ly * w + x] = (mean2 - mean * mean).max(0.0);
            }
        }
    });

    out
}

/// Min-magnitude finite-difference depth gradient `(dz/dx, dz/dy)` so silhouette
/// boundaries pick the interior surface slope rather than jumping across gaps.
fn compute_depth_gradients(depth: &[f64], w: usize, h: usize, threads: usize) -> Vec<(f64, f64)> {
    let mut grad = vec![(0.0, 0.0); w * h];
    parallel_rows(&mut grad, w, h, threads, |start_y, chunk| {
        let rows = chunk.len() / w;
        for ly in 0..rows {
            let y = start_y + ly;
            for x in 0..w {
                let p = y * w + x;
                let z = depth[p];
                let gx = match (x > 0, x + 1 < w) {
                    (true, true) => {
                        let dl = z - depth[p - 1];
                        let dr = depth[p + 1] - z;
                        if dl.abs() <= dr.abs() { dl } else { dr }
                    }
                    (true, false) => z - depth[p - 1],
                    (false, true) => depth[p + 1] - z,
                    (false, false) => 0.0,
                };
                let gy = match (y > 0, y + 1 < h) {
                    (true, true) => {
                        let du = z - depth[p - w];
                        let dd = depth[p + w] - z;
                        if du.abs() <= dd.abs() { du } else { dd }
                    }
                    (true, false) => z - depth[p - w],
                    (false, true) => depth[p + w] - z,
                    (false, false) => 0.0,
                };
                chunk[ly * w + x] = (gx, gy);
            }
        }
    });
    grad
}

#[derive(Clone, Copy, Default)]
struct DenoisePixel {
    color: Color,
    var: f64,
}

/// Run the multithreaded CPU edge-avoiding À-trous wavelet denoiser.
pub fn denoise_cpu(aovs: &AovBuffers, cfg: &DenoiseConfig, threads: usize) -> Vec<Color> {
    let w = aovs.width;
    let h = aovs.height;
    let n_px = w * h;
    assert_eq!(aovs.color.len(), n_px);
    assert_eq!(aovs.albedo.len(), n_px);
    assert_eq!(aovs.normal.len(), n_px);
    assert_eq!(aovs.depth.len(), n_px);
    assert_eq!(aovs.variance.len(), n_px);

    if n_px == 0 {
        return Vec::new();
    }

    // 1. Demodulate color & variance into `ping`.
    let mut ping = vec![DenoisePixel::default(); n_px];
    parallel_rows(&mut ping, w, h, threads, |start_y, chunk| {
        let rows = chunk.len() / w;
        for ly in 0..rows {
            let y = start_y + ly;
            for x in 0..w {
                let p = y * w + x;
                let a = aovs.albedo[p];
                chunk[ly * w + x] = DenoisePixel {
                    color: demodulate_color(aovs.color[p], a),
                    var: demodulate_variance(aovs.variance[p].max(0.0), a),
                };
            }
        }
    });

    // 2. 3x3 Gaussian variance prefilter (+ optional 3x3 neighbor firefly clamp).
    let mut pong = vec![DenoisePixel::default(); n_px];
    let gauss = [1.0, 2.0, 1.0];
    parallel_rows(&mut pong, w, h, threads, |start_y, chunk| {
        let rows = chunk.len() / w;
        for ly in 0..rows {
            let y = start_y + ly;
            for x in 0..w {
                let p = y * w + x;
                let mut sum_v = 0.0;
                let mut sum_w = 0.0;
                let mut sum_l = 0.0;
                let mut sum_l2 = 0.0;
                let mut count_8 = 0.0;

                for dy in -1i32..=1 {
                    let qy = y as i32 + dy;
                    if qy < 0 || qy >= h as i32 {
                        continue;
                    }
                    let wy = gauss[(dy + 1) as usize];
                    for dx in -1i32..=1 {
                        let qx = x as i32 + dx;
                        if qx < 0 || qx >= w as i32 {
                            continue;
                        }
                        let q = qy as usize * w + qx as usize;
                        let gw = wy * gauss[(dx + 1) as usize];
                        sum_v += gw * ping[q].var;
                        sum_w += gw;
                        if dx != 0 || dy != 0 {
                            let lq = luminance(ping[q].color);
                            sum_l += lq;
                            sum_l2 += lq * lq;
                            count_8 += 1.0;
                        }
                    }
                }

                let mut c = ping[p].color;
                if let Some(k) = cfg.firefly_threshold {
                    if count_8 > 0.0 {
                        let mean = sum_l / count_8;
                        let var = (sum_l2 / count_8 - mean * mean).max(0.0);
                        let limit = mean + k * var.sqrt() + 0.05;
                        let lc = luminance(c);
                        if lc > limit && lc > 1e-8 {
                            c = c * (limit / lc);
                        }
                    }
                }
                chunk[ly * w + x] = DenoisePixel {
                    color: c,
                    var: sum_v / sum_w,
                };
            }
        }
    });

    let depth_grad = compute_depth_gradients(&aovs.depth, w, h, threads);
    let sigma_n_sq = cfg.sigma_normal * cfg.sigma_normal;
    let sigma_a_sq = cfg.sigma_albedo * cfg.sigma_albedo;

    // 3. À-trous iterations (steps 1, 2, 4, 8, 16), starting with `pong` as input.
    let mut src_is_pong = true;
    for iter in 0..cfg.iterations {
        let step = 1i32 << iter;
        let (src, dst) = if src_is_pong {
            (&pong[..], &mut ping[..])
        } else {
            (&ping[..], &mut pong[..])
        };

        parallel_rows(dst, w, h, threads, |start_y, chunk| {
            let rows = chunk.len() / w;
            for ly in 0..rows {
                let y = start_y + ly;
                for x in 0..w {
                    let p = y * w + x;
                    let DenoisePixel { color: c_p, var: v_p } = src[p];
                    let l_p = luminance(c_p);
                    let n_p = aovs.normal[p];
                    let z_p = aovs.depth[p];
                    let a_p = aovs.albedo[p];
                    let (gzx, gzy) = depth_grad[p];
                    let l_denom = cfg.sigma_luma * (v_p.max(0.0) + 1e-10).sqrt();

                    let mut sum_c = Color::default();
                    let mut sum_w = 0.0;
                    let mut sum_w2_v = 0.0;

                    for dy in -2i32..=2 {
                        let qy = y as i32 + dy * step;
                        if qy < 0 || qy >= h as i32 {
                            continue;
                        }
                        let ky = B3_WEIGHTS[(dy + 2) as usize];
                        for dx in -2i32..=2 {
                            let qx = x as i32 + dx * step;
                            if qx < 0 || qx >= w as i32 {
                                continue;
                            }
                            let k = ky * B3_WEIGHTS[(dx + 2) as usize];
                            let q = qy as usize * w + qx as usize;
                            let DenoisePixel { color: c_q, var: v_q } = src[q];

                            let w_tap = if dx == 0 && dy == 0 {
                                k
                            } else {
                                let dn = n_p - aovs.normal[q];
                                let wn = (-dn.dot(dn) / sigma_n_sq).exp();

                                let dz = (z_p - aovs.depth[q]).abs();
                                let grad_proj =
                                    (gzx * (dx * step) as f64 + gzy * (dy * step) as f64).abs();
                                let z_denom = cfg.sigma_depth * (grad_proj + 0.02 * z_p + 1e-4);
                                let wz = (-dz / z_denom).exp();

                                let da = a_p - aovs.albedo[q];
                                let wa = (-da.dot(da) / sigma_a_sq).exp();

                                let dl = (l_p - luminance(c_q)).abs();
                                let wl = (-dl / l_denom).exp();

                                k * wn * wz * wa * wl
                            };

                            sum_c += c_q * w_tap;
                            sum_w += w_tap;
                            sum_w2_v += w_tap * w_tap * v_q;
                        }
                    }

                    chunk[ly * w + x] = DenoisePixel {
                        color: sum_c / sum_w,
                        var: sum_w2_v / (sum_w * sum_w),
                    };
                }
            }
        });

        src_is_pong = !src_is_pong;
    }

    // 4. Remodulate filtered irradiance by first-hit albedo.
    let final_demod = if src_is_pong { &pong } else { &ping };
    let mut out = vec![Color::default(); n_px];
    parallel_rows(&mut out, w, h, threads, |start_y, chunk| {
        let rows = chunk.len() / w;
        for ly in 0..rows {
            let y = start_y + ly;
            for x in 0..w {
                let p = y * w + x;
                let mut c = final_demod[p].color;
                if cfg.detail_recovery {
                    let r = RECOVERY_RADIUS;
                    let (mut sum_d2, mut sum_v, mut n) = (0.0, 0.0, 0.0);
                    for qy in (y as i32 - r).max(0)..=(y as i32 + r).min(h as i32 - 1) {
                        for qx in (x as i32 - r).max(0)..=(x as i32 + r).min(w as i32 - 1) {
                            let q = qy as usize * w + qx as usize;
                            let a = aovs.albedo[q];
                            let d = luminance(final_demod[q].color) - luminance(demodulate_color(aovs.color[q], a));
                            sum_d2 += d * d;
                            sum_v += demodulate_variance(aovs.variance[q].max(0.0), a);
                            n += 1.0;
                        }
                    }
                    let k = blend_weight(sum_d2 / n, sum_v / n);
                    c = c * (1.0 - k) + demodulate_color(aovs.color[p], aovs.albedo[p]) * k;
                }
                chunk[ly * w + x] = remodulate_color(c, aovs.albedo[p]);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_aovs(w: usize, h: usize, color: Color, albedo: Color, normal: Vec3, depth: f64, var: f64) -> AovBuffers {
        let n = w * h;
        AovBuffers {
            width: w,
            height: h,
            color: vec![color; n],
            albedo: vec![albedo; n],
            normal: vec![normal; n],
            depth: vec![depth; n],
            variance: vec![var; n],
        }
    }

    #[test]
    fn blend_weight_trusts_noisy_input_only_beyond_the_noise() {
        // Residual explained by noise alone: keep the filtered image.
        assert_eq!(blend_weight(0.01, 0.01), 0.0);
        // Residual far above the noise (the filter blurred real detail): keep the input.
        assert!(blend_weight(1.0, 0.001) > 0.99);
        assert_eq!(blend_weight(0.0, 0.0), 0.0);
    }

    /// A fine pattern the guide buffers cannot see (like a sharp reflection) with little
    /// noise: with the luminance guard loosened the filter blurs it, detail recovery restores it.
    #[test]
    fn detail_recovery_restores_blurred_low_noise_detail() {
        let (w, h) = (32, 32);
        let mut aovs = flat_aovs(w, h, Color::default(), Color::new(1.0, 1.0, 1.0), Vec3::new(0.0, 0.0, 1.0), 5.0, 1e-4);
        for (i, c) in aovs.color.iter_mut().enumerate() {
            let v = if (i % w + i / w) % 2 == 0 { 0.46 } else { 0.54 };
            *c = Color::new(v, v, v);
        }
        let err = |recover: bool| {
            let cfg = DenoiseConfig { detail_recovery: recover, sigma_luma: 100.0, ..Default::default() };
            let out = denoise_cpu(&aovs, &cfg, 2);
            out.iter().zip(&aovs.color).map(|(a, b)| (a.x - b.x).powi(2)).sum::<f64>()
        };
        assert!(err(true) < 0.35 * err(false), "with {} vs without {}", err(true), err(false));
    }

    #[test]
    fn atrous_constant_image_is_identity() {
        let c = Color::new(0.42, 0.71, 0.19);
        let a = Color::new(0.8, 0.5, 0.25);
        let aovs = flat_aovs(32, 24, c, a, Vec3::new(0.0, 1.0, 0.0), 5.0, 0.15);
        let out = denoise_cpu(&aovs, &DenoiseConfig::default(), 4);
        for (i, &p) in out.iter().enumerate() {
            assert!(
                (p.x - c.x).abs() < 1e-12
                    && (p.y - c.y).abs() < 1e-12
                    && (p.z - c.z).abs() < 1e-12,
                "constant image drifted at pixel {i}: {p:?} vs {c:?}"
            );
        }
    }

    #[test]
    fn atrous_preserves_hard_normal_edge() {
        let (w, h) = (40, 24);
        let mut aovs = flat_aovs(
            w,
            h,
            Color::new(1.0, 0.2, 0.1),
            Color::new(0.8, 0.8, 0.8),
            Vec3::new(1.0, 0.0, 0.0),
            5.0,
            1.0,
        );
        // Right half has orthogonal normal and different color
        let right_color = Color::new(0.1, 0.3, 0.9);
        for y in 0..h {
            for x in (w / 2)..w {
                let p = y * w + x;
                aovs.color[p] = right_color;
                aovs.normal[p] = Vec3::new(0.0, 1.0, 0.0);
            }
        }
        let out = denoise_cpu(&aovs, &DenoiseConfig::default(), 4);
        let left_color = Color::new(1.0, 0.2, 0.1);
        for y in 0..h {
            for x in 0..w {
                let expected = if x < w / 2 { left_color } else { right_color };
                let got = out[y * w + x];
                assert!(
                    (got - expected).length() < 1e-9,
                    "bleeding across hard normal edge at ({x},{y}): got={got:?}, expected={expected:?}"
                );
            }
        }
    }

    #[test]
    fn atrous_preserves_hard_depth_and_albedo_edges() {
        let (w, h) = (32, 20);
        let mut aovs = flat_aovs(
            w,
            h,
            Color::new(0.9, 0.9, 0.9),
            Color::new(0.8, 0.8, 0.8),
            Vec3::new(0.0, 0.0, 1.0),
            2.0,
            1.0,
        );
        for y in 0..h {
            for x in (w / 2)..w {
                let p = y * w + x;
                aovs.color[p] = Color::new(0.1, 0.1, 0.1);
                aovs.depth[p] = 20.0;
            }
        }
        let out_depth = denoise_cpu(&aovs, &DenoiseConfig::default(), 2);
        for y in 0..h {
            for x in 0..w {
                let expected = if x < w / 2 {
                    Color::new(0.9, 0.9, 0.9)
                } else {
                    Color::new(0.1, 0.1, 0.1)
                };
                assert!(
                    (out_depth[y * w + x] - expected).length() < 1e-7,
                    "depth edge leaked at ({x},{y}): {:?}",
                    out_depth[y * w + x]
                );
            }
        }

        // Same depth/normal, different albedo
        let mut aovs_alb = flat_aovs(
            w,
            h,
            Color::new(0.9, 0.1, 0.1),
            Color::new(0.9, 0.1, 0.1),
            Vec3::new(0.0, 0.0, 1.0),
            5.0,
            1.0,
        );
        for y in 0..h {
            for x in (w / 2)..w {
                let p = y * w + x;
                aovs_alb.color[p] = Color::new(0.1, 0.9, 0.1);
                aovs_alb.albedo[p] = Color::new(0.1, 0.9, 0.1);
            }
        }
        let out_alb = denoise_cpu(&aovs_alb, &DenoiseConfig::default(), 2);
        for y in 0..h {
            for x in 0..w {
                let expected = if x < w / 2 {
                    Color::new(0.9, 0.1, 0.1)
                } else {
                    Color::new(0.1, 0.9, 0.1)
                };
                assert!(
                    (out_alb[y * w + x] - expected).length() < 1e-7,
                    "albedo edge leaked at ({x},{y}): {:?}",
                    out_alb[y * w + x]
                );
            }
        }
    }

    #[test]
    fn atrous_zero_variance_preserves_luminance_step_and_smooths_nothing() {
        let (w, h) = (32, 16);
        let mut aovs = flat_aovs(
            w,
            h,
            Color::new(0.8, 0.8, 0.8),
            Color::new(0.8, 0.8, 0.8),
            Vec3::new(0.0, 1.0, 0.0),
            5.0,
            0.0,
        );
        for y in 0..h {
            for x in (w / 2)..w {
                aovs.color[y * w + x] = Color::new(0.1, 0.1, 0.1);
            }
        }
        let out = denoise_cpu(&aovs, &DenoiseConfig::default(), 4);
        for y in 0..h {
            for x in 0..w {
                let expected = if x < w / 2 {
                    Color::new(0.8, 0.8, 0.8)
                } else {
                    Color::new(0.1, 0.1, 0.1)
                };
                assert!(
                    (out[y * w + x] - expected).length() < 1e-9,
                    "zero-variance step edge blurred at ({x},{y}): {:?}",
                    out[y * w + x]
                );
            }
        }
    }

    #[test]
    fn atrous_reduces_checkerboard_noise_when_variance_is_positive() {
        let (w, h) = (32, 32);
        let mut aovs = flat_aovs(
            w,
            h,
            Color::default(),
            Color::new(0.5, 0.5, 0.5),
            Vec3::new(0.0, 1.0, 0.0),
            4.0,
            0.25,
        );
        for y in 0..h {
            for x in 0..w {
                let v = if (x + y) % 2 == 0 { 0.8 } else { 0.2 };
                aovs.color[y * w + x] = Color::new(v, v, v);
            }
        }
        let out = denoise_cpu(&aovs, &DenoiseConfig::default(), 4);
        for (i, &p) in out.iter().enumerate() {
            assert!(
                (p.x - 0.5).abs() < 0.05,
                "noise was not smoothed toward 0.5 at pixel {i}: {:?}",
                p
            );
        }
    }

    #[test]
    fn atrous_saturated_dark_channel_does_not_bleed_purple() {
        let (w, h) = (16, 16);
        let mut aovs = flat_aovs(
            w,
            h,
            Color::new(0.4, 0.1, 0.0004),
            Color::new(0.4, 0.1, 0.0004),
            Vec3::new(0.0, 1.0, 0.0),
            3.0,
            0.05,
        );
        // Neighboring pixel with slightly higher blue albedo (> ALBEDO_EPS)
        aovs.albedo[8 * w + 8] = Color::new(0.4, 0.1, 0.002);
        aovs.color[8 * w + 8] = Color::new(0.4, 0.1, 0.002);
        let out = denoise_cpu(&aovs, &DenoiseConfig::default(), 2);
        for (i, &p) in out.iter().enumerate() {
            assert!(
                p.z < 0.01,
                "blue channel spiked on saturated surface at pixel {i}: {p:?}"
            );
        }
    }
}
