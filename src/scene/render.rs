//! The multithreaded CPU renderer.

use super::*;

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
