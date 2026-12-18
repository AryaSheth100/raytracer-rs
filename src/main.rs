//! A path tracer with no dependencies.
//!
//!     cargo run --release -- --width 800 --samples 100 --out render.ppm

mod bvh;
mod rng;
mod scene;
mod vec3;

use rng::Rng;
use scene::{Accel, AccelMode, Material, Ray, Scene, Sphere};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;
use vec3::{Color, Point, Vec3};

struct Camera {
    origin: Point,
    lower_left: Point,
    horizontal: Vec3,
    vertical: Vec3,
    u: Vec3,
    v: Vec3,
    lens_radius: f64,
}

impl Camera {
    fn new(from: Point, at: Point, vfov_deg: f64, aspect: f64, aperture: f64) -> Camera {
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
            lower_left: from - horizontal / 2.0 - vertical / 2.0 - w * focus,
            horizontal,
            vertical,
            u,
            v,
            lens_radius: aperture / 2.0,
        }
    }

    /// Ray through image coordinates (s, t) in [0,1]². Jittering the origin
    /// across a lens disk produces depth of field.
    fn ray(&self, s: f64, t: f64, rng: &mut Rng) -> Ray {
        let rd = rng.in_unit_disk() * self.lens_radius;
        let offset = self.u * rd.x + self.v * rd.y;
        Ray {
            origin: self.origin + offset,
            dir: self.lower_left + self.horizontal * s + self.vertical * t - self.origin - offset,
        }
    }
}

fn demo_scene(seed: u64, accel: AccelMode) -> Scene {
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
                Material::Metal {
                    albedo: Color::new(
                        rng.range(0.5, 1.0),
                        rng.range(0.5, 1.0),
                        rng.range(0.5, 1.0),
                    ),
                    fuzz: rng.range(0.0, 0.4),
                }
            } else if pick < 0.95 {
                Material::Dielectric { ior: 1.5 }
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
        material: Material::Dielectric { ior: 1.5 },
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
            fuzz: 0.0,
        },
    });
    Scene::with_accel(spheres, true, accel)
}

/// A stress-test scene: a dense field of `n` small spheres. Without the BVH
/// every ray would test all of them.
fn field_scene(n: usize, seed: u64, accel: AccelMode) -> Scene {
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
            Material::Lambertian { albedo: c.hadamard(c) }
        } else {
            Material::Metal {
                albedo: Color::new(0.8, 0.8, 0.8),
                fuzz: 0.1,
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
        material: Material::Dielectric { ior: 1.5 },
    });
    Scene::with_accel(spheres, true, accel)
}

struct Args {
    width: usize,
    samples: u32,
    depth: u32,
    out: String,
    scene: String,
    spheres: usize,
    accel: AccelMode,
    threads: usize,
    bench: bool,
}

fn parse_accel(val: &str) -> AccelMode {
    match val {
        "bvh4" => AccelMode::Bvh4,
        "bvh2" => AccelMode::Bvh2,
        "none" => AccelMode::None,
        other => panic!("unknown accel {other} (use bvh2, bvh4, or none)"),
    }
}

fn parse_args() -> Args {
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut width = None;
    let mut samples = None;
    let mut depth = None;
    let mut out = None;
    let mut scene = None;
    let mut spheres = None;
    let mut accel = AccelMode::Bvh4;
    let mut threads = default_threads;
    let mut bench = false;

    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--no-bvh" => {
                accel = AccelMode::None;
                i += 1;
                continue;
            }
            "--bench" | "bench" => {
                bench = true;
                i += 1;
                continue;
            }
            _ => {}
        }
        let val = argv
            .get(i + 1)
            .unwrap_or_else(|| panic!("{} needs a value", argv[i]));
        match argv[i].as_str() {
            "--width" => width = Some(val.parse().expect("width must be a number")),
            "--samples" => samples = Some(val.parse().expect("samples must be a number")),
            "--depth" => depth = Some(val.parse().expect("depth must be a number")),
            "--out" => out = Some(val.clone()),
            "--scene" => scene = Some(val.clone()),
            "--spheres" => spheres = Some(val.parse().expect("spheres must be a number")),
            "--accel" => accel = parse_accel(val),
            "--threads" => {
                let t: usize = val.parse().expect("threads must be a number");
                assert!(t >= 1, "threads must be >= 1");
                threads = t;
            }
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }

    Args {
        width: width.unwrap_or(if bench { 640 } else { 600 }),
        samples: samples.unwrap_or(if bench { 128 } else { 50 }),
        depth: depth.unwrap_or(30),
        out: out.unwrap_or_else(|| "render.ppm".into()),
        scene: scene.unwrap_or_else(|| if bench { "field".into() } else { "demo".into() }),
        spheres: spheres.unwrap_or(10_000),
        accel,
        threads,
        bench,
    }
}

/// Render the image in parallel. Threads pull rows from a shared atomic
/// counter, so fast threads automatically take more work. Returns the pixel
/// buffer and total rays traced (primary + all bounce rays).
fn render(
    scene: &Scene,
    cam: &Camera,
    w: usize,
    h: usize,
    samples: u32,
    depth: u32,
    threads: usize,
) -> (Vec<Color>, u64) {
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
                            let u = (i as f64 + rng.next_f64()) / (w - 1) as f64;
                            let v = ((h - 1 - j) as f64 + rng.next_f64()) / (h - 1) as f64;
                            c += scene.trace_counted(
                                &cam.ray(u, v, &mut rng),
                                depth,
                                &mut rng,
                                &mut local_rays,
                            );
                        }
                        row[i] = c / samples as f64;
                    }
                }
                total_rays.fetch_add(local_rays, Ordering::Relaxed);
            });
        }
    });
    drop(rows);
    (pixels, total_rays.load(Ordering::Relaxed))
}

/// Gamma-correct (gamma 2) and clamp a linear color to 0..255.
fn to_rgb(c: Color) -> [u8; 3] {
    let f = |x: f64| (x.max(0.0).sqrt().min(0.999) * 256.0) as u8;
    [f(c.x), f(c.y), f(c.z)]
}

fn main() -> std::io::Result<()> {
    let args = parse_args();
    let (w, h) = (args.width, args.width * 9 / 16);
    let t_build = Instant::now();
    let (scene, cam) = match args.scene.as_str() {
        "demo" => (
            demo_scene(2026, args.accel),
            Camera::new(Vec3::new(13.0, 2.0, 3.0), Vec3::new(0.0, 0.0, 0.0), 20.0, w as f64 / h as f64, 0.1),
        ),
        "field" => (
            field_scene(args.spheres, 2026, args.accel),
            Camera::new(Vec3::new(9.0, 4.0, 9.0), Vec3::new(0.0, 0.5, 0.0), 35.0, w as f64 / h as f64, 0.05),
        ),
        other => panic!("unknown scene {other} (use demo or field)"),
    };
    let accel_name = match scene.accel() {
        Accel::Bvh4(b) => {
            eprintln!(
                "{} spheres, BVH4 with {} nodes ({} leaves), depth {} (scene + BVH4 built in {:.2?})",
                scene.spheres.len(),
                b.node_count(),
                b.leaf_count(),
                b.depth(),
                t_build.elapsed()
            );
            "bvh4"
        }
        Accel::Bvh2(b) => {
            eprintln!(
                "{} spheres, BVH2 with {} nodes, depth {} (scene + BVH2 built in {:.2?})",
                scene.spheres.len(),
                b.node_count(),
                b.depth(),
                t_build.elapsed()
            );
            "bvh2"
        }
        Accel::None => {
            eprintln!("{} spheres, brute-force intersection (no BVH)", scene.spheres.len());
            "none"
        }
    };

    let t0 = Instant::now();
    let (_pixels, total_rays) = render(&scene, &cam, w, h, args.samples, args.depth, args.threads);
    let elapsed = t0.elapsed();
    let secs = elapsed.as_secs_f64();
    let mrays = total_rays as f64 / secs / 1e6;

    if args.bench {
        println!(
            "bench scene={} accel={} threads={} res={}x{} spp={} time={:.4}s rays={} mrays_per_sec={:.2}",
            args.scene, accel_name, args.threads, w, h, args.samples, secs, total_rays, mrays
        );
        return Ok(());
    }

    eprintln!(
        "rendered {w}x{h} @ {} spp ({} threads, {accel_name}) in {:.2?} ({total_rays} rays, {mrays:.1} M rays/s)",
        args.samples, args.threads, elapsed
    );

    let mut out = BufWriter::new(std::fs::File::create(&args.out)?);
    write!(out, "P6\n{w} {h}\n255\n")?;
    for p in _pixels {
        out.write_all(&to_rgb(p))?;
    }
    eprintln!("wrote {}", args.out);
    Ok(())
}
