//! A path tracer with no dependencies.
//!
//!     cargo run --release -- --width 800 --samples 100 --out render.ppm

mod bvh;
mod rng;
mod scene;
mod vec3;

use rng::Rng;
use scene::{Material, Ray, Scene, Sphere};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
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

fn demo_scene(seed: u64) -> Scene {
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
    Scene::new(spheres, true)
}

/// A stress-test scene: a dense field of `n` small spheres. Without the BVH
/// every ray would test all of them.
fn field_scene(n: usize, seed: u64) -> Scene {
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
    Scene::new(spheres, true)
}

struct Args {
    width: usize,
    samples: u32,
    depth: u32,
    out: String,
    scene: String,
    spheres: usize,
    bvh: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        width: 600,
        samples: 50,
        depth: 30,
        out: "render.ppm".into(),
        scene: "demo".into(),
        spheres: 10_000,
        bvh: true,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        if argv[i] == "--no-bvh" {
            a.bvh = false;
            i += 1;
            continue;
        }
        let val = argv.get(i + 1).unwrap_or_else(|| panic!("{} needs a value", argv[i]));
        match argv[i].as_str() {
            "--width" => a.width = val.parse().expect("width must be a number"),
            "--samples" => a.samples = val.parse().expect("samples must be a number"),
            "--depth" => a.depth = val.parse().expect("depth must be a number"),
            "--out" => a.out = val.clone(),
            "--scene" => a.scene = val.clone(),
            "--spheres" => a.spheres = val.parse().expect("spheres must be a number"),
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }
    a
}

/// Render the image in parallel. Threads pull rows from a shared atomic
/// counter, so fast threads automatically take more work.
fn render(scene: &Scene, cam: &Camera, w: usize, h: usize, samples: u32, depth: u32) -> Vec<Color> {
    let mut pixels = vec![Color::default(); w * h];
    let next_row = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let rows: Vec<std::sync::Mutex<&mut [Color]>> =
        pixels.chunks_mut(w).map(std::sync::Mutex::new).collect();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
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
                        c += scene.trace(&cam.ray(u, v, &mut rng), depth, &mut rng);
                    }
                    row[i] = c / samples as f64;
                }
            });
        }
    });
    drop(rows);
    pixels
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
            demo_scene(2026),
            Camera::new(Vec3::new(13.0, 2.0, 3.0), Vec3::new(0.0, 0.0, 0.0), 20.0, w as f64 / h as f64, 0.1),
        ),
        "field" => (
            field_scene(args.spheres, 2026),
            Camera::new(Vec3::new(9.0, 4.0, 9.0), Vec3::new(0.0, 0.5, 0.0), 35.0, w as f64 / h as f64, 0.05),
        ),
        other => panic!("unknown scene {other} (use demo or field)"),
    };
    let scene = if args.bvh {
        let b = scene.bvh().expect("bvh");
        eprintln!(
            "{} spheres, BVH with {} nodes, depth {} (scene + BVH built in {:.2?})",
            scene.spheres.len(),
            b.node_count(),
            b.depth(),
            t_build.elapsed()
        );
        scene
    } else {
        eprintln!("{} spheres, brute-force intersection (no BVH)", scene.spheres.len());
        scene.without_bvh()
    };

    let t0 = Instant::now();
    let pixels = render(&scene, &cam, w, h, args.samples, args.depth);
    let rays = (w * h) as u64 * args.samples as u64;
    eprintln!(
        "rendered {w}x{h} @ {} spp in {:.2?} ({:.1} M primary rays/s)",
        args.samples,
        t0.elapsed(),
        rays as f64 / t0.elapsed().as_secs_f64() / 1e6
    );

    let mut out = BufWriter::new(std::fs::File::create(&args.out)?);
    write!(out, "P6\n{w} {h}\n255\n")?;
    for p in pixels {
        out.write_all(&to_rgb(p))?;
    }
    eprintln!("wrote {}", args.out);
    Ok(())
}
