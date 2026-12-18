use crate::bvh::{Bvh, Bvh4};
use crate::rng::Rng;
use crate::vec3::{Color, Point, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelMode {
    Bvh4,
    Bvh2,
    None,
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

#[derive(Clone, Copy, Debug)]
pub enum Material {
    /// Matte surface that scatters light in random directions.
    Lambertian { albedo: Color },
    /// Shiny surface; `fuzz` = 0 is a perfect mirror.
    Metal { albedo: Color, fuzz: f64 },
    /// Glass/water; `ior` is the index of refraction (glass ≈ 1.5).
    Dielectric { ior: f64 },
    /// Light source.
    Emissive { color: Color },
}

pub struct Hit {
    #[allow(dead_code)]
    pub t: f64,
    pub point: Point,
    pub normal: Vec3, // always points against the incoming ray
    pub front_face: bool,
    pub material: Material,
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
    pub fn make_hit(&self, ray: &Ray, t: f64) -> Hit {
        let point = ray.at(t);
        let outward = (point - self.center) / self.radius;
        let front_face = ray.dir.dot(outward) < 0.0;
        Hit {
            t,
            point,
            normal: if front_face { outward } else { -outward },
            front_face,
            material: self.material,
        }
    }

    /// Solve |origin + t·dir − center|² = r² for the nearest t in (t_min, t_max).
    #[allow(dead_code)]
    pub fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        self.hit_t(ray, t_min, t_max).map(|t| self.make_hit(ray, t))
    }
}

pub enum Accel {
    Bvh4(Bvh4),
    Bvh2(Bvh),
    None,
}

pub struct Scene {
    pub spheres: Vec<Sphere>,
    pub sky: bool,
    accel: Accel,
}

impl Scene {
    /// Build a scene and its default 4-wide bounding volume hierarchy (BVH4).
    #[allow(dead_code)]
    pub fn new(spheres: Vec<Sphere>, sky: bool) -> Scene {
        Self::with_accel(spheres, sky, AccelMode::Bvh4)
    }

    /// Build a scene with the requested acceleration structure.
    pub fn with_accel(spheres: Vec<Sphere>, sky: bool, mode: AccelMode) -> Scene {
        let accel = match mode {
            AccelMode::Bvh4 => Accel::Bvh4(Bvh4::build(&spheres)),
            AccelMode::Bvh2 => Accel::Bvh2(Bvh::build(&spheres)),
            AccelMode::None => Accel::None,
        };
        Scene { spheres, sky, accel }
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
            Some(self.spheres[best_idx].make_hit(ray, closest))
        }
    }

    /// Follow a ray through up to `depth` bounces and return the light it carries.
    /// Increments `ray_count` by every ray traced (primary + bounce rays).
    pub fn trace_counted(&self, ray: &Ray, depth: u32, rng: &mut Rng, ray_count: &mut u64) -> Color {
        let mut cur_ray = *ray;
        let mut throughput = Color::new(1.0, 1.0, 1.0);
        for _ in 0..depth {
            *ray_count += 1;
            // t_min of 0.001 avoids "shadow acne" from re-hitting the same surface.
            let Some(hit) = self.hit(&cur_ray, 0.001, f64::INFINITY) else {
                return throughput.hadamard(self.background(&cur_ray));
            };
            match scatter(&cur_ray, &hit, rng) {
                Scatter::Bounce { attenuation, ray } => {
                    throughput = throughput.hadamard(attenuation);
                    cur_ray = ray;
                }
                Scatter::Emit(c) => return throughput.hadamard(c),
                Scatter::Absorb => return Color::default(),
            }
        }
        Color::default()
    }

    /// Follow a ray through up to `depth` bounces and return the light it carries.
    #[allow(dead_code)]
    pub fn trace(&self, ray: &Ray, depth: u32, rng: &mut Rng) -> Color {
        let mut count = 0;
        self.trace_counted(ray, depth, rng, &mut count)
    }

    fn background(&self, ray: &Ray) -> Color {
        if !self.sky {
            return Color::default();
        }
        let t = 0.5 * (ray.dir.unit().y + 1.0);
        Color::new(1.0, 1.0, 1.0) * (1.0 - t) + Color::new(0.5, 0.7, 1.0) * t
    }
}

pub enum Scatter {
    Bounce { attenuation: Color, ray: Ray },
    Emit(Color),
    Absorb,
}

pub fn scatter(ray: &Ray, hit: &Hit, rng: &mut Rng) -> Scatter {
    match hit.material {
        Material::Lambertian { albedo } => {
            let mut dir = hit.normal + rng.unit_vector();
            if dir.near_zero() {
                dir = hit.normal;
            }
            Scatter::Bounce {
                attenuation: albedo,
                ray: Ray {
                    origin: hit.point,
                    dir,
                },
            }
        }
        Material::Metal { albedo, fuzz } => {
            let dir = ray.dir.unit().reflect(hit.normal) + rng.in_unit_sphere() * fuzz;
            if dir.dot(hit.normal) > 0.0 {
                Scatter::Bounce {
                    attenuation: albedo,
                    ray: Ray {
                        origin: hit.point,
                        dir,
                    },
                }
            } else {
                Scatter::Absorb
            }
        }
        Material::Dielectric { ior } => {
            let ratio = if hit.front_face { 1.0 / ior } else { ior };
            let unit = ray.dir.unit();
            let cos = (-unit).dot(hit.normal).min(1.0);
            let sin = (1.0 - cos * cos).sqrt();
            let cannot_refract = ratio * sin > 1.0; // total internal reflection
            let dir = if cannot_refract || schlick(cos, ratio) > rng.next_f64() {
                unit.reflect(hit.normal)
            } else {
                unit.refract(hit.normal, ratio)
            };
            Scatter::Bounce {
                attenuation: Color::new(1.0, 1.0, 1.0),
                ray: Ray {
                    origin: hit.point,
                    dir,
                },
            }
        }
        Material::Emissive { color } => Scatter::Emit(color),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub origin: Point,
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

pub fn field_camera(aspect: f64) -> Camera {
    Camera::new(
        Vec3::new(9.0, 4.0, 9.0),
        Vec3::new(0.0, 0.5, 0.0),
        35.0,
        aspect,
        0.05,
    )
}

/// Render the image in parallel across CPU threads. Returns the pixel buffer
/// (linear RGB) and total rays traced (primary + all bounce rays).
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
                            let u = (i as f64 + rng.next_f64()) / (w.max(2) - 1) as f64;
                            let v = ((h - 1 - j) as f64 + rng.next_f64()) / (h.max(2) - 1) as f64;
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

/// Schlick's approximation of how much light glass reflects at a given angle.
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
        assert_eq!(h.normal, Vec3::new(0.0, 0.0, 1.0)); // flipped to face the ray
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
}
