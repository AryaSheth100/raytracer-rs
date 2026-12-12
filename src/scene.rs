use crate::bvh::Bvh;
use crate::rng::Rng;
use crate::vec3::{Color, Point, Vec3};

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
    pub fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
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
        let point = ray.at(t);
        let outward = (point - self.center) / self.radius;
        let front_face = ray.dir.dot(outward) < 0.0;
        Some(Hit {
            t,
            point,
            normal: if front_face { outward } else { -outward },
            front_face,
            material: self.material,
        })
    }
}

pub struct Scene {
    pub spheres: Vec<Sphere>,
    pub sky: bool,
    bvh: Option<Bvh>,
}

impl Scene {
    /// Build a scene and its bounding volume hierarchy.
    pub fn new(spheres: Vec<Sphere>, sky: bool) -> Scene {
        let bvh = Some(Bvh::build(&spheres));
        Scene { spheres, sky, bvh }
    }

    /// Same scene without acceleration (every ray tests every sphere); for benchmarks.
    pub fn without_bvh(mut self) -> Scene {
        self.bvh = None;
        self
    }

    pub fn bvh(&self) -> Option<&Bvh> {
        self.bvh.as_ref()
    }

    pub fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        match &self.bvh {
            Some(b) => b.hit(&self.spheres, ray, t_min, t_max),
            None => self.hit_brute_force(ray, t_min, t_max),
        }
    }

    /// Test every sphere: O(n) per ray.
    pub fn hit_brute_force(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        let mut closest = t_max;
        let mut best = None;
        for s in &self.spheres {
            if let Some(h) = s.hit(ray, t_min, closest) {
                closest = h.t;
                best = Some(h);
            }
        }
        best
    }

    /// Follow a ray through up to `depth` bounces and return the light it carries.
    pub fn trace(&self, ray: &Ray, depth: u32, rng: &mut Rng) -> Color {
        if depth == 0 {
            return Color::default();
        }
        // t_min of 0.001 avoids "shadow acne" from re-hitting the same surface.
        let Some(hit) = self.hit(ray, 0.001, f64::INFINITY) else {
            return self.background(ray);
        };
        match scatter(ray, &hit, rng) {
            Scatter::Bounce { attenuation, ray } => {
                attenuation.hadamard(self.trace(&ray, depth - 1, rng))
            }
            Scatter::Emit(c) => c,
            Scatter::Absorb => Color::default(),
        }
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
}
