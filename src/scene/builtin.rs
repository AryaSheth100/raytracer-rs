//! The built-in scenes and their cameras.

use super::*;

// ---------------------------------------------------------------------------
// Built-in procedural scenes
// ---------------------------------------------------------------------------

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
                    dispersion: 0.0,
                    absorption: [0.0; 3],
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
            dispersion: 0.0,
            absorption: [0.0; 3],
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
            dispersion: 0.0,
            absorption: [0.0; 3],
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

pub(super) fn cornell_base_spheres() -> Vec<Sphere> {
    let r = 1000.0;
    vec![
        Sphere {
            center: Vec3::new(-2.5 - r, 2.5, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.65, 0.05, 0.05),
            },
        },
        Sphere {
            center: Vec3::new(2.5 + r, 2.5, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.12, 0.45, 0.15),
            },
        },
        Sphere {
            center: Vec3::new(0.0, 2.5, -5.0 - r),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        Sphere {
            center: Vec3::new(0.0, -r, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        Sphere {
            center: Vec3::new(0.0, 5.0 + r, -2.5),
            radius: r,
            material: Material::Lambertian {
                albedo: Color::new(0.73, 0.73, 0.73),
            },
        },
        Sphere {
            center: Vec3::new(0.0, 4.65, -2.5),
            radius: 0.25,
            material: Material::Emissive {
                color: Color::new(110.0, 92.0, 72.0),
            },
        },
    ]
}

pub fn cornell_scene(accel: AccelMode) -> Scene {
    let mut spheres = cornell_base_spheres();
    spheres.push(Sphere {
        center: Vec3::new(-1.05, 0.9, -3.2),
        radius: 0.9,
        material: Material::Metal {
            albedo: Color::new(0.95, 0.76, 0.45),
            roughness: 0.22,
        },
    });
    spheres.push(Sphere {
        center: Vec3::new(1.05, 0.9, -2.1),
        radius: 0.9,
        material: Material::Dielectric {
            ior: 1.5,
            roughness: 0.0,
            dispersion: 0.0,
            absorption: [0.0; 3],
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

pub(super) fn push_quad(
    geoms: &mut Vec<TriGeom>,
    attribs: &mut Vec<TriAttrib>,
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    mat: Material,
) {
    geoms.push(TriGeom { p0, p1, p2 });
    attribs.push(TriAttrib::flat(mat));
    geoms.push(TriGeom { p0, p1: p2, p2: p3 });
    attribs.push(TriAttrib::flat(mat));
}

pub(super) fn push_box(
    geoms: &mut Vec<TriGeom>,
    attribs: &mut Vec<TriAttrib>,
    lo: Point,
    hi: Point,
    mat: Material,
) {
    // -Y, +Y
    push_quad(
        geoms,
        attribs,
        Point::new(lo.x, lo.y, lo.z),
        Point::new(hi.x, lo.y, lo.z),
        Point::new(hi.x, lo.y, hi.z),
        Point::new(lo.x, lo.y, hi.z),
        mat,
    );
    push_quad(
        geoms,
        attribs,
        Point::new(lo.x, hi.y, hi.z),
        Point::new(hi.x, hi.y, hi.z),
        Point::new(hi.x, hi.y, lo.z),
        Point::new(lo.x, hi.y, lo.z),
        mat,
    );
    // -Z, +Z
    push_quad(
        geoms,
        attribs,
        Point::new(hi.x, lo.y, lo.z),
        Point::new(lo.x, lo.y, lo.z),
        Point::new(lo.x, hi.y, lo.z),
        Point::new(hi.x, hi.y, lo.z),
        mat,
    );
    push_quad(
        geoms,
        attribs,
        Point::new(lo.x, lo.y, hi.z),
        Point::new(hi.x, lo.y, hi.z),
        Point::new(hi.x, hi.y, hi.z),
        Point::new(lo.x, hi.y, hi.z),
        mat,
    );
    // -X, +X
    push_quad(
        geoms,
        attribs,
        Point::new(lo.x, lo.y, lo.z),
        Point::new(lo.x, lo.y, hi.z),
        Point::new(lo.x, hi.y, hi.z),
        Point::new(lo.x, hi.y, lo.z),
        mat,
    );
    push_quad(
        geoms,
        attribs,
        Point::new(hi.x, lo.y, hi.z),
        Point::new(hi.x, lo.y, lo.z),
        Point::new(hi.x, hi.y, lo.z),
        Point::new(hi.x, hi.y, hi.z),
        mat,
    );
}

/// Push triangle (a, b, c) wound so its geometric normal points away from `inside`.
pub(super) fn push_tri_outward(
    geoms: &mut Vec<TriGeom>,
    attribs: &mut Vec<TriAttrib>,
    a: Point,
    b: Point,
    c: Point,
    inside: Point,
    mat: Material,
) {
    let n = (b - a).cross(c - a);
    let (b, c) = if n.dot(a - inside) < 0.0 { (c, b) } else { (b, c) };
    geoms.push(TriGeom { p0: a, p1: b, p2: c });
    attribs.push(TriAttrib::flat(mat));
}

/// Closed upright triangular prism: equilateral cross-section of side `side` in the x-z
/// plane centred at (`cx`, `cz`) with one apex pointing towards +z (the camera), extruded
/// over y in [`y0`, `y1`].
#[allow(clippy::too_many_arguments)]
pub(super) fn push_prism(
    geoms: &mut Vec<TriGeom>,
    attribs: &mut Vec<TriAttrib>,
    cx: f64,
    cz: f64,
    side: f64,
    y0: f64,
    y1: f64,
    mat: Material,
) {
    let r = side / 3f64.sqrt(); // circumradius
    let xz: [(f64, f64); 3] = std::array::from_fn(|i| {
        let a = std::f64::consts::FRAC_PI_2 + i as f64 * 2.0 * std::f64::consts::PI / 3.0;
        (cx + r * a.cos(), cz + r * a.sin())
    });
    let inside = Point::new(cx, 0.5 * (y0 + y1), cz);
    let v = |i: usize, y: f64| Point::new(xz[i].0, y, xz[i].1);
    for i in 0..3 {
        let j = (i + 1) % 3;
        push_tri_outward(geoms, attribs, v(i, y0), v(j, y0), v(j, y1), inside, mat);
        push_tri_outward(geoms, attribs, v(i, y0), v(j, y1), v(i, y1), inside, mat);
    }
    push_tri_outward(geoms, attribs, v(0, y0), v(1, y0), v(2, y0), inside, mat);
    push_tri_outward(geoms, attribs, v(0, y1), v(1, y1), v(2, y1), inside, mat);
}

/// Hour of the playground's default sun and sky (see `sky::sun_sky`): late afternoon.
pub const PLAYGROUND_HOUR: f64 = 16.4;

/// Interactive playground: a pyramid of glass, metal, matte and glowing balls on a plinth
/// in an open studio, with loose balls around it. Everything round can be grabbed and thrown.
pub fn playground_scene(accel: AccelMode) -> Scene {
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();
    let matte = |r: f64, g: f64, b: f64| Material::Lambertian { albedo: Color::new(r, g, b) };
    let metal = |r: f64, g: f64, b: f64, roughness: f64| Material::Metal { albedo: Color::new(r, g, b), roughness };
    let glass = Material::Dielectric { ior: 1.5, roughness: 0.0, dispersion: 0.0, absorption: [0.0; 3] };
    let lamp = |r: f64, g: f64, b: f64| Material::Emissive { color: Color::new(r, g, b) };
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-14.0, 0.0, -14.0),
        Point::new(-14.0, 0.0, 14.0),
        Point::new(14.0, 0.0, 14.0),
        Point::new(14.0, 0.0, -14.0),
        matte(0.42, 0.42, 0.45),
    );
    let mut block = |lo: [f64; 3], hi: [f64; 3], m: Material| {
        push_box(&mut geoms, &mut attribs, Point::new(lo[0], lo[1], lo[2]), Point::new(hi[0], hi[1], hi[2]), m);
    };
    block([-1.5, 0.0, -1.5], [1.5, 0.35, 1.5], matte(0.75, 0.73, 0.7));
    // Low walls keep thrown balls on stage.
    block([-6.0, 0.0, -5.2], [6.0, 1.1, -5.0], matte(0.62, 0.2, 0.16));
    block([-6.2, 0.0, -5.2], [-6.0, 0.55, 4.0], matte(0.75, 0.73, 0.7));
    block([6.0, 0.0, -5.2], [6.2, 0.55, 4.0], matte(0.75, 0.73, 0.7));

    let mut spheres = Vec::new();
    let mut ball = |x: f64, y: f64, z: f64, radius: f64, material: Material| {
        spheres.push(Sphere { center: Point::new(x, y, z), radius, material });
    };
    // Square pyramid: each layer sits in the hollows of the one below.
    let r = 0.3;
    let palette = [
        metal(1.0, 0.78, 0.34, 0.08),
        glass,
        matte(0.85, 0.16, 0.12),
        metal(0.95, 0.95, 0.97, 0.0),
        matte(0.12, 0.35, 0.8),
        glass,
        metal(0.95, 0.6, 0.45, 0.2),
        matte(0.95, 0.65, 0.1),
    ];
    let mut k = 0;
    for layer in 0..4 {
        let n = 4 - layer;
        for i in 0..n {
            for j in 0..n {
                let off = |a: usize| (a as f64 - (n as f64 - 1.0) * 0.5) * 2.0 * r;
                let y = 0.35 + r + layer as f64 * r * std::f64::consts::SQRT_2;
                let m = if layer == 3 { lamp(9.0, 6.5, 3.6) } else { palette[(k * 5 + layer) % palette.len()] };
                ball(off(i), y, off(j), r, m);
                k += 1;
            }
        }
    }
    ball(-3.1, 0.75, 0.4, 0.75, metal(0.95, 0.95, 0.97, 0.0));
    ball(3.0, 0.6, 0.9, 0.6, glass);
    ball(2.1, 0.3, 2.3, 0.3, lamp(2.0, 5.0, 9.0));
    ball(-1.6, 0.25, 2.6, 0.25, matte(0.15, 0.65, 0.35));
    ball(-2.3, 0.3, 2.0, 0.3, metal(1.0, 0.78, 0.34, 0.25));
    ball(0.4, 0.22, 2.9, 0.22, matte(0.9, 0.9, 0.9));
    ball(4.2, 0.35, -1.6, 0.35, lamp(8.0, 2.2, 5.0));
    ball(-4.4, 0.4, -2.0, 0.4, matte(0.6, 0.2, 0.7));

    use crate::rigid::{Pose, Rotation};
    use crate::shapes::{rounded_cube, torus, torus_knot};
    let place = |x: f64, y: f64, z: f64, axis: Vec3, degrees: f64| Pose {
        pos: Point::new(x, y, z),
        rot: Rotation::about(axis, degrees.to_radians()),
    };
    let (up, side) = (Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
    let cube = |m: Material| rounded_cube(0.25, 0.05, m);
    Scene::with_prims(spheres, geoms, attribs, Vec::new(), Vec::new(), true, AccelMode::None)
        .with_prop(torus_knot(0.46, 0.092, metal(1.0, 0.71, 0.29, 0.12)), place(1.15, 0.5315, 3.0, side, 80.0))
        .with_prop(torus(0.5, 0.09, glass), place(2.1, 0.09, 2.3, up, 0.0))
        .with_prop(cube(matte(0.1, 0.5, 0.55)), place(-0.95, 0.25, 3.55, up, 24.0))
        .with_prop(cube(matte(0.93, 0.9, 0.84)), place(-0.3, 0.25, 3.75, up, 4.0))
        .with_prop(cube(metal(0.95, 0.6, 0.45, 0.2)), place(-0.6, 0.75, 3.65, up, 40.0))
        .rebuilt(accel)
}

pub fn playground_camera(aspect: f64) -> Camera {
    Camera::new(Vec3::new(3.0, 1.75, 7.6), Vec3::new(-0.1, 1.05, 0.0), 36.0, aspect, 0.0)
}

/// Dispersion showcase: an upright SF11 flint-glass prism (n_d = 1.785, Cauchy B = 0.016 µm²,
/// i.e. n_F − n_C ≈ 0.0305 like the real glass) and a glass ball of the same flint in front of
/// a dark wall with thin, bright light strips. Seen through the glass each white strip is
/// spread into a spectrum, and the strips cast caustics with coloured fringes. Renders
/// spectrally (see `spectral`).
pub fn prism_scene(accel: AccelMode) -> Scene {
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();
    let floor = Material::Lambertian { albedo: Color::new(0.5, 0.5, 0.5) };
    let wall = Material::Lambertian { albedo: Color::new(0.12, 0.12, 0.13) };
    let flint = Material::Dielectric { ior: 1.785, roughness: 0.0, dispersion: 0.016, absorption: [0.0; 3] };
    let strip = Material::Emissive { color: Color::new(8.0, 8.0, 8.0) };
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-8.0, 0.0, -2.5),
        Point::new(-8.0, 0.0, 6.0),
        Point::new(8.0, 0.0, 6.0),
        Point::new(8.0, 0.0, -2.5),
        floor,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-8.0, 0.0, -2.5),
        Point::new(8.0, 0.0, -2.5),
        Point::new(8.0, 5.0, -2.5),
        Point::new(-8.0, 5.0, -2.5),
        wall,
    );
    // Seven thin vertical light strips just in front of the back wall.
    for i in 0..7 {
        let x = -1.8 + 0.6 * i as f64;
        push_quad(
            &mut geoms,
            &mut attribs,
            Point::new(x - 0.03, 0.15, -2.45),
            Point::new(x + 0.03, 0.15, -2.45),
            Point::new(x + 0.03, 2.6, -2.45),
            Point::new(x - 0.03, 2.6, -2.45),
            strip,
        );
    }
    push_prism(&mut geoms, &mut attribs, -0.75, 0.2, 0.9, 0.0, 1.5, flint);
    let spheres = vec![
        Sphere { center: Point::new(0.85, 0.55, 0.3), radius: 0.55, material: flint },
        // Dim fill high above so the floor and objects read.
        Sphere {
            center: Point::new(0.0, 9.0, 4.0),
            radius: 2.0,
            material: Material::Emissive { color: Color::new(0.25, 0.25, 0.28) },
        },
    ];
    Scene::with_prims(spheres, geoms, attribs, Vec::new(), Vec::new(), false, accel)
}

pub fn prism_camera(aspect: f64) -> Camera {
    Camera::new(Vec3::new(0.0, 1.15, 4.3), Vec3::new(0.0, 0.75, 0.0), 38.0, aspect, 0.0)
}

/// Tinted-glass test scene (spheres and a triangle box with interior absorption over a
/// floor, sphere light + sky); used by the CPU/GPU parity tests.
#[cfg(all(test, feature = "gpu"))]
pub(crate) fn tinted_glass_test_scene(accel: AccelMode) -> Scene {
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();
    let floor = Material::Lambertian { albedo: Color::new(0.7, 0.7, 0.7) };
    let amber = Material::Dielectric { ior: 1.5, roughness: 0.0, dispersion: 0.0, absorption: [0.1, 0.6, 1.6] };
    let teal = Material::Dielectric { ior: 1.45, roughness: 0.15, dispersion: 0.0, absorption: [1.4, 0.3, 0.5] };
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-4.0, 0.0, -4.0),
        Point::new(-4.0, 0.0, 4.0),
        Point::new(4.0, 0.0, 4.0),
        Point::new(4.0, 0.0, -4.0),
        floor,
    );
    push_box(&mut geoms, &mut attribs, Point::new(0.3, 0.0, -0.6), Point::new(1.3, 1.2, 0.4), teal);
    let spheres = vec![
        Sphere { center: Point::new(-0.8, 0.7, 0.0), radius: 0.7, material: amber },
        Sphere {
            center: Point::new(-1.5, 3.5, 2.0),
            radius: 0.5,
            material: Material::Emissive { color: Color::new(12.0, 12.0, 12.0) },
        },
    ];
    Scene::with_prims(spheres, geoms, attribs, Vec::new(), Vec::new(), true, accel)
}

#[cfg(all(test, feature = "gpu"))]
pub(crate) fn tinted_glass_test_camera(aspect: f64) -> Camera {
    Camera::new(Vec3::new(0.0, 1.6, 4.5), Vec3::new(0.0, 0.6, 0.0), 40.0, aspect, 0.0)
}

/// Classic Cornell box built from triangles using the published Cornell Program of
/// Computer Graphics dataset (555×548.8×559.2 mm room, two boxes, ceiling quad area light).
pub fn cornell_mesh_scene(accel: AccelMode) -> Scene {
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();

    let white = Material::Lambertian {
        albedo: Color::new(0.725, 0.71, 0.68),
    };
    let red = Material::Lambertian {
        albedo: Color::new(0.63, 0.065, 0.05),
    };
    let green = Material::Lambertian {
        albedo: Color::new(0.14, 0.45, 0.091),
    };
    let light = Material::Emissive {
        color: Color::new(17.0, 12.0, 4.0),
    };

    // Floor (y = 0, normal +Y)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(552.8, 0.0, 0.0),
        Point::new(0.0, 0.0, 0.0),
        Point::new(0.0, 0.0, 559.2),
        Point::new(549.6, 0.0, 559.2),
        white,
    );

    // Ceiling (y = 548.8, normal -Y), split around the quad light opening [213..343] x [227..332]
    // so there is zero z-fighting with the emissive quad.
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(556.0, 548.8, 0.0),
        Point::new(556.0, 548.8, 227.0),
        Point::new(0.0, 548.8, 227.0),
        Point::new(0.0, 548.8, 0.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(556.0, 548.8, 332.0),
        Point::new(556.0, 548.8, 559.2),
        Point::new(0.0, 548.8, 559.2),
        Point::new(0.0, 548.8, 332.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(556.0, 548.8, 227.0),
        Point::new(556.0, 548.8, 332.0),
        Point::new(343.0, 548.8, 332.0),
        Point::new(343.0, 548.8, 227.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(213.0, 548.8, 227.0),
        Point::new(213.0, 548.8, 332.0),
        Point::new(0.0, 548.8, 332.0),
        Point::new(0.0, 548.8, 227.0),
        white,
    );

    // Ceiling area light (y = 548.8, normal -Y pointing into the box for Mitsuba area emitter)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(343.0, 548.8, 227.0),
        Point::new(343.0, 548.8, 332.0),
        Point::new(213.0, 548.8, 332.0),
        Point::new(213.0, 548.8, 227.0),
        light,
    );

    // Back wall (z = 559.2, normal -Z)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(549.6, 0.0, 559.2),
        Point::new(0.0, 0.0, 559.2),
        Point::new(0.0, 548.8, 559.2),
        Point::new(556.0, 548.8, 559.2),
        white,
    );

    // Right wall (x = 0, green)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(0.0, 0.0, 559.2),
        Point::new(0.0, 0.0, 0.0),
        Point::new(0.0, 548.8, 0.0),
        Point::new(0.0, 548.8, 559.2),
        green,
    );

    // Left wall (x ~ 555, red)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(552.8, 0.0, 0.0),
        Point::new(549.6, 0.0, 559.2),
        Point::new(556.0, 548.8, 559.2),
        Point::new(556.0, 548.8, 0.0),
        red,
    );

    // Short box (right side in camera view)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(130.0, 165.0, 65.0),
        Point::new(82.0, 165.0, 225.0),
        Point::new(240.0, 165.0, 272.0),
        Point::new(290.0, 165.0, 114.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(290.0, 0.0, 114.0),
        Point::new(290.0, 165.0, 114.0),
        Point::new(240.0, 165.0, 272.0),
        Point::new(240.0, 0.0, 272.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(130.0, 0.0, 65.0),
        Point::new(130.0, 165.0, 65.0),
        Point::new(290.0, 165.0, 114.0),
        Point::new(290.0, 0.0, 114.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(82.0, 0.0, 225.0),
        Point::new(82.0, 165.0, 225.0),
        Point::new(130.0, 165.0, 65.0),
        Point::new(130.0, 0.0, 65.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(240.0, 0.0, 272.0),
        Point::new(240.0, 165.0, 272.0),
        Point::new(82.0, 165.0, 225.0),
        Point::new(82.0, 0.0, 225.0),
        white,
    );

    // Tall box (left side in camera view)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(423.0, 330.0, 247.0),
        Point::new(265.0, 330.0, 296.0),
        Point::new(314.0, 330.0, 456.0),
        Point::new(472.0, 330.0, 406.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(423.0, 0.0, 247.0),
        Point::new(423.0, 330.0, 247.0),
        Point::new(472.0, 330.0, 406.0),
        Point::new(472.0, 0.0, 406.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(472.0, 0.0, 406.0),
        Point::new(472.0, 330.0, 406.0),
        Point::new(314.0, 330.0, 456.0),
        Point::new(314.0, 0.0, 456.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(314.0, 0.0, 456.0),
        Point::new(314.0, 330.0, 456.0),
        Point::new(265.0, 330.0, 296.0),
        Point::new(265.0, 0.0, 296.0),
        white,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(265.0, 0.0, 296.0),
        Point::new(265.0, 330.0, 296.0),
        Point::new(423.0, 330.0, 247.0),
        Point::new(423.0, 0.0, 247.0),
        white,
    );

    Scene::with_prims(Vec::new(), geoms, attribs, Vec::new(), Vec::new(), false, accel)
}

pub fn cornell_mesh_camera(aspect: f64) -> Camera {
    let vfov_deg = 2.0 * (0.025f64 / (2.0 * 0.035)).atan().to_degrees();
    Camera::new(
        Vec3::new(278.0, 273.0, -800.0),
        Vec3::new(278.0, 273.0, 0.0),
        vfov_deg,
        aspect,
        0.0,
    )
}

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
                dispersion: 0.0,
                absorption: [0.0; 3],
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

pub(crate) fn restir_handles_material(mat: Material) -> bool {
    match mat {
        Material::Lambertian { .. } => true,
        Material::Metal { roughness, .. } => roughness >= 0.35,
        Material::Dielectric { .. } | Material::Emissive { .. } => false,
    }
}

/// Built-in ReSTIR DI showcase scene: an architectural night courtyard / colonnade
/// lit by several hundred small emissive spheres and quad panels of varied colors.
pub fn many_lights_scene(accel: AccelMode) -> Scene {
    let mut rng = Rng::new(4040);
    let mut spheres = Vec::new();
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();

    let floor_mat = Material::Lambertian {
        albedo: Color::new(0.36, 0.37, 0.41),
    };
    let wall_mat = Material::Lambertian {
        albedo: Color::new(0.28, 0.29, 0.33),
    };
    let pillar_mat = Material::Lambertian {
        albedo: Color::new(0.46, 0.45, 0.44),
    };
    let metal_mat = Material::Metal {
        albedo: Color::new(0.75, 0.72, 0.68),
        roughness: 0.38,
    };

    // Floor (y = 0)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-16.0, 0.0, 18.0),
        Point::new(16.0, 0.0, 18.0),
        Point::new(16.0, 0.0, -18.0),
        Point::new(-16.0, 0.0, -18.0),
        floor_mat,
    );

    // Back wall (z = -18), left wall (x = -15), right wall (x = 15)
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-15.0, 0.0, -18.0),
        Point::new(15.0, 0.0, -18.0),
        Point::new(15.0, 9.5, -18.0),
        Point::new(-15.0, 9.5, -18.0),
        wall_mat,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(-15.0, 0.0, 18.0),
        Point::new(-15.0, 0.0, -18.0),
        Point::new(-15.0, 9.5, -18.0),
        Point::new(-15.0, 9.5, 18.0),
        wall_mat,
    );
    push_quad(
        &mut geoms,
        &mut attribs,
        Point::new(15.0, 0.0, -18.0),
        Point::new(15.0, 0.0, 18.0),
        Point::new(15.0, 9.5, 18.0),
        Point::new(15.0, 9.5, -18.0),
        wall_mat,
    );

    // Colonnade pillars along x = -7.5 and x = 7.5
    let pillar_zs = [-14.0, -8.0, -2.0, 4.0, 10.0];
    for &pz in &pillar_zs {
        for &px in &[-7.5, 7.5] {
            push_box(
                &mut geoms,
                &mut attribs,
                Point::new(px - 0.55, 0.0, pz - 0.55),
                Point::new(px + 0.55, 7.5, pz + 0.55),
                pillar_mat,
            );
        }
    }

    // Crossbeams spanning between left and right colonnade pillars
    for &pz in &pillar_zs {
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(-8.05, 7.5, pz - 0.45),
            Point::new(8.05, 8.2, pz + 0.45),
            pillar_mat,
        );
    }

    // Central plinths and hero objects (matte, metal, glass)
    let plinth_zs = [-10.0, -4.0, 2.0, 8.0];
    for (idx, &pz) in plinth_zs.iter().enumerate() {
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(-1.1, 0.0, pz - 1.1),
            Point::new(1.1, 0.85, pz + 1.1),
            if idx % 2 == 0 { pillar_mat } else { metal_mat },
        );
        let obj_mat = match idx % 3 {
            0 => Material::Metal {
                albedo: Color::new(0.92, 0.74, 0.46),
                roughness: 0.16,
            },
            1 => Material::Dielectric {
                ior: 1.5,
                roughness: 0.02,
                dispersion: 0.0,
                absorption: [0.0; 3],
            },
            _ => Material::Lambertian {
                albedo: Color::new(0.75, 0.73, 0.70),
            },
        };
        spheres.push(Sphere {
            center: Point::new(0.0, 1.55, pz),
            radius: 0.7,
            material: obj_mat,
        });
    }

    // Covered side arcade roofs (y = 4.8..5.15) + bay partition baffles so side lights are locally occluded
    for &sign in &[-1.0, 1.0] {
        let (x0, x1) = if sign < 0.0 {
            (-14.95, -7.85)
        } else {
            (7.85, 14.95)
        };
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(x0, 4.8, -17.5),
            Point::new(x1, 5.15, 15.5),
            wall_mat,
        );
    }
    for &pz in &[-12.5, -6.5, -0.5, 5.5, 11.5] {
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(-14.95, 0.0, pz - 0.22),
            Point::new(-8.1, 4.8, pz + 0.22),
            pillar_mat,
        );
        push_box(
            &mut geoms,
            &mut attribs,
            Point::new(8.1, 0.0, pz - 0.22),
            Point::new(14.95, 4.8, pz + 0.22),
            metal_mat,
        );
    }

    let palette = [
        Color::new(24.0, 14.0, 4.5),  // warm amber
        Color::new(4.0, 18.0, 24.0),  // cyan
        Color::new(24.0, 5.0, 13.0),  // magenta
        Color::new(6.0, 22.0, 10.0),  // emerald
        Color::new(26.0, 9.0, 5.5),   // coral
        Color::new(14.0, 10.0, 26.0), // violet
        Color::new(22.0, 20.0, 16.0), // warm white
        Color::new(25.0, 19.0, 4.0),  // gold
    ];

    // 1) Emissive quads kept >= 0.35m from adjacent diffuse surfaces to avoid 1/d^2 singularities:
    // Back wall marquee grid: 10 cols x 4 rows = 40 quads (80 tris)
    for row in 0..4 {
        for col in 0..10 {
            let cx = -12.8 + col as f64 * 2.84;
            let cy = 1.2 + row as f64 * 1.9;
            let hw = 0.28 + 0.14 * rng.next_f64();
            let hh = 0.20 + 0.12 * rng.next_f64();
            let c = palette[(row * 10 + col) % palette.len()] * (0.7 + 0.6 * rng.next_f64());
            push_quad(
                &mut geoms,
                &mut attribs,
                Point::new(cx - hw, cy - hh, -17.35),
                Point::new(cx + hw, cy - hh, -17.35),
                Point::new(cx + hw, cy + hh, -17.35),
                Point::new(cx - hw, cy + hh, -17.35),
                Material::Emissive { color: c },
            );
        }
    }

    // Left and right alcove signage panels (5 bays x 3 cols x 3 tiers x 2 sides = 90 quads = 180 tris)
    for side in 0..2 {
        let wx = if side == 0 { -14.35 } else { 14.35 };
        for bay in 0..5 {
            let bay_z0 = -15.5 + bay as f64 * 6.0;
            for sub in 0..3 {
                let cz = bay_z0 + (sub as f64 - 1.0) * 1.5;
                for tier in 0..3 {
                    let cy = match tier {
                        0 => 1.35,
                        1 => 3.25,
                        _ => 6.35,
                    };
                    let hz = 0.24 + 0.10 * rng.next_f64();
                    let hh = 0.16 + 0.10 * rng.next_f64();
                    let c = palette[(side * 5 + bay * 7 + sub + tier * 3) % palette.len()]
                        * (0.8 + 0.7 * rng.next_f64());
                    if side == 0 {
                        push_quad(
                            &mut geoms,
                            &mut attribs,
                            Point::new(wx, cy - hh, cz + hz),
                            Point::new(wx, cy - hh, cz - hz),
                            Point::new(wx, cy + hh, cz - hz),
                            Point::new(wx, cy + hh, cz + hz),
                            Material::Emissive { color: c },
                        );
                    } else {
                        push_quad(
                            &mut geoms,
                            &mut attribs,
                            Point::new(wx, cy - hh, cz - hz),
                            Point::new(wx, cy - hh, cz + hz),
                            Point::new(wx, cy + hh, cz + hz),
                            Point::new(wx, cy + hh, cz - hz),
                            Material::Emissive { color: c },
                        );
                    }
                }
            }
        }
    }

    // Raised walkway lantern signs (24 quads = 48 tris) above low matte bollards
    for i in 0..12 {
        let cz = -15.5 + i as f64 * 2.8;
        for &cx in &[-4.4, 4.4] {
            push_box(
                &mut geoms,
                &mut attribs,
                Point::new(cx - 0.16, 0.0, cz - 0.16),
                Point::new(cx + 0.16, 0.42, cz + 0.16),
                pillar_mat,
            );
            let c = palette[(i + if cx > 0.0 { 3 } else { 0 }) % palette.len()] * 0.9;
            push_quad(
                &mut geoms,
                &mut attribs,
                Point::new(cx - 0.18, 0.72, cz),
                Point::new(cx + 0.18, 0.72, cz),
                Point::new(cx + 0.18, 1.06, cz),
                Point::new(cx - 0.18, 1.06, cz),
                Material::Emissive { color: c },
            );
        }
    }

    // 2) Emissive spheres (~240 small spheres):
    // Catenary string lights across the courtyard
    for (row_idx, &pz) in [-14.0, -11.0, -8.0, -5.0, -2.0, 1.0, 4.0, 7.0, 10.0]
        .iter()
        .enumerate()
    {
        for k in 0..12 {
            let frac = (k as f64 + 0.5) / 12.0;
            let x = -6.6 + frac * 13.2;
            let sag = 1.4 * 4.0 * frac * (1.0 - frac);
            let y = 5.4 - sag + 0.15 * (rng.next_f64() - 0.5);
            let z = pz + 0.25 * (rng.next_f64() - 0.5);
            let c = palette[(row_idx * 3 + k) % palette.len()] * (0.85 + 0.5 * rng.next_f64());
            spheres.push(Sphere {
                center: Point::new(x, y, z),
                radius: 0.11,
                material: Material::Emissive { color: c },
            });
        }
    }

    // Low bollard & floating lantern orbs distributed around the courtyard and aisles
    for k in 0..132 {
        let lane = k % 4;
        let x = match lane {
            0 => -13.2 + 3.2 * rng.next_f64(),
            1 => -5.8 + 3.2 * rng.next_f64(),
            2 => 2.6 + 3.2 * rng.next_f64(),
            _ => 10.0 + 3.2 * rng.next_f64(),
        };
        let mut z = -16.5 + 31.0 * rng.next_f64();
        let mut y_final = 0.75 + 2.8 * rng.next_f64();
        if lane == 0 || lane == 3 {
            for &pz in &[-12.5, -6.5, -0.5, 5.5, 11.5] {
                if (z - pz).abs() < 0.75 {
                    z = pz + if z >= pz { 0.85 } else { -0.85 };
                }
            }
            if y_final > 4.2 {
                y_final = 4.2;
            }
        }
        let r = 0.085 + 0.04 * rng.next_f64();
        let c = palette[k % palette.len()] * (0.8 + 0.6 * rng.next_f64());
        spheres.push(Sphere {
            center: Point::new(x, y_final, z),
            radius: r,
            material: Material::Emissive { color: c },
        });
    }

    Scene::with_prims(spheres, geoms, attribs, Vec::new(), Vec::new(), false, accel)
}

pub fn many_lights_camera(aspect: f64) -> Camera {
    Camera::new(
        Vec3::new(0.0, 4.1, 16.2),
        Vec3::new(0.0, 1.9, -3.0),
        46.0,
        aspect,
        0.0,
    )
}
