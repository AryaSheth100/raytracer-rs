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
    assert_eq!(hit_count, 2);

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
fn triangle_light_pdf_integrates_to_one_over_sphere() {
    let tri = TriGeom {
        p0: Point::new(-1.0, 3.0, -1.0),
        p1: Point::new(1.5, 3.0, -0.5),
        p2: Point::new(0.2, 3.2, 1.4),
    };
    let (area, ng) = tri.area_and_normal();
    let origin = Point::new(0.3, 0.0, 0.2);
    let mut rng = Rng::new(12345);

    // Every sampled direction must hit the triangle and have matching solid-angle PDF.
    for _ in 0..5000 {
        let (dir, pdf) = sample_tri_light(origin, &tri, &mut rng).unwrap();
        let wr = WoopRay::new(&Ray { origin, dir });
        let (t, b0, b1) = tri.hit_woop(&wr, 1e-6, f64::INFINITY).unwrap();
        let hp = origin + dir * t;
        let lookup_pdf = tri_light_pdf_on_hit(origin, hp, ng, area);
        assert!(
            (pdf - lookup_pdf).abs() < 1e-6 * pdf.max(1.0),
            "tri light pdf mismatch: {pdf} vs {lookup_pdf} (b={b0},{b1})"
        );
    }

    // Monte Carlo integral of solid-angle PDF over the sphere = 4*pi * E[pdf * 1_hit].
    let n = 400_000;
    let mut sum = 0.0;
    for _ in 0..n {
        let dir = rng.unit_vector();
        let wr = WoopRay::new(&Ray { origin, dir });
        if let Some((t, _, _)) = tri.hit_woop(&wr, 1e-6, f64::INFINITY) {
            sum += tri_light_pdf_on_hit(origin, origin + dir * t, ng, area);
        }
    }
    let integral = 4.0 * PI * sum / n as f64;
    assert!(
        (integral - 1.0).abs() < 0.03,
        "triangle light pdf integral was {integral} (expected ~1.0)"
    );
}

#[test]
fn watertight_closed_box_edges_and_vertices_never_leak() {
    // Closed triangulated unit cube [-1, 1]^3 with shared vertices and diagonal edges.
    let mat = Material::Lambertian {
        albedo: Color::new(0.5, 0.5, 0.5),
    };
    let corners = [
        Point::new(-1.0, -1.0, -1.0),
        Point::new(1.0, -1.0, -1.0),
        Point::new(1.0, 1.0, -1.0),
        Point::new(-1.0, 1.0, -1.0),
        Point::new(-1.0, -1.0, 1.0),
        Point::new(1.0, -1.0, 1.0),
        Point::new(1.0, 1.0, 1.0),
        Point::new(-1.0, 1.0, 1.0),
    ];
    let faces = [
        [0, 1, 2, 3], // back
        [4, 7, 6, 5], // front
        [0, 4, 5, 1], // bottom
        [3, 2, 6, 7], // top
        [0, 3, 7, 4], // left
        [1, 5, 6, 2], // right
    ];
    let mut geoms = Vec::new();
    let mut attribs = Vec::new();
    for f in faces {
        push_quad(
            &mut geoms,
            &mut attribs,
            corners[f[0]],
            corners[f[1]],
            corners[f[2]],
            corners[f[3]],
            mat,
        );
    }
    let scene = Scene::with_prims(
        Vec::new(),
        geoms,
        attribs,
        Vec::new(),
        Vec::new(),
        false,
        AccelMode::Bvh4,
    );

    // Shoot rays from random interior and exterior origins directly at shared vertices,
    // shared cube edges, and shared face-diagonal edges (with small ULP perturbations).
    let mut rng = Rng::new(7777);
    let mut targets = corners.to_vec();
    for f in faces {
        // Face diagonal midpoints and cube edge midpoints
        targets.push((corners[f[0]] + corners[f[2]]) * 0.5);
        targets.push((corners[f[0]] + corners[f[1]]) * 0.5);
        targets.push((corners[f[1]] + corners[f[2]]) * 0.5);
        targets.push((corners[f[0]] + corners[f[2]]) * 0.25 + corners[f[1]] * 0.5);
    }

    for _ in 0..200 {
        let origin = Point::new(
            rng.range(-0.8, 0.8),
            rng.range(-0.8, 0.8),
            rng.range(-0.8, 0.8),
        );
        for &tgt in &targets {
            let base_dir = (tgt - origin).unit();
            for eps in [-1e-15, 0.0, 1e-15, -1e-7, 1e-7] {
                let dir = (base_dir + Vec3::new(eps, -eps * 0.5, eps * 0.25)).unit();
                let ray = Ray { origin, dir };
                assert!(
                    scene.hit(&ray, 1e-6, f64::INFINITY).is_some(),
                    "ray from inside closed mesh leaked at target {tgt:?} (eps={eps})"
                );
            }
        }
    }
}

fn bump_test_tri() -> (TriGeom, TriAttrib) {
    let n = Vec3::new(0.0, 1.0, 0.0);
    let g = TriGeom { p0: Point::new(0.0, 0.0, 0.0), p1: Point::new(1.0, 0.0, 0.0), p2: Point::new(0.0, 0.0, -1.0) };
    let mut a = TriAttrib::flat(Material::Lambertian { albedo: Color::new(1.0, 1.0, 1.0) });
    a.n0 = n;
    a.n1 = n;
    a.n2 = n;
    // u along +x, v along -z: tangent = +x, bitangent = -z.
    a.uv0 = [0.0, 0.0];
    a.uv1 = [1.0, 0.0];
    a.uv2 = [0.0, 1.0];
    (g, a)
}

fn solid(rgb: [u8; 3]) -> Texture {
    Texture::from_rgba_srgb(2, 2, [rgb[0], rgb[1], rgb[2], 255].repeat(4))
}

#[test]
fn normal_map_flat_is_identity_and_tilt_follows_tangent() {
    let (g, a) = bump_test_tri();
    let ns = Vec3::new(0.0, 1.0, 0.0);
    let nm = |tex: &Texture| {
        bump_shading_normal(ns, &g, &a, [0.3, 0.3], &BumpMap { tex: 0, kind: BumpKind::Normal, strength: 1.0 }, tex)
    };
    // (128,128,255) is the "no change" normal (up to 8-bit rounding).
    assert!((nm(&solid([128, 128, 255])) - ns).length() < 0.01);
    // +X in tangent space tilts toward the tangent (+x world).
    let tilted = nm(&solid([255, 128, 128]));
    assert!(tilted.x > 0.9 && tilted.y.abs() < 0.1, "{tilted:?}");
    // +Y tilts toward the bitangent (increasing v = -z world here).
    let tilted_y = nm(&solid([128, 255, 128]));
    assert!(tilted_y.z < -0.9, "{tilted_y:?}");
}

#[test]
fn height_map_constant_is_identity_and_ramp_tilts_against_slope() {
    let (g, a) = bump_test_tri();
    let ns = Vec3::new(0.0, 1.0, 0.0);
    let hm = |tex: &Texture| {
        bump_shading_normal(ns, &g, &a, [0.25, 0.25], &BumpMap { tex: 0, kind: BumpKind::Height, strength: 1.0 }, tex)
    };
    assert!((hm(&solid([90, 90, 90])) - ns).length() < 1e-9);
    // Height increasing with u (texture x): the normal tilts toward -u (= -x world).
    let ramp = Texture::from_rgba_srgb(4, 1, vec![0, 0, 0, 255, 80, 80, 80, 255, 160, 160, 160, 255, 240, 240, 240, 255]);
    let n = hm(&ramp);
    assert!(n.x < -0.1 && n.y > 0.0, "{n:?}");
}

#[test]
fn shading_normal_grazing_bend_prevents_black_face() {
    let geom = TriGeom {
        p0: Point::new(0.0, 0.0, 0.0),
        p1: Point::new(1.0, 0.0, 0.0),
        p2: Point::new(0.0, 0.0, 1.0),
    };
    // Vertex normals tilted strongly away from +X so wo=(1,0.01,0) has dot(wo, ns) < 0
    let n_tilted = Vec3::new(-0.8, 0.6, 0.0).unit();
    let attrib = TriAttrib {
        n0: n_tilted,
        n1: n_tilted,
        n2: n_tilted,
        uv0: [0.0, 0.0],
        uv1: [1.0, 0.0],
        uv2: [0.0, 1.0],
        material: Material::Lambertian {
            albedo: Color::new(0.8, 0.8, 0.8),
        },
        tex_id: NO_TEX,
        has_alpha: false,
    };
    let ray = Ray {
        origin: Point::new(1.0, 0.05, 0.2),
        dir: Vec3::new(-1.0, -0.05, 0.0).unit(),
    };
    let hit = attrib.make_hit(&geom, &ray, 1.0, 0.3, 0.3, 0, &[]);
    let wo = -ray.dir;
    assert!(
        wo.dot(hit.normal) >= 1e-4 - 1e-12,
        "grazing shading normal should stay in wo hemisphere: dot={}",
        wo.dot(hit.normal)
    );
}

#[test]
fn fog_overlap_and_transmittance() {
    let fog = Fog {
        sigma_t: 0.5,
        albedo: Color::new(1.0, 1.0, 1.0),
        g: 0.0,
        min: Point::new(-1.0, -1.0, -1.0),
        max: Point::new(1.0, 1.0, 1.0),
    };
    let o = Point::new(-3.0, 0.0, 0.0);
    let d = Vec3::new(1.0, 0.0, 0.0);
    assert_eq!(fog.overlap(o, d, 0.0, f64::INFINITY), Some((2.0, 4.0)));
    assert_eq!(fog.overlap(o, d, 0.0, 3.0), Some((2.0, 3.0)), "clipped by a closer hit");
    assert_eq!(fog.overlap(o, Vec3::new(0.0, 1.0, 0.0), 0.0, f64::INFINITY), None, "misses the box");
    assert!((fog.transmittance(o, d, 0.0, f64::INFINITY) - (-1.0f64).exp()).abs() < 1e-12);
    assert_eq!(fog.transmittance(o, -d, 0.0, f64::INFINITY), 1.0);
}

#[test]
fn hg_phase_normalized_and_sampling_matches_pdf() {
    let mut rng = Rng::new(5);
    for g in [-0.6, 0.0, 0.3, 0.8] {
        // Integral over the sphere = 1 (uniform-sphere Monte Carlo).
        let n = 200_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let cos_t = 1.0 - 2.0 * rng.next_f64();
            sum += hg_phase(cos_t, g) * 4.0 * std::f64::consts::PI;
        }
        assert!((sum / n as f64 - 1.0).abs() < 0.02, "g={g}: integral {}", sum / n as f64);
        // Sampled directions: pdf equals the phase value and mean cosine equals g.
        let dir = Vec3::new(0.3, -0.5, 0.8).unit();
        let mut mean_cos = 0.0;
        for _ in 0..n {
            let (wi, pdf) = hg_sample(dir, g, rng.next_f64(), rng.next_f64());
            let c = dir.dot(wi);
            assert!((pdf - hg_phase(c, g)).abs() < 1e-9 * pdf.max(1.0));
            mean_cos += c;
        }
        assert!((mean_cos / n as f64 - g).abs() < 0.01, "g={g}: mean cos {}", mean_cos / n as f64);
    }
}

/// Non-absorbing fog (albedo 1) under uniform unit illumination must stay at radiance 1:
/// scattering only redistributes light (white furnace for the medium code paths).
#[test]
fn fog_white_furnace_conserves_energy() {
    let env = Arc::new(EnvMap::from_pixels(16, 8, vec![Color::new(1.0, 1.0, 1.0); 16 * 8]));
    let cam = Camera::new(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 0.0), 35.0, 1.0, 0.0);
    for &integrator in &[Integrator::Naive, Integrator::Nee, Integrator::Mis] {
        let scene = Scene::with_accel(vec![], false, AccelMode::Bvh4)
            .with_env(Some(env.clone()), 1.0)
            .with_integrator(integrator)
            .with_fog(
                1.5,
                Color::new(1.0, 1.0, 1.0),
                0.4,
                Some((Point::new(-1.0, -1.0, -1.0), Point::new(1.0, 1.0, 1.0))),
            );
        let (pixels, _) = render_cpu(&scene, &cam, 8, 8, 2048, 64, 4);
        let mean = pixels.iter().map(|c| (c.x + c.y + c.z) / 3.0).sum::<f64>() / pixels.len() as f64;
        assert!((mean - 1.0).abs() < 0.02, "{integrator:?}: furnace mean {mean}");
    }
}

/// Index-matched (ior 1) glass with interior absorption in front of an emitter: no
/// refraction or Fresnel, so radiance = Le * exp(-σa * chord) exactly (Beer-Lambert),
/// in RGB and spectral mode.
#[test]
fn glass_absorption_follows_beer_lambert() {
    let le = 2.0;
    let sigma = [0.2f32, 0.5, 1.0];
    // Very narrow field of view: every pixel's ray crosses the sphere almost through
    // its centre, so the chord is 2r = 2.
    let cam = Camera::new(Vec3::new(0.0, 0.0, 6.0), Vec3::new(0.0, 0.0, 0.0), 0.5, 1.0, 0.0);
    for spectral in [false, true] {
        let scene = Scene::with_accel(
            vec![
                Sphere {
                    center: Vec3::new(0.0, 0.0, 0.0),
                    radius: 1.0,
                    material: Material::Dielectric { ior: 1.0, roughness: 0.0, dispersion: 0.0, absorption: sigma },
                },
                Sphere {
                    center: Vec3::new(0.0, 0.0, -200.0),
                    radius: 150.0,
                    material: Material::Emissive { color: Color::new(le, le, le) },
                },
            ],
            false,
            AccelMode::Bvh4,
        )
        .with_spectral(Some(spectral));
        let (px, _) = render_cpu(&scene, &cam, 4, 4, 1024, 8, 4);
        let m = px.iter().fold(Color::default(), |a, c| a + *c) / px.len() as f64;
        let expect = if spectral {
            // Absorption is non-linear, so the spectral reference integrates
            // exp(-σ(λ)·2) over wavelength with the same Smits-upsampled σ(λ).
            let s = Color::new(sigma[0] as f64, sigma[1] as f64, sigma[2] as f64);
            let n = 4700;
            let dl = (crate::spectral::LAMBDA_MAX - crate::spectral::LAMBDA_MIN) / n as f64;
            let mut acc = Color::default();
            for i in 0..n {
                let l = crate::spectral::LAMBDA_MIN + (i as f64 + 0.5) * dl;
                let sl = crate::spectral::smits_value(s, &crate::spectral::smits_basis_at(l));
                acc += crate::spectral::rgb_weight(l) * (le * (-2.0 * sl).exp() * dl);
            }
            [acc.x, acc.y, acc.z]
        } else {
            sigma.map(|s| le * (-2.0 * s as f64).exp())
        };
        // RGB is exact; spectral leaves only wavelength-sampling noise.
        let tol = if spectral { 0.02 } else { 1e-3 };
        for (got, want) in [(m.x, expect[0]), (m.y, expect[1]), (m.z, expect[2])] {
            assert!((got - want).abs() < tol * want.max(0.1), "spectral={spectral}: {m:?} vs {expect:?}");
        }
    }
}

/// Thicker glass absorbs more: the same tinted material looks more saturated through a
/// big sphere than through a small one (a per-object medium, not a surface tint).
#[test]
fn glass_absorption_depends_on_thickness() {
    let sigma = [0.05f32, 0.4, 0.9];
    let mat = Material::Dielectric { ior: 1.0, roughness: 0.0, dispersion: 0.0, absorption: sigma };
    let le = Material::Emissive { color: Color::new(1.0, 1.0, 1.0) };
    let cam = Camera::new(Vec3::new(0.0, 0.0, 8.0), Vec3::new(0.0, 0.0, 0.0), 0.4, 1.0, 0.0);
    let blue_ratio = |r: f64| {
        let scene = Scene::with_accel(
            vec![
                Sphere { center: Vec3::new(0.0, 0.0, 0.0), radius: r, material: mat },
                Sphere { center: Vec3::new(0.0, 0.0, -200.0), radius: 150.0, material: le },
            ],
            false,
            AccelMode::Bvh4,
        );
        let (px, _) = render_cpu(&scene, &cam, 2, 2, 64, 8, 2);
        let m = px.iter().fold(Color::default(), |a, c| a + *c) / px.len() as f64;
        m.z / m.x
    };
    let (thin, thick) = (blue_ratio(0.25), blue_ratio(1.5));
    assert!(thick < 0.5 * thin, "blue/red through thin {thin} vs thick {thick}");
}

/// Spectral transport of a scene without dispersion reproduces the RGB render
/// (Smits upsampling round-trips colours within ~1-3%, interreflections compound it).
#[test]
fn spectral_matches_rgb_without_dispersion() {
    let (w, h) = (32, 24);
    let cam = cornell_camera(w as f64 / h as f64);
    let rgb = cornell_scene(AccelMode::Bvh4);
    assert!(!rgb.has_dispersion());
    let spec = cornell_scene(AccelMode::Bvh4).with_spectral(Some(true));
    let mean = |sc: &Scene| {
        let (px, _) = render_cpu(sc, &cam, w, h, 1024, 16, 8);
        let n = px.len() as f64;
        px.iter().fold(Color::default(), |a, c| a + *c) / n
    };
    let (a, b) = (mean(&rgb), mean(&spec));
    for (x, y) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
        assert!((x - y).abs() < 0.04 * x.max(1e-3), "rgb {a:?} vs spectral {b:?}");
    }
}

/// Albedo-1 diffuse sphere in a uniform white environment stays at 1 in spectral mode.
#[test]
fn spectral_white_furnace() {
    let env = Arc::new(EnvMap::from_pixels(16, 8, vec![Color::new(1.0, 1.0, 1.0); 16 * 8]));
    let cam = Camera::new(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 0.0), 25.0, 1.0, 0.0);
    let scene = Scene::with_accel(
        vec![Sphere {
            center: Vec3::new(0.0, 0.0, 0.0),
            radius: 1.0,
            material: Material::Lambertian { albedo: Color::new(1.0, 1.0, 1.0) },
        }],
        false,
        AccelMode::Bvh4,
    )
    .with_env(Some(env), 1.0)
    .with_spectral(Some(true));
    let (px, _) = render_cpu(&scene, &cam, 8, 8, 2048, 64, 4);
    let m = px.iter().fold(Color::default(), |a, c| a + *c) / px.len() as f64;
    for v in [m.x, m.y, m.z] {
        assert!((v - 1.0).abs() < 0.02, "furnace {m:?}");
    }
}

/// Dispersive glass splits white light into colour; the same glass without dispersion
/// leaves the (all-grey) prism scene grey. Spectral mode turns on automatically.
#[test]
fn dispersion_creates_colour() {
    let (w, h) = (64, 36);
    let cam = prism_camera(w as f64 / h as f64);
    let disp = prism_scene(AccelMode::Bvh4).with_spectral(None);
    assert!(disp.spectral && disp.has_dispersion());
    let mut flat = prism_scene(AccelMode::Bvh4);
    let undisperse = |m: &mut Material| {
        if let Material::Dielectric { dispersion, .. } = m {
            *dispersion = 0.0;
        }
    };
    flat.spheres.iter_mut().for_each(|s| undisperse(&mut s.material));
    flat.tri_attribs.iter_mut().for_each(|a| undisperse(&mut a.material));
    let flat = flat.with_spectral(Some(true));
    assert!(!flat.has_dispersion());
    // Most saturated 4x4 block average: the rainbow is local, and averaging blocks
    // cancels most of the per-pixel colour noise of wavelength sampling.
    let chroma = |sc: &Scene| {
        let (px, _) = render_cpu(sc, &cam, w, h, 512, 12, 8);
        let mut best = 0.0f64;
        for by in 0..h / 4 {
            for bx in 0..w / 4 {
                let mut c = Color::default();
                for y in 0..4 {
                    for x in 0..4 {
                        let p = px[(by * 4 + y) * w + bx * 4 + x];
                        c += Color::new(p.x.min(1.0), p.y.min(1.0), p.z.min(1.0)) / 16.0;
                    }
                }
                best = best.max(c.x.max(c.y).max(c.z) - c.x.min(c.y).min(c.z));
            }
        }
        best
    };
    let (cd, cf) = (chroma(&disp), chroma(&flat));
    assert!(cd > 4.0 * cf && cd > 0.05, "chroma with dispersion {cd} vs without {cf}");
}

/// Dispersion and absorption survive JSON export -> parse; Sellmeier data is fitted.
#[test]
fn dielectric_json_round_trip_and_sellmeier() {
    let m = Material::Dielectric { ior: 1.7, roughness: 0.1, dispersion: 0.016, absorption: [0.5, 1.0, 2.0] };
    let scene = Scene::with_accel(
        vec![Sphere { center: Vec3::new(0.0, 0.0, 0.0), radius: 1.0, material: m }],
        false,
        AccelMode::Bvh4,
    );
    let cam = Camera::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, 0.0), 40.0, 1.0, 0.0);
    let json = scene.to_json(
        &cam,
        &ExportConfig { name: "glass", width: 64, height: 64, samples: 16, depth: 8, env_path: None },
    );
    let loaded = load_scene_from_bytes(&json, Path::new("."), 1.0, AccelMode::Bvh4, |_| Ok(None)).unwrap();
    let Material::Dielectric { ior, roughness, dispersion, absorption } = loaded.scene.spheres[0].material else {
        panic!("not glass after round trip");
    };
    assert_eq!((ior, roughness, dispersion, absorption), (1.7, 0.1, 0.016, [0.5, 1.0, 2.0]));

    let v = crate::json::parse_json(
        r#"{"type": "glass", "sellmeier": {"b": [1.03961212, 0.231792344, 1.01046945],
            "c": [0.00600069867, 0.0200179144, 103.560653]}}"#,
    )
    .unwrap();
    let Material::Dielectric { ior, dispersion, .. } = parse_material_json(&v).unwrap() else {
        panic!("not glass");
    };
    assert!((ior - 1.5168).abs() < 3e-4 && dispersion > 0.003 && dispersion < 0.006, "{ior} {dispersion}");
}

#[test]
fn spectral_auto_mode_follows_dispersion() {
    assert!(!cornell_scene(AccelMode::Bvh4).with_spectral(None).spectral);
    assert!(prism_scene(AccelMode::Bvh4).with_spectral(None).spectral);
    assert!(cornell_scene(AccelMode::Bvh4).with_spectral(Some(true)).spectral);
    assert!(!prism_scene(AccelMode::Bvh4).with_spectral(Some(false)).spectral);
}

/// Purely absorbing fog in front of an emitter: radiance = Le * exp(-sigma_t * d)
/// (Beer-Lambert), for every integrator.
#[test]
fn fog_absorption_follows_beer_lambert() {
    let le = 3.0;
    let cam = Camera::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, 0.0), 10.0, 1.0, 0.0);
    for &integrator in &[Integrator::Naive, Integrator::Mis] {
        let scene = Scene::with_accel(
            vec![Sphere {
                center: Vec3::new(0.0, 0.0, -100.0),
                radius: 90.0,
                material: Material::Emissive { color: Color::new(le, le, le) },
            }],
            false,
            AccelMode::Bvh4,
        )
        .with_integrator(integrator)
        .with_fog(
            0.4,
            Color::new(0.0, 0.0, 0.0),
            0.0,
            Some((Point::new(-50.0, -50.0, -2.0), Point::new(50.0, 50.0, 2.0))),
        );
        let (pixels, _) = render_cpu(&scene, &cam, 4, 4, 4096, 4, 4);
        let mean = pixels.iter().map(|c| c.x).sum::<f64>() / pixels.len() as f64;
        let expected = le * (-0.4f64 * 4.0).exp(); // 4 units of fog along the view axis
        assert!((mean - expected).abs() < 0.03 * expected, "{integrator:?}: {mean} vs {expected}");
    }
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
fn cornell_mesh_naive_vs_mis_converge_to_same_mean() {
    let (w, h) = (48usize, 48usize);
    let cam = cornell_mesh_camera(w as f64 / h as f64);

    let scene_mis = cornell_mesh_scene(AccelMode::Bvh4).with_integrator(Integrator::Mis);
    let scene_naive = cornell_mesh_scene(AccelMode::Bvh4).with_integrator(Integrator::Naive);

    let (px_mis, _) = render_cpu(&scene_mis, &cam, w, h, 128, 16, 8);
    let (px_naive, _) = render_cpu(&scene_naive, &cam, w, h, 1024, 16, 8);

    let mean = |px: &[Color]| {
        px.iter().copied().fold(Color::default(), |a, b| a + b) / px.len() as f64
    };
    let m_mis = mean(&px_mis);
    let m_naive = mean(&px_naive);
    assert!(
        (m_mis.x - m_naive.x).abs() < 0.03
            && (m_mis.y - m_naive.y).abs() < 0.03
            && (m_mis.z - m_naive.z).abs() < 0.03,
        "cornell-mesh naive vs mis diverged: mis={m_mis:?} vs naive={m_naive:?}"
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
    let center = 9 * 32 + 16;
    assert!((aovs.albedo[center] - alb).length() < 1e-12);
    assert!((aovs.normal[center].length() - 1.0).abs() < 1e-12);
    assert!(aovs.depth[center] > 2.9 && aovs.depth[center] < 3.2);

    assert_eq!(aovs.normal[0], Vec3::default());
    assert_eq!(aovs.depth[0], 0.0);
    assert!(aovs.albedo[0].x > 0.4 && aovs.albedo[0].z > 0.6);

    let wall_alb = Color::new(0.2, 0.7, 0.4);
    let chain_scene = Scene::with_accel(
        vec![
            Sphere {
                center: Vec3::new(0.0, 0.0, 0.0),
                radius: 1.0,
                material: Material::Dielectric {
                    ior: 1.5,
                    roughness: 0.0,
                    dispersion: 0.0,
                    absorption: [0.0; 3],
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
    let ray = Ray {
        origin: Vec3::new(0.0, 0.0, 4.0),
        dir: Vec3::new(0.0, 0.0, -1.0),
    };
    let (_c, chain_aov) = chain_scene.trace_counted_with_aov(&ray, 10, &mut rng, &mut rays);
    assert!((chain_aov.albedo - wall_alb).length() < 1e-6);
    assert!((chain_aov.normal - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-6);
    assert!(chain_aov.depth > 6.5);
}

#[test]
fn load_scene_from_bytes_loads_obj_mtl_and_tex_without_fs() {
    let json = r#"{
        "sky": true,
        "camera": { "from": [0.0, 0.5, 3.0], "at": [0.0, 0.0, 0.0], "vfov": 45.0 },
        "meshes": [{ "obj": "tri.obj" }]
    }"#;
    let obj = b"mtllib tri.mtl\nusemtl m0\nv -1 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0.5 1\nf 1/1 2/2 3/3\n";
    let mtl = b"newmtl m0\nKd 1 1 1\nmap_Kd tex.ppm\n";
    let mut ppm = b"P6\n1 1\n255\n".to_vec();
    ppm.extend_from_slice(&[200, 100, 50]);

    let loaded = load_scene_from_bytes(json, Path::new("virtual"), 16.0 / 9.0, AccelMode::Bvh2, |p| {
        let s = p.to_string_lossy();
        if s.ends_with("tri.obj") {
            Ok(Some(obj.to_vec()))
        } else if s.ends_with("tri.mtl") {
            Ok(Some(mtl.to_vec()))
        } else if s.ends_with("tex.ppm") {
            Ok(Some(ppm.clone()))
        } else {
            Ok(None)
        }
    })
    .unwrap();

    assert_eq!(loaded.scene.tri_geoms.len(), 1);
    assert_eq!(loaded.scene.textures.len(), 1);
    assert!(loaded.env.is_none());
}
