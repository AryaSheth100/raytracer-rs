//! A path tracer with no dependencies by default (optional `gpu` feature via `wgpu`).
//!
//!     cargo run --release -- --width 800 --samples 100 --out render.ppm

mod bsdf;
mod bvh;
mod denoise;
#[cfg(feature = "gpu")]
mod gpu;
mod hdr;
mod image;
mod json;
mod obj;
mod rng;
mod scene;
mod vec3;

use denoise::{denoise_cpu, AovBuffers, DenoiseConfig, DenoiseMode};
use hdr::EnvMap;
use scene::{
    cornell_camera, cornell_diffuse_scene, cornell_mesh_camera, cornell_mesh_scene,
    cornell_scene, demo_camera, demo_scene, diffuse_env_camera, diffuse_env_scene, field_camera,
    field_scene, load_scene_file, materials_camera, materials_scene, render_cpu,
    render_cpu_with_aovs, Accel, AccelMode, ExportConfig, Integrator,
};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use vec3::Color;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Cpu,
    Gpu,
}

struct Args {
    width: usize,
    height: Option<usize>,
    aspect: Option<f64>,
    samples: u32,
    depth: u32,
    out: String,
    scene: String,
    scene_file: Option<String>,
    spheres: usize,
    accel: AccelMode,
    threads: usize,
    bench: bool,
    backend: Backend,
    integrator: Integrator,
    env: Option<String>,
    env_intensity: f64,
    no_dof: bool,
    export_scene: Option<String>,
    compare: Option<(String, String)>,
    denoise: DenoiseMode,
    aov_out: Option<String>,
    firefly_threshold: Option<f64>,
}

fn parse_aspect(val: &str) -> f64 {
    if let Some((a, b)) = val.split_once(':') {
        let w: f64 = a.parse().expect("aspect numerator must be a number");
        let h: f64 = b.parse().expect("aspect denominator must be a number");
        assert!(w > 0.0 && h > 0.0, "aspect ratio must be > 0");
        w / h
    } else {
        let r: f64 = val.parse().expect("aspect must be a number or W:H");
        assert!(r > 0.0, "aspect ratio must be > 0");
        r
    }
}

fn resolve_dimensions(width: usize, height: Option<usize>, aspect: Option<f64>) -> (usize, usize) {
    assert!(width >= 1, "width must be >= 1");
    let h = if let Some(h) = height {
        assert!(h >= 1, "height must be >= 1");
        h
    } else if let Some(a) = aspect {
        ((width as f64 / a).round() as usize).max(1)
    } else {
        (width * 9 / 16).max(1)
    };
    (width, h)
}

fn parse_denoise(val: &str) -> DenoiseMode {
    match val {
        "none" => DenoiseMode::None,
        "atrous" => DenoiseMode::Atrous,
        other => panic!("unknown denoise mode {other} (use none or atrous)"),
    }
}

fn parse_integrator(val: &str) -> Integrator {
    match val {
        "naive" => Integrator::Naive,
        "nee" => Integrator::Nee,
        "mis" => Integrator::Mis,
        other => panic!("unknown integrator {other} (use naive, nee, or mis)"),
    }
}

fn parse_accel(val: &str) -> AccelMode {
    match val {
        "bvh4" => AccelMode::Bvh4,
        "bvh2" => AccelMode::Bvh2,
        "none" => AccelMode::None,
        other => panic!("unknown accel {other} (use bvh2, bvh4, or none)"),
    }
}

fn parse_backend(val: &str) -> Backend {
    match val {
        "cpu" => Backend::Cpu,
        "gpu" => Backend::Gpu,
        other => panic!("unknown backend {other} (use cpu or gpu)"),
    }
}

fn parse_args() -> Args {
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut width = None;
    let mut height = None;
    let mut aspect = None;
    let mut samples = None;
    let mut depth = None;
    let mut out = None;
    let mut scene = None;
    let mut scene_file = None;
    let mut spheres = None;
    let mut accel = AccelMode::Bvh4;
    let mut threads = default_threads;
    let mut bench = false;
    let mut backend = Backend::Cpu;
    let mut integrator = Integrator::Mis;
    let mut env = None;
    let mut env_intensity = 1.0f64;
    let mut no_dof = false;
    let mut export_scene = None;
    let mut compare = None;
    let mut denoise = DenoiseMode::None;
    let mut aov_out = None;
    let mut firefly_threshold = None;

    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--no-bvh" => {
                accel = AccelMode::None;
                i += 1;
                continue;
            }
            "--no-dof" => {
                no_dof = true;
                i += 1;
                continue;
            }
            "--firefly-suppress" => {
                firefly_threshold = Some(4.0);
                i += 1;
                continue;
            }
            "--bench" | "bench" => {
                bench = true;
                i += 1;
                continue;
            }
            "--compare" => {
                let a = argv
                    .get(i + 1)
                    .unwrap_or_else(|| panic!("--compare needs two PPM paths"))
                    .clone();
                let b = argv
                    .get(i + 2)
                    .unwrap_or_else(|| panic!("--compare needs two PPM paths"))
                    .clone();
                compare = Some((a, b));
                i += 3;
                continue;
            }
            _ => {}
        }
        let val = argv
            .get(i + 1)
            .unwrap_or_else(|| panic!("{} needs a value", argv[i]));
        match argv[i].as_str() {
            "--width" => width = Some(val.parse().expect("width must be a number")),
            "--height" => height = Some(val.parse().expect("height must be a number")),
            "--aspect" => aspect = Some(parse_aspect(val)),
            "--samples" => samples = Some(val.parse().expect("samples must be a number")),
            "--depth" => depth = Some(val.parse().expect("depth must be a number")),
            "--out" => out = Some(val.clone()),
            "--scene" => scene = Some(val.clone()),
            "--scene-file" => scene_file = Some(val.clone()),
            "--spheres" => spheres = Some(val.parse().expect("spheres must be a number")),
            "--accel" => accel = parse_accel(val),
            "--backend" => backend = parse_backend(val),
            "--integrator" => integrator = parse_integrator(val),
            "--env" => env = Some(val.clone()),
            "--env-intensity" => {
                env_intensity = val.parse().expect("env-intensity must be a number");
            }
            "--export-scene" => export_scene = Some(val.clone()),
            "--denoise" => denoise = parse_denoise(val),
            "--aov-out" => aov_out = Some(val.clone()),
            "--firefly-threshold" => {
                let k: f64 = val.parse().expect("firefly-threshold must be a number");
                assert!(k > 0.0, "firefly-threshold must be > 0");
                firefly_threshold = Some(k);
            }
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
        height,
        aspect,
        samples: samples.unwrap_or(if bench { 128 } else { 50 }),
        depth: depth.unwrap_or(30),
        out: out.unwrap_or_else(|| "render.ppm".into()),
        scene: scene.unwrap_or_else(|| if bench { "field".into() } else { "demo".into() }),
        scene_file,
        spheres: spheres.unwrap_or(10_000),
        accel,
        threads,
        bench,
        backend,
        integrator,
        env,
        env_intensity,
        no_dof,
        export_scene,
        compare,
        denoise,
        aov_out,
        firefly_threshold,
    }
}

/// Gamma-correct (gamma 2) and clamp a linear color to 0..255.
fn to_rgb(c: Color) -> [u8; 3] {
    let f = |x: f64| (x.max(0.0).sqrt().min(0.999) * 256.0) as u8;
    [f(c.x), f(c.y), f(c.z)]
}

struct PpmImage {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

fn parse_ppm(bytes: &[u8]) -> Result<PpmImage, String> {
    let mut pos = 0;
    let next_token = |pos: &mut usize| -> Result<String, String> {
        loop {
            while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if *pos < bytes.len() && bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
                continue;
            }
            break;
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if start == *pos {
            return Err("unexpected EOF in PPM header".into());
        }
        String::from_utf8(bytes[start..*pos].to_vec())
            .map_err(|e| format!("invalid UTF-8 in PPM header: {e}"))
    };

    let magic = next_token(&mut pos)?;
    if magic != "P6" {
        return Err(format!("expected P6 PPM, got {magic}"));
    }
    let width: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM width: {e}"))?;
    let height: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM height: {e}"))?;
    let maxval: usize = next_token(&mut pos)?
        .parse()
        .map_err(|e| format!("invalid PPM maxval: {e}"))?;
    if maxval != 255 {
        return Err(format!("expected PPM maxval 255, got {maxval}"));
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err("missing whitespace before PPM pixel data".into());
    }
    pos += 1;
    let expected = width * height * 3;
    let data = &bytes[pos..];
    if data.len() != expected {
        return Err(format!(
            "PPM pixel byte length mismatch: expected {expected}, got {}",
            data.len()
        ));
    }
    Ok(PpmImage {
        width,
        height,
        pixels: data.to_vec(),
    })
}

struct PpmDiff {
    rmse_norm: f64,
    rmse_u8: f64,
    mean_abs_diff: [f64; 3],
    max_abs_diff_u8: u8,
}

fn compare_ppm_bytes(a: &[u8], b: &[u8]) -> PpmDiff {
    let mut sq_sum = 0.0f64;
    let mut abs_sum = [0.0f64; 3];
    let mut max_diff = 0u8;
    let px_count = a.len() / 3;
    for i in 0..px_count {
        for c in 0..3 {
            let va = a[i * 3 + c] as f64;
            let vb = b[i * 3 + c] as f64;
            let diff = (va - vb).abs();
            sq_sum += diff * diff;
            abs_sum[c] += diff;
            max_diff = max_diff.max(diff as u8);
        }
    }
    let rmse_u8 = (sq_sum / a.len() as f64).sqrt();
    PpmDiff {
        rmse_norm: rmse_u8 / 255.0,
        rmse_u8,
        mean_abs_diff: [
            abs_sum[0] / (px_count as f64 * 255.0),
            abs_sum[1] / (px_count as f64 * 255.0),
            abs_sum[2] / (px_count as f64 * 255.0),
        ],
        max_abs_diff_u8: max_diff,
    }
}

/// Encode linear RGB pixels (top-to-bottom) as binary PFM (`PF`, little-endian `-1.0`,
/// stored bottom-to-top per the Netpbm PFM convention).
fn write_pfm<W: Write>(out: &mut W, w: usize, h: usize, pixels: &[Color]) -> std::io::Result<()> {
    write!(out, "PF\n{w} {h}\n-1.0\n")?;
    for j in (0..h).rev() {
        let row = &pixels[j * w..(j + 1) * w];
        for c in row {
            out.write_all(&(c.x as f32).to_le_bytes())?;
            out.write_all(&(c.y as f32).to_le_bytes())?;
            out.write_all(&(c.z as f32).to_le_bytes())?;
        }
    }
    Ok(())
}

struct PfmImage {
    width: usize,
    height: usize,
    /// Top-to-bottom linear RGB pixels.
    pixels: Vec<[f32; 3]>,
}

fn parse_pfm(bytes: &[u8]) -> Result<PfmImage, String> {
    let mut lines = Vec::new();
    let mut pos = 0usize;
    for _ in 0..3 {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err("unexpected EOF in PFM header".into());
        }
        let s = std::str::from_utf8(&bytes[start..pos])
            .map_err(|e| format!("invalid UTF-8 in PFM header: {e}"))?
            .trim();
        lines.push(s);
        pos += 1;
    }
    if lines[0] != "PF" {
        return Err(format!("expected PF PFM, got {:?}", lines[0]));
    }
    let dims: Vec<&str> = lines[1].split_whitespace().collect();
    if dims.len() != 2 {
        return Err(format!("invalid PFM dimensions line: {:?}", lines[1]));
    }
    let width: usize = dims[0].parse().map_err(|e| format!("invalid PFM width: {e}"))?;
    let height: usize = dims[1]
        .parse()
        .map_err(|e| format!("invalid PFM height: {e}"))?;
    let scale: f32 = lines[2]
        .parse()
        .map_err(|e| format!("invalid PFM scale: {e}"))?;
    if scale == 0.0 || !scale.is_finite() {
        return Err(format!("invalid PFM scale: {scale}"));
    }
    let little_endian = scale < 0.0;
    let abs_scale = scale.abs();
    let data = &bytes[pos..];
    let expected = width * height * 12;
    if data.len() != expected {
        return Err(format!(
            "PFM pixel byte length mismatch: expected {expected}, got {}",
            data.len()
        ));
    }
    let mut pixels = vec![[0.0f32; 3]; width * height];
    for j in 0..height {
        let dst_row = height - 1 - j;
        for i in 0..width {
            let off = (j * width + i) * 12;
            let mut rgb = [0.0f32; 3];
            for c in 0..3 {
                let b: [u8; 4] = data[off + c * 4..off + (c + 1) * 4].try_into().unwrap();
                let v = if little_endian {
                    f32::from_le_bytes(b)
                } else {
                    f32::from_be_bytes(b)
                };
                rgb[c] = v * abs_scale;
            }
            pixels[dst_row * width + i] = rgb;
        }
    }
    Ok(PfmImage {
        width,
        height,
        pixels,
    })
}

fn write_pfm_file(path: &str, w: usize, h: usize, pixels: &[Color]) -> std::io::Result<()> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut out = BufWriter::new(std::fs::File::create(path)?);
    write_pfm(&mut out, w, h, pixels)
}

fn write_aovs(prefix: &str, aovs: &AovBuffers) -> std::io::Result<()> {
    let w = aovs.width;
    let h = aovs.height;
    let depth_rgb: Vec<Color> = aovs.depth.iter().map(|&d| Color::new(d, d, d)).collect();
    let var_rgb: Vec<Color> = aovs
        .variance
        .iter()
        .map(|&v| Color::new(v, v, v))
        .collect();
    write_pfm_file(&format!("{prefix}_albedo.pfm"), w, h, &aovs.albedo)?;
    write_pfm_file(&format!("{prefix}_normal.pfm"), w, h, &aovs.normal)?;
    write_pfm_file(&format!("{prefix}_depth.pfm"), w, h, &depth_rgb)?;
    write_pfm_file(&format!("{prefix}_variance.pfm"), w, h, &var_rgb)?;
    eprintln!(
        "wrote AOV PFMs: {prefix}_albedo.pfm, {prefix}_normal.pfm, {prefix}_depth.pfm, {prefix}_variance.pfm"
    );
    Ok(())
}

fn run_compare(path_a: &str, path_b: &str) -> std::io::Result<()> {
    let bytes_a = std::fs::read(path_a)?;
    let bytes_b = std::fs::read(path_b)?;
    if bytes_a.starts_with(b"PF\n") || bytes_b.starts_with(b"PF\n") {
        let img_a = parse_pfm(&bytes_a).unwrap_or_else(|e| panic!("{path_a}: {e}"));
        let img_b = parse_pfm(&bytes_b).unwrap_or_else(|e| panic!("{path_b}: {e}"));
        if (img_a.width, img_a.height) != (img_b.width, img_b.height) {
            eprintln!(
                "dimension mismatch: {path_a} is {}x{}, {path_b} is {}x{}",
                img_a.width, img_a.height, img_b.width, img_b.height
            );
            std::process::exit(1);
        }
        let mut sq_sum = 0.0f64;
        let mut bias_sum = [0.0f64; 3];
        let mut abs_sum = [0.0f64; 3];
        for (a, b) in img_a.pixels.iter().zip(img_b.pixels.iter()) {
            for c in 0..3 {
                let d = a[c] as f64 - b[c] as f64;
                sq_sum += d * d;
                bias_sum[c] += d;
                abs_sum[c] += d.abs();
            }
        }
        let n = img_a.pixels.len() as f64;
        let rmse = (sq_sum / (n * 3.0)).sqrt();
        println!(
            "compare {} vs {} ({}x{}, linear PFM): rmse={:.5}, bias_rgb=({:+.5}, {:+.5}, {:+.5}), mean_abs_rgb=({:.5}, {:.5}, {:.5})",
            path_a,
            path_b,
            img_a.width,
            img_a.height,
            rmse,
            bias_sum[0] / n,
            bias_sum[1] / n,
            bias_sum[2] / n,
            abs_sum[0] / n,
            abs_sum[1] / n,
            abs_sum[2] / n,
        );
        return Ok(());
    }
    let img_a = parse_ppm(&bytes_a).unwrap_or_else(|e| panic!("{path_a}: {e}"));
    let img_b = parse_ppm(&bytes_b).unwrap_or_else(|e| panic!("{path_b}: {e}"));
    if (img_a.width, img_a.height) != (img_b.width, img_b.height) {
        eprintln!(
            "dimension mismatch: {path_a} is {}x{}, {path_b} is {}x{}",
            img_a.width, img_a.height, img_b.width, img_b.height
        );
        std::process::exit(1);
    }
    let diff = compare_ppm_bytes(&img_a.pixels, &img_b.pixels);
    println!(
        "compare {} vs {} ({}x{}): rmse={:.5} ({:.2} / 255), mean_abs_rgb=({:.5}, {:.5}, {:.5}), max_u8_diff={}",
        path_a,
        path_b,
        img_a.width,
        img_a.height,
        diff.rmse_norm,
        diff.rmse_u8,
        diff.mean_abs_diff[0],
        diff.mean_abs_diff[1],
        diff.mean_abs_diff[2],
        diff.max_abs_diff_u8
    );
    Ok(())
}

fn main() -> std::io::Result<()> {
    let args = parse_args();
    if let Some((ref path_a, ref path_b)) = args.compare {
        return run_compare(path_a, path_b);
    }

    let (w, h) = resolve_dimensions(args.width, args.height, args.aspect);
    let scene_accel = match args.backend {
        Backend::Cpu => args.accel,
        Backend::Gpu => {
            #[cfg(not(feature = "gpu"))]
            {
                eprintln!(
                    "error: GPU backend is not enabled in this build. Rebuild with `--features gpu` (e.g. `cargo run --release --features gpu -- --backend gpu`)."
                );
                std::process::exit(1);
            }
            #[cfg(feature = "gpu")]
            AccelMode::Bvh2
        }
    };

    let t_build = Instant::now();
    let aspect = w as f64 / h as f64;
    let (mut scene, mut cam, scene_env_path, scene_env_intensity, scene_label) =
        if let Some(ref sf_path) = args.scene_file {
            let loaded = load_scene_file(Path::new(sf_path), aspect, scene_accel)
                .unwrap_or_else(|e| panic!("failed to load scene file {sf_path}: {e}"));
            let label = Path::new(sf_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("scene")
                .to_string();
            (
                loaded.scene,
                loaded.camera,
                loaded.env_path,
                loaded.env_intensity,
                label,
            )
        } else {
            let (sc, cm) = match args.scene.as_str() {
                "demo" => (demo_scene(2026, scene_accel), demo_camera(aspect)),
                "field" => (field_scene(args.spheres, 2026, scene_accel), field_camera(aspect)),
                "cornell" => (cornell_scene(scene_accel), cornell_camera(aspect)),
                "cornell-diffuse" => (cornell_diffuse_scene(scene_accel), cornell_camera(aspect)),
                "cornell-mesh" => (cornell_mesh_scene(scene_accel), cornell_mesh_camera(aspect)),
                "materials" => (materials_scene(scene_accel), materials_camera(aspect)),
                "diffuse-env" => (diffuse_env_scene(scene_accel), diffuse_env_camera(aspect)),
                other => panic!(
                    "unknown scene {other} (use demo, field, cornell, cornell-diffuse, cornell-mesh, materials, or diffuse-env)"
                ),
            };
            (sc, cm, None, 1.0, args.scene.clone())
        };

    let effective_env_path = args.env.as_deref().or(scene_env_path.as_deref());
    let env_map = effective_env_path.map(|p| {
        let e = EnvMap::load_hdr(Path::new(p)).unwrap_or_else(|err| panic!("{err}"));
        let intensity = if args.env.is_some() {
            args.env_intensity
        } else {
            scene_env_intensity
        };
        eprintln!("loaded HDR env {} ({}x{}, intensity={})", p, e.width, e.height, intensity);
        Arc::new(e)
    });
    let final_env_intensity = if args.env.is_some() {
        args.env_intensity
    } else {
        scene_env_intensity
    };

    if args.no_dof {
        cam = cam.without_dof();
    }
    scene = scene
        .with_env(env_map, final_env_intensity)
        .with_integrator(args.integrator);

    if let Some(ref json_path) = args.export_scene {
        let json = scene.to_json_with_meshes(
            &cam,
            &ExportConfig {
                name: &scene_label,
                width: w,
                height: h,
                samples: args.samples,
                depth: args.depth,
                env_path: effective_env_path,
            },
            Some(Path::new(json_path)),
        )?;
        std::fs::write(json_path, json)?;
        eprintln!("exported scene JSON to {json_path}");
        return Ok(());
    }
    let prim_summary = format!(
        "{} spheres, {} triangles ({} textures)",
        scene.spheres.len(),
        scene.tri_geoms.len(),
        scene.textures.len()
    );
    let bvh_dur = std::time::Duration::from_secs_f64(scene.bvh_build_secs);
    let accel_name = match scene.accel() {
        Accel::Bvh4(b) => {
            let bvh_mb = b.memory_bytes() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "{prim_summary}, BVH4 with {} nodes ({} leaves), depth {}, {:.2} MiB (BVH4 built in {:.2?}, total load+BVH {:.2?})",
                b.node_count(),
                b.leaf_count(),
                b.depth(),
                bvh_mb,
                bvh_dur,
                t_build.elapsed()
            );
            "bvh4"
        }
        Accel::Bvh2(b) => {
            let bvh_mb = b.memory_bytes() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "{prim_summary}, BVH2 with {} nodes, depth {}, {:.2} MiB (BVH2 built in {:.2?}, total load+BVH {:.2?})",
                b.node_count(),
                b.depth(),
                bvh_mb,
                bvh_dur,
                t_build.elapsed()
            );
            "bvh2"
        }
        Accel::None => {
            eprintln!("{prim_summary}, brute-force intersection (no BVH)");
            "none"
        }
    };

    let denoise_cfg = DenoiseConfig {
        firefly_threshold: args.firefly_threshold,
        ..DenoiseConfig::default()
    };

    let (pixels, total_rays, elapsed, threads_label) = match args.backend {
        Backend::Cpu => {
            if args.denoise == DenoiseMode::None && args.aov_out.is_none() {
                let t0 = Instant::now();
                let (pixels, total_rays) =
                    render_cpu(&scene, &cam, w, h, args.samples, args.depth, args.threads);
                (pixels, total_rays, t0.elapsed(), args.threads.to_string())
            } else {
                let t0 = Instant::now();
                let (aovs, total_rays) = render_cpu_with_aovs(
                    &scene,
                    &cam,
                    w,
                    h,
                    args.samples,
                    args.depth,
                    args.threads,
                );
                let render_elapsed = t0.elapsed();
                if let Some(ref prefix) = args.aov_out {
                    write_aovs(prefix, &aovs)?;
                }
                let pixels = match args.denoise {
                    DenoiseMode::None => aovs.color,
                    DenoiseMode::Atrous => {
                        let td = Instant::now();
                        let denoised = denoise_cpu(&aovs, &denoise_cfg, args.threads);
                        eprintln!(
                            "denoised (cpu, atrous, {} threads) in {:.2?}",
                            args.threads,
                            td.elapsed()
                        );
                        denoised
                    }
                };
                (pixels, total_rays, render_elapsed, args.threads.to_string())
            }
        }
        Backend::Gpu => {
            #[cfg(feature = "gpu")]
            {
                let t_setup = Instant::now();
                let mut gpu = gpu::GpuRenderer::new(&scene, &cam, w as u32, h as u32)
                    .unwrap_or_else(|e| {
                        eprintln!("error: failed to initialize GPU renderer: {e}");
                        std::process::exit(1);
                    });
                gpu.set_depth(args.depth);
                let setup_elapsed = t_setup.elapsed();
                eprintln!(
                    "GPU adapter: {} (device init, shader compile, BVH upload in {:.2?})",
                    gpu.adapter_name(),
                    setup_elapsed
                );

                let t0 = Instant::now();
                gpu.render_samples(args.samples);
                let elapsed = t0.elapsed();
                let total_rays = gpu.total_rays();
                let pixels = if args.bench {
                    Vec::new()
                } else {
                    if let Some(ref prefix) = args.aov_out {
                        let aovs = gpu.read_aovs();
                        write_aovs(prefix, &aovs)?;
                    }
                    match args.denoise {
                        DenoiseMode::None => gpu.read_image(),
                        DenoiseMode::Atrous => {
                            let denoiser =
                                gpu::GpuDenoiser::new(gpu.device(), w as u32, h as u32);
                            let target = denoiser.create_target(gpu.device(), gpu.accum_buffer());
                            let td = Instant::now();
                            denoiser.run(
                                gpu.device(),
                                gpu.queue(),
                                &target,
                                gpu.total_samples(),
                                &denoise_cfg,
                                false,
                            );
                            let denoise_elapsed = td.elapsed();
                            eprintln!("denoised (gpu, atrous) in {:.2?}", denoise_elapsed);
                            denoiser.read_output(gpu.device(), gpu.queue())
                        }
                    }
                };
                (pixels, total_rays, elapsed, "gpu".to_string())
            }
            #[cfg(not(feature = "gpu"))]
            unreachable!()
        }
    };

    let secs = elapsed.as_secs_f64();
    let mrays = total_rays as f64 / secs / 1e6;

    if args.bench {
        println!(
            "bench scene={} accel={} threads={} res={}x{} spp={} time={:.4}s rays={} mrays_per_sec={:.2}",
            scene_label, accel_name, threads_label, w, h, args.samples, secs, total_rays, mrays
        );
        return Ok(());
    }

    eprintln!(
        "rendered {w}x{h} @ {} spp ({threads_label}, {accel_name}) in {:.2?} ({total_rays} rays, {mrays:.1} M rays/s)",
        args.samples, elapsed
    );

    let mut out = BufWriter::new(std::fs::File::create(&args.out)?);
    if args.out.to_ascii_lowercase().ends_with(".pfm") {
        write_pfm(&mut out, w, h, &pixels)?;
    } else {
        write!(out, "P6\n{w} {h}\n255\n")?;
        for p in pixels {
            out.write_all(&to_rgb(p))?;
        }
    }
    eprintln!("wrote {}", args.out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_parser_and_compare() {
        let mut ppm_a = b"P6\n# comment\n2 1\n255\n".to_vec();
        ppm_a.extend_from_slice(&[10, 20, 30, 100, 110, 120]);
        let mut ppm_b = b"P6 2 1 255\n".to_vec();
        ppm_b.extend_from_slice(&[10, 20, 30, 103, 114, 120]);

        let parsed_a = parse_ppm(&ppm_a).unwrap();
        let parsed_b = parse_ppm(&ppm_b).unwrap();
        assert_eq!(parsed_a.width, 2);
        assert_eq!(parsed_a.height, 1);

        let same = compare_ppm_bytes(&parsed_a.pixels, &parsed_a.pixels);
        assert_eq!(same.rmse_u8, 0.0);

        let diff = compare_ppm_bytes(&parsed_a.pixels, &parsed_b.pixels);
        // Squared diffs: 0 + 0 + 0 + 9 + 16 + 0 = 25 across 6 channels => sqrt(25/6)
        assert!((diff.rmse_u8 - (25.0f64 / 6.0).sqrt()).abs() < 1e-9);
        assert_eq!(diff.max_abs_diff_u8, 4);
    }

    #[test]
    fn pfm_write_and_parse_roundtrip() {
        let pixels = vec![
            Color::new(0.1, 0.2, 0.3),   // top-left (j=0, i=0)
            Color::new(1.5, 2.5, 3.5),   // top-right (j=0, i=1)
            Color::new(4.0, 0.0, 0.5),   // bottom-left (j=1, i=0)
            Color::new(0.25, 0.5, 0.75), // bottom-right (j=1, i=1)
        ];
        let mut buf = Vec::new();
        write_pfm(&mut buf, 2, 2, &pixels).unwrap();
        let parsed = parse_pfm(&buf).unwrap();
        assert_eq!(parsed.width, 2);
        assert_eq!(parsed.height, 2);
        for (orig, read) in pixels.iter().zip(parsed.pixels.iter()) {
            assert!((orig.x as f32 - read[0]).abs() < 1e-6);
            assert!((orig.y as f32 - read[1]).abs() < 1e-6);
            assert!((orig.z as f32 - read[2]).abs() < 1e-6);
        }
    }

    #[test]
    fn height_and_aspect_resolution() {
        assert_eq!(resolve_dimensions(1280, None, None), (1280, 720));
        assert_eq!(resolve_dimensions(1024, Some(1024), None), (1024, 1024));
        assert_eq!(resolve_dimensions(1024, Some(512), Some(1.0)), (1024, 512));
        assert_eq!(resolve_dimensions(960, None, Some(parse_aspect("1:1"))), (960, 960));
        assert_eq!(resolve_dimensions(800, None, Some(parse_aspect("4:3"))), (800, 600));
        assert!((parse_aspect("16:9") - 16.0 / 9.0).abs() < 1e-12);
        assert!((parse_aspect("1.5") - 1.5).abs() < 1e-12);
    }
}
