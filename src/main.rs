//! A path tracer with no dependencies by default (optional `gpu` feature via `wgpu`).
//!
//!     cargo run --release -- --width 800 --samples 100 --out render.ppm

use raytracer_rs::denoise::{denoise_cpu, AovBuffers, DenoiseConfig, DenoiseMode};
#[cfg(feature = "gpu")]
use raytracer_rs::gpu;
use raytracer_rs::hdr::EnvMap;
use raytracer_rs::image::{
    compare_ppm_bytes, parse_pfm, parse_ppm, to_rgb, write_pfm, write_pfm_file,
};
use raytracer_rs::restir::{render_cpu_restir, render_cpu_restir_with_aovs};
use raytracer_rs::scene::{
    cornell_camera, cornell_diffuse_scene, cornell_mesh_camera, cornell_mesh_scene,
    cornell_scene, demo_camera, demo_scene, diffuse_env_camera, diffuse_env_scene, field_camera,
    field_scene, load_scene_file, many_lights_camera, many_lights_scene, materials_camera,
    materials_scene, prism_camera, prism_scene, render_cpu, render_cpu_with_aovs, Accel, AccelMode, Camera, ExportConfig,
    Integrator, Scene,
};
use raytracer_rs::vec3::Color;
#[cfg(feature = "gpu")]
use raytracer_rs::viewer::app::ViewerConfig;
#[cfg(feature = "gpu")]
use raytracer_rs::viewer::headless::{run_headless, HeadlessOptions};
#[cfg(feature = "viewer")]
use raytracer_rs::viewer::native::run_windowed;
#[cfg(feature = "gpu")]
use raytracer_rs::viewer::pacer::TonemapMode;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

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
    restir: bool,
}

fn parse_on_off(flag: &str, val: &str) -> bool {
    match val {
        "on" | "true" | "1" => true,
        "off" | "false" | "0" => false,
        other => panic!("unknown {flag} value {other} (use on or off)"),
    }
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

/// `--sampler random|sobol`: GPU sample generator (independent PCG or Owen-scrambled Sobol).
fn set_sampler(val: &str) {
    let qmc = match val {
        "sobol" | "qmc" => true,
        "random" | "pcg" => false,
        other => panic!("unknown sampler {other} (use random/sobol)"),
    };
    #[cfg(feature = "gpu")]
    raytracer_rs::gpu::QMC_SAMPLING.store(qmc, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "gpu"))]
    let _ = qmc;
}

/// `--warmup MS`: untimed GPU rendering before the timed render (benchmarking).
static WARMUP_MS: std::sync::Mutex<u64> = std::sync::Mutex::new(0);

/// `--seed N`: GPU sample generator seed (independent renders of the same scene).
fn set_seed(val: &str) {
    let seed: u32 = val.parse().expect("seed must be a non-negative integer");
    #[cfg(feature = "gpu")]
    raytracer_rs::gpu::SAMPLE_SEED.store(seed, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "gpu"))]
    let _ = seed;
}

/// True until `--gpu-traversal` names a specific mode: pick hardware RT automatically.
#[cfg(feature = "gpu")]
static AUTO_TRAVERSAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `auto`, before loading the scene: assume hardware RT if the GPU has it, which also skips
/// the CPU BVH build. Returns the acceleration structure the scene should be loaded with.
#[cfg(feature = "gpu")]
fn gpu_scene_accel() -> AccelMode {
    if AUTO_TRAVERSAL.load(std::sync::atomic::Ordering::Relaxed) && gpu::hardware_rt_available() {
        gpu::set_traversal_mode(gpu::TraversalMode::HardwareRt);
    }
    if gpu::traversal_mode() == gpu::TraversalMode::HardwareRt {
        AccelMode::None
    } else {
        AccelMode::Bvh2
    }
}

/// `auto`, once the scene is known: tiny scenes go back to the software BVH (built during
/// GPU setup).
#[cfg(feature = "gpu")]
fn finish_auto_traversal(scene: &Scene) {
    if AUTO_TRAVERSAL.load(std::sync::atomic::Ordering::Relaxed) {
        let hardware = gpu::traversal_mode() == gpu::TraversalMode::HardwareRt;
        gpu::set_traversal_mode(gpu::auto_traversal(hardware, scene.spheres.len() + scene.tri_geoms.len()));
    }
}

/// `--gpu-traversal auto|stack|flat|threaded|hwrt`: GPU ray traversal baked into the shader.
fn set_gpu_traversal(val: &str) {
    #[cfg(feature = "gpu")]
    {
        use raytracer_rs::gpu::{set_traversal_mode, TraversalMode};
        AUTO_TRAVERSAL.store(val == "auto", std::sync::atomic::Ordering::Relaxed);
        if val == "auto" {
            return;
        }
        set_traversal_mode(match val {
            "stack" => TraversalMode::Stack,
            "flat" => TraversalMode::Flat,
            "threaded" => TraversalMode::Threaded,
            #[cfg(not(target_arch = "wasm32"))]
            "hwrt" => TraversalMode::HardwareRt,
            other => panic!("unknown --gpu-traversal {other} (use auto, stack, flat, threaded, or hwrt)"),
        });
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = val;
        eprintln!("--gpu-traversal ignored: built without the `gpu` feature");
    }
}

/// Fog flags (`--fog tau`, `--fog-g g`, `--fog-albedo a`), shared by the render and `view`
/// commands and applied when the scene is loaded.
static FOG_ARGS: std::sync::Mutex<(f64, f64, f64)> = std::sync::Mutex::new((0.0, 0.3, 0.9));

/// `--spectral on|off|auto` (auto = on iff the scene has dispersive glass).
static SPECTRAL_ARG: std::sync::Mutex<Option<bool>> = std::sync::Mutex::new(None);

fn set_spectral_arg(val: &str) {
    *SPECTRAL_ARG.lock().unwrap() = match val {
        "on" | "true" | "1" => Some(true),
        "off" | "false" | "0" => Some(false),
        "auto" => None,
        other => panic!("unknown spectral mode {other} (use on/off/auto)"),
    };
}

fn set_fog_arg(flag: &str, val: &str) {
    let v: f64 = val.parse().unwrap_or_else(|_| panic!("{flag} needs a number"));
    let mut f = FOG_ARGS.lock().unwrap();
    match flag {
        "--fog" => f.0 = v.max(0.0),
        "--fog-g" => f.1 = v.clamp(-0.95, 0.95),
        _ => f.2 = v.clamp(0.0, 1.0),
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
    let mut restir = false;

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
            "--gpu-traversal" => set_gpu_traversal(val),
            "--sampler" => set_sampler(val),
            "--seed" => set_seed(val),
            "--warmup" => *WARMUP_MS.lock().unwrap() = val.parse().expect("warmup is in milliseconds"),
            "--backend" => backend = parse_backend(val),
            "--integrator" => integrator = parse_integrator(val),
            "--env" => env = Some(val.clone()),
            "--env-intensity" => {
                env_intensity = val.parse().expect("env-intensity must be a number");
            }
            "--export-scene" => export_scene = Some(val.clone()),
            "--denoise" => denoise = parse_denoise(val),
            "--restir" => restir = parse_on_off("--restir", val),
            "--fog" | "--fog-g" | "--fog-albedo" => set_fog_arg(argv[i].as_str(), val),
            "--spectral" => set_spectral_arg(val),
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
        restir,
    }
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

#[allow(clippy::too_many_arguments)]
fn load_configured_scene(
    scene_name: &str,
    scene_file: Option<&str>,
    spheres: usize,
    aspect: f64,
    scene_accel: AccelMode,
    env_override: Option<&str>,
    env_intensity_override: f64,
    no_dof: bool,
    integrator: Integrator,
) -> (Scene, Camera, Option<String>, String, Option<f64>) {
    let (mut scene, mut cam, scene_env_path, scene_env_intensity, scene_label, scene_exposure) =
        if let Some(sf_path) = scene_file {
            let label = Path::new(sf_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("scene")
                .to_string();
            let lower = sf_path.to_ascii_lowercase();
            if lower.ends_with(".glb") || lower.ends_with(".gltf") {
                // Quick view of a single glTF model: auto-framed camera, ground plane and the
                // studio HDRI (if downloaded; else the analytic sky).
                let bytes = std::fs::read(sf_path)
                    .unwrap_or_else(|e| panic!("failed to read glTF {sf_path}: {e}"));
                let dir = Path::new(sf_path).parent().unwrap_or_else(|| Path::new("."));
                let mesh = raytracer_rs::gltf::parse_gltf(
                    &bytes,
                    dir,
                    &mut |p| match std::fs::read(p) {
                        Ok(b) => Ok(Some(b)),
                        Err(_) => Ok(None),
                    },
                    &[],
                )
                .unwrap_or_else(|e| panic!("failed to parse glTF {sf_path}: {e}"));
                let (sc, cm) =
                    raytracer_rs::scene::showcase_scene_from_mesh(mesh, aspect, scene_accel)
                        .unwrap_or_else(|e| panic!("{sf_path}: {e}"));
                let studio = Path::new("assets/studio_small_09_1k.hdr");
                let env_p = studio.exists().then(|| studio.to_string_lossy().into_owned());
                (sc, cm, env_p, 1.0, label, Some(0.0))
            } else if sf_path.ends_with(".rtscene") {
                let bytes = std::fs::read(sf_path)
                    .unwrap_or_else(|e| panic!("failed to read rtscene {sf_path}: {e}"));
                let loaded = raytracer_rs::rtscene::load_rtscene_from_bytes(
                    &bytes,
                    aspect,
                    scene_accel,
                    None,
                )
                .unwrap_or_else(|e| panic!("failed to parse rtscene {sf_path}: {e}"));
                let env_p = loaded.default_env.map(|name| {
                    let cand1 = Path::new("assets").join(&name);
                    if cand1.exists() {
                        cand1.to_string_lossy().into_owned()
                    } else {
                        Path::new(sf_path)
                            .parent()
                            .unwrap_or_else(|| Path::new("."))
                            .join("../assets")
                            .join(&name)
                            .to_string_lossy()
                            .into_owned()
                    }
                });
                (
                    loaded.scene,
                    loaded.camera,
                    env_p,
                    loaded.env_intensity,
                    label,
                    Some(loaded.exposure_ev),
                )
            } else {
                let loaded = load_scene_file(Path::new(sf_path), aspect, scene_accel)
                    .unwrap_or_else(|e| panic!("failed to load scene file {sf_path}: {e}"));
                (
                    loaded.scene,
                    loaded.camera,
                    loaded.env_path,
                    loaded.env_intensity,
                    label,
                    loaded.exposure_ev,
                )
            }
        } else {
            let (sc, cm) = match scene_name {
                "demo" => (demo_scene(2026, scene_accel), demo_camera(aspect)),
                "field" => (field_scene(spheres, 2026, scene_accel), field_camera(aspect)),
                "cornell" => (cornell_scene(scene_accel), cornell_camera(aspect)),
                "cornell-diffuse" => (cornell_diffuse_scene(scene_accel), cornell_camera(aspect)),
                "cornell-mesh" => (cornell_mesh_scene(scene_accel), cornell_mesh_camera(aspect)),
                "materials" => (materials_scene(scene_accel), materials_camera(aspect)),
                "many-lights" => (many_lights_scene(scene_accel), many_lights_camera(aspect)),
                "diffuse-env" => (diffuse_env_scene(scene_accel), diffuse_env_camera(aspect)),
                "prism" => (prism_scene(scene_accel), prism_camera(aspect)),
                "playground" => {
                    use raytracer_rs::scene::{playground_camera, playground_scene, PLAYGROUND_HOUR};
                    let sky = Arc::new(raytracer_rs::sky::sun_sky(PLAYGROUND_HOUR));
                    (playground_scene(scene_accel).with_env(Some(sky), 1.0), playground_camera(aspect))
                }
                other => panic!(
                    "unknown scene {other} (use demo, field, cornell, cornell-diffuse, cornell-mesh, materials, many-lights, diffuse-env, prism, or playground)"
                ),
            };
            (sc, cm, None, 1.0, scene_name.to_string(), None)
        };

    let effective_env_path = env_override.map(str::to_string).or(scene_env_path);
    let env_map = effective_env_path.as_deref().map(|p| {
        let e = EnvMap::load_hdr(Path::new(p)).unwrap_or_else(|err| panic!("{err}"));
        let intensity = if env_override.is_some() {
            env_intensity_override
        } else {
            scene_env_intensity
        };
        eprintln!("loaded HDR env {} ({}x{}, intensity={})", p, e.width, e.height, intensity);
        Arc::new(e)
    });
    let final_env_intensity = if env_override.is_some() {
        env_intensity_override
    } else {
        scene_env_intensity
    };

    if no_dof {
        cam = cam.without_dof();
    }
    // Built-in scenes may bring their own sky.
    let env_map = env_map.or_else(|| scene.env.take());
    scene = scene
        .with_env(env_map, final_env_intensity)
        .with_integrator(integrator);

    let (tau, g, albedo) = *FOG_ARGS.lock().unwrap();
    let scene = if tau > 0.0 {
        scene.with_fog_optical_depth(tau, raytracer_rs::vec3::Color::new(albedo, albedo, albedo), g)
    } else {
        scene
    };
    let scene = scene.with_spectral(*SPECTRAL_ARG.lock().unwrap());
    if scene.spectral {
        eprintln!("spectral rendering: on (hero wavelength, 3 wavelengths per path)");
    }
    (scene, cam, effective_env_path, scene_label, scene_exposure)
}

fn run_view_subcommand(argv: &[String]) -> std::io::Result<()> {
    let mut width = 1280usize;
    let mut height = None;
    let mut aspect = None;
    let mut depth = 30u32;
    let mut scene_name = "demo".to_string();
    let mut scene_file: Option<String> = None;
    let mut spheres = 10_000usize;
    let mut integrator = Integrator::Mis;
    let mut env: Option<String> = None;
    let mut env_intensity = 1.0f64;
    let mut no_dof = false;
    let mut denoise = false;
    let mut temporal = true;
    let mut restir = false;
    let mut exposure_ev: Option<f32> = None;
    #[cfg(feature = "gpu")]
    let mut tonemap = TonemapMode::Aces;
    #[cfg(not(feature = "gpu"))]
    let mut _tonemap = "aces".to_string();
    let mut fixed_spp: Option<u32> = None;
    let mut max_spp = 16u32;
    let mut headless = false;
    let mut frames = 0usize;
    let mut script: Option<PathBuf> = None;
    let mut flythrough = false;
    let mut out_dir_opt: Option<String> = None;
    let mut pfm_out: Option<PathBuf> = None;
    let mut pfm_dir: Option<PathBuf> = None;
    let mut reference_spp = 0u32;

    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--no-dof" => {
                no_dof = true;
                i += 1;
                continue;
            }
            "--no-temporal" => {
                temporal = false;
                i += 1;
                continue;
            }
            "--headless" => {
                headless = true;
                i += 1;
                continue;
            }
            "--flythrough" => {
                flythrough = true;
                i += 1;
                continue;
            }
            _ => {}
        }
        let val = argv
            .get(i + 1)
            .unwrap_or_else(|| panic!("{} needs a value", argv[i]));
        match argv[i].as_str() {
            "--width" => width = val.parse().expect("width must be a number"),
            "--height" => height = Some(val.parse().expect("height must be a number")),
            "--aspect" => aspect = Some(parse_aspect(val)),
            "--depth" => depth = val.parse().expect("depth must be a number"),
            "--scene" => scene_name = val.clone(),
            "--scene-file" => scene_file = Some(val.clone()),
            "--spheres" => spheres = val.parse().expect("spheres must be a number"),
            "--integrator" => integrator = parse_integrator(val),
            "--env" => env = Some(val.clone()),
            "--env-intensity" => env_intensity = val.parse().expect("env-intensity must be a number"),
            "--denoise" => {
                denoise = match val.as_str() {
                    "atrous" | "on" | "true" | "1" => true,
                    "none" | "off" | "false" | "0" => false,
                    other => panic!("unknown denoise mode {other} (use atrous/on or none/off)"),
                };
            }
            "--temporal" => {
                temporal = match val.as_str() {
                    "on" | "true" | "1" | "svgf" => true,
                    "off" | "false" | "0" | "none" => false,
                    other => panic!("unknown temporal mode {other} (use on/off)"),
                };
            }
            "--restir" => restir = parse_on_off("--restir", val),
            "--fog" | "--fog-g" | "--fog-albedo" => set_fog_arg(argv[i].as_str(), val),
            "--spectral" => set_spectral_arg(val),
            "--exposure" => exposure_ev = Some(val.parse().expect("exposure must be a number")),
            "--tonemap" => {
                #[cfg(feature = "gpu")]
                {
                    tonemap = match val.as_str() {
                        "aces" => TonemapMode::Aces,
                        "reinhard" => TonemapMode::Reinhard,
                        "none" => TonemapMode::None,
                        other => panic!("unknown tonemap {other} (use aces, reinhard, or none)"),
                    };
                }
                #[cfg(not(feature = "gpu"))]
                {
                    _tonemap = val.clone();
                }
            }
            "--fixed-spp" | "--spp-per-frame" => {
                let s: u32 = val.parse().expect("fixed-spp must be a number");
                fixed_spp = Some(s.max(1));
            }
            "--max-spp" => {
                max_spp = val.parse::<u32>().expect("max-spp must be a number").max(1);
            }
            "--frames" => frames = val.parse().expect("frames must be a number"),
            "--gpu-traversal" => set_gpu_traversal(val),
            "--sampler" => set_sampler(val),
            "--seed" => set_seed(val),
            "--warmup" => *WARMUP_MS.lock().unwrap() = val.parse().expect("warmup is in milliseconds"),
            "--script" => script = Some(PathBuf::from(val)),
            "--out-dir" => out_dir_opt = Some(val.clone()),
            "--pfm-out" => pfm_out = Some(PathBuf::from(val)),
            "--reference-spp" => reference_spp = val.parse().expect("reference-spp must be a number"),
            "--pfm-dir" => pfm_dir = Some(PathBuf::from(val)),
            other => panic!("unknown view flag {other}"),
        }
        i += 2;
    }

    let (w, h) = resolve_dimensions(width, height, aspect);
    let aspect_ratio = w as f64 / h as f64;

    if !headless {
        #[cfg(not(feature = "viewer"))]
        {
            eprintln!(
                "error: windowed viewer is not enabled in this build. Rebuild with `--features viewer` (e.g. `cargo run --release --features viewer -- view --scene-file scenes/sponza.json`)."
            );
            std::process::exit(1);
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (
            depth, scene_name, scene_file, spheres, integrator, env, env_intensity, no_dof,
            denoise, temporal, restir, exposure_ev, fixed_spp, max_spp, frames, script, flythrough,
            out_dir_opt, pfm_out, pfm_dir, reference_spp, aspect_ratio,
        );
        eprintln!(
            "error: GPU backend is required for `view`. Rebuild with `--features viewer` (or `--features gpu` for `--headless`)."
        );
        std::process::exit(1);
    }

    #[cfg(feature = "gpu")]
    {
        let view_accel = gpu_scene_accel();
        let (scene, cam, _env_path, scene_label, scene_exposure) = load_configured_scene(
            &scene_name,
            scene_file.as_deref(),
            spheres,
            aspect_ratio,
            view_accel,
            env.as_deref(),
            env_intensity,
            no_dof,
            integrator,
        );
        finish_auto_traversal(&scene);
        let config = ViewerConfig {
            scene_name: scene_label,
            integrator,
            denoiser: denoise,
            temporal,
            restir,
            exposure_ev: exposure_ev.unwrap_or_else(|| scene_exposure.unwrap_or(0.0) as f32),
            tonemap_mode: tonemap,
            max_depth: depth,
            fixed_spp,
            max_spp_per_frame: max_spp,
        };

        if headless {
            let out_dir = match out_dir_opt.as_deref() {
                Some("none") | Some("-") => None,
                Some(p) => Some(PathBuf::from(p)),
                None => Some(PathBuf::from("viewer_frames")),
            };
            let opts = HeadlessOptions {
                frames: if frames == 0 && script.is_none() { 60 } else { frames },
                script_path: script,
                flythrough,
                out_dir,
                pfm_out,
                pfm_dir,
                reference_spp,
            };
            run_headless(&scene, &cam, w as u32, h as u32, config, &opts)
                .unwrap_or_else(|e| {
                    eprintln!("headless viewer error: {e}");
                    std::process::exit(1);
                });
            return Ok(());
        }

        #[cfg(feature = "viewer")]
        {
            run_windowed(scene, cam, w as u32, h as u32, config).unwrap_or_else(|e| {
                eprintln!("viewer error: {e}");
                std::process::exit(1);
            });
            Ok(())
        }
        #[cfg(not(feature = "viewer"))]
        unreachable!()
    }
}

fn main() -> std::io::Result<()> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.first().map(String::as_str) == Some("view") {
        return run_view_subcommand(&raw_args[1..]);
    }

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
            {
                gpu_scene_accel()
            }
        }
    };

    let t_build = Instant::now();
    let aspect = w as f64 / h as f64;
    let (scene, cam, effective_env_path, scene_label, _) = load_configured_scene(
        &args.scene,
        args.scene_file.as_deref(),
        args.spheres,
        aspect,
        scene_accel,
        args.env.as_deref(),
        args.env_intensity,
        args.no_dof,
        args.integrator,
    );

    #[cfg(feature = "gpu")]
    if matches!(args.backend, Backend::Gpu) {
        finish_auto_traversal(&scene);
    }

    if let Some(ref json_path) = args.export_scene {
        let json = scene.to_json_with_meshes(
            &cam,
            &ExportConfig {
                name: &scene_label,
                width: w,
                height: h,
                samples: args.samples,
                depth: args.depth,
                env_path: effective_env_path.as_deref(),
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
    let accel_name = match args.backend {
        Backend::Cpu => match scene.accel() {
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
        },
        Backend::Gpu => {
            #[cfg(feature = "gpu")]
            {
                match gpu::traversal_mode() {
                    gpu::TraversalMode::HardwareRt => {
                        eprintln!("{prim_summary}, hardware RT (BLAS/TLAS)");
                        "hwrt"
                    }
                    gpu::TraversalMode::Threaded => {
                        eprintln!("{prim_summary}, GPU threaded BVH2 (CPU build {:.2?})", bvh_dur);
                        "threaded"
                    }
                    gpu::TraversalMode::Flat => {
                        eprintln!("{prim_summary}, GPU flat BVH2 (CPU build {:.2?})", bvh_dur);
                        "flat"
                    }
                    gpu::TraversalMode::Stack => {
                        eprintln!("{prim_summary}, GPU stack BVH2 (CPU build {:.2?})", bvh_dur);
                        "stack"
                    }
                }
            }
            #[cfg(not(feature = "gpu"))]
            unreachable!()
        }
    };

    let denoise_cfg = DenoiseConfig {
        firefly_threshold: args.firefly_threshold,
        ..DenoiseConfig::default()
    }
    .for_spp(args.samples);

    let (pixels, total_rays, elapsed, threads_label) = match args.backend {
        Backend::Cpu => {
            if args.denoise == DenoiseMode::None && args.aov_out.is_none() {
                let t0 = Instant::now();
                let (pixels, total_rays) = if args.restir {
                    render_cpu_restir(&scene, &cam, w, h, args.samples, args.depth, args.threads)
                } else {
                    render_cpu(&scene, &cam, w, h, args.samples, args.depth, args.threads)
                };
                (pixels, total_rays, t0.elapsed(), args.threads.to_string())
            } else {
                let t0 = Instant::now();
                let (aovs, total_rays) = if args.restir {
                    render_cpu_restir_with_aovs(
                        &scene,
                        &cam,
                        w,
                        h,
                        args.samples,
                        args.depth,
                        args.threads,
                    )
                } else {
                    render_cpu_with_aovs(&scene, &cam, w, h, args.samples, args.depth, args.threads)
                };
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
                gpu.set_restir(args.restir);
                let setup_elapsed = t_setup.elapsed();
                let accel_mb = gpu.accel_memory_bytes() as f64 / (1024.0 * 1024.0);
                eprintln!(
                    "GPU adapter: {} (setup {:.2?}, accel build {:.2?}, accel mem {:.2} MiB)",
                    gpu.adapter_name(),
                    setup_elapsed,
                    std::time::Duration::from_secs_f64(gpu.accel_build_secs()),
                    accel_mb
                );

                let denoiser = (args.denoise == DenoiseMode::Atrous && !args.bench).then(|| {
                    let d = gpu::GpuDenoiser::new(gpu.device(), w as u32, h as u32);
                    let target = d.create_target(gpu.device(), gpu.accum_buffer());
                    (d, target)
                });

                // `--warmup MS`: render untimed first so GPU clocks ramp up from idle (short
                // renders are otherwise dominated by the ramp), then start over.
                let warmup = std::time::Duration::from_millis(*WARMUP_MS.lock().unwrap());
                if !warmup.is_zero() {
                    let tw = Instant::now();
                    while tw.elapsed() < warmup {
                        gpu.render_samples(1);
                    }
                    if let Some((d, target)) = &denoiser {
                        d.run(gpu.device(), gpu.queue(), target, gpu.total_samples(), &denoise_cfg, false);
                    }
                    gpu.reset_accumulation();
                }

                let t0 = Instant::now();
                gpu.render_samples(args.samples);
                let elapsed = t0.elapsed();
                // Denoise right after tracing (before any readback lets the GPU go idle).
                let denoise_elapsed = denoiser.as_ref().map_or(std::time::Duration::ZERO, |(d, target)| {
                    let td = Instant::now();
                    d.run(gpu.device(), gpu.queue(), target, gpu.total_samples(), &denoise_cfg, false);
                    td.elapsed()
                });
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
                            let (denoiser, _) = denoiser.as_ref().expect("denoiser created above");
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
