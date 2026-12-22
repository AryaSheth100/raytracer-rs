use raytracer_rs::hdr::EnvMap;
use raytracer_rs::rtscene::load_rtscene_from_bytes;
use raytracer_rs::scene::{
    cornell_camera, cornell_mesh_camera, cornell_mesh_scene, cornell_scene, demo_camera,
    demo_scene, load_scene_from_bytes, many_lights_camera, many_lights_scene, materials_camera,
    materials_scene, playground_camera, playground_scene, prism_camera, prism_scene, AccelMode, Camera, Integrator, Scene,
};
use std::path::Path;
use std::sync::Arc;

const BUNNY_SCENE_JSON: &str = r#"{
  "sky": false,
  "env": "assets/venice_sunset_1k.hdr",
  "env_intensity": 1.1,
  "camera": {
    "from": [-0.35, 1.35, 3.1],
    "at": [-0.15, 0.78, 0.05],
    "vfov": 36.0,
    "aperture": 0.0
  },
  "spheres": [
    {
      "center": [0.0, -999.979, 0.0],
      "radius": 1000.0,
      "material": { "type": "lambertian", "albedo": [0.35, 0.35, 0.38] }
    }
  ],
  "meshes": [
    {
      "obj": "assets/bunny.rtmesh",
      "material": { "type": "dielectric", "ior": 1.5, "roughness": 0.02 }
    }
  ]
}"#;

pub struct BuiltWebScene {
    pub scene: Scene,
    pub camera: Camera,
    pub label: String,
    pub default_exposure_ev: f32,
}

pub fn parse_integrator(name: &str) -> Result<Integrator, String> {
    match name {
        "naive" => Ok(Integrator::Naive),
        "nee" => Ok(Integrator::Nee),
        "mis" => Ok(Integrator::Mis),
        other => Err(format!("unknown integrator: {other}")),
    }
}

pub fn integrator_name(integrator: Integrator) -> &'static str {
    match integrator {
        Integrator::Naive => "naive",
        Integrator::Nee => "nee",
        Integrator::Mis => "mis",
    }
}

fn apply_env_override(
    mut scene: Scene,
    env_override: Option<&str>,
    hdr_bytes: Option<&[u8]>,
) -> Result<Scene, String> {
    match env_override {
        None | Some("") | Some("default") => Ok(scene),
        Some("sky") => {
            scene.sky = true;
            Ok(scene.with_env(None, 1.0))
        }
        Some("hdr") => {
            let bytes = hdr_bytes.ok_or("HDR environment override requires .hdr bytes")?;
            let env = Arc::new(EnvMap::parse_hdr(bytes)?);
            let intensity = if scene.env_intensity > 0.0 {
                scene.env_intensity
            } else {
                1.0
            };
            Ok(scene.with_env(Some(env), intensity))
        }
        Some(other) => Err(format!("unknown environment override: {other}")),
    }
}

pub fn build_scene(
    scene_id: &str,
    aspect: f64,
    accel: AccelMode,
    hdr_bytes: Option<&[u8]>,
    bunny_bytes: Option<&[u8]>,
    rtscene_bytes: Option<&[u8]>,
    env_override: Option<&str>,
) -> Result<BuiltWebScene, String> {
    if let Some(bundle) = rtscene_bytes {
        // A model the user dropped onto the page: glTF + browser-decoded images (RTGL).
        if raytracer_rs::gltf::is_rtgl(bundle) {
            let (gltf, images) = raytracer_rs::gltf::unpack_rtgl(bundle)?;
            let mesh = raytracer_rs::gltf::parse_gltf(
                &gltf,
                std::path::Path::new("."),
                &mut |_| Ok(None),
                &images,
            )?;
            let (mut scene, camera) =
                raytracer_rs::scene::showcase_scene_from_mesh(mesh, aspect, accel)?;
            if env_override != Some("sky") {
                if let Some(bytes) = hdr_bytes {
                    let env = Arc::new(EnvMap::parse_hdr(bytes)?);
                    scene = scene.with_env(Some(env), 1.0);
                }
            }
            return Ok(BuiltWebScene {
                scene,
                camera,
                label: "custom model".to_string(),
                default_exposure_ev: 0.0,
            });
        }
        let pass_hdr = match env_override {
            Some("sky") => None,
            _ => hdr_bytes,
        };
        let loaded = load_rtscene_from_bytes(bundle, aspect, accel, pass_hdr)?;
        let scene = apply_env_override(loaded.scene, env_override, hdr_bytes)?.with_spectral(None);
        return Ok(BuiltWebScene {
            scene,
            camera: loaded.camera,
            label: scene_id.to_string(),
            default_exposure_ev: loaded.exposure_ev as f32,
        });
    }

    let (scene, camera, label, default_exposure_ev) = match scene_id {
        "demo" => (demo_scene(2026, accel), demo_camera(aspect), "demo".into(), 0.0),
        "cornell" => (cornell_scene(accel), cornell_camera(aspect), "cornell".into(), 0.0),
        "cornell-mesh" => (
            cornell_mesh_scene(accel),
            cornell_mesh_camera(aspect),
            "cornell-mesh".into(),
            0.0,
        ),
        "playground" => {
            let sky = Arc::new(raytracer_rs::sky::sun_sky(raytracer_rs::scene::PLAYGROUND_HOUR));
            let scene = playground_scene(accel).with_env(Some(sky), 1.0);
            (scene, playground_camera(aspect), "playground".into(), 0.0)
        }
        "prism" => (prism_scene(accel), prism_camera(aspect), "prism".into(), 0.0),
        "many-lights" => (
            many_lights_scene(accel),
            many_lights_camera(aspect),
            "many-lights".into(),
            0.0,
        ),
        "materials" => {
            let sc = if matches!(env_override, Some("sky")) {
                materials_scene(accel)
            } else {
                let bytes = hdr_bytes.ok_or("materials scene requires HDR bytes")?;
                let env = Arc::new(EnvMap::parse_hdr(bytes)?);
                materials_scene(accel).with_env(Some(env), 1.0)
            };
            (sc, materials_camera(aspect), "materials".into(), 0.0)
        }
        "bunny" => {
            let bunny = bunny_bytes.ok_or("bunny scene requires bunny.rtmesh bytes")?;
            let dummy_hdr = hdr_bytes;
            if matches!(env_override, Some("sky")) {
                let json_sky = BUNNY_SCENE_JSON
                    .replace(r#""sky": false,"#, r#""sky": true,"#)
                    .replace(r#""env": "assets/venice_sunset_1k.hdr","#, r#""env": null,"#);
                let loaded =
                    load_scene_from_bytes(&json_sky, Path::new("."), aspect, accel, |path| {
                        let s = path.to_string_lossy();
                        if s.ends_with("bunny.rtmesh") {
                            Ok(Some(bunny.to_vec()))
                        } else {
                            Ok(None)
                        }
                    })?;
                (loaded.scene, loaded.camera, "bunny".into(), 0.0)
            } else {
                let hdr = dummy_hdr.ok_or("bunny scene requires HDR bytes")?;
                let loaded = load_scene_from_bytes(
                    BUNNY_SCENE_JSON,
                    Path::new("."),
                    aspect,
                    accel,
                    |path| {
                        let s = path.to_string_lossy();
                        if s.ends_with("venice_sunset_1k.hdr") {
                            Ok(Some(hdr.to_vec()))
                        } else if s.ends_with("bunny.rtmesh") {
                            Ok(Some(bunny.to_vec()))
                        } else {
                            Ok(None)
                        }
                    },
                )?;
                (loaded.scene, loaded.camera, "bunny".into(), 0.0)
            }
        }
        other => return Err(format!("unknown web scene (missing .rtscene bundle): {other}")),
    };

    // Spectral transport turns on automatically for scenes with dispersive glass.
    let scene = apply_env_override(scene, env_override, hdr_bytes)?.with_spectral(None);
    Ok(BuiltWebScene {
        scene,
        camera,
        label,
        default_exposure_ev,
    })
}
