use raytracer_rs::hdr::EnvMap;
use raytracer_rs::scene::{
    cornell_camera, cornell_mesh_camera, cornell_mesh_scene, cornell_scene, demo_camera,
    demo_scene, load_scene_from_bytes, materials_camera, materials_scene, AccelMode, Camera,
    Integrator, Scene,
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

pub fn build_scene(
    scene_id: &str,
    aspect: f64,
    accel: AccelMode,
    hdr_bytes: Option<&[u8]>,
    bunny_bytes: Option<&[u8]>,
) -> Result<(Scene, Camera, String), String> {
    match scene_id {
        "demo" => Ok((demo_scene(2026, accel), demo_camera(aspect), "demo".into())),
        "cornell" => Ok((cornell_scene(accel), cornell_camera(aspect), "cornell".into())),
        "cornell-mesh" => Ok((
            cornell_mesh_scene(accel),
            cornell_mesh_camera(aspect),
            "cornell-mesh".into(),
        )),
        "materials" => {
            let bytes = hdr_bytes.ok_or("materials scene requires venice_sunset_1k.hdr bytes")?;
            let env = Arc::new(EnvMap::parse_hdr(bytes)?);
            let scene = materials_scene(accel).with_env(Some(env), 1.0);
            Ok((scene, materials_camera(aspect), "materials".into()))
        }
        "bunny" => {
            let hdr = hdr_bytes.ok_or("bunny scene requires venice_sunset_1k.hdr bytes")?;
            let bunny = bunny_bytes.ok_or("bunny scene requires bunny.rtmesh bytes")?;
            let loaded =
                load_scene_from_bytes(BUNNY_SCENE_JSON, Path::new("."), aspect, accel, |path| {
                    let s = path.to_string_lossy();
                    if s.ends_with("venice_sunset_1k.hdr") {
                        Ok(Some(hdr.to_vec()))
                    } else if s.ends_with("bunny.rtmesh") {
                        Ok(Some(bunny.to_vec()))
                    } else {
                        Ok(None)
                    }
                })?;
            Ok((loaded.scene, loaded.camera, "bunny".into()))
        }
        other => Err(format!("unknown web scene: {other}")),
    }
}
