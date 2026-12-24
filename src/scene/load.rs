//! Scenes from JSON files with OBJ and glTF meshes.

use super::*;

// ---------------------------------------------------------------------------
// JSON scene file loader (`--scene-file path`)
// ---------------------------------------------------------------------------

pub struct LoadedSceneFile {
    pub scene: Scene,
    pub camera: Camera,
    pub env_path: Option<String>,
    pub env_intensity: f64,
    pub exposure_ev: Option<f64>,
}

pub struct LoadedSceneData {
    pub scene: Scene,
    pub camera: Camera,
    pub env: Option<Arc<EnvMap>>,
    pub env_path: Option<String>,
    pub env_intensity: f64,
    pub exposure_ev: Option<f64>,
}

pub(crate) fn parse_material_json(v: &JsonValue) -> Result<Material, String> {
    let mtype = v
        .get("type")
        .ok_or("material missing 'type'")?
        .as_str()?;
    match mtype {
        "lambertian" | "diffuse" => {
            let a = v
                .get("albedo")
                .ok_or("lambertian missing 'albedo'")?
                .as_vec3()?;
            Ok(Material::Lambertian {
                albedo: Color::new(a[0], a[1], a[2]),
            })
        }
        "metal" => {
            let a = v
                .get("albedo")
                .ok_or("metal missing 'albedo'")?
                .as_vec3()?;
            let roughness = v.get("roughness").map_or(Ok(0.0), |r| r.as_f64())?;
            Ok(Material::Metal {
                albedo: Color::new(a[0], a[1], a[2]),
                roughness,
            })
        }
        "dielectric" | "glass" => {
            let ior = v.get("ior").map_or(Ok(1.5), |x| x.as_f64())?;
            let roughness = v.get("roughness").map_or(Ok(0.0), |r| r.as_f64())?;
            let mut ior = ior;
            let mut dispersion = v.get("dispersion").map_or(Ok(0.0), |d| d.as_f64())?.max(0.0) as f32;
            // Real glass data: "sellmeier": {"b": [B1, B2, B3], "c": [C1, C2, C3]} (C in µm²),
            // fitted to the two-term Cauchy form the renderer uses (overrides ior/dispersion).
            if let Some(sm) = v.get("sellmeier") {
                let b = sm.get("b").ok_or("sellmeier needs \"b\"")?.as_vec3()?;
                let c = sm.get("c").ok_or("sellmeier needs \"c\"")?.as_vec3()?;
                let (n_d, b_cauchy, _err) = crate::spectral::cauchy_from_sellmeier(b, c);
                ior = n_d;
                dispersion = b_cauchy.max(0.0) as f32;
            }
            // Interior absorption σa per unit length (RGB), e.g. "absorption": [0.0, 0.4, 1.2].
            let absorption = match v.get("absorption") {
                Some(a) => {
                    let a = a.as_vec3()?;
                    [a[0].max(0.0) as f32, a[1].max(0.0) as f32, a[2].max(0.0) as f32]
                }
                None => [0.0; 3],
            };
            Ok(Material::Dielectric { ior, roughness, dispersion, absorption })
        }
        "emissive" => {
            let c = v
                .get("color")
                .ok_or("emissive missing 'color'")?
                .as_vec3()?;
            Ok(Material::Emissive {
                color: Color::new(c[0], c[1], c[2]),
            })
        }
        other => Err(format!("unknown material type {other:?}")),
    }
}

pub(super) fn resolve_asset_path(base_dir: &Path, rel: &str) -> std::path::PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() || p.exists() {
        return p.to_path_buf();
    }
    base_dir.join(p)
}

/// Normalize a path relative to `base_dir` without touching the filesystem.
pub(super) fn join_normalized(base_dir: &Path, rel: &str) -> std::path::PathBuf {
    let rel_p = Path::new(rel);
    let combined = if rel_p.is_absolute() {
        rel_p.to_path_buf()
    } else {
        base_dir.join(rel_p)
    };
    let mut out = std::path::PathBuf::new();
    for comp in combined.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push(comp);
                }
            }
            c => out.push(c),
        }
    }
    out
}

/// Load a scene description JSON file (`--scene-file path`).
pub fn load_scene_file(
    path: &Path,
    aspect: f64,
    accel: AccelMode,
) -> Result<LoadedSceneFile, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read scene file {}: {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let loaded = load_scene_from_bytes_inner(&text, base_dir, aspect, accel, false, &mut |p| {
        let resolved = if p.exists() {
            p.to_path_buf()
        } else {
            resolve_asset_path(base_dir, &p.to_string_lossy())
        };
        if resolved.exists() {
            std::fs::read(&resolved)
                .map(Some)
                .map_err(|e| format!("failed to read {}: {e}", resolved.display()))
        } else {
            Ok(None)
        }
    })?;
    let env_path = loaded
        .env_path
        .map(|rel| resolve_asset_path(base_dir, &rel).to_string_lossy().into_owned());
    Ok(LoadedSceneFile {
        scene: loaded.scene,
        camera: loaded.camera,
        env_path,
        env_intensity: loaded.env_intensity,
        exposure_ev: loaded.exposure_ev,
    })
}

/// A presentable scene for a single model (e.g. a glTF file dropped onto the web demo): the
/// mesh, a large matte ground just below it, and a camera framing its bounding box from the
/// front-right. Lighting comes from the environment the caller attaches.
pub fn showcase_scene_from_mesh(
    mesh: crate::obj::ObjMesh,
    aspect: f64,
    accel: AccelMode,
) -> Result<(Scene, Camera), String> {
    let (lo, hi) = crate::gltf::mesh_bounds(&mesh).ok_or("model contains no triangles")?;
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(1e-4);
    let vfov = 32.0f64;
    // Fit the bounding sphere vertically (and horizontally for narrow viewports).
    let half_v = (vfov.to_radians() * 0.5).tan();
    let half = half_v.min(half_v * aspect);
    let distance = radius / (half.atan().sin()) * 1.12;
    let dir = Vec3::new(0.55, 0.32, 1.0).unit();
    let camera = Camera::new(center + dir * distance, center, vfov, aspect, 0.0);

    let mut tri_geoms = Vec::with_capacity(mesh.triangles.len());
    let mut tri_attribs = Vec::with_capacity(mesh.triangles.len());
    for t in mesh.triangles {
        tri_geoms.push(TriGeom { p0: t.p0, p1: t.p1, p2: t.p2 });
        tri_attribs.push(TriAttrib {
            n0: t.n0,
            n1: t.n1,
            n2: t.n2,
            uv0: t.uv0,
            uv1: t.uv1,
            uv2: t.uv2,
            material: t.material,
            tex_id: t.tex_id.map_or(NO_TEX, |i| i as u32),
            has_alpha: t.has_alpha,
        });
    }
    // Ground: a huge sphere whose top touches the model's lowest point (radius relative to
    // the model so f32 precision stays fine for tiny and huge models alike).
    let ground_r = radius * 400.0;
    let spheres = vec![Sphere {
        center: Point::new(center.x, lo.y - ground_r, center.z),
        radius: ground_r,
        material: Material::Lambertian { albedo: Color::new(0.55, 0.55, 0.57) },
    }];
    let bumps = mesh.texture_bumps;
    // The model can be picked up and thrown if it is simple enough.
    let (prop, (tri_geoms, tri_attribs)) = match crate::props::PropMesh::from_mesh(tri_geoms, tri_attribs) {
        Ok(prop) => (Some(prop), Default::default()),
        Err(fixed) => (None, fixed),
    };
    let build = if prop.is_some() { AccelMode::None } else { accel };
    let mut scene =
        Scene::with_prims(spheres, tri_geoms, tri_attribs, mesh.textures, mesh.texture_paths, true, build)
            .with_texture_bumps(bumps);
    if let Some(prop) = prop {
        scene = scene.with_prop(prop, crate::rigid::Pose::at(Point::default())).rebuilt(accel);
    }
    Ok((scene, camera))
}

/// Load a scene from JSON text + a caller-provided asset byte loader (no filesystem access).
pub fn load_scene_from_bytes<F>(
    json_text: &str,
    base_dir: &Path,
    aspect: f64,
    accel: AccelMode,
    mut load_asset: F,
) -> Result<LoadedSceneData, String>
where
    F: FnMut(&Path) -> Result<Option<Vec<u8>>, String>,
{
    load_scene_from_bytes_inner(json_text, base_dir, aspect, accel, true, &mut load_asset)
}

pub(super) type AssetLoader<'a> = dyn FnMut(&Path) -> Result<Option<Vec<u8>>, String> + 'a;

pub(super) fn append<T>(all: &mut Vec<T>, new: Vec<T>) {
    if all.is_empty() {
        *all = new;
    } else {
        all.extend(new);
    }
}

pub(super) fn load_scene_from_bytes_inner(
    text: &str,
    base_dir: &Path,
    aspect: f64,
    accel: AccelMode,
    load_env_bytes: bool,
    load_asset: &mut AssetLoader<'_>,
) -> Result<LoadedSceneData, String> {
    let root = parse_json(text)?;

    let sky = root.get("sky").map_or(Ok(true), |v| v.as_bool())?;
    let env_intensity = root
        .get("env_intensity")
        .map_or(Ok(1.0), |v| v.as_f64())?;
    let exposure_ev = match root.get("exposure_ev") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_f64()?),
    };
    let env_path = match root.get("env") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_str()?.to_string()),
    };
    let env = if load_env_bytes {
        if let Some(ref rel) = env_path {
            let resolved = join_normalized(base_dir, rel);
            let bytes = load_asset(&resolved)?
                .ok_or_else(|| format!("missing HDR env asset {}", resolved.display()))?;
            Some(Arc::new(EnvMap::parse_hdr(&bytes)?))
        } else {
            None
        }
    } else {
        None
    };

    let cam_obj = root.get("camera").ok_or("scene file missing 'camera'")?;
    let from = cam_obj.get("from").ok_or("camera missing 'from'")?.as_vec3()?;
    let at = cam_obj.get("at").ok_or("camera missing 'at'")?.as_vec3()?;
    let vfov = match cam_obj.get("vfov").or_else(|| cam_obj.get("vfov_deg")) {
        Some(v) => v.as_f64()?,
        None => 40.0,
    };
    let aperture = cam_obj.get("aperture").map_or(Ok(0.0), |v| v.as_f64())?;
    let camera = Camera::new(
        Vec3::new(from[0], from[1], from[2]),
        Vec3::new(at[0], at[1], at[2]),
        vfov,
        aspect,
        aperture,
    );

    let mut spheres = Vec::new();
    if let Some(sp_arr) = root.get("spheres") {
        for item in sp_arr.as_array()? {
            let c = item.get("center").ok_or("sphere missing 'center'")?.as_vec3()?;
            let r = item.get("radius").ok_or("sphere missing 'radius'")?.as_f64()?;
            let mat = parse_material_json(item.get("material").ok_or("sphere missing 'material'")?)?;
            spheres.push(Sphere {
                center: Point::new(c[0], c[1], c[2]),
                radius: r,
                material: mat,
            });
        }
    }

    if let Some(sun) = root.get("sun") {
        let dir = sun.get("dir").ok_or("sun missing 'dir'")?.as_vec3()?;
        let col = sun.get("color").ok_or("sun missing 'color'")?.as_vec3()?;
        let dist = sun.get("distance").map_or(Ok(20_000.0), |v| v.as_f64())?;
        let ang_deg = sun.get("radius_deg").map_or(Ok(0.55), |v| v.as_f64())?;
        let d_unit = Vec3::new(dir[0], dir[1], dir[2]).unit();
        let radius = dist * ang_deg.to_radians().tan();
        spheres.push(Sphere {
            center: d_unit * dist,
            radius,
            material: Material::Emissive {
                color: Color::new(col[0], col[1], col[2]),
            },
        });
    }

    let mut tri_geoms = Vec::new();
    let mut tri_attribs = Vec::new();
    let mut textures: Vec<Texture> = Vec::new();
    let mut texture_paths: Vec<String> = Vec::new();
    let mut texture_bumps: Vec<Option<BumpMap>> = Vec::new();

    if let Some(mesh_arr) = root.get("meshes") {
        for item in mesh_arr.as_array()? {
            let obj_rel = item
                .get("obj")
                .or_else(|| item.get("gltf"))
                .ok_or("mesh missing 'obj' (or 'gltf')")?
                .as_str()?;
            let obj_path = join_normalized(base_dir, obj_rel);
            let lower = obj_rel.to_ascii_lowercase();
            let is_gltf = lower.ends_with(".glb") || lower.ends_with(".gltf");
            let mut mesh = if is_gltf {
                let resolved = if load_env_bytes {
                    obj_path.clone()
                } else {
                    resolve_asset_path(base_dir, obj_rel)
                };
                let bytes = load_asset(&resolved)?
                    .ok_or_else(|| format!("missing glTF asset {}", resolved.display()))?;
                let dir = resolved.parent().unwrap_or(base_dir).to_path_buf();
                crate::gltf::parse_gltf(&bytes, &dir, &mut |p| load_asset(p), &[])?
            } else if load_env_bytes {
                let obj_bytes = load_asset(&obj_path)?
                    .ok_or_else(|| format!("missing OBJ asset {}", obj_path.display()))?;
                let obj_dir = obj_path.parent().unwrap_or(base_dir);
                parse_obj_with_assets(&obj_bytes, obj_dir, |p| load_asset(p))?
            } else {
                let resolved = resolve_asset_path(base_dir, obj_rel);
                load_obj(&resolved)?
            };

            let translate = match item.get("translate") {
                Some(v) => {
                    let a = v.as_vec3()?;
                    Vec3::new(a[0], a[1], a[2])
                }
                None => Vec3::default(),
            };
            let rotate_deg = match item.get("rotate_deg") {
                Some(v) => {
                    let a = v.as_vec3()?;
                    Vec3::new(a[0], a[1], a[2])
                }
                None => Vec3::default(),
            };
            let scale = match item.get("scale") {
                Some(JsonValue::Number(s)) => Vec3::new(*s, *s, *s),
                Some(v) => {
                    let a = v.as_vec3()?;
                    Vec3::new(a[0], a[1], a[2])
                }
                None => Vec3::new(1.0, 1.0, 1.0),
            };
            if translate != Vec3::default()
                || rotate_deg != Vec3::default()
                || scale != Vec3::new(1.0, 1.0, 1.0)
            {
                transform_triangles(&mut mesh.triangles, translate, rotate_deg, scale);
            }

            let mat_override = match item.get("material") {
                Some(m) => Some(parse_material_json(m)?),
                None => None,
            };

            let mut skip_mats = std::collections::HashSet::new();
            if let Some(arr) = item.get("skip_materials") {
                for s in arr.as_array()? {
                    skip_mats.insert(s.as_str()?.to_string());
                }
            }
            let mut per_mat_overrides: std::collections::HashMap<String, Material> =
                std::collections::HashMap::new();
            if let Some(obj) = item.get("material_overrides") {
                for (k, v) in obj.as_object()? {
                    per_mat_overrides.insert(k.clone(), parse_material_json(v)?);
                }
            }

            let tex_offset = if mat_override.is_none() {
                let off = textures.len();
                let n_tex = mesh.textures.len();
                textures.extend(mesh.textures);
                texture_paths.extend(mesh.texture_paths);
                // Keep the bump table aligned with `textures`, shifting bump texture ids.
                texture_bumps.resize(off, None);
                if mesh.texture_bumps.is_empty() {
                    texture_bumps.resize(off + n_tex, None);
                } else {
                    texture_bumps.extend(
                        mesh.texture_bumps
                            .into_iter()
                            .map(|b| b.map(|bm| BumpMap { tex: bm.tex + off, ..bm })),
                    );
                }
                off
            } else {
                0
            };

            let mat_names = mesh.material_names;
            let mat_name = |t: &ObjTriangle| t.mat_id.and_then(|id| mat_names.get(id)).map(String::as_str);
            let mut tris = mesh.triangles;
            if !skip_mats.is_empty() {
                tris.retain(|t| !mat_name(t).is_some_and(|n| skip_mats.contains(n)));
            }
            // The first mesh (usually the only one) needs no copying together.
            append(&mut tri_geoms, parallel::collect(tris.len(), |i| {
                let ObjTriangle { p0, p1, p2, .. } = tris[i];
                TriGeom { p0, p1, p2 }
            }));
            append(&mut tri_attribs, parallel::collect(tris.len(), |i| {
                let t = &tris[i];
                let replaced = mat_override.or_else(|| mat_name(t).and_then(|n| per_mat_overrides.get(n).copied()));
                let (material, tex_id, has_alpha) = match replaced {
                    Some(m) => (m, NO_TEX, false),
                    None => (t.material, t.tex_id.map_or(NO_TEX, |id| (id + tex_offset) as u32), t.has_alpha),
                };
                TriAttrib {
                    n0: t.n0,
                    n1: t.n1,
                    n2: t.n2,
                    uv0: t.uv0,
                    uv1: t.uv1,
                    uv2: t.uv2,
                    material,
                    tex_id,
                    has_alpha,
                }
            }));
        }
    }

    let has_bumps = texture_bumps.iter().any(Option::is_some);
    texture_bumps.resize(textures.len(), None);
    let mut scene = Scene::with_prims(
        spheres,
        tri_geoms,
        tri_attribs,
        textures,
        texture_paths,
        sky,
        accel,
    );
    if has_bumps {
        scene = scene.with_texture_bumps(texture_bumps);
    }
    if env.is_some() {
        scene = scene.with_env(env.clone(), env_intensity);
    }
    Ok(LoadedSceneData {
        scene,
        camera,
        env,
        env_path,
        env_intensity,
        exposure_ev,
    })
}
