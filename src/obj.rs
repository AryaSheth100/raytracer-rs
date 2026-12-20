//! Zero-dependency Wavefront `.obj` and `.mtl` parser.

use crate::bsdf::Material;
use crate::image::{BumpKind, BumpMap, Texture};
use crate::vec3::{Color, Point, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct ObjTriangle {
    pub p0: Point,
    pub p1: Point,
    pub p2: Point,
    pub n0: Vec3,
    pub n1: Vec3,
    pub n2: Vec3,
    pub uv0: [f64; 2],
    pub uv1: [f64; 2],
    pub uv2: [f64; 2],
    pub material: Material,
    /// Index into `ObjMesh::material_names` for the `usemtl` name, if any.
    pub mat_id: Option<usize>,
    /// Index into `ObjMesh::textures`, if `map_Kd` or `map_d` is bound.
    pub tex_id: Option<usize>,
    /// Whether this triangle uses an opacity cutout mask (`map_d` or alpha texture).
    pub has_alpha: bool,
}

pub struct ObjMesh {
    pub triangles: Vec<ObjTriangle>,
    pub textures: Vec<Texture>,
    pub texture_paths: Vec<String>,
    pub material_names: Vec<String>,
    /// Optional bump/normal map per entry of `textures` (empty = none anywhere).
    pub texture_bumps: Vec<Option<BumpMap>>,
}

#[derive(Clone, Debug)]
struct MtlEntry {
    kd: Color,
    ks: Color,
    ke: Color,
    tf: Color,
    ns: f64,
    ni: f64,
    d: f64,
    illum: u32,
    map_kd: Option<String>,
    map_d: Option<String>,
    /// `map_bump` / `bump` (height map) or `norm` (tangent-space normal map) + strength.
    bump: Option<(String, BumpKind, f64)>,
}

impl Default for MtlEntry {
    fn default() -> Self {
        Self {
            kd: Color::new(0.7, 0.7, 0.7),
            ks: Color::default(),
            ke: Color::default(),
            tf: Color::new(1.0, 1.0, 1.0),
            ns: 10.0,
            ni: 1.5,
            d: 1.0,
            illum: 2,
            map_kd: None,
            map_d: None,
            bump: None,
        }
    }
}

/// Convert Phong shininess `Ns` to GGX `roughness` (where `alpha = roughness^2`).
/// Uses `alpha = sqrt(2 / (Ns + 2))` -> `roughness = (2 / (Ns + 2))^(1/4)`.
pub fn ns_to_roughness(ns: f64) -> f64 {
    let alpha = (2.0 / (ns.max(0.0) + 2.0)).sqrt();
    alpha.sqrt().clamp(0.0, 1.0)
}

#[inline]
fn luma(c: Color) -> f64 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

fn mtl_to_material(m: &MtlEntry) -> (Material, Option<String>, Option<String>) {
    if m.ke.x > 0.0 || m.ke.y > 0.0 || m.ke.z > 0.0 {
        return (Material::Emissive { color: m.ke }, None, None);
    }
    // Blender's OBJ exporter often writes `illum 4` with `Ni 1.0, Tf 1 1 1, d 1.0` on
    // opaque surfaces. Treat `illum 4/6/7/9` as dielectric only when actual transmission
    // or refraction is present (`d < 0.99`, `Ni > 1.001`, or dark `Kd` with `Tf < 1`).
    let tf_transmissive = (m.tf.x < 0.99 || m.tf.y < 0.99 || m.tf.z < 0.99)
        && luma(m.kd) < 0.05
        && m.map_kd.is_none();
    let is_dielectric = m.d < 0.99
        || (matches!(m.illum, 4 | 6 | 7 | 9) && (m.ni > 1.001 || tf_transmissive));
    if is_dielectric {
        let ior = if m.ni > 1.001 || (m.ni > 0.0 && !tf_transmissive) {
            m.ni
        } else {
            1.5
        };
        let roughness = if matches!(m.illum, 4 | 6) {
            0.0
        } else {
            ns_to_roughness(m.ns)
        };
        return (Material::Dielectric { ior, roughness, dispersion: 0.0, absorption: [0.0; 3] }, None, None);
    }
    let ks_max = m.ks.x.max(m.ks.y).max(m.ks.z);
    if m.map_kd.is_none()
        && (matches!(m.illum, 3 | 5)
            || (ks_max >= 0.4 && luma(m.kd) < 0.25 && ks_max > luma(m.kd) * 2.0))
    {
        let albedo = if luma(m.ks) > 0.0 { m.ks } else { m.kd };
        return (
            Material::Metal {
                albedo,
                roughness: ns_to_roughness(m.ns),
            },
            m.map_kd.clone(),
            m.map_d.clone(),
        );
    }
    let kd = if m.map_kd.is_some() && m.kd.x == 0.0 && m.kd.y == 0.0 && m.kd.z == 0.0 {
        Color::new(1.0, 1.0, 1.0)
    } else {
        m.kd
    };
    (
        Material::Lambertian { albedo: kd },
        m.map_kd.clone(),
        m.map_d.clone(),
    )
}

fn parse_rgb_tokens<'a>(it: &mut impl Iterator<Item = &'a str>) -> Result<Color, String> {
    let r: f64 = it
        .next()
        .ok_or("missing color R")?
        .parse()
        .map_err(|e| format!("invalid color R: {e}"))?;
    let g: f64 = match it.next() {
        Some(s) => s.parse().map_err(|e| format!("invalid color G: {e}"))?,
        None => r,
    };
    let b: f64 = match it.next() {
        Some(s) => s.parse().map_err(|e| format!("invalid color B: {e}"))?,
        None => g,
    };
    Ok(Color::new(r, g, b))
}

fn parse_map_filename(rest: &str) -> Option<String> {
    let tokens: Vec<&str> = rest.split_ascii_whitespace().collect();
    let mut i = 0usize;
    while i < tokens.len() {
        let t = tokens[i];
        if t.starts_with('-') {
            let skip = match t {
                "-o" | "-s" | "-t" => 3,
                "-mm" => 2,
                "-bm" | "-boost" | "-clamp" | "-blendu" | "-blendv" | "-imfchan" | "-texres" => 1,
                _ => 0,
            };
            i += 1 + skip;
            continue;
        }
        let joined = tokens[i..].join(" ").replace('\\', "/");
        return Some(joined);
    }
    None
}

#[derive(Clone, Debug)]
struct ParsedMtl {
    material: Material,
    map_kd: Option<PathBuf>,
    map_d: Option<PathBuf>,
    bump: Option<(PathBuf, BumpKind, f64)>,
}

fn parse_mtl_str(
    text: &str,
    mtl_dir: &Path,
    materials: &mut HashMap<String, ParsedMtl>,
) -> Result<(), String> {
    let mut cur_name: Option<String> = None;
    let mut cur = MtlEntry::default();

    let flush = |name: Option<String>,
                 entry: &MtlEntry,
                 materials: &mut HashMap<String, ParsedMtl>| {
        if let Some(n) = name {
            let (material, kd_rel, d_rel) = mtl_to_material(entry);
            materials.insert(
                n,
                ParsedMtl {
                    material,
                    map_kd: kd_rel.map(|r| mtl_dir.join(r)),
                    map_d: d_rel.map(|r| mtl_dir.join(r)),
                    // Bump maps only apply to non-emissive, non-dielectric surfaces.
                    bump: if matches!(material, Material::Lambertian { .. } | Material::Metal { .. }) {
                        entry.bump.as_ref().map(|(r, k, s)| (mtl_dir.join(r), *k, *s))
                    } else {
                        None
                    },
                },
            );
        }
    };

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_ascii_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };
        match cmd {
            "newmtl" => {
                flush(cur_name.take(), &cur, materials);
                cur_name = parts.next().map(|s| s.to_string());
                cur = MtlEntry::default();
            }
            "Kd" => cur.kd = parse_rgb_tokens(&mut parts)?,
            "Ks" => cur.ks = parse_rgb_tokens(&mut parts)?,
            "Ke" => cur.ke = parse_rgb_tokens(&mut parts)?,
            "Tf" => cur.tf = parse_rgb_tokens(&mut parts)?,
            "Ns" => {
                if let Some(v) = parts.next() {
                    cur.ns = v.parse().map_err(|e| format!("invalid Ns: {e}"))?;
                }
            }
            "Ni" => {
                if let Some(v) = parts.next() {
                    cur.ni = v.parse().map_err(|e| format!("invalid Ni: {e}"))?;
                }
            }
            "d" => {
                if let Some(v) = parts.next() {
                    cur.d = v.parse().map_err(|e| format!("invalid d: {e}"))?;
                }
            }
            "Tr" => {
                if let Some(v) = parts.next() {
                    let tr: f64 = v.parse().map_err(|e| format!("invalid Tr: {e}"))?;
                    cur.d = (1.0 - tr).clamp(0.0, 1.0);
                }
            }
            "illum" => {
                if let Some(v) = parts.next() {
                    cur.illum = v.parse().map_err(|e| format!("invalid illum: {e}"))?;
                }
            }
            "map_Kd" => {
                let rest = line["map_Kd".len()..].trim();
                cur.map_kd = parse_map_filename(rest);
            }
            "map_d" => {
                let rest = line["map_d".len()..].trim();
                cur.map_d = parse_map_filename(rest);
            }
            "map_bump" | "bump" | "map_Bump" | "norm" => {
                let rest = line[cmd.len()..].trim();
                let kind = if cmd == "norm" { BumpKind::Normal } else { BumpKind::Height };
                // `-bm <mult>` scales the bump; default 1.
                let toks: Vec<&str> = rest.split_ascii_whitespace().collect();
                let strength = toks
                    .iter()
                    .position(|t| *t == "-bm")
                    .and_then(|i| toks.get(i + 1))
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(1.0);
                cur.bump = parse_map_filename(rest).map(|f| (f, kind, strength));
            }
            _ => {}
        }
    }
    flush(cur_name, &cur, materials);
    Ok(())
}

#[inline]
fn resolve_obj_index(idx: i64, len: usize) -> Result<usize, String> {
    let i = if idx > 0 {
        idx - 1
    } else if idx < 0 {
        len as i64 + idx
    } else {
        return Err("OBJ indices are 1-based; 0 is invalid".into());
    };
    if i < 0 || (i as usize) >= len {
        return Err(format!("OBJ index {idx} out of bounds (len={len})"));
    }
    Ok(i as usize)
}

#[derive(Clone, Copy)]
struct FaceVert {
    v: usize,
    vt: Option<usize>,
    vn: Option<usize>,
}

fn parse_face_vert(
    tok: &str,
    nv: usize,
    nvt: usize,
    nvn: usize,
) -> Result<FaceVert, String> {
    let mut parts = tok.split('/');
    let v_str = parts.next().ok_or("empty face vertex")?;
    let v_raw: i64 = v_str
        .parse()
        .map_err(|e| format!("invalid vertex index {v_str:?}: {e}"))?;
    let v = resolve_obj_index(v_raw, nv)?;

    let vt = match parts.next() {
        Some(s) if !s.is_empty() => {
            let raw: i64 = s
                .parse()
                .map_err(|e| format!("invalid vt index {s:?}: {e}"))?;
            Some(resolve_obj_index(raw, nvt)?)
        }
        _ => None,
    };

    let vn = match parts.next() {
        Some(s) if !s.is_empty() => {
            let raw: i64 = s
                .parse()
                .map_err(|e| format!("invalid vn index {s:?}: {e}"))?;
            Some(resolve_obj_index(raw, nvn)?)
        }
        _ => None,
    };

    Ok(FaceVert { v, vt, vn })
}

/// Load a Wavefront `.obj` file (and its referenced `.mtl` libraries / `map_Kd` textures).
pub fn load_obj(path: &Path) -> Result<ObjMesh, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read OBJ {}: {e}", path.display()))?;
    let obj_dir = path.parent().unwrap_or_else(|| Path::new("."));
    parse_obj_with_assets(&bytes, obj_dir, |p| {
        if p.exists() {
            std::fs::read(p)
                .map(Some)
                .map_err(|e| format!("failed to read {}: {e}", p.display()))
        } else {
            Ok(None)
        }
    })
}

/// Parse Wavefront OBJ from bytes, optionally loading `.mtl` and `map_Kd` files relative to `base_dir`.
#[allow(dead_code)]
pub fn parse_obj_str(text: &str, base_dir: &Path) -> Result<ObjMesh, String> {
    parse_obj_with_assets(text.as_bytes(), base_dir, |p| {
        if p.exists() {
            std::fs::read(p)
                .map(Some)
                .map_err(|e| format!("failed to read {}: {e}", p.display()))
        } else {
            Ok(None)
        }
    })
}

/// Parse Wavefront OBJ from bytes using a caller-provided asset loader (no direct filesystem access).
pub fn parse_obj_with_assets<F>(
    bytes: &[u8],
    base_dir: &Path,
    mut load_asset: F,
) -> Result<ObjMesh, String>
where
    F: FnMut(&Path) -> Result<Option<Vec<u8>>, String>,
{
    parse_obj_bytes(bytes, base_dir, &mut load_asset)
}

type AssetLoader<'a> = dyn FnMut(&Path) -> Result<Option<Vec<u8>>, String> + 'a;

fn parse_rtmesh_bytes(bytes: &[u8]) -> Result<ObjMesh, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RTM1" {
        return Err("invalid RTM1 header".into());
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let read_f32 = |off: usize| -> f32 {
        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };

    let num_verts = read_u32(4) as usize;
    let num_tris = read_u32(8) as usize;
    let verts_bytes = num_verts
        .checked_mul(24)
        .ok_or("RTM1 vertex count overflow")?;
    let tris_bytes = num_tris
        .checked_mul(12)
        .ok_or("RTM1 triangle count overflow")?;
    let expected = 12usize
        .checked_add(verts_bytes)
        .and_then(|n| n.checked_add(tris_bytes))
        .ok_or("RTM1 byte size overflow")?;
    if bytes.len() != expected {
        return Err(format!(
            "RTM1 length mismatch: expected {expected} bytes, got {}",
            bytes.len()
        ));
    }

    let mut positions = Vec::with_capacity(num_verts);
    let mut normals = Vec::with_capacity(num_verts);
    let mut off = 12usize;
    for _ in 0..num_verts {
        let px = read_f32(off) as f64;
        let py = read_f32(off + 4) as f64;
        let pz = read_f32(off + 8) as f64;
        let nx = read_f32(off + 12) as f64;
        let ny = read_f32(off + 16) as f64;
        let nz = read_f32(off + 20) as f64;
        let n = Vec3::new(nx, ny, nz);
        let len_sq = n.dot(n);
        positions.push(Point::new(px, py, pz));
        normals.push(if len_sq > 1e-24 {
            n / len_sq.sqrt()
        } else {
            Vec3::default()
        });
        off += 24;
    }

    let default_mat = Material::Lambertian {
        albedo: Color::new(0.7, 0.7, 0.7),
    };
    let mut triangles = Vec::with_capacity(num_tris);
    for _ in 0..num_tris {
        let i0 = read_u32(off) as usize;
        let i1 = read_u32(off + 4) as usize;
        let i2 = read_u32(off + 8) as usize;
        off += 12;
        if i0 >= num_verts || i1 >= num_verts || i2 >= num_verts {
            return Err(format!(
                "RTM1 triangle index out of bounds ({i0}, {i1}, {i2} >= {num_verts})"
            ));
        }
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let cross = (p1 - p0).cross(p2 - p0);
        if cross.dot(cross) <= 1e-30 {
            continue;
        }
        triangles.push(ObjTriangle {
            p0,
            p1,
            p2,
            n0: normals[i0],
            n1: normals[i1],
            n2: normals[i2],
            uv0: [0.0, 0.0],
            uv1: [0.0, 0.0],
            uv2: [0.0, 0.0],
            material: default_mat,
            mat_id: None,
            tex_id: None,
            has_alpha: false,
        });
    }

    Ok(ObjMesh {
        triangles,
        textures: Vec::new(),
        texture_paths: Vec::new(),
        material_names: Vec::new(),
        texture_bumps: Vec::new(),
    })
}

fn parse_obj_bytes(
    bytes: &[u8],
    base_dir: &Path,
    load_asset: &mut AssetLoader<'_>,
) -> Result<ObjMesh, String> {
    if bytes.starts_with(b"RTM1") {
        return parse_rtmesh_bytes(bytes);
    }
    let mut positions: Vec<Point> = Vec::new();
    let mut texcoords: Vec<[f64; 2]> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<ObjTriangle> = Vec::new();

    let mut materials: HashMap<String, ParsedMtl> = HashMap::new();
    let mut material_names: Vec<String> = Vec::new();
    let mut mat_name_ids: HashMap<String, usize> = HashMap::new();
    let mut textures: Vec<Texture> = Vec::new();
    let mut texture_paths: Vec<String> = Vec::new();
    let mut texture_bumps: Vec<Option<BumpMap>> = Vec::new();
    type TexKey = (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>);
    let mut tex_cache: HashMap<TexKey, (usize, bool)> = HashMap::new();
    let mut bump_cache: HashMap<PathBuf, usize> = HashMap::new();

    let default_mat = Material::Lambertian {
        albedo: Color::new(0.7, 0.7, 0.7),
    };
    let mut active_mat = default_mat;
    let mut active_mat_id: Option<usize> = None;
    let mut active_tex: Option<usize> = None;
    let mut active_has_alpha = false;
    let mut face_buf: Vec<FaceVert> = Vec::with_capacity(8);

    for raw_line in bytes.split(|&b| b == b'\n') {
        let line_str = match std::str::from_utf8(raw_line) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let line = line_str.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_ascii_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };
        match cmd {
            "v" => {
                let x: f64 = parts
                    .next()
                    .ok_or("missing v x")?
                    .parse()
                    .map_err(|e| format!("invalid v x: {e}"))?;
                let y: f64 = parts
                    .next()
                    .ok_or("missing v y")?
                    .parse()
                    .map_err(|e| format!("invalid v y: {e}"))?;
                let z: f64 = parts
                    .next()
                    .ok_or("missing v z")?
                    .parse()
                    .map_err(|e| format!("invalid v z: {e}"))?;
                positions.push(Point::new(x, y, z));
            }
            "vt" => {
                let u: f64 = parts
                    .next()
                    .ok_or("missing vt u")?
                    .parse()
                    .map_err(|e| format!("invalid vt u: {e}"))?;
                let v: f64 = match parts.next() {
                    Some(s) => s.parse().map_err(|e| format!("invalid vt v: {e}"))?,
                    None => 0.0,
                };
                texcoords.push([u, v]);
            }
            "vn" => {
                let x: f64 = parts
                    .next()
                    .ok_or("missing vn x")?
                    .parse()
                    .map_err(|e| format!("invalid vn x: {e}"))?;
                let y: f64 = parts
                    .next()
                    .ok_or("missing vn y")?
                    .parse()
                    .map_err(|e| format!("invalid vn y: {e}"))?;
                let z: f64 = parts
                    .next()
                    .ok_or("missing vn z")?
                    .parse()
                    .map_err(|e| format!("invalid vn z: {e}"))?;
                let n = Vec3::new(x, y, z);
                let len_sq = n.dot(n);
                normals.push(if len_sq > 1e-24 { n / len_sq.sqrt() } else { Vec3::default() });
            }
            "f" => {
                face_buf.clear();
                for tok in parts {
                    face_buf.push(parse_face_vert(
                        tok,
                        positions.len(),
                        texcoords.len(),
                        normals.len(),
                    )?);
                }
                if face_buf.len() < 3 {
                    continue;
                }
                let v0 = face_buf[0];
                for i in 1..(face_buf.len() - 1) {
                    let v1 = face_buf[i];
                    let v2 = face_buf[i + 1];
                    let p0 = positions[v0.v];
                    let p1 = positions[v1.v];
                    let p2 = positions[v2.v];
                    // Skip degenerate zero-area triangles
                    if (p1 - p0).cross(p2 - p0).dot((p1 - p0).cross(p2 - p0)) <= 1e-30 {
                        continue;
                    }
                    let n0 = v0.vn.map_or(Vec3::default(), |k| normals[k]);
                    let n1 = v1.vn.map_or(Vec3::default(), |k| normals[k]);
                    let n2 = v2.vn.map_or(Vec3::default(), |k| normals[k]);
                    let uv0 = v0.vt.map_or([0.0, 0.0], |k| texcoords[k]);
                    let uv1 = v1.vt.map_or([0.0, 0.0], |k| texcoords[k]);
                    let uv2 = v2.vt.map_or([0.0, 0.0], |k| texcoords[k]);
                    triangles.push(ObjTriangle {
                        p0,
                        p1,
                        p2,
                        n0,
                        n1,
                        n2,
                        uv0,
                        uv1,
                        uv2,
                        material: active_mat,
                        mat_id: active_mat_id,
                        tex_id: active_tex,
                        has_alpha: active_has_alpha,
                    });
                }
            }
            "mtllib" => {
                let rel = line["mtllib".len()..].trim().replace('\\', "/");
                let mtl_path = base_dir.join(rel);
                if let Some(mtl_bytes) = load_asset(&mtl_path)? {
                    let mtl_text = String::from_utf8(mtl_bytes)
                        .map_err(|e| format!("invalid UTF-8 in MTL {}: {e}", mtl_path.display()))?;
                    let mtl_dir = mtl_path.parent().unwrap_or(base_dir);
                    parse_mtl_str(&mtl_text, mtl_dir, &mut materials)?;
                }
            }
            "usemtl" => {
                let name = line["usemtl".len()..].trim();
                let mid = if let Some(&id) = mat_name_ids.get(name) {
                    id
                } else {
                    let id = material_names.len();
                    material_names.push(name.to_string());
                    mat_name_ids.insert(name.to_string(), id);
                    id
                };
                active_mat_id = Some(mid);
                if let Some(pm) = materials.get(name) {
                    active_mat = pm.material;
                    let kd_bytes = match pm.map_kd.as_ref() {
                        Some(p) => load_asset(p)?.map(|b| (p.clone(), b)),
                        None => None,
                    };
                    let d_bytes = match pm.map_d.as_ref() {
                        Some(p) => load_asset(p)?.map(|b| (p.clone(), b)),
                        None => None,
                    };
                    let bump = match pm.bump.as_ref() {
                        Some((p, kind, strength)) => {
                            load_asset(p)?.map(|b| (p.clone(), b, *kind, *strength))
                        }
                        None => None,
                    };
                    if kd_bytes.is_none() && d_bytes.is_none() && bump.is_none() {
                        active_tex = None;
                        active_has_alpha = false;
                    } else {
                        let key = (
                            kd_bytes.as_ref().map(|(p, _)| p.clone()),
                            d_bytes.as_ref().map(|(p, _)| p.clone()),
                            bump.as_ref().map(|(p, ..)| p.clone()),
                        );
                        if let Some(&(id, ha)) = tex_cache.get(&key) {
                            active_tex = Some(id);
                            active_has_alpha = ha;
                        } else {
                            let (tex, label_path, ha) = match (kd_bytes, d_bytes) {
                                (Some((kd_p, kd_b)), Some((d_p, d_b))) => {
                                    let mut t = Texture::parse(&kd_b, &kd_p)?;
                                    let mask = Texture::parse(&d_b, &d_p)?;
                                    t.apply_opacity_mask(&mask);
                                    (t, kd_p.to_string_lossy().into_owned(), true)
                                }
                                (Some((kd_p, kd_b)), None) => {
                                    let t = Texture::parse(&kd_b, &kd_p)?;
                                    let has_embedded_alpha =
                                        t.rgba_srgb.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
                                    (t, kd_p.to_string_lossy().into_owned(), has_embedded_alpha)
                                }
                                (None, Some((d_p, d_b))) => {
                                    let mask = Texture::parse(&d_b, &d_p)?;
                                    (
                                        Texture::from_opacity_mask(&mask),
                                        d_p.to_string_lossy().into_owned(),
                                        true,
                                    )
                                }
                                // Bump map without a colour map: a 1x1 white base texture
                                // anchors the bump (the material colour stays as is).
                                (None, None) => (
                                    Texture {
                                        width: 1,
                                        height: 1,
                                        rgba_srgb: vec![255, 255, 255, 255],
                                    },
                                    "white".to_string(),
                                    false,
                                ),
                            };
                            let id = textures.len();
                            textures.push(tex);
                            texture_paths.push(label_path);
                            texture_bumps.push(None);
                            if let Some((bp, bb, kind, strength)) = bump {
                                let bump_id = match bump_cache.get(&bp) {
                                    Some(&b) => b,
                                    None => {
                                        let t = Texture::parse(&bb, &bp)?;
                                        let b = textures.len();
                                        textures.push(t);
                                        texture_paths.push(bp.to_string_lossy().into_owned());
                                        texture_bumps.push(None);
                                        bump_cache.insert(bp, b);
                                        b
                                    }
                                };
                                texture_bumps[id] = Some(BumpMap { tex: bump_id, kind, strength });
                            }
                            tex_cache.insert(key, (id, ha));
                            active_tex = Some(id);
                            active_has_alpha = ha;
                        }
                    }
                } else {
                    active_mat = default_mat;
                    active_tex = None;
                    active_has_alpha = false;
                }
            }
            "g" | "o" | "s" => {}
            _ => {}
        }
    }

    if texture_bumps.iter().all(Option::is_none) {
        texture_bumps.clear();
    }
    Ok(ObjMesh {
        triangles,
        textures,
        texture_paths,
        material_names,
        texture_bumps,
    })
}

/// Apply translation, Euler rotation (degrees, XYZ order: Rx then Ry then Rz), and scale
/// to all triangles in the mesh.
pub fn transform_triangles(
    tris: &mut [ObjTriangle],
    translate: Vec3,
    rotate_deg: Vec3,
    scale: Vec3,
) {
    let (sx_r, cx_r) = rotate_deg.x.to_radians().sin_cos();
    let (sy_r, cy_r) = rotate_deg.y.to_radians().sin_cos();
    let (sz_r, cz_r) = rotate_deg.z.to_radians().sin_cos();

    let rot = |v: Vec3| -> Vec3 {
        // Rx
        let y1 = v.y * cx_r - v.z * sx_r;
        let z1 = v.y * sx_r + v.z * cx_r;
        let x1 = v.x;
        // Ry
        let x2 = x1 * cy_r + z1 * sy_r;
        let z2 = -x1 * sy_r + z1 * cy_r;
        let y2 = y1;
        // Rz
        Vec3::new(x2 * cz_r - y2 * sz_r, x2 * sz_r + y2 * cz_r, z2)
    };

    let xform_p = |p: Point| -> Point {
        let scaled = Vec3::new(p.x * scale.x, p.y * scale.y, p.z * scale.z);
        rot(scaled) + translate
    };

    let inv_s = Vec3::new(
        if scale.x.abs() > 1e-12 { 1.0 / scale.x } else { 1.0 },
        if scale.y.abs() > 1e-12 { 1.0 / scale.y } else { 1.0 },
        if scale.z.abs() > 1e-12 { 1.0 / scale.z } else { 1.0 },
    );
    let xform_n = |n: Vec3| -> Vec3 {
        if n.dot(n) < 1e-24 {
            return Vec3::default();
        }
        let inv_scaled = Vec3::new(n.x * inv_s.x, n.y * inv_s.y, n.z * inv_s.z);
        let r = rot(inv_scaled);
        let l2 = r.dot(r);
        if l2 > 1e-24 { r / l2.sqrt() } else { Vec3::default() }
    };

    for t in tris.iter_mut() {
        t.p0 = xform_p(t.p0);
        t.p1 = xform_p(t.p1);
        t.p2 = xform_p(t.p2);
        t.n0 = xform_n(t.n0);
        t.n1 = xform_n(t.n1);
        t.n2 = xform_n(t.n2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obj_fans_negative_indices_and_missing_attribs() {
        let obj = "\
            v 0 0 0\n\
            v 1 0 0\n\
            v 1 1 0\n\
            v 0 1 0\n\
            vt 0.0 0.0\n\
            vt 1.0 0.0\n\
            vt 1.0 1.0\n\
            vt 0.0 1.0\n\
            g quad_group\n\
            f 1/1 2/2 3/3 4/4\n\
            v 0 0 1\n\
            v 1 0 1\n\
            v 0 1 1\n\
            vn 0 0 1\n\
            f -3//-1 -2//-1 -1//-1\n";

        let mesh = parse_obj_str(obj, Path::new(".")).unwrap();
        assert_eq!(mesh.triangles.len(), 3);

        // Quad fan: (0,1,2) and (0,2,3) without vn -> normals are zero (fallback to ng)
        assert_eq!(mesh.triangles[0].p0, Point::new(0.0, 0.0, 0.0));
        assert_eq!(mesh.triangles[0].p2, Point::new(1.0, 1.0, 0.0));
        assert_eq!(mesh.triangles[0].uv2, [1.0, 1.0]);
        assert_eq!(mesh.triangles[0].n0, Vec3::default());

        assert_eq!(mesh.triangles[1].p0, Point::new(0.0, 0.0, 0.0));
        assert_eq!(mesh.triangles[1].p1, Point::new(1.0, 1.0, 0.0));
        assert_eq!(mesh.triangles[1].p2, Point::new(0.0, 1.0, 0.0));

        // Negative indices referencing last 3 vertices and last normal
        assert_eq!(mesh.triangles[2].p0, Point::new(0.0, 0.0, 1.0));
        assert_eq!(mesh.triangles[2].p1, Point::new(1.0, 0.0, 1.0));
        assert_eq!(mesh.triangles[2].p2, Point::new(0.0, 1.0, 1.0));
        assert_eq!(mesh.triangles[2].n0, Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(mesh.triangles[2].uv0, [0.0, 0.0]);
    }

    #[test]
    fn mtl_mapping_handles_diffuse_metal_glass_emissive_and_map_kd() {
        let mtl = "\
            newmtl matte\n\
            Kd 0.6 0.2 0.1\n\
            Ks 0.05 0.05 0.05\n\
            map_Kd textures\\brick.png\n\
            map_bump -bm 0.5 textures/brick_bump.png\n\
            newmtl leaf\n\
            Kd 1.0 1.0 1.0\n\
            map_Kd textures\\leaf.png\n\
            map_d textures\\leaf_mask.png\n\
            newmtl mirror\n\
            Kd 0.0 0.0 0.0\n\
            Ks 0.9 0.8 0.5\n\
            Ns 500\n\
            illum 3\n\
            newmtl glass\n\
            Ni 1.52\n\
            d 0.1\n\
            Ns 1000\n\
            newmtl bulb\n\
            Ke 15 12 8\n";

        let mut mats = HashMap::new();
        parse_mtl_str(mtl, Path::new("assets/sponza"), &mut mats).unwrap();

        match &mats["matte"] {
            ParsedMtl {
                material: Material::Lambertian { albedo },
                map_kd: Some(p),
                map_d: None,
                bump: Some((bp, kind, strength)),
            } => {
                assert!((albedo.x - 0.6).abs() < 1e-12);
                assert!(p.ends_with("assets/sponza/textures/brick.png"));
                assert!(bp.ends_with("assets/sponza/textures/brick_bump.png"));
                assert_eq!(*kind, BumpKind::Height);
                assert!((strength - 0.5).abs() < 1e-12, "-bm parsed");
            }
            other => panic!("unexpected matte mapping: {other:?}"),
        }
        assert!(mats["leaf"]
            .map_d
            .as_ref()
            .unwrap()
            .ends_with("assets/sponza/textures/leaf_mask.png"));
        match mats["mirror"].material {
            Material::Metal { albedo, roughness } => {
                assert!((albedo.x - 0.9).abs() < 1e-12);
                assert!(roughness > 0.1 && roughness < 0.4);
            }
            other => panic!("unexpected mirror mapping: {other:?}"),
        }
        match mats["glass"].material {
            Material::Dielectric { ior, .. } => assert!((ior - 1.52).abs() < 1e-12),
            other => panic!("unexpected glass mapping: {other:?}"),
        }
        match mats["bulb"].material {
            Material::Emissive { color } => assert_eq!(color, Color::new(15.0, 12.0, 8.0)),
            other => panic!("unexpected bulb mapping: {other:?}"),
        }
    }

    #[test]
    fn rtmesh_binary_format_matches_obj_vertices_and_normals() {
        let obj = "\
            v 0.0 0.0 0.0\n\
            v 1.5 0.0 0.0\n\
            v 0.0 2.0 0.0\n\
            vn 0.0 0.0 1.0\n\
            vn 0.0 0.6 0.8\n\
            vn 0.6 0.0 0.8\n\
            f 1//1 2//2 3//3\n";
        let obj_mesh = parse_obj_str(obj, Path::new(".")).unwrap();

        let mut buf = Vec::new();
        buf.extend_from_slice(b"RTM1");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        let verts: [[f32; 6]; 3] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [1.5, 0.0, 0.0, 0.0, 0.6, 0.8],
            [0.0, 2.0, 0.0, 0.6, 0.0, 0.8],
        ];
        for v in verts {
            for f in v {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        for i in [0u32, 1, 2] {
            buf.extend_from_slice(&i.to_le_bytes());
        }

        let bin_mesh = parse_obj_with_assets(&buf, Path::new("."), |_| Ok(None)).unwrap();
        assert_eq!(bin_mesh.triangles.len(), obj_mesh.triangles.len());
        let t_o = &obj_mesh.triangles[0];
        let t_b = &bin_mesh.triangles[0];
        assert!((t_o.p0 - t_b.p0).length() < 1e-6);
        assert!((t_o.p1 - t_b.p1).length() < 1e-6);
        assert!((t_o.p2 - t_b.p2).length() < 1e-6);
        assert!((t_o.n0 - t_b.n0).length() < 1e-6);
        assert!((t_o.n1 - t_b.n1).length() < 1e-6);
        assert!((t_o.n2 - t_b.n2).length() < 1e-6);

        // Corrupt length is rejected cleanly
        assert!(parse_rtmesh_bytes(&buf[..buf.len() - 1]).is_err());
    }

    #[test]
    fn mtl_handles_blender_illum4_opaque_vs_transmissive_tf() {
        let mtl = "\
            newmtl blender_opaque\n\
            illum 4\n\
            Kd 0.8 0.8 0.8\n\
            Ni 1.00\n\
            Tf 1.0 1.0 1.0\n\
            newmtl blender_chrome\n\
            illum 4\n\
            Kd 0.0 0.0 0.0\n\
            Ks 0.8 0.8 0.8\n\
            Ns 100.0\n\
            Ni 1.00\n\
            Tf 1.0 1.0 1.0\n\
            newmtl real_glass\n\
            illum 4\n\
            Kd 0.0 0.0 0.0\n\
            Ks 0.1 0.1 0.1\n\
            Ni 1.00\n\
            Tf 0.4 0.4 0.4\n";
        let mut mats = HashMap::new();
        parse_mtl_str(mtl, Path::new("."), &mut mats).unwrap();
        assert!(matches!(
            mats["blender_opaque"].material,
            Material::Lambertian { .. }
        ));
        assert!(matches!(
            mats["blender_chrome"].material,
            Material::Metal { .. }
        ));
        assert!(matches!(
            mats["real_glass"].material,
            Material::Dielectric { ior, .. } if (ior - 1.5).abs() < 1e-6
        ));
    }
}
