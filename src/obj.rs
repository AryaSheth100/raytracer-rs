//! Zero-dependency Wavefront `.obj` and `.mtl` parser.

use crate::bsdf::Material;
use crate::image::{BumpKind, BumpMap, Texture};
use crate::parallel;
use crate::vec3::{Color, Point, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug)]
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

/// One corner of a face. Positive OBJ indices are stored zero-based; negative ones count back
/// from the vertices seen so far, which a chunk only knows relative to its own start: those
/// are stored as `RELATIVE + local index` and resolved once all chunks are parsed.
#[derive(Clone, Copy)]
struct Corner {
    v: i32,
    vt: i32,
    vn: i32,
}

const RELATIVE: i32 = 1 << 30;
const NO_INDEX: i32 = i32::MIN;

fn parse_index(s: &str, local_len: usize) -> Result<i32, String> {
    let raw: i64 = s.parse().map_err(|e| format!("invalid OBJ index {s:?}: {e}"))?;
    if raw == 0 {
        return Err("OBJ indices are 1-based; 0 is invalid".into());
    }
    let limit = (RELATIVE / 2) as i64;
    if raw.abs() >= limit {
        return Err(format!("OBJ index {raw} too large"));
    }
    Ok(if raw > 0 { raw as i32 - 1 } else { RELATIVE + local_len as i32 + raw as i32 })
}

/// Index into the whole file's array of length `len`; `base` is where the chunk starts in it.
#[inline]
fn resolve_index(idx: i32, base: usize, len: usize) -> Result<usize, String> {
    let i = if idx > RELATIVE / 2 { (idx - RELATIVE) as i64 + base as i64 } else { idx as i64 };
    if i < 0 || i as usize >= len {
        return Err(format!("OBJ index {} out of bounds (len={len})", i + 1));
    }
    Ok(i as usize)
}

/// A material statement and the number of triangles of its chunk that come before it.
enum Statement {
    MtlLib(String),
    UseMtl(String),
}

/// What one piece of an OBJ file contains.
#[derive(Default)]
struct ObjChunk {
    positions: Vec<Point>,
    texcoords: Vec<[f64; 2]>,
    normals: Vec<Vec3>,
    tris: Vec<[Corner; 3]>,
    statements: Vec<(usize, Statement)>,
}

fn next_f64<'a>(it: &mut impl Iterator<Item = &'a str>, what: &str) -> Result<f64, String> {
    it.next()
        .ok_or_else(|| format!("missing {what}"))?
        .parse()
        .map_err(|e| format!("invalid {what}: {e}"))
}

fn parse_obj_chunk(bytes: &[u8]) -> Result<ObjChunk, String> {
    let mut c = ObjChunk::default();
    let mut face: Vec<Corner> = Vec::with_capacity(8);
    for raw_line in bytes.split(|&b| b == b'\n') {
        let Ok(line) = std::str::from_utf8(raw_line) else { continue };
        let line = line.split('#').next().unwrap_or("").trim();
        let mut parts = line.split_ascii_whitespace();
        let Some(cmd) = parts.next() else { continue };
        match cmd {
            "v" => {
                let (x, y) = (next_f64(&mut parts, "v x")?, next_f64(&mut parts, "v y")?);
                c.positions.push(Point::new(x, y, next_f64(&mut parts, "v z")?));
            }
            "vt" => {
                let u = next_f64(&mut parts, "vt u")?;
                let v = match parts.next() {
                    Some(s) => s.parse().map_err(|e| format!("invalid vt v: {e}"))?,
                    None => 0.0,
                };
                c.texcoords.push([u, v]);
            }
            "vn" => {
                let (x, y) = (next_f64(&mut parts, "vn x")?, next_f64(&mut parts, "vn y")?);
                let n = Vec3::new(x, y, next_f64(&mut parts, "vn z")?);
                let len_sq = n.dot(n);
                c.normals.push(if len_sq > 1e-24 { n / len_sq.sqrt() } else { Vec3::default() });
            }
            "f" => {
                face.clear();
                for tok in parts {
                    let mut idx = tok.split('/');
                    let v = parse_index(idx.next().unwrap_or(""), c.positions.len())?;
                    let mut optional = |len: usize| match idx.next() {
                        Some(s) if !s.is_empty() => parse_index(s, len),
                        _ => Ok(NO_INDEX),
                    };
                    let vt = optional(c.texcoords.len())?;
                    let vn = optional(c.normals.len())?;
                    face.push(Corner { v, vt, vn });
                }
                for i in 2..face.len() {
                    c.tris.push([face[0], face[i - 1], face[i]]);
                }
            }
            "mtllib" => {
                let rel = line["mtllib".len()..].trim().replace('\\', "/");
                c.statements.push((c.tris.len(), Statement::MtlLib(rel)));
            }
            "usemtl" => {
                let name = line["usemtl".len()..].trim().to_string();
                c.statements.push((c.tris.len(), Statement::UseMtl(name)));
            }
            _ => {}
        }
    }
    Ok(c)
}

/// Cut into pieces of about `size` bytes that end at line ends.
fn split_lines(bytes: &[u8], size: usize) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while rest.len() > size {
        let Some(nl) = rest[size..].iter().position(|&b| b == b'\n') else { break };
        let (head, tail) = rest.split_at(size + nl + 1);
        out.push(head);
        rest = tail;
    }
    out.push(rest);
    out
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
    let chunks = parallel::map(&split_lines(bytes, OBJ_CHUNK_BYTES), |c| parse_obj_chunk(c));
    let chunks = chunks.into_iter().collect::<Result<Vec<_>, _>>()?;

    // Where each chunk starts in the file's vertex arrays.
    let mut bases = Vec::with_capacity(chunks.len());
    let (mut positions, mut texcoords, mut normals) = (Vec::new(), Vec::new(), Vec::new());
    for c in &chunks {
        bases.push([positions.len(), texcoords.len(), normals.len()]);
        positions.extend_from_slice(&c.positions);
        texcoords.extend_from_slice(&c.texcoords);
        normals.extend_from_slice(&c.normals);
    }

    // Materials in file order: every run of triangles gets one of `bindings`.
    let mut library = MaterialLibrary::default();
    let mut bindings = vec![Binding::unassigned()];
    let mut by_name: HashMap<&str, usize> = HashMap::new();
    let mut runs: Vec<(usize, std::ops::Range<usize>, usize)> = Vec::new();
    let mut active = 0usize;
    for (ci, c) in chunks.iter().enumerate() {
        let mut start = 0usize;
        let mut push_run = |start: usize, end: usize, active: usize| {
            for a in (start..end).step_by(TRI_RUN) {
                runs.push((ci, a..(a + TRI_RUN).min(end), active));
            }
        };
        for (at, statement) in &c.statements {
            push_run(start, *at, active);
            start = *at;
            match statement {
                Statement::MtlLib(rel) => {
                    let mtl_path = base_dir.join(rel);
                    if let Some(mtl_bytes) = load_asset(&mtl_path)? {
                        let mtl_text = String::from_utf8(mtl_bytes)
                            .map_err(|e| format!("invalid UTF-8 in MTL {}: {e}", mtl_path.display()))?;
                        let mtl_dir = mtl_path.parent().unwrap_or(base_dir);
                        parse_mtl_str(&mtl_text, mtl_dir, &mut library.materials)?;
                        by_name.clear();
                    }
                }
                Statement::UseMtl(name) => {
                    active = match by_name.get(name.as_str()) {
                        Some(&b) => b,
                        None => {
                            bindings.push(library.bind(name, load_asset)?);
                            by_name.insert(name, bindings.len() - 1);
                            bindings.len() - 1
                        }
                    };
                }
            }
        }
        push_run(start, c.tris.len(), active);
    }

    let decoded = parallel::map(&library.sources, TextureSource::decode);
    let mut textures = Vec::with_capacity(decoded.len());
    let mut embedded_alpha = Vec::with_capacity(decoded.len());
    for d in decoded {
        let (tex, alpha) = d?;
        textures.push(tex);
        embedded_alpha.push(alpha);
    }

    let build_run = |(ci, range, binding): &(usize, std::ops::Range<usize>, usize)| {
        let [bp, bt, bn] = bases[*ci];
        let b = &bindings[*binding];
        let has_alpha = b.tex_id.is_some_and(|t| embedded_alpha[t]);
        let mut out = Vec::with_capacity(range.len());
        for corners in &chunks[*ci].tris[range.clone()] {
            let mut p = [Point::default(); 3];
            let mut n = [Vec3::default(); 3];
            let mut uv = [[0.0; 2]; 3];
            for (k, c) in corners.iter().enumerate() {
                p[k] = positions[resolve_index(c.v, bp, positions.len())?];
                if c.vt != NO_INDEX {
                    uv[k] = texcoords[resolve_index(c.vt, bt, texcoords.len())?];
                }
                if c.vn != NO_INDEX {
                    n[k] = normals[resolve_index(c.vn, bn, normals.len())?];
                }
            }
            // Skip degenerate zero-area triangles
            let cross = (p[1] - p[0]).cross(p[2] - p[0]);
            if cross.dot(cross) <= 1e-30 {
                continue;
            }
            out.push(ObjTriangle {
                p0: p[0],
                p1: p[1],
                p2: p[2],
                n0: n[0],
                n1: n[1],
                n2: n[2],
                uv0: uv[0],
                uv1: uv[1],
                uv2: uv[2],
                material: b.material,
                mat_id: b.mat_id,
                tex_id: b.tex_id,
                has_alpha,
            });
        }
        Ok(out)
    };
    let parts = parallel::map(&runs, build_run).into_iter().collect::<Result<Vec<_>, String>>()?;
    let parts: Vec<&[ObjTriangle]> = parts.iter().map(Vec::as_slice).collect();
    let triangles = parallel::concat(&parts, |_, t| t);

    let mut texture_bumps = library.bumps;
    if texture_bumps.iter().all(Option::is_none) {
        texture_bumps.clear();
    }
    Ok(ObjMesh {
        triangles,
        textures,
        texture_paths: library.paths,
        material_names: library.names,
        texture_bumps,
    })
}

const OBJ_CHUNK_BYTES: usize = 512 * 1024;
/// Triangles built per work item.
const TRI_RUN: usize = 16 * 1024;

/// What a `usemtl` name stands for.
struct Binding {
    material: Material,
    mat_id: Option<usize>,
    tex_id: Option<usize>,
}

impl Binding {
    fn unassigned() -> Self {
        let material = Material::Lambertian { albedo: Color::new(0.7, 0.7, 0.7) };
        Self { material, mat_id: None, tex_id: None }
    }
}

type ImageFile = (PathBuf, Vec<u8>);

/// Files a texture is made of; decoded in parallel once all materials are known.
struct TextureSource {
    color: Option<ImageFile>,
    mask: Option<ImageFile>,
}

impl TextureSource {
    /// The texture, and whether it cuts holes into surfaces.
    fn decode(&self) -> Result<(Texture, bool), String> {
        match (&self.color, &self.mask) {
            (Some((cp, cb)), Some((mp, mb))) => {
                let mut images = parallel::map(&[(mb, mp), (cb, cp)], |(bytes, path)| Texture::parse(bytes, path));
                let mut t = images.pop().expect("two images")?;
                t.apply_opacity_mask(&images.pop().expect("two images")?);
                Ok((t, true))
            }
            (Some((cp, cb)), None) => {
                let t = Texture::parse(cb, cp)?;
                let alpha = t.rgba_srgb.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
                Ok((t, alpha))
            }
            (None, Some((mp, mb))) => Ok((Texture::from_opacity_mask(&Texture::parse(mb, mp)?), true)),
            // Bump map without a colour map: a 1x1 white base texture anchors the bump (the
            // material colour stays as is).
            (None, None) => Ok((Texture { width: 1, height: 1, rgba_srgb: vec![255; 4] }, false)),
        }
    }
}

type TexKey = (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>);

#[derive(Default)]
struct MaterialLibrary {
    materials: HashMap<String, ParsedMtl>,
    names: Vec<String>,
    /// Textures, parallel to `paths` and `bumps`.
    sources: Vec<TextureSource>,
    paths: Vec<String>,
    bumps: Vec<Option<BumpMap>>,
    textures: HashMap<TexKey, usize>,
    bump_textures: HashMap<PathBuf, usize>,
}

impl MaterialLibrary {
    fn add_texture(&mut self, color: Option<ImageFile>, mask: Option<ImageFile>) -> usize {
        let label = color.as_ref().or(mask.as_ref()).map_or("white".into(), |(p, _)| p.to_string_lossy().into_owned());
        self.sources.push(TextureSource { color, mask });
        self.paths.push(label);
        self.bumps.push(None);
        self.sources.len() - 1
    }

    fn bind(&mut self, name: &str, load_asset: &mut AssetLoader<'_>) -> Result<Binding, String> {
        let mat_id = Some(self.names.iter().position(|n| n == name).unwrap_or_else(|| {
            self.names.push(name.to_string());
            self.names.len() - 1
        }));
        let Some(pm) = self.materials.get(name).cloned() else {
            return Ok(Binding { mat_id, ..Binding::unassigned() });
        };
        let mut read = |p: Option<PathBuf>| -> Result<Option<ImageFile>, String> {
            Ok(match p {
                Some(p) => load_asset(&p)?.map(|b| (p, b)),
                None => None,
            })
        };
        let color = read(pm.map_kd)?;
        let mask = read(pm.map_d)?;
        let bump = match pm.bump {
            Some((p, kind, strength)) => read(Some(p))?.map(|file| (file, kind, strength)),
            None => None,
        };
        if color.is_none() && mask.is_none() && bump.is_none() {
            return Ok(Binding { material: pm.material, mat_id, tex_id: None });
        }
        let path = |f: &Option<ImageFile>| f.as_ref().map(|(p, _)| p.clone());
        let key = (path(&color), path(&mask), bump.as_ref().map(|((p, _), ..)| p.clone()));
        let id = match self.textures.get(&key) {
            Some(&id) => id,
            None => {
                let id = self.add_texture(color, mask);
                if let Some((file, kind, strength)) = bump {
                    let tex = match self.bump_textures.get(&file.0) {
                        Some(&b) => b,
                        None => {
                            let path = file.0.clone();
                            let b = self.add_texture(Some(file), None);
                            self.bump_textures.insert(path, b);
                            b
                        }
                    };
                    self.bumps[id] = Some(BumpMap { tex, kind, strength });
                }
                self.textures.insert(key, id);
                id
            }
        };
        Ok(Binding { material: pm.material, mat_id, tex_id: Some(id) })
    }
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
