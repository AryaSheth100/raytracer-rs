//! Zero-dependency glTF 2.0 loader (`.glb` and `.gltf`).
//!
//! Produces the same [`ObjMesh`] as the OBJ loader, so meshes from either format go through
//! the same scene-building code. Supported:
//! - `.glb` (JSON + BIN chunks) and `.gltf` with embedded base64 (`data:`) or external buffers;
//! - accessors of every component type (normalized integers too), interleaved buffer views;
//! - the node hierarchy (`matrix` or TRS), meshes instanced by several nodes;
//! - triangle primitives (`mode` 4) with `POSITION`, `NORMAL`, `TEXCOORD_0`, indices;
//! - `pbrMetallicRoughness` (base colour factor + texture, metallic/roughness factors),
//!   `emissiveFactor` (+ `KHR_materials_emissive_strength`), `KHR_materials_transmission` and
//!   `KHR_materials_ior` (glass), `alphaMode` MASK/BLEND as an alpha cutout.
//!
//! Material mapping onto this renderer's model: transmission > 0.5 -> GGX dielectric,
//! metallic >= 0.5 -> GGX conductor (F0 = base colour, alpha = roughness²), emissive ->
//! area light, otherwise Lambertian with the base colour. Per-texel metallic/roughness and
//! normal textures are not used yet.
//!
//! Images: PNG is decoded with the built-in zero-dependency decoder. Other formats (JPEG,
//! WebP) need to be decoded by the caller (the web build uses the browser) and passed in as
//! [`DecodedImage`]s; otherwise those textures fall back to the base colour factor.

use crate::bsdf::Material;
use crate::image::{decode_png, BumpKind, BumpMap, Texture};
use crate::json::{parse_json, JsonValue};
use crate::obj::{ObjMesh, ObjTriangle};
use crate::vec3::{Color, Point, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// An image decoded outside this module (e.g. by the browser), by glTF image index.
#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub index: usize,
    pub texture: Texture,
}

type AssetLoader<'a> = dyn FnMut(&Path) -> Result<Option<Vec<u8>>, String> + 'a;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;

/// Container produced by the web page for a dropped model: the glTF/GLB bytes plus the
/// images the browser decoded. Little endian:
/// `"RTGL" | version u32 = 1 | gltf_len u32 | gltf bytes | image_count u32 |
///  { index u32 | width u32 | height u32 | width*height*4 RGBA8 sRGB bytes }*`.
pub const RTGL_MAGIC: &[u8; 4] = b"RTGL";

pub fn is_rtgl(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..4] == RTGL_MAGIC
}

/// Split an RTGL container into the glTF bytes and the pre-decoded images.
pub fn unpack_rtgl(bytes: &[u8]) -> Result<(Vec<u8>, Vec<DecodedImage>), String> {
    let mut r = Reader { b: bytes, pos: 0 };
    if r.take(4)? != RTGL_MAGIC {
        return Err("not an RTGL container".into());
    }
    let version = r.u32()?;
    if version != 1 {
        return Err(format!("unsupported RTGL version {version}"));
    }
    let len = r.u32()? as usize;
    let gltf = r.take(len)?.to_vec();
    let count = r.u32()? as usize;
    let mut images = Vec::with_capacity(count);
    for _ in 0..count {
        let index = r.u32()? as usize;
        let width = r.u32()? as usize;
        let height = r.u32()? as usize;
        let n = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(4))
            .ok_or("RTGL image too large")?;
        let rgba = r.take(n)?.to_vec();
        images.push(DecodedImage {
            index,
            texture: Texture { width, height, rgba_srgb: rgba },
        });
    }
    Ok((gltf, images))
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("overflow")?;
        let s = self.b.get(self.pos..end).ok_or("unexpected end of data")?;
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

/// Parse a `.glb` or `.gltf` file. `base_dir` + `load_asset` resolve external buffers and
/// images (`.gltf` only); `decoded` supplies images decoded by the caller.
pub fn parse_gltf(
    bytes: &[u8],
    base_dir: &Path,
    load_asset: &mut AssetLoader<'_>,
    decoded: &[DecodedImage],
) -> Result<ObjMesh, String> {
    let (json_text, glb_bin) = split_container(bytes)?;
    let doc = parse_json(&json_text)?;
    if let Some(asset) = doc.get("asset") {
        if let Some(v) = asset.get("version") {
            let v = v.as_str()?;
            if !v.starts_with('2') {
                return Err(format!("unsupported glTF version {v}"));
            }
        }
    }

    // Buffers.
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for (i, b) in arr(&doc, "buffers")?.iter().enumerate() {
        let data = match b.get("uri") {
            None => glb_bin
                .clone()
                .ok_or_else(|| format!("buffer {i} has no uri and there is no GLB BIN chunk"))?,
            Some(u) => load_uri(u.as_str()?, base_dir, load_asset)?,
        };
        buffers.push(data);
    }
    let ctx = Ctx { doc: &doc, buffers: &buffers };

    // Images -> textures (lazily, cached by image index).
    let decoded_by_index: HashMap<usize, &Texture> =
        decoded.iter().map(|d| (d.index, &d.texture)).collect();
    let mut texs = TexState::default();
    let mut image_tex = |img: usize, ctx: &Ctx, texs: &mut TexState| -> Result<Option<usize>, String> {
        if let Some(t) = texs.image_to_tex.get(&img) {
            return Ok(*t);
        }
        let tex = if let Some(t) = decoded_by_index.get(&img) {
            Some((*t).clone())
        } else {
            let image = arr(ctx.doc, "images")?
                .get(img)
                .ok_or_else(|| format!("image {img} out of range"))?;
            let data = if let Some(bv) = image.get("bufferView") {
                ctx.buffer_view(idx(bv)?)?.to_vec()
            } else if let Some(u) = image.get("uri") {
                load_uri(u.as_str()?, base_dir, load_asset)?
            } else {
                return Err(format!("image {img} has neither bufferView nor uri"));
            };
            if data.starts_with(&[0x89, b'P', b'N', b'G']) {
                Some(decode_png(&data)?)
            } else {
                None // JPEG/WebP without a caller-provided decode: use the factor colour
            }
        };
        let slot = tex.map(|t| texs.push(t, format!("gltf-image-{img}")));
        texs.image_to_tex.insert(img, slot);
        Ok(slot)
    };
    let tex_source = |t: &JsonValue| -> Result<Option<usize>, String> {
        let tex_idx = idx(t.get("index").ok_or("texture reference without index")?)?;
        let texture = arr(&doc, "textures")?
            .get(tex_idx)
            .ok_or_else(|| format!("texture {tex_idx} out of range"))?;
        texture.get("source").map(idx).transpose()
    };

    // Pre-pass: which normal maps (or none) each base-colour image is paired with. A base
    // slot can only carry a bump in place if every material using it has that same bump.
    let mut base_pairings: HashMap<usize, std::collections::HashSet<Option<usize>>> = HashMap::new();
    for m in arr(&doc, "materials")? {
        let base_img = match m.get("pbrMetallicRoughness").and_then(|p| p.get("baseColorTexture")) {
            Some(t) => tex_source(t)?,
            None => None,
        };
        let normal_img = match m.get("normalTexture") {
            Some(t) => tex_source(t)?,
            None => None,
        };
        if let Some(b) = base_img {
            base_pairings.entry(b).or_default().insert(normal_img);
        }
    }

    // Materials.
    struct MatInfo {
        material: Material,
        base_tex: Option<usize>,
        alpha: bool,
    }
    let mut materials: Vec<MatInfo> = Vec::new();
    let mut material_names: Vec<String> = Vec::new();
    for (i, m) in arr(&doc, "materials")?.iter().enumerate() {
        let name = m
            .get("name")
            .and_then(|n| n.as_str().ok())
            .map_or_else(|| format!("material_{i}"), str::to_string);
        let pbr = m.get("pbrMetallicRoughness");
        let base = pbr
            .and_then(|p| p.get("baseColorFactor"))
            .map(f64_array)
            .transpose()?
            .unwrap_or_else(|| vec![1.0, 1.0, 1.0, 1.0]);
        let base_color = Color::new(base[0], base[1], base[2]);
        let metallic = pbr
            .and_then(|p| p.get("metallicFactor"))
            .map_or(Ok(1.0), JsonValue::as_f64)?;
        let roughness = pbr
            .and_then(|p| p.get("roughnessFactor"))
            .map_or(Ok(1.0), JsonValue::as_f64)?
            .clamp(0.0, 1.0);
        let base_img = match pbr.and_then(|p| p.get("baseColorTexture")) {
            Some(t) => tex_source(t)?,
            None => None,
        };
        let mut base_tex = match base_img {
            Some(img) => image_tex(img, &ctx, &mut texs)?,
            None => None,
        };
        let base_exclusive = base_img.is_some_and(|b| base_pairings.get(&b).is_some_and(|s| s.len() == 1));
        // Tangent-space normal map: attached to the base texture (see Scene::texture_bumps).
        if let Some(nt) = m.get("normalTexture") {
            let scale = nt.get("scale").map_or(Ok(1.0), JsonValue::as_f64)?;
            if let Some(img) = tex_source(nt)? {
                if let Some(normal_id) = image_tex(img, &ctx, &mut texs)? {
                    base_tex = Some(texs.with_bump(
                        base_tex,
                        base_exclusive,
                        BumpMap { tex: normal_id, kind: BumpKind::Normal, strength: scale },
                    ));
                }
            }
        }
        let ext = m.get("extensions");
        let strength = ext
            .and_then(|e| e.get("KHR_materials_emissive_strength"))
            .and_then(|e| e.get("emissiveStrength"))
            .map_or(Ok(1.0), JsonValue::as_f64)?;
        let emissive = m
            .get("emissiveFactor")
            .map(f64_array)
            .transpose()?
            .map(|e| Color::new(e[0], e[1], e[2]) * strength);
        let transmission = ext
            .and_then(|e| e.get("KHR_materials_transmission"))
            .and_then(|t| t.get("transmissionFactor"))
            .map_or(Ok(0.0), JsonValue::as_f64)?;
        let ior = ext
            .and_then(|e| e.get("KHR_materials_ior"))
            .and_then(|t| t.get("ior"))
            .map_or(Ok(1.5), JsonValue::as_f64)?;
        let alpha_mode = m.get("alphaMode").and_then(|a| a.as_str().ok()).unwrap_or("OPAQUE");
        let (dispersion, absorption) = glass_extensions(ext, ior)?;

        // An emissiveTexture masks the emission to small areas (e.g. a helmet's visor
        // lights); emissive textures aren't sampled, so treating the whole surface as an
        // emitter would turn the model into a solid white light. Only untextured emission
        // makes a surface an area light.
        let emission_masked = m.get("emissiveTexture").is_some();
        let material = match emissive {
            Some(e) if !emission_masked && e.x.max(e.y).max(e.z) > 1e-6 => Material::Emissive { color: e },
            _ if transmission > 0.5 => Material::Dielectric { ior, roughness, dispersion, absorption },
            _ if metallic >= 0.5 => Material::Metal { albedo: base_color, roughness },
            _ => Material::Lambertian { albedo: base_color },
        };
        let alpha = base_tex.is_some() && alpha_mode != "OPAQUE";
        materials.push(MatInfo { material, base_tex, alpha });
        material_names.push(name);
    }
    let default_material = MatInfo {
        material: Material::Lambertian { albedo: Color::new(0.8, 0.8, 0.8) },
        base_tex: None,
        alpha: false,
    };

    // Scene graph: start from the default scene's root nodes (or every root node).
    let nodes = arr(&doc, "nodes")?;
    let roots: Vec<usize> = match (doc.get("scene"), doc.get("scenes")) {
        (s, Some(scenes)) if !scenes.as_array()?.is_empty() => {
            let si = s.map_or(Ok(0), idx)?;
            let scene = scenes.as_array()?.get(si).ok_or("default scene out of range")?;
            match scene.get("nodes") {
                Some(n) => n.as_array()?.iter().map(idx).collect::<Result<_, _>>()?,
                None => Vec::new(),
            }
        }
        _ => {
            let mut is_child = vec![false; nodes.len()];
            for n in nodes {
                if let Some(ch) = n.get("children") {
                    for c in ch.as_array()? {
                        if let Some(flag) = is_child.get_mut(idx(c)?) {
                            *flag = true;
                        }
                    }
                }
            }
            (0..nodes.len()).filter(|&i| !is_child[i]).collect()
        }
    };

    let meshes = arr(&doc, "meshes")?;
    let mut triangles: Vec<ObjTriangle> = Vec::new();
    let mut stack: Vec<(usize, Mat4, usize)> = roots.into_iter().map(|r| (r, Mat4::identity(), 0)).collect();
    while let Some((ni, parent, depth)) = stack.pop() {
        if depth > 256 {
            return Err("glTF node hierarchy too deep (cycle?)".into());
        }
        let node = nodes.get(ni).ok_or_else(|| format!("node {ni} out of range"))?;
        let world = parent.mul(&node_local_matrix(node)?);
        if let Some(mi) = node.get("mesh") {
            let mesh = meshes.get(idx(mi)?).ok_or("mesh index out of range")?;
            let normal_m = world.normal_matrix();
            for prim in mesh.get("primitives").ok_or("mesh without primitives")?.as_array()? {
                let mode = prim.get("mode").map_or(Ok(4), idx)?;
                if mode != 4 {
                    continue; // points/lines/strips/fans are not rendered
                }
                let attrs = prim.get("attributes").ok_or("primitive without attributes")?;
                let pos = ctx.read_vec(idx(attrs.get("POSITION").ok_or("primitive without POSITION")?)?, 3)?;
                let nrm = match attrs.get("NORMAL") {
                    Some(a) => Some(ctx.read_vec(idx(a)?, 3)?),
                    None => None,
                };
                let uv = match attrs.get("TEXCOORD_0") {
                    Some(a) => Some(ctx.read_vec(idx(a)?, 2)?),
                    None => None,
                };
                let indices: Vec<usize> = match prim.get("indices") {
                    Some(a) => ctx.read_indices(idx(a)?)?,
                    None => (0..pos.len()).collect(),
                };
                let (mat, mat_id) = match prim.get("material") {
                    Some(m) => {
                        let mi = idx(m)?;
                        (materials.get(mi).ok_or("material index out of range")?, Some(mi))
                    }
                    None => (&default_material, None),
                };
                for tri in indices.as_chunks::<3>().0 {
                    let get = |k: usize| -> Result<usize, String> {
                        let i = tri[k];
                        if i < pos.len() { Ok(i) } else { Err(format!("index {i} out of range")) }
                    };
                    let (a, b, c) = (get(0)?, get(1)?, get(2)?);
                    let p = |i: usize| world.transform_point(Point::new(pos[i][0], pos[i][1], pos[i][2]));
                    let (p0, p1, p2) = (p(a), p(b), p(c));
                    let face = (p1 - p0).cross(p2 - p0);
                    let face_n = if face.dot(face) > 1e-30 { face.unit() } else { Vec3::new(0.0, 1.0, 0.0) };
                    let n = |i: usize| -> Vec3 {
                        match &nrm {
                            Some(ns) => {
                                let v = normal_m.transform_vector(Vec3::new(ns[i][0], ns[i][1], ns[i][2]));
                                if v.dot(v) > 1e-30 { v.unit() } else { face_n }
                            }
                            None => face_n,
                        }
                    };
                    // glTF UVs have v = 0 at the top of the image; this renderer samples
                    // textures OBJ-style (v = 0 at the bottom), so flip v.
                    let t = |i: usize| -> [f64; 2] {
                        uv.as_ref().map_or([0.0, 0.0], |u| [u[i][0], 1.0 - u[i][1]])
                    };
                    triangles.push(ObjTriangle {
                        p0,
                        p1,
                        p2,
                        n0: n(a),
                        n1: n(b),
                        n2: n(c),
                        uv0: t(a),
                        uv1: t(b),
                        uv2: t(c),
                        material: mat.material,
                        mat_id,
                        tex_id: mat.base_tex,
                        has_alpha: mat.alpha,
                    });
                }
            }
        }
        if let Some(children) = node.get("children") {
            for c in children.as_array()? {
                stack.push((idx(c)?, world, depth + 1));
            }
        }
    }

    let TexState { textures, texture_paths, mut texture_bumps, .. } = texs;
    if texture_bumps.iter().all(Option::is_none) {
        texture_bumps.clear();
    }
    Ok(ObjMesh { triangles, textures, texture_paths, material_names, texture_bumps })
}

/// Texture list under construction, with the per-texture bump map table kept in step.
#[derive(Default)]
struct TexState {
    textures: Vec<Texture>,
    texture_paths: Vec<String>,
    texture_bumps: Vec<Option<BumpMap>>,
    image_to_tex: HashMap<usize, Option<usize>>,
    /// (base texture or None, bump) -> texture slot carrying that bump.
    bump_slots: HashMap<(Option<usize>, usize), usize>,
}

impl TexState {
    fn push(&mut self, t: Texture, label: String) -> usize {
        self.textures.push(t);
        self.texture_paths.push(label);
        self.texture_bumps.push(None);
        self.textures.len() - 1
    }

    /// A texture slot showing `base` (or white when `None`) with `bump` attached. The base
    /// slot is reused only when `exclusive` (every material using that base has this same
    /// bump); otherwise it is duplicated so materials without the bump stay unaffected.
    fn with_bump(&mut self, base: Option<usize>, exclusive: bool, bump: BumpMap) -> usize {
        if let Some(&slot) = self.bump_slots.get(&(base, bump.tex)) {
            return slot;
        }
        let slot = match base {
            Some(b) if exclusive && self.texture_bumps[b].is_none() => b,
            Some(b) => {
                let t = self.textures[b].clone();
                let label = format!("{}+bump", self.texture_paths[b]);
                self.push(t, label)
            }
            None => self.push(
                Texture { width: 1, height: 1, rgba_srgb: vec![255, 255, 255, 255] },
                "white".to_string(),
            ),
        };
        self.texture_bumps[slot] = Some(bump);
        self.bump_slots.insert((base, bump.tex), slot);
        slot
    }
}

/// Split `.glb` into (JSON text, BIN chunk) or treat the input as `.gltf` JSON text.
fn split_container(bytes: &[u8]) -> Result<(String, Option<Vec<u8>>), String> {
    if bytes.len() >= 12 && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == GLB_MAGIC {
        let mut r = Reader { b: bytes, pos: 4 };
        let version = r.u32()?;
        if version != 2 {
            return Err(format!("unsupported GLB version {version}"));
        }
        let total = r.u32()? as usize;
        let end = total.min(bytes.len());
        let mut json = None;
        let mut bin = None;
        while r.pos + 8 <= end {
            let len = r.u32()? as usize;
            let kind = r.u32()?;
            let data = r.take(len)?;
            match kind {
                CHUNK_JSON => json = Some(String::from_utf8_lossy(data).into_owned()),
                CHUNK_BIN if bin.is_none() => bin = Some(data.to_vec()),
                _ => {}
            }
        }
        let json = json.ok_or("GLB without JSON chunk")?;
        Ok((json, bin))
    } else {
        let text = std::str::from_utf8(bytes).map_err(|_| "glTF is neither GLB nor UTF-8 JSON")?;
        Ok((text.trim_start_matches('\u{feff}').to_string(), None))
    }
}

fn load_uri(uri: &str, base_dir: &Path, load_asset: &mut AssetLoader<'_>) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let comma = rest.find(',').ok_or("malformed data URI")?;
        let (meta, data) = (&rest[..comma], &rest[comma + 1..]);
        if !meta.ends_with(";base64") {
            return Err("only base64 data URIs are supported".into());
        }
        return base64_decode(data);
    }
    let path: PathBuf = base_dir.join(percent_decode(uri));
    load_asset(&path)?.ok_or_else(|| format!("missing glTF asset {}", path.display()))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Standard base64 (RFC 4648) decoder; ignores whitespace, accepts missing padding.
pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a') as u32 + 26),
            b'0'..=b'9' => Some((c - b'0') as u32 + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        if c.is_ascii_whitespace() {
            continue;
        }
        let v = val(c).ok_or_else(|| format!("invalid base64 character {:?}", c as char))?;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

struct Ctx<'a> {
    doc: &'a JsonValue,
    buffers: &'a [Vec<u8>],
}

impl Ctx<'_> {
    fn buffer_view(&self, i: usize) -> Result<&[u8], String> {
        let bv = arr(self.doc, "bufferViews")?.get(i).ok_or_else(|| format!("bufferView {i} out of range"))?;
        let buf = self
            .buffers
            .get(idx(bv.get("buffer").ok_or("bufferView without buffer")?)?)
            .ok_or("buffer index out of range")?;
        let off = bv.get("byteOffset").map_or(Ok(0), idx)?;
        let len = idx(bv.get("byteLength").ok_or("bufferView without byteLength")?)?;
        buf.get(off..off + len).ok_or_else(|| format!("bufferView {i} exceeds its buffer"))
    }

    /// Read accessor `i` as `count` vectors of `n` components converted to f64.
    fn read_vec(&self, i: usize, n: usize) -> Result<Vec<Vec<f64>>, String> {
        let a = arr(self.doc, "accessors")?.get(i).ok_or_else(|| format!("accessor {i} out of range"))?;
        let count = idx(a.get("count").ok_or("accessor without count")?)?;
        let ty = a.get("type").ok_or("accessor without type")?.as_str()?;
        let comps = match ty {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            other => return Err(format!("unsupported accessor type {other}")),
        };
        if comps < n {
            return Err(format!("accessor {i} has {comps} components, need {n}"));
        }
        let ct = idx(a.get("componentType").ok_or("accessor without componentType")?)?;
        let normalized = a.get("normalized").map_or(Ok(false), JsonValue::as_bool)?;
        let csize = match ct {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => return Err(format!("unsupported componentType {other}")),
        };
        let Some(bv_i) = a.get("bufferView") else {
            return Ok(vec![vec![0.0; n]; count]); // all zeros (sparse-only accessors)
        };
        let bv_i = idx(bv_i)?;
        let view = self.buffer_view(bv_i)?;
        let bv = &arr(self.doc, "bufferViews")?[bv_i];
        let stride = bv.get("byteStride").map_or(Ok(0), idx)?;
        let stride = if stride == 0 { comps * csize } else { stride };
        let off = a.get("byteOffset").map_or(Ok(0), idx)?;
        let mut out = Vec::with_capacity(count);
        for e in 0..count {
            let base = off + e * stride;
            let mut v = Vec::with_capacity(n);
            for c in 0..n {
                let p = base + c * csize;
                let s = view.get(p..p + csize).ok_or_else(|| format!("accessor {i} exceeds its bufferView"))?;
                let x = match ct {
                    5126 => f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
                    5125 => u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
                    5123 => {
                        let u = u16::from_le_bytes([s[0], s[1]]) as f64;
                        if normalized { u / 65535.0 } else { u }
                    }
                    5122 => {
                        let v = i16::from_le_bytes([s[0], s[1]]) as f64;
                        if normalized { (v / 32767.0).max(-1.0) } else { v }
                    }
                    5121 => {
                        let u = s[0] as f64;
                        if normalized { u / 255.0 } else { u }
                    }
                    _ => {
                        let v = s[0] as i8 as f64;
                        if normalized { (v / 127.0).max(-1.0) } else { v }
                    }
                };
                v.push(x);
            }
            out.push(v);
        }
        Ok(out)
    }

    fn read_indices(&self, i: usize) -> Result<Vec<usize>, String> {
        Ok(self.read_vec(i, 1)?.into_iter().map(|v| v[0] as usize).collect())
    }
}

fn arr<'a>(doc: &'a JsonValue, key: &str) -> Result<&'a [JsonValue], String> {
    match doc.get(key) {
        Some(v) => v.as_array(),
        None => Ok(&[]),
    }
}

fn idx(v: &JsonValue) -> Result<usize, String> {
    let f = v.as_f64()?;
    if f < 0.0 || f.fract() != 0.0 || f > (usize::MAX as f64) {
        return Err(format!("invalid index {f}"));
    }
    Ok(f as usize)
}

fn f64_array(v: &JsonValue) -> Result<Vec<f64>, String> {
    v.as_array()?.iter().map(JsonValue::as_f64).collect()
}

/// Column-major 4x4 matrix (glTF convention).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mat4([f64; 16]);

impl Mat4 {
    fn identity() -> Self {
        let mut m = [0.0; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        Mat4(m)
    }
    fn at(&self, row: usize, col: usize) -> f64 {
        self.0[col * 4 + row]
    }
    fn mul(&self, o: &Mat4) -> Mat4 {
        let mut r = [0.0; 16];
        for col in 0..4 {
            for row in 0..4 {
                r[col * 4 + row] = (0..4).map(|k| self.at(row, k) * o.at(k, col)).sum();
            }
        }
        Mat4(r)
    }
    fn transform_point(&self, p: Point) -> Point {
        let x = self.at(0, 0) * p.x + self.at(0, 1) * p.y + self.at(0, 2) * p.z + self.at(0, 3);
        let y = self.at(1, 0) * p.x + self.at(1, 1) * p.y + self.at(1, 2) * p.z + self.at(1, 3);
        let z = self.at(2, 0) * p.x + self.at(2, 1) * p.y + self.at(2, 2) * p.z + self.at(2, 3);
        Point::new(x, y, z)
    }
    fn transform_vector(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.at(0, 0) * v.x + self.at(0, 1) * v.y + self.at(0, 2) * v.z,
            self.at(1, 0) * v.x + self.at(1, 1) * v.y + self.at(1, 2) * v.z,
            self.at(2, 0) * v.x + self.at(2, 1) * v.y + self.at(2, 2) * v.z,
        )
    }
    /// Inverse transpose of the upper 3x3 (normals stay perpendicular under non-uniform scale).
    fn normal_matrix(&self) -> Mat4 {
        let a = |r, c| self.at(r, c);
        let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1))
            - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
            + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
        if det.abs() < 1e-300 {
            return Mat4::identity();
        }
        let inv_det = 1.0 / det;
        // Cofactor matrix / det = (inverse)^T.
        let cof = [
            [a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1), -(a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)), a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0)],
            [-(a(0, 1) * a(2, 2) - a(0, 2) * a(2, 1)), a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0), -(a(0, 0) * a(2, 1) - a(0, 1) * a(2, 0))],
            [a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1), -(a(0, 0) * a(1, 2) - a(0, 2) * a(1, 0)), a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)],
        ];
        let mut m = Mat4::identity();
        for (row, cof_row) in cof.iter().enumerate() {
            for (col, value) in cof_row.iter().enumerate() {
                m.0[col * 4 + row] = value * inv_det;
            }
        }
        m
    }
}

fn node_local_matrix(node: &JsonValue) -> Result<Mat4, String> {
    if let Some(m) = node.get("matrix") {
        let v = f64_array(m)?;
        if v.len() != 16 {
            return Err("node matrix must have 16 numbers".into());
        }
        let mut a = [0.0; 16];
        a.copy_from_slice(&v);
        return Ok(Mat4(a));
    }
    let t = node.get("translation").map(f64_array).transpose()?.unwrap_or_else(|| vec![0.0; 3]);
    let r = node.get("rotation").map(f64_array).transpose()?.unwrap_or_else(|| vec![0.0, 0.0, 0.0, 1.0]);
    let s = node.get("scale").map(f64_array).transpose()?.unwrap_or_else(|| vec![1.0; 3]);
    if t.len() != 3 || r.len() != 4 || s.len() != 3 {
        return Err("node TRS has wrong lengths".into());
    }
    let (x, y, z, w) = (r[0], r[1], r[2], r[3]);
    let n = (x * x + y * y + z * z + w * w).sqrt().max(1e-300);
    let (x, y, z, w) = (x / n, y / n, z / n, w / n);
    // Rotation matrix from a unit quaternion, then M = T * R * S (column-major).
    let rot = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ];
    let mut m = Mat4::identity();
    for (row, rot_row) in rot.iter().enumerate() {
        for (col, value) in rot_row.iter().enumerate() {
            m.0[col * 4 + row] = value * s[col];
        }
    }
    m.0[12] = t[0];
    m.0[13] = t[1];
    m.0[14] = t[2];
    Ok(m)
}

/// Axis-aligned bounds of a mesh: `(min, max)`; `None` for an empty mesh.
pub fn mesh_bounds(mesh: &ObjMesh) -> Option<(Point, Point)> {
    let mut lo = Point::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = Point::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for t in &mesh.triangles {
        for p in [t.p0, t.p1, t.p2] {
            lo = Point::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Point::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        }
    }
    mesh.triangles.first().map(|_| (lo, hi))
}

/// `KHR_materials_dispersion` and `KHR_materials_volume` -> (Cauchy B, absorption σa).
///
/// Dispersion is given as 20/V_d (V_d = Abbe number), so n_F − n_C = (n_d − 1)/V_d and
/// B = (n_F − n_C) / (1/λ_F² − 1/λ_C²) with λ in µm. The volume's attenuation colour c at
/// distance d (world units) gives σa = −ln(c)/d per channel.
fn glass_extensions(ext: Option<&JsonValue>, ior: f64) -> Result<(f32, [f32; 3]), String> {
    let disp_khr = ext
        .and_then(|e| e.get("KHR_materials_dispersion"))
        .and_then(|d| d.get("dispersion"))
        .map_or(Ok(0.0), JsonValue::as_f64)?;
    let dispersion = if disp_khr > 0.0 {
        let abbe = 20.0 / disp_khr;
        let (lf, lc) = (0.486_13f64, 0.656_27f64);
        ((ior - 1.0) / abbe / (1.0 / (lf * lf) - 1.0 / (lc * lc))) as f32
    } else {
        0.0
    };
    let mut absorption = [0.0f32; 3];
    if let Some(vol) = ext.and_then(|e| e.get("KHR_materials_volume")) {
        let dist = vol.get("attenuationDistance").map_or(Ok(f64::INFINITY), JsonValue::as_f64)?;
        let color = vol.get("attenuationColor").map(f64_array).transpose()?.unwrap_or_else(|| vec![1.0; 3]);
        if dist.is_finite() && dist > 0.0 && color.len() >= 3 {
            for (a, c) in absorption.iter_mut().zip(&color) {
                *a = (-(c.clamp(1e-6, 1.0)).ln() / dist) as f32;
            }
        }
    }
    Ok((dispersion, absorption))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal glTF: one triangle (u16 indices, interleaved POS+UV), a node translation and a
    /// metallic material; base64 buffer.
    fn tiny_gltf(extra_node: &str) -> String {
        // positions (0,0,0) (1,0,0) (0,1,0) + uvs interleaved: stride 20 bytes, then 3 u16 indices
        let mut bin: Vec<u8> = Vec::new();
        for (p, uv) in [([0.0f32, 0.0, 0.0], [0.0f32, 0.0]), ([1.0, 0.0, 0.0], [1.0, 0.0]), ([0.0, 1.0, 0.0], [0.0, 1.0])] {
            for f in p.iter().chain(uv.iter()) {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        bin.extend_from_slice(&[0, 0]); // pad to 4
        let b64 = base64_encode(&bin);
        format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
            "nodes":[{{"mesh":0,"translation":[10,0,0]{extra_node}}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1}},"indices":2,"material":0}}]}}],
            "materials":[{{"name":"gold","pbrMetallicRoughness":{{"baseColorFactor":[1,0.8,0.3,1],"metallicFactor":1,"roughnessFactor":0.4}}}}],
            "buffers":[{{"byteLength":{len},"uri":"data:application/octet-stream;base64,{b64}"}}],
            "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":60,"byteStride":20}},{{"buffer":0,"byteOffset":60,"byteLength":6}}],
            "accessors":[
              {{"bufferView":0,"byteOffset":0,"componentType":5126,"count":3,"type":"VEC3"}},
              {{"bufferView":0,"byteOffset":12,"componentType":5126,"count":3,"type":"VEC2"}},
              {{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}]}}"#,
            len = bin.len()
        )
    }

    fn base64_encode(data: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in data.chunks(3) {
            let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            for k in 0..4 {
                if k <= c.len() {
                    s.push(T[(n >> (18 - 6 * k) & 63) as usize] as char);
                } else {
                    s.push('=');
                }
            }
        }
        s
    }

    fn no_assets(_: &Path) -> Result<Option<Vec<u8>>, String> {
        Ok(None)
    }

    #[test]
    fn base64_round_trip() {
        for len in 0..40 {
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            assert_eq!(base64_decode(&base64_encode(&data)).unwrap(), data);
        }
    }

    #[test]
    fn parses_interleaved_triangle_with_transform_and_material() {
        let g = tiny_gltf("");
        let mesh = parse_gltf(g.as_bytes(), Path::new("."), &mut no_assets, &[]).unwrap();
        assert_eq!(mesh.triangles.len(), 1);
        let t = &mesh.triangles[0];
        assert_eq!((t.p0, t.p1, t.p2), (Point::new(10.0, 0.0, 0.0), Point::new(11.0, 0.0, 0.0), Point::new(10.0, 1.0, 0.0)));
        // v flipped to the OBJ convention.
        assert_eq!((t.uv0, t.uv1, t.uv2), ([0.0, 1.0], [1.0, 1.0], [0.0, 0.0]));
        // Missing NORMAL -> face normal (+z for this winding).
        assert!((t.n0 - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-12);
        match t.material {
            Material::Metal { albedo, roughness } => {
                assert!((albedo - Color::new(1.0, 0.8, 0.3)).length() < 1e-12 && (roughness - 0.4).abs() < 1e-12);
            }
            other => panic!("expected metal, got {other:?}"),
        }
        assert_eq!(mesh.material_names, vec!["gold".to_string()]);
    }

    #[test]
    fn node_rotation_and_scale_compose() {
        // 90 deg about +z (quaternion), uniform scale 2, translation 10 on x.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let g = tiny_gltf(&format!(r#","rotation":[0,0,{s},{s}],"scale":[2,2,2]"#));
        let mesh = parse_gltf(g.as_bytes(), Path::new("."), &mut no_assets, &[]).unwrap();
        let t = &mesh.triangles[0];
        // (1,0,0) -> scale 2 -> rotate 90 about z -> (0,2,0) -> translate -> (10,2,0)
        assert!((t.p1 - Point::new(10.0, 2.0, 0.0)).length() < 1e-9, "{:?}", t.p1);
        assert!((t.n0 - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-9);
    }

    #[test]
    fn glb_container_and_rtgl_round_trip() {
        // Build a GLB from the JSON (data URI buffer kept; no BIN chunk needed).
        let json = tiny_gltf("");
        let mut jb = json.into_bytes();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let mut glb = Vec::new();
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&((12 + 8 + jb.len()) as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&jb);
        let mesh = parse_gltf(&glb, Path::new("."), &mut no_assets, &[]).unwrap();
        assert_eq!(mesh.triangles.len(), 1);

        let mut pack = Vec::new();
        pack.extend_from_slice(RTGL_MAGIC);
        pack.extend_from_slice(&1u32.to_le_bytes());
        pack.extend_from_slice(&(glb.len() as u32).to_le_bytes());
        pack.extend_from_slice(&glb);
        pack.extend_from_slice(&1u32.to_le_bytes());
        for v in [7u32, 2, 1] {
            pack.extend_from_slice(&v.to_le_bytes());
        }
        pack.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(is_rtgl(&pack));
        let (g2, imgs) = unpack_rtgl(&pack).unwrap();
        assert_eq!(g2, glb);
        assert_eq!(imgs.len(), 1);
        assert_eq!((imgs[0].index, imgs[0].texture.width, imgs[0].texture.height), (7, 2, 1));
        assert!(unpack_rtgl(&pack[..pack.len() - 1]).is_err(), "truncated container rejected");
    }

    #[test]
    fn emission_only_when_not_texture_masked() {
        let lit = tiny_gltf("").replace(
            r#""name":"gold","#,
            r#""name":"gold","emissiveFactor":[2,2,2],"#,
        );
        let m = parse_gltf(lit.as_bytes(), Path::new("."), &mut no_assets, &[]).unwrap();
        assert!(matches!(m.triangles[0].material, Material::Emissive { .. }));
        let masked = tiny_gltf("").replace(
            r#""name":"gold","#,
            r#""name":"gold","emissiveFactor":[1,1,1],"emissiveTexture":{"index":0},"#,
        );
        let m = parse_gltf(masked.as_bytes(), Path::new("."), &mut no_assets, &[]).unwrap();
        assert!(matches!(m.triangles[0].material, Material::Metal { .. }), "masked emission ignored");
    }

    /// KHR_materials_transmission + ior + volume + dispersion -> absorbing, dispersive glass.
    #[test]
    fn glass_extensions_map_to_absorption_and_dispersion() {
        let glass = tiny_gltf("").replace(
            r#""name":"gold","#,
            r#""name":"gold","extensions":{"KHR_materials_transmission":{"transmissionFactor":1},
               "KHR_materials_ior":{"ior":1.5},
               "KHR_materials_volume":{"attenuationColor":[0.5,1.0,0.25],"attenuationDistance":2.0},
               "KHR_materials_dispersion":{"dispersion":0.5}},"#,
        );
        let m = parse_gltf(glass.as_bytes(), Path::new("."), &mut no_assets, &[]).unwrap();
        let Material::Dielectric { ior, dispersion, absorption, .. } = m.triangles[0].material else {
            panic!("expected glass, got {:?}", m.triangles[0].material);
        };
        assert!((ior - 1.5).abs() < 1e-12);
        // σa = -ln(c) / d
        let want = [0.5f64.ln() / -2.0, 0.0, 0.25f64.ln() / -2.0];
        for (a, w) in absorption.iter().zip(want) {
            assert!((*a as f64 - w).abs() < 1e-6, "{absorption:?}");
        }
        // dispersion 0.5 = 20/V -> V = 40, n_F - n_C = 0.5/40 = 0.0125.
        let dn = crate::spectral::cauchy_ior(ior, dispersion as f64, 486.13)
            - crate::spectral::cauchy_ior(ior, dispersion as f64, 656.27);
        assert!((dn - 0.0125).abs() < 1e-5, "n_F - n_C {dn}");
    }

    #[test]
    fn rejects_malformed_input() {
        assert!(parse_gltf(b"\x00\x01garbage", Path::new("."), &mut no_assets, &[]).is_err());
        let bad_index = tiny_gltf("").replace(r#""count":3,"type":"SCALAR""#, r#""count":3,"type":"SCALAR","byteOffset":4"#);
        assert!(parse_gltf(bad_index.as_bytes(), Path::new("."), &mut no_assets, &[]).is_err());
    }
}
