//! Compact binary `.rtscene` (`RTS1`) bundle loader for web and offline scenes.
//!
//! Container format:
//! - 16-byte header: `"RTS1"`, `flags: u32` (`0` = zlib payload, `1` = raw payload),
//!   `uncompressed_len: u32`, `reserved: u32`.
//! - Payload (inflated via [`crate::image::inflate_zlib`] when `flags == 0`):
//!   - `json_len: u32` + UTF-8 JSON (`sky`, `env`, `env_intensity`, `exposure_ev`,
//!     `camera`, `sun`, `spheres`, `materials`)
//!   - `num_textures: u32` + `num_textures` entries of `(png_len: u32, png_bytes)`
//!   - `num_verts: u32`, `num_tris: u32`
//!   - SoA `f32` vertex arrays: `px, py, pz, nx, ny, nz, u, v` (length `num_verts` each)
//!   - SoA triangle arrays: `i0, i1, i2: [u32; num_tris]` and `mat_id: [u16; num_tris]`
//!   - optionally `"BVH1"`, `num_nodes: u32` and the BVH over the triangles without its boxes
//!     ([`crate::bvh::Bvh::topology`]); the triangles are then in its leaf order. Added by [`bake_bvh`].

use crate::bsdf::Material;
use crate::bvh::Bvh;
use crate::hdr::EnvMap;
use crate::image::{decode_png, inflate_zlib};
use crate::json::{parse_json, JsonValue};
use crate::scene::{
    parse_material_json, AccelMode, Camera, Scene, Sphere, TriAttrib, TriGeom, NO_TEX,
};
use crate::vec3::{Color, Point, Vec3};
use std::borrow::Cow;
use std::sync::Arc;

const RTS1_MAGIC: &[u8; 4] = b"RTS1";
const HEADER_LEN: usize = 16;

pub struct LoadedRtScene {
    pub scene: Scene,
    pub camera: Camera,
    pub default_env: Option<String>,
    pub env_intensity: f64,
    pub exposure_ev: f64,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "RTS1 offset overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "RTS1 truncated: needed {n} bytes at {}, len={}",
                self.pos,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "RTS1 f32 array overflow".to_string())?;
        let raw = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &c in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(c));
        }
        Ok(out)
    }

    fn read_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "RTS1 u32 array overflow".to_string())?;
        let raw = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &c in raw.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(c));
        }
        Ok(out)
    }

    fn read_u16_vec(&mut self, count: usize) -> Result<Vec<u16>, String> {
        let byte_len = count
            .checked_mul(2)
            .ok_or_else(|| "RTS1 u16 array overflow".to_string())?;
        let raw = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &c in raw.as_chunks::<2>().0 {
            out.push(u16::from_le_bytes(c));
        }
        Ok(out)
    }
}

struct BundleMaterial {
    material: Material,
    tex_id: u32,
    has_alpha: bool,
}

fn parse_bundle_material(v: &JsonValue, num_textures: usize) -> Result<BundleMaterial, String> {
    let material = parse_material_json(v)?;
    let tex_id = match v.get("tex_id") {
        Some(JsonValue::Null) | None => NO_TEX,
        Some(n) => {
            let idx = n.as_f64()? as isize;
            if idx < 0 || (idx as usize) >= num_textures {
                return Err(format!(
                    "RTS1 material tex_id {idx} out of range (num_textures={num_textures})"
                ));
            }
            idx as u32
        }
    };
    let has_alpha = v.get("has_alpha").map_or(Ok(false), |b| b.as_bool())?;
    Ok(BundleMaterial {
        material,
        tex_id,
        has_alpha: has_alpha && tex_id != NO_TEX,
    })
}

/// Parse an `.rtscene` (`RTS1`) binary bundle into a `Scene` + `Camera`.
///
/// If `env_bytes` is `Some`, it is parsed as a Radiance `.hdr` environment map and
/// attached to the scene with `env_intensity` from the bundle.
/// Check the header and decompress if needed.
fn read_payload(bytes: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    if bytes.len() < HEADER_LEN || &bytes[0..4] != RTS1_MAGIC {
        return Err("invalid RTS1 header".into());
    }
    let flags = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let uncompressed_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;

    Ok(match flags {
        0 => {
            let inflated = inflate_zlib(&bytes[HEADER_LEN..])?;
            if inflated.len() != uncompressed_len {
                return Err(format!(
                    "RTS1 uncompressed size mismatch: expected {uncompressed_len}, got {}",
                    inflated.len()
                ));
            }
            Cow::Owned(inflated)
        }
        1 => {
            let raw = &bytes[HEADER_LEN..];
            if raw.len() != uncompressed_len {
                return Err(format!(
                    "RTS1 raw payload size mismatch: expected {uncompressed_len}, got {}",
                    raw.len()
                ));
            }
            Cow::Borrowed(raw)
        }
        other => return Err(format!("unsupported RTS1 flags {other}")),
    })
}

fn is_degenerate(p0: Point, p1: Point, p2: Point) -> bool {
    let cross = (p1 - p0).cross(p2 - p0);
    cross.dot(cross) <= 1e-30
}

const BVH_TAG: &[u8; 4] = b"BVH1";

/// Build the BVH now, so that loading doesn't have to: sorts the triangles into its leaf
/// order and appends its topology. Returns an uncompressed bundle.
pub fn bake_bvh(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let payload = read_payload(bytes)?;
    let mut cur = Cursor::new(&payload);
    let json_len = cur.read_u32()? as usize;
    cur.read_bytes(json_len)?;
    for _ in 0..cur.read_u32()? {
        let png_len = cur.read_u32()? as usize;
        cur.read_bytes(png_len)?;
    }
    let mesh_start = cur.pos;
    let (num_verts, num_tris) = (cur.read_u32()? as usize, cur.read_u32()? as usize);
    let columns = (0..8).map(|_| cur.read_f32_vec(num_verts)).collect::<Result<Vec<_>, _>>()?;
    let corners = (0..3).map(|_| cur.read_u32_vec(num_tris)).collect::<Result<Vec<_>, _>>()?;
    let mat_ids = cur.read_u16_vec(num_tris)?;
    let position = |i: u32| -> Result<Point, String> {
        let i = i as usize;
        if i >= num_verts {
            return Err(format!("RTS1 vertex index {i} out of range"));
        }
        Ok(Point::new(columns[0][i] as f64, columns[1][i] as f64, columns[2][i] as f64))
    };
    let mut geoms = Vec::with_capacity(num_tris);
    let mut kept = Vec::with_capacity(num_tris);
    for t in 0..num_tris {
        let (p0, p1, p2) = (position(corners[0][t])?, position(corners[1][t])?, position(corners[2][t])?);
        if !is_degenerate(p0, p1, p2) {
            geoms.push(TriGeom { p0, p1, p2 });
            kept.push(t);
        }
    }
    let bvh = Bvh::build(&[], &geoms);
    let topology = bvh.topology().ok_or("BVH has an oversized leaf")?;
    let order: Vec<usize> = bvh.order().iter().map(|r| kept[(r & crate::bvh::PRIM_INDEX_MASK) as usize]).collect();

    // Number the vertices in the order they are now used, which also compresses better.
    let mut new_index = vec![u32::MAX; num_verts];
    let mut old_index = Vec::with_capacity(num_verts);
    let mut new_corners = [const { Vec::new() }; 3];
    for &t in &order {
        for (k, out) in new_corners.iter_mut().enumerate() {
            let old = corners[k][t] as usize;
            if new_index[old] == u32::MAX {
                new_index[old] = old_index.len() as u32;
                old_index.push(old);
            }
            out.push(new_index[old]);
        }
    }

    let mut out = Vec::with_capacity(HEADER_LEN + payload.len() + topology.len());
    out.extend_from_slice(&[0; HEADER_LEN]);
    out.extend_from_slice(&payload[..mesh_start]);
    out.extend_from_slice(&(old_index.len() as u32).to_le_bytes());
    out.extend_from_slice(&(order.len() as u32).to_le_bytes());
    for column in &columns {
        out.extend(old_index.iter().flat_map(|&i| column[i].to_le_bytes()));
    }
    for corner in &new_corners {
        out.extend(corner.iter().flat_map(|i| i.to_le_bytes()));
    }
    out.extend(order.iter().flat_map(|&t| mat_ids[t].to_le_bytes()));
    out.extend_from_slice(BVH_TAG);
    out.extend_from_slice(&(topology.len() as u32).to_le_bytes());
    out.extend_from_slice(&topology);
    let len = (out.len() - HEADER_LEN) as u32;
    out[..4].copy_from_slice(RTS1_MAGIC);
    out[4..8].copy_from_slice(&1u32.to_le_bytes());
    out[8..12].copy_from_slice(&len.to_le_bytes());
    Ok(out)
}

pub fn load_rtscene_from_bytes(
    bytes: &[u8],
    aspect: f64,
    accel: AccelMode,
    env_bytes: Option<&[u8]>,
) -> Result<LoadedRtScene, String> {
    let payload = read_payload(bytes)?;
    let mut cur = Cursor::new(&payload);
    let json_len = cur.read_u32()? as usize;
    let json_bytes = cur.read_bytes(json_len)?;
    let json_text =
        std::str::from_utf8(json_bytes).map_err(|e| format!("invalid RTS1 UTF-8 JSON: {e}"))?;
    let root = parse_json(json_text)?;

    let sky = root.get("sky").map_or(Ok(true), |v| v.as_bool())?;
    let env_intensity = root
        .get("env_intensity")
        .map_or(Ok(1.0), |v| v.as_f64())?;
    let exposure_ev = root
        .get("exposure_ev")
        .map_or(Ok(0.0), |v| v.as_f64())?;
    let default_env = match root.get("env") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_str()?.to_string()),
    };

    let cam_obj = root.get("camera").ok_or("RTS1 JSON missing 'camera'")?;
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
        if !matches!(sun, JsonValue::Null) {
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
    }

    let num_textures = cur.read_u32()? as usize;
    let mut textures = Vec::with_capacity(num_textures);
    let mut texture_paths = Vec::with_capacity(num_textures);
    for idx in 0..num_textures {
        let png_len = cur.read_u32()? as usize;
        let png_bytes = cur.read_bytes(png_len)?;
        textures.push(decode_png(png_bytes)?);
        texture_paths.push(format!("rtscene_tex_{idx}.png"));
    }

    let mut materials = Vec::new();
    if let Some(mat_arr) = root.get("materials") {
        for item in mat_arr.as_array()? {
            materials.push(parse_bundle_material(item, num_textures)?);
        }
    }

    let num_verts = cur.read_u32()? as usize;
    let num_tris = cur.read_u32()? as usize;
    let px = cur.read_f32_vec(num_verts)?;
    let py = cur.read_f32_vec(num_verts)?;
    let pz = cur.read_f32_vec(num_verts)?;
    let nx = cur.read_f32_vec(num_verts)?;
    let ny = cur.read_f32_vec(num_verts)?;
    let nz = cur.read_f32_vec(num_verts)?;
    let u = cur.read_f32_vec(num_verts)?;
    let v = cur.read_f32_vec(num_verts)?;

    let i0s = cur.read_u32_vec(num_tris)?;
    let i1s = cur.read_u32_vec(num_tris)?;
    let i2s = cur.read_u32_vec(num_tris)?;
    let mat_ids = cur.read_u16_vec(num_tris)?;

    let mut positions = Vec::with_capacity(num_verts);
    let mut normals = Vec::with_capacity(num_verts);
    for k in 0..num_verts {
        positions.push(Point::new(px[k] as f64, py[k] as f64, pz[k] as f64));
        let n = Vec3::new(nx[k] as f64, ny[k] as f64, nz[k] as f64);
        let l2 = n.dot(n);
        normals.push(if l2 > 1e-24 {
            n / l2.sqrt()
        } else {
            Vec3::default()
        });
    }

    let mut tri_geoms = Vec::with_capacity(num_tris);
    let mut tri_attribs = Vec::with_capacity(num_tris);
    for t in 0..num_tris {
        let i0 = i0s[t] as usize;
        let i1 = i1s[t] as usize;
        let i2 = i2s[t] as usize;
        let mid = mat_ids[t] as usize;
        if i0 >= num_verts || i1 >= num_verts || i2 >= num_verts {
            return Err(format!(
                "RTS1 triangle {t} vertex index out of range ({i0}, {i1}, {i2} >= {num_verts})"
            ));
        }
        let mat = materials.get(mid).ok_or_else(|| {
            format!(
                "RTS1 triangle {t} material index {mid} out of range (materials={})",
                materials.len()
            )
        })?;
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        if is_degenerate(p0, p1, p2) {
            continue;
        }
        tri_geoms.push(TriGeom { p0, p1, p2 });
        tri_attribs.push(TriAttrib {
            n0: normals[i0],
            n1: normals[i1],
            n2: normals[i2],
            uv0: [u[i0] as f64, v[i0] as f64],
            uv1: [u[i1] as f64, v[i1] as f64],
            uv2: [u[i2] as f64, v[i2] as f64],
            material: mat.material,
            tex_id: mat.tex_id,
            has_alpha: mat.has_alpha,
        });
    }

    let mut topology = None;
    if tri_geoms.len() == num_tris && cur.read_bytes(4).is_ok_and(|tag| tag == BVH_TAG) {
        let num_nodes = cur.read_u32()? as usize;
        topology = Some(cur.read_bytes(num_nodes)?.to_vec());
    }
    let mut scene = Scene::with_sorted_prims(
        spheres,
        tri_geoms,
        tri_attribs,
        textures,
        texture_paths,
        sky,
        accel,
        topology,
    );
    if let Some(hdr) = env_bytes {
        let env = Arc::new(EnvMap::parse_hdr(hdr)?);
        scene = scene.with_env(Some(env), env_intensity);
    }

    Ok(LoadedRtScene {
        scene,
        camera,
        default_env,
        env_intensity,
        exposure_ev,
    })
}

/// Write an uncompressed (`flags = 1`) `RTS1` bundle for testing or tooling.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_raw_rtscene_for_test(
    json_str: &str,
    png_textures: &[&[u8]],
    verts: &[([f32; 3], [f32; 3], [f32; 2])],
    tris: &[([u32; 3], u16)],
) -> Vec<u8> {
    let mut payload = Vec::new();
    let jb = json_str.as_bytes();
    payload.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    payload.extend_from_slice(jb);
    payload.extend_from_slice(&(png_textures.len() as u32).to_le_bytes());
    for png in png_textures {
        payload.extend_from_slice(&(png.len() as u32).to_le_bytes());
        payload.extend_from_slice(png);
    }
    payload.extend_from_slice(&(verts.len() as u32).to_le_bytes());
    payload.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for idx in 0..3 {
        for (p, _, _) in verts {
            payload.extend_from_slice(&p[idx].to_le_bytes());
        }
    }
    for idx in 0..3 {
        for (_, n, _) in verts {
            payload.extend_from_slice(&n[idx].to_le_bytes());
        }
    }
    for idx in 0..2 {
        for (_, _, uv) in verts {
            payload.extend_from_slice(&uv[idx].to_le_bytes());
        }
    }
    for idx in 0..3 {
        for (ti, _) in tris {
            payload.extend_from_slice(&ti[idx].to_le_bytes());
        }
    }
    for (_, mid) in tris {
        payload.extend_from_slice(&mid.to_le_bytes());
    }

    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(RTS1_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes()); // raw flags
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::load_scene_from_bytes;
    use std::path::Path;

    fn make_2x2_rgba_png() -> Vec<u8> {
        // Valid 2x2 RGBA PNG compressed with zlib stored block (DEFLATE btype=0)
        fn crc32(data: &[u8]) -> u32 {
            let mut c = 0xffff_ffffu32;
            for &b in data {
                c ^= b as u32;
                for _ in 0..8 {
                    let m = (c & 1).wrapping_neg();
                    c = (c >> 1) ^ (0xedb8_8320 & m);
                }
            }
            !c
        }
        fn chunk(tag: &[u8; 4], body: &[u8], out: &mut Vec<u8>) {
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(body);
            let mut c_in = Vec::with_capacity(4 + body.len());
            c_in.extend_from_slice(tag);
            c_in.extend_from_slice(body);
            out.extend_from_slice(&crc32(&c_in).to_be_bytes());
        }
        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        chunk(b"IHDR", &ihdr, &mut png);

        // Raw scanlines: filter=0 + 2*4 bytes per row
        let raw = vec![
            0, 220, 40, 40, 255, 40, 220, 40, 255, // row 0
            0, 40, 40, 220, 255, 220, 220, 40, 0, // row 1 (alpha=0 on last px)
        ];
        let mut zlib = vec![0x78, 0x01, 0x01]; // CMF/FLG, BFINAL=1 BTYPE=0
        let len = raw.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw);
        // Adler32
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in &raw {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        chunk(b"IDAT", &zlib, &mut png);
        chunk(b"IEND", &[], &mut png);
        png
    }

    #[test]
    fn rtscene_roundtrip_matches_native_obj_loader() {
        let png = make_2x2_rgba_png();
        let obj = b"\
mtllib test.mtl\n\
usemtl tex_mat\n\
v 0 0 0\n\
v 1 0 0\n\
v 1 1 0\n\
v 0 1 0\n\
vt 0 0\n\
vt 1 0\n\
vt 1 1\n\
vt 0 1\n\
vn 0 0 1\n\
f 1/1/1 2/2/1 3/3/1\n\
usemtl gold_mat\n\
f 1/1/1 3/3/1 4/4/1\n";
        let mtl = b"\
newmtl tex_mat\n\
Kd 1 1 1\n\
map_Kd tex.png\n\
newmtl gold_mat\n\
Kd 0.0 0.0 0.0\n\
Ks 0.9 0.7 0.3\n\
Ns 100\n\
illum 3\n";

        let scene_json = r#"{
            "sky": true,
            "exposure_ev": -0.25,
            "camera": { "from": [0.5, 0.5, 3.0], "at": [0.5, 0.5, 0.0], "vfov": 45.0, "aperture": 0.0 },
            "sun": { "dir": [0.2, 1.0, 0.3], "color": [500.0, 480.0, 420.0], "distance": 10000.0, "radius_deg": 0.5 },
            "meshes": [{ "obj": "mesh.obj" }]
        }"#;

        let native = load_scene_from_bytes(scene_json, Path::new("."), 16.0 / 9.0, AccelMode::Bvh2, |p| {
            let s = p.to_string_lossy();
            if s.ends_with("mesh.obj") {
                Ok(Some(obj.to_vec()))
            } else if s.ends_with("test.mtl") {
                Ok(Some(mtl.to_vec()))
            } else if s.ends_with("tex.png") {
                Ok(Some(png.clone()))
            } else {
                Ok(None)
            }
        })
        .unwrap();

        let bundle_json = r#"{
            "sky": true,
            "env": null,
            "env_intensity": 1.0,
            "exposure_ev": -0.25,
            "camera": { "from": [0.5, 0.5, 3.0], "at": [0.5, 0.5, 0.0], "vfov": 45.0, "aperture": 0.0 },
            "sun": { "dir": [0.2, 1.0, 0.3], "color": [500.0, 480.0, 420.0], "distance": 10000.0, "radius_deg": 0.5 },
            "spheres": [],
            "materials": [
                { "type": "lambertian", "albedo": [1.0, 1.0, 1.0], "tex_id": 0, "has_alpha": true },
                { "type": "metal", "albedo": [0.9, 0.7, 0.3], "roughness": 0.3742031646082124, "tex_id": null, "has_alpha": false }
            ]
        }"#;

        let verts = [
            ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            ([1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
        ];
        let tris = [([0, 1, 2], 0u16), ([0, 2, 3], 1u16)];
        let bundle = encode_raw_rtscene_for_test(bundle_json, &[&png], &verts, &tris);
        let rt = load_rtscene_from_bytes(&bundle, 16.0 / 9.0, AccelMode::Bvh2, None).unwrap();

        assert_eq!(rt.scene.tri_geoms.len(), native.scene.tri_geoms.len());
        assert_eq!(rt.scene.spheres.len(), native.scene.spheres.len());
        assert_eq!(rt.scene.textures.len(), native.scene.textures.len());
        assert_eq!(rt.scene.textures[0].width, native.scene.textures[0].width);
        assert_eq!(rt.scene.textures[0].height, native.scene.textures[0].height);
        assert_eq!(
            rt.scene.textures[0].rgba_srgb,
            native.scene.textures[0].rgba_srgb
        );
        assert!((rt.exposure_ev - (-0.25)).abs() < 1e-12);
        let rt_tex_tri = rt
            .scene
            .tri_attribs
            .iter()
            .find(|a| a.tex_id != NO_TEX)
            .expect("rtscene missing textured triangle");
        let nat_tex_tri = native
            .scene
            .tri_attribs
            .iter()
            .find(|a| a.tex_id != NO_TEX)
            .expect("native missing textured triangle");
        assert_eq!(rt_tex_tri.has_alpha, nat_tex_tri.has_alpha);
        assert!(rt_tex_tri.has_alpha);

        let rt_metal = rt
            .scene
            .tri_attribs
            .iter()
            .find(|a| matches!(a.material, Material::Metal { .. }))
            .expect("rtscene missing metal triangle");
        let nat_metal = native
            .scene
            .tri_attribs
            .iter()
            .find(|a| matches!(a.material, Material::Metal { .. }))
            .expect("native missing metal triangle");
        match (rt_metal.material, nat_metal.material) {
            (
                Material::Metal {
                    albedo: a1,
                    roughness: r1,
                },
                Material::Metal {
                    albedo: a2,
                    roughness: r2,
                },
            ) => {
                assert!((a1 - a2).length() < 1e-12);
                assert!((r1 - r2).abs() < 1e-12);
            }
            other => panic!("unexpected material mismatch: {other:?}"),
        }

        // Baking the BVH keeps the content (the triangle order may differ).
        let baked = load_rtscene_from_bytes(&bake_bvh(&bundle).unwrap(), 16.0 / 9.0, AccelMode::Bvh2, None).unwrap();
        let content = |s: &Scene| {
            let mut tris: Vec<String> =
                s.tri_geoms.iter().zip(&s.tri_attribs).map(|(g, a)| format!("{g:?} {a:?}")).collect();
            tris.sort();
            tris
        };
        assert_eq!(content(&baked.scene), content(&rt.scene));
        assert_eq!(baked.scene.textures[0].rgba_srgb, rt.scene.textures[0].rgba_srgb);

        // Corrupt bytes rejected cleanly
        assert!(load_rtscene_from_bytes(&bundle[..bundle.len() - 2], 1.77, AccelMode::Bvh2, None).is_err());
        assert!(load_rtscene_from_bytes(b"NOPE123456789012", 1.77, AccelMode::Bvh2, None).is_err());
    }
}
