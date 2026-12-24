//! The scene as the shaders see it: packed geometry, materials, lights, textures and the
//! flattened BVH.

use super::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuSphere {
    pub(super) center_radius: [f32; 4],
    pub(super) albedo_param: [f32; 4],
    pub(super) mat_type: u32,
    pub(super) param2: f32,
    /// Cauchy dispersion B (dielectrics), else 0.
    pub(super) dispersion: f32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuTriGeom {
    pub(super) p0x: f32,
    pub(super) p0y: f32,
    pub(super) p0z: f32,
    pub(super) p1x: f32,
    pub(super) p1y: f32,
    pub(super) p1z: f32,
    pub(super) p2x: f32,
    pub(super) p2y: f32,
    pub(super) p2z: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuTriAttrib {
    pub(super) n0_u0: [f32; 4],
    pub(super) n1_v0: [f32; 4],
    pub(super) n2_u1: [f32; 4],
    pub(super) uv12_mat: [f32; 4],
}

/// Material record (2 vec4). The 4th word of the second vec4 is the packed bump map
/// (`NO_BUMP` unless `MaterialTable::intern` sets one) or, for dielectrics, the Cauchy
/// dispersion coefficient as f32.
pub(super) fn encode_material(m: Material, tex_id: u32, light_prob: f32) -> [[f32; 4]; 2] {
    let word4 = match m {
        Material::Dielectric { dispersion, .. } => dispersion,
        _ => f32::from_bits(NO_BUMP),
    };
    let (mat_type, albedo, param1, param2) = match m {
        Material::Lambertian { albedo } => (0u32, albedo, 0.0f32, 0.0f32),
        Material::Metal { albedo, roughness } => (1u32, albedo, roughness as f32, 0.0f32),
        // Dielectrics carry their interior absorption σa in the colour slot.
        Material::Dielectric { ior, roughness, absorption: a, .. } => (
            2u32,
            Color::new(a[0] as f64, a[1] as f64, a[2] as f64),
            ior as f32,
            roughness as f32,
        ),
        Material::Emissive { color } => (3u32, color, 0.0f32, light_prob),
    };
    [
        [albedo.x as f32, albedo.y as f32, albedo.z as f32, param1],
        [
            f32::from_bits(mat_type),
            f32::from_bits(tex_id),
            param2,
            word4,
        ],
    ]
}

impl From<&Sphere> for GpuSphere {
    fn from(s: &Sphere) -> Self {
        let dispersion = match s.material {
            Material::Dielectric { dispersion, .. } => dispersion,
            _ => 0.0,
        };
        let (mat_type, albedo, param, param2) = match s.material {
            Material::Lambertian { albedo } => (0, albedo, 0.0, 0.0),
            Material::Metal { albedo, roughness } => (1, albedo, roughness as f32, 0.0),
            Material::Dielectric { ior, roughness, absorption: a, .. } => (
                2,
                Color::new(a[0] as f64, a[1] as f64, a[2] as f64),
                ior as f32,
                roughness as f32,
            ),
            Material::Emissive { color } => (3, color, 0.0, 0.0),
        };
        Self {
            center_radius: [
                s.center.x as f32,
                s.center.y as f32,
                s.center.z as f32,
                s.radius as f32,
            ],
            albedo_param: [albedo.x as f32, albedo.y as f32, albedo.z as f32, param],
            mat_type,
            param2,
            dispersion,
            _pad2: 0,
        }
    }
}

pub(super) const MIXED_LEAF_BIT: u32 = 0x4000_0000;
pub(super) const LEAF_TRI_BIT: u32 = 0x2000_0000;
pub(super) const DIRECT_LEAF_MAX_COUNT: usize = 8;
pub(super) const DIRECT_LEAF_INDEX_LIMIT: u32 = 1 << 26;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuBvhNode {
    pub(super) left_min: [f32; 3],
    pub(super) left_child: u32,
    pub(super) left_max: [f32; 3],
    pub(super) right_child: u32,
    pub(super) right_min: [f32; 3],
    pub(super) _pad0: u32,
    pub(super) right_max: [f32; 3],
    pub(super) _pad1: u32,
}

pub(super) struct FlattenedBvh {
    pub(super) spheres: Vec<GpuSphere>,
    pub(super) tri_geoms: Vec<GpuTriGeom>,
    pub(super) tri_attribs: Vec<GpuTriAttrib>,
    pub(super) materials: Vec<[f32; 4]>,
    pub(super) lights: Vec<[f32; 4]>,
    pub(super) nodes: Vec<GpuBvhNode>,
    pub(super) bvh_indices: Vec<u32>,
    pub(super) prim_order_offset: u32,
    pub(super) root: u32,
    /// Scene triangle index -> GPU triangle index.
    pub(super) tri_order: Vec<u32>,
}

pub(super) fn encode_leaf_ref(
    prim_order: &[u32],
    start: usize,
    count: usize,
    out_leaves: &mut Vec<u32>,
) -> u32 {
    if (1..=DIRECT_LEAF_MAX_COUNT).contains(&count) {
        let slice = &prim_order[start..start + count];
        let first = slice[0];
        let is_tri = (first & PRIM_TRI_BIT) != 0;
        let base = first & !PRIM_TRI_BIT;
        if base < DIRECT_LEAF_INDEX_LIMIT
            && slice.iter().enumerate().all(|(i, &p)| {
                (p & PRIM_ALPHA_BIT) == 0
                    && ((p & PRIM_TRI_BIT) != 0) == is_tri
                    && (p & PRIM_INDEX_MASK) == base + i as u32
            })
        {
            let tri_flag = if is_tri { LEAF_TRI_BIT } else { 0 };
            return LEAF_BIT | tri_flag | (((count as u32) - 1) << 26) | base;
        }
    }
    let leaf_idx = (out_leaves.len() / 2) as u32;
    out_leaves.push(start as u32);
    out_leaves.push(count as u32);
    LEAF_BIT | MIXED_LEAF_BIT | leaf_idx
}

pub(super) fn flatten_node(
    src: &[BvhNode],
    idx: usize,
    prim_order: &[u32],
    out_nodes: &mut Vec<GpuBvhNode>,
    out_leaves: &mut Vec<u32>,
) -> (u32, [f32; 3], [f32; 3]) {
    match src[idx] {
        BvhNode::Leaf {
            bounds,
            start,
            count,
        } => {
            let leaf_ref = encode_leaf_ref(prim_order, start, count, out_leaves);
            let (lo, hi) = aabb_to_f32_conservative(bounds);
            (leaf_ref, lo, hi)
        }
        BvhNode::Inner { left, right, .. } => {
            let me = out_nodes.len();
            out_nodes.push(GpuBvhNode::zeroed());
            let (l_ref, l_min, l_max) = flatten_node(src, left, prim_order, out_nodes, out_leaves);
            let (r_ref, r_min, r_max) = flatten_node(src, right, prim_order, out_nodes, out_leaves);
            out_nodes[me] = GpuBvhNode {
                left_min: l_min,
                left_child: l_ref,
                left_max: l_max,
                right_child: r_ref,
                right_min: r_min,
                _pad0: 0,
                right_max: r_max,
                _pad1: 0,
            };
            let lo = [
                l_min[0].min(r_min[0]),
                l_min[1].min(r_min[1]),
                l_min[2].min(r_min[2]),
            ];
            let hi = [
                l_max[0].max(r_max[0]),
                l_max[1].max(r_max[1]),
                l_max[2].max(r_max[2]),
            ];
            (me as u32, lo, hi)
        }
    }
}

pub(super) fn mat_dedup_key(m: Material, tex_id: u32) -> [u64; 5] {
    match m {
        Material::Lambertian { albedo } => [
            0,
            (albedo.x as f32).to_bits() as u64,
            (albedo.y as f32).to_bits() as u64,
            (albedo.z as f32).to_bits() as u64,
            tex_id as u64,
        ],
        Material::Metal { albedo, roughness } => [
            1,
            (albedo.x as f32).to_bits() as u64,
            (albedo.y as f32).to_bits() as u64,
            (albedo.z as f32).to_bits() as u64,
            (((roughness as f32).to_bits() as u64) << 32) | (tex_id as u64),
        ],
        Material::Dielectric { ior, roughness, dispersion, absorption: a } => [
            2,
            (ior as f32).to_bits() as u64,
            (roughness as f32).to_bits() as u64,
            dispersion.to_bits() as u64 | ((a[2].to_bits() as u64) << 32),
            a[0].to_bits() as u64 | ((a[1].to_bits() as u64) << 32),
        ],
        Material::Emissive { color } => [
            3,
            (color.x as f32).to_bits() as u64,
            (color.y as f32).to_bits() as u64,
            (color.z as f32).to_bits() as u64,
            0,
        ],
    }
}

pub(super) struct MaterialTable {
    pub(super) data: Vec<[f32; 4]>,
    pub(super) map: HashMap<[u64; 5], u32>,
    /// The previous triangle's material.
    pub(super) last: Option<([u64; 5], u32)>,
    /// Packed bump word per base texture id (see `encode_bump`).
    pub(super) bumps: Vec<u32>,
}

/// No bump/normal map in a material record's 4th word.
pub const NO_BUMP: u32 = 0xFFFF_FFFF;

/// Pack a bump map into one u32 (the material record's free 4th word):
/// bit 31 = tangent-space normal map (else height map), bits 24..30 = strength * 16
/// (0..7.94), bits 0..23 = bump texture id.
pub(super) fn encode_bump(b: &crate::image::BumpMap) -> u32 {
    let kind = if b.kind == crate::image::BumpKind::Normal { 1u32 << 31 } else { 0 };
    let q = (b.strength * 16.0).round().clamp(0.0, 127.0) as u32;
    kind | (q << 24) | (b.tex as u32 & 0x00FF_FFFF)
}

impl MaterialTable {
    pub(super) fn new(texture_bumps: &[Option<crate::image::BumpMap>]) -> Self {
        Self {
            data: Vec::new(),
            map: HashMap::new(),
            last: None,
            bumps: texture_bumps
                .iter()
                .map(|b| b.as_ref().map_or(NO_BUMP, encode_bump))
                .collect(),
        }
    }

    /// Make new records from now on, even if there are equal ones.
    pub(super) fn forget(&mut self) {
        self.map.clear();
        self.last = None;
    }

    pub(super) fn intern(&mut self, a: &crate::scene::TriAttrib, light_prob: f32) -> u32 {
        if matches!(a.material, Material::Emissive { .. }) {
            let id = (self.data.len() / 2) as u32;
            let enc = encode_material(a.material, NO_TEX, light_prob);
            self.data.push(enc[0]);
            self.data.push(enc[1]);
            id
        } else {
            let key = mat_dedup_key(a.material, a.tex_id);
            // Neighbouring triangles mostly share their material.
            if let Some((_, id)) = self.last.as_ref().filter(|(k, _)| *k == key) {
                return *id;
            }
            let id = if let Some(&id) = self.map.get(&key) {
                id
            } else {
                let id = (self.data.len() / 2) as u32;
                let mut enc = encode_material(a.material, a.tex_id, 0.0);
                if !matches!(a.material, Material::Dielectric { .. }) {
                    let bump = self.bumps.get(a.tex_id as usize).copied().unwrap_or(NO_BUMP);
                    enc[1][3] = f32::from_bits(bump);
                }
                self.data.push(enc[0]);
                self.data.push(enc[1]);
                self.map.insert(key, id);
                id
            };
            self.last = Some((key, id));
            id
        }
    }
}

pub(super) fn pack_tri(
    g: &crate::scene::TriGeom,
    a: &crate::scene::TriAttrib,
    mat_id: u32,
) -> (GpuTriGeom, GpuTriAttrib) {
    (
        GpuTriGeom {
            p0x: g.p0.x as f32,
            p0y: g.p0.y as f32,
            p0z: g.p0.z as f32,
            p1x: g.p1.x as f32,
            p1y: g.p1.y as f32,
            p1z: g.p1.z as f32,
            p2x: g.p2.x as f32,
            p2y: g.p2.y as f32,
            p2z: g.p2.z as f32,
        },
        GpuTriAttrib {
            n0_u0: [a.n0.x as f32, a.n0.y as f32, a.n0.z as f32, a.uv0[0] as f32],
            n1_v0: [a.n1.x as f32, a.n1.y as f32, a.n1.z as f32, a.uv0[1] as f32],
            n2_u1: [a.n2.x as f32, a.n2.y as f32, a.n2.z as f32, a.uv1[0] as f32],
            uv12_mat: [
                a.uv1[1] as f32,
                a.uv2[0] as f32,
                a.uv2[1] as f32,
                f32::from_bits(mat_id),
            ],
        },
    )
}

pub(super) fn build_tri_light_probs(scene: &Scene) -> Vec<f32> {
    let mut probs = vec![0.0f32; scene.tri_geoms.len()];
    for l in &scene.lights {
        if (l.prim_ref & PRIM_TRI_BIT) != 0 {
            probs[(l.prim_ref & !PRIM_TRI_BIT) as usize] = l.select_prob as f32;
        }
    }
    probs
}

pub(super) fn build_gpu_lights(
    scene: &Scene,
    orig_to_gpu_sphere: &[u32],
    orig_to_gpu_tri: &[u32],
    spheres: &mut [GpuSphere],
    tri_attribs: &[GpuTriAttrib],
) -> Vec<[f32; 4]> {
    scene
        .lights
        .iter()
        .map(|l| {
            let (gpu_ref, extra) = if (l.prim_ref & PRIM_TRI_BIT) == 0 {
                let gi = orig_to_gpu_sphere[l.prim_ref as usize];
                spheres[gi as usize].param2 = l.select_prob as f32;
                (gi, 0.0f32)
            } else {
                let gti = orig_to_gpu_tri[(l.prim_ref & !PRIM_TRI_BIT) as usize];
                (gti | PRIM_TRI_BIT, tri_attribs[gti as usize].uv12_mat[3])
            };
            [
                f32::from_bits(gpu_ref),
                l.select_prob as f32,
                l.cdf as f32,
                extra,
            ]
        })
        .collect()
}

/// Flatten the scene and its BVH2 for the GPU. With `dynamic`, spheres keep their scene
/// order and stay out of the nodes: they live in the dynamic region (`DynamicRegion`).
pub(super) fn flatten_scene_bvh(scene: &Scene, dynamic: bool) -> FlattenedBvh {
    if scene.static_tris() == 0 && scene.props.is_empty() && (scene.spheres.is_empty() || dynamic) {
        let mut spheres: Vec<GpuSphere> = scene.spheres.iter().map(GpuSphere::from).collect();
        let identity: Vec<u32> = (0..spheres.len() as u32).collect();
        let lights = build_gpu_lights(scene, &identity, &[], &mut spheres, &[]);
        return FlattenedBvh {
            spheres,
            tri_geoms: Vec::new(),
            tri_attribs: Vec::new(),
            materials: Vec::new(),
            lights,
            nodes: Vec::new(),
            bvh_indices: Vec::new(),
            prim_order_offset: 0,
            root: EMPTY_CHILD,
            tri_order: Vec::new(),
        };
    }

    let owned_bvh;
    let bvh = match scene.accel() {
        Accel::Bvh2(b) if dynamic || !scene.dynamic => b,
        _ if dynamic => {
            owned_bvh = Bvh::build(&[], &[]); // nothing but props and spheres
            &owned_bvh
        }
        _ => {
            owned_bvh = Bvh::build_with_attribs(&scene.spheres, &scene.tri_geoms, &scene.tri_attribs);
            &owned_bvh
        }
    };

    let mut orig_to_gpu_sphere = vec![0u32; scene.spheres.len()];
    let mut orig_to_gpu_tri = vec![0u32; scene.tri_geoms.len()];
    let mut spheres: Vec<GpuSphere> = Vec::with_capacity(scene.spheres.len());
    let mut tri_geoms: Vec<GpuTriGeom> = Vec::with_capacity(scene.tri_geoms.len());
    let mut tri_attribs: Vec<GpuTriAttrib> = Vec::with_capacity(scene.tri_geoms.len());
    let mut mat_table = MaterialTable::new(&scene.texture_bumps);
    let mut prim_order: Vec<u32> = Vec::with_capacity(bvh.order().len());
    let tri_light_prob = build_tri_light_probs(scene);

    for &orig_ref in bvh.order() {
        if (orig_ref & PRIM_TRI_BIT) == 0 {
            let si = orig_ref as usize;
            let gpu_idx = spheres.len() as u32;
            orig_to_gpu_sphere[si] = gpu_idx;
            spheres.push(GpuSphere::from(&scene.spheres[si]));
            prim_order.push(gpu_idx);
        } else {
            let ti = (orig_ref & PRIM_INDEX_MASK) as usize;
            let alpha_bit = orig_ref & PRIM_ALPHA_BIT;
            let gpu_idx = tri_geoms.len() as u32;
            orig_to_gpu_tri[ti] = gpu_idx;
            let a = &scene.tri_attribs[ti];
            let mat_id = mat_table.intern(a, tri_light_prob[ti]);
            let (tg, ta) = pack_tri(&scene.tri_geoms[ti], a, mat_id);
            tri_geoms.push(tg);
            tri_attribs.push(ta);
            prim_order.push(gpu_idx | PRIM_TRI_BIT | alpha_bit);
        }
    }

    if dynamic {
        // Props follow the static triangles, in their own leaf order. Each has material
        // records of its own, by which the temporal denoiser recognises it.
        for p in &scene.props {
            mat_table.forget();
            for ti in p.tris.clone() {
                orig_to_gpu_tri[ti] = tri_geoms.len() as u32;
                let mat_id = mat_table.intern(&scene.tri_attribs[ti], 0.0);
                let (tg, ta) = pack_tri(&scene.tri_geoms[ti], &scene.tri_attribs[ti], mat_id);
                tri_geoms.push(tg);
                tri_attribs.push(ta);
            }
        }
        spheres = scene.spheres.iter().map(GpuSphere::from).collect();
        orig_to_gpu_sphere = (0..spheres.len() as u32).collect();
    }
    let lights = build_gpu_lights(
        scene,
        &orig_to_gpu_sphere,
        &orig_to_gpu_tri,
        &mut spheres,
        &tri_attribs,
    );

    let mut nodes = Vec::with_capacity(bvh.node_count());
    let mut leaves = Vec::new();
    let root = if bvh.node_count() == 0 {
        EMPTY_CHILD
    } else {
        flatten_node(bvh.nodes(), 0, &prim_order, &mut nodes, &mut leaves).0
    };
    let prim_order_offset = leaves.len() as u32;
    if !leaves.is_empty() {
        leaves.extend(prim_order);
    }

    FlattenedBvh {
        spheres,
        tri_geoms,
        tri_attribs,
        materials: mat_table.data,
        lights,
        nodes,
        bvh_indices: leaves,
        prim_order_offset,
        root,
        tri_order: orig_to_gpu_tri,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct HwrtSceneData {
    pub(super) spheres: Vec<GpuSphere>,
    pub(super) sphere_aabbs: Vec<[f32; 6]>,
    pub(super) tri_geoms: Vec<GpuTriGeom>,
    pub(super) tri_attribs: Vec<GpuTriAttrib>,
    pub(super) materials: Vec<[f32; 4]>,
    pub(super) lights: Vec<[f32; 4]>,
    pub(super) opaque_tri_count: u32,
    pub(super) alpha_tri_start: u32,
    pub(super) emissive_tri_start: u32,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn prepare_hwrt_scene(scene: &Scene) -> HwrtSceneData {
    let mut spheres: Vec<GpuSphere> = scene.spheres.iter().map(GpuSphere::from).collect();
    let sphere_aabbs: Vec<[f32; 6]> = scene
        .spheres
        .iter()
        .map(|s| {
            let (lo, hi) = aabb_to_f32_conservative(Aabb::of_sphere(s));
            [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
        })
        .collect();
    let orig_to_gpu_sphere: Vec<u32> = (0..scene.spheres.len() as u32).collect();

    let n_tris = scene.tri_geoms.len();
    let mut opaque_ids = Vec::new();
    let mut alpha_ids = Vec::new();
    let mut emissive_ids = Vec::new();
    for (ti, a) in scene.tri_attribs.iter().enumerate() {
        if a.has_alpha && a.tex_id != NO_TEX {
            alpha_ids.push(ti);
        } else if matches!(a.material, Material::Emissive { .. }) {
            emissive_ids.push(ti);
        } else {
            opaque_ids.push(ti);
        }
    }

    let opaque_tri_count = opaque_ids.len() as u32;
    let alpha_tri_start = opaque_tri_count;
    let emissive_tri_start = opaque_tri_count + alpha_ids.len() as u32;

    let mut orig_to_gpu_tri = vec![0u32; n_tris];
    let mut tri_geoms = Vec::with_capacity(n_tris);
    let mut tri_attribs = Vec::with_capacity(n_tris);
    let mut mat_table = MaterialTable::new(&scene.texture_bumps);
    let tri_light_prob = build_tri_light_probs(scene);

    for ti in opaque_ids
        .into_iter()
        .chain(alpha_ids)
        .chain(emissive_ids)
    {
        let gpu_idx = tri_geoms.len() as u32;
        orig_to_gpu_tri[ti] = gpu_idx;
        let a = &scene.tri_attribs[ti];
        let mat_id = mat_table.intern(a, tri_light_prob[ti]);
        let (tg, ta) = pack_tri(&scene.tri_geoms[ti], a, mat_id);
        tri_geoms.push(tg);
        tri_attribs.push(ta);
    }

    let lights = build_gpu_lights(
        scene,
        &orig_to_gpu_sphere,
        &orig_to_gpu_tri,
        &mut spheres,
        &tri_attribs,
    );

    HwrtSceneData {
        spheres,
        sphere_aabbs,
        tri_geoms,
        tri_attribs,
        materials: mat_table.data,
        lights,
        opaque_tri_count,
        alpha_tri_start,
        emissive_tri_start,
    }
}

pub(super) struct PackedAtlas {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) pixels: Vec<u8>,
    pub(super) rects: Vec<[f32; 4]>,
}

pub(super) fn pack_texture_atlas(textures: &[Texture], max_dim: u32) -> Result<PackedAtlas, String> {
    if textures.is_empty() {
        return Ok(PackedAtlas {
            width: 1,
            height: 1,
            pixels: vec![255, 255, 255, 255],
            rects: Vec::new(),
        });
    }

    let mut order: Vec<usize> = (0..textures.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(textures[i].height));

    let max_d = max_dim as usize;
    let candidates = [2048usize, 4096, 8192, max_d];
    for &aw in &candidates {
        if aw > max_d {
            continue;
        }
        let mut x = 0usize;
        let mut y = 0usize;
        let mut row_h = 0usize;
        let mut rects = vec![[0usize; 4]; textures.len()];
        let mut fits = true;

        for &ti in &order {
            let tw = textures[ti].width;
            let th = textures[ti].height;
            if tw > aw {
                fits = false;
                break;
            }
            if x + tw > aw {
                y += row_h;
                x = 0;
                row_h = 0;
            }
            if y + th > max_d {
                fits = false;
                break;
            }
            rects[ti] = [x, y, tw, th];
            x += tw;
            row_h = row_h.max(th);
        }
        let ah = (y + row_h).max(1);
        if fits && ah <= max_d {
            let mut atlas = vec![0u8; aw * ah * 4];
            let mut gpu_rects = Vec::with_capacity(textures.len());
            for (ti, r) in rects.iter().enumerate() {
                let [rx, ry, tw, th] = *r;
                let src = &textures[ti].rgba_srgb;
                for row in 0..th {
                    let s_off = row * tw * 4;
                    let d_off = ((ry + row) * aw + rx) * 4;
                    atlas[d_off..d_off + tw * 4].copy_from_slice(&src[s_off..s_off + tw * 4]);
                }
                gpu_rects.push([
                    f32::from_bits(rx as u32),
                    f32::from_bits(ry as u32),
                    f32::from_bits(tw as u32),
                    f32::from_bits(th as u32),
                ]);
            }
            return Ok(PackedAtlas {
                width: aw as u32,
                height: ah as u32,
                pixels: atlas,
                rects: gpu_rects,
            });
        }
    }

    Err(format!(
        "textures exceed GPU max_texture_dimension_2d={max_dim}"
    ))
}
