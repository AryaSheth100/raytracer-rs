//! What the renderer needs from a scene for the chosen kind of traversal: packed geometry,
//! the acceleration structure's buffers and the shader that goes with them.

use super::*;

pub(super) struct PreparedScene {
    pub(super) spheres: Vec<GpuSphere>,
    pub(super) tri_geoms: Vec<GpuTriGeom>,
    pub(super) tri_attribs: Vec<GpuTriAttrib>,
    pub(super) materials: Vec<[f32; 4]>,
    pub(super) lights: Vec<[f32; 4]>,
    /// BVH nodes and leaf lists (software traversal only).
    pub(super) nodes_buf: Option<wgpu::Buffer>,
    pub(super) bvh_indices_buf: Option<wgpu::Buffer>,
    pub(super) bvh_root: u32,
    pub(super) prim_order_offset: u32,
    pub(super) stack_size: u32,
    pub(super) shader_src: String,
    /// Boxes around the spheres and the number of opaque triangles (hardware traversal only).
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) hwrt_meta: Option<(Vec<[f32; 6]>, u32)>,
    pub(super) accel_bytes: u64,
    pub(super) accel_secs: f64,
    /// Threaded BVH: entries, and entries per ordered list.
    pub(super) threaded_size: (u32, u32),
    pub(super) dynamic_region: Option<DynamicRegion>,
}

/// A read-only storage buffer with the given pieces of data one after the other.
pub(super) fn storage_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[&[u8]],
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: data.iter().map(|d| d.len() as u64).sum(),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    });
    let mut offset = 0;
    for piece in data.iter().filter(|d| !d.is_empty()) {
        queue.write_buffer(&buf, offset, piece);
        offset += piece.len() as u64;
    }
    buf
}

fn has_alpha(scene: &Scene) -> bool {
    scene.tri_attribs.iter().any(|a| a.has_alpha && a.tex_id != NO_TEX)
}

/// For the GPU's ray tracing cores. The acceleration structures themselves are built later,
/// from the uploaded buffers.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn prepare_hardware(scene: &Scene) -> PreparedScene {
    let hw = prepare_hwrt_scene(scene);
    let wgsl_src = format!(
        "enable wgpu_ray_query;\nconst HAS_TRIS: bool = {};\nconst HAS_ALPHA: bool = {};\nconst TRACE_IN_KERNEL: bool = {};\nconst DEBUG_STAGE: u32 = {}u;\nconst ALPHA_TRI_OFFSET: u32 = {}u;\nconst ALPHA_TRI_START: u32 = {}u;\nconst EMISSIVE_TRI_START: u32 = {}u;\n{}\n{}\n{}",
        !scene.tri_geoms.is_empty(),
        has_alpha(scene),
        TRACE_IN_KERNEL.load(Ordering::Relaxed),
        DEBUG_STAGE.load(Ordering::Relaxed),
        hw.opaque_tri_count,
        hw.alpha_tri_start,
        hw.emissive_tri_start,
        include_str!("pathtracer.wgsl"),
        include_str!("traversal_hwrt.wgsl"),
        ray_count_wgsl(current_ray_count_mode())
    );
    PreparedScene {
        spheres: hw.spheres,
        tri_geoms: hw.tri_geoms,
        tri_attribs: hw.tri_attribs,
        materials: hw.materials,
        lights: hw.lights,
        nodes_buf: None,
        bvh_indices_buf: None,
        bvh_root: EMPTY_CHILD,
        prim_order_offset: 0,
        stack_size: 0,
        shader_src: wgsl_src,
        hwrt_meta: Some((hw.sphere_aabbs, hw.opaque_tri_count)),
        accel_bytes: 0,
        accel_secs: 0.0,
        threaded_size: (0, 0),
        dynamic_region: None,
    }
}

/// For traversal in the shader.
pub(super) fn prepare_software(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    traversal: TraversalMode,
) -> PreparedScene {
    #[cfg(not(target_arch = "wasm32"))]
    let started = std::time::Instant::now();
    let mut dynamic_region = None;
    let is_dynamic = scene.dynamic && traversal == TraversalMode::Threaded;
    let flat = flatten_scene_bvh(scene, is_dynamic);
    let inner_depth = gpu_bvh_inner_depth(&flat.nodes, flat.root);
    let stack_size = stack_size_for_depth(inner_depth);
    if inner_depth > stack_size {
        eprintln!(
            "warning: BVH inner depth {inner_depth} exceeds GPU traversal stack {stack_size}; \
             some far children may be skipped"
        );
    }
    let node_count = flat.nodes.len().max(1) as u32;
    // Threaded mode never reads the tree itself, only the lists made from it.
    let threaded_mode = traversal == TraversalMode::Threaded;
    let node_count = if threaded_mode { 1 } else { node_count };
    let (mut threaded, threaded_stride) = if threaded_mode {
        build_threaded_orders(&flat.nodes, flat.root, device.limits().max_storage_buffer_binding_size as usize / 2)
    } else {
        (Vec::new(), 0)
    };
    let threaded_base = node_count;
    let mut bvh_root = flat.root;
    if is_dynamic {
        if flat.root != EMPTY_CHILD && (flat.root & LEAF_BIT) != 0 {
            // A handful of triangles: a single static leaf.
            let (bmin, bmax) = tri_bounds(scene);
            threaded = vec![ThreadEntry { bmin, leaf: flat.root, bmax, miss: 1 }];
        }
        let first_entry = threaded.len() as u32;
        let max_spheres = flat.spheres.len() + DYNAMIC_SPHERE_HEADROOM;
        threaded.extend(sphere_entries(&scene.spheres, first_entry, max_spheres));
        let mut props = Vec::new();
        for p in &scene.props {
            let region = PropRegion::new(p, flat.tri_order[p.tris.start], threaded.len() as u32);
            threaded.extend(region.entries(scene, p));
            props.push(region);
        }
        // Only tested for "empty" and "single leaf" in threaded mode; it is neither.
        bvh_root = 0;
        dynamic_region = Some(DynamicRegion {
            first_entry,
            props,
            base_offset: threaded_base as u64 * 64,
            byte_offset: threaded_base as u64 * 64 + first_entry as u64 * 32,
            max_spheres,
            max_lights: flat.lights.len() + DYNAMIC_SPHERE_HEADROOM + flat.spheres.len(),
            materials: flat.materials.clone(),
            tri_material: flat.tri_attribs.iter().map(|a| a.uv12_mat[3].to_bits()).collect(),
            tri_order: flat.tri_order.clone(),
        });
    }
    let threaded_size = (threaded.len() as u32, threaded_stride);
    // The stack only exists for the other traversals.
    let stack_size = if threaded_mode { 1 } else { stack_size };
    let wgsl_src = format!(
        "const HAS_TRIS: bool = {};\nconst HAS_ALPHA: bool = {};\nconst STACK_SIZE: u32 = {}u;\nconst NODE_COUNT: u32 = {}u;\nconst TRACE_IN_KERNEL: bool = {};\nconst DEBUG_STAGE: u32 = {}u;\nconst TRAVERSAL_MODE: u32 = {}u;\nconst THREADED_BASE: u32 = {}u;\n{}\n{}\n{}",
        !scene.tri_geoms.is_empty(),
        has_alpha(scene),
        stack_size,
        node_count,
        TRACE_IN_KERNEL.load(Ordering::Relaxed),
        DEBUG_STAGE.load(Ordering::Relaxed),
        traversal as u32,
        threaded_base,
        include_str!("pathtracer.wgsl"),
        include_str!("traversal_sw.wgsl"),
        ray_count_wgsl(current_ray_count_mode())
    );
    let nodes_upload = if flat.nodes.is_empty() || threaded_mode {
        vec![GpuBvhNode::zeroed()]
    } else {
        flat.nodes
    };
    debug_assert_eq!(nodes_upload.len() as u32, threaded_base);
    // Two entries take the space of one `GpuBvhNode` (see `threaded_entry` in WGSL).
    if threaded.len() % 2 == 1 {
        threaded.push(ThreadEntry { bmin: [0.0; 3], leaf: 0, bmax: [0.0; 3], miss: u32::MAX });
    }
    let bvh_indices_upload = if flat.bvh_indices.is_empty() {
        vec![0u32; 2]
    } else {
        flat.bvh_indices
    };
    let sw_mem = (std::mem::size_of_val(&nodes_upload[..]) + std::mem::size_of_val(&threaded[..])
        + bvh_indices_upload.len() * std::mem::size_of::<u32>()) as u64;
    let nodes_buf = storage_buffer(
        device,
        queue,
        "bvh-nodes",
        &[bytemuck::cast_slice(&nodes_upload), bytemuck::cast_slice(&threaded)],
        wgpu::BufferUsages::empty(),
    );
    let bvh_indices_buf = storage_buffer(
        device,
        queue,
        "bvh-indices",
        &[bytemuck::cast_slice(&bvh_indices_upload)],
        wgpu::BufferUsages::empty(),
    );
    #[cfg(not(target_arch = "wasm32"))]
    let packing_secs = started.elapsed().as_secs_f64();
    #[cfg(target_arch = "wasm32")] // no clock
    let packing_secs = 0.0;
    PreparedScene {
        spheres: flat.spheres,
        tri_geoms: flat.tri_geoms,
        tri_attribs: flat.tri_attribs,
        materials: flat.materials,
        lights: flat.lights,
        nodes_buf: Some(nodes_buf),
        bvh_indices_buf: Some(bvh_indices_buf),
        bvh_root,
        prim_order_offset: flat.prim_order_offset,
        stack_size,
        shader_src: wgsl_src,
        #[cfg(not(target_arch = "wasm32"))]
        hwrt_meta: None,
        accel_bytes: sw_mem,
        accel_secs: scene.bvh_build_secs + packing_secs,
        threaded_size,
        dynamic_region,
    }
}
