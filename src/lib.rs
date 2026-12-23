//! Core path tracer library (CPU + optional `wgpu` GPU + interactive viewer core).

pub mod bsdf;
pub mod bvh;
pub mod denoise;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod hdr;
pub mod image;
pub mod json;
pub mod gltf;
pub mod obj;
pub mod parallel;
pub mod paths;
pub mod physics;
pub mod props;
pub mod rigid;
pub mod restir;
pub mod rng;
pub mod rtscene;
pub mod scene;
pub mod shapes;
pub mod sky;
pub mod spectral;
pub mod vec3;
pub mod viewer;
