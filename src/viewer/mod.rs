//! Interactive viewer modules: platform-independent camera, frame pacing,
//! WGSL display pass, `ViewerApp` state machine, headless runner, and `winit` glue.

pub mod camera;
pub mod pacer;

#[cfg(feature = "gpu")]
pub mod display;

#[cfg(feature = "gpu")]
pub mod app;

#[cfg(feature = "gpu")]
pub mod interact;

pub mod arrangement;

pub mod interact_geometry;

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub mod headless;

#[cfg(all(feature = "viewer", not(target_arch = "wasm32")))]
pub mod native;
