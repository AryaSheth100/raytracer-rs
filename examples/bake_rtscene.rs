//! Precompute the BVHs of `.rtscene` bundles, in place (used by `scripts/build_web_scenes.py`).

fn main() -> Result<(), String> {
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
        let baked = raytracer_rs::rtscene::bake_bvh(&bytes).map_err(|e| format!("{path}: {e}"))?;
        std::fs::write(&path, baked).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}
