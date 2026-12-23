//! Mapping between image positions and world space for a pinhole camera.

use crate::scene::{Camera, Ray};
use crate::vec3::Point;

/// Ray through image position `(x, y)` in `[0, 1]`, y down (pinhole, no lens blur).
pub fn view_ray(cam: &Camera, x: f64, y: f64) -> Ray {
    let dir = cam.lower_left + cam.horizontal * x + cam.vertical * (1.0 - y) - cam.origin;
    Ray { origin: cam.origin, dir: dir.unit() }
}

/// Image positions `(x, y)` in `[0, 1]` (y down) of a world-space segment, clipped to the part
/// in front of the camera. `None` if all of it is behind.
pub fn project_segment(cam: &Camera, a: Point, b: Point) -> Option<[(f64, f64); 2]> {
    let centre = cam.lower_left + cam.horizontal * 0.5 + cam.vertical * 0.5 - cam.origin;
    let depth = |p: Point| (p - cam.origin).dot(centre) / centre.dot(centre);
    let (mut a, mut b) = (a, b);
    let (ka, kb) = (depth(a), depth(b));
    const NEAR: f64 = 0.01;
    if ka < NEAR && kb < NEAR {
        return None;
    }
    if ka < NEAR {
        a = a + (b - a) * ((NEAR - ka) / (kb - ka));
    } else if kb < NEAR {
        b = b + (a - b) * ((NEAR - kb) / (ka - kb));
    }
    Some([a, b].map(|p| {
        let q = (p - cam.origin) / depth(p) - centre;
        let x = 0.5 + q.dot(cam.horizontal) / cam.horizontal.dot(cam.horizontal);
        let y = 0.5 + q.dot(cam.vertical) / cam.vertical.dot(cam.vertical);
        (x, 1.0 - y)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3::Vec3;

    #[test]
    fn projection_inverts_view_ray_and_clips_behind_the_camera() {
        let cam = Camera::new(Vec3::new(1.0, 2.0, 5.0), Vec3::new(0.0, 0.5, 0.0), 40.0, 1.6, 0.0);
        for (x, y) in [(0.5, 0.5), (0.1, 0.9), (0.83, 0.27)] {
            let r = view_ray(&cam, x, y);
            let [p, q] = project_segment(&cam, r.at(3.0), r.at(9.0)).unwrap();
            for (u, v) in [p, q] {
                assert!((u - x).abs() < 1e-9 && (v - y).abs() < 1e-9);
            }
        }
        let r = view_ray(&cam, 0.4, 0.4);
        assert!(project_segment(&cam, r.at(-1.0), r.at(-3.0)).is_none());
        let [_, q] = project_segment(&cam, r.at(4.0), cam.origin - (cam.at - cam.origin)).unwrap();
        assert!(q.0.is_finite() && q.1.is_finite());
    }
}
