//! Platform-independent camera controller and input -> action mapping.

use crate::scene::{Camera, Integrator};
use crate::vec3::{Point, Vec3};

const MAX_PITCH_RAD: f64 = 89.0 * std::f64::consts::PI / 180.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    W,
    A,
    S,
    D,
    Q,
    E,
    O,
    F,
    T,
    L,
    Key1,
    Key2,
    Key3,
    Plus,
    Minus,
    BracketLeft,
    BracketRight,
    P,
    R,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViewerAction {
    ToggleOrbit,
    ToggleDenoiser,
    ToggleTemporal,
    ToggleRestir,
    SetIntegrator(Integrator),
    AdjustExposure(f64),
    AdjustAperture(f64),
    SaveScreenshot,
    Reset,
    AdjustMoveSpeed(f64),
    MouseDrag { dx: f64, dy: f64 },
}

/// Tracks continuous movement keys and mouse-drag state.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub up: bool,
    pub down: bool,
    pub mouse_dragging: bool,
    pub last_cursor: Option<(f64, f64)>,
}

impl InputState {
    pub fn on_key(&mut self, key: Key, pressed: bool) -> Option<ViewerAction> {
        match key {
            Key::W => {
                self.forward = pressed;
                None
            }
            Key::S => {
                self.backward = pressed;
                None
            }
            Key::A => {
                self.left = pressed;
                None
            }
            Key::D => {
                self.right = pressed;
                None
            }
            Key::E => {
                self.up = pressed;
                None
            }
            Key::Q => {
                self.down = pressed;
                None
            }
            Key::O if pressed => Some(ViewerAction::ToggleOrbit),
            Key::F if pressed => Some(ViewerAction::ToggleDenoiser),
            Key::T if pressed => Some(ViewerAction::ToggleTemporal),
            Key::L if pressed => Some(ViewerAction::ToggleRestir),
            Key::Key1 if pressed => Some(ViewerAction::SetIntegrator(Integrator::Naive)),
            Key::Key2 if pressed => Some(ViewerAction::SetIntegrator(Integrator::Nee)),
            Key::Key3 if pressed => Some(ViewerAction::SetIntegrator(Integrator::Mis)),
            Key::Plus if pressed => Some(ViewerAction::AdjustExposure(0.25)),
            Key::Minus if pressed => Some(ViewerAction::AdjustExposure(-0.25)),
            Key::BracketRight if pressed => Some(ViewerAction::AdjustAperture(1.0)),
            Key::BracketLeft if pressed => Some(ViewerAction::AdjustAperture(-1.0)),
            Key::P if pressed => Some(ViewerAction::SaveScreenshot),
            Key::R if pressed => Some(ViewerAction::Reset),
            _ => None,
        }
    }

    pub fn on_mouse_button(&mut self, button: MouseButton, pressed: bool) {
        if matches!(button, MouseButton::Left | MouseButton::Right) {
            self.mouse_dragging = pressed;
            if !pressed {
                self.last_cursor = None;
            }
        }
    }

    pub fn on_cursor_moved(&mut self, x: f64, y: f64) -> Option<ViewerAction> {
        let prev = self.last_cursor;
        self.last_cursor = Some((x, y));
        if self.mouse_dragging {
            if let Some((px, py)) = prev {
                let dx = x - px;
                let dy = y - py;
                if dx != 0.0 || dy != 0.0 {
                    return Some(ViewerAction::MouseDrag { dx, dy });
                }
            }
        }
        None
    }

    pub fn on_scroll(&self, delta_lines: f64) -> Option<ViewerAction> {
        if delta_lines != 0.0 {
            Some(ViewerAction::AdjustMoveSpeed(delta_lines))
        } else {
            None
        }
    }

    pub fn has_movement(&self) -> bool {
        self.forward || self.backward || self.left || self.right || self.up || self.down
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

/// Fly + orbit camera controller over `Camera`.
#[derive(Clone, Debug)]
pub struct CameraController {
    initial_from: Point,
    initial_at: Point,
    initial_vfov: f64,
    initial_aperture: f64,
    initial_aspect: f64,

    pub position: Point,
    pub target: Point,
    pub yaw: f64,
    pub pitch: f64,
    pub orbit_distance: f64,
    pub vfov_deg: f64,
    pub aspect: f64,
    pub aperture: f64,
    pub move_speed: f64,
    pub look_sensitivity: f64,
    pub orbit_mode: bool,
}

impl CameraController {
    pub fn from_camera(cam: &Camera) -> Self {
        let delta = cam.at - cam.origin;
        let orbit_distance = delta.length().max(0.01);
        let forward = delta / orbit_distance;
        let pitch = forward.y.clamp(-1.0, 1.0).asin().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        let yaw = forward.z.atan2(forward.x);
        let move_speed = (orbit_distance * 0.25).clamp(0.5, 500.0);

        Self {
            initial_from: cam.origin,
            initial_at: cam.at,
            initial_vfov: cam.vfov_deg,
            initial_aperture: cam.aperture,
            initial_aspect: cam.aspect,
            position: cam.origin,
            target: cam.at,
            yaw,
            pitch,
            orbit_distance,
            vfov_deg: cam.vfov_deg,
            aspect: cam.aspect,
            aperture: cam.aperture,
            move_speed,
            look_sensitivity: 0.003,
            orbit_mode: false,
        }
    }

    pub fn forward(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(cp * self.yaw.cos(), self.pitch.sin(), cp * self.yaw.sin()).unit()
    }

    pub fn right(&self) -> Vec3 {
        let r = self.forward().cross(Vec3::new(0.0, 1.0, 0.0));
        let len2 = r.dot(r);
        if len2 > 1e-12 {
            r / len2.sqrt()
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        }
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).unit()
    }

    pub fn to_camera(&self) -> Camera {
        let at = if self.orbit_mode {
            self.target
        } else {
            self.position + self.forward() * self.orbit_distance
        };
        Camera::new(self.position, at, self.vfov_deg, self.aspect, self.aperture)
    }

    pub fn set_aspect(&mut self, aspect: f64) -> bool {
        if aspect > 0.0 && (self.aspect - aspect).abs() > 1e-9 {
            self.aspect = aspect;
            true
        } else {
            false
        }
    }

    /// Set camera pose directly from `(from, at)` (used by scripted flythroughs).
    pub fn set_pose(&mut self, from: Point, at: Point) -> bool {
        let delta = at - from;
        let dist = delta.length().max(0.01);
        let fwd = delta / dist;
        let new_pitch = fwd.y.clamp(-1.0, 1.0).asin().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        let new_yaw = fwd.z.atan2(fwd.x);
        let changed = (self.position - from).length() > 1e-9
            || (self.target - at).length() > 1e-9
            || (self.yaw - new_yaw).abs() > 1e-9
            || (self.pitch - new_pitch).abs() > 1e-9;
        self.position = from;
        self.target = at;
        self.orbit_distance = dist;
        self.yaw = new_yaw;
        self.pitch = new_pitch;
        changed
    }

    pub fn apply_mouse_drag(&mut self, dx: f64, dy: f64) -> bool {
        if dx == 0.0 && dy == 0.0 {
            return false;
        }
        self.yaw += dx * self.look_sensitivity;
        self.pitch = (self.pitch - dy * self.look_sensitivity).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        let fwd = self.forward();
        if self.orbit_mode {
            self.position = self.target - fwd * self.orbit_distance;
        } else {
            self.target = self.position + fwd * self.orbit_distance;
        }
        true
    }

    pub fn apply_movement(&mut self, input: &InputState, dt_secs: f64) -> bool {
        if !input.has_movement() || dt_secs <= 0.0 {
            return false;
        }
        let fwd_axis = (i32::from(input.forward) - i32::from(input.backward)) as f64;
        let right_axis = (i32::from(input.right) - i32::from(input.left)) as f64;
        let up_axis = (i32::from(input.up) - i32::from(input.down)) as f64;

        if fwd_axis == 0.0 && right_axis == 0.0 && up_axis == 0.0 {
            return false;
        }

        let step = self.move_speed * dt_secs;
        let fwd = self.forward();
        let right = self.right();

        if self.orbit_mode {
            if fwd_axis != 0.0 {
                self.orbit_distance = (self.orbit_distance - fwd_axis * step).max(0.05);
            }
            let pan = right * (right_axis * step) + self.up() * (up_axis * step);
            self.target += pan;
            self.position = self.target - fwd * self.orbit_distance;
        } else {
            let delta =
                fwd * (fwd_axis * step) + right * (right_axis * step) + Vec3::new(0.0, up_axis * step, 0.0);
            self.position += delta;
            self.target = self.position + fwd * self.orbit_distance;
        }
        true
    }

    pub fn adjust_move_speed(&mut self, scroll_lines: f64) {
        self.move_speed = (self.move_speed * 1.15f64.powf(scroll_lines)).clamp(0.05, 5000.0);
    }

    pub fn adjust_aperture(&mut self, direction: f64) -> bool {
        let step = (self.orbit_distance * 0.005).clamp(0.01, 2.0);
        let max_ap = self.orbit_distance * 0.25;
        let mut next = (self.aperture + direction * step).clamp(0.0, max_ap);
        if next < 1e-4 {
            next = 0.0;
        }
        let changed = (next - self.aperture).abs() > 1e-9;
        self.aperture = next;
        changed
    }

    /// Serializable camera pose and lens (used for shareable links):
    /// `[pos.x, pos.y, pos.z, yaw, pitch, focus_distance, vfov_deg, aperture, orbit_mode]`.
    pub fn state(&self) -> [f64; 9] {
        [
            self.position.x,
            self.position.y,
            self.position.z,
            self.yaw,
            self.pitch,
            self.orbit_distance,
            self.vfov_deg,
            self.aperture,
            if self.orbit_mode { 1.0 } else { 0.0 },
        ]
    }

    /// Restore a state produced by [`Self::state`]. Invalid input (wrong length, non-finite
    /// values) is ignored and returns `false`; otherwise returns `true`.
    pub fn set_state(&mut self, s: &[f64]) -> bool {
        if s.len() < 9 || s.iter().take(9).any(|v| !v.is_finite()) {
            return false;
        }
        self.position = Point::new(s[0], s[1], s[2]);
        self.yaw = s[3];
        self.pitch = s[4].clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        self.orbit_distance = s[5].clamp(1e-3, 1e7);
        self.vfov_deg = s[6].clamp(1.0, 170.0);
        self.aperture = s[7].clamp(0.0, self.orbit_distance);
        self.orbit_mode = s[8] >= 0.5;
        self.target = self.position + self.forward() * self.orbit_distance;
        true
    }

    /// Distance of the plane in perfect focus (the thin-lens camera focuses at the
    /// look-at distance). Keeps the view direction; in orbit mode the orbit centre moves to
    /// the new focus point.
    pub fn set_focus_distance(&mut self, distance: f64) -> bool {
        if !distance.is_finite() || distance <= 0.0 {
            return false;
        }
        let d = distance.clamp(1e-3, 1e7);
        let changed = (d - self.orbit_distance).abs() > 1e-9 * d.max(1.0);
        self.orbit_distance = d;
        self.target = self.position + self.forward() * d;
        changed
    }

    /// Convert a distance measured along the primary ray through pixel `(x, y)` of a
    /// `width` x `height` image into the axial depth the thin-lens focus plane uses
    /// (distance along the view direction). Off-centre pixels have longer rays, so
    /// focusing on the ray distance would put the focal plane behind the clicked point.
    pub fn ray_distance_to_focus_depth(&self, distance: f64, x: u32, y: u32, width: u32, height: u32) -> f64 {
        let cam = self.to_camera();
        let s = (x as f64 + 0.5) / width.max(1) as f64;
        let t = (height as f64 - 1.0 - y as f64 + 0.5) / height.max(1) as f64;
        let dir = (cam.lower_left + cam.horizontal * s + cam.vertical * t - cam.origin).unit();
        let fwd = (cam.at - cam.origin).unit();
        distance * dir.dot(fwd).max(0.0)
    }

    /// Lens diameter in world units (0 = pinhole, everything sharp).
    pub fn set_aperture(&mut self, aperture: f64) -> bool {
        if !aperture.is_finite() {
            return false;
        }
        let a = aperture.clamp(0.0, self.orbit_distance);
        let changed = (a - self.aperture).abs() > 1e-12;
        self.aperture = a;
        changed
    }

    pub fn toggle_orbit(&mut self) -> bool {
        if !self.orbit_mode {
            self.target = self.position + self.forward() * self.orbit_distance;
        }
        self.orbit_mode = !self.orbit_mode;
        self.orbit_mode
    }

    pub fn reset(&mut self) {
        let cam = Camera::new(
            self.initial_from,
            self.initial_at,
            self.initial_vfov,
            self.aspect,
            self.initial_aperture,
        );
        let cur_aspect = self.aspect;
        let init_aspect = self.initial_aspect;
        *self = Self::from_camera(&cam);
        self.initial_aspect = init_aspect;
        self.aspect = cur_aspect;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_state_round_trips_and_rejects_garbage() {
        let cam = Camera::new(Point::new(1.0, 2.0, 3.0), Point::new(4.0, 1.0, -2.0), 40.0, 1.5, 0.1);
        let mut a = CameraController::from_camera(&cam);
        a.orbit_mode = true;
        let st = a.state();
        let mut b = CameraController::from_camera(&Camera::new(
            Point::new(0.0, 0.0, 0.0),
            Point::new(0.0, 0.0, -1.0),
            60.0,
            1.5,
            0.0,
        ));
        assert!(b.set_state(&st));
        assert_eq!(b.state(), st);
        let (ca, cb) = (a.to_camera(), b.to_camera());
        assert!((ca.origin - cb.origin).length() < 1e-9 && (ca.at - cb.at).length() < 1e-9);
        assert!(!b.set_state(&[1.0, 2.0]));
        assert!(!b.set_state(&[f64::NAN; 9]));
        assert_eq!(b.state(), st, "invalid input leaves the camera unchanged");
    }

    #[test]
    fn focus_distance_moves_focal_plane_not_view() {
        let cam = Camera::new(Point::new(0.0, 1.0, 5.0), Point::new(0.0, 1.0, 0.0), 40.0, 1.0, 0.2);
        let mut c = CameraController::from_camera(&cam);
        let fwd = c.forward();
        assert!(c.set_focus_distance(2.0));
        assert!((c.to_camera().at - (Point::new(0.0, 1.0, 5.0) + fwd * 2.0)).length() < 1e-9);
        assert!((c.forward() - fwd).length() < 1e-12, "view direction unchanged");
        assert!(!c.set_focus_distance(-1.0) && !c.set_focus_distance(f64::NAN));
        assert!(c.set_aperture(0.05) && (c.aperture - 0.05).abs() < 1e-12);
        assert!(c.set_aperture(100.0) && c.aperture <= c.orbit_distance, "aperture clamped");
    }

    #[test]
    fn ray_distance_converts_to_axial_focus_depth() {
        let cam = Camera::new(Point::new(0.0, 0.0, 0.0), Point::new(0.0, 0.0, -5.0), 60.0, 1.0, 0.0);
        let c = CameraController::from_camera(&cam);
        // Centre pixel of an odd-sized image: ray is the optical axis, depth unchanged.
        assert!((c.ray_distance_to_focus_depth(4.0, 50, 50, 101, 101) - 4.0).abs() < 1e-9);
        // Corner pixel: axial depth = distance * cos(angle to the axis) < distance.
        let corner = c.ray_distance_to_focus_depth(4.0, 0, 0, 101, 101);
        let half = (30.0f64).to_radians().tan();
        let expected = 4.0 / (1.0 + 2.0 * (half * 100.0 / 101.0).powi(2)).sqrt();
        assert!((corner - expected).abs() < 1e-6, "{corner} vs {expected}");
    }

    #[test]
    fn camera_controller_preserves_initial_pose() {
        let cam = Camera::new(
            Point::new(-10.0, 3.0, 4.0),
            Point::new(1.0, 2.0, -2.0),
            45.0,
            16.0 / 9.0,
            0.05,
        );
        let ctrl = CameraController::from_camera(&cam);
        let rebuilt = ctrl.to_camera();
        assert!((rebuilt.origin - cam.origin).length() < 1e-9);
        let orig_dir = (cam.at - cam.origin).unit();
        let new_dir = (rebuilt.at - rebuilt.origin).unit();
        assert!((orig_dir - new_dir).length() < 1e-9);
        assert!((rebuilt.u - cam.u).length() < 1e-9);
        assert!((rebuilt.v - cam.v).length() < 1e-9);
        assert!((rebuilt.aperture - cam.aperture).abs() < 1e-9);
    }

    #[test]
    fn fly_movement_and_yaw_pitch_clamp() {
        let cam = Camera::new(Point::new(0.0, 1.0, 0.0), Point::new(1.0, 1.0, 0.0), 45.0, 1.0, 0.0);
        let mut ctrl = CameraController::from_camera(&cam);
        ctrl.move_speed = 4.0;

        let mut input = InputState::default();
        assert!(input.on_key(Key::W, true).is_none());
        assert!(input.on_key(Key::E, true).is_none());
        assert!(ctrl.apply_movement(&input, 0.5));
        assert!((ctrl.position - Point::new(2.0, 3.0, 0.0)).length() < 1e-9);

        // Extreme vertical drag clamps safely below 90 degrees so right() stays valid
        assert!(ctrl.apply_mouse_drag(0.0, -100_000.0));
        assert!(ctrl.pitch <= MAX_PITCH_RAD + 1e-12);
        assert!((ctrl.right().length() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn orbit_mode_rotates_around_target_at_constant_distance() {
        let cam = Camera::new(Point::new(0.0, 0.0, 10.0), Point::new(0.0, 0.0, 0.0), 45.0, 1.0, 0.0);
        let mut ctrl = CameraController::from_camera(&cam);
        assert!(ctrl.toggle_orbit());
        let dist_before = (ctrl.position - ctrl.target).length();
        ctrl.apply_mouse_drag(250.0, -80.0);
        let dist_after = (ctrl.position - ctrl.target).length();
        assert!((dist_before - dist_after).abs() < 1e-9);
        assert!((ctrl.target - Point::new(0.0, 0.0, 0.0)).length() < 1e-9);
        assert!((ctrl.position - Point::new(0.0, 0.0, 10.0)).length() > 0.1);
    }

    #[test]
    fn input_to_action_mapping_covers_all_viewer_keys() {
        let mut input = InputState::default();
        assert_eq!(input.on_key(Key::O, true), Some(ViewerAction::ToggleOrbit));
        assert_eq!(input.on_key(Key::F, true), Some(ViewerAction::ToggleDenoiser));
        assert_eq!(input.on_key(Key::T, true), Some(ViewerAction::ToggleTemporal));
        assert_eq!(
            input.on_key(Key::Key1, true),
            Some(ViewerAction::SetIntegrator(Integrator::Naive))
        );
        assert_eq!(
            input.on_key(Key::Key2, true),
            Some(ViewerAction::SetIntegrator(Integrator::Nee))
        );
        assert_eq!(
            input.on_key(Key::Key3, true),
            Some(ViewerAction::SetIntegrator(Integrator::Mis))
        );
        assert_eq!(input.on_key(Key::Plus, true), Some(ViewerAction::AdjustExposure(0.25)));
        assert_eq!(input.on_key(Key::Minus, true), Some(ViewerAction::AdjustExposure(-0.25)));
        assert_eq!(input.on_key(Key::BracketRight, true), Some(ViewerAction::AdjustAperture(1.0)));
        assert_eq!(input.on_key(Key::BracketLeft, true), Some(ViewerAction::AdjustAperture(-1.0)));
        assert_eq!(input.on_key(Key::P, true), Some(ViewerAction::SaveScreenshot));
        assert_eq!(input.on_key(Key::R, true), Some(ViewerAction::Reset));
        // Key release should not re-trigger discrete actions
        assert_eq!(input.on_key(Key::F, false), None);

        // Mouse drag only emits while button held
        assert_eq!(input.on_cursor_moved(10.0, 10.0), None);
        input.on_mouse_button(MouseButton::Left, true);
        assert_eq!(
            input.on_cursor_moved(20.0, 25.0),
            Some(ViewerAction::MouseDrag { dx: 10.0, dy: 15.0 })
        );
        assert_eq!(
            input.on_cursor_moved(24.0, 22.0),
            Some(ViewerAction::MouseDrag { dx: 4.0, dy: -3.0 })
        );
        input.on_mouse_button(MouseButton::Left, false);
        assert_eq!(input.on_cursor_moved(30.0, 30.0), None);
    }
}
