use raytracer_rs::viewer::camera::{Key, MouseButton};

pub fn map_dom_key(code: &str) -> Option<Key> {
    match code {
        "KeyW" => Some(Key::W),
        "KeyA" => Some(Key::A),
        "KeyS" => Some(Key::S),
        "KeyD" => Some(Key::D),
        "KeyQ" => Some(Key::Q),
        "KeyE" => Some(Key::E),
        "KeyO" => Some(Key::O),
        "KeyF" => Some(Key::F),
        "KeyT" => Some(Key::T),
        "KeyL" => Some(Key::L),
        "Digit1" | "Numpad1" => Some(Key::Key1),
        "Digit2" | "Numpad2" => Some(Key::Key2),
        "Digit3" | "Numpad3" => Some(Key::Key3),
        "Equal" | "NumpadAdd" => Some(Key::Plus),
        "Minus" | "NumpadSubtract" => Some(Key::Minus),
        "BracketLeft" => Some(Key::BracketLeft),
        "BracketRight" => Some(Key::BracketRight),
        "KeyP" => Some(Key::P),
        "KeyR" => Some(Key::R),
        _ => None,
    }
}

pub fn map_dom_mouse_button(button: i16) -> Option<MouseButton> {
    match button {
        0 => Some(MouseButton::Left),
        1 => Some(MouseButton::Middle),
        2 => Some(MouseButton::Right),
        _ => None,
    }
}
