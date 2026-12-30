//! Browser pointer-event decoding shared by the WASI event ABI and host unit tests.
use crate::{
    display::messages::{DisplayEvent, WindowId},
    geometry::LogicalPoint,
    input::{Modifiers, MouseButton},
};

pub(crate) fn map_mouse_button(code: u8) -> MouseButton {
    match code {
        0 => MouseButton::Left,
        1 => MouseButton::Middle,
        2 => MouseButton::Right,
        3 => MouseButton::Back,
        4 => MouseButton::Forward,
        other => MouseButton::Auxiliary(other - 5),
    }
}

pub(crate) fn mouse_button_press_event(code: u8, x: i32, y: i32, mods: u8) -> DisplayEvent {
    DisplayEvent::MouseButtonPress {
        id: WindowId::PRIMARY,
        button: map_mouse_button(code),
        position: LogicalPoint::from_logical_i32(x, y),
        modifiers: Modifiers::from_bits(mods).expect("invalid browser button modifiers"),
    }
}

pub(crate) fn mouse_button_release_event(code: u8, x: i32, y: i32, mods: u8) -> DisplayEvent {
    DisplayEvent::MouseButtonRelease {
        id: WindowId::PRIMARY,
        button: map_mouse_button(code),
        position: LogicalPoint::from_logical_i32(x, y),
        modifiers: Modifiers::from_bits(mods).expect("invalid browser button modifiers"),
    }
}

pub(crate) fn mouse_move_event(x: i32, y: i32, mods: u8) -> DisplayEvent {
    DisplayEvent::MouseMove {
        id: WindowId::PRIMARY,
        position: LogicalPoint::from_logical_i32(x, y),
        modifiers: Modifiers::from_bits(mods).expect("invalid browser motion modifiers"),
    }
}

pub(crate) fn mouse_scroll_event(dx: f32, dy: f32, x: i32, y: i32, mods: u8) -> DisplayEvent {
    DisplayEvent::MouseScroll {
        id: WindowId::PRIMARY,
        dx,
        dy,
        position: LogicalPoint::from_logical_i32(x, y),
        modifiers: Modifiers::from_bits(mods).expect("invalid browser scroll modifiers"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dom_mouse_buttons_map_to_platform_independent_identities() {
        for (code, expected) in [
            (0, MouseButton::Left),
            (1, MouseButton::Middle),
            (2, MouseButton::Right),
            (3, MouseButton::Back),
            (4, MouseButton::Forward),
            (5, MouseButton::Auxiliary(0)),
            (6, MouseButton::Auxiliary(1)),
            (255, MouseButton::Auxiliary(250)),
        ] {
            assert_eq!(map_mouse_button(code), expected);
        }
    }

    #[test]
    fn browser_negative_pointer_coordinates_clamp_to_origin() {
        assert!(matches!(
            mouse_move_event(-10, -25, 0),
            DisplayEvent::MouseMove { position, .. } if position == LogicalPoint::new(0, 0)
        ));
        assert!(matches!(
            mouse_button_press_event(0, -1, 42, 0),
            DisplayEvent::MouseButtonPress { position, .. } if position == LogicalPoint::new(0, 42)
        ));
        assert!(matches!(
            mouse_button_release_event(0, 42, -1, 0),
            DisplayEvent::MouseButtonRelease { position, .. } if position == LogicalPoint::new(42, 0)
        ));
        assert!(matches!(
            mouse_scroll_event(0.0, 1.0, -5, -8, 0),
            DisplayEvent::MouseScroll { position, .. } if position == LogicalPoint::new(0, 0)
        ));
    }
}
