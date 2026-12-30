//! Browser pointer-event decoding shared by the WASI event ABI and host unit tests.
use crate::{
    display::messages::{DisplayEvent, WindowId},
    geometry::LogicalPoint,
    input::{Modifiers, MouseButton},
};

fn map_mouse_button(code: u8) -> MouseButton {
    match code {
        0 => MouseButton::Left,
        1 => MouseButton::Middle,
        2 => MouseButton::Right,
        3 => MouseButton::Back,
        4 => MouseButton::Forward,
        other => MouseButton::Auxiliary(other - 5),
    }
}

/// Pointer location (signed logical points) and modifier bitmask from a DOM mouse event.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BrowserPointer {
    x: i32,
    y: i32,
    mods: u8,
}

impl BrowserPointer {
    pub(crate) const fn new(x: i32, y: i32, mods: u8) -> Self {
        Self { x, y, mods }
    }

    fn position(self) -> LogicalPoint {
        LogicalPoint::from_logical_i32(self.x, self.y)
    }

    fn modifiers(self) -> Modifiers {
        Modifiers::from_bits(self.mods).expect("invalid browser pointer modifiers")
    }

    pub(crate) fn button_press(self, code: u8) -> DisplayEvent {
        DisplayEvent::MouseButtonPress {
            id: WindowId::PRIMARY,
            button: map_mouse_button(code),
            position: self.position(),
            modifiers: self.modifiers(),
        }
    }

    pub(crate) fn button_release(self, code: u8) -> DisplayEvent {
        DisplayEvent::MouseButtonRelease {
            id: WindowId::PRIMARY,
            button: map_mouse_button(code),
            position: self.position(),
            modifiers: self.modifiers(),
        }
    }

    pub(crate) fn motion(self) -> DisplayEvent {
        DisplayEvent::MouseMove {
            id: WindowId::PRIMARY,
            position: self.position(),
            modifiers: self.modifiers(),
        }
    }

    pub(crate) fn scroll(self, dx: f32, dy: f32) -> DisplayEvent {
        DisplayEvent::MouseScroll {
            id: WindowId::PRIMARY,
            dx,
            dy,
            position: self.position(),
            modifiers: self.modifiers(),
        }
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
            BrowserPointer::new(-10, -25, 0).motion(),
            DisplayEvent::MouseMove { position, .. } if position == LogicalPoint::new(0, 0)
        ));
        assert!(matches!(
            BrowserPointer::new(-1, 42, 0).button_press(0),
            DisplayEvent::MouseButtonPress { position, .. } if position == LogicalPoint::new(0, 42)
        ));
        assert!(matches!(
            BrowserPointer::new(42, -1, 0).button_release(0),
            DisplayEvent::MouseButtonRelease { position, .. } if position == LogicalPoint::new(42, 0)
        ));
        assert!(matches!(
            BrowserPointer::new(-5, -8, 0).scroll(0.0, 1.0),
            DisplayEvent::MouseScroll { position, .. } if position == LogicalPoint::new(0, 0)
        ));
    }
}
