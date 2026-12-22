//! Browser input ABI, paired with web/input.js. Coordinates are logical pixels.
use super::EVENTS;
use crate::{
    display::messages::{DisplayEvent, WindowId},
    geometry::LogicalPoint,
    input::{KeySymbol, Modifiers, MouseButton},
};

fn send(event: DisplayEvent) {
    EVENTS.with_borrow_mut(|out| out.event(event));
}

pub(super) fn send_key(symbol: KeySymbol, mods: u8) {
    send(DisplayEvent::Key {
        id: WindowId::PRIMARY,
        symbol,
        modifiers: Modifiers::from_bits(mods).expect("invalid browser key modifiers"),
        text: match symbol {
            KeySymbol::Char(c) => Some(c.to_string()),
            _ => None,
        },
    });
}

// Nonnegative codes are Unicode scalar values. Named keys use negative codes.
#[unsafe(no_mangle)]
extern "C" fn key(code: i32, mods: u8) {
    let symbol = match code {
        -1 => KeySymbol::Enter,
        -2 => KeySymbol::Escape,
        -3 => KeySymbol::Backspace,
        -4 => KeySymbol::Tab,
        -5 => KeySymbol::Left,
        -6 => KeySymbol::Right,
        -7 => KeySymbol::Up,
        -8 => KeySymbol::Down,
        -9 => KeySymbol::Home,
        -10 => KeySymbol::End,
        -11 => KeySymbol::PageUp,
        -12 => KeySymbol::PageDown,
        -13 => KeySymbol::Delete,
        -14 => KeySymbol::Insert,
        -15 => KeySymbol::F1,
        -16 => KeySymbol::F2,
        -17 => KeySymbol::F3,
        -18 => KeySymbol::F4,
        -19 => KeySymbol::F5,
        -20 => KeySymbol::F6,
        -21 => KeySymbol::F7,
        -22 => KeySymbol::F8,
        -23 => KeySymbol::F9,
        -24 => KeySymbol::F10,
        -25 => KeySymbol::F11,
        -26 => KeySymbol::F12,
        c => KeySymbol::Char(char::from_u32(c as u32).expect("invalid browser key")),
    };
    send_key(symbol, mods);
}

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

#[unsafe(no_mangle)]
extern "C" fn mouse_button(down: bool, code: u8, x: i32, y: i32, mods: u8) {
    let button = map_mouse_button(code);
    let id = WindowId::PRIMARY;
    let position = LogicalPoint::from_logical_i32(x, y);
    let modifiers = Modifiers::from_bits(mods).expect("invalid browser button modifiers");
    send(if down {
        DisplayEvent::MouseButtonPress {
            id,
            button,
            position,
            modifiers,
        }
    } else {
        DisplayEvent::MouseButtonRelease {
            id,
            button,
            position,
            modifiers,
        }
    });
}

#[unsafe(no_mangle)]
extern "C" fn mouse_move(x: i32, y: i32, mods: u8) {
    send(DisplayEvent::MouseMove {
        id: WindowId::PRIMARY,
        position: LogicalPoint::from_logical_i32(x, y),
        modifiers: Modifiers::from_bits(mods).expect("invalid browser motion modifiers"),
    });
}

#[unsafe(no_mangle)]
extern "C" fn mouse_scroll(dx: f32, dy: f32, x: i32, y: i32, mods: u8) {
    send(DisplayEvent::MouseScroll {
        id: WindowId::PRIMARY,
        dx,
        dy,
        position: LogicalPoint::from_logical_i32(x, y),
        modifiers: Modifiers::from_bits(mods).expect("invalid browser scroll modifiers"),
    });
}

#[unsafe(no_mangle)]
extern "C" fn window_focus(focused: bool) {
    let id = WindowId::PRIMARY;
    send(if focused {
        DisplayEvent::FocusGained { id }
    } else {
        DisplayEvent::FocusLost { id }
    });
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
}
