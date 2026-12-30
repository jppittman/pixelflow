//! Browser input ABI, paired with web/input.js. Coordinates are logical points.
use super::EVENTS;
use crate::{
    api::public::AudioDevice,
    display::messages::{DisplayEvent, WindowId},
    geometry::LogicalPoint,
    input::{KeySymbol, Modifiers, MouseButton},
};
use actor_scheduler::WakeHandler;
use std::cell::RefCell;

#[link(wasm_import_module = "kernel")]
unsafe extern "C" {
    safe fn list_audio_devices();
}

/// A list of audio devices on its way from the page, one at a time.
#[derive(Default)]
struct Listing {
    /// A device's name and then its label, as the page writes them.
    text: Vec<u8>,
    devices: Vec<AudioDevice>,
}

thread_local! {
    static LISTING: RefCell<Listing> = RefCell::default();
}

/// Ask the page, which reports each device and then sends the list.
pub(super) fn request_audio_devices() {
    list_audio_devices();
}

/// Room for `size` bytes of a device's text, until the next call.
#[unsafe(no_mangle)]
extern "C" fn audio_device_text(size: usize) -> *mut u8 {
    LISTING.with_borrow_mut(|listing| {
        listing.text.clear();
        listing.text.resize(size, 0);
        listing.text.as_mut_ptr()
    })
}

/// Add the device just written, whose name is the first `name` bytes.
#[unsafe(no_mangle)]
extern "C" fn audio_device(name: usize) {
    LISTING.with_borrow_mut(|listing| {
        let (name, label) = listing.text.split_at(name);
        let [name, label] =
            [name, label].map(|text| String::from_utf8(text.into()).expect("page text is UTF-8"));
        listing.devices.push(AudioDevice { name, label });
    });
}

/// Every device has been added. The page lists them in one turn, so two
/// requests never mix.
#[unsafe(no_mangle)]
extern "C" fn audio_devices_listed() {
    let devices = LISTING.with_borrow_mut(|listing| std::mem::take(&mut listing.devices));
    send(DisplayEvent::AudioDevices { devices });
    super::waker().wake();
}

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

    #[test]
    fn browser_negative_pointer_coordinates_clamp_to_origin() {
        use crate::display::ops::DriverEmit;

        EVENTS.with_borrow_mut(|out| out.emits.clear());
        mouse_move(-10, -25, 0);
        mouse_button(true, 0, -1, 42, 0);
        mouse_button(false, 0, 42, -1, 0);
        mouse_scroll(0.0, 1.0, -5, -8, 0);

        let emits = EVENTS.with_borrow_mut(|out| std::mem::take(&mut out.emits));
        assert_eq!(emits.len(), 4);
        assert!(matches!(
            &emits[0],
            DriverEmit::Event(DisplayEvent::MouseMove { position, .. })
                if *position == LogicalPoint::new(0, 0)
        ));
        assert!(matches!(
            &emits[1],
            DriverEmit::Event(DisplayEvent::MouseButtonPress { position, .. })
                if *position == LogicalPoint::new(0, 42)
        ));
        assert!(matches!(
            &emits[2],
            DriverEmit::Event(DisplayEvent::MouseButtonRelease { position, .. })
                if *position == LogicalPoint::new(42, 0)
        ));
        assert!(matches!(
            &emits[3],
            DriverEmit::Event(DisplayEvent::MouseScroll { position, .. })
                if *position == LogicalPoint::new(0, 0)
        ));
    }
}
