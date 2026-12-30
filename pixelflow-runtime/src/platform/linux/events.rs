//! Event mapping for X11 -> DisplayEvent.

use crate::display::messages::{DisplayEvent, Surface, WindowId};
use crate::geometry::{LogicalPoint, PhysicalSize};
use crate::input::{KeySymbol, Modifiers, MouseButton};
use std::ffi::c_int;
use std::ptr;
use x11::{keysym, xlib};

/// A 2D pointer coordinate in signed device pixels reported by X11.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PhysicalPoint {
    x: i32,
    y: i32,
}

impl PhysicalPoint {
    /// Creates a physical point from signed device-pixel coordinates.
    #[must_use]
    const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// Converts this signed physical device-pixel coordinate into a [`LogicalPoint`] at `scale`.
    ///
    /// Negative coordinates (e.g. pointer dragged past the top or left window edge)
    /// clamp to `0`. Positive coordinates floor after dividing by `scale` so every
    /// device pixel inside a point maps to that point rather than spilling into the next.
    ///
    /// # Panics
    ///
    /// Panics if `scale` is not finite or not strictly positive.
    #[must_use]
    fn to_logical(self, scale: f64) -> LogicalPoint {
        assert!(
            scale.is_finite() && scale > 0.0,
            "invalid display scale: {scale}"
        );
        let lx = (f64::from(self.x.max(0)) / scale).floor() as u32;
        let ly = (f64::from(self.y.max(0)) / scale).floor() as u32;
        LogicalPoint::new(lx, ly)
    }
}

pub fn map_event(
    event: &xlib::XEvent,
    window: &mut super::window::X11Window,
    window_id: WindowId,
) -> Option<DisplayEvent> {
    unsafe {
        match event.type_ {
            xlib::ClientMessage => {
                let client = event.client_message;
                if client.data.as_longs()[0] as xlib::Atom == window.wm_delete_window {
                    return Some(DisplayEvent::CloseRequested { id: window_id });
                }
                None
            }
            xlib::SelectionRequest => {
                handle_selection_request(event, window);
                None
            }
            xlib::SelectionNotify => handle_selection_notify(event, window),
            xlib::KeyPress => {
                let key_event = event.key;
                let mut keysym = 0;
                let mut buffer = [0u8; 32];
                let count = xlib::XLookupString(
                    &key_event as *const _ as *mut _,
                    buffer.as_mut_ptr() as *mut std::ffi::c_char,
                    buffer.len() as c_int,
                    &mut keysym,
                    ptr::null_mut(),
                );
                let text = if count > 0 {
                    Some(String::from_utf8_lossy(&buffer[..count as usize]).to_string())
                } else {
                    None
                };
                let modifiers = extract_modifiers(key_event.state);
                let symbol = xkeysym_to_keysymbol(keysym, text.as_deref().unwrap_or(""));
                Some(DisplayEvent::Key {
                    id: window_id,
                    symbol,
                    modifiers,
                    text,
                })
            }
            xlib::ConfigureNotify => handle_configure_notify(
                event.configure,
                &mut window.physical_size,
                window.scale_factor,
                window_id,
            ),
            xlib::FocusIn => Some(DisplayEvent::FocusGained { id: window_id }),
            xlib::FocusOut => Some(DisplayEvent::FocusLost { id: window_id }),
            xlib::ButtonPress => handle_button_press(
                event.button,
                window_id,
                event.button.state,
                window.scale_factor,
            ),
            xlib::ButtonRelease => handle_button_release(
                event.button,
                window_id,
                event.button.state,
                window.scale_factor,
            ),
            xlib::MotionNotify => Some(handle_motion_notify(
                event.motion,
                window_id,
                window.scale_factor,
            )),
            _ => None,
        }
    }
}

unsafe fn handle_selection_request(event: &xlib::XEvent, window: &mut super::window::X11Window) {
    // SAFETY: Caller only invokes this when `event.type_ == xlib::SelectionRequest`.
    let req = unsafe { event.selection_request };
    // SAFETY: `XSelectionEvent` is a plain C struct where an all-zero bit pattern is valid.
    let mut response: xlib::XSelectionEvent = unsafe { std::mem::zeroed() };
    response.type_ = xlib::SelectionNotify;
    response.requestor = req.requestor;
    response.selection = req.selection;
    response.target = req.target;
    response.time = req.time;
    response.property = req.property;

    let offered = window.selection_data(req.selection);
    match req.target {
        _ if offered.is_none() => {
            response.property = 0; // Not a selection this window owns
        }
        t if t == window.atoms.targets => {
            let targets = [
                window.atoms.targets,
                window.atoms.utf8_string,
                window.atoms.text,
                window.atoms.xa_string,
            ];
            // SAFETY: `window.display()` is a valid X11 connection and `targets` holds
            // `targets.len()` 32-bit `XA_ATOM` entries for the duration of the call.
            unsafe {
                xlib::XChangeProperty(
                    window.display(),
                    req.requestor,
                    req.property,
                    xlib::XA_ATOM,
                    32,
                    xlib::PropModeReplace,
                    targets.as_ptr() as *const u8,
                    targets.len() as i32,
                );
            }
        }
        t if t == window.atoms.utf8_string
            || t == window.atoms.text
            || t == window.atoms.xa_string =>
        {
            let data = offered.unwrap_or_default().as_bytes();
            // SAFETY: `window.display()` is a valid X11 connection and `data` points to
            // `data.len()` readable bytes for the duration of the call.
            unsafe {
                xlib::XChangeProperty(
                    window.display(),
                    req.requestor,
                    req.property,
                    req.target,
                    8,
                    xlib::PropModeReplace,
                    data.as_ptr(),
                    data.len() as i32,
                );
            }
        }
        _ => {
            response.property = 0; // Reject
        }
    }
    // SAFETY: `window.display()` is a valid X11 connection and `response` is an initialized
    // `XSelectionEvent` (a valid member of the `XEvent` union).
    unsafe {
        xlib::XSendEvent(
            window.display(),
            req.requestor,
            xlib::False,
            0,
            &mut response as *mut _ as *mut xlib::XEvent,
        );
        xlib::XFlush(window.display());
    }
}

/// Answers a `request_paste`. The server sends exactly one `SelectionNotify`
/// per conversion — with no property when the selection has no owner or the
/// owner refused — so answering each one keeps the one-answer-per-request
/// contract.
unsafe fn handle_selection_notify(
    event: &xlib::XEvent,
    window: &mut super::window::X11Window,
) -> Option<DisplayEvent> {
    // SAFETY: Caller only invokes this when `event.type_ == xlib::SelectionNotify`.
    let sel = unsafe { event.selection };
    let selection = window.selection_named(sel.selection)?;
    if sel.property == 0 {
        return Some(DisplayEvent::PasteData {
            selection,
            text: String::new(),
        });
    }

    let mut type_ret = 0;
    let mut format_ret = 0;
    let mut nitems = 0;
    let mut bytes_after = 0;
    let mut prop_ret: *mut u8 = ptr::null_mut();

    // SAFETY: `window.display()` is a valid X11 connection and all output pointers
    // reference live stack locals.
    unsafe {
        xlib::XGetWindowProperty(
            window.display(),
            sel.requestor,
            sel.property,
            0,
            i64::MAX / 4,
            xlib::True,
            xlib::AnyPropertyType as u64,
            &mut type_ret,
            &mut format_ret,
            &mut nitems,
            &mut bytes_after,
            &mut prop_ret,
        );
    }

    if prop_ret.is_null() {
        return Some(DisplayEvent::PasteData {
            selection,
            text: String::new(),
        });
    }
    // SAFETY: `prop_ret` is non-null and points to `nitems` bytes allocated by
    // `XGetWindowProperty`, remaining valid until `XFree` below.
    let data = unsafe { std::slice::from_raw_parts(prop_ret, nitems as usize) };
    let text = String::from_utf8_lossy(data).to_string();
    // SAFETY: `prop_ret` was allocated by `XGetWindowProperty` and `data` is no longer live.
    unsafe {
        xlib::XFree(prop_ret as *mut std::ffi::c_void);
    }
    Some(DisplayEvent::PasteData { selection, text })
}

fn handle_configure_notify(
    conf: xlib::XConfigureEvent,
    physical_size: &mut PhysicalSize,
    scale_factor: f64,
    id: WindowId,
) -> Option<DisplayEvent> {
    let new_physical = PhysicalSize::new(conf.width.max(0) as u32, conf.height.max(0) as u32);
    // Only emit Resized if physical size actually changed
    if new_physical == *physical_size {
        return None;
    }
    *physical_size = new_physical;
    Some(DisplayEvent::Resized {
        surface: Surface::from_physical(id, new_physical, scale_factor),
    })
}

fn handle_motion_notify(e: xlib::XMotionEvent, id: WindowId, scale_factor: f64) -> DisplayEvent {
    let modifiers = extract_modifiers(e.state);
    DisplayEvent::MouseMove {
        id,
        position: PhysicalPoint::new(e.x, e.y).to_logical(scale_factor),
        modifiers,
    }
}

fn map_button(button: u32) -> Option<MouseButton> {
    Some(match button {
        1 => MouseButton::Left,
        2 => MouseButton::Middle,
        3 => MouseButton::Right,
        8 => MouseButton::Back,
        9 => MouseButton::Forward,
        10..=255 => MouseButton::Auxiliary(u8::try_from(button - 10).ok()?),
        _ => return None,
    })
}

fn handle_button_press(
    e: xlib::XButtonEvent,
    id: WindowId,
    state: u32,
    scale_factor: f64,
) -> Option<DisplayEvent> {
    let modifiers = extract_modifiers(state);
    let position = PhysicalPoint::new(e.x, e.y).to_logical(scale_factor);
    match e.button {
        4 => Some(DisplayEvent::MouseScroll {
            id,
            dx: 0.0,
            dy: 1.0,
            position,
            modifiers,
        }),
        5 => Some(DisplayEvent::MouseScroll {
            id,
            dx: 0.0,
            dy: -1.0,
            position,
            modifiers,
        }),
        6 => Some(DisplayEvent::MouseScroll {
            id,
            dx: -1.0,
            dy: 0.0,
            position,
            modifiers,
        }),
        7 => Some(DisplayEvent::MouseScroll {
            id,
            dx: 1.0,
            dy: 0.0,
            position,
            modifiers,
        }),
        _ => Some(DisplayEvent::MouseButtonPress {
            id,
            button: map_button(e.button)?,
            position,
            modifiers,
        }),
    }
}

fn handle_button_release(
    e: xlib::XButtonEvent,
    id: WindowId,
    state: u32,
    scale_factor: f64,
) -> Option<DisplayEvent> {
    let modifiers = extract_modifiers(state);
    let position = PhysicalPoint::new(e.x, e.y).to_logical(scale_factor);
    Some(DisplayEvent::MouseButtonRelease {
        id,
        button: map_button(e.button)?,
        position,
        modifiers,
    })
}

fn extract_modifiers(state: u32) -> Modifiers {
    let mut modifiers = Modifiers::empty();
    if (state & xlib::ShiftMask) != 0 {
        modifiers.insert(Modifiers::SHIFT);
    }
    if (state & xlib::ControlMask) != 0 {
        modifiers.insert(Modifiers::CONTROL);
    }
    if (state & xlib::Mod1Mask) != 0 {
        modifiers.insert(Modifiers::ALT);
    }
    if (state & xlib::Mod4Mask) != 0 {
        modifiers.insert(Modifiers::SUPER);
    }
    modifiers
}

/// Keysyms at or above this carry a Unicode code point in their low bits.
const UNICODE_KEYSYM_BASE: u32 = 0x0100_0000;

/// The key a keysym names.
///
/// The keysym is the key; `text` is only what it typed. Reading the text
/// first reported Enter as `'\r'` and Ctrl+C as U+0003 — characters, where
/// every other platform reports keys — so named keys are looked up by keysym,
/// a Latin-1 or Unicode keysym names its character, and the typed text is
/// consulted only for the legacy keysyms that do neither.
fn xkeysym_to_keysymbol(keysym_val: xlib::KeySym, text: &str) -> KeySymbol {
    let keysym_val = keysym_val as u32;
    if let Some(named) = named_key(keysym_val) {
        return named;
    }
    let from_keysym = match keysym_val {
        0x20..=0x7e | 0xa0..=0xff => char::from_u32(keysym_val),
        UNICODE_KEYSYM_BASE.. => char::from_u32(keysym_val - UNICODE_KEYSYM_BASE),
        _ => None,
    };
    if let Some(c) = from_keysym {
        return KeySymbol::Char(c);
    }
    let mut chars = text.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) if c != '\u{FFFD}' => KeySymbol::Char(c),
        _ => KeySymbol::Unknown,
    }
}

/// Keys that are not characters. The keypad's navigation keysyms (Num Lock
/// off) are the keys they act as.
fn named_key(keysym_val: u32) -> Option<KeySymbol> {
    Some(match keysym_val {
        keysym::XK_Return => KeySymbol::Enter,
        keysym::XK_BackSpace => KeySymbol::Backspace,
        keysym::XK_Tab | keysym::XK_ISO_Left_Tab => KeySymbol::Tab,
        keysym::XK_Escape => KeySymbol::Escape,
        keysym::XK_Left | keysym::XK_KP_Left => KeySymbol::Left,
        keysym::XK_Right | keysym::XK_KP_Right => KeySymbol::Right,
        keysym::XK_Up | keysym::XK_KP_Up => KeySymbol::Up,
        keysym::XK_Down | keysym::XK_KP_Down => KeySymbol::Down,
        keysym::XK_Page_Up | keysym::XK_KP_Page_Up => KeySymbol::PageUp,
        keysym::XK_Page_Down | keysym::XK_KP_Page_Down => KeySymbol::PageDown,
        keysym::XK_Home | keysym::XK_KP_Home => KeySymbol::Home,
        keysym::XK_End | keysym::XK_KP_End => KeySymbol::End,
        keysym::XK_Insert | keysym::XK_KP_Insert => KeySymbol::Insert,
        keysym::XK_Delete | keysym::XK_KP_Delete => KeySymbol::Delete,
        keysym::XK_F1 => KeySymbol::F1,
        keysym::XK_F2 => KeySymbol::F2,
        keysym::XK_F3 => KeySymbol::F3,
        keysym::XK_F4 => KeySymbol::F4,
        keysym::XK_F5 => KeySymbol::F5,
        keysym::XK_F6 => KeySymbol::F6,
        keysym::XK_F7 => KeySymbol::F7,
        keysym::XK_F8 => KeySymbol::F8,
        keysym::XK_F9 => KeySymbol::F9,
        keysym::XK_F10 => KeySymbol::F10,
        keysym::XK_F11 => KeySymbol::F11,
        keysym::XK_F12 => KeySymbol::F12,
        keysym::XK_F13 => KeySymbol::F13,
        keysym::XK_F14 => KeySymbol::F14,
        keysym::XK_F15 => KeySymbol::F15,
        keysym::XK_F16 => KeySymbol::F16,
        keysym::XK_F17 => KeySymbol::F17,
        keysym::XK_F18 => KeySymbol::F18,
        keysym::XK_F19 => KeySymbol::F19,
        keysym::XK_F20 => KeySymbol::F20,
        keysym::XK_F21 => KeySymbol::F21,
        keysym::XK_F22 => KeySymbol::F22,
        keysym::XK_F23 => KeySymbol::F23,
        keysym::XK_F24 => KeySymbol::F24,
        keysym::XK_KP_0 => KeySymbol::Keypad0,
        keysym::XK_KP_1 => KeySymbol::Keypad1,
        keysym::XK_KP_2 => KeySymbol::Keypad2,
        keysym::XK_KP_3 => KeySymbol::Keypad3,
        keysym::XK_KP_4 => KeySymbol::Keypad4,
        keysym::XK_KP_5 => KeySymbol::Keypad5,
        keysym::XK_KP_6 => KeySymbol::Keypad6,
        keysym::XK_KP_7 => KeySymbol::Keypad7,
        keysym::XK_KP_8 => KeySymbol::Keypad8,
        keysym::XK_KP_9 => KeySymbol::Keypad9,
        keysym::XK_KP_Enter => KeySymbol::KeypadEnter,
        keysym::XK_KP_Add => KeySymbol::KeypadPlus,
        keysym::XK_KP_Subtract => KeySymbol::KeypadMinus,
        keysym::XK_KP_Multiply => KeySymbol::KeypadMultiply,
        keysym::XK_KP_Divide => KeySymbol::KeypadDivide,
        keysym::XK_KP_Decimal => KeySymbol::KeypadDecimal,
        keysym::XK_KP_Equal => KeySymbol::KeypadEquals,
        keysym::XK_Shift_L | keysym::XK_Shift_R => KeySymbol::Shift,
        keysym::XK_Control_L | keysym::XK_Control_R => KeySymbol::Control,
        keysym::XK_Alt_L | keysym::XK_Alt_R | keysym::XK_Meta_L | keysym::XK_Meta_R => {
            KeySymbol::Alt
        }
        keysym::XK_Super_L | keysym::XK_Super_R => KeySymbol::Super,
        keysym::XK_Caps_Lock => KeySymbol::CapsLock,
        keysym::XK_Num_Lock => KeySymbol::NumLock,
        keysym::XK_Print => KeySymbol::PrintScreen,
        keysym::XK_Scroll_Lock => KeySymbol::ScrollLock,
        keysym::XK_Pause => KeySymbol::Pause,
        keysym::XK_Menu => KeySymbol::Menu,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::LogicalPoint;

    fn key(keysym_val: u32, text: &str) -> KeySymbol {
        xkeysym_to_keysymbol(xlib::KeySym::from(keysym_val), text)
    }

    #[test]
    fn named_keys_are_keys_not_the_text_they_type() {
        assert_eq!(key(keysym::XK_Return, "\r"), KeySymbol::Enter);
        assert_eq!(key(keysym::XK_Tab, "\t"), KeySymbol::Tab);
        assert_eq!(key(keysym::XK_BackSpace, "\u{8}"), KeySymbol::Backspace);
        assert_eq!(key(keysym::XK_Escape, "\u{1b}"), KeySymbol::Escape);
        assert_eq!(key(keysym::XK_Delete, "\u{7f}"), KeySymbol::Delete);
        assert_eq!(key(keysym::XK_Page_Up, ""), KeySymbol::PageUp);
        assert_eq!(key(keysym::XK_F12, ""), KeySymbol::F12);
    }

    #[test]
    fn a_control_chord_names_the_key_held() {
        // Ctrl+C types U+0003; the key is still `c`.
        assert_eq!(key(keysym::XK_c, "\u{3}"), KeySymbol::Char('c'));
        assert_eq!(key(keysym::XK_minus, "\u{1f}"), KeySymbol::Char('-'));
    }

    #[test]
    fn the_keypad_is_navigation_with_num_lock_off_and_digits_with_it_on() {
        assert_eq!(key(keysym::XK_KP_Home, ""), KeySymbol::Home);
        assert_eq!(key(keysym::XK_KP_7, "7"), KeySymbol::Keypad7);
    }

    #[test]
    fn unicode_keysyms_name_their_character_and_legacy_ones_fall_back_to_text() {
        assert_eq!(key(UNICODE_KEYSYM_BASE + 0x20ac, "€"), KeySymbol::Char('€'));
        // XK_Cyrillic_a: a legacy keysym, neither Latin-1 nor Unicode-coded.
        assert_eq!(key(keysym::XK_Cyrillic_a, "а"), KeySymbol::Char('а'));
        assert_eq!(key(keysym::XK_Cyrillic_a, ""), KeySymbol::Unknown);
    }

    fn button_event(button: u32, x: i32, y: i32) -> xlib::XButtonEvent {
        let mut e: xlib::XButtonEvent = unsafe { std::mem::zeroed() };
        e.button = button;
        e.x = x;
        e.y = y;
        e
    }

    fn configure_event(width: i32, height: i32) -> xlib::XConfigureEvent {
        let mut e: xlib::XConfigureEvent = unsafe { std::mem::zeroed() };
        e.width = width;
        e.height = height;
        e
    }

    fn motion_event(x: i32, y: i32) -> xlib::XMotionEvent {
        let mut e: xlib::XMotionEvent = unsafe { std::mem::zeroed() };
        e.x = x;
        e.y = y;
        e
    }

    #[test]
    fn x11_button_press_and_release_map_left_middle_right_and_extra_buttons() {
        let cases = [
            (1, MouseButton::Left),
            (2, MouseButton::Middle),
            (3, MouseButton::Right),
            (8, MouseButton::Back),
            (9, MouseButton::Forward),
            (10, MouseButton::Auxiliary(0)),
            (11, MouseButton::Auxiliary(1)),
            (255, MouseButton::Auxiliary(245)),
        ];

        for (x11_button, expected) in cases {
            let e = button_event(x11_button, 15, 25);
            let press = handle_button_press(e, WindowId::PRIMARY, 0, 1.0);
            assert!(matches!(
                press,
                Some(DisplayEvent::MouseButtonPress {
                    id: WindowId::PRIMARY,
                    button,
                    position,
                    ..
                }) if button == expected && position == LogicalPoint::new(15, 25)
            ));

            let release = handle_button_release(e, WindowId::PRIMARY, 0, 1.0);
            assert!(matches!(
                release,
                Some(DisplayEvent::MouseButtonRelease {
                    id: WindowId::PRIMARY,
                    button,
                    position,
                    ..
                }) if button == expected && position == LogicalPoint::new(15, 25)
            ));
        }
    }

    #[test]
    fn x11_scroll_buttons_emit_scroll_on_press_and_ignore_release() {
        let scroll_cases = [
            (4, 0.0_f32, 1.0_f32),
            (5, 0.0_f32, -1.0_f32),
            (6, -1.0_f32, 0.0_f32),
            (7, 1.0_f32, 0.0_f32),
        ];

        for (x11_button, expected_dx, expected_dy) in scroll_cases {
            let e = button_event(x11_button, 40, 50);
            let press = handle_button_press(e, WindowId::PRIMARY, 0, 1.0);
            assert!(matches!(
                press,
                Some(DisplayEvent::MouseScroll {
                    id: WindowId::PRIMARY,
                    dx,
                    dy,
                    position,
                    ..
                }) if dx == expected_dx && dy == expected_dy && position == LogicalPoint::new(40, 50)
            ));

            assert!(handle_button_release(e, WindowId::PRIMARY, 0, 1.0).is_none());
        }
    }

    #[test]
    fn configure_notify_emits_logical_points_and_device_frame_size() {
        use crate::geometry::LogicalSize;

        for (scale, phys_w, phys_h, logical_w, logical_h) in [
            (1.0, 800, 600, 800, 600),
            (1.25, 1000, 750, 800, 600),
            (1.5, 1200, 900, 800, 600),
            (2.0, 1600, 1200, 800, 600),
        ] {
            let mut physical_size = PhysicalSize::new(0, 0);
            let event = handle_configure_notify(
                configure_event(phys_w, phys_h),
                &mut physical_size,
                scale,
                WindowId::PRIMARY,
            );
            let expected_physical = PhysicalSize::new(phys_w as u32, phys_h as u32);
            assert_eq!(physical_size, expected_physical);
            let Some(DisplayEvent::Resized { surface }) = event else {
                panic!("expected Resized event for scale {scale}");
            };
            assert_eq!(surface.id, WindowId::PRIMARY);
            assert_eq!(surface.logical, LogicalSize::new(logical_w, logical_h));
            assert_eq!(surface.physical, expected_physical);
            assert_eq!(surface.scale, scale);

            // Duplicate ConfigureNotify with identical device dimensions emits nothing.
            assert!(
                handle_configure_notify(
                    configure_event(phys_w, phys_h),
                    &mut physical_size,
                    scale,
                    WindowId::PRIMARY,
                )
                .is_none()
            );
        }
    }

    #[test]
    fn x11_pointer_events_scale_physical_pixels_to_logical_points_across_dpi_scales() {
        let cases = [
            (1.0, (200, 320), LogicalPoint::new(200, 320)),
            (1.25, (250, 400), LogicalPoint::new(200, 320)),
            (1.5, (300, 480), LogicalPoint::new(200, 320)),
            (2.0, (400, 640), LogicalPoint::new(200, 320)),
            (2.0, (399, 639), LogicalPoint::new(199, 319)),
        ];

        for (scale, (px, py), expected) in cases {
            let motion = handle_motion_notify(motion_event(px, py), WindowId::PRIMARY, scale);
            assert!(matches!(
                motion,
                DisplayEvent::MouseMove {
                    id: WindowId::PRIMARY,
                    position,
                    ..
                } if position == expected
            ));

            let click = button_event(1, px, py);
            assert!(matches!(
                handle_button_press(click, WindowId::PRIMARY, 0, scale),
                Some(DisplayEvent::MouseButtonPress { position, .. }) if position == expected
            ));
            assert!(matches!(
                handle_button_release(click, WindowId::PRIMARY, 0, scale),
                Some(DisplayEvent::MouseButtonRelease { position, .. }) if position == expected
            ));

            let scroll = button_event(4, px, py);
            assert!(matches!(
                handle_button_press(scroll, WindowId::PRIMARY, 0, scale),
                Some(DisplayEvent::MouseScroll { position, .. }) if position == expected
            ));
        }
    }

    #[test]
    fn x11_negative_pointer_coordinates_clamp_to_origin() {
        let cases = [
            (1.0, (-10, -25), LogicalPoint::new(0, 0)),
            (1.5, (-10, -25), LogicalPoint::new(0, 0)),
            (2.0, (-10, -25), LogicalPoint::new(0, 0)),
            (2.0, (-1, 200), LogicalPoint::new(0, 100)),
            (2.0, (200, -1), LogicalPoint::new(100, 0)),
        ];

        for (scale, (px, py), expected) in cases {
            let motion = handle_motion_notify(motion_event(px, py), WindowId::PRIMARY, scale);
            assert!(matches!(
                motion,
                DisplayEvent::MouseMove {
                    id: WindowId::PRIMARY,
                    position,
                    ..
                } if position == expected
            ));

            let click = button_event(1, px, py);
            assert!(matches!(
                handle_button_press(click, WindowId::PRIMARY, 0, scale),
                Some(DisplayEvent::MouseButtonPress { position, .. }) if position == expected
            ));
            assert!(matches!(
                handle_button_release(click, WindowId::PRIMARY, 0, scale),
                Some(DisplayEvent::MouseButtonRelease { position, .. }) if position == expected
            ));

            let scroll = button_event(4, px, py);
            assert!(matches!(
                handle_button_press(scroll, WindowId::PRIMARY, 0, scale),
                Some(DisplayEvent::MouseScroll { position, .. }) if position == expected
            ));
        }
    }

    #[test]
    fn physical_pointer_maps_every_pixel_in_a_cell_to_the_expected_logical_point() {
        // At 2.0x scale, a 10pt cell spans device pixels [0..20).
        // Pixel 19 (rightmost pixel of cell 0) must stay at logical x=9, not round up to 10.
        assert_eq!(
            PhysicalPoint::new(0, 0).to_logical(2.0),
            LogicalPoint::new(0, 0)
        );
        assert_eq!(
            PhysicalPoint::new(19, 31).to_logical(2.0),
            LogicalPoint::new(9, 15)
        );
        assert_eq!(
            PhysicalPoint::new(20, 32).to_logical(2.0),
            LogicalPoint::new(10, 16)
        );

        // Fractional scales: 1.5x (10pt cell = 15px) and 1.25x (10pt cell = 12.5px).
        assert_eq!(
            PhysicalPoint::new(14, 23).to_logical(1.5),
            LogicalPoint::new(9, 15)
        );
        assert_eq!(
            PhysicalPoint::new(15, 24).to_logical(1.5),
            LogicalPoint::new(10, 16)
        );
        assert_eq!(
            PhysicalPoint::new(12, 19).to_logical(1.25),
            LogicalPoint::new(9, 15)
        );
        assert_eq!(
            PhysicalPoint::new(13, 20).to_logical(1.25),
            LogicalPoint::new(10, 16)
        );
        assert_eq!(
            PhysicalPoint::new(-10, -25).to_logical(2.0),
            LogicalPoint::new(0, 0)
        );
    }

    #[test]
    fn x11_invalid_button_numbers_do_not_emit_events() {
        for code in [0, 256, u32::MAX] {
            let e = button_event(code, 0, 0);
            assert!(handle_button_press(e, WindowId::PRIMARY, 0, 1.0).is_none());
            assert!(handle_button_release(e, WindowId::PRIMARY, 0, 1.0).is_none());
        }
    }
}
