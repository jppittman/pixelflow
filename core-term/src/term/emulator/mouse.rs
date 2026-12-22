// src/term/emulator/mouse.rs

//! Mouse event encoding for terminal mouse tracking protocols.
//!
//! When a shell application enables mouse tracking (via DEC private modes like
//! 1000, 1002, 1003), mouse events must be encoded as escape sequences and
//! sent to the PTY. This module handles the encoding for both SGR (mode 1006)
//! and legacy X10/Normal mouse protocols.

use crate::term::modes::DecPrivateModes;
use pixelflow_runtime::input::MouseButton;
use std::io::Write;

/// Terminal mouse report, with a button only where the event has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseEventKind {
    Press(MouseButton),
    Release(MouseButton),
    Motion(Option<MouseButton>),
    ScrollUp,
    ScrollDown,
}

/// Parameters for encoding a mouse event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MouseEncodingParams {
    pub col: usize,
    pub row: usize,
    pub kind: MouseEventKind,
}

/// Encode a mouse event as terminal escape sequence bytes.
///
/// Returns `None` if tracking is disabled, the mode does not report this kind,
/// or the event cannot be represented by the terminal protocol.
///
/// Coordinates `col` and `row` are 0-based cell positions.
pub(crate) fn encode_mouse_event(
    modes: &DecPrivateModes,
    params: MouseEncodingParams,
) -> Option<Vec<u8>> {
    // Determine if the current tracking mode reports this event kind
    if !should_report(modes, params.kind) {
        return None;
    }

    if modes.mouse_sgr_mode {
        let button_code = sgr_button_code(params.kind)?;
        Some(encode_sgr(button_code, params.col, params.row, params.kind))
    } else {
        let button_code = legacy_button_code(params.kind)?;
        encode_legacy(button_code, params.col, params.row)
    }
}

/// Check whether the active tracking mode should report this event kind.
fn should_report(modes: &DecPrivateModes, kind: MouseEventKind) -> bool {
    match kind {
        MouseEventKind::Press(_) | MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
            modes.mouse_x10_mode
                || modes.mouse_vt200_mode
                || modes.mouse_button_event_mode
                || modes.mouse_any_event_mode
        }
        MouseEventKind::Release(_) => {
            // X10 mode does not report releases
            modes.mouse_vt200_mode || modes.mouse_button_event_mode || modes.mouse_any_event_mode
        }
        MouseEventKind::Motion(_) => {
            // Button-event mode reports motion only while a button is held,
            // but filtering by held-button state is done by the caller.
            // Any-event mode reports all motion.
            modes.mouse_button_event_mode || modes.mouse_any_event_mode
        }
    }
}

/// Map a button to its base code for the xterm protocol.
///
/// Returns None for additional buttons the terminal protocol cannot represent.
fn button_base_code(button: MouseButton) -> Option<u8> {
    match button {
        MouseButton::Left => Some(0),
        MouseButton::Middle => Some(1),
        MouseButton::Right => Some(2),
        MouseButton::Back => Some(128),
        MouseButton::Forward => Some(129),
        MouseButton::Auxiliary(n @ 0..=1) => Some(130 + n),
        MouseButton::Auxiliary(_) => None,
    }
}

/// Compute the button code for SGR encoding.
///
/// SGR distinguishes press from release via the suffix character (M vs m),
/// so the button code always carries the actual button identity.
/// Motion events add 32 to the code; hover motion with no button held emits
/// code 35 (button 3 "none" + 32 motion).
fn sgr_button_code(kind: MouseEventKind) -> Option<u8> {
    match kind {
        MouseEventKind::Press(button) | MouseEventKind::Release(button) => button_base_code(button),
        MouseEventKind::Motion(Some(button)) => button_base_code(button).map(|base| base + 32),
        MouseEventKind::Motion(None) => Some(35),
        MouseEventKind::ScrollUp => Some(64),
        MouseEventKind::ScrollDown => Some(65),
    }
}

/// Compute the button code for legacy (X10/Normal) encoding.
///
/// In legacy mode, release events use code 3 (no button identity) because
/// the protocol has no other way to signal a release. Motion events add 32;
/// hover motion with no button held emits code 35.
fn legacy_button_code(kind: MouseEventKind) -> Option<u8> {
    match kind {
        MouseEventKind::Release(button) => {
            button_base_code(button)?;
            Some(3)
        }
        _ => sgr_button_code(kind),
    }
}

/// Encode using SGR extended mouse mode (1006).
///
/// Format: `ESC [ < Cb ; Cx ; Cy M` for press/motion, `ESC [ < Cb ; Cx ; Cy m` for release.
/// Coordinates are 1-based.
fn encode_sgr(button_code: u8, col: usize, row: usize, kind: MouseEventKind) -> Vec<u8> {
    let suffix = if matches!(kind, MouseEventKind::Release(_)) {
        b'm'
    } else {
        b'M'
    };
    // SGR uses 1-based coordinates
    let cx = col + 1;
    let cy = row + 1;
    // Max realistic: "\x1b[<999;99999;99999M" = ~22 bytes
    let mut buf = Vec::with_capacity(24);
    write!(buf, "\x1b[<{};{};{}", button_code, cx, cy).unwrap();
    buf.push(suffix);
    buf
}

/// Encode using legacy X10/Normal mouse mode.
///
/// Format: `ESC [ M Cb Cx Cy` where each of Cb, Cx, Cy is a single byte + 32.
/// Limited to coordinates 0-222 (encoded as 32-254).
/// Returns `None` if coordinates exceed the encodable range.
fn encode_legacy(button_code: u8, col: usize, row: usize) -> Option<Vec<u8>> {
    // Legacy encoding caps at 222 (byte value 254, since we add 32)
    if col > 222 || row > 222 {
        return None;
    }
    let cb = button_code + 32;
    let cx = (col as u8) + 33; // 1-based + 32
    let cy = (row as u8) + 33;
    Some(vec![b'\x1b', b'[', b'M', cb, cx, cy])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn modes_with_vt200() -> DecPrivateModes {
        DecPrivateModes {
            mouse_vt200_mode: true,
            ..Default::default()
        }
    }

    fn modes_with_sgr() -> DecPrivateModes {
        DecPrivateModes {
            mouse_vt200_mode: true,
            mouse_sgr_mode: true,
            ..Default::default()
        }
    }

    fn modes_with_x10() -> DecPrivateModes {
        DecPrivateModes {
            mouse_x10_mode: true,
            ..Default::default()
        }
    }

    fn modes_with_any_event_sgr() -> DecPrivateModes {
        DecPrivateModes {
            mouse_any_event_mode: true,
            mouse_sgr_mode: true,
            ..Default::default()
        }
    }

    fn modes_with_button_event_sgr() -> DecPrivateModes {
        DecPrivateModes {
            mouse_button_event_mode: true,
            mouse_sgr_mode: true,
            ..Default::default()
        }
    }

    #[test]
    fn it_should_return_none_when_no_mouse_tracking_mode_is_active() {
        let modes = DecPrivateModes::default();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 5,
                row: 10,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert_eq!(result, None);
    }

    #[test]
    fn it_should_encode_sgr_left_button_press_with_1_based_coordinates() {
        let modes = modes_with_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 5,
                row: 10,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        )
        .unwrap();
        // SGR: ESC[<0;6;11M (1-based coords)
        assert_eq!(result, b"\x1b[<0;6;11M");
    }

    #[test]
    fn it_should_encode_sgr_left_button_release_with_a_lowercase_m_suffix() {
        let modes = modes_with_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 5,
                row: 10,
                kind: MouseEventKind::Release(MouseButton::Left),
            },
        )
        .unwrap();
        // SGR release uses lowercase 'm', button code preserved
        assert_eq!(result, b"\x1b[<0;6;11m");
    }

    #[test]
    fn it_should_encode_sgr_right_button_press_at_the_origin() {
        let modes = modes_with_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Press(MouseButton::Right),
            },
        )
        .unwrap();
        assert_eq!(result, b"\x1b[<2;1;1M");
    }

    #[test]
    fn it_should_preserve_button_identity_on_sgr_release() {
        let modes = modes_with_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 3,
                row: 7,
                kind: MouseEventKind::Release(MouseButton::Right),
            },
        )
        .unwrap();
        // SGR preserves button identity on release
        assert_eq!(result, b"\x1b[<2;4;8m");
    }

    #[test]
    fn it_should_encode_sgr_middle_button_press() {
        let modes = modes_with_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 79,
                row: 23,
                kind: MouseEventKind::Press(MouseButton::Middle),
            },
        )
        .unwrap();
        assert_eq!(result, b"\x1b[<1;80;24M");
    }

    #[test]
    fn it_should_add_32_to_the_button_code_for_sgr_motion_in_any_event_mode() {
        let modes = modes_with_any_event_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 10,
                row: 5,
                kind: MouseEventKind::Motion(Some(MouseButton::Left)),
            },
        )
        .unwrap();
        // Motion adds 32 to button code: 0 + 32 = 32
        assert_eq!(result, b"\x1b[<32;11;6M");
    }

    #[test]
    fn it_should_encode_sgr_motion_when_only_button_event_mode_is_enabled() {
        let modes = modes_with_button_event_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 10,
                row: 5,
                kind: MouseEventKind::Motion(Some(MouseButton::Right)),
            },
        )
        .unwrap();
        // Motion adds 32 to button code: 2 + 32 = 34
        assert_eq!(result, b"\x1b[<34;11;6M");
    }

    #[test]
    fn it_should_encode_sgr_scroll_up_as_button_code_64() {
        let modes = modes_with_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 10,
                row: 5,
                kind: MouseEventKind::ScrollUp,
            },
        )
        .unwrap();
        assert_eq!(result, b"\x1b[<64;11;6M");
    }

    #[test]
    fn it_should_encode_sgr_scroll_down_as_button_code_65() {
        let modes = modes_with_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 10,
                row: 5,
                kind: MouseEventKind::ScrollDown,
            },
        )
        .unwrap();
        assert_eq!(result, b"\x1b[<65;11;6M");
    }

    #[test]
    fn it_should_encode_legacy_left_button_press() {
        let modes = modes_with_vt200();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 5,
                row: 10,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        )
        .unwrap();
        // Legacy: ESC[M + (0+32) + (5+33) + (10+33)
        assert_eq!(result, vec![0x1b, b'[', b'M', 32, 38, 43]);
    }

    #[test]
    fn it_should_encode_legacy_release_using_button_code_3() {
        let modes = modes_with_vt200();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 5,
                row: 10,
                kind: MouseEventKind::Release(MouseButton::Left),
            },
        )
        .unwrap();
        // Legacy release: button code = 3, so Cb = 3 + 32 = 35
        assert_eq!(result, vec![0x1b, b'[', b'M', 35, 38, 43]);
    }

    #[test]
    fn it_should_use_button_code_3_for_legacy_release_regardless_of_which_button_was_released() {
        let modes = modes_with_vt200();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 5,
                row: 10,
                kind: MouseEventKind::Release(MouseButton::Right),
            },
        )
        .unwrap();
        // Legacy release always uses code 3 regardless of which button was released
        assert_eq!(result, vec![0x1b, b'[', b'M', 35, 38, 43]);
    }

    #[test]
    fn it_should_return_none_when_legacy_coordinates_exceed_222() {
        let modes = modes_with_vt200();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 300,
                row: 10,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert_eq!(result, None);
    }

    #[test]
    fn it_should_encode_only_press_events_in_x10_mouse_mode() {
        let modes = modes_with_x10();
        let press = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert!(press.is_some());
        let release = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Release(MouseButton::Left),
            },
        );
        assert_eq!(release, None);
        let motion = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Motion(Some(MouseButton::Left)),
            },
        );
        assert_eq!(motion, None);
    }

    #[test]
    fn it_should_encode_both_press_and_release_events_in_vt200_mouse_mode() {
        let modes = modes_with_vt200();
        let press = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert!(press.is_some());
        let release = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Release(MouseButton::Left),
            },
        );
        assert!(release.is_some());
        let motion = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Motion(Some(MouseButton::Left)),
            },
        );
        assert_eq!(motion, None);
    }

    #[test]
    fn it_should_encode_sgr_coordinates_beyond_the_legacy_222_limit() {
        let modes = modes_with_sgr();
        // SGR has no coordinate limit
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 500,
                row: 300,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        )
        .unwrap();
        assert_eq!(result, b"\x1b[<0;501;301M");
    }

    fn modes_with_button_event_legacy() -> DecPrivateModes {
        DecPrivateModes {
            mouse_button_event_mode: true,
            ..Default::default()
        }
    }

    fn modes_with_any_event_legacy() -> DecPrivateModes {
        DecPrivateModes {
            mouse_any_event_mode: true,
            ..Default::default()
        }
    }

    #[test]
    fn it_should_report_press_events_when_only_button_event_mode_is_enabled() {
        let modes = modes_with_button_event_legacy();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert!(result.is_some());
    }

    #[test]
    fn it_should_report_release_events_when_only_button_event_mode_is_enabled() {
        let modes = modes_with_button_event_legacy();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 0,
                kind: MouseEventKind::Release(MouseButton::Left),
            },
        );
        assert!(result.is_some());
    }

    #[test]
    fn it_should_add_32_to_the_button_code_for_legacy_motion_events() {
        let modes = modes_with_any_event_legacy();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 5,
                row: 10,
                kind: MouseEventKind::Motion(Some(MouseButton::Left)),
            },
        )
        .unwrap();
        // base(Left)=0, +32 for motion = 32, then +32 legacy offset = 64
        assert_eq!(result, vec![0x1b, b'[', b'M', 64, 38, 43]);
    }

    #[test]
    fn it_should_encode_sgr_hover_motion_without_a_pressed_button_as_code_35() {
        let modes = modes_with_any_event_sgr();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 10,
                row: 5,
                kind: MouseEventKind::Motion(None),
            },
        )
        .unwrap();
        // Hover motion with no button held: 3 (none) + 32 (motion) = 35
        assert_eq!(result, b"\x1b[<35;11;6M");
    }

    #[test]
    fn it_should_encode_legacy_hover_motion_without_a_pressed_button_as_cb_67() {
        let modes = modes_with_any_event_legacy();
        let result = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 5,
                row: 10,
                kind: MouseEventKind::Motion(None),
            },
        )
        .unwrap();
        // Hover motion: button code 35, then +32 legacy offset = 67
        assert_eq!(result, vec![0x1b, b'[', b'M', 67, 38, 43]);
    }

    #[test]
    fn it_should_encode_semantic_extra_buttons_in_both_protocols() {
        let sgr = modes_with_any_event_sgr();
        let legacy = modes_with_any_event_legacy();
        for (button, code) in [
            (MouseButton::Back, 128),
            (MouseButton::Forward, 129),
            (MouseButton::Auxiliary(0), 130),
            (MouseButton::Auxiliary(1), 131),
        ] {
            for (kind, expected_code, suffix, legacy_code) in [
                (MouseEventKind::Press(button), code, 'M', code),
                (MouseEventKind::Release(button), code, 'm', 3),
                (
                    MouseEventKind::Motion(Some(button)),
                    code + 32,
                    'M',
                    code + 32,
                ),
            ] {
                let params = MouseEncodingParams {
                    col: 0,
                    row: 0,
                    kind,
                };
                assert_eq!(
                    encode_mouse_event(&sgr, params).unwrap(),
                    format!("\x1b[<{expected_code};1;1{suffix}").as_bytes()
                );
                assert_eq!(
                    encode_mouse_event(&legacy, params).unwrap(),
                    vec![0x1b, b'[', b'M', legacy_code + 32, 33, 33]
                );
            }
        }
    }

    #[test]
    fn it_should_ignore_auxiliary_buttons_outside_the_terminal_protocol_range() {
        for n in [2, 3, 255] {
            let button = MouseButton::Auxiliary(n);
            for kind in [
                MouseEventKind::Press(button),
                MouseEventKind::Release(button),
                MouseEventKind::Motion(Some(button)),
            ] {
                let params = MouseEncodingParams {
                    col: 0,
                    row: 0,
                    kind,
                };
                assert_eq!(
                    encode_mouse_event(&modes_with_any_event_sgr(), params),
                    None
                );
                assert_eq!(
                    encode_mouse_event(&modes_with_any_event_legacy(), params),
                    None
                );
            }
        }
    }

    #[test]
    fn it_should_accept_column_222_but_reject_223_in_legacy_encoding() {
        let modes = modes_with_vt200();
        let at_boundary = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 222,
                row: 0,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert!(at_boundary.is_some());

        let over_boundary = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 223,
                row: 0,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert_eq!(over_boundary, None);
    }

    #[test]
    fn it_should_accept_row_222_but_reject_223_in_legacy_encoding() {
        let modes = modes_with_vt200();
        let at_boundary = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 222,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert!(at_boundary.is_some());

        let over_boundary = encode_mouse_event(
            &modes,
            MouseEncodingParams {
                col: 0,
                row: 223,
                kind: MouseEventKind::Press(MouseButton::Left),
            },
        );
        assert_eq!(over_boundary, None);
    }
}
