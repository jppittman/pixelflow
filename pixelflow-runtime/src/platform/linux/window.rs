//! X11 Window wrapper.
//!
//! Encapsulates X11 window creation, drawing, and state management.

use super::connection::Connection;
use super::memory::SharedSegment;
use crate::api::public::{ColorSpace, CursorIcon, WindowDescriptor};
use crate::display::messages::{Surface, WindowId};
use crate::error::RuntimeError;
use crate::input::Selection;
use crate::platform::PlatformFrame;
use crate::platform::waker::X11Waker;
use log::info;
use std::ffi::{CStr, CString};
use std::mem;
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::sync::Arc;
use x11::{xlib, xshm};

// Standard X11 cursor font constants (from X11/cursorfont.h)
const XC_ARROW: u32 = 2;
const XC_HAND2: u32 = 60;
const XC_XTERM: u32 = 152;

/// X11 reference DPI corresponding to a 1.0x logical-to-device scale factor.
const STANDARD_DPI: f64 = 96.0;

fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_normal() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// Parses an `Xft.dpi` resource string into a positive finite scale factor,
/// falling back to `1.0` for missing, non-numeric, non-finite, or non-positive values.
pub(super) fn scale_factor_from_dpi(dpi_str: &str) -> f64 {
    let Ok(dpi) = dpi_str.trim().parse::<f64>() else {
        return 1.0;
    };
    if !dpi.is_normal() || dpi <= 0.0 {
        return 1.0;
    }
    sanitize_scale(dpi / STANDARD_DPI)
}

/// Converts a logical-point window dimension to X11 device pixels (minimum 1).
pub(super) fn logical_to_physical(logical: u32, scale: f64) -> u32 {
    let scale = sanitize_scale(scale);
    (f64::from(logical) * scale)
        .round()
        .clamp(1.0, f64::from(u32::MAX)) as u32
}

/// Converts an X11 device-pixel window dimension to logical points (minimum 1).
pub(super) fn physical_to_logical(physical: u32, scale: f64) -> u32 {
    let scale = sanitize_scale(scale);
    (f64::from(physical) / scale)
        .round()
        .clamp(1.0, f64::from(u32::MAX)) as u32
}

/// Converts an X11 device-pixel pointer coordinate to logical points.
///
/// Uses floor division so every device pixel inside a logical cell `[c, c+1)`
/// maps into that cell rather than spilling into the next cell at its right/bottom edge.
pub(super) fn physical_coord_to_logical(coord: i32, scale: f64) -> i32 {
    let scale = sanitize_scale(scale);
    (f64::from(coord) / scale)
        .floor()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

#[derive(Debug, Clone, Copy)]
pub struct SelectionAtoms {
    pub clipboard: xlib::Atom,
    pub targets: xlib::Atom,
    pub utf8_string: xlib::Atom,
    pub text: xlib::Atom,
    pub xa_string: xlib::Atom,
}

impl SelectionAtoms {
    fn new(display: *mut xlib::Display) -> Self {
        unsafe {
            let intern =
                |name: &[u8]| xlib::XInternAtom(display, name.as_ptr() as *const i8, xlib::False);
            Self {
                clipboard: intern(b"CLIPBOARD\0"),
                targets: intern(b"TARGETS\0"),
                utf8_string: intern(b"UTF8_STRING\0"),
                text: intern(b"TEXT\0"),
                xa_string: xlib::XA_STRING,
            }
        }
    }
}

pub struct X11Window {
    /// Held, not borrowed from the ops: the window's own teardown needs the display open, and
    /// frames attached through it may outlive the window.
    connection: Arc<Connection>,
    /// The engine's waker, targeted at this window for as long as it exists.
    waker: X11Waker,
    pub screen: c_int,
    pub window: xlib::Window,
    pub gc: xlib::GC,
    pub wm_delete_window: xlib::Atom,
    pub atoms: SelectionAtoms,
    pub wake_atom: xlib::Atom,
    pub xrm_db: Option<xlib::XrmDatabase>,

    // Window state
    pub width: u32,
    pub height: u32,
    pub scale_factor: f64,
    /// What this window offers as CLIPBOARD, while it owns it.
    pub clipboard_data: String,
    /// What this window offers as PRIMARY, while it owns it.
    pub primary_data: String,
}

// SAFETY: X11 pointers are safe to share across threads if XInitThreads() is called.
// `Connection::open` calls it before opening the display.
unsafe impl Send for X11Window {}

impl X11Window {
    /// The connection's display, for Xlib calls. Valid for as long as `self` is.
    #[must_use]
    pub fn display(&self) -> *mut xlib::Display {
        self.connection.display()
    }

    /// Window logical dimensions in points, derived from its X11 device-pixel size.
    #[must_use]
    pub fn logical_size(&self) -> (u32, u32) {
        (
            physical_to_logical(self.width, self.scale_factor),
            physical_to_logical(self.height, self.scale_factor),
        )
    }

    /// Surface geometry reporting logical points in `width_px`/`height_px` and
    /// raw X11 device pixels in `frame_width`/`frame_height`.
    #[must_use]
    pub fn surface(&self, id: WindowId) -> Surface {
        let (width_px, height_px) = self.logical_size();
        Surface {
            id,
            width_px,
            height_px,
            frame_width: self.width,
            frame_height: self.height,
            scale: self.scale_factor,
        }
    }

    pub fn new(
        settings: &WindowDescriptor,
        waker: &X11Waker,
        connection: &Arc<Connection>,
    ) -> Result<Self, RuntimeError> {
        // X shows values unconverted, which is what `Srgb` promises on an sRGB panel. A second
        // color space is a compile error here until X11 converts it.
        let ColorSpace::Srgb = settings.color_space;
        let display = connection.display();
        unsafe {
            // Query Xft.dpi before creating the window so logical WindowDescriptor
            // dimensions can be scaled to X11 device pixels.
            xlib::XrmInitialize();
            let resource_string = xlib::XResourceManagerString(display);
            let xrm_db = if resource_string.is_null() {
                None
            } else {
                Some(xlib::XrmGetStringDatabase(resource_string))
            };
            let scale_factor = Self::query_scale_factor(xrm_db);

            let screen = xlib::XDefaultScreen(display);
            let root = xlib::XRootWindow(display, screen);

            // Intern Atoms
            let wm_delete_name = CString::new("WM_DELETE_WINDOW").unwrap();
            let wm_delete_window = xlib::XInternAtom(display, wm_delete_name.as_ptr(), xlib::False);
            let atoms = SelectionAtoms::new(display);

            let black = xlib::XBlackPixel(display, screen);
            let white = xlib::XWhitePixel(display, screen);

            let width = logical_to_physical(settings.width, scale_factor);
            let height = logical_to_physical(settings.height, scale_factor);

            let window =
                xlib::XCreateSimpleWindow(display, root, 0, 0, width, height, 0, white, black);

            if let Ok(c_title) = CString::new(settings.title.as_str()) {
                xlib::XStoreName(display, window, c_title.as_ptr());
            }

            // Initialize waker target
            waker.set_target(display, window);
            let wake_atom = waker.wake_atom().unwrap();

            // Select Input Events
            xlib::XSelectInput(
                display,
                window,
                xlib::KeyPressMask
                    | xlib::KeyReleaseMask
                    | xlib::ButtonPressMask
                    | xlib::ButtonReleaseMask
                    | xlib::PointerMotionMask
                    | xlib::StructureNotifyMask
                    | xlib::FocusChangeMask
                    | xlib::ExposureMask
                    | xlib::PropertyChangeMask,
            );

            // Set WM Protocols (for close button)
            xlib::XSetWMProtocols(display, window, &wm_delete_window as *const _ as *mut _, 1);

            // Create Graphics Context
            let gc = xlib::XCreateGC(display, window, 0, ptr::null_mut());
            xlib::XSetForeground(display, gc, white);
            xlib::XSetBackground(display, gc, black);

            // Map and Flush
            xlib::XMapWindow(display, window);
            xlib::XFlush(display);

            Ok(Self {
                connection: Arc::clone(connection),
                waker: waker.clone(),
                screen,
                window,
                gc,
                wm_delete_window,
                atoms,
                wake_atom,
                xrm_db,
                width,
                height,
                scale_factor,
                clipboard_data: String::new(),
                primary_data: String::new(),
            })
        }
    }

    /// Query Xft.dpi from X resources.
    fn query_scale_factor(xrm_db: Option<xlib::XrmDatabase>) -> f64 {
        let Some(xrm_db) = xrm_db else {
            return 1.0;
        };
        unsafe {
            let name = CString::new("Xft.dpi").unwrap();
            let class = CString::new("Xft.Dpi").unwrap();
            let mut type_return: *mut c_char = ptr::null_mut();
            let mut value_return: xlib::XrmValue = mem::zeroed();

            if xlib::XrmGetResource(
                xrm_db,
                name.as_ptr(),
                class.as_ptr(),
                &mut type_return,
                &mut value_return,
            ) == xlib::True
                && !value_return.addr.is_null()
                && let Ok(dpi_str) = CStr::from_ptr(value_return.addr as *const c_char).to_str()
            {
                let scale = scale_factor_from_dpi(dpi_str);
                info!("X11: Xft.dpi = {:?}, scale = {:.2}", dpi_str, scale);
                return scale;
            }
            1.0
        }
    }

    /// Show a shared segment: ask the server to read it in place, and tell us when it has
    /// (`send_event = True`, a `ShmCompletion` naming the segment). Flushed, never synced: the
    /// request is a few bytes, and waiting for the server is what the completion event is for.
    pub fn show_shared(&self, segment: &SharedSegment) -> Result<(), RuntimeError> {
        // SAFETY: the segment's image and the window belong to this connection and are live.
        unsafe {
            let image = segment.image();
            let (width, height) = ((*image).width as u32, (*image).height as u32);
            let sent = xshm::XShmPutImage(
                self.display(),
                self.window,
                self.gc,
                image,
                0,
                0,
                0,
                0,
                width,
                height,
                xlib::True,
            );
            if sent == xlib::False {
                return Err(RuntimeError::XShmPutImageFailed);
            }
            xlib::XFlush(self.display());
        }
        Ok(())
    }

    /// Copy a heap frame into the window through `XPutImage`, reading its rows `frame.pitch()`
    /// apart. Xlib has copied every pixel into the request stream when this returns, so the
    /// frame is free again.
    pub fn show_heap(&self, frame: &PlatformFrame) -> Result<(), RuntimeError> {
        unsafe {
            let depth = xlib::XDefaultDepth(self.display(), self.screen);
            let visual = xlib::XDefaultVisual(self.display(), self.screen);
            // Xlib only reads through this pointer (`XPutImage`), and the image's data is
            // detached below before `XDestroyImage` could free it.
            let data_ptr = frame.as_bytes().as_ptr() as *mut c_char;
            let bytes_per_line = c_int::try_from(frame.bytes_per_row())
                .expect("X11: a frame row wider than c_int bytes cannot be an XImage");

            let image = xlib::XCreateImage(
                self.display(),
                visual,
                depth as u32,
                xlib::ZPixmap,
                0,
                data_ptr,
                frame.width as u32,
                frame.height as u32,
                32,
                bytes_per_line,
            );
            if image.is_null() {
                return Err(RuntimeError::XCreateImageFailed);
            }
            xlib::XPutImage(
                self.display(),
                self.window,
                self.gc,
                image,
                0,
                0,
                0,
                0,
                frame.width as u32,
                frame.height as u32,
            );
            // Detach the data first, so XDestroyImage cannot free the frame's memory.
            (*image).data = ptr::null_mut();
            xlib::XDestroyImage(image);
            xlib::XFlush(self.display());
        }
        Ok(())
    }

    pub fn set_title(&self, title: &str) {
        unsafe {
            if let Ok(c_title) = CString::new(title) {
                xlib::XStoreName(self.display(), self.window, c_title.as_ptr());
                xlib::XFlush(self.display());
            }
        }
    }

    pub fn set_size(&self, width: u32, height: u32) {
        let physical_width = logical_to_physical(width, self.scale_factor);
        let physical_height = logical_to_physical(height, self.scale_factor);
        unsafe {
            xlib::XResizeWindow(self.display(), self.window, physical_width, physical_height);
            xlib::XFlush(self.display());
        }
    }

    pub fn set_cursor(&self, icon: CursorIcon) {
        unsafe {
            let shape = match icon {
                CursorIcon::Default => XC_ARROW,
                CursorIcon::Pointer => XC_HAND2,
                CursorIcon::Text => XC_XTERM,
            };
            let cursor = xlib::XCreateFontCursor(self.display(), shape);
            xlib::XDefineCursor(self.display(), self.window, cursor);
            xlib::XFreeCursor(self.display(), cursor);
            xlib::XFlush(self.display());
        }
    }

    /// Takes ownership of a selection, offering `text` to whoever asks.
    pub fn copy(&mut self, selection: Selection, text: String) {
        let atom = match selection {
            Selection::Clipboard => {
                self.clipboard_data = text;
                self.atoms.clipboard
            }
            Selection::Primary => {
                self.primary_data = text;
                xlib::XA_PRIMARY
            }
        };
        unsafe {
            xlib::XSetSelectionOwner(self.display(), atom, self.window, xlib::CurrentTime);
            xlib::XFlush(self.display());
        }
    }

    /// The text this window offers for a selection atom, if it is one it
    /// can own.
    #[must_use]
    pub fn selection_data(&self, selection_atom: xlib::Atom) -> Option<&str> {
        match selection_atom {
            atom if atom == self.atoms.clipboard => Some(&self.clipboard_data),
            xlib::XA_PRIMARY => Some(&self.primary_data),
            _ => None,
        }
    }

    /// The selection an X atom names, if it is one this window reads.
    #[must_use]
    pub fn selection_named(&self, atom: xlib::Atom) -> Option<Selection> {
        match atom {
            atom if atom == self.atoms.clipboard => Some(Selection::Clipboard),
            xlib::XA_PRIMARY => Some(Selection::Primary),
            _ => None,
        }
    }

    pub fn request_paste(&self, selection: Selection) {
        let selection_atom = match selection {
            Selection::Clipboard => self.atoms.clipboard,
            Selection::Primary => xlib::XA_PRIMARY,
        };
        unsafe {
            // The converted text lands in a property of the same name, which
            // is what the SelectionNotify handler reads back.
            xlib::XConvertSelection(
                self.display(),
                selection_atom,
                self.atoms.utf8_string,
                selection_atom,
                self.window,
                xlib::CurrentTime,
            );
            xlib::XFlush(self.display());
        }
    }

    /// Asks the window manager to toggle full screen (EWMH `_NET_WM_STATE`).
    pub fn toggle_fullscreen(&self) {
        /// `_NET_WM_STATE_TOGGLE`, the EWMH action.
        const NET_WM_STATE_TOGGLE: std::os::raw::c_long = 2;
        /// The request's source indication: a normal application.
        const SOURCE_APPLICATION: std::os::raw::c_long = 1;
        unsafe {
            let intern = |name: &[u8]| {
                xlib::XInternAtom(self.display(), name.as_ptr() as *const c_char, xlib::False)
            };
            let wm_state = intern(b"_NET_WM_STATE\0");
            let fullscreen = intern(b"_NET_WM_STATE_FULLSCREEN\0");

            let mut message: xlib::XClientMessageEvent = mem::zeroed();
            message.type_ = xlib::ClientMessage;
            message.window = self.window;
            message.message_type = wm_state;
            message.format = 32;
            message.data.set_long(0, NET_WM_STATE_TOGGLE);
            message.data.set_long(1, fullscreen as std::os::raw::c_long);
            message.data.set_long(3, SOURCE_APPLICATION);

            let mut event = xlib::XEvent {
                client_message: message,
            };
            xlib::XSendEvent(
                self.display(),
                xlib::XDefaultRootWindow(self.display()),
                xlib::False,
                xlib::SubstructureRedirectMask | xlib::SubstructureNotifyMask,
                &mut event,
            );
            xlib::XFlush(self.display());
        }
    }

    pub fn show(&self) {
        unsafe {
            xlib::XMapRaised(self.display(), self.window);
            xlib::XFlush(self.display());
        }
    }

    pub fn hide(&self) {
        unsafe {
            xlib::XUnmapWindow(self.display(), self.window);
            xlib::XFlush(self.display());
        }
    }

    pub fn bell(&self) {
        unsafe {
            xlib::XBell(self.display(), 0);
            xlib::XFlush(self.display());
        }
    }
}

impl Drop for X11Window {
    fn drop(&mut self) {
        // Clear waker first - prevents BadWindow errors from XSendEvent
        // after we destroy the window below.
        self.waker.clear_target();

        unsafe {
            if let Some(xrm_db) = self.xrm_db {
                xlib::XrmDestroyDatabase(xrm_db);
            }
            xlib::XFreeGC(self.display(), self.gc);
            xlib::XDestroyWindow(self.display(), self.window);
            // The connection closes when its last holder does, which may be a frame.
            xlib::XFlush(self.display());
        }
        info!("X11Window dropped - resources cleaned up");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_factor_from_valid_dpi_values() {
        assert_eq!(scale_factor_from_dpi("96"), 1.0);
        assert_eq!(scale_factor_from_dpi("120"), 1.25);
        assert_eq!(scale_factor_from_dpi("144"), 1.5);
        assert_eq!(scale_factor_from_dpi("192"), 2.0);
        assert_eq!(scale_factor_from_dpi(" 192.0 \n"), 2.0);
    }

    #[test]
    fn scale_factor_falls_back_to_one_for_invalid_or_non_positive_dpi() {
        for invalid in [
            "0",
            "-0",
            "-96",
            "-192.5",
            "NaN",
            "inf",
            "-inf",
            "not-a-number",
            "",
            "   ",
            "1e-320",
        ] {
            assert_eq!(
                scale_factor_from_dpi(invalid),
                1.0,
                "expected fallback 1.0 for Xft.dpi = {invalid:?}"
            );
        }
    }

    #[test]
    fn logical_to_physical_scales_dimensions_across_dpi_factors() {
        for (scale, expected_w, expected_h) in [
            (1.0, 800, 600),
            (1.25, 1000, 750),
            (1.5, 1200, 900),
            (2.0, 1600, 1200),
        ] {
            assert_eq!(logical_to_physical(800, scale), expected_w);
            assert_eq!(logical_to_physical(600, scale), expected_h);
        }
        assert_eq!(logical_to_physical(0, 2.0), 1);
    }

    #[test]
    fn physical_to_logical_scales_dimensions_and_enforces_minimum_one() {
        for (scale, phys_w, phys_h, expected_w, expected_h) in [
            (1.0, 800, 600, 800, 600),
            (1.25, 1000, 750, 800, 600),
            (1.5, 1200, 900, 800, 600),
            (2.0, 1600, 1200, 800, 600),
        ] {
            assert_eq!(physical_to_logical(phys_w, scale), expected_w);
            assert_eq!(physical_to_logical(phys_h, scale), expected_h);
        }

        // Minimum of 1 logical point for tiny or zero device sizes.
        assert_eq!(physical_to_logical(0, 2.0), 1);
        assert_eq!(physical_to_logical(1, 2.0), 1);

        // Round-trip stability for fractional scales.
        for scale in [1.0, 1.25, 1.5, 2.0] {
            for logical in [1, 799, 800, 801, 1280] {
                let physical = logical_to_physical(logical, scale);
                assert_eq!(physical_to_logical(physical, scale), logical);
            }
        }
    }

    #[test]
    fn physical_coord_to_logical_preserves_cell_boundaries() {
        // At 2.0x with a 10pt cell, device pixels 0..=19 belong to cell 0 (logical 0..=9),
        // and pixel 20 starts cell 1 (logical 10).
        assert_eq!(physical_coord_to_logical(0, 2.0), 0);
        assert_eq!(physical_coord_to_logical(19, 2.0), 9);
        assert_eq!(physical_coord_to_logical(20, 2.0), 10);

        // Fractional scales: 1.25x and 1.5x.
        assert_eq!(physical_coord_to_logical(12, 1.25), 9);
        assert_eq!(physical_coord_to_logical(13, 1.25), 10);
        assert_eq!(physical_coord_to_logical(14, 1.5), 9);
        assert_eq!(physical_coord_to_logical(15, 1.5), 10);

        // 1.0x identity and negative coordinates during pointer drags outside window.
        assert_eq!(physical_coord_to_logical(42, 1.0), 42);
        assert_eq!(physical_coord_to_logical(-1, 2.0), -1);
    }
}
