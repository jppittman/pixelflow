#![expect(
    clippy::manual_c_str_literals,
    clippy::must_use_candidate,
    reason = "this internal wrapper mirrors Objective-C runtime conventions and ABI encodings"
)]

use crate::api::public::{ColorSpace, WindowDescriptor};
use crate::display::messages::{Window, WindowMeta};
use crate::display::ops::{DriverOut, PlatformOps};
use crate::error::RuntimeError;
use crate::platform::PlatformFrame;
use crate::platform::macos::cocoa::{self, NSPoint, NSRect, NSSize, NSView, NSWindow};
use crate::platform::macos::display_link::DisplayLink;
use crate::platform::macos::platform::MetalOps;
use crate::platform::macos::surface::Unlocked;
use crate::platform::macos::sys::{self, BOOL, Id, NO, YES};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

/// NSWindow pointers whose delegate received `windowWillClose:` and which the
/// platform pump has not yet reported to the engine. AppKit invokes the
/// delegate synchronously on the main thread while the pump routes the click
/// through `sendEvent:`; the pump drains this queue at the end of the same
/// handle_os pass and emits `DisplayEvent::CloseRequested`.
/// `kCAGravityTopLeft`.
const CONTENTS_GRAVITY_TOP_LEFT: &str = "topLeft";

/// A window's presentation state, for tests and diagnosis: see [`MacWindow::presentation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Presentation {
    /// A frame is the layer's contents.
    pub shown: bool,
    /// Displaced frames not yet given back.
    pub held: usize,
    /// The display link is firing.
    pub link_running: bool,
}

static CLOSED_WINDOWS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Take all windows closed since the last drain.
pub(crate) fn drain_closed_windows() -> Vec<usize> {
    std::mem::take(&mut *CLOSED_WINDOWS.lock().expect("closed-window queue poisoned"))
}

/// (NSWindow pointer, new backingScaleFactor) pairs reported by
/// `windowDidChangeBackingProperties:` and not yet drained by the pump.
/// Fires when a window moves between displays with different DPI.
static SCALE_CHANGES: Mutex<Vec<(usize, f64)>> = Mutex::new(Vec::new());

/// Take all backing-scale changes since the last drain.
pub(crate) fn drain_scale_changes() -> Vec<(usize, f64)> {
    std::mem::take(&mut *SCALE_CHANGES.lock().expect("scale-change queue poisoned"))
}

extern "C" fn window_will_close(_this: sys::Id, _cmd: sys::Sel, notification: sys::Id) {
    unsafe {
        let window: sys::Id = sys::send(notification, sys::sel(b"object\0"));
        CLOSED_WINDOWS
            .lock()
            .expect("closed-window queue poisoned")
            .push(window as usize);
    }
}

extern "C" fn window_did_change_backing_properties(
    _this: sys::Id,
    _cmd: sys::Sel,
    notification: sys::Id,
) {
    unsafe {
        let window: sys::Id = sys::send(notification, sys::sel(b"object\0"));
        let scale: f64 = sys::send(window, sys::sel(b"backingScaleFactor\0"));
        SCALE_CHANGES
            .lock()
            .expect("scale-change queue poisoned")
            .push((window as usize, scale));
    }
}

/// The Objective-C delegate class, registered once per process.
fn delegate_class() -> sys::Class {
    static CLASS: OnceLock<usize> = OnceLock::new();
    *CLASS.get_or_init(|| unsafe {
        let superclass = sys::class(b"NSObject\0");
        let cls = sys::objc_allocateClassPair(superclass, b"PixelflowWindowDelegate\0".as_ptr(), 0);
        assert!(
            !cls.is_null(),
            "failed to allocate PixelflowWindowDelegate class"
        );
        let added = sys::class_addMethod(
            cls,
            sys::sel(b"windowWillClose:\0"),
            window_will_close as *const c_void,
            // v@:@ — returns void, takes (self, _cmd, notification)
            b"v@:@\0".as_ptr(),
        );
        assert!(added == YES, "failed to add windowWillClose: method");
        let added = sys::class_addMethod(
            cls,
            sys::sel(b"windowDidChangeBackingProperties:\0"),
            window_did_change_backing_properties as *const c_void,
            b"v@:@\0".as_ptr(),
        );
        assert!(
            added == YES,
            "failed to add windowDidChangeBackingProperties: method"
        );
        sys::objc_registerClassPair(cls);
        cls as usize
    }) as sys::Class
}

/// `NSViewLayerContentsRedrawNever`: AppKit never redraws the view's backing layer, so the
/// contents it shows are only ever the surface [`MacWindow::present`] set.
const LAYER_CONTENTS_REDRAW_NEVER: isize = 0;

pub struct MacWindow {
    pub(crate) window: NSWindow,
    pub(crate) view: NSView,
    /// The view's backing layer, a plain `CALayer` whose contents are the shown surface.
    pub(crate) layer: Id,
    /// Retained delegate instance.
    #[expect(dead_code, reason = "held: NSWindow's `delegate` property is weak")]
    delegate: Id,
    /// Fires while `held` is not empty.
    link: DisplayLink,
    /// The frame the layer shows. Not checked for release: it is in use until displaced.
    shown: Option<OnScreen>,
    /// Frames displaced from the layer that the window server may still be reading.
    held: Vec<OnScreen>,
    /// What the window's color values mean: every surface allocated for it is tagged with it.
    color_space: ColorSpace,
    pub(crate) current_width: u32,
    pub(crate) current_height: u32,
}

/// A frame the window server may be reading: its surface unlocked, so it cannot be written, and
/// what is needed to make it a `Window` again.
#[derive(Debug)]
struct OnScreen {
    surface: Unlocked,
    meta: WindowMeta,
    width: u32,
    height: u32,
    pitch: u32,
}

impl OnScreen {
    fn unlock(window: Window) -> Self {
        let (frame, meta) = window.tear();
        let (width, height, pitch) = (frame.width, frame.height, frame.pitch());
        let narrow = |n: usize| u32::try_from(n).expect("a frame extent past u32");
        Self {
            surface: frame.data.unlock(),
            meta,
            width: narrow(width),
            height: narrow(height),
            pitch: narrow(pitch),
        }
    }

    /// Locked again, so it is a frame the renderer may write.
    fn lock(self) -> Window {
        let frame =
            PlatformFrame::from_memory(self.surface.lock(), self.width, self.height, self.pitch);
        Window::rejoin(frame, self.meta)
    }
}

impl MacWindow {
    pub fn new(desc: WindowDescriptor) -> Result<Self, RuntimeError> {
        let rect = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(desc.width as f64, desc.height as f64),
        );

        // NSWindowStyleMask: Titled | Closable | Miniaturizable | Resizable
        let style_mask = 1 | 2 | 4 | 8;
        // NSBackingStoreBuffered = 2
        let backing = 2;

        let window = NSWindow::alloc().init_with_content_rect(rect, style_mask, backing, false);
        window.set_title(&desc.title);

        // We keep messaging this pointer (poll_resize, present) until the pump
        // reports the close to the engine, so the window must outlive `close`.
        // AppKit's default for titled windows is releasedWhenClosed = YES.
        let delegate = unsafe {
            sys::send_1::<(), BOOL>(window.0, sys::sel(b"setReleasedWhenClosed:\0"), NO);

            let cls = delegate_class();
            let instance: Id = sys::send(sys::send(cls, sys::sel(b"alloc\0")), sys::sel(b"init\0"));
            assert!(
                !instance.is_null(),
                "failed to instantiate PixelflowWindowDelegate"
            );
            sys::send_1::<(), Id>(window.0, sys::sel(b"setDelegate:\0"), instance);
            instance
        };

        let view = NSView::alloc().init_with_frame(rect);
        window.set_content_view(view);

        // The view's own backing layer, a plain CALayer: its contents are an IOSurface the
        // window server reads directly (zero-copy presentation §3.8). Gravity top-left, so a
        // resize shows the old frame at its size until the new one arrives rather than
        // stretching it; row 0 of the surface is the top of the view.
        let layer = unsafe {
            view.set_wants_layer(true);
            sys::send_1::<(), isize>(
                view.0,
                sys::sel(b"setLayerContentsRedrawPolicy:\0"),
                LAYER_CONTENTS_REDRAW_NEVER,
            );
            let layer: Id = sys::send(view.0, sys::sel(b"layer\0"));
            assert!(!layer.is_null(), "a view with wantsLayer has no layer");
            let gravity = cocoa::make_nsstring(CONTENTS_GRAVITY_TOP_LEFT);
            sys::send_1::<(), Id>(layer, sys::sel(b"setContentsGravity:\0"), gravity);
            sys::send::<()>(gravity, sys::sel(b"release\0"));
            let scale: f64 = sys::send(window.0, sys::sel(b"backingScaleFactor\0"));
            sys::send_1::<(), f64>(layer, sys::sel(b"setContentsScale:\0"), scale);
            layer
        };
        let link = DisplayLink::for_view(view.0);

        window.make_key_and_order_front();

        // Center window?
        unsafe {
            sys::send::<()>(window.0, sys::sel(b"center\0"));
        }

        Ok(Self {
            window,
            view,
            layer,
            delegate,
            link,
            shown: None,
            // At most every frame but the shown one is held; sized once so a present never allocates.
            held: Vec::with_capacity(<MetalOps as PlatformOps>::FRAMES),
            color_space: desc.color_space,
            current_width: desc.width,
            current_height: desc.height,
        })
    }
}

impl MacWindow {
    pub fn set_title(&mut self, title: &str) {
        self.window.set_title(title);
    }

    pub fn set_size(&mut self, width: u32, height: u32) {
        let size = sys::CGSize {
            width: width as f64,
            height: height as f64,
        };
        unsafe {
            // Need to get current origin to keep it in place, or just set size?
            // "setContentSize:" is easier for content variance.
            sys::send_1::<(), sys::CGSize>(self.window.0, sys::sel(b"setContentSize:\0"), size);
        }
    }

    pub fn size(&self) -> (u32, u32) {
        (self.current_width, self.current_height)
    }

    /// What this window's color values mean.
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    pub fn scale_factor(&self) -> f64 {
        unsafe {
            let scale: f64 = sys::send(self.window.0, sys::sel(b"backingScaleFactor\0"));
            scale
        }
    }

    /// Frame-buffer size in device pixels: content bounds (points) × backing
    /// scale. This is the sample lattice the scene is rasterized onto; the
    /// `Window`'s `width_px`/`height_px` stay in points for layout and input.
    pub fn pixel_size(&self) -> (u32, u32) {
        let scale = self.scale_factor();
        assert!(
            scale.is_finite() && scale > 0.0,
            "invalid backingScaleFactor: {scale}"
        );
        let w = (self.current_width as f64 * scale).round() as u32;
        let h = (self.current_height as f64 * scale).round() as u32;
        (w, h)
    }

    pub fn set_cursor(&mut self, icon: crate::api::public::CursorIcon) {
        use crate::api::public::CursorIcon;
        unsafe {
            let cursor_class = sys::class(b"NSCursor\0");
            let cursor: Id = match icon {
                CursorIcon::Default => sys::send(cursor_class, sys::sel(b"arrowCursor\0")),
                CursorIcon::Pointer => sys::send(cursor_class, sys::sel(b"pointingHandCursor\0")),
                CursorIcon::Text => sys::send(cursor_class, sys::sel(b"IBeamCursor\0")),
            };
            sys::send::<()>(cursor, sys::sel(b"set\0"));
        }
    }

    pub(super) fn observe_refresh(&mut self) {
        self.link.observe();
    }

    pub(super) fn take_refresh(&self) -> Option<crate::vsync_actor::Refresh> {
        let refresh = self.link.take_refresh()?;
        // SAFETY: AppKit owns this live window on the main thread.
        let state: usize = unsafe { sys::send(self.window.0, sys::sel(b"occlusionState\0")) };
        const VISIBLE: usize = 1 << 1;
        (state & VISIBLE != 0).then_some(refresh)
    }

    pub fn show(&mut self) {
        self.window.make_key_and_order_front();
    }

    pub fn hide(&mut self) {
        unsafe {
            sys::send::<()>(self.window.0, sys::sel(b"orderOut:\0"));
        }
    }

    /// Enters full screen as its own space, or leaves it.
    pub fn toggle_fullscreen(&mut self) {
        /// `NSWindowCollectionBehaviorFullScreenPrimary`: the window may be
        /// the one a full-screen space is made for.
        const FULL_SCREEN_PRIMARY: usize = 1 << 7;
        unsafe {
            let behavior: usize = sys::send(self.window.0, sys::sel(b"collectionBehavior\0"));
            sys::send_1::<(), usize>(
                self.window.0,
                sys::sel(b"setCollectionBehavior:\0"),
                behavior | FULL_SCREEN_PRIMARY,
            );
            sys::send_1::<(), Id>(
                self.window.0,
                sys::sel(b"toggleFullScreen:\0"),
                std::ptr::null_mut(),
            );
        }
    }

    pub fn request_redraw(&mut self) {
        unsafe {
            sys::send_1::<(), BOOL>(self.view.0, sys::sel(b"setNeedsDisplay:\0"), YES);
        }
    }

    /// Show `window`'s frame: unlock its surface and make it the layer's contents, in one
    /// transaction with implicit animations off. Nothing reads or copies the pixels here.
    ///
    /// The frame stays with the window while shown. The one it displaces is held until the
    /// window server lets go of it ([`release_unused`](Self::release_unused)), and the display
    /// link runs while anything is held.
    pub fn present(&mut self, window: Window) {
        let scale = window.scale;
        let shown = OnScreen::unlock(window);
        unsafe {
            let transaction = sys::class(b"CATransaction\0");
            sys::send::<()>(transaction, sys::sel(b"begin\0"));
            sys::send_1::<(), BOOL>(transaction, sys::sel(b"setDisableActions:\0"), YES);
            // One frame pixel is one device pixel at the density the frame was drawn for.
            sys::send_1::<(), f64>(self.layer, sys::sel(b"setContentsScale:\0"), scale);
            // The IOSurfaceRef is the `id` itself; the layer retains it.
            sys::send_1::<(), Id>(
                self.layer,
                sys::sel(b"setContents:\0"),
                shown.surface.as_contents(),
            );
            sys::send::<()>(transaction, sys::sel(b"commit\0"));
        }
        if let Some(displaced) = self.shown.replace(shown) {
            self.held.push(displaced);
        }
        self.link.follow(self.held.len());
    }

    /// Give back, through `out`, every displaced frame the window server no longer reads,
    /// locked again so it can be lent. Each leaves `held` as it is given back, so none is given
    /// back twice. Returns whether any was.
    ///
    /// Called at every `handle_os` pass, which the display link's refresh wakes while anything
    /// is held; there is no other clock.
    pub fn release_unused(&mut self, out: &mut DriverOut) -> bool {
        let before = self.held.len();
        let mut i = 0;
        while i < self.held.len() {
            match self.held[i].surface.is_in_use() {
                true => i += 1,
                false => out.blitted(self.held.swap_remove(i).lock()),
            }
        }
        self.link.follow(self.held.len());
        self.held.len() != before
    }

    /// Whether a frame is shown, how many displaced frames are held, and whether the display
    /// link is running.
    pub fn presentation(&self) -> Presentation {
        Presentation {
            shown: self.shown.is_some(),
            held: self.held.len(),
            link_running: self.link.is_running(),
        }
    }

    pub fn poll_resize(&mut self) -> Option<(u32, u32)> {
        unsafe {
            // View frame relative to window content rect
            // frame includes title bar, so we use contentView bounds for accuracy.
            // Check content view frame? frame includes title bar.
            // We want content size.
            let view: sys::Id = sys::send(self.window.0, sys::sel(b"contentView\0"));
            let bounds: sys::CGRect = sys::send(view, sys::sel(b"bounds\0"));

            let width = bounds.size.width as u32;
            let height = bounds.size.height as u32;

            if width != self.current_width || height != self.current_height {
                self.current_width = width;
                self.current_height = height;
                return Some((width, height));
            }
        }
        None
    }
}

#[cfg(test)]
#[cfg(target_os = "macos")]
mod tests {
    use super::*;
    use crate::platform::macos::sys::{self, Id};

    #[test]
    #[ignore = "Requires the main thread of a process with a window server"]
    fn window_creation() {
        let desc = WindowDescriptor {
            width: 800,
            height: 600,
            title: "Test Window".to_string(),
            ..Default::default()
        };

        let window = MacWindow::new(desc).expect("Failed to create window");

        // Verify window is not null
        assert!(!window.window.0.is_null());

        // Verify view is not null
        assert!(!window.view.0.is_null());

        // Verify initial size
        assert_eq!(window.size(), (800, 600));
    }

    #[test]
    #[ignore = "Requires the main thread of a process with a window server"]
    fn resize_state() {
        let desc = WindowDescriptor {
            width: 200,
            height: 200,
            title: "Resize Test".to_string(),
            ..Default::default()
        };
        let mut window = MacWindow::new(desc).expect("Failed to create window");

        // Simulate resize by calling set_size (which calls setContentSize:)
        window.set_size(400, 300);

        // Check internal state
        // Note: poll_resize relies on the actual window reporting a new size.
        // In a headless CI environment without a real window server, this might not reflect immediately
        // or might need a runloop spin.
        // However, we can check if our wrapper updated its tracker if we trust set_size to do so,
        // OR we trust poll_resize to return Some if the OS updated it.
        // Let's rely on poll_resize returning the new size if the OS processed the setContentSize.

        // spin runloop briefly? (Not easily possible without NSRunLoop access)
        // Instead, valid that we can set it.

        // We'll trust checking the window's content view frame directly via sys
        unsafe {
            let view: Id = sys::send(window.window.0, sys::sel(b"contentView\0"));
            let bounds: sys::CGRect = sys::send(view, sys::sel(b"bounds\0"));
            assert_eq!(bounds.size.width as u32, 400);
            assert_eq!(bounds.size.height as u32, 300);
        }
    }

    #[test]
    fn abi_alignment() {
        // CGSize is two CGFloats (f64 on 64-bit macOS): `setContentSize:` takes it by value.
        use std::mem;
        assert_eq!(mem::size_of::<sys::CGSize>(), 16);
        assert_eq!(mem::align_of::<sys::CGSize>(), 8);
    }
}
