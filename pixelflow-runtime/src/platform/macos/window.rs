#![expect(
    clippy::manual_c_str_literals,
    clippy::must_use_candidate,
    reason = "this internal wrapper mirrors Objective-C runtime conventions and ABI encodings"
)]

use crate::api::public::WindowDescriptor;
use crate::display::messages::Window;
use crate::error::RuntimeError;
use crate::platform::macos::cocoa::{NSPoint, NSRect, NSSize, NSView, NSWindow};
use crate::platform::macos::sys::{self, Id, BOOL, NO, YES};
use crate::platform::waker::wake_cocoa;
use std::ffi::c_void;
use std::sync::{mpsc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

/// NSWindow pointers whose delegate received `windowWillClose:` and which the
/// platform pump has not yet reported to the engine. AppKit invokes the
/// delegate synchronously on the main thread while the pump routes the click
/// through `sendEvent:`; the pump drains this queue at the end of the same
/// handle_os pass and emits `DisplayEvent::CloseRequested`.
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

/// Thread-safe retained handle to a `CAMetalLayer`.
///
/// Metal drawable acquisition (`nextDrawable`), texture upload (`replaceRegion:...`),
/// and presentation (`present`) are thread-safe on `CAMetalLayer`. The layer is
/// retained when moved to the presenter thread and released deterministically when
/// the presenter thread exits.
struct SendMetalLayer(Id);

// SAFETY: `CAMetalLayer` is retained on creation and only messaged with Metal
// presentation selectors (`nextDrawable`, `texture`, `replaceRegion:...`, `present`,
// `release`) from the dedicated presenter thread.
unsafe impl Send for SendMetalLayer {}

impl Drop for SendMetalLayer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                sys::send::<()>(self.0, sys::sel(b"release\0"));
            }
        }
    }
}

/// Upload and present a frame to a `CAMetalLayer` inside a local `NSAutoreleasePool`.
///
/// Background threads do not have a default autorelease pool; wrapping each frame
/// ensures the autoreleased `CAMetalDrawable` is released promptly instead of
/// exhausting the layer's drawable pool.
unsafe fn present_to_layer(
    layer: Id,
    frame: &pixelflow_graphics::render::Frame<pixelflow_graphics::render::color::Rgba8>,
) {
    let cls_pool = sys::class(b"NSAutoreleasePool\0");
    let pool: Id = sys::send(
        sys::send(cls_pool, sys::sel(b"alloc\0")),
        sys::sel(b"init\0"),
    );

    let drawable: Id = sys::send(layer, sys::sel(b"nextDrawable\0"));
    if !drawable.is_null() {
        let texture: Id = sys::send(drawable, sys::sel(b"texture\0"));

        let region = sys::MTLRegion::new_2d(0, 0, frame.width, frame.height);
        let bytes = frame.as_bytes().as_ptr() as *const c_void;
        let bytes_per_row = frame.width * 4;

        sys::send_4::<(), sys::MTLRegion, usize, *const c_void, usize>(
            texture,
            sys::sel(b"replaceRegion:mipmapLevel:withBytes:bytesPerRow:\0"),
            region,
            0,
            bytes,
            bytes_per_row,
        );

        sys::send::<()>(drawable, sys::sel(b"present\0"));
    }

    if !pool.is_null() {
        sys::send::<()>(pool, sys::sel(b"release\0"));
    }
}

/// Dedicated off-thread Metal presenter.
///
/// Runs `nextDrawable`, `replaceRegion:mipmapLevel:withBytes:bytesPerRow:`, and
/// `present` off the Cocoa main thread so `NSApplication` input polling never
/// stalls on VSync or texture upload.
struct MetalPresenter {
    work_tx: Option<mpsc::Sender<Window>>,
    done_rx: mpsc::Receiver<Window>,
    thread: Option<JoinHandle<()>>,
}

impl MetalPresenter {
    fn new(layer: Id) -> Self {
        unsafe {
            sys::send::<Id>(layer, sys::sel(b"retain\0"));
        }
        let retained_layer = SendMetalLayer(layer);
        let (work_tx, work_rx) = mpsc::channel::<Window>();
        let (done_tx, done_rx) = mpsc::channel::<Window>();

        let thread = thread::Builder::new()
            .name("metal-presenter".to_string())
            .spawn(move || {
                let layer_guard = retained_layer;
                while let Ok(window) = work_rx.recv() {
                    unsafe {
                        present_to_layer(layer_guard.0, &window.frame);
                    }
                    if done_tx.send(window).is_err() {
                        break;
                    }
                    wake_cocoa();
                }
                // `layer_guard` drops here, releasing the retained CAMetalLayer.
            })
            .expect("failed to spawn metal-presenter thread");

        Self {
            work_tx: Some(work_tx),
            done_rx,
            thread: Some(thread),
        }
    }

    fn submit(&self, window: Window) -> Result<(), Window> {
        let Some(tx) = &self.work_tx else {
            return Err(window);
        };
        tx.send(window).map_err(|err| err.0)
    }

    fn try_recv_blitted(&self) -> Option<Window> {
        self.done_rx.try_recv().ok()
    }
}

impl Drop for MetalPresenter {
    fn drop(&mut self) {
        drop(self.work_tx.take());
        if let Some(handle) = self.thread.take() {
            if let Err(err) = handle.join() {
                log::error!("MetalPresenter thread panicked during shutdown: {:?}", err);
            }
        }
    }
}

pub struct MacWindow {
    pub(crate) window: NSWindow,
    pub(crate) view: NSView,
    pub(crate) layer: Id, // CAMetalLayer
    /// Retained delegate instance; NSWindow's `delegate` property is weak.
    #[allow(dead_code)]
    delegate: Id,
    pub(crate) current_width: u32,
    pub(crate) current_height: u32,
    /// Last applied `CAMetalLayer.drawableSize` so `setDrawableSize:` runs only on changes.
    drawable_size: Option<(usize, usize)>,
    /// Dedicated Metal presentation thread (joined deterministically on Drop).
    presenter: Option<MetalPresenter>,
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

        // Create Metal Layer
        let layer = unsafe {
            let cls = sys::class(b"CAMetalLayer\0");
            sys::send(cls, sys::sel(b"layer\0"))
        };

        unsafe {
            // [layer setDevice: MTLCreateSystemDefaultDevice()]
            #[link(name = "Metal", kind = "framework")]
            extern "C" {
                fn MTLCreateSystemDefaultDevice() -> Id;
            }
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return Err(RuntimeError::MetalDeviceError);
            }
            sys::send_1::<(), Id>(layer, sys::sel(b"setDevice:\0"), device);

            // [layer setPixelFormat: 70 (RGBA8Unorm)]
            sys::send_1::<(), u64>(layer, sys::sel(b"setPixelFormat:\0"), 70);

            // [layer setFramebufferOnly: YES] - optimization
            sys::send_1::<(), BOOL>(layer, sys::sel(b"setFramebufferOnly:\0"), YES);

            // Enable display sync - hardware VSync handles frame pacing
            sys::send_1::<(), BOOL>(layer, sys::sel(b"setDisplaySyncEnabled:\0"), YES);

            // [view setLayer: layer]
            sys::send_1::<(), Id>(view.0, sys::sel(b"setLayer:\0"), layer);

            // [view setWantsLayer: YES]
            view.set_wants_layer(true);
        }

        window.set_content_view(view);
        window.make_key_and_order_front();

        // Center window?
        unsafe {
            sys::send::<()>(window.0, sys::sel(b"center\0"));
        }

        let presenter = MetalPresenter::new(layer);

        Ok(Self {
            window,
            view,
            layer,
            delegate,
            current_width: desc.width,
            current_height: desc.height,
            drawable_size: None,
            presenter: Some(presenter),
        })
    }
}

impl Drop for MacWindow {
    fn drop(&mut self) {
        // Join the presenter thread and release its retained CAMetalLayer reference
        // deterministically before tearing down the window.
        drop(self.presenter.take());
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

    /// Update `CAMetalLayer.drawableSize` only when the frame dimensions change.
    pub fn ensure_drawable_size(&mut self, width: usize, height: usize) {
        if self.drawable_size == Some((width, height)) {
            return;
        }
        unsafe {
            // setDrawableSize: takes CGSize (2x f64 = 16 bytes), not MTLSize (3x usize = 24 bytes)
            let size = sys::CGSize {
                width: width as f64,
                height: height as f64,
            };
            sys::send_1::<(), sys::CGSize>(self.layer, sys::sel(b"setDrawableSize:\0"), size);
        }
        self.drawable_size = Some((width, height));
    }

    /// Enqueue a rendered window buffer for off-thread Metal presentation.
    pub fn present_async(&mut self, window: Window) -> Result<(), Window> {
        self.ensure_drawable_size(window.frame.width, window.frame.height);
        let Some(presenter) = &self.presenter else {
            return Err(window);
        };
        presenter.submit(window)
    }

    /// Non-blocking drain of a blitted window buffer returned by the Metal presenter thread.
    pub fn try_recv_blitted(&self) -> Option<Window> {
        self.presenter.as_ref()?.try_recv_blitted()
    }

    /// Present a frame to the window synchronously and return it for reuse.
    pub fn present(
        &mut self,
        frame: pixelflow_graphics::render::Frame<pixelflow_graphics::render::color::Rgba8>,
    ) -> pixelflow_graphics::render::Frame<pixelflow_graphics::render::color::Rgba8> {
        self.ensure_drawable_size(frame.width, frame.height);
        unsafe {
            present_to_layer(self.layer, &frame);
        }
        frame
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
                // Update drawable size immediately to avoid flickering
                self.set_size(width, height);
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
    #[ignore = "Requires macOS window server and Metal device"]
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
    #[ignore = "Requires macOS window server and Metal device"]
    fn metal_layer_config() {
        let desc = WindowDescriptor {
            width: 100,
            height: 100,
            title: "Layer Test".to_string(),
            ..Default::default()
        };
        let window = MacWindow::new(desc).expect("Failed to create window");

        unsafe {
            let layer = window.layer;
            assert!(!layer.is_null());

            // Check pixel format (70 = BGRA8Unorm or 80 = RGBA8Unorm?)
            // The code sets 70.
            let format: u64 = sys::send(layer, sys::sel(b"pixelFormat\0"));
            assert_eq!(
                format, 70,
                "Pixel format should be 70 (BGRA8Unorm_sRGB or similar)"
            );

            // Check device is attached
            let device: Id = sys::send(layer, sys::sel(b"device\0"));
            assert!(!device.is_null(), "Metal layer must have a device attached");

            // Check framebufferOnly is YES
            let fb_only: sys::BOOL = sys::send(layer, sys::sel(b"framebufferOnly\0"));
            assert_eq!(
                fb_only,
                sys::YES,
                "framebufferOnly should be YES for performance"
            );
        }
    }

    #[test]
    #[ignore = "Requires macOS window server and Metal device"]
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
        // Verify our assumption about ABI alignment for MTLSize vs CGSize
        // This is a static check of our struct definitions vs likely platform values
        use std::mem;

        // These sizes must match what the platform expects.
        // On 64-bit macOS:
        // CGFloat is double (8 bytes)
        assert_eq!(mem::size_of::<sys::CGSize>(), 16);
        assert_eq!(mem::align_of::<sys::CGSize>(), 8);

        // NSUInteger is u64 (8 bytes)
        // MTLSize is 3x NSUInteger
        assert_eq!(mem::size_of::<sys::MTLSize>(), 24);
        assert_eq!(mem::align_of::<sys::MTLSize>(), 8);

        // Ensure we are using the right types in window.rs
    }
}
