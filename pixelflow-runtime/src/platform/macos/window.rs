#![expect(
    clippy::manual_c_str_literals,
    clippy::must_use_candidate,
    reason = "this internal wrapper mirrors Objective-C runtime conventions and ABI encodings"
)]

use crate::api::public::WindowDescriptor;
use crate::display::messages::Window;
use crate::display::ops::DEFAULT_SWAPCHAIN_DEPTH;
use crate::error::RuntimeError;
use crate::platform::macos::cocoa::{NSPoint, NSRect, NSSize, NSView, NSWindow};
use crate::platform::macos::sys::{self, Id, BOOL, NO, YES};
use pixelflow_graphics::render::color::Rgba8;
use pixelflow_graphics::render::{Frame, FrameStorage};
use std::any::Any;
use std::ffi::c_void;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

/// `MTLResourceStorageModeShared` (`0 << 4`): CPU-writable and GPU-readable
/// without staging copies on Apple Silicon unified memory and macOS Metal.
const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;

/// Objective-C Block ABI flag indicating `copy_helper` and `dispose_helper`
/// pointers are present in the block descriptor.
const BLOCK_HAS_COPY_DISPOSE: i32 = 1 << 25;

/// Zero-copy `MTLBuffer` (`MTLResourceStorageModeShared`) backing storage for
/// a [`Frame<Rgba8>`].
pub struct MetalBufferStorage {
    buffer: Id,
    ptr: *mut Rgba8,
    len: usize,
}

// SAFETY: Exclusive ownership of `MetalBufferStorage` grants exclusive CPU
// write access to the shared `MTLBuffer` memory while the frame is not in
// flight on a Metal command queue. `-[id release]` is thread-safe.
unsafe impl Send for MetalBufferStorage {}

impl fmt::Debug for MetalBufferStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBufferStorage")
            .field("buffer", &self.buffer)
            .field("len", &self.len)
            .finish()
    }
}

impl MetalBufferStorage {
    fn allocate(device: Id, width: u32, height: u32) -> Option<Self> {
        if device.is_null() || width == 0 || height == 0 {
            return None;
        }
        let len = (width as usize).checked_mul(height as usize)?;
        let byte_len = len.checked_mul(std::mem::size_of::<Rgba8>())?;

        unsafe {
            let buffer: Id = sys::send_2(
                device,
                sys::sel(b"newBufferWithLength:options:\0"),
                byte_len,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            );
            if buffer.is_null() {
                return None;
            }
            let raw_ptr: *mut c_void = sys::send(buffer, sys::sel(b"contents\0"));
            if raw_ptr.is_null() {
                sys::send::<()>(buffer, sys::sel(b"release\0"));
                return None;
            }
            // Zero-initialize to match Frame::new default pixel semantics.
            std::ptr::write_bytes(raw_ptr.cast::<u8>(), 0, byte_len);
            Some(Self {
                buffer,
                ptr: raw_ptr.cast::<Rgba8>(),
                len,
            })
        }
    }

    pub(crate) fn mtl_buffer(&self) -> Id {
        self.buffer
    }
}

impl FrameStorage<Rgba8> for MetalBufferStorage {
    fn as_slice(&self) -> &[Rgba8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_slice_mut(&mut self) -> &mut [Rgba8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Drop for MetalBufferStorage {
    fn drop(&mut self) {
        if !self.buffer.is_null() {
            unsafe {
                sys::send::<()>(self.buffer, sys::sel(b"release\0"));
            }
        }
    }
}

/// Payload transferred to Metal's `addCompletedHandler:` callback so the
/// in-flight `Window` (and its `MTLBuffer`) stays alive until the GPU finishes
/// reading it, then returns asynchronously to `MetalOps`.
struct CompletionPayload {
    window: Window,
    completed: Arc<Mutex<Vec<Window>>>,
}

#[repr(C)]
struct BlockDescriptor {
    reserved: usize,
    size: usize,
    copy_helper: unsafe extern "C" fn(*mut c_void, *const c_void),
    dispose_helper: unsafe extern "C" fn(*mut c_void),
}

#[repr(C)]
struct MetalCompletionBlock {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: unsafe extern "C" fn(*mut MetalCompletionBlock, Id),
    descriptor: *const BlockDescriptor,
    ctx: *const Mutex<Option<CompletionPayload>>,
}

unsafe extern "C" fn block_copy(dst: *mut c_void, src: *const c_void) {
    let src = &*src.cast::<MetalCompletionBlock>();
    let dst = &mut *dst.cast::<MetalCompletionBlock>();
    Arc::increment_strong_count(src.ctx);
    dst.ctx = src.ctx;
}

unsafe extern "C" fn block_dispose(src: *mut c_void) {
    let src = &*src.cast::<MetalCompletionBlock>();
    drop(Arc::from_raw(src.ctx));
}

unsafe extern "C" fn block_invoke(block: *mut MetalCompletionBlock, _cmd_buf: Id) {
    let ctx = &*(*block).ctx;
    if let Some(payload) = ctx
        .lock()
        .expect("metal completion payload poisoned")
        .take()
    {
        payload
            .completed
            .lock()
            .expect("metal completed presents queue poisoned")
            .push(payload.window);
        crate::platform::waker::wake_cocoa();
    }
}

static COMPLETION_BLOCK_DESCRIPTOR: BlockDescriptor = BlockDescriptor {
    reserved: 0,
    size: std::mem::size_of::<MetalCompletionBlock>(),
    copy_helper: block_copy,
    dispose_helper: block_dispose,
};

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

pub struct MacWindow {
    pub(crate) window: NSWindow,
    pub(crate) view: NSView,
    pub(crate) layer: Id, // CAMetalLayer
    pub(crate) device: Id,
    pub(crate) command_queue: Id,
    /// Last `(width, height)` applied to `CAMetalLayer::setDrawableSize:`, used
    /// to avoid redundant drawable-pool reallocations on every frame.
    drawable_size: (u32, u32),
    /// Retained delegate instance; NSWindow's `delegate` property is weak.
    #[allow(dead_code)]
    delegate: Id,
    pub(crate) current_width: u32,
    pub(crate) current_height: u32,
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

        let (device, command_queue) = unsafe {
            // [layer setDevice: MTLCreateSystemDefaultDevice()]
            #[link(name = "Metal", kind = "framework")]
            extern "C" {
                fn MTLCreateSystemDefaultDevice() -> Id;
            }
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return Err(RuntimeError::MetalDeviceError);
            }
            let command_queue: Id = sys::send(device, sys::sel(b"newCommandQueue\0"));
            if command_queue.is_null() {
                sys::send::<()>(device, sys::sel(b"release\0"));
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
            (device, command_queue)
        };

        window.set_content_view(view);
        window.make_key_and_order_front();

        // Center window?
        unsafe {
            sys::send::<()>(window.0, sys::sel(b"center\0"));
        }

        Ok(Self {
            window,
            view,
            layer,
            device,
            command_queue,
            drawable_size: (0, 0),
            delegate,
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

    /// Allocate a generation's swapchain frames backed by shared `MTLBuffer`s
    /// (`MTLResourceStorageModeShared`), falling back to heap frames if
    /// allocation fails or dimensions are zero.
    pub fn allocate_swapchain(&self, width: u32, height: u32) -> Vec<Frame<Rgba8>> {
        if width > 0 && height > 0 {
            let mut frames = Vec::with_capacity(DEFAULT_SWAPCHAIN_DEPTH);
            for _ in 0..DEFAULT_SWAPCHAIN_DEPTH {
                if let Some(storage) = MetalBufferStorage::allocate(self.device, width, height) {
                    frames.push(Frame::from_storage(Box::new(storage), width, height));
                } else {
                    frames.clear();
                    break;
                }
            }
            if frames.len() == DEFAULT_SWAPCHAIN_DEPTH {
                return frames;
            }
        }

        (0..DEFAULT_SWAPCHAIN_DEPTH)
            .map(|_| Frame::<Rgba8>::new(width, height))
            .collect()
    }

    /// Submit a frame asynchronously via a `MTLBlitCommandEncoder` copy +
    /// `presentDrawable:` on `self.command_queue`.
    ///
    /// Returns `None` when the frame has been handed to the GPU completion
    /// handler (which pushes `window` into `completed` and wakes the Cocoa
    /// event loop), or `Some(window)` if immediate recycling is required.
    pub fn present_async(
        &mut self,
        window: Window,
        completed: Arc<Mutex<Vec<Window>>>,
    ) -> Option<Window> {
        unsafe {
            let pool = sys::objc_autoreleasePoolPush();
            let result = self.present_async_in_pool(window, completed);
            sys::objc_autoreleasePoolPop(pool);
            result
        }
    }

    unsafe fn present_async_in_pool(
        &mut self,
        window: Window,
        completed: Arc<Mutex<Vec<Window>>>,
    ) -> Option<Window> {
        let frame_w = window.frame.width;
        let frame_h = window.frame.height;
        let target_size = (frame_w as u32, frame_h as u32);

        // Guard setDrawableSize: against redundant calls so CAMetalLayer does
        // not churn its drawable pool every frame.
        if self.drawable_size != target_size {
            let size = sys::CGSize {
                width: frame_w as f64,
                height: frame_h as f64,
            };
            sys::send_1::<(), sys::CGSize>(self.layer, sys::sel(b"setDrawableSize:\0"), size);
            self.drawable_size = target_size;
        }

        let drawable: Id = sys::send(self.layer, sys::sel(b"nextDrawable\0"));
        if drawable.is_null() {
            return Some(window);
        }
        let texture: Id = sys::send(drawable, sys::sel(b"texture\0"));

        if let Some(mtl_storage) = window.frame.storage_ref::<MetalBufferStorage>() {
            let src_buffer = mtl_storage.mtl_buffer();
            let cmd_buf: Id = sys::send(self.command_queue, sys::sel(b"commandBuffer\0"));
            if cmd_buf.is_null() {
                return Some(window);
            }
            let encoder: Id = sys::send(cmd_buf, sys::sel(b"blitCommandEncoder\0"));
            if encoder.is_null() {
                return Some(window);
            }

            let bytes_per_row = frame_w * std::mem::size_of::<Rgba8>();
            let bytes_per_image = bytes_per_row * frame_h;
            let source_size = sys::MTLSize {
                width: frame_w,
                height: frame_h,
                depth: 1,
            };
            let dest_origin = sys::MTLOrigin { x: 0, y: 0, z: 0 };

            sys::send_9::<
                (),
                Id,
                usize,
                usize,
                usize,
                sys::MTLSize,
                Id,
                usize,
                usize,
                sys::MTLOrigin,
            >(
                encoder,
                sys::sel(
                    b"copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:\0",
                ),
                src_buffer,
                0,
                bytes_per_row,
                bytes_per_image,
                source_size,
                texture,
                0,
                0,
                dest_origin,
            );

            sys::send::<()>(encoder, sys::sel(b"endEncoding\0"));
            sys::send_1::<(), Id>(cmd_buf, sys::sel(b"presentDrawable:\0"), drawable);

            // Attach completion handler that retains `window` (and its
            // MTLBuffer) until the GPU finishes reading it, then recycles it
            // back to `MetalOps::handle_os`.
            let ctx = Arc::new(Mutex::new(Some(CompletionPayload { window, completed })));
            let ctx_ptr = Arc::into_raw(ctx);
            let block = MetalCompletionBlock {
                isa: std::ptr::addr_of!(sys::_NSConcreteStackBlock),
                flags: BLOCK_HAS_COPY_DISPOSE,
                reserved: 0,
                invoke: block_invoke,
                descriptor: &COMPLETION_BLOCK_DESCRIPTOR,
                ctx: ctx_ptr,
            };
            sys::send_1::<(), *const c_void>(
                cmd_buf,
                sys::sel(b"addCompletedHandler:\0"),
                (&block as *const MetalCompletionBlock).cast::<c_void>(),
            );
            // Release the stack's reference; Metal's heap-copied block holds
            // its own Arc reference until disposal.
            drop(Arc::from_raw(ctx_ptr));

            sys::send::<()>(cmd_buf, sys::sel(b"commit\0"));
            return None;
        }

        // Heap-frame fallback (e.g. if MTLBuffer allocation failed).
        let region = sys::MTLRegion::new_2d(0, 0, frame_w, frame_h);
        let bytes = window.frame.as_bytes().as_ptr().cast::<c_void>();
        let bytes_per_row = frame_w * std::mem::size_of::<Rgba8>();

        sys::send_4::<(), sys::MTLRegion, usize, *const c_void, usize>(
            texture,
            sys::sel(b"replaceRegion:mipmapLevel:withBytes:bytesPerRow:\0"),
            region,
            0,
            bytes,
            bytes_per_row,
        );
        sys::send::<()>(drawable, sys::sel(b"present\0"));
        Some(window)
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

impl Drop for MacWindow {
    fn drop(&mut self) {
        unsafe {
            if !self.command_queue.is_null() {
                sys::send::<()>(self.command_queue, sys::sel(b"release\0"));
            }
            if !self.device.is_null() {
                sys::send::<()>(self.device, sys::sel(b"release\0"));
            }
        }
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

        // Verify Apple Block ABI struct layouts for addCompletedHandler:
        assert_eq!(mem::size_of::<BlockDescriptor>(), 32);
        assert_eq!(mem::size_of::<MetalCompletionBlock>(), 40);
    }
}
