//! X11 Window wrapper.
//!
//! Encapsulates X11 window creation, zero-copy MIT-SHM swapchain allocation,
//! asynchronous presentation (`XShmPutImage` + `XShmCompletionEvent`), and
//! off-thread `XPutImage` fallback when MIT-SHM is unavailable.

use crate::api::public::{CursorIcon, WindowDescriptor};
use crate::display::messages::Window;
use crate::display::ops::DEFAULT_SWAPCHAIN_DEPTH;
use crate::error::RuntimeError;
use crate::input::Selection;
use crate::platform::waker::{EventLoopWaker, X11Waker};
use log::{debug, error, info, warn};
use pixelflow_graphics::render::color::Bgra8;
use pixelflow_graphics::render::{Frame, FrameStorage};
use std::any::Any;
use std::collections::VecDeque;
use std::ffi::{c_void, CStr, CString};
use std::fmt;
use std::mem;
use std::os::raw::{c_char, c_int, c_ulong};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use x11::{xlib, xshm};

// Standard X11 cursor font constants (from X11/cursorfont.h)
const XC_ARROW: u32 = 2;
const XC_HAND2: u32 = 60;
const XC_XTERM: u32 = 152;

/// Exact C ABI layout of `XShmCompletionEvent` from `<X11/extensions/XShm.h>`.
///
/// Defined locally because `x11::xshm::XShmCompletionEvent` v2.21 declares
/// `serial` as `c_uint` instead of `c_ulong`, misaligning `shmseg` by 8 bytes
/// on 64-bit platforms.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShmCompletionEvent {
    pub type_: c_int,
    pub serial: c_ulong,
    pub send_event: xlib::Bool,
    pub display: *mut xlib::Display,
    pub drawable: xlib::Drawable,
    pub major_code: c_int,
    pub minor_code: c_int,
    pub shmseg: xshm::ShmSeg,
    pub offset: c_ulong,
}

/// Shared lifetime guard around an X11 `Display*`.
///
/// Allows `ShmFrameStorage::drop` (which may run on any thread or after
/// `X11Window::drop` during shutdown) to safely detach MIT-SHM segments only
/// while the display connection is still open.
struct X11DisplayHandle {
    display: Mutex<Option<*mut xlib::Display>>,
}

// SAFETY: `XInitThreads()` is called before opening the display, and all
// access through this handle is serialized by its `Mutex`.
unsafe impl Send for X11DisplayHandle {}
unsafe impl Sync for X11DisplayHandle {}

impl X11DisplayHandle {
    fn new(display: *mut xlib::Display) -> Arc<Self> {
        Arc::new(Self {
            display: Mutex::new(Some(display)),
        })
    }

    fn clear(&self) {
        self.display.lock().unwrap().take();
    }
}

static SHM_ATTACH_ERROR: AtomicBool = AtomicBool::new(false);
static SHM_ERROR_LOCK: Mutex<()> = Mutex::new(());

unsafe extern "C" fn shm_attach_error_handler(
    _display: *mut xlib::Display,
    _event: *mut xlib::XErrorEvent,
) -> c_int {
    SHM_ATTACH_ERROR.store(true, Ordering::SeqCst);
    0
}

/// Zero-copy MIT-SHM backing storage for a [`Frame<Bgra8>`].
///
/// The rasterizer writes pixels directly into the System V shared memory
/// segment mapped at `ptr`. Presentation hands the segment to the X server via
/// `XShmPutImage(..., send_event = True)` without any CPU-side `memcpy`.
pub struct ShmFrameStorage {
    display_handle: Arc<X11DisplayHandle>,
    ximage: *mut xlib::XImage,
    /// Heap-pinned because `XShmCreateImage` stores this address inside `XImage::obdata`.
    shminfo: Box<xshm::XShmSegmentInfo>,
    ptr: *mut Bgra8,
    len: usize,
    attached: bool,
    rmid_marked: bool,
}

// SAFETY: Exclusive ownership of `ShmFrameStorage` grants exclusive CPU write
// access to the mapped pixel slice while the frame is not in flight with the
// X server. `XInitThreads()` and `X11DisplayHandle`'s mutex make `Drop` safe
// from any thread.
unsafe impl Send for ShmFrameStorage {}

impl fmt::Debug for ShmFrameStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShmFrameStorage")
            .field("shmseg", &self.shminfo.shmseg)
            .field("shmid", &self.shminfo.shmid)
            .field("len", &self.len)
            .finish()
    }
}

impl ShmFrameStorage {
    fn allocate(
        display_handle: Arc<X11DisplayHandle>,
        screen: c_int,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let len = (width as usize).checked_mul(height as usize)?;
        let byte_len = len.checked_mul(mem::size_of::<Bgra8>())?;

        let guard = display_handle.display.lock().unwrap();
        let dpy = (*guard)?;

        unsafe {
            let depth = xlib::XDefaultDepth(dpy, screen);
            let visual = xlib::XDefaultVisual(dpy, screen);

            let mut shminfo = Box::new(xshm::XShmSegmentInfo {
                shmseg: 0,
                shmid: -1,
                shmaddr: ptr::null_mut(),
                readOnly: xlib::False,
            });

            let ximage = xshm::XShmCreateImage(
                dpy,
                visual,
                depth as u32,
                xlib::ZPixmap,
                ptr::null_mut(),
                &mut *shminfo,
                width,
                height,
            );
            if ximage.is_null() {
                return None;
            }

            let expected_stride = (width as usize).checked_mul(mem::size_of::<Bgra8>())?;
            if (*ximage).bytes_per_line as usize != expected_stride {
                xlib::XDestroyImage(ximage);
                return None;
            }

            let shmid = libc::shmget(libc::IPC_PRIVATE, byte_len, libc::IPC_CREAT | 0o600);
            if shmid < 0 {
                xlib::XDestroyImage(ximage);
                return None;
            }
            shminfo.shmid = shmid;

            let addr = libc::shmat(shmid, ptr::null(), 0);
            if addr == libc::MAP_FAILED {
                libc::shmctl(shmid, libc::IPC_RMID, ptr::null_mut());
                xlib::XDestroyImage(ximage);
                return None;
            }
            shminfo.shmaddr = addr as *mut c_char;
            (*ximage).data = addr as *mut c_char;

            // Zero-initialize to match Frame::new default pixel semantics.
            ptr::write_bytes(addr as *mut u8, 0, byte_len);

            // Attach to X server with a temporary error handler so remote X11
            // (BadAccess) degrades cleanly to fallback instead of aborting.
            let attached_ok = {
                let _err_guard = SHM_ERROR_LOCK.lock().unwrap();
                SHM_ATTACH_ERROR.store(false, Ordering::SeqCst);
                let prev = xlib::XSetErrorHandler(Some(shm_attach_error_handler));
                let ok = xshm::XShmAttach(dpy, &mut *shminfo);
                xlib::XSync(dpy, xlib::False);
                xlib::XSetErrorHandler(prev);
                ok != 0 && !SHM_ATTACH_ERROR.load(Ordering::SeqCst)
            };

            // Mark for immediate kernel reclamation once both client and server
            // detach (including on unexpected process exit).
            libc::shmctl(shmid, libc::IPC_RMID, ptr::null_mut());

            if !attached_ok {
                libc::shmdt(addr);
                (*ximage).data = ptr::null_mut();
                xlib::XDestroyImage(ximage);
                return None;
            }

            drop(guard);

            Some(Self {
                display_handle,
                ximage,
                shminfo,
                ptr: addr as *mut Bgra8,
                len,
                attached: true,
                rmid_marked: true,
            })
        }
    }

    /// X11 MIT-SHM segment identifier used to match `XShmCompletionEvent`.
    #[must_use]
    pub(crate) fn shmseg(&self) -> xshm::ShmSeg {
        self.shminfo.shmseg
    }

    /// Underlying `XImage` pointing directly into this SHM segment.
    #[must_use]
    pub(crate) fn ximage(&self) -> *mut xlib::XImage {
        self.ximage
    }
}

impl FrameStorage<Bgra8> for ShmFrameStorage {
    fn as_slice(&self) -> &[Bgra8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_slice_mut(&mut self) -> &mut [Bgra8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Drop for ShmFrameStorage {
    fn drop(&mut self) {
        unsafe {
            {
                let guard = self.display_handle.display.lock().unwrap();
                if let Some(dpy) = *guard {
                    if self.attached {
                        xshm::XShmDetach(dpy, &mut *self.shminfo);
                        xlib::XFlush(dpy);
                    }
                }
            }
            if !self.ximage.is_null() {
                (*self.ximage).data = ptr::null_mut();
                xlib::XDestroyImage(self.ximage);
            }
            if !self.shminfo.shmaddr.is_null() {
                libc::shmdt(self.shminfo.shmaddr as *const c_void);
            }
            if !self.rmid_marked && self.shminfo.shmid >= 0 {
                libc::shmctl(self.shminfo.shmid, libc::IPC_RMID, ptr::null_mut());
            }
        }
    }
}

/// Off-thread `XPutImage` presenter used only when MIT-SHM is unavailable.
///
/// Keeps `LinuxOps::handle_os` non-blocking even without shared memory.
struct FallbackPresenter {
    req_tx: Option<mpsc::Sender<Window>>,
    done_rx: mpsc::Receiver<Window>,
    join: Option<JoinHandle<()>>,
}

impl FallbackPresenter {
    fn spawn(
        display_handle: Arc<X11DisplayHandle>,
        screen: c_int,
        xwindow: xlib::Window,
        gc: xlib::GC,
        waker: X11Waker,
    ) -> Self {
        let (req_tx, req_rx) = mpsc::channel::<Window>();
        let (done_tx, done_rx) = mpsc::channel::<Window>();
        // GC is a raw pointer; wrap as usize for thread transfer (valid until
        // `X11Window::drop` joins this thread before freeing GC).
        let gc_addr = gc as usize;

        let join = thread::Builder::new()
            .name("x11-fallback-present".to_string())
            .spawn(move || {
                while let Ok(window) = req_rx.recv() {
                    {
                        let guard = display_handle.display.lock().unwrap();
                        if let Some(dpy) = *guard {
                            let gc_ptr = gc_addr as xlib::GC;
                            if let Err(e) =
                                put_image_sync(dpy, screen, xwindow, gc_ptr, &window.frame)
                            {
                                error!("X11 fallback present failed: {:?}", e);
                            }
                        }
                    }
                    if done_tx.send(window).is_err() {
                        break;
                    }
                    if let Err(e) = waker.wake() {
                        error!("X11 fallback waker failed: {e}");
                    }
                }
            })
            .expect("failed to spawn X11 fallback presenter thread");

        Self {
            req_tx: Some(req_tx),
            done_rx,
            join: Some(join),
        }
    }

    fn submit(&self, window: Window) -> Result<(), Window> {
        match &self.req_tx {
            Some(tx) => tx.send(window).map_err(|e| e.0),
            None => Err(window),
        }
    }

    fn drain_completed(&self) -> Vec<Window> {
        let mut out = Vec::new();
        while let Ok(window) = self.done_rx.try_recv() {
            out.push(window);
        }
        out
    }
}

impl Drop for FallbackPresenter {
    fn drop(&mut self) {
        self.req_tx.take();
        if let Some(handle) = self.join.take() {
            if handle.join().is_err() {
                warn!("X11 fallback presenter thread panicked");
            }
        }
    }
}

/// Synchronous `XPutImage` helper used by the off-thread fallback presenter.
fn put_image_sync(
    display: *mut xlib::Display,
    screen: c_int,
    window: xlib::Window,
    gc: xlib::GC,
    frame: &Frame<Bgra8>,
) -> Result<(), RuntimeError> {
    unsafe {
        let depth = xlib::XDefaultDepth(display, screen);
        let visual = xlib::XDefaultVisual(display, screen);
        let data_ptr = frame.as_slice().as_ptr() as *mut i8;

        let image = xlib::XCreateImage(
            display,
            visual,
            depth as u32,
            xlib::ZPixmap,
            0,
            data_ptr,
            frame.width as u32,
            frame.height as u32,
            32,
            0,
        );
        if image.is_null() {
            return Err(RuntimeError::XCreateImageFailed);
        }

        xlib::XPutImage(
            display,
            window,
            gc,
            image,
            0,
            0,
            0,
            0,
            frame.width as u32,
            frame.height as u32,
        );

        // Detach data to prevent XDestroyImage from freeing Rust memory.
        (*image).data = ptr::null_mut();
        xlib::XDestroyImage(image);
        xlib::XFlush(display);
    }
    Ok(())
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
    pub display: *mut xlib::Display,
    display_handle: Arc<X11DisplayHandle>,
    waker: X11Waker,
    pub screen: c_int,
    pub window: xlib::Window,
    pub gc: xlib::GC,
    pub wm_delete_window: xlib::Atom,
    pub atoms: SelectionAtoms,
    pub wake_atom: xlib::Atom,
    pub xrm_db: Option<xlib::XrmDatabase>,

    // MIT-SHM zero-copy presentation state
    shm_available: bool,
    shm_completion_event: Option<c_int>,
    in_flight_shm: VecDeque<(xshm::ShmSeg, Window)>,
    fallback_presenter: Option<FallbackPresenter>,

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
// We call XInitThreads() in X11Window::new().
unsafe impl Send for X11Window {}

impl X11Window {
    pub fn new(settings: &WindowDescriptor, waker: &X11Waker) -> Result<Self, RuntimeError> {
        unsafe {
            if xlib::XInitThreads() == 0 {
                return Err(RuntimeError::XInitThreadsFailed);
            }

            let display = xlib::XOpenDisplay(ptr::null());
            if display.is_null() {
                return Err(RuntimeError::XOpenDisplayFailed);
            }

            let screen = xlib::XDefaultScreen(display);
            let root = xlib::XRootWindow(display, screen);

            // Intern Atoms
            let wm_delete_name = CString::new("WM_DELETE_WINDOW").unwrap();
            let wm_delete_window = xlib::XInternAtom(display, wm_delete_name.as_ptr(), xlib::False);
            let atoms = SelectionAtoms::new(display);

            let black = xlib::XBlackPixel(display, screen);
            let white = xlib::XWhitePixel(display, screen);

            let width = settings.width;
            let height = settings.height;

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

            // Probe MIT-SHM extension for zero-copy swapchain presentation.
            let shm_available = xshm::XShmQueryExtension(display) != 0;
            let shm_completion_event = if shm_available {
                let base = xshm::XShmGetEventBase(display);
                info!("X11: MIT-SHM available (completion event type = {})", base);
                Some(base)
            } else {
                warn!("X11: MIT-SHM unavailable, falling back to off-thread XPutImage");
                None
            };

            // Map and Flush
            xlib::XMapWindow(display, window);
            xlib::XFlush(display);

            // XRM Database for DPI
            xlib::XrmInitialize();
            let resource_string = xlib::XResourceManagerString(display);
            let xrm_db = if resource_string.is_null() {
                None
            } else {
                Some(xlib::XrmGetStringDatabase(resource_string))
            };

            let display_handle = X11DisplayHandle::new(display);

            let mut win = Self {
                display,
                display_handle,
                waker: waker.clone(),
                screen,
                window,
                gc,
                wm_delete_window,
                atoms,
                wake_atom,
                xrm_db,
                shm_available,
                shm_completion_event,
                in_flight_shm: VecDeque::new(),
                fallback_presenter: None,
                width,
                height,
                scale_factor: 1.0,
                clipboard_data: String::new(),
                primary_data: String::new(),
            };

            win.scale_factor = win.query_scale_factor();
            Ok(win)
        }
    }

    /// Returns whether MIT-SHM zero-copy swapchain buffers are active.
    #[must_use]
    pub fn shm_available(&self) -> bool {
        self.shm_available
    }

    /// Returns `true` if `event_type` is the X server's `XShmCompletionEvent`.
    #[must_use]
    pub(crate) fn is_shm_completion_event(&self, event_type: c_int) -> bool {
        self.shm_completion_event == Some(event_type)
    }

    /// Number of SHM frames currently in flight with the X server.
    #[must_use]
    pub fn in_flight_shm_count(&self) -> usize {
        self.in_flight_shm.len()
    }

    /// Allocate a generation's swapchain frames backed by attached MIT-SHM
    /// segments, falling back to heap `Vec<Bgra8>` frames if MIT-SHM is absent
    /// or attachment fails.
    pub fn allocate_swapchain(&mut self, width: u32, height: u32) -> Vec<Frame<Bgra8>> {
        if self.shm_available && width > 0 && height > 0 {
            let mut frames = Vec::with_capacity(DEFAULT_SWAPCHAIN_DEPTH);
            for _ in 0..DEFAULT_SWAPCHAIN_DEPTH {
                if let Some(storage) = ShmFrameStorage::allocate(
                    Arc::clone(&self.display_handle),
                    self.screen,
                    width,
                    height,
                ) {
                    frames.push(Frame::from_storage(Box::new(storage), width, height));
                } else {
                    warn!("X11: MIT-SHM allocation failed for {width}x{height}; falling back to heap frames");
                    self.shm_available = false;
                    self.shm_completion_event = None;
                    frames.clear();
                    break;
                }
            }
            if frames.len() == DEFAULT_SWAPCHAIN_DEPTH {
                debug!(
                    "X11: allocated {} zero-copy MIT-SHM swapchain buffers ({}x{})",
                    frames.len(),
                    width,
                    height
                );
                return frames;
            }
        }

        (0..DEFAULT_SWAPCHAIN_DEPTH)
            .map(|_| Frame::<Bgra8>::new(width, height))
            .collect()
    }

    /// Submit a frame for asynchronous, non-blocking presentation.
    ///
    /// - For MIT-SHM-backed frames, issues `XShmPutImage(..., send_event = True)`
    ///   and retains ownership of `window` until `XShmCompletionEvent` arrives.
    /// - For heap-backed frames (fallback), dispatches `window` to the
    ///   off-thread `XPutImage` worker without blocking `handle_os`.
    ///
    /// Returns `None` when presentation was dispatched asynchronously, or
    /// `Some(window)` if immediate recycling is required (e.g. dispatch error).
    pub fn present_async(&mut self, window: Window) -> Option<Window> {
        if let Some(shm) = window.frame.storage_ref::<ShmFrameStorage>() {
            let ximage = shm.ximage();
            let shmseg = shm.shmseg();
            let width = window.frame.width as u32;
            let height = window.frame.height as u32;

            let ok = unsafe {
                let res = xshm::XShmPutImage(
                    self.display,
                    self.window,
                    self.gc,
                    ximage,
                    0,
                    0,
                    0,
                    0,
                    width,
                    height,
                    xlib::True,
                );
                xlib::XFlush(self.display);
                res != 0
            };

            if ok {
                self.in_flight_shm.push_back((shmseg, window));
                return None;
            }
            error!("X11: XShmPutImage failed; recycling buffer immediately");
            return Some(window);
        }

        // Fallback path: offload synchronous XPutImage to a worker thread so
        // the X11 event loop in `LinuxOps::handle_os` never stalls.
        let presenter = self.fallback_presenter.get_or_insert_with(|| {
            FallbackPresenter::spawn(
                Arc::clone(&self.display_handle),
                self.screen,
                self.window,
                self.gc,
                self.waker.clone(),
            )
        });
        presenter.submit(window).err()
    }

    /// Reclaim the in-flight `Window` whose `XShmCompletionEvent` just arrived.
    pub(crate) fn complete_shm(&mut self, shmseg: xshm::ShmSeg) -> Option<Window> {
        let idx = self
            .in_flight_shm
            .iter()
            .position(|(seg, _)| *seg == shmseg)?;
        self.in_flight_shm.remove(idx).map(|(_, window)| window)
    }

    /// Non-blockingly drain any frames finished by the off-thread fallback presenter.
    pub(crate) fn drain_fallback_completions(&mut self) -> Vec<Window> {
        match &self.fallback_presenter {
            Some(presenter) => presenter.drain_completed(),
            None => Vec::new(),
        }
    }

    /// Query Xft.dpi from X resources.
    fn query_scale_factor(&self) -> f64 {
        let Some(xrm_db) = self.xrm_db else {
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
            {
                if let Ok(dpi_str) = CStr::from_ptr(value_return.addr as *const c_char).to_str() {
                    if let Ok(dpi) = dpi_str.parse::<f64>() {
                        info!("X11: Xft.dpi = {}, scale = {:.2}", dpi, dpi / 96.0);
                        return dpi / 96.0;
                    }
                }
            }
            1.0
        }
    }

    pub fn set_title(&self, title: &str) {
        unsafe {
            if let Ok(c_title) = CString::new(title) {
                xlib::XStoreName(self.display, self.window, c_title.as_ptr());
                xlib::XFlush(self.display);
            }
        }
    }

    pub fn set_size(&self, width: u32, height: u32) {
        unsafe {
            xlib::XResizeWindow(self.display, self.window, width, height);
            xlib::XFlush(self.display);
        }
    }

    pub fn set_cursor(&self, icon: CursorIcon) {
        unsafe {
            let shape = match icon {
                CursorIcon::Default => XC_ARROW,
                CursorIcon::Pointer => XC_HAND2,
                CursorIcon::Text => XC_XTERM,
            };
            let cursor = xlib::XCreateFontCursor(self.display, shape);
            xlib::XDefineCursor(self.display, self.window, cursor);
            xlib::XFreeCursor(self.display, cursor);
            xlib::XFlush(self.display);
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
            xlib::XSetSelectionOwner(self.display, atom, self.window, xlib::CurrentTime);
            xlib::XFlush(self.display);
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
                self.display,
                selection_atom,
                self.atoms.utf8_string,
                selection_atom,
                self.window,
                xlib::CurrentTime,
            );
            xlib::XFlush(self.display);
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
                xlib::XInternAtom(self.display, name.as_ptr() as *const c_char, xlib::False)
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
                self.display,
                xlib::XDefaultRootWindow(self.display),
                xlib::False,
                xlib::SubstructureRedirectMask | xlib::SubstructureNotifyMask,
                &mut event,
            );
            xlib::XFlush(self.display);
        }
    }

    pub fn show(&self) {
        unsafe {
            xlib::XMapRaised(self.display, self.window);
            xlib::XFlush(self.display);
        }
    }

    pub fn hide(&self) {
        unsafe {
            xlib::XUnmapWindow(self.display, self.window);
            xlib::XFlush(self.display);
        }
    }

    pub fn bell(&self) {
        unsafe {
            xlib::XBell(self.display, 0);
            xlib::XFlush(self.display);
        }
    }
}

impl Drop for X11Window {
    fn drop(&mut self) {
        // Clear waker first - prevents BadWindow errors from XSendEvent
        // after we destroy the window below.
        if let Some(w) = super::platform::SHARED_WAKER.get() {
            w.clear_target();
        }
        self.waker.clear_target();

        // Stop fallback presenter thread while display & GC are still valid.
        self.fallback_presenter.take();

        unsafe {
            // Ensure the X server has finished reading any in-flight MIT-SHM
            // buffers before we detach and unmap them.
            if !self.in_flight_shm.is_empty() {
                xlib::XSync(self.display, xlib::False);
            }
            self.in_flight_shm.clear();

            // Invalidate the shared display handle so any Frame still held by
            // another actor skips XShmDetach on a closed Display*.
            self.display_handle.clear();

            if let Some(xrm_db) = self.xrm_db {
                xlib::XrmDestroyDatabase(xrm_db);
            }
            xlib::XFreeGC(self.display, self.gc);
            xlib::XDestroyWindow(self.display, self.window);
            xlib::XCloseDisplay(self.display);
        }
        info!("X11Window dropped - resources cleaned up");
    }
}
