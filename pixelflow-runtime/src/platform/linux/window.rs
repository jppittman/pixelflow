//! X11 Window wrapper.
//!
//! Encapsulates X11 window creation, drawing, and state management.

use crate::api::public::{CursorIcon, WindowDescriptor};
use crate::display::messages::Window;
use crate::error::RuntimeError;
use crate::input::Selection;
use crate::platform::waker::{EventLoopWaker, X11Waker};
use log::{error, info, warn};
use pixelflow_graphics::render::color::Bgra8;
use pixelflow_graphics::render::Frame;
use std::ffi::{c_void, CStr, CString};
use std::mem;
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use x11::{xlib, xshm};

// Standard X11 cursor font constants (from X11/cursorfont.h)
const XC_ARROW: u32 = 2;
const XC_HAND2: u32 = 60;
const XC_XTERM: u32 = 152;

/// Controls whether the Linux X11 presenter attempts MIT-SHM (`XShmPutImage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShmMode {
    /// Probe MIT-SHM at startup and fall back to `XPutImage` if unavailable or attach fails.
    #[default]
    Auto,
    /// Always use `XPutImage` (used for fallback testing and baseline comparisons).
    Disabled,
}

static SHM_ATTACH_LOCK: Mutex<()> = Mutex::new(());
static SHM_ATTACH_FAILED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn shm_error_handler(
    _display: *mut xlib::Display,
    _event: *mut xlib::XErrorEvent,
) -> c_int {
    SHM_ATTACH_FAILED.store(true, Ordering::SeqCst);
    0
}

/// Owns a SysV shared-memory segment attached to an X11 display via MIT-SHM.
///
/// `shminfo` is boxed so its address remains stable after `ShmBuffer` moves:
/// `XShmCreateImage` stores the `XShmSegmentInfo*` pointer inside `XImage::obdata`
/// and `XShmPutImage` dereferences it on every blit.
///
/// Must be dropped while `display` is still open.
struct ShmBuffer {
    display: *mut xlib::Display,
    image: *mut xlib::XImage,
    shminfo: Box<xshm::XShmSegmentInfo>,
    width: u32,
    height: u32,
}

impl ShmBuffer {
    unsafe fn new(
        display: *mut xlib::Display,
        visual: *mut xlib::Visual,
        depth: u32,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        let mut shminfo = Box::new(mem::zeroed::<xshm::XShmSegmentInfo>());
        let image = xshm::XShmCreateImage(
            display,
            visual,
            depth,
            xlib::ZPixmap,
            ptr::null_mut(),
            &mut *shminfo,
            width,
            height,
        );
        if image.is_null() {
            return None;
        }

        let size = ((*image).bytes_per_line as usize).checked_mul((*image).height as usize)?;
        if size == 0 {
            xlib::XDestroyImage(image);
            return None;
        }

        let shmid = libc::shmget(libc::IPC_PRIVATE, size, libc::IPC_CREAT | 0o600);
        if shmid < 0 {
            xlib::XDestroyImage(image);
            return None;
        }

        let shmaddr = libc::shmat(shmid, ptr::null(), 0);
        if shmaddr == (-1isize) as *mut c_void {
            libc::shmctl(shmid, libc::IPC_RMID, ptr::null_mut());
            xlib::XDestroyImage(image);
            return None;
        }

        shminfo.shmid = shmid;
        shminfo.shmaddr = shmaddr as *mut c_char;
        shminfo.readOnly = xlib::False;
        (*image).data = shminfo.shmaddr;

        // Trap X errors during XShmAttach (e.g. remote X11 forwarding advertising MIT-SHM
        // without local shared memory access) so we fall back cleanly instead of aborting.
        let attached = {
            let _guard = SHM_ATTACH_LOCK.lock().expect("SHM_ATTACH_LOCK poisoned");
            SHM_ATTACH_FAILED.store(false, Ordering::SeqCst);
            let prev_handler = xlib::XSetErrorHandler(Some(shm_error_handler));
            let status = xshm::XShmAttach(display, &mut *shminfo);
            xlib::XSync(display, xlib::False);
            xlib::XSetErrorHandler(prev_handler);
            status != 0 && !SHM_ATTACH_FAILED.load(Ordering::SeqCst)
        };

        if !attached {
            (*image).data = ptr::null_mut();
            xlib::XDestroyImage(image);
            libc::shmdt(shminfo.shmaddr as *const c_void);
            libc::shmctl(shminfo.shmid, libc::IPC_RMID, ptr::null_mut());
            return None;
        }

        Some(Self {
            display,
            image,
            shminfo,
            width,
            height,
        })
    }

    unsafe fn blit(&mut self, window: xlib::Window, gc: xlib::GC, frame: &Frame<Bgra8>) {
        let src = frame.as_bytes().as_ptr();
        let dst = self.shminfo.shmaddr as *mut u8;
        let row_bytes = frame.width * 4;
        let stride = (*self.image).bytes_per_line as usize;

        if stride == row_bytes {
            ptr::copy_nonoverlapping(src, dst, row_bytes * frame.height);
        } else {
            for y in 0..frame.height {
                ptr::copy_nonoverlapping(src.add(y * row_bytes), dst.add(y * stride), row_bytes);
            }
        }

        xshm::XShmPutImage(
            self.display,
            window,
            gc,
            self.image,
            0,
            0,
            0,
            0,
            frame.width as u32,
            frame.height as u32,
            xlib::False,
        );
        // Wait for the X server to finish reading the shared segment before the next
        // frame overwrites it. This runs on the dedicated presenter thread so neither
        // rendering nor input polling blocks.
        xlib::XSync(self.display, xlib::False);
    }
}

impl Drop for ShmBuffer {
    fn drop(&mut self) {
        unsafe {
            xshm::XShmDetach(self.display, &mut *self.shminfo);
            xlib::XSync(self.display, xlib::False);
            (*self.image).data = ptr::null_mut();
            xlib::XDestroyImage(self.image);
            libc::shmdt(self.shminfo.shmaddr as *const c_void);
            libc::shmctl(self.shminfo.shmid, libc::IPC_RMID, ptr::null_mut());
        }
    }
}

#[derive(Clone, Copy)]
struct X11BlitTarget {
    display: *mut xlib::Display,
    window: xlib::Window,
    gc: xlib::GC,
    visual: *mut xlib::Visual,
    depth: u32,
}

unsafe fn put_image_fallback(
    target: X11BlitTarget,
    frame: &Frame<Bgra8>,
) -> Result<(), RuntimeError> {
    let data_ptr = frame.data.as_ptr() as *mut i8;
    let image = xlib::XCreateImage(
        target.display,
        target.visual,
        target.depth,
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
        target.display,
        target.window,
        target.gc,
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
    xlib::XFlush(target.display);
    Ok(())
}

struct PresenterWorkerArgs {
    window_xid: xlib::Window,
    waker: X11Waker,
    shm_mode: ShmMode,
    work_rx: mpsc::Receiver<Window>,
    done_tx: mpsc::Sender<Window>,
    shm_active: Arc<AtomicBool>,
}

/// Dedicated off-thread X11 presenter with its own X11 display connection.
///
/// Uses MIT-SHM (`XShmPutImage`) when available and falls back to `XPutImage`
/// otherwise. Dropping this presenter closes the work channel and joins the
/// worker thread deterministically so all SHM segments and X11 resources are
/// released before the target window is destroyed.
pub(crate) struct X11Presenter {
    work_tx: Option<mpsc::Sender<Window>>,
    done_rx: mpsc::Receiver<Window>,
    thread: Option<JoinHandle<()>>,
    shm_active: Arc<AtomicBool>,
}

impl X11Presenter {
    fn new(window_xid: xlib::Window, waker: X11Waker, shm_mode: ShmMode) -> Self {
        let (work_tx, work_rx) = mpsc::channel::<Window>();
        let (done_tx, done_rx) = mpsc::channel::<Window>();
        let shm_active = Arc::new(AtomicBool::new(false));
        let shm_active_worker = Arc::clone(&shm_active);

        let args = PresenterWorkerArgs {
            window_xid,
            waker,
            shm_mode,
            work_rx,
            done_tx,
            shm_active: shm_active_worker,
        };

        let thread = thread::Builder::new()
            .name("x11-presenter".to_string())
            .spawn(move || presenter_thread_loop(args))
            .expect("failed to spawn x11-presenter thread");

        Self {
            work_tx: Some(work_tx),
            done_rx,
            thread: Some(thread),
            shm_active,
        }
    }

    /// Enqueue a window buffer for asynchronous presentation.
    ///
    /// Returns `Err(window)` if the presenter worker is no longer running.
    fn submit(&self, window: Window) -> Result<(), Window> {
        let Some(tx) = &self.work_tx else {
            return Err(window);
        };
        tx.send(window).map_err(|err| err.0)
    }

    /// Non-blocking drain of the next blitted window buffer returned by the worker.
    fn try_recv_blitted(&self) -> Option<Window> {
        self.done_rx.try_recv().ok()
    }

    /// Whether MIT-SHM is currently active on the presenter thread.
    #[must_use]
    pub(crate) fn is_shm_active(&self) -> bool {
        self.shm_active.load(Ordering::Relaxed)
    }
}

impl Drop for X11Presenter {
    fn drop(&mut self) {
        // Closing the channel signals the presenter loop to exit and clean up SHM + Display.
        drop(self.work_tx.take());
        if let Some(handle) = self.thread.take() {
            if let Err(err) = handle.join() {
                error!("X11Presenter thread panicked during shutdown: {:?}", err);
            }
        }
    }
}

fn presenter_thread_loop(args: PresenterWorkerArgs) {
    let PresenterWorkerArgs {
        window_xid,
        waker,
        shm_mode,
        work_rx,
        done_tx,
        shm_active,
    } = args;

    unsafe {
        let display = xlib::XOpenDisplay(ptr::null());
        if display.is_null() {
            error!("X11Presenter: failed to open dedicated X11 display connection");
            while let Ok(window) = work_rx.recv() {
                if done_tx.send(window).is_err() {
                    break;
                }
                if let Err(err) = waker.wake() {
                    warn!("X11Presenter: wake failed: {}", err);
                }
            }
            return;
        }

        let screen = xlib::XDefaultScreen(display);
        let depth = xlib::XDefaultDepth(display, screen) as u32;
        let visual = xlib::XDefaultVisual(display, screen);
        let gc = xlib::XCreateGC(display, window_xid, 0, ptr::null_mut());
        let target = X11BlitTarget {
            display,
            window: window_xid,
            gc,
            visual,
            depth,
        };

        let mut shm_enabled =
            matches!(shm_mode, ShmMode::Auto) && xshm::XShmQueryExtension(display) != 0;
        if shm_enabled {
            info!("X11Presenter: MIT-SHM extension detected");
        } else {
            info!("X11Presenter: using XPutImage fallback (MIT-SHM unavailable or disabled)");
        }

        let mut shm_buf: Option<ShmBuffer> = None;

        while let Ok(window) = work_rx.recv() {
            let w = window.frame.width as u32;
            let h = window.frame.height as u32;

            if shm_enabled {
                let needs_realloc = shm_buf
                    .as_ref()
                    .is_none_or(|buf| buf.width != w || buf.height != h);
                if needs_realloc {
                    // Drop the old segment before allocating the replacement.
                    shm_buf = None;
                    match ShmBuffer::new(display, visual, depth, w, h) {
                        Some(buf) => {
                            shm_buf = Some(buf);
                            shm_active.store(true, Ordering::Relaxed);
                        }
                        None => {
                            warn!(
                                "X11Presenter: MIT-SHM allocation/attach failed for {}x{}; \
                                 falling back to XPutImage",
                                w, h
                            );
                            shm_enabled = false;
                            shm_active.store(false, Ordering::Relaxed);
                        }
                    }
                }
            }

            if let Some(buf) = &mut shm_buf {
                buf.blit(window_xid, gc, &window.frame);
            } else if let Err(err) = put_image_fallback(target, &window.frame) {
                error!("X11Presenter: XPutImage failed: {:?}", err);
            }

            if done_tx.send(window).is_err() {
                break;
            }
            if let Err(err) = waker.wake() {
                warn!("X11Presenter: wake failed: {}", err);
            }
        }

        // Deterministic teardown: detach and free SHM segment BEFORE closing display.
        drop(shm_buf);
        xlib::XFreeGC(display, gc);
        xlib::XCloseDisplay(display);
    }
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
    /// Dedicated background presenter thread (dropped BEFORE XDestroyWindow).
    presenter: Option<X11Presenter>,
}

// SAFETY: X11 pointers are safe to share across threads if XInitThreads() is called.
// We call XInitThreads() in X11Window::new().
unsafe impl Send for X11Window {}

impl X11Window {
    pub fn new(settings: &WindowDescriptor, waker: &X11Waker) -> Result<Self, RuntimeError> {
        Self::new_with_shm_mode(settings, waker, ShmMode::Auto)
    }

    pub fn new_with_shm_mode(
        settings: &WindowDescriptor,
        waker: &X11Waker,
        shm_mode: ShmMode,
    ) -> Result<Self, RuntimeError> {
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

            // Map and Sync so the window XID is live on the X server before the dedicated
            // presenter thread opens its second display connection and creates a GC for it.
            xlib::XMapWindow(display, window);
            xlib::XSync(display, xlib::False);

            // XRM Database for DPI
            xlib::XrmInitialize();
            let resource_string = xlib::XResourceManagerString(display);
            let xrm_db = if resource_string.is_null() {
                None
            } else {
                Some(xlib::XrmGetStringDatabase(resource_string))
            };

            let presenter = X11Presenter::new(window, waker.clone(), shm_mode);

            let mut win = Self {
                display,
                screen,
                window,
                gc,
                wm_delete_window,
                atoms,
                wake_atom,
                xrm_db,
                width,
                height,
                scale_factor: 1.0,
                clipboard_data: String::new(),
                primary_data: String::new(),
                presenter: Some(presenter),
            };

            win.scale_factor = win.query_scale_factor();
            Ok(win)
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

    /// Enqueue a rendered window buffer for off-thread presentation.
    ///
    /// Returns immediately without blocking the OS event thread. The buffer is
    /// returned via [`try_recv_blitted`](Self::try_recv_blitted) once blitted.
    pub fn present_async(&mut self, window: Window) -> Result<(), Window> {
        let Some(presenter) = &self.presenter else {
            return Err(window);
        };
        presenter.submit(window)
    }

    /// Non-blocking drain of a blitted window buffer returned by the presenter thread.
    #[must_use]
    pub fn try_recv_blitted(&self) -> Option<Window> {
        self.presenter.as_ref()?.try_recv_blitted()
    }

    /// Whether the presenter thread is currently using MIT-SHM.
    #[must_use]
    pub fn is_shm_active(&self) -> bool {
        self.presenter
            .as_ref()
            .is_some_and(X11Presenter::is_shm_active)
    }

    /// Synchronous `XPutImage` presentation on the event display connection.
    ///
    /// Retained for baseline comparisons and direct unit testing; normal runtime
    /// presentation uses [`present_async`](Self::present_async).
    pub fn present(&mut self, frame: Frame<Bgra8>) -> (Frame<Bgra8>, Result<(), RuntimeError>) {
        let result = unsafe {
            let target = X11BlitTarget {
                display: self.display,
                window: self.window,
                gc: self.gc,
                visual: xlib::XDefaultVisual(self.display, self.screen),
                depth: xlib::XDefaultDepth(self.display, self.screen) as u32,
            };
            put_image_fallback(target, &frame)
        };
        (frame, result)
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
        // Shut down and join the presenter thread FIRST so all SHM segments are
        // detached/removed and the presenter display connection is closed before
        // we destroy the X11 window below (prevents BadWindow races).
        drop(self.presenter.take());

        // Clear waker - prevents BadWindow errors from XSendEvent
        // after we destroy the window below.
        if let Some(w) = super::platform::SHARED_WAKER.get() {
            w.clear_target()
        }

        unsafe {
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
