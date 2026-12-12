//! Where a Linux frame's pixels live: memory the X server reads.
//!
//! On a display with MIT-SHM a frame is a SysV shared segment the X server has attached, so the
//! collapse writes pixels the server reads in place and presenting is one small request. On a
//! display without it (a remote one) a frame is a heap block, copied into the request stream by
//! `XPutImage`. Which, is probed once when the platform starts and never revisited
//! (`docs/runtime/2026-12-11-zero-copy-presentation.md` §2, §5 PR 2).

use super::connection::Connection;
use crate::platform::{PlatformFrame, PlatformPixel};
use log::info;
use std::ffi::c_void;
use std::fmt;
use std::io;
use std::ops::{Deref, DerefMut};
use std::os::raw::{c_int, c_uint, c_ulong};
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use x11::{xlib, xshm};

/// `ShmCompletion`, the extension's one event, as an offset from `XShmGetEventBase` (`XShm.h`).
const SHM_COMPLETION: c_int = 0;

/// Bytes in one pixel of an X image: one `PlatformPixel` (`LinuxOps::new` checked the screen).
const BYTES_PER_PIXEL: usize = std::mem::size_of::<PlatformPixel>();

/// `XShmCompletionEvent` as `XShm.h` declares it.
///
/// Our own, not the `x11` crate's: that one declares `serial` as `c_uint` where C has
/// `unsigned long`, so on LP64 every later field is shifted and `shmseg` reads garbage (300 of
/// 300 events in the spike, §5 PR 2). `tests::the_completion_event_is_laid_out_as_xshm_h_declares_it`
/// pins the layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
// Every field is declared for the layout; the platform reads `type_` and `shmseg`.
#[allow(dead_code)]
pub(super) struct ShmCompletionEvent {
    pub(super) type_: c_int,
    pub(super) serial: c_ulong,
    pub(super) send_event: xlib::Bool,
    pub(super) display: *mut xlib::Display,
    pub(super) drawable: xlib::Drawable,
    pub(super) major_code: c_int,
    pub(super) minor_code: c_int,
    pub(super) shmseg: xshm::ShmSeg,
    pub(super) offset: c_ulong,
}

// Reading an `XEvent` as this struct is in bounds.
const _: () =
    assert!(std::mem::size_of::<ShmCompletionEvent>() <= std::mem::size_of::<xlib::XEvent>());

/// What frames on one connection are made of. Chosen once, when the platform starts: every
/// frame of a run is the same kind (§2, "Memory is a capability, chosen once").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MemoryKind {
    /// MIT-SHM segments. The server reports it has finished reading one with an event of type
    /// `completion` (`XShmGetEventBase + ShmCompletion` on this connection).
    Shared { completion: c_int },
    /// Heap blocks, copied into the request stream when shown.
    Heap,
}

impl MemoryKind {
    /// Probe `connection` for usable MIT-SHM: the extension, then one trial attach. Logged once,
    /// at `info`.
    ///
    /// Must run before anything else in the process uses Xlib: the trial installs a
    /// process-wide error handler for its duration (see [`trial_attach`]).
    pub(super) fn probe(connection: &Arc<Connection>) -> Self {
        match Self::shared(connection) {
            Ok(kind) => {
                info!("X11: frames are MIT-SHM segments the X server reads in place");
                kind
            }
            Err(why) => {
                info!("X11: frames are heap memory copied to the X server: {why}");
                Self::Heap
            }
        }
    }

    fn shared(connection: &Arc<Connection>) -> Result<Self, String> {
        let display = connection.display();
        // SAFETY: plain queries on a live display.
        unsafe {
            if xshm::XShmQueryExtension(display) == xlib::False {
                return Err("the server has no MIT-SHM extension".into());
            }
            trial_attach(connection)?;
            Ok(Self::Shared {
                completion: xshm::XShmGetEventBase(display) + SHM_COMPLETION,
            })
        }
    }

    /// One `width × height` frame of this kind.
    ///
    /// # Panics
    ///
    /// Panics if a shared segment cannot be made, saying why: the platform reported a window it
    /// cannot now show, and the probe said it could.
    pub(super) fn frame(
        self,
        connection: &Arc<Connection>,
        width: u32,
        height: u32,
    ) -> PlatformFrame {
        match self {
            Self::Shared { .. } => {
                let segment = SharedSegment::new(connection, width, height).unwrap_or_else(|why| {
                    panic!("X11: cannot allocate a {width}x{height} shared frame: {why}")
                });
                let pitch = u32::try_from(segment.pitch())
                    .expect("X11: a row pitch wider than u32 pixels cannot come from a c_int bytes_per_line");
                PlatformFrame::from_memory(X11Memory::Shared(segment), width, height, pitch)
            }
            Self::Heap => {
                let (memory, pitch) = X11Memory::heap(width, height);
                PlatformFrame::from_memory(memory, width, height, pitch)
            }
        }
    }
}

/// The first X error seen while [`trap`] is the error handler; 0 for none (X error codes start
/// at 1).
static TRAPPED: AtomicU8 = AtomicU8::new(0);

unsafe extern "C" fn trap(_display: *mut xlib::Display, event: *mut xlib::XErrorEvent) -> c_int {
    // SAFETY: Xlib passes a valid event for the duration of the call.
    let code = unsafe { (*event).error_code };
    // Keep the first: a refused attach is followed by a refused detach.
    let _first = TRAPPED.compare_exchange(0, code, Ordering::SeqCst, Ordering::SeqCst);
    0
}

/// Attach and detach one small segment under [`trap`].
///
/// `XShmAttach` returns success and reports failure later, as `BadAccess` at the next round
/// trip: a display on another host, or a server in another IPC namespace, cannot map our
/// segment. Only an error handler sees that, and the handler is process-wide, so the trial runs
/// once, when the platform starts, before the window or the waker touch Xlib.
fn trial_attach(connection: &Arc<Connection>) -> Result<(), String> {
    let display = connection.display();
    TRAPPED.store(0, Ordering::SeqCst);
    // SAFETY: plain Xlib calls on a live display; `trap` is a valid handler for the whole
    // window it is installed, and the previous handler is restored before returning.
    unsafe {
        let previous = xlib::XSetErrorHandler(Some(trap));
        // Dropped here, under the trap: detaching a segment the server refused is an error too.
        let made = SharedSegment::new(connection, 1, 1).map(drop);
        xlib::XSync(display, xlib::False);
        xlib::XSetErrorHandler(previous);
        made?;
    }
    match TRAPPED.load(Ordering::SeqCst) {
        0 => Ok(()),
        code => Err(format!(
            "a trial XShmAttach failed with X error code {code}"
        )),
    }
}

/// Where one frame's pixels are, as the X server sees them.
pub enum X11Memory {
    /// A segment the server has attached: shown by naming it, read by the server in place.
    Shared(SharedSegment),
    /// A heap block: shown by copying it into the request stream.
    Heap(Vec<PlatformPixel>),
}

impl Deref for X11Memory {
    type Target = [PlatformPixel];

    fn deref(&self) -> &[PlatformPixel] {
        match self {
            Self::Shared(segment) => segment.pixels(),
            Self::Heap(pixels) => pixels,
        }
    }
}

impl DerefMut for X11Memory {
    fn deref_mut(&mut self) -> &mut [PlatformPixel] {
        match self {
            Self::Shared(segment) => segment.pixels_mut(),
            Self::Heap(pixels) => pixels,
        }
    }
}

impl X11Memory {
    /// A `width × height` heap block, rows packed: memory every display can show, by copying.
    /// Returns it with its pitch in pixels.
    fn heap(width: u32, height: u32) -> (Self, u32) {
        let len = width as usize * height as usize;
        (Self::Heap(vec![PlatformPixel::default(); len]), width)
    }
}

/// A test's frame is a heap block: it needs no display connection.
impl crate::testing::TestMemory for X11Memory {
    fn with_extent(width: u32, height: u32) -> (Self, u32) {
        Self::heap(width, height)
    }
}

impl fmt::Debug for X11Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shared(segment) => f
                .debug_struct("Shared")
                .field("shmseg", &segment.shmseg())
                .field("pixels", &segment.len)
                .finish(),
            Self::Heap(pixels) => f
                .debug_struct("Heap")
                .field("pixels", &pixels.len())
                .finish(),
        }
    }
}

/// A SysV shared-memory segment, attached to the X server, wrapped in the `XImage` that names it.
///
/// Made in the order the spike settled (§5 PR 2): `XShmCreateImage` with no data, `shmget` of
/// `bytes_per_line × height`, `shmat`, `XShmAttach`, `XSync`, then `IPC_RMID`, so the kernel
/// frees the segment when the last mapping goes even if this process dies. Removing it before
/// the attach is refused by some servers.
pub struct SharedSegment {
    /// Kept alive by the segment: it is detached through this connection.
    connection: Arc<Connection>,
    /// Boxed so its address is stable: the image points at it (`obdata`).
    info: Box<xshm::XShmSegmentInfo>,
    image: NonNull<xlib::XImage>,
    /// Pixels in the segment: `pitch × height`.
    len: usize,
}

// SAFETY: the segment's memory is owned by whoever holds this value, and it moves with its
// frame; nothing else in the process maps it. The image is read only by `XShmPutImage` on the
// platform thread, while the platform holds the frame. The connection is `Send + Sync`, and
// dropping on another thread is safe (see `Drop`).
unsafe impl Send for SharedSegment {}

impl SharedSegment {
    /// A segment for `width × height` pixels at the server's row pitch, attached and marked
    /// for removal.
    fn new(connection: &Arc<Connection>, width: u32, height: u32) -> Result<Self, String> {
        let display = connection.display();
        // SAFETY: Xlib and SysV calls in the documented order; every failure path frees what
        // was made before it.
        unsafe {
            let screen = xlib::XDefaultScreen(display);
            let visual = xlib::XDefaultVisual(display, screen);
            let depth = xlib::XDefaultDepth(display, screen) as c_uint;
            let mut info = Box::new(xshm::XShmSegmentInfo {
                shmseg: 0,
                shmid: -1,
                shmaddr: ptr::null_mut(),
                readOnly: xlib::False,
            });
            let image = NonNull::new(xshm::XShmCreateImage(
                display,
                visual,
                depth,
                xlib::ZPixmap,
                ptr::null_mut(),
                &mut *info,
                width,
                height,
            ))
            .ok_or("XShmCreateImage failed")?;
            // One `PlatformPixel` per pixel: `LinuxOps::new` refused any other screen (`ScreenFormat`).
            let free_image = || xlib::XFree(image.as_ptr().cast());
            let bytes_per_line = usize::try_from((*image.as_ptr()).bytes_per_line)
                .expect("Xlib reported a negative bytes_per_line");
            let bytes = bytes_per_line * height as usize;

            let shmid = libc::shmget(libc::IPC_PRIVATE, bytes, libc::IPC_CREAT | 0o600);
            if shmid < 0 {
                let why = io::Error::last_os_error();
                free_image();
                return Err(format!("shmget of {bytes} bytes failed: {why}"));
            }
            let remove = || libc::shmctl(shmid, libc::IPC_RMID, ptr::null_mut());
            let address = libc::shmat(shmid, ptr::null(), 0);
            if address as isize == -1 {
                let why = io::Error::last_os_error();
                remove();
                free_image();
                return Err(format!("shmat failed: {why}"));
            }
            info.shmid = shmid;
            info.shmaddr = address.cast();
            (*image.as_ptr()).data = address.cast();

            if xshm::XShmAttach(display, &mut *info) == xlib::False {
                libc::shmdt(address);
                remove();
                free_image();
                return Err("XShmAttach refused the segment".into());
            }
            // The server has attached by the time this returns (or refused, which the error
            // handler in force reports), so the segment can be marked for removal.
            xlib::XSync(display, xlib::False);
            let segment = Self {
                connection: Arc::clone(connection),
                info,
                image,
                len: bytes / BYTES_PER_PIXEL,
            };
            if remove() != 0 {
                return Err(format!(
                    "shmctl(IPC_RMID) failed, so the segment would outlive a crash: {}",
                    io::Error::last_os_error()
                ));
            }
            Ok(segment)
        }
    }

    /// Distance between rows, in pixels: the server's `bytes_per_line`, which may pad a row.
    #[must_use]
    pub(super) fn pitch(&self) -> usize {
        // SAFETY: the image lives as long as `self`.
        let bytes_per_line = unsafe { (*self.image.as_ptr()).bytes_per_line };
        usize::try_from(bytes_per_line).expect("Xlib reported a negative bytes_per_line")
            / BYTES_PER_PIXEL
    }

    /// The server's name for this segment: what `XShmPutImage` sends and what its completion
    /// event carries.
    #[must_use]
    pub(super) fn shmseg(&self) -> xshm::ShmSeg {
        self.info.shmseg
    }

    /// The `XImage` describing this segment, for `XShmPutImage`.
    #[must_use]
    pub(super) fn image(&self) -> *mut xlib::XImage {
        self.image.as_ptr()
    }

    fn pixels(&self) -> &[PlatformPixel] {
        // SAFETY: `shmaddr` maps `len` pixels for as long as `self` lives (page-aligned, so
        // aligned for `PlatformPixel`), and nothing else in this process maps it.
        unsafe { std::slice::from_raw_parts(self.info.shmaddr.cast(), self.len) }
    }

    fn pixels_mut(&mut self) -> &mut [PlatformPixel] {
        // SAFETY: as `pixels`, and `&mut self` makes this the only reference.
        unsafe { std::slice::from_raw_parts_mut(self.info.shmaddr.cast(), self.len) }
    }
}

impl Drop for SharedSegment {
    /// Detach, flush, unmap, and free the image without its data, never `XDestroyImage`, which
    /// would free the segment's memory as if it were the heap's (§5 PR 2).
    ///
    /// **Flush, not sync.** Once `shmdt` returns nothing in this process can read the memory,
    /// and nothing the server does depends on our mapping: the server keeps its own until it
    /// executes the detach, and executes every put of this segment we sent before it, in
    /// order. The segment was marked `IPC_RMID` when it was made, so the kernel frees it when
    /// the server's mapping goes. A sync would add a round trip per frame dropped and buy
    /// nothing. A caller that counts segments syncs first.
    ///
    /// **Any thread.** A superseded frame is dropped wherever its last holder is: the platform
    /// thread, or the renderer's at shutdown. `XInitThreads` (in [`Connection::open`]) makes
    /// each Xlib call take the display's lock, and libX11 releases that lock while the platform
    /// thread waits in `XNextEvent`, so this neither races the event pump nor waits for it. The
    /// detach and the flush need not be one critical section (`XLockDisplay`): a flush from any
    /// thread sends whatever is buffered, this detach included. The connection outlives this
    /// call because the segment holds it.
    fn drop(&mut self) {
        let display = self.connection.display();
        // SAFETY: the segment was attached by `new`; the image is ours, its data the segment.
        unsafe {
            xshm::XShmDetach(display, &mut *self.info);
            xlib::XFlush(display);
            if libc::shmdt(self.info.shmaddr.cast::<c_void>()) != 0 {
                panic!(
                    "X11: shmdt of segment {:#x} failed: {}",
                    self.info.shmseg,
                    io::Error::last_os_error()
                );
            }
            (*self.image.as_ptr()).data = ptr::null_mut();
            xlib::XFree(self.image.as_ptr().cast());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ShmCompletionEvent;
    use std::mem::{offset_of, size_of};

    /// `XShm.h` on LP64 (every target this backend builds): `int type; unsigned long serial;
    /// Bool send_event; Display *display; Drawable drawable; int major_code; int minor_code;
    /// ShmSeg shmseg; unsigned long offset;`, with C's natural alignment.
    #[test]
    fn the_completion_event_is_laid_out_as_xshm_h_declares_it() {
        assert_eq!(offset_of!(ShmCompletionEvent, type_), 0);
        assert_eq!(offset_of!(ShmCompletionEvent, serial), 8);
        assert_eq!(offset_of!(ShmCompletionEvent, send_event), 16);
        assert_eq!(offset_of!(ShmCompletionEvent, display), 24);
        assert_eq!(offset_of!(ShmCompletionEvent, drawable), 32);
        assert_eq!(offset_of!(ShmCompletionEvent, major_code), 40);
        assert_eq!(offset_of!(ShmCompletionEvent, minor_code), 44);
        assert_eq!(offset_of!(ShmCompletionEvent, shmseg), 48);
        assert_eq!(offset_of!(ShmCompletionEvent, offset), 56);
        assert_eq!(size_of::<ShmCompletionEvent>(), 64);
    }
}
