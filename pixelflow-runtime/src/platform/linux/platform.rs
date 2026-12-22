//! Linux platform implementation: `PlatformOps` over Xlib.

use crate::display::messages::{
    DisplayControl, DisplayData, DisplayEvent, DisplayMgmt, Surface, Window, WindowId,
};
use crate::display::ops::{DriverOut, PlatformOps};
use crate::error::RuntimeError;
use crate::platform::PlatformFrame;
use crate::platform::linux::window::X11Window;
use crate::platform::waker::X11Waker;
use actor_scheduler::{ActorStatus, HandlerError, SystemStatus};
use log::info;
use std::mem;
use std::sync::{Arc, OnceLock};
use x11::{xlib, xshm};

use super::connection::Connection;
use super::events;
use super::memory::{MemoryKind, ShmCompletionEvent, X11Memory};
use super::screen_format::{PixelLayout, ScreenFormat};

// A child of this module, so the tests can see the in-flight table and the probe's choice.
#[cfg(all(test, x11_display_tests))]
#[path = "display_tests.rs"]
mod display_tests;

/// Shared X11Waker instance.
///
/// The waker is created by the troupe and stored here so that LinuxOps
/// can use the same instance. This ensures that when the troupe calls
/// wake() on message send, it wakes the same waker that has been
/// initialized with the X11 display/window via set_target().
pub(super) static SHARED_WAKER: OnceLock<X11Waker> = OnceLock::new();

/// Set the shared X11Waker for the Linux platform.
///
/// Called by the troupe before creating LinuxOps.
pub fn set_shared_waker(waker: X11Waker) {
    SHARED_WAKER.set(waker).ok();
}

/// Linux platform operations - direct X11 implementation.
pub struct LinuxOps {
    waker: X11Waker,
    connection: Arc<Connection>,
    /// What frames are made of on this connection, probed once in [`LinuxOps::new`].
    memory: MemoryKind,
    /// Shown frames the server has not finished reading, by segment, in put order. Each leaves
    /// when its `ShmCompletion` arrives in `handle_os`, and not before: until then the server
    /// may read it, so it must not be lent (§2, "Release is a fact the OS reports").
    in_flight: Vec<(xshm::ShmSeg, Window)>,
    window: Option<X11Window>,
    sinks: std::collections::HashMap<WindowId, super::audio::LinuxAudioSink>,
    clock: Option<super::refresh::Clock>,
    observe_refresh: bool,
}

impl LinuxOps {
    /// Open the display and decide, once, what frames on it are made of.
    ///
    /// Uses the shared waker set by `set_shared_waker()`, or creates a new
    /// one if not set (for backwards compatibility in tests).
    ///
    /// Takes no engine handle: outbound events are returned via `DriverOut`, so these ops can
    /// be driven with no engine running at all. `PlatformActor` performs the sends.
    ///
    /// Refuses a screen whose pixels are not laid out as `PlatformPixel`'s (its
    /// `Pixel::packed_shifts`), naming both layouts: that is
    /// the screen's, whatever memory frames live in, so it is checked first and on its own.
    /// The memory probe after it falls back to heap memory only for a reason that is MIT-SHM's.
    ///
    /// The memory probe sets a process-wide Xlib error handler while it runs, so this is the
    /// first thing in the process to use Xlib: the waker gets its display only when a window
    /// is created.
    pub fn new() -> Result<Self, RuntimeError> {
        let waker = SHARED_WAKER.get().cloned().unwrap_or_else(X11Waker::new);
        let connection = Connection::open()?;
        ScreenFormat::query(&connection)
            .holds_pixels(&PixelLayout::platform())
            .map_err(RuntimeError::XUnsupportedVisual)?;
        // The one color space a window can declare (`ColorSpace::Srgb`); X has no color
        // management, so this backend converts nothing (`X11Window::new` holds the tripwire).
        info!(
            "X11: frames are sRGB values shown unconverted; correct on an sRGB panel \
             (no conversion from the display's _ICC_PROFILE)"
        );
        let memory = MemoryKind::probe(&connection);
        Ok(Self {
            waker,
            connection,
            memory,
            in_flight: Vec::with_capacity(Self::FRAMES),
            window: None,
            sinks: std::collections::HashMap::new(),
            clock: None,
            observe_refresh: false,
        })
    }

    /// `event` as the completion of a put this connection sent, if it is one.
    fn completion(&self, event: &xlib::XEvent) -> Option<xshm::ShmSeg> {
        let MemoryKind::Shared { completion } = self.memory else {
            return None;
        };
        if event.get_type() != completion {
            return None;
        }
        // SAFETY: an event of the completion type is an `XShmCompletionEvent`, which fits in
        // an `XEvent` (asserted where the struct is declared).
        let event = unsafe { &*(event as *const xlib::XEvent).cast::<ShmCompletionEvent>() };
        Some(event.shmseg)
    }

    /// The server has finished reading segment `shmseg`: its frame goes back to the pool.
    ///
    /// A completion for a segment not in flight means the bookkeeping and the server disagree
    /// about who holds a frame, which is the bug this table exists to rule out.
    fn release(&mut self, shmseg: xshm::ShmSeg, out: &mut DriverOut) -> Result<(), HandlerError> {
        let Some(index) = self.in_flight.iter().position(|(seg, _)| *seg == shmseg) else {
            return Err(HandlerError::new(format!(
                "X11: ShmCompletion for segment {shmseg:#x}, which is not in flight \
                 ({} in flight)",
                self.in_flight.len()
            )));
        };
        let (_, window) = self.in_flight.remove(index);
        out.blitted(window);
        Ok(())
    }

    /// One event read off the connection: a completion releases its frame, anything else is
    /// mapped for the engine.
    fn dispatch(&mut self, event: &xlib::XEvent, out: &mut DriverOut) -> Result<(), HandlerError> {
        if let Some(clock) = &mut self.clock
            && let Some(tick) = clock.event(self.connection.display(), event)?
        {
            out.refresh = Some(tick);
        }
        if let Some(shmseg) = self.completion(event) {
            return self.release(shmseg, out);
        }
        // No window only in `Destroy`'s drain, where every other event is about the window
        // just destroyed, and there is no one to tell.
        let Some(window) = &mut self.window else {
            return Ok(());
        };
        let window_id = WindowId(window.window);
        if let Some(display_event) = events::map_event(event, window, window_id) {
            if matches!(display_event, DisplayEvent::CloseRequested { .. }) {
                info!("X11: CloseRequested");
            }
            out.event(display_event);
        }
        Ok(())
    }
}

impl PlatformOps for LinuxOps {
    fn observe_refresh(&mut self) {
        self.observe_refresh = true;
    }
    /// One frame shown while the next is drawn: the server reports it has read a shared
    /// segment about 0.5 ms after the put (§5 PR 2), and a heap frame is free as soon as it is
    /// copied, so a second frame keeps the renderer busy.
    const FRAMES: usize = 2;

    /// A frame of the kind the probe chose: a shared segment at the server's row pitch, or a
    /// heap block.
    fn allocate(&mut self, surface: &Surface) -> PlatformFrame {
        self.memory
            .frame(&self.connection, surface.frame_width, surface.frame_height)
    }

    /// Show the frame. The path is the frame's memory: a shared segment is named to the server
    /// and waits in `in_flight` for its completion; a heap frame is copied and released at
    /// once.
    fn handle_data(&mut self, data: DisplayData, out: &mut DriverOut) -> Result<(), HandlerError> {
        let window = match data {
            DisplayData::Present { window } => window,
            DisplayData::PresentAudio { sink } => {
                if let Some(audio) = self.sinks.get_mut(&sink.id) {
                    audio.submit(sink);
                } else {
                    log::warn!("X11: PresentAudio for unknown sink {:?}", sink.id);
                }
                return Ok(());
            }
        };
        let Some(x11_window) = &self.window else {
            return Err(HandlerError::new(format!(
                "X11: Present of frame {} for window {:?} with no X window to show it in",
                window.generation, window.id
            )));
        };
        let shown = |result: Result<(), RuntimeError>| {
            result.map_err(|e| HandlerError::new(format!("X11: Present failed: {e}")))
        };
        match &window.frame.data {
            X11Memory::Shared(segment) => {
                let shmseg = segment.shmseg();
                shown(x11_window.show_shared(segment))?;
                self.in_flight.push((shmseg, window));
            }
            X11Memory::Heap(_) => {
                shown(x11_window.show_heap(&window.frame))?;
                out.blitted(window);
            }
        }
        Ok(())
    }

    fn handle_control(
        &mut self,
        ctrl: DisplayControl,
        _out: &mut DriverOut,
    ) -> Result<(), actor_scheduler::HandlerError> {
        if let Some(window) = &mut self.window {
            match ctrl {
                DisplayControl::Pacing(_) | DisplayControl::Rendered(_) => {
                    unreachable!("platform consumes pacing events")
                }
                DisplayControl::SetTitle { title, .. } => {
                    window.set_title(&title);
                }
                DisplayControl::SetSize { width, height, .. } => {
                    window.set_size(width, height);
                }
                DisplayControl::Copy { selection, text } => {
                    window.copy(selection, text);
                }
                DisplayControl::RequestPaste { selection } => {
                    window.request_paste(selection);
                }
                DisplayControl::ToggleFullscreen { .. } => window.toggle_fullscreen(),
                DisplayControl::SetCursor { cursor, .. } => {
                    window.set_cursor(cursor);
                }
                DisplayControl::Bell => {
                    window.bell();
                }
                DisplayControl::ShowWindow { .. } => window.show(),
                DisplayControl::HideWindow { .. } => window.hide(),
                // X11 retains nothing to repaint: every present uploads a whole frame, so
                // the next present is the redraw.
                DisplayControl::RequestRedraw { .. } => {}
            }
        }
        Ok(())
    }

    fn handle_management(
        &mut self,
        mgmt: DisplayMgmt,
        out: &mut DriverOut,
    ) -> Result<(), actor_scheduler::HandlerError> {
        match mgmt {
            DisplayMgmt::Create { settings } => {
                info!(
                    "X11: Creating window '{}' {}x{}",
                    settings.title, settings.width, settings.height
                );
                match X11Window::new(&settings, &self.waker, &self.connection) {
                    Ok(window) => {
                        // Geometry only — the driver allocates the buffer from this. X11 samples
                        // 1:1, so the lattice and the point extent are the same numbers.
                        out.event(DisplayEvent::WindowCreated {
                            surface: Surface {
                                id: WindowId(window.window),
                                width_px: window.width,
                                height_px: window.height,
                                frame_width: window.width,
                                frame_height: window.height,
                                scale: window.scale_factor,
                            },
                        });
                        if self.observe_refresh {
                            self.clock = Some(super::refresh::Clock::new(
                                self.connection.display(),
                                window.window,
                            ));
                        }
                        self.window = Some(window);
                    }
                    Err(e) => {
                        return Err(HandlerError::new(format!(
                            "X11: failed to create window '{}': {e}",
                            settings.title
                        )));
                    }
                }
            }
            DisplayMgmt::Destroy { id } => {
                self.sinks.remove(&id);
                // Drop the window to close it, then collect every frame still being read: the
                // sync is the input after which every completion for a put already sent is
                // queued, and with no window there is no event pump to wait for them.
                self.clock = None;
                self.window = None;
                // SAFETY: a round trip on a live connection.
                unsafe { xlib::XSync(self.connection.display(), xlib::False) };
                self.drain_pending(out)?;
                if !self.in_flight.is_empty() {
                    return Err(HandlerError::new(format!(
                        "X11: {} frames still in flight after the window was destroyed and the \
                         connection synced; their completions never came",
                        self.in_flight.len()
                    )));
                }
            }
            // Answered by `PlatformActor` from its keeper; the ops hold no buffer.
            DisplayMgmt::RequestWindow => {}
            DisplayMgmt::CreateSink { surface } => {
                let audio = super::audio::LinuxAudioSink::open_blocks(surface)
                    .map_err(|e| HandlerError::new(format!("ALSA: CreateSink failed: {e}")))?;
                let actual = audio.surface();
                self.sinks.insert(actual.id, audio);
                out.event(DisplayEvent::SinkCreated { surface: actual });
            }
            DisplayMgmt::RequestSink => {}
        }
        Ok(())
    }

    fn handle_os(
        &mut self,
        status: SystemStatus,
        out: &mut DriverOut,
    ) -> Result<ActorStatus, HandlerError> {
        // With no window the waker has no target, so nothing could interrupt a blocking read.
        if self.window.is_none() {
            return Ok(ActorStatus::Idle);
        }
        let display = self.connection.display();
        // If Busy, check pending without blocking. If Idle, block on XNextEvent (the waker
        // interrupts it; so does a completion).
        // SAFETY: event reads on a live connection.
        if let Some(clock) = &mut self.clock {
            let wait =
                matches!(status, SystemStatus::Idle) && unsafe { xlib::XPending(display) == 0 };
            if let Some(tick) = clock.fallback(display, wait)? {
                out.refresh = Some(tick);
                self.drain_pending(out)?;
                return Ok(ActorStatus::Busy);
            }
        }
        let has_event = match status {
            SystemStatus::Idle => true,
            SystemStatus::Busy => unsafe { xlib::XPending(display) > 0 },
        };
        if !has_event {
            return Ok(ActorStatus::Idle);
        }
        let mut event: xlib::XEvent = unsafe { mem::zeroed() };
        unsafe { xlib::XNextEvent(display, &mut event) };
        self.dispatch(&event, out)?;
        self.drain_pending(out)?;
        Ok(ActorStatus::Busy)
    }
}

impl LinuxOps {
    /// Dispatch every event already queued, without blocking.
    fn drain_pending(&mut self, out: &mut DriverOut) -> Result<(), HandlerError> {
        let display = self.connection.display();
        let mut event: xlib::XEvent = unsafe { mem::zeroed() };
        // SAFETY: event reads on a live connection.
        while unsafe { xlib::XPending(display) } > 0 {
            unsafe { xlib::XNextEvent(display, &mut event) };
            self.dispatch(&event, out)?;
        }
        Ok(())
    }
}
