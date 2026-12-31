//! X11 Present's media stream counter (MSC) advances on display refresh.
//! XShm completion is independent: it releases memory, never schedules frames.
use crate::display::ops::Refresh;
use actor_scheduler::HandlerError;
use std::{
    ffi::c_int,
    sync::OnceLock,
    time::{Duration, Instant},
};
use x11::xlib;

const FALLBACK: Duration = Duration::from_nanos(16_666_667);
const COMPLETE_NOTIFY: c_int = 1;
const NOTIFY_MSC: u8 = 1;
const COMPLETE_MASK: u32 = 2;

type Query = unsafe extern "C" fn(*mut xlib::Display, *mut c_int, *mut c_int, *mut c_int) -> c_int;
type Select = unsafe extern "C" fn(*mut xlib::Display, xlib::Window, u32) -> xlib::XID;
type Notify = unsafe extern "C" fn(*mut xlib::Display, xlib::Window, u32, u64, u64, u64);

struct Present {
    query: Query,
    select: Select,
    notify: Notify,
}
impl Present {
    fn load() -> Option<&'static Self> {
        static API: OnceLock<Option<Present>> = OnceLock::new();
        API.get_or_init(|| {
            // SAFETY: libXpresent.so.1 exports these signatures in Xpresent.h.
            // Keep it loaded for the process lifetime: Xlib retains its cookie hooks.
            unsafe {
                let handle = libc::dlopen(
                    c"libXpresent.so.1".as_ptr(),
                    libc::RTLD_NOW | libc::RTLD_LOCAL,
                );
                if handle.is_null() {
                    log::warn!(
                        "X11: libXpresent unavailable: {}. Using a 60 Hz timer",
                        std::ffi::CStr::from_ptr(libc::dlerror()).to_string_lossy()
                    );
                    return None;
                }
                let symbol = |name: &std::ffi::CStr| {
                    let ptr = libc::dlsym(handle, name.as_ptr());
                    assert!(!ptr.is_null(), "libXpresent is missing {name:?}");
                    ptr
                };
                Some(Present {
                    query: std::mem::transmute::<*mut libc::c_void, Query>(symbol(
                        c"XPresentQueryExtension",
                    )),
                    select: std::mem::transmute::<*mut libc::c_void, Select>(symbol(
                        c"XPresentSelectInput",
                    )),
                    notify: std::mem::transmute::<*mut libc::c_void, Notify>(symbol(
                        c"XPresentNotifyMSC",
                    )),
                })
            }
        })
        .as_ref()
    }
}

// Xpresent.h: XPresentCompleteNotifyEvent (Xlib's decoded cookie, not the wire event).
#[repr(C)]
#[derive(Clone, Copy)]
struct Complete {
    kind_of_event: c_int,
    serial: libc::c_ulong,
    send_event: xlib::Bool,
    display: *mut xlib::Display,
    extension: c_int,
    evtype: c_int,
    eid: u32,
    window: xlib::Window,
    serial_number: u32,
    ust: u64,
    msc: u64,
    kind: u8,
    mode: u8,
}

enum Source {
    Present {
        api: &'static Present,
        opcode: c_int,
        eid: xlib::XID,
        previous: Option<Counters>,
        pending: bool,
    },
    Timer {
        due: Instant,
    },
}

pub(super) struct Clock {
    window: xlib::Window,
    source: Source,
    mapped: bool,
}

impl Clock {
    pub(super) fn new(display: *mut xlib::Display, window: xlib::Window) -> Self {
        let source = Present::load()
            .and_then(|api| {
                let (mut opcode, mut event, mut error) = (0, 0, 0);
                // SAFETY: LinuxOps owns the live connection and newly created window.
                unsafe {
                    if (api.query)(display, &mut opcode, &mut event, &mut error) == 0 {
                        log::warn!("X11 server has no Present extension. Using a 60 Hz timer");
                        return None;
                    }
                    let eid = (api.select)(display, window, COMPLETE_MASK);
                    assert_ne!(eid, 0, "XPresentSelectInput failed");
                    Some(Source::Present {
                        api,
                        opcode,
                        eid,
                        previous: None,
                        pending: false,
                    })
                }
            })
            .unwrap_or_else(|| Source::Timer {
                due: Instant::now(),
            });
        Self {
            window,
            source,
            mapped: false,
        }
    }

    fn arm(&mut self, display: *mut xlib::Display, msc: u64) {
        if !self.mapped {
            return;
        }
        if let Source::Present { api, pending, .. } = &mut self.source {
            if *pending {
                return;
            }
            // SAFETY: subscribed window and display remain live through this request.
            unsafe {
                (api.notify)(display, self.window, 0, msc, 0, 0);
                xlib::XFlush(display);
            }
            *pending = true;
        }
    }

    pub(super) fn event(
        &mut self,
        display: *mut xlib::Display,
        event: &xlib::XEvent,
    ) -> Result<Option<Refresh>, HandlerError> {
        // SAFETY: the XEvent tag selects the active union member.
        match event.get_type() {
            xlib::MapNotify if unsafe { event.map.window } == self.window => {
                self.mapped = true;
                self.arm(display, 0);
                return Ok(None);
            }
            xlib::UnmapNotify if unsafe { event.unmap.window } == self.window => {
                self.mapped = false;
                return Ok(None);
            }
            xlib::GenericEvent => {}
            _ => return Ok(None),
        }
        let Source::Present {
            opcode,
            eid,
            pending,
            previous,
            ..
        } = &mut self.source
        else {
            return Ok(None);
        };
        // SAFETY: this is a generic event on this display. Claim its cookie once,
        // copy the decoded Present event, then release Xlib's storage.
        let mut cookie = unsafe { event.generic_event_cookie };
        if cookie.extension != *opcode || cookie.evtype != COMPLETE_NOTIFY {
            return Ok(None);
        }
        let value = unsafe {
            if xlib::XGetEventData(display, &mut cookie) == 0 {
                return Err(HandlerError::new("XPresent completion missing cookie"));
            }
            assert!(!cookie.data.is_null(), "null XPresent completion");
            let value = *cookie.data.cast::<Complete>();
            xlib::XFreeEventData(display, &mut cookie);
            value
        };
        if value.window != self.window || u64::from(value.eid) != *eid || value.kind != NOTIFY_MSC {
            return Ok(None);
        }
        *pending = false;
        let next = Counters {
            msc: value.msc,
            ust: value.ust,
        };
        let last = previous.replace(next);
        self.arm(display, value.msc + 1);
        let Some(last) = last else {
            return Ok(None);
        };
        if !self.mapped {
            return Ok(None);
        }
        let Some(interval) = period(last, next) else {
            log::warn!("XPresent counters changed discontinuously, resampling");
            return Ok(None);
        };
        let timestamp = Instant::now();
        Ok(Some(Refresh {
            timestamp,
            target_timestamp: timestamp + interval,
            refresh_interval: interval,
        }))
    }

    /// Wait for the timer's deadline, if this is a timer. Says whether it was.
    ///
    /// Waits on X11's own descriptor, so native events and the waker interrupt it without an
    /// extra polling thread.
    pub(super) fn wait_for_fallback(
        &self,
        display: *mut xlib::Display,
    ) -> Result<bool, HandlerError> {
        let Source::Timer { due } = &self.source else {
            return Ok(false);
        };
        if !self.mapped {
            return Ok(false);
        }
        // SAFETY: the connection owns this descriptor for the entire poll.
        let mut fd = libc::pollfd {
            fd: unsafe { xlib::XConnectionNumber(display) },
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            let timeout = due.saturating_duration_since(Instant::now()).as_millis() as i32 + 1;
            if unsafe { libc::poll(&mut fd, 1, timeout) } >= 0 {
                return Ok(true);
            }
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::Interrupted {
                return Err(HandlerError::new(format!("X11 poll failed: {error}")));
            }
        }
    }

    /// The timer's refresh, if its deadline has passed.
    pub(super) fn fallback(&mut self) -> Option<Refresh> {
        let Source::Timer { due } = &mut self.source else {
            return None;
        };
        if !self.mapped {
            return None;
        }
        let now = Instant::now();
        if now < *due {
            return None;
        }
        *due = (*due + FALLBACK).max(now);
        if *due == now {
            *due = now + FALLBACK;
        }
        Some(Refresh {
            timestamp: now,
            target_timestamp: *due,
            refresh_interval: FALLBACK,
        })
    }
}

/// XPresent's clock at one refresh.
#[derive(Clone, Copy)]
struct Counters {
    /// Media stream counter: refreshes since the server started.
    msc: u64,
    /// Unadjusted system time, in microseconds.
    ust: u64,
}

fn period(last: Counters, next: Counters) -> Option<Duration> {
    let frames = next.msc.checked_sub(last.msc)?;
    let micros = next.ust.checked_sub(last.ust)?;
    let period = micros.checked_div(frames)?;
    (period > 0).then(|| Duration::from_micros(period))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn at(msc: u64, ust: u64) -> Counters {
        Counters { msc, ust }
    }

    #[test]
    fn measured_period_accounts_for_missed_refreshes() {
        assert_eq!(
            period(at(10, 1000), at(13, 51001)),
            Some(Duration::from_micros(16667))
        );
        assert_eq!(period(at(10, 1000), at(10, 1001)), None);
        assert_eq!(period(at(10, 1000), at(1, 0)), None);
    }
}
