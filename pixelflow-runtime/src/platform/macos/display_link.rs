//! The view's CADisplayLink is a native input to the main-thread event pump.
//! A refresh supplies timing and wakes the pump to reclaim displaced surfaces.
//! Standalone presentation probes only need wakeups while surfaces are held.

use super::waker::CocoaWaker;
use crate::platform::macos::cocoa;
use crate::platform::macos::platform::PUMP_MODE;
use crate::platform::macos::sys::{self, BOOL, Id, NO, YES};
use crate::platform::waker::EventLoopWaker;
use std::ffi::c_void;
use std::sync::OnceLock;

use crate::vsync_actor::Refresh;
use std::{
    cell::RefCell,
    collections::HashMap,
    time::{Duration, Instant},
};

#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {
    fn CACurrentMediaTime() -> f64;
}

// AppKit may call back while MacWindow is mutably borrowed by the event pump.
// Keep observations separate from the window, keyed by the retained link.
thread_local! {
    static PENDING:RefCell<HashMap<usize,Refresh>>=RefCell::new(HashMap::new());
}

extern "C" fn refresh(_this: Id, _cmd: sys::Sel, link: Id) {
    // SAFETY: the callback receives a live CADisplayLink on the main run loop.
    let (source, target, media) = unsafe {
        (
            sys::send::<f64>(link, sys::sel(b"timestamp\0")),
            sys::send::<f64>(link, sys::sel(b"targetTimestamp\0")),
            CACurrentMediaTime(),
        )
    };
    let now = Instant::now();
    let period = Duration::from_secs_f64(target - source);
    assert!(
        !period.is_zero(),
        "CADisplayLink reported an empty refresh interval"
    );
    let timestamp = now - Duration::from_secs_f64((media - source).max(0.));
    PENDING.with_borrow_mut(|pending| {
        pending.insert(
            link as usize,
            Refresh {
                timestamp,
                target_timestamp: timestamp + period,
                refresh_interval: period,
            },
        );
    });
    CocoaWaker::new()
        .wake()
        .expect("the display link could not wake the pump");
}

/// The Objective-C class whose `refresh:` the link calls, registered once per process.
fn target_class() -> sys::Class {
    static CLASS: OnceLock<usize> = OnceLock::new();
    *CLASS.get_or_init(|| unsafe {
        let superclass = sys::class(b"NSObject\0");
        let cls = sys::objc_allocateClassPair(
            superclass,
            c"PixelflowDisplayLinkTarget".as_ptr().cast(),
            0,
        );
        assert!(
            !cls.is_null(),
            "failed to allocate PixelflowDisplayLinkTarget class"
        );
        let added = sys::class_addMethod(
            cls,
            sys::sel(b"refresh:\0"),
            refresh as *const c_void,
            // v@:@ — returns void, takes (self, _cmd, link)
            c"v@:@".as_ptr().cast(),
        );
        assert!(added == YES, "failed to add refresh: method");
        sys::objc_registerClassPair(cls);
        cls as usize
    }) as sys::Class
}

/// A view's display link, on the main run loop in the pump's mode, created paused.
#[derive(Debug)]
pub struct DisplayLink {
    link: Id,
    observing: bool,
}

impl DisplayLink {
    /// The link for `view`'s display.
    ///
    /// # Panics
    ///
    /// Panics if the view gives no link: below macOS 14 the selector does not exist, and a
    /// platform that cannot learn of refreshes can never release a displaced surface.
    pub fn for_view(view: Id) -> Self {
        unsafe {
            let cls = target_class();
            let target: Id = sys::send(sys::send(cls, sys::sel(b"alloc\0")), sys::sel(b"init\0"));
            assert!(
                !target.is_null(),
                "failed to instantiate PixelflowDisplayLinkTarget"
            );
            let selector = sys::sel(b"displayLinkWithTarget:selector:\0");
            let responds: BOOL = sys::send_1(view, sys::sel(b"respondsToSelector:\0"), selector);
            assert!(
                responds == YES,
                "NSView has no displayLinkWithTarget:selector: (macOS 14 or later is required)"
            );
            // The link retains its target; ours is not needed past this.
            let link: Id = sys::send_2(view, selector, target, sys::sel(b"refresh:\0"));
            sys::send::<()>(target, sys::sel(b"release\0"));
            assert!(!link.is_null(), "the view returned no display link");
            // Autoreleased: keep it until `Drop` invalidates it.
            sys::send::<Id>(link, sys::sel(b"retain\0"));
            sys::send_1::<(), BOOL>(link, sys::sel(b"setPaused:\0"), YES);
            let run_loop: Id = sys::send(sys::class(b"NSRunLoop\0"), sys::sel(b"mainRunLoop\0"));
            // The pump's mode: a link in any other would fire only while something else waits.
            let mode = cocoa::make_nsstring(PUMP_MODE);
            sys::send_2::<(), Id, Id>(link, sys::sel(b"addToRunLoop:forMode:\0"), run_loop, mode);
            sys::send::<()>(mode, sys::sel(b"release\0"));
            Self {
                link,
                observing: false,
            }
        }
    }

    pub fn observe(&mut self) {
        self.observing = true;
        self.follow(0);
    }

    pub fn take_refresh(&self) -> Option<Refresh> {
        let sample = PENDING.with_borrow_mut(|p| p.remove(&(self.link as usize)));
        sample.filter(|_| self.observing)
    }

    /// Reclamation and application pacing share one native link.
    pub fn follow(&mut self, held: usize) {
        let paused = match held {
            0 if !self.observing => YES,
            _ => NO,
        };
        unsafe { sys::send_1::<(), BOOL>(self.link, sys::sel(b"setPaused:\0"), paused) };
    }

    /// Whether the link is firing: the observable half of [`follow`](Self::follow).
    #[must_use]
    pub fn is_running(&self) -> bool {
        let paused: BOOL = unsafe { sys::send(self.link, sys::sel(b"isPaused\0")) };
        paused == NO
    }
}

impl Drop for DisplayLink {
    fn drop(&mut self) {
        PENDING.with_borrow_mut(|p| {
            p.remove(&(self.link as usize));
        });
        unsafe {
            // Off the run loop and its target released; then our retain.
            sys::send::<()>(self.link, sys::sel(b"invalidate\0"));
            sys::send::<()>(self.link, sys::sel(b"release\0"));
        }
    }
}
