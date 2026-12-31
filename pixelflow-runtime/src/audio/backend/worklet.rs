//! Device adapter for AudioWorkletProcessors on the shared WASI heap.
use super::super::{AudioTarget, BLOCK_SAMPLES, NotANumber, timeline::Moment};
use crate::api::public::WindowId;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::{Duration, Instant};

const MILLIS_PER_SECOND: f64 = 1e3;
const NANOS_PER_SECOND: f64 = 1e9;

#[link(wasm_import_module = "kernel")]
unsafe extern "C" {
    // JavaScript passes this opaque handle back to the Rust callbacks.
    safe fn ready(sink: u64, device: *mut core::ffi::c_void);
    fn prepare(id: usize, ptr: *const u8, len: usize);
}

/// One audio context's device. The page's thread keeps `zero` current while
/// the context's own thread, which has no system clock, renders the rest.
pub(crate) struct Device {
    /// The timeline's nanoseconds when the context's time was zero.
    zero: AtomicI64,
    /// Set by the context's thread, which cannot log.
    not_a_number: AtomicBool,
    /// Whether the page has said so.
    reported: AtomicBool,
    target: AudioTarget,
    output: [f32; BLOCK_SAMPLES],
}

impl Device {
    /// Publish the resident modules on the principal, then hand the device over.
    pub(crate) fn publish(sink: WindowId, target: AudioTarget) {
        for entry in target.signal.resident_entries() {
            let (id, bytes) = entry.module();
            // SAFETY: the browser copies the module before returning.
            unsafe { prepare(id, bytes.as_ptr(), bytes.len()) };
        }
        ready(
            sink.0,
            Box::into_raw(Box::new(Self {
                zero: AtomicI64::new(Moment::from(Instant::now()).nanos()),
                not_a_number: AtomicBool::new(false),
                reported: AtomicBool::new(false),
                target,
                output: [0.; BLOCK_SAMPLES],
            }))
            .cast(),
        );
    }
}

/// Record that the sample at `context` seconds is heard `lead` milliseconds
/// from now. The page measures both, from the browser's output timestamp, and
/// calls often enough that what the device's thread found is reported here.
#[unsafe(no_mangle)]
unsafe extern "C" fn audio_clock(device: *const Device, context: f64, lead: f64) {
    let since_zero = lead / MILLIS_PER_SECOND - context;
    let zero = Moment::from(Instant::now()).nanos() + (since_zero * NANOS_PER_SECOND) as i64;
    // SAFETY: the device lives until `audio_close`, and only its atomics are
    // borrowed here.
    let (shared, not_a_number, reported) = unsafe {
        (
            &(*device).zero,
            &(*device).not_a_number,
            &(*device).reported,
        )
    };
    shared.store(zero, Ordering::Relaxed);
    if not_a_number.load(Ordering::Relaxed) && !reported.swap(true, Ordering::Relaxed) {
        // The browser's console is this target's log.
        eprintln!("an audio sink is silent where {NotANumber}");
    }
}

/// Free a device whose context has closed.
#[unsafe(no_mangle)]
unsafe extern "C" fn audio_close(device: *mut Device) {
    // SAFETY: the page calls this once, when no processor can run again.
    drop(unsafe { Box::from_raw(device) });
}

// A callback instance never calls wasi_thread_start or _initialize. Reserve
// its own aligned linear stack before it enters any Rust function.
#[unsafe(no_mangle)]
extern "C" fn audio_stack() -> usize {
    let stack = Box::leak(vec![0u128; 4096].into_boxed_slice());
    stack.as_ptr_range().end as usize
}

/// Render the frames that start at `context` seconds of the context's time.
#[unsafe(no_mangle)]
unsafe extern "C" fn audio_render(device: *mut Device, frames: usize, context: f64) -> *const f32 {
    // SAFETY: the single processor is the only user of the target and output,
    // and the other two are atomics shared with the page.
    let (zero, not_a_number, target, output) = unsafe {
        (
            &(*device).zero,
            &(*device).not_a_number,
            &mut (*device).target,
            &mut (&mut (*device).output)[..frames],
        )
    };
    let zero = Moment::from_nanos(zero.load(Ordering::Relaxed));
    let heard = zero + Duration::from_secs_f64(context);
    if target.render_frames(heard, output, 1).is_err() {
        not_a_number.store(true, Ordering::Relaxed);
    }
    output.as_ptr()
}
