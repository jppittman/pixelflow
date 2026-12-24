//! Device adapter for AudioWorkletProcessors on the shared WASI heap.
use super::super::{AudioTarget, MIX_SAMPLES, timeline::Moment};
use crate::api::public::WindowId;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{Duration, Instant};

const MILLIS_PER_SECOND: f64 = 1e3;
const NANOS_PER_SECOND: f64 = 1e9;

#[link(wasm_import_module = "kernel")]
unsafe extern "C" {
    safe fn ready(sink: u64, device: *mut Device);
    fn prepare(id: usize, ptr: *const u8, len: usize);
}

/// One audio context's device. The page's thread keeps `zero` current while
/// the context's own thread, which has no system clock, renders the rest.
pub(crate) struct Device {
    /// The timeline's nanoseconds when the context's time was zero.
    zero: AtomicI64,
    target: AudioTarget,
    output: [f32; MIX_SAMPLES],
}

impl Device {
    /// Publish the resident modules on the principal, then hand the device over.
    pub(crate) fn publish(sink: WindowId, target: AudioTarget) {
        for signal in target
            .sounds
            .iter()
            .flat_map(|s| std::iter::once(&s.signal).chain(&s.gain))
        {
            for entry in signal.field.resident_entries() {
                let (id, bytes) = entry.module();
                // SAFETY: the browser copies the module before returning.
                unsafe { prepare(id, bytes.as_ptr(), bytes.len()) };
            }
        }
        ready(
            sink.0,
            Box::into_raw(Box::new(Self {
                zero: AtomicI64::new(Moment::from(Instant::now()).nanos()),
                target,
                output: [0.; MIX_SAMPLES],
            })),
        );
    }
}

/// Record that the sample at `context` seconds is heard `lead` milliseconds
/// from now. The page measures both, from the browser's output timestamp.
#[unsafe(no_mangle)]
unsafe extern "C" fn audio_clock(device: *const Device, context: f64, lead: f64) {
    let since_zero = lead / MILLIS_PER_SECOND - context;
    let zero = Moment::from(Instant::now()).nanos() + (since_zero * NANOS_PER_SECOND) as i64;
    // SAFETY: the device lives until `audio_close`, and only its atomic is
    // borrowed here.
    unsafe { &(*device).zero }.store(zero, Ordering::Relaxed);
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
    // SAFETY: the single processor is the only user of these two fields, and
    // `zero` is an atomic shared with the page.
    let (zero, target, output) = unsafe {
        (
            &(*device).zero,
            &mut (*device).target,
            &mut (&mut (*device).output)[..frames],
        )
    };
    let zero = Moment::from_nanos(zero.load(Ordering::Relaxed));
    let heard = zero + Duration::from_secs_f64(context);
    target.render_frames(heard, output, 1);
    output.as_ptr()
}
