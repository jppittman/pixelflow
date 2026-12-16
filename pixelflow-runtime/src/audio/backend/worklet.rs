//! Device adapter for a single AudioWorkletProcessor on the shared WASI heap.
use super::super::{AudioScene, AudioTarget, MIX_SAMPLES};

#[link(wasm_import_module = "kernel")]
unsafe extern "C" {
    safe fn ready(device: *mut core::ffi::c_void);
    fn prepare(id: usize, ptr: *const u8, len: usize);
}

impl AudioScene {
    pub(crate) fn has_sources(&self) -> bool {
        !self.sources.is_empty()
    }
}

/// A page-lifetime device. Only the processor owns the returned pointer.
pub(crate) struct Device {
    target: AudioTarget,
    output: [f32; MIX_SAMPLES],
}
impl Device {
    /// Publish the resident modules on the principal, then transfer the device once.
    pub(crate) fn publish(target: AudioTarget) {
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
            Box::into_raw(Box::new(Self {
                target,
                output: [0.; MIX_SAMPLES],
            }))
            .cast(),
        );
    }
}

// A callback instance never calls wasi_thread_start or _initialize. Reserve
// its own aligned linear stack before it enters any Rust function.
#[unsafe(no_mangle)]
extern "C" fn audio_stack() -> usize {
    let stack = Box::leak(vec![0u128; 4096].into_boxed_slice());
    stack.as_ptr_range().end as usize
}

#[unsafe(no_mangle)]
unsafe extern "C" fn audio_render(device: *mut Device, frames: usize) -> *const f32 {
    // SAFETY: the single processor receives the unique device once at creation.
    let device = unsafe { &mut *device };
    let output = &mut device.output[..frames];
    device.target.render(output);
    output.as_ptr()
}
