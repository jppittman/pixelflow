//! Device adapter for a single AudioWorkletProcessor on the shared WASI heap.
use super::super::{AudioScene, AudioTarget, MIX_SAMPLES, SampleLine, SoundField};
use std::num::NonZeroU32;

type Batch = fn(&[f32], &mut [f32; 4]);

/// A linked SIMD field with uniforms for sample origin and seconds per sample.
pub struct Field {
    defaults: &'static [f32],
    slots: [usize; 2],
    batch: Batch,
    cycle_seconds: Option<f32>,
}
impl Field {
    /// Bind the compiler's argument layout to its four-lane entry point.
    pub fn new(defaults: &'static [f32], slots: [usize; 2], batch: Batch) -> Self {
        assert!(slots[0] != slots[1] && slots.iter().all(|&s| s < defaults.len()));
        Self {
            defaults,
            slots,
            batch,
            cycle_seconds: None,
        }
    }
    /// The linked body covers one cycle when the exporter removed an X wrap.
    #[must_use]
    pub fn with_cycle(mut self, seconds: Option<f32>) -> Self {
        self.cycle_seconds = seconds;
        self
    }
}
pub(in crate::audio) struct Line {
    args: Box<[f32]>,
    origin: usize,
    batch: Batch,
}
impl SoundField for Field {
    type Line = Line;
    fn prepare(self, rate: NonZeroU32) -> (Line, Option<usize>) {
        let [origin, seconds_per_sample] = self.slots;
        let mut args: Box<[f32]> = Box::from(self.defaults);
        args[seconds_per_sample] = 1. / rate.get() as f32;
        (
            Line {
                args,
                origin,
                batch: self.batch,
            },
            self.cycle_seconds
                .map(|seconds| super::cycle::samples(seconds, rate)),
        )
    }
}
impl SampleLine for Line {
    fn collapse_into(&mut self, offset: usize, samples: &mut [f32]) {
        for (i, chunk) in samples.chunks_mut(4).enumerate() {
            self.args[self.origin] = (offset + i * 4) as f32;
            let mut lanes = [0.; 4];
            (self.batch)(&self.args, &mut lanes);
            chunk.copy_from_slice(&lanes[..chunk.len()]);
        }
    }
}

/// A page-lifetime device. Only the processor owns the returned pointer.
pub struct Device {
    target: AudioTarget,
    output: [f32; MIX_SAMPLES],
}
impl Device {
    /// Prepare on the principal before transferring ownership to the worklet.
    #[must_use]
    pub fn open(scene: AudioScene, rate: NonZeroU32) -> *mut Self {
        Box::into_raw(Box::new(Self {
            target: scene.prepare(rate),
            output: [0.; MIX_SAMPLES],
        }))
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

impl AudioScene {
    /// Bind a linked SIMD field for presentation on any window of this scene.
    #[must_use]
    pub fn bind(
        &mut self,
        field: Field,
        domain: impl Into<super::super::AudioDomain>,
    ) -> super::super::Sound {
        self.register(Some(field), domain.into())
    }
}

/// Bind a browser field to a sound without allocating a window.
#[macro_export]
macro_rules! web_sound {
    ($scene:expr,$name:literal) => {{ $crate::web_field!($scene, $name, bind) }};
}

/// Register a cue emitted by the native browser exporter.
#[macro_export]
macro_rules! web_cue {
    ($scene:expr,$name:literal) => {{ $crate::web_field!($scene, $name, add) }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! web_field {
    ($scene:expr,$name:literal,$method:ident) => {{
        mod linked {
            include!(concat!(env!("PIXELFLOW_BUILD"), "/audio_", $name, ".rs"));
        }
        use linked::*;
        let field = $crate::audio::backend::worklet::Field::new(&DEFAULTS, SLOTS, |args, out| {
            // SAFETY: the linked single SIMD batch uses this exact argument layout.
            unsafe { collapse(0, 1, 0, args.as_ptr(), out.as_mut_ptr()) };
        })
        .with_cycle(CYCLE_SECONDS);
        $scene.$method(field, DURATION_NS.map(std::time::Duration::from_nanos))
    }};
}
