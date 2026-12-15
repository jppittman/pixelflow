//! Device adapter for a single AudioWorkletProcessor on the shared WASI heap.
use super::super::{AudioScene, AudioTarget, MIX_SAMPLES, SoundField};
use pixelflow_core::lattice::LinkedLine;
use std::num::NonZeroU32;

type Batch = fn(&[f32], &mut [f32; 4]);

#[link(wasm_import_module = "kernel")]
unsafe extern "C" {
    fn compile(bytes: *const u8, len: usize) -> u32;
    fn collapse(id: u32, args: *const f32, out: *mut f32);
}

/// An entry bound to the worklet heap.
pub enum Entry {
    Static(Batch),
    Dynamic(u32),
}

impl Entry {
    fn run(&self, args: &[f32], out: &mut [f32; 4]) {
        match self {
            Self::Static(batch) => batch(args, out),
            // SAFETY: the module and argument layout come from the same
            // compilation and the output holds one complete SIMD batch.
            Self::Dynamic(id) => unsafe { collapse(*id, args.as_ptr(), out.as_mut_ptr()) },
        }
    }
}

pub(in crate::audio) fn bind(
    field: pixelflow_core::Kernel,
    domain: super::super::AudioDomain,
) -> Field {
    let program = super::browser::compile(&field, domain).expect("compile audio kernel");
    // SAFETY: the browser copies the module before this call returns.
    let id = unsafe { compile(program.bytes.as_ptr(), program.bytes.len()) };
    Field {
        defaults: program.defaults.into_boxed_slice(),
        slots: program.slots,
        batch: Entry::Dynamic(id),
        cycle_seconds: program.cycle_seconds,
    }
}

/// A linked SIMD field with uniforms for sample origin and seconds per sample.
pub struct Field {
    defaults: Box<[f32]>,
    slots: [usize; 2],
    batch: Entry,
    cycle_seconds: Option<f32>,
}
impl Field {
    /// Bind the compiler's argument layout to its four-lane entry point.
    pub fn new(defaults: &'static [f32], slots: [usize; 2], batch: Batch) -> Self {
        assert!(slots[0] != slots[1] && slots.iter().all(|&s| s < defaults.len()));
        Self {
            defaults: defaults.into(),
            slots,
            batch: Entry::Static(batch),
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
impl SoundField for Field {
    type Line = LinkedLine<4, Entry>;
    fn prepare(self, rate: NonZeroU32) -> (Self::Line, Option<usize>) {
        let [origin, seconds_per_sample] = self.slots;
        let mut args: Box<[f32]> = self.defaults;
        args[seconds_per_sample] = 1. / rate.get() as f32;
        (
            LinkedLine::with_context(self.batch, args, origin, Entry::run),
            self.cycle_seconds
                .map(|seconds| super::cycle::samples(seconds, rate)),
        )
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
    #[doc(hidden)]
    pub fn bind_linked(
        &mut self,
        field: Field,
        domain: Option<std::time::Duration>,
    ) -> super::super::Sound {
        self.register(Some(field), domain.into())
    }

    #[doc(hidden)]
    pub fn add_linked(
        &mut self,
        field: Field,
        domain: Option<std::time::Duration>,
    ) -> super::super::Cue {
        super::super::Cue {
            window: self.window(),
            sound: self.bind_linked(field, domain),
        }
    }
}

/// Bind a browser field to a sound without allocating a window.
#[macro_export]
macro_rules! web_sound {
    ($scene:expr,$name:literal) => {{ $crate::web_field!($scene, $name, bind_linked) }};
}

/// Register a cue emitted by the native browser exporter.
#[macro_export]
macro_rules! web_cue {
    ($scene:expr,$name:literal) => {{ $crate::web_field!($scene, $name, add_linked) }};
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
