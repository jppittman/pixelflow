//! The host exporter and browser use the same waveform and uniform layout.
use super::super::AudioDomain;
use pixelflow_core::{Kernel, Uniform};

pub(crate) struct Program {
    pub bytes: Vec<u8>,
    pub defaults: Vec<f32>,
    pub slots: [usize; 2],
    pub cycle_seconds: Option<f32>,
}

pub(crate) fn compile(
    field: &Kernel,
    domain: AudioDomain,
) -> Result<Program, Box<dyn std::error::Error>> {
    // Keep finite cues intact even when their X period spans fractional samples.
    let (field, cycle_seconds) = match domain {
        AudioDomain::Until(range) if range.end.is_zero() => {
            return Err("audio cue needs positive duration".into());
        }
        AudioDomain::Until(_) => (field.clone(), None),
        AudioDomain::Unbounded => {
            let (seconds, body) = field
                .x_cycle()
                .ok_or("unlimited audio cue needs a proven X period")?;
            (body, Some(seconds))
        }
    };
    // Link the time coordinate at playback. SIMD lanes sample pixel centers,
    // so remove the half-sample bias before adding the integral block origin.
    let origin = Uniform::new(0.);
    let period = Uniform::new(1.);
    let seconds = Kernel::x()
        .sub(&Kernel::constant(0.5))
        .add(&origin.kernel())
        .mul(&period.kernel());
    let waveform = field.at(&seconds, Kernel::constant(0.));
    // A constant field can lose the entire clock during composition.
    // Keep its writable clock slots outside the emitted program's arguments.
    let uniforms = &waveform.link_signature().expanded.uniforms;
    let clock = [origin, period];
    let mut audio = pixelflow_codegen::web::pixels(&waveform, [4, 1], &[])?;
    let slots = clock.map(|handle| {
        uniforms
            .iter()
            .position(|u| u.id == handle.identity())
            .unwrap_or_else(|| {
                audio.defaults.push(0.);
                audio.defaults.len() - 1
            })
    });
    assert!(
        audio.tables.is_empty(),
        "worklet fields cannot import tables"
    );

    Ok(Program {
        bytes: audio.wasm()?,
        defaults: audio.defaults,
        slots,
        cycle_seconds,
    })
}
