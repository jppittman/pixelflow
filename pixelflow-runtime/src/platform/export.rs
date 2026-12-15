//! Emit a fixed-size RGBA scene and optional SIMD sound fields for the browser.
use crate::audio::AudioDomain;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_graphics::{
    render::{Pixel, Rgba8, packed::packed_kernel},
    scene3d::Rgba,
};
use std::{fs, path::Path};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Emit a cue under its Wasm import namespace. Unlimited playback needs
/// a proven X cycle whose length is integral at the eventual device rate.
pub fn cue(dir: &Path, name: &str, field: &Kernel, domain: impl Into<AudioDomain>) -> Result<()> {
    assert!(!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
    // Keep finite cues intact even when their X period spans fractional samples.
    let (field, duration_ns, cycle_seconds) = match domain.into() {
        AudioDomain::Until(range) if range.end.is_zero() => {
            return Err("audio cue needs positive duration".into());
        }
        AudioDomain::Until(range) => (
            field.clone(),
            Some(u64::try_from(range.end.as_nanos())?),
            None,
        ),
        AudioDomain::Unbounded => {
            let (seconds, body) = field
                .x_cycle()
                .ok_or("unlimited audio cue needs a proven X period")?;
            (body, None, Some(seconds))
        }
    };
    fs::create_dir_all(dir)?;
    // Link the time coordinate at playback. SIMD lanes sample pixel centers,
    // so remove the half-sample bias before adding the integral block origin.
    let origin = Uniform::new(0.);
    let period = Uniform::new(1.);
    let seconds = Kernel::x()
        .sub(&Kernel::constant(0.5))
        .add(&origin.kernel())
        .mul(&period.kernel());
    let waveform = field.at(&seconds, Kernel::constant(0.));
    let audio = pixelflow_codegen::web::pixels(&waveform, [4, 1], &[origin, period])?;
    assert!(
        audio.tables.is_empty(),
        "worklet fields cannot import tables"
    );
    fs::write(dir.join(format!("audio_{name}.wasm")), audio.wasm()?)?;
    fs::write(
        dir.join(format!("audio_{name}.rs")),
        format!(
            r#"#[link(wasm_import_module="audio_{name}")]
unsafe extern "C" {{
    pub fn collapse(first:u32,end:u32,tables:usize,args:*const f32,out:*mut f32);
}}
pub const DURATION_NS:Option<u64>={duration_ns:?};
pub const CYCLE_SECONDS:Option<f32>={cycle_seconds:?};
pub const DEFAULTS:[f32;{}]={:?};
pub const SLOTS:[usize;2]={:?};"#,
            audio.defaults.len(),
            audio.defaults,
            audio.slots
        ),
    )?;

    Ok(())
}

/// Emit both renderers and their common bindings for the WASI application.
pub fn scene(dir: &Path, size: [u32; 2], color: &Rgba, params: &[Uniform]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let packed = packed_kernel(color, Rgba8::packed_shifts().expect("RGBA shifts"));
    let kernel = pixelflow_core::lattice::materialize::Plan::discover(&packed).pixel_program(size);
    let p = pixelflow_codegen::web::pixels(&kernel, size, params)?;
    let wasm = p.wasm()?;
    let wgsl = p.wgsl()?;
    fs::write(dir.join("pixels.wgsl"), wgsl)?;
    fs::write(dir.join("pixels.wasm"), wasm)?;
    fs::write(dir.join("tables.bin"), p.tables)?;
    fs::write(
        dir.join("bindings.rs"),
        format!("({size:?},{:?},&{:?})", p.slots, p.defaults),
    )?;
    fs::write(
        dir.join("layout.json"),
        format!(
            r#"{{"extent":{size:?},"slots":{:?},"defaults":{:?}}}"#,
            p.slots, p.defaults
        ),
    )?;

    Ok(())
}
