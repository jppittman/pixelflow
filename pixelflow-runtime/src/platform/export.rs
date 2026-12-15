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
    let domain = domain.into();
    let audio = crate::audio::backend::browser::compile(field, domain)?;
    let duration_ns = match domain {
        AudioDomain::Until(range) => Some(u64::try_from(range.end.as_nanos())?),
        AudioDomain::Unbounded => None,
    };
    let cycle_seconds = audio.cycle_seconds;
    fs::create_dir_all(dir)?;
    fs::write(dir.join(format!("audio_{name}.wasm")), audio.bytes)?;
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
    fs::write(
        dir.join("rows.wasm"),
        pixelflow_codegen::web::row_dispatch(),
    )?;
    let pixel_pages = p.minimum_pages()?;
    let table_pages = p.tables.len().div_ceil(65536);
    fs::write(dir.join("tables.bin"), p.tables)?;
    fs::write(
        dir.join("bindings.rs"),
        format!("({size:?},{:?},&{:?})", p.slots, p.defaults),
    )?;
    fs::write(
        dir.join("layout.json"),
        format!(
            r#"{{"extent":{size:?},"tablePages":{table_pages},"pixelPages":{pixel_pages},"slots":{:?},"defaults":{:?}}}"#,
            p.slots, p.defaults
        ),
    )?;

    Ok(())
}
