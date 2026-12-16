//! Emit a fixed-size RGBA scene for the browser.
use pixelflow_core::Uniform;
use pixelflow_graphics::{
    render::{Pixel, Rgba8, packed::packed_kernel},
    scene3d::Rgba,
};
use std::{fs, path::Path};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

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
