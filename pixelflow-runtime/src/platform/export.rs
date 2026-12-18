//! Emit fixed-size scenes and real-valued fields for the browser.
use pixelflow_core::{Kernel, Uniform};
use pixelflow_graphics::{
    render::{Pixel, Rgba8, packed::packed_kernel},
    scene3d::Rgba,
};
use std::{fs, path::Path};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Emit both renderers and their common bindings for the WASI application.
pub fn scene(dir: &Path, size: [u32; 2], color: &Rgba, params: &[Uniform]) -> Result<()> {
    scene_with_planes(dir, size, color, params, Vec::new())
}

/// Emit local sampling programs alongside both residual renderers.
pub fn scene_with_planes(
    dir: &Path,
    size: [u32; 2],
    color: &Rgba,
    params: &[Uniform],
    planes: Vec<(
        pixelflow_core::lattice::manifold::DiscreteParam,
        Kernel,
        [u32; 2],
    )>,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let packed = packed_kernel(color, Rgba8::packed_shifts().expect("RGBA shifts"));
    let (kernel, pixels) =
        pixelflow_core::lattice::materialize::Plan::discover(&packed).deferred_pixels(size);
    let mut planes = planes;
    planes.extend(pixels.into_recipes());
    let image = pixelflow_core::lattice::manifold::image::encode_pixels(&kernel, &planes, size);
    let p = pixelflow_codegen::web::fragment(&image.rows, size, params)?;
    fs::write(dir.join("scene.pfl"), &image.bytes)?;
    let table_bytes = p.table_bytes;
    fs::write(dir.join("pixels.wgsl"), p.source)?;
    let table_pages = table_bytes.div_ceil(65536);
    let image_pages = image.bytes.len().div_ceil(65536);
    fs::write(
        dir.join("bindings.rs"),
        format!("({size:?},{:?},&{:?})", p.slots, p.defaults),
    )?;
    fs::write(
        dir.join("layout.json"),
        format!(
            r#"{{"tableBytes":{table_bytes},"extent":{size:?},"tablePages":{table_pages},"imagePages":{image_pages},"slots":{:?},"defaults":{:?}}}"#,
            p.slots, p.defaults
        ),
    )?;
    Ok(())
}

/// Export real WebGPU stages. The index is the complete binding contract.
/// Captured samples and defaults travel as little-endian bytes so that
/// every bit pattern, including infinity, survives export.
pub fn compute(dir: &Path, graph: &pixelflow_core::lattice::quotient::web::Graph) -> Result<()> {
    use std::io::{BufWriter, Write};
    fs::create_dir_all(dir)?;
    let mut samples = BufWriter::new(fs::File::create(dir.join("compute.bin"))?);
    let mut write = |table: &[f32]| -> Result<()> {
        for x in table {
            samples.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    };
    let mut tables = vec![];
    for data in &graph.tables {
        tables.push(data.len());
        write(data)?;
    }
    let mut steps = vec![];
    for (i, dispatch) in graph.dispatches.iter().enumerate() {
        let f = &dispatch.field;
        fs::write(dir.join(format!("compute-{i}.wgsl")), &f.source)?;
        write(&f.defaults)?;
        steps.push(format!(
            r#"{{"extent":{:?},"groups":{:?},"args":{},"inputs":{:?}}}"#,
            f.extent,
            f.groups,
            f.defaults.len(),
            dispatch.inputs
        ));
    }
    samples.flush()?;
    fs::write(
        dir.join("compute.json"),
        format!(
            r#"{{"parameters":{:?},"tables":{tables:?},"steps":[{}]}}"#,
            graph.parameters,
            steps.join(",")
        ),
    )?;
    Ok(())
}
