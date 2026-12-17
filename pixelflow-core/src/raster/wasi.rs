// Standalone WASI bakes have no browser worker spawner.
pub(super) fn dispatch(raster: &super::Raster<'_>, out: &mut [f32]) {
    raster.fill(0, out);
}
