use crate::lattice::quotient::Rates;

/// Relative compilation and tabulation prices for this raster target.
pub(crate) const PRODUCT_RATES: Rates = Rates {
    expansion: 1_200_000,
    digit: 12,
    index: 2,
    group: 3,
    ..Rates::SIMD
};

// Standalone WASI bakes have no browser worker spawner.
pub(super) fn dispatch(raster: &super::Raster<'_>, out: &mut [f32]) {
    raster.fill(0, out);
}
