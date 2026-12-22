//! Font-backed captions are baked on the host during scene construction.
use crate::fonts::{self, Font};
use pixelflow_core::{Kernel, Lattice};

/// Tabulate one centered text run at the requested texels per logical unit.
/// Reuse the resulting coverage like any other kernel.
///
/// # Panics
/// Requires a supported glyph and advance for each character and positive
/// finite metrics. Empty labels have zero coverage.
#[must_use]
pub fn label(font: &Font<'_>, caption: &str, height: f32, density: f32) -> Kernel {
    let size = height * density;
    assert!(
        height > 0. && density > 0. && size.is_finite() && size > 0.,
        "invalid text metrics"
    );
    if caption.is_empty() {
        return Kernel::constant(0.);
    }
    let advance: f32 = caption
        .chars()
        .map(|ch| {
            let id = font
                .cmap_lookup(ch)
                .filter(|&id| id != 0)
                .unwrap_or_else(|| panic!("missing menu glyph {ch:?}"));
            font.advance_scaled_by_id(id, size)
                .unwrap_or_else(|| panic!("missing glyph advance for {ch:?}"))
        })
        .sum();
    // Pad the table so a clamped lookup outside the text stays transparent.
    let pad = size.ceil();
    let width = (advance + pad * 2.).ceil() as usize;
    let rows = (size + pad * 2.).ceil() as usize;
    let place = |axis: Kernel, offset: f32| axis.sub(&offset.into());
    let run = fonts::text(font, caption, size)
        .kernel()
        .at(place(Kernel::x(), pad), place(Kernel::y(), pad));
    let table = Lattice::frame(width, rows).bake_pixels(&run);
    let center = |axis: Kernel, span: f32| {
        axis.mul(&density.into())
            .add(&(pad + span * 0.5 - 0.5).into())
    };
    table
        .bilinear()
        .kernel()
        .at(center(Kernel::x(), advance), center(Kernel::y(), size))
}
