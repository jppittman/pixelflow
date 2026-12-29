//! Font-backed captions are baked on the host during scene construction.
use crate::fonts::{self, Font};
use pixelflow_core::{Kernel, Lattice};

/// A caption whose first matching letter is its keyboard shortcut.
/// The original spelling and advances are preserved, including in mixed case.
/// Bind the same key with `surface.shortcut(caption.key())`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Mnemonic<'a> {
    text: &'a str,
    key: char,
    index: usize,
}

impl<'a> Mnemonic<'a> {
    /// Match a single letter or digit, ignoring ASCII case.
    ///
    /// # Panics
    /// A missing or non-alphanumeric shortcut cannot be shown in the caption.
    #[must_use]
    pub fn new(text: &'a str, key: char) -> Self {
        assert!(key.is_alphanumeric(), "invalid shortcut {key:?}");
        let index = text
            .chars()
            .position(|c| c.eq_ignore_ascii_case(&key))
            .unwrap_or_else(|| panic!("shortcut {key:?} missing from {text:?}"));
        Self { text, key, index }
    }

    /// Original caption, without any added markup.
    #[must_use]
    pub fn text(self) -> &'a str {
        self.text
    }

    /// The key to use for input, in the case supplied by the caller.
    #[must_use]
    pub fn key(self) -> char {
        self.key
    }

    /// Zero-based character index for a glyph cache or custom text layout.
    #[must_use]
    pub fn index(self) -> usize {
        self.index
    }

    /// Centered coverage with the shortcut drawn in bold. See [label] for metrics.
    #[must_use]
    pub fn label(self, font: &Font<'_>, height: f32, density: f32) -> Kernel {
        Run {
            text: self.text,
            bold: Some(self.index),
        }
        .bake(font, height, density)
    }
}

/// Give a glyph additional horizontal stroke weight before baking its coverage.
/// Its origin and typographic advance stay fixed. Supply the same size as for
/// [fonts::text], in texels. Panics for invalid metrics.
#[must_use]
pub fn embolden(ink: &Kernel, size: f32) -> Kernel {
    use crate::coord::Map;
    assert!(size.is_finite() && size > 0., "invalid glyph size");
    const STROKE_OFFSET_EM: f32 = 0.045;
    let offset = size * STROKE_OFFSET_EM;
    let side = |dx: f32| Map::translate(dx, 0.).apply(ink);
    ink.max(&side(-offset)).max(&side(offset))
}

/// Tabulate one centered text run at the requested texels per logical unit.
/// Reuse the resulting coverage like any other kernel.
///
/// # Panics
/// Requires a supported glyph and advance for each character and positive
/// finite metrics. Empty labels have zero coverage.
#[must_use]
pub fn label(font: &Font<'_>, caption: &str, height: f32, density: f32) -> Kernel {
    Run {
        text: caption,
        bold: None,
    }
    .bake(font, height, density)
}

struct Run<'a> {
    text: &'a str,
    bold: Option<usize>,
}

impl Run<'_> {
    fn bake(self, font: &Font<'_>, height: f32, density: f32) -> Kernel {
        let Self {
            text: caption,
            bold,
        } = self;
        let size = height * density;
        assert!(
            height > 0. && density > 0. && size.is_finite() && size > 0.,
            "invalid text metrics"
        );
        if caption.is_empty() {
            return Kernel::constant(0.);
        }
        let mut advance = 0.;
        let mut accent = None;
        for (index, ch) in caption.chars().enumerate() {
            let id = font
                .cmap_lookup(ch)
                .filter(|&id| id != 0)
                .unwrap_or_else(|| panic!("missing menu glyph {ch:?}"));
            if Some(index) == bold {
                let glyph = fonts::text(font, &ch.to_string(), size);
                accent = Some((advance, embolden(&glyph.kernel(), size)));
            }
            advance += font
                .advance_scaled_by_id(id, size)
                .unwrap_or_else(|| panic!("missing glyph advance for {ch:?}"));
        }
        // Pad the table so a clamped lookup outside the text stays transparent.
        let pad = size.ceil();
        let width = (advance + pad * 2.).ceil() as usize;
        let rows = (size + pad * 2.).ceil() as usize;
        let place = |axis: Kernel, offset: f32| axis.sub(&offset.into());
        let run = fonts::text(font, caption, size)
            .kernel()
            .at(place(Kernel::x(), pad), place(Kernel::y(), pad));
        let run = match accent {
            Some((pen, glyph)) => {
                run.max(&crate::coord::Map::translate(pad + pen, pad).apply(&glyph))
            }
            None => run,
        };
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcut_is_a_character_with_its_original_advance() {
        let m = Mnemonic::new("Émber mine", 'M');
        assert_eq!((m.index(), m.key(), m.text()), (1, 'M', "Émber mine"));
        let font = Font::parse(include_bytes!("../../assets/DejaVuSansMono-Fallback.ttf")).unwrap();
        let button = Mnemonic::new("Map", 'm');
        let image = |run: Kernel| {
            let placed = crate::coord::Map::translate(40., 16.).apply(&run);
            Lattice::frame(81, 33).bake_pixels(&placed)
        };
        let plain = image(label(&font, button.text(), 20., 1.));
        let bold = image(button.label(&font, 20., 1.));
        let mut stronger = false;
        for (i, (&a, &b)) in plain.buffer().iter().zip(bold.buffer()).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            if i % 81 >= 38 {
                assert!((a - b).abs() < 0.001, "regular glyph moved");
            }
            stronger |= i % 81 < 38 && b > a + 0.1;
        }
        assert!(stronger, "no extra weight on the shortcut");
    }

    #[test]
    #[should_panic(expected = "invalid shortcut")]
    fn reject_a_space_as_a_shortcut() {
        let _caption = Mnemonic::new("Open map", ' ');
    }

    #[test]
    #[should_panic(expected = "missing from")]
    fn reject_an_invisible_shortcut() {
        let _caption = Mnemonic::new("Map", 'x');
    }
}
