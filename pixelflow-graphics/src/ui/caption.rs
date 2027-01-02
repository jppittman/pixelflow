//! Font-backed captions are baked on the host during scene construction.
use crate::fonts::{Font, Outline, loop_blinn};
use pixelflow_core::{Kernel, Lattice};

/// A caption whose first matching letter is its keyboard shortcut.
/// The original spelling is preserved, including in mixed case.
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

    /// Centered coverage with the shortcut set in the bold face. See [label] for metrics.
    #[must_use]
    pub fn label(self, faces: Faces<'_>, height: f32, density: f32) -> Kernel {
        let face = |index| match index == self.index {
            true => faces.bold,
            false => faces.regular,
        };
        let run = self.text.chars().enumerate();
        bake(run.map(|(index, ch)| (face(index), ch)), height, density)
    }
}

/// The two weights of one family that a [`Mnemonic`] is set in.
/// Each letter keeps the outline and the advance of its own face.
#[derive(Clone, Copy)]
pub struct Faces<'a> {
    pub regular: &'a Font<'a>,
    pub bold: &'a Font<'a>,
}

/// Tabulate one centered text run at the requested texels per logical unit.
/// Reuse the resulting coverage like any other kernel.
///
/// # Panics
/// Requires a supported glyph and advance for each character and positive
/// finite metrics. Empty labels have zero coverage.
#[must_use]
pub fn label(font: &Font<'_>, caption: &str, height: f32, density: f32) -> Kernel {
    bake(caption.chars().map(|ch| (font, ch)), height, density)
}

/// Each character of `run` in its own face, as one glyph.
fn bake<'a>(run: impl Iterator<Item = (&'a Font<'a>, char)>, height: f32, density: f32) -> Kernel {
    let size = height * density;
    assert!(
        height > 0. && density > 0. && size.is_finite() && size > 0.,
        "invalid text metrics"
    );
    // Pad the table so a clamped lookup outside the text stays transparent.
    let pad = size.ceil();
    let mut advance = 0.;
    let letters: Vec<Outline> = run
        .map(|(font, ch)| {
            let id = font
                .cmap_lookup(ch)
                .filter(|&id| id != 0)
                .unwrap_or_else(|| panic!("missing menu glyph {ch:?}"));
            let pen = advance;
            advance += font
                .advance_scaled_by_id(id, size)
                .unwrap_or_else(|| panic!("missing glyph advance for {ch:?}"));
            font.outline_scaled_by_id(id, size)
                .map(|outline| outline.translated([pad + pen, pad]))
                .unwrap_or_default()
        })
        .collect();
    if letters.is_empty() {
        return Kernel::constant(0.);
    }
    let width = (advance + pad * 2.).ceil() as usize;
    let rows = (size + pad * 2.).ceil() as usize;
    let table = Lattice::frame(width, rows).bake(&crate::render::at_pixel_centers(
        &loop_blinn::run(&letters).kernel(),
    ));
    let center = |axis: Kernel, span: f32| {
        axis.mul(&density.into())
            .add(&(pad + span * 0.5 - 0.5).into())
    };
    table
        .bilinear()
        .kernel()
        .at(center(Kernel::x(), advance), center(Kernel::y(), size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shortcut_is_found_by_character_and_not_by_byte() {
        let m = Mnemonic::new("Émber mine", 'M');
        assert_eq!((m.index(), m.key(), m.text()), (1, 'M', "Émber mine"));
    }

    #[test]
    fn the_shortcut_is_set_in_the_bold_face_and_the_rest_in_the_regular_one() {
        const REGULAR: &[u8] = include_bytes!("../../assets/DejaVuSansMono-Fallback.ttf");
        const BOLD: &[u8] = include_bytes!("../../tests/fixtures/DejaVuSansMono-Bold-Map.ttf");
        const WIDTH: usize = 81;
        let [regular, bold] = [REGULAR, BOLD].map(|bytes| Font::parse(bytes).unwrap());
        let image = |run: Kernel| {
            let placed = crate::coord::Map::translate(40., 16.).apply(&run);
            Lattice::frame(WIDTH, 33).bake(&crate::render::at_pixel_centers(&placed))
        };
        let [light, heavy] = [&regular, &bold].map(|font| image(label(font, "Map", 20., 1.)));
        let ink = |of: &[f32]| of.iter().sum::<f32>();
        assert!(ink(heavy.buffer()) > ink(light.buffer()) * 1.1);
        let faces = Faces {
            regular: &regular,
            bold: &bold,
        };
        let mixed = image(Mnemonic::new("Map", 'a').label(faces, 20., 1.));
        // Both faces are monospaced alike, so every cell can be compared.
        let cell = regular.advance_scaled('a', 20.).unwrap();
        for (i, &got) in mixed.buffer().iter().enumerate() {
            let from_center = (i % WIDTH) as f32 + 0.5 - 40.;
            // A texel on a seam holds a little of both letters.
            if (from_center.abs() - cell / 2.).abs() < 1. {
                continue;
            }
            let want = match from_center.abs() < cell / 2. {
                true => heavy.buffer()[i],
                false => light.buffer()[i],
            };
            assert!((got - want).abs() < 0.001, "texel {i}: {got} for {want}");
        }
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
