//! # GlyphAtlas: which glyph is in which slot of a tile table
//!
//! The glyph-side half of the cell-grid scene
//! ([`crate::render::cell_grid`]): a [`TileTable`] of glyph coverage, one
//! square tile per glyph. This module owns everything with a `char` in it,
//! which is the slot of each character and the em-box convention. The table
//! only ever sees kernels and floats.
//!
//! ## Tiles fill on demand
//!
//! [`GlyphAtlas::uv`] gives a new character a slot and records its outline
//! there. It builds no kernel and samples nothing. The frame that draws the
//! character computes the tile, on whichever thread draws that band first, so
//! a glyph can be added while other threads draw from the same table.
//!
//! ## Growth
//!
//! A full atlas moves to a table with twice the slot rows. The `epoch` bumps
//! so scene programs compiled against the old extents know to recompile.
//! Frames in flight keep the table they were built with.

use crate::fonts::ttf::Font;
use crate::vector::{Outline, loop_blinn};
use pixelflow_core::TileTable;
use std::collections::HashMap;
use std::sync::Arc;

/// Slots of glyph coverage, assigned to characters on first use.
pub struct GlyphAtlas {
    /// Shared with every frame built against it.
    table: Arc<TileTable>,
    /// Texels per tile edge.
    tile_px: usize,
    /// Texel origin of each character's tile. One the font has no glyph for
    /// is recorded at the blank tile, so it is looked up once.
    ///
    /// An atlas is bound to ONE font: the map is keyed by `char` alone, so
    /// feeding `uv` different fonts would serve stale tiles. Callers that
    /// switch fonts build a new atlas (core-term does, via the same path
    /// that rebuilds on cell-size and density changes).
    slots: HashMap<char, (f32, f32)>,
    /// Point-space glyph square (the cell height, by convention).
    size_pt: f32,
    /// Texels per point the tiles are sampled at.
    density: f32,
    /// Bumped whenever the table's EXTENTS change (growth). A scene
    /// program compiled against this atlas must recompile when it moves.
    epoch: u64,
}

impl GlyphAtlas {
    /// An atlas for glyphs sampled at `size_pt × density` texels, with room
    /// for `capacity` tiles before the first growth. One of them is a
    /// reserved all-zero tile ([`GlyphAtlas::blank_uv`]).
    ///
    /// # Panics
    ///
    /// Panics on a non-positive size or density.
    #[must_use]
    pub fn new(size_pt: f32, density: f32, capacity: usize) -> Self {
        assert!(
            size_pt > 0.0 && size_pt.is_finite(),
            "invalid atlas glyph size: {size_pt}"
        );
        assert!(
            density > 0.0 && density.is_finite(),
            "invalid atlas density: {density}"
        );
        let tile_px = (size_pt * density).round().max(1.0) as usize;
        // Squarish layout: ≈ √capacity slots per row, in whole rows.
        let capacity = capacity.max(2);
        let columns = (capacity as f32).sqrt().ceil() as usize;
        let rows = capacity.div_ceil(columns);
        Self {
            table: Arc::new(TileTable::new(tile_px, [columns, rows])),
            tile_px,
            slots: HashMap::new(),
            size_pt,
            density,
            epoch: 0,
        }
    }

    /// Atlas width in texels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.table.extent()[0]
    }

    /// Atlas height in texels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.table.extent()[1]
    }

    /// Texels per point the tiles are sampled at.
    #[must_use]
    pub fn density(&self) -> f32 {
        self.density
    }

    /// Point-space glyph square the tiles hold.
    #[must_use]
    pub fn size_pt(&self) -> f32 {
        self.size_pt
    }

    /// Content texels per tile edge, the scene metric's `tile_w`/`tile_h`.
    #[must_use]
    pub fn tile_px(&self) -> usize {
        self.tile_px
    }

    /// Bumped whenever the table's extents change; a scene program
    /// compiled against other extents must recompile.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The coverage table for binding into a frame. The frame computes the
    /// tiles it draws, and later glyphs go into the same table until it grows.
    #[must_use]
    pub fn table(&self) -> Arc<TileTable> {
        Arc::clone(&self.table)
    }

    /// Texel origin of the reserved all-zero tile.
    #[must_use]
    pub fn blank_uv(&self) -> (f32, f32) {
        self.table.blank()
    }

    /// Texel origin of `ch`'s tile content. The first use assigns the tile
    /// and records its outline, without sampling it. Returns
    /// [`GlyphAtlas::blank_uv`] for characters the font has no glyph for.
    ///
    /// # Panics
    ///
    /// Panics if the atlas would outgrow [`TileTable::new`]'s limit.
    pub fn uv(&mut self, font: &Font, ch: char) -> (f32, f32) {
        if let Some(&origin) = self.slots.get(&ch) {
            return origin;
        }
        let origin = match self.outline(font, ch) {
            Some(outline) => self.insert(outline),
            None => self.blank_uv(),
        };
        self.slots.insert(ch, origin);
        origin
    }

    /// Assign tiles to a set of characters and compute them on this thread,
    /// for a program that has time before its first frame.
    pub fn warm(&mut self, font: &Font, chars: impl IntoIterator<Item = char>) {
        let origins: Vec<_> = chars.into_iter().map(|ch| self.uv(font, ch)).collect();
        self.table.fill(origins.into_iter());
    }

    fn outline(&self, font: &Font, ch: char) -> Option<Outline> {
        font.outline_scaled_by_id(font.cmap_lookup(ch)?, self.tile_px as f32)
    }

    fn insert(&mut self, outline: Outline) -> (f32, f32) {
        let outline = Arc::new(outline);
        let record = |table: &TileTable| {
            let outline = Arc::clone(&outline);
            table.insert(move || {
                crate::render::at_pixel_centers(&loop_blinn::glyph(&outline).kernel())
            })
        };
        if let Some(origin) = record(&self.table) {
            return origin;
        }
        self.table = Arc::new(self.table.grown());
        self.epoch += 1;
        record(&self.table).expect("a table that grew has a free slot")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Texels of zero coverage around a tile's content.
    const PAD: usize = 1;

    const FONT_BYTES: &[u8] = include_bytes!("../../assets/DejaVuSansMono-Fallback.ttf");

    fn font() -> Font<'static> {
        Font::parse(FONT_BYTES).expect("parse font")
    }

    #[test]
    fn slot_zero_is_blank_and_missing_chars_map_to_it() {
        let font = font();
        let mut atlas = GlyphAtlas::new(16.0, 1.0, 8);
        // A codepoint no monospace font covers.
        let uv = atlas.uv(&font, '\u{ffff}');
        assert_eq!(uv, atlas.blank_uv());
        // The blank tile really is blank (content + apron).
        let (u, v) = atlas.blank_uv();
        let (u, v) = (u as usize, v as usize);
        let buf = atlas.table().samples();
        for row in 0..18 {
            for col in 0..18 {
                let texel = buf[(v - PAD + row) * atlas.width() + (u - PAD + col)];
                assert_eq!(texel, 0.0, "blank tile has ink at ({col},{row})");
            }
        }
    }

    #[test]
    fn baked_glyph_has_ink_and_a_zero_apron() {
        let font = font();
        let mut atlas = GlyphAtlas::new(16.0, 1.0, 8);
        let (u, v) = atlas.uv(&font, 'A');
        let (u, v) = (u as usize, v as usize);
        let buf = atlas.table().samples();
        let tile = 16;
        let ink: f32 = (0..tile)
            .flat_map(|r| (0..tile).map(move |c| (r, c)))
            .map(|(r, c)| buf[(v + r) * atlas.width() + (u + c)])
            .sum();
        assert!(ink > 1.0, "glyph 'A' baked with almost no ink: {ink}");
        // The apron stays zero on all four sides.
        for k in 0..tile + 2 {
            let w = atlas.width();
            assert_eq!(buf[(v - 1) * w + (u - 1 + k)], 0.0, "top apron");
            assert_eq!(buf[(v + tile) * w + (u - 1 + k)], 0.0, "bottom apron");
            assert_eq!(buf[(v - 1 + k) * w + (u - 1)], 0.0, "left apron");
            assert_eq!(buf[(v - 1 + k) * w + (u + tile)], 0.0, "right apron");
        }
    }

    #[test]
    fn uv_is_stable_and_memoized() {
        let font = font();
        let mut atlas = GlyphAtlas::new(16.0, 1.0, 8);
        let first = atlas.uv(&font, 'Q');
        let second = atlas.uv(&font, 'Q');
        assert_eq!(first, second);
    }

    #[test]
    fn growth_preserves_tiles_and_bumps_epoch() {
        let font = font();
        let mut atlas = GlyphAtlas::new(8.0, 1.0, 2);
        let before_epoch = atlas.epoch();
        let a_uv = atlas.uv(&font, 'a');
        // Force growth past the tiny capacity.
        for ch in 'b'..='m' {
            let _ = atlas.uv(&font, ch);
        }
        assert!(atlas.epoch() > before_epoch, "growth must bump the epoch");
        // 'a' keeps its slot and its texels.
        assert_eq!(atlas.uv(&font, 'a'), a_uv);
        let (u, v) = (a_uv.0 as usize, a_uv.1 as usize);
        let buf = atlas.table().samples();
        let ink: f32 = (0..8)
            .flat_map(|r| (0..8).map(move |c| (r, c)))
            .map(|(r, c)| buf[(v + r) * atlas.width() + (u + c)])
            .sum();
        assert!(ink > 0.5, "'a' lost its ink across growth: {ink}");
    }

    #[test]
    fn a_new_glyph_shares_the_table_and_growth_leaves_the_old_one_alone() {
        let font = font();
        let mut atlas = GlyphAtlas::new(8.0, 1.0, 4);
        let _ = atlas.uv(&font, 'x');
        let held = atlas.table();
        let before = held.samples();
        let _ = atlas.uv(&font, 'y');
        assert!(
            Arc::ptr_eq(&held, &atlas.table()),
            "a glyph copied the table"
        );
        for ch in 'a'..='f' {
            let _ = atlas.uv(&font, ch);
        }
        assert!(!Arc::ptr_eq(&held, &atlas.table()), "the atlas never grew");
        assert_eq!(held.extent(), [20, 20]);
        let after = held.samples();
        let (x, blank) = (atlas.uv(&font, 'x'), atlas.blank_uv());
        for (u, v) in [x, blank].map(|(u, v)| (u as usize, v as usize)) {
            for row in v..v + 8 {
                let at = row * 20 + u;
                assert_eq!(after[at..at + 8], before[at..at + 8]);
            }
        }
    }
}
