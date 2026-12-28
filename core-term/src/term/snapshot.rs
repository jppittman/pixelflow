// src/term/snapshot.rs

//! Defines data structures representing snapshots of terminal state for rendering,
//! including individual glyphs, lines, cursor, and selection state.

use crate::glyph::{Attributes, Glyph};
use std::ops::Index;
use std::sync::Arc;

/// Represents the visual shape of the cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorShape {
    Block,
    Underline,
    Bar,
}

/// Represents a 2D point in the terminal grid, typically (column, row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Point {
    /// The column (x-coordinate), 0-based.
    pub x: usize,
    /// The row (y-coordinate), 0-based.
    pub y: usize,
}

/// Represents the start and end points of a selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SelectionRange {
    pub start: Point,
    pub end: Point,
}

/// Represents the mode of text selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SelectionMode {
    #[default]
    Cell, // Standard character-by-character selection
    Block, // Rectangular block selection
}

/// Represents the dirty state of a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineState {
    Clean,
    Dirty,
}

impl From<bool> for LineState {
    fn from(is_dirty: bool) -> Self {
        if is_dirty {
            LineState::Dirty
        } else {
            LineState::Clean
        }
    }
}

/// A snapshot of a single line in the terminal grid.
///
/// Uses `Arc<Vec<Glyph>>` for Copy-on-Write semantics - cloning a line just
/// bumps the reference count. Screen uses `Arc::make_mut` for mutations.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotLine {
    pub is_dirty: bool,
    pub cells: Arc<Vec<Glyph>>,
}

impl Index<usize> for SnapshotLine {
    type Output = Glyph;

    fn index(&self, column_index: usize) -> &Self::Output {
        &self.cells[column_index]
    }
}

impl SnapshotLine {
    /// Creates a new SnapshotLine from an existing Arc (cheap clone).
    #[must_use]
    pub fn from_arc(cells: Arc<Vec<Glyph>>, state: LineState) -> Self {
        Self {
            is_dirty: state == LineState::Dirty,
            cells,
        }
    }
}

/// Information needed by the Renderer to draw the cursor.
#[derive(Debug, Clone, PartialEq)]
pub struct CursorRenderState {
    pub x: usize, // Physical x of the cell the cursor is on/starts at
    pub y: usize, // Physical y
    pub shape: CursorShape,
    pub cell_char_underneath: char, // Character in the cell (could be space)
    pub cell_attributes_underneath: Attributes, // Attributes of the cell
}

/// Represents the state of a text selection in the terminal.
/// This includes the range of the selection, the selection mode (e.g., cell-wise),
/// and whether the selection is currently active (e.g., being dragged).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Selection {
    pub range: Option<SelectionRange>, // Make it optional
    pub mode: SelectionMode,
    pub is_active: bool, // True if selection process is ongoing (e.g., mouse button held down)
}

/// A complete snapshot of the terminal's visible state at a moment in time.
/// This structure is provided by the `TerminalEmulator` to the `Renderer`.
#[derive(Debug, Clone, PartialEq)]
pub struct TerminalSnapshot {
    pub dimensions: (usize, usize), // cols, rows
    pub lines: Vec<SnapshotLine>,
    pub cursor_state: Option<CursorRenderState>,
    pub selection: Selection, // Current selection state.
    /// Cell dimensions in pixels (used by renderer/rasterizer)
    pub cell_width_px: usize,
    pub cell_height_px: usize,
}

impl TerminalSnapshot {
    /// Gets the glyph at the given `Point` (column, row) if it exists within the snapshot dimensions.
    ///
    /// Returns `None` if the coordinates are out of bounds.
    #[must_use]
    pub fn get_glyph(&self, p: Point) -> Option<Glyph> {
        let (term_width, term_height) = self.dimensions;
        if p.x >= term_width || p.y >= term_height {
            return None;
        }
        self.lines.get(p.y)?.cells.get(p.x).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glyph::ContentCell;

    fn cell(c: char) -> Glyph {
        Glyph::Single(ContentCell {
            c,
            ..ContentCell::default_space()
        })
    }

    fn sample_snapshot() -> TerminalSnapshot {
        // 3 columns x 2 rows (non-square so swapping x/y is caught).
        let row0 = SnapshotLine::from_arc(
            Arc::new(vec![cell('a'), cell('b'), cell('c')]),
            LineState::Clean,
        );
        let row1 = SnapshotLine::from_arc(
            Arc::new(vec![cell('d'), cell('e'), cell('f')]),
            LineState::Dirty,
        );
        TerminalSnapshot {
            dimensions: (3, 2),
            lines: vec![row0, row1],
            cursor_state: None,
            selection: Selection::default(),
            cell_width_px: 10,
            cell_height_px: 20,
        }
    }

    #[test]
    fn it_should_return_glyphs_in_row_then_column_order_within_bounds() {
        let snapshot = sample_snapshot();

        assert_eq!(snapshot.get_glyph(Point { x: 0, y: 0 }), Some(cell('a')));
        assert_eq!(snapshot.get_glyph(Point { x: 2, y: 0 }), Some(cell('c')));
        assert_eq!(snapshot.get_glyph(Point { x: 0, y: 1 }), Some(cell('d')));
        assert_eq!(snapshot.get_glyph(Point { x: 2, y: 1 }), Some(cell('f')));
    }

    #[test]
    fn it_should_return_none_at_and_past_the_right_and_bottom_edges() {
        let snapshot = sample_snapshot();

        // First column past the right edge (x == cols) on both top and bottom rows.
        assert_eq!(snapshot.get_glyph(Point { x: 3, y: 0 }), None);
        assert_eq!(snapshot.get_glyph(Point { x: 3, y: 1 }), None);

        // First row past the bottom edge (y == rows) on both left and right columns.
        assert_eq!(snapshot.get_glyph(Point { x: 0, y: 2 }), None);
        assert_eq!(snapshot.get_glyph(Point { x: 2, y: 2 }), None);

        // Past both right and bottom edges.
        assert_eq!(snapshot.get_glyph(Point { x: 3, y: 2 }), None);
    }

    #[test]
    fn it_should_respect_logical_dimensions_when_backing_lines_are_larger() {
        let mut snapshot = sample_snapshot();
        snapshot.dimensions = (2, 1);

        assert_eq!(snapshot.get_glyph(Point { x: 1, y: 0 }), Some(cell('b')));
        assert_eq!(snapshot.get_glyph(Point { x: 2, y: 0 }), None);
        assert_eq!(snapshot.get_glyph(Point { x: 0, y: 1 }), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glyph::ContentCell;

    fn cell(c: char) -> Glyph {
        Glyph::Single(ContentCell {
            c,
            ..ContentCell::default_space()
        })
    }

    fn sample_snapshot() -> TerminalSnapshot {
        // 3 columns x 2 rows (non-square so swapping x/y is caught).
        let row0 = SnapshotLine::from_arc(
            Arc::new(vec![cell('a'), cell('b'), cell('c')]),
            LineState::Clean,
        );
        let row1 = SnapshotLine::from_arc(
            Arc::new(vec![cell('d'), cell('e'), cell('f')]),
            LineState::Dirty,
        );
        TerminalSnapshot {
            dimensions: (3, 2),
            lines: vec![row0, row1],
            cursor_state: None,
            selection: Selection::default(),
            cell_width_px: 10,
            cell_height_px: 20,
        }
    }

    #[test]
    fn it_should_return_glyphs_in_row_then_column_order_within_bounds() {
        let snapshot = sample_snapshot();

        assert_eq!(snapshot.get_glyph(Point { x: 0, y: 0 }), Some(cell('a')));
        assert_eq!(snapshot.get_glyph(Point { x: 2, y: 0 }), Some(cell('c')));
        assert_eq!(snapshot.get_glyph(Point { x: 0, y: 1 }), Some(cell('d')));
        assert_eq!(snapshot.get_glyph(Point { x: 2, y: 1 }), Some(cell('f')));
    }

    #[test]
    fn it_should_return_none_at_and_past_the_right_and_bottom_edges() {
        let snapshot = sample_snapshot();

        // First column past the right edge (x == cols) on both top and bottom rows.
        assert_eq!(snapshot.get_glyph(Point { x: 3, y: 0 }), None);
        assert_eq!(snapshot.get_glyph(Point { x: 3, y: 1 }), None);

        // First row past the bottom edge (y == rows) on both left and right columns.
        assert_eq!(snapshot.get_glyph(Point { x: 0, y: 2 }), None);
        assert_eq!(snapshot.get_glyph(Point { x: 2, y: 2 }), None);

        // Past both right and bottom edges.
        assert_eq!(snapshot.get_glyph(Point { x: 3, y: 2 }), None);
    }

    #[test]
    fn it_should_respect_logical_dimensions_when_backing_lines_are_larger() {
        let mut snapshot = sample_snapshot();
        snapshot.dimensions = (2, 1);

        assert_eq!(snapshot.get_glyph(Point { x: 1, y: 0 }), Some(cell('b')));
        assert_eq!(snapshot.get_glyph(Point { x: 2, y: 0 }), None);
        assert_eq!(snapshot.get_glyph(Point { x: 0, y: 1 }), None);
    }
}
