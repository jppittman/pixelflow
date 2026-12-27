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
