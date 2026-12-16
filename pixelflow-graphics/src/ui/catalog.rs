//! A finite, ordered set of alternatives with one item under inspection.
//! Browsing changes a cursor. Only the application can act on the item.
//! Each visible entry is a local material for [column](super::column).
use super::{Id, Surface};
use crate::colors::Rgba;

/// The inverse of the discrete choices on one presentation. Bind in the
/// same order while a presentation is live. Recompile its pointer projection
/// if that order or the spatial masks change. Sliders retain their value field
/// and use the ordinary [Surface] API.
#[derive(Clone, Debug)]
pub struct Choices<A>(Vec<A>);

impl<A> Default for Choices<A> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<A> Choices<A> {
    /// Associate a value with a local button. Place and mask the returned
    /// field as usual. No action executes while describing a picture.
    pub fn choice(&mut self, action: A, color: Rgba) -> Surface {
        let index = u16::try_from(self.0.len() + 1).expect("too many menu choices");
        self.0.push(action);
        Surface::choice(Id::new(index), color)
    }

    /// Decode an ID from the corresponding surface. A foreign index is an error.
    #[must_use]
    pub fn get(&self, id: Id) -> &A {
        &self.0[usize::from(id.0.get() - 1)]
    }
}

/// A movement through the whole catalog. Item movements wrap at the ends.
/// A page movement preserves the slot where the destination has one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Browse {
    /// One item earlier.
    Previous,
    /// One item later.
    Next,
    /// Jump to the first item.
    First,
    /// Jump to the final item.
    Last,
    /// One page earlier, stopping at the beginning.
    PageUp,
    /// One page later, stopping at the end.
    PageDown,
}

/// One visible entry. Slot numbers start at zero on each page.
#[derive(Clone, Copy, Debug)]
pub struct Listing<'a, T> {
    /// The application value.
    pub item: &'a T,
    /// Absolute index, suitable for persisting the cursor.
    pub index: usize,
    /// Index within the current page.
    pub slot: usize,
    /// This item supplies the detail pane.
    pub selected: bool,
}

/// A borrowed catalog. Empty stock has no focused item and no visible rows.
pub struct Catalog<'a, T> {
    items: &'a [T],
    cursor: usize,
    capacity: usize,
}

impl<'a, T> Catalog<'a, T> {
    /// Present up to `capacity` rows. A stale cursor or a zero page size
    /// is a programming error. Use cursor zero for an empty slice.
    #[must_use]
    pub fn new(items: &'a [T], cursor: usize, capacity: usize) -> Self {
        assert!(capacity > 0, "empty catalog page");
        assert!(cursor < items.len().max(1), "invalid catalog cursor");
        Self {
            items,
            cursor,
            capacity,
        }
    }

    /// The inspected item. This is independent of ownership or affordability.
    #[must_use]
    pub fn current(&self) -> Option<&'a T> {
        self.items.get(self.cursor)
    }

    /// The cursor after one movement. Empty lists stay at zero.
    #[must_use]
    pub fn browse(&self, movement: Browse) -> usize {
        let last = self.items.len().saturating_sub(1);
        let i = self.cursor;
        match movement {
            Browse::Previous => i.checked_sub(1).unwrap_or(last),
            Browse::Next => {
                if i == last {
                    0
                } else {
                    i + 1
                }
            }
            Browse::First => 0,
            Browse::Last => last,
            Browse::PageUp => i.saturating_sub(self.capacity),
            Browse::PageDown => i.saturating_add(self.capacity).min(last),
        }
    }

    /// Each visible item in display order. The same enumeration supplies
    /// shortcut slots and the material for each cell.
    pub fn visible(&self) -> impl ExactSizeIterator<Item = Listing<'a, T>> + '_ {
        let start = self.cursor / self.capacity * self.capacity;
        self.items[start..]
            .iter()
            .take(self.capacity)
            .enumerate()
            .map(move |(slot, item)| {
                let index = start + slot;
                Listing {
                    item,
                    index,
                    slot,
                    selected: index == self.cursor,
                }
            })
    }
}
