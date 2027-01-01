//! # Index ranges: a rectangular restriction of a lattice's index
//!
//! An extent is a contramap along an inclusion `ι : L' ↪ L`. That map is
//! partial on the frame, and a partial function in a total language has two
//! encodings:
//!
//! - **Totalize it into the range.** `select(mask, value, 0)` — every point of
//!   `L` is visited and the mask decides whether the answer counts. This is
//!   what [`Kernel::select`](crate::ir::Kernel::select) is for.
//! - **Restrict the index.** Don't ask outside `L'`. In a pull renderer the
//!   lattice does the asking, so the restriction lives on the index side: a
//!   range of indices, never a coordinate. No mask, no guard, no coherence
//!   question — the loop does not go there.
//!
//! [`IndexRange`] is the second encoding: a rectangular sub-lattice
//! `[x0, x0+width) × [y0, y0+rows)`, used to say *which* samples of an
//! ambient lattice a caller means without ever naming a coordinate.
//! [`Lattice::scanline`] compiles and bakes a kernel over exactly one row's
//! range; rectangular restrictions compose via [`IndexRange::intersect`].
//!
//! [`Lattice`]: crate::Lattice
//! [`Lattice::scanline`]: crate::Lattice::scanline

/// A rectangular sub-lattice: the index range `[x0, x0 + width) × [y0, y0 + rows)`.
///
/// Indices, never coordinates. A range says *which samples of the ambient
/// lattice a caller means*, and where those samples are taken is the ambient
/// lattice's business — a call site that wants to move a kernel wants
/// [`Kernel::at`](crate::ir::Kernel::at), and this type has nowhere to put
/// a coordinate.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IndexRange {
    x0: usize,
    y0: usize,
    width: usize,
    rows: usize,
}

impl IndexRange {
    /// The range `[x0, x0 + width) × [y0, y0 + rows)`.
    #[must_use]
    pub fn new(x0: usize, y0: usize, width: usize, rows: usize) -> Self {
        Self {
            x0,
            y0,
            width,
            rows,
        }
    }

    /// First index on X.
    #[must_use]
    pub fn x0(&self) -> usize {
        self.x0
    }

    /// First index on Y.
    #[must_use]
    pub fn y0(&self) -> usize {
        self.y0
    }

    /// Indices along X.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Indices along Y.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Whether the range contains no indices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.rows == 0
    }

    /// The range of indices in both — empty when they share none.
    ///
    /// The domain-side `∩` a restricted collapse needs: a caller asked for a
    /// band, a program answers for a range, and what it is asked is the meet.
    /// Total rather than optional, because an empty range is a perfectly good
    /// answer and a `None` would only be unwrapped back into one.
    #[must_use]
    pub fn intersect(&self, other: &Self) -> Self {
        let x0 = self.x0.max(other.x0);
        let y0 = self.y0.max(other.y0);
        let x1 = (self.x0 + self.width).min(other.x0 + other.width);
        let y1 = (self.y0 + self.rows).min(other.y0 + other.rows);
        Self {
            x0,
            y0,
            width: x1.saturating_sub(x0),
            rows: y1.saturating_sub(y0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `intersect` is the domain-side meet, and it is total: an empty answer
    /// is a perfectly good one. Exercised directly and away from the origin,
    /// because its only production caller always meets an origin-anchored
    /// grid against an origin-anchored band — which is one case out of many.
    #[test]
    fn intersect_is_the_meet_of_two_ranges() {
        let r = |x0, y0, w, h| IndexRange::new(x0, y0, w, h);
        let cases: [(IndexRange, IndexRange, IndexRange); 9] = [
            // Overlapping, neither containing the other.
            (r(2, 3, 6, 5), r(5, 1, 6, 5), r(5, 3, 3, 3)),
            // `other` left of and above `self`, still meeting.
            (r(5, 5, 4, 4), r(3, 3, 4, 4), r(5, 5, 2, 2)),
            // Containment, both ways.
            (r(0, 0, 10, 10), r(3, 4, 2, 2), r(3, 4, 2, 2)),
            (r(3, 4, 2, 2), r(0, 0, 10, 10), r(3, 4, 2, 2)),
            // Disjoint on X only — the saturating path, and a width of 0.
            (r(0, 0, 4, 9), r(6, 2, 4, 9), r(6, 2, 0, 7)),
            // Disjoint on Y only.
            (r(0, 0, 9, 4), r(2, 6, 9, 4), r(2, 6, 7, 0)),
            // Edge-adjacent: `[0, 4)` and `[4, 8)` share no index.
            (r(0, 0, 4, 4), r(4, 0, 4, 4), r(4, 0, 0, 4)),
            // An empty operand meets nothing.
            (r(0, 0, 8, 8), r(3, 3, 0, 5), r(3, 3, 0, 5)),
            // Both empty.
            (r(1, 1, 0, 0), r(2, 2, 0, 0), r(2, 2, 0, 0)),
        ];
        for (a, b, want) in cases {
            let got = a.intersect(&b);
            assert_eq!(got, want, "{a:?} ∩ {b:?}");
            assert_eq!(
                got.is_empty(),
                want.is_empty(),
                "emptiness of {a:?} ∩ {b:?}"
            );
            // The meet is symmetric in what it contains, even where the
            // empty answer's origin differs.
            assert_eq!(
                b.intersect(&a).is_empty(),
                want.is_empty(),
                "{b:?} ∩ {a:?} disagrees on emptiness"
            );
        }
    }
}
