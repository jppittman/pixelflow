//! Prices for complete traversals of the same pixel domain.

crate::search::decision::features! {
    /// Cost in the backend's units for the requested traversal.
    backend,
    /// Number of times the inner rectangle covers the full domain.
    invocations,
    /// Number of tile indices supplied across those invocations.
    indices,
    /// Constant feature for one traversal.
    frames,
}

/// The full frame competes with all supported, proved tilings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// The original row traversal wins ties.
    pub frame: Weights,
    /// One candidate for each factored rectangle.
    pub tile: Weights,
}

impl Matrix {
    /// Export names and coefficient rows in comparison order.
    #[must_use]
    pub fn rows(self) -> [(&'static str, Weights); 2] {
        [("frame", self.frame), ("tile", self.tile)]
    }
}

impl Default for Matrix {
    fn default() -> Self {
        let base = Weights {
            backend: 1,
            ..Weights::ZERO
        };
        Self {
            frame: base,
            tile: base,
        }
    }
}
