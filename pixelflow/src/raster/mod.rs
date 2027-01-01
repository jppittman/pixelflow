//! A manifold drawn over a dense plane: all of it, or any band of it.
//!
//! Nothing here starts a thread. [`Bands`] says how a plane divides into pieces that share no
//! word, and whoever wants several threads gives each of them different bands.
use crate::lattice::manifold::Manifold;
use crate::{IndexRange, PlaneRegion};
use core::ops::Range;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod native;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) use native::PRODUCT_RATES;
#[cfg(target_arch = "wasm32")]
mod wasi;
#[cfg(target_arch = "wasm32")]
pub(crate) use wasi::PRODUCT_RATES;

/// A division of a plane's words into bands. No two share a word, and together they cover every
/// sample.
#[derive(Clone, Copy, Debug)]
pub struct Bands {
    len: usize,
    band: usize,
}

impl Bands {
    /// Bands of `rows` whole rows. The last may be shorter.
    #[must_use]
    pub fn of_rows([width, height]: [usize; 2], rows: usize) -> Self {
        Self {
            len: width.checked_mul(height).expect("raster length overflow"),
            band: width
                .checked_mul(rows.min(height))
                .expect("raster band overflow")
                .max(1),
        }
    }

    /// How many there are.
    #[must_use]
    pub fn count(&self) -> usize {
        self.len.div_ceil(self.band)
    }

    /// The words of one band, or `None` past the last.
    #[must_use]
    pub fn words(&self, index: usize) -> Option<Range<usize>> {
        let start = index.checked_mul(self.band)?;
        (start < self.len).then(|| start..start.saturating_add(self.band).min(self.len))
    }
}

/// A destination word determines the sample convention and store ABI.
pub(crate) trait Sample: Send + Sized {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self]);
}

impl Sample for f32 {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self]) {
        // SAFETY: restore the caller's mode afterwards. Both
        // destinations run under the same denormal mode, so one manifold
        // renders to the same values whichever word it lands in.
        let _guard = unsafe { crate::FastMathGuard::new() };
        program.collapse_rows(PlaneRegion::new(range.width(), range.rows()), out);
    }
}

impl Sample for u32 {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self]) {
        // SAFETY: restore the caller's mode afterwards.
        let _guard = unsafe { crate::FastMathGuard::new() };
        program.collapse_int_rows(PlaneRegion::new(range.width(), range.rows()), out);
    }
}

/// A program and the dense plane it is drawn over.
pub struct Raster<'a> {
    program: &'a Manifold,
    extent: [usize; 2],
    origin: [usize; 2],
    origin_uniforms: [Option<crate::Uniform>; 2],
}

impl<'a> Raster<'a> {
    /// `program` sampled over the whole of `extent`, from the origin.
    #[must_use]
    pub fn new(program: &'a Manifold, extent: [usize; 2]) -> Self {
        Self {
            program,
            extent,
            origin: [0, 0],
            origin_uniforms: [None, None],
        }
    }

    /// Supply the explicit coordinate-offset uniforms `program` reads when
    /// drawn in bands or spans starting past `(0, 0)`.
    #[must_use]
    pub fn with_origin(mut self, ox: Option<crate::Uniform>, oy: Option<crate::Uniform>) -> Self {
        self.origin_uniforms = [ox, oy];
        self
    }

    /// The bands this program is drawn in. The tables they share are full when
    /// this returns, so no band waits for another.
    #[must_use]
    pub fn bands(&self) -> Bands {
        self.program.tabulate_pixels();
        let [width, height] = self.extent;
        let band_rows = Manifold::DEFAULT_BAND_ROWS as usize;
        let wide = width >= 16 * Manifold::SPAN_WORDS && height <= band_rows;
        let rows = Bands::of_rows(self.extent, band_rows);
        match height {
            1 => Bands {
                len: width,
                band: Manifold::SPAN_WORDS,
            },
            _ if wide => Bands {
                band: Manifold::SPAN_WORDS,
                ..rows
            },
            _ => rows,
        }
    }

    /// Draw packed pixels into `out`, which begins at word `start` of the plane.
    pub fn pixels(&self, start: usize, out: &mut [u32]) {
        self.fill(start, out);
    }

    fn fill<T: Sample>(&self, mut start: usize, mut out: &mut [T]) {
        let width = self.extent[0];
        while !out.is_empty() {
            let x = start % width;
            let y = start / width;
            let complete = if x == 0 { out.len() / width } else { 0 };
            let count = if complete > 0 {
                complete * width
            } else {
                out.len().min(width - x)
            };
            let count = if complete <= 1 {
                self.program.row_prefix(count)
            } else {
                count
            };
            let (region, rest) = out.split_at_mut(count);
            let gx = self.origin[0].checked_add(x).expect("raster X overflow");
            let gy = self.origin[1].checked_add(y).expect("raster Y overflow");
            let range = IndexRange::new(gx, gy, count.min(width - x), complete.max(1));
            if self.origin_uniforms.iter().any(Option::is_some) {
                let mut block = self.program.block();
                if let Some(ox) = self.origin_uniforms[0] {
                    block.set(ox, gx as f32).ok();
                }
                if let Some(oy) = self.origin_uniforms[1] {
                    block.set(oy, gy as f32).ok();
                }
                let bound = self.program.with_uniforms(&block);
                T::write(&bound, range, region);
            } else {
                T::write(self.program, range, region);
            }
            start += count;
            out = rest;
        }
    }
}

impl<'a> Raster<'a> {
    /// `program` sampled over `extent`, starting at `origin`.
    pub(crate) fn at(program: &'a Manifold, extent: [usize; 2], origin: [usize; 2]) -> Self {
        Self {
            origin,
            ..Self::new(program, extent)
        }
    }

    pub(crate) fn fill_all<T: Sample>(&self, out: &mut [T]) {
        self.fill(0, out);
    }
}

#[cfg(test)]
mod tests;
