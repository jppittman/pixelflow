//! A manifold drawn over a pitched plane: all of it, or any band of it.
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

/// Where a plane's samples lie in memory.
#[derive(Clone, Copy, Debug)]
pub struct PitchedPlane {
    /// Samples in a row.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// Words from the start of one row to the next. The ones past `width` are padding.
    pub pitch: usize,
}

/// A division of a plane's words into bands. No two share a word, and together they cover every
/// sample.
#[derive(Clone, Copy, Debug)]
pub struct Bands {
    len: usize,
    band: usize,
}

impl Bands {
    /// Bands of `rows` whole rows, their padding included. The last may be shorter.
    #[must_use]
    pub fn of_rows(plane: PitchedPlane, rows: usize) -> Self {
        Self {
            len: plane
                .pitch
                .checked_mul(plane.height)
                .expect("raster length overflow"),
            band: plane
                .pitch
                .checked_mul(rows.min(plane.height))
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
trait Sample: Send + Sized {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self], pitch: usize);
}

impl Sample for f32 {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self], pitch: usize) {
        // SAFETY: restore the caller's mode afterwards. Both
        // destinations run under the same denormal mode, so one manifold
        // renders to the same values whichever word it lands in.
        let _guard = unsafe { crate::FastMathGuard::new() };
        program.collapse_rows(range.into(), out, pitch);
    }
}

impl Sample for u32 {
    fn write(program: &Manifold, range: IndexRange, out: &mut [Self], pitch: usize) {
        // SAFETY: restore the caller's mode afterwards.
        let _guard = unsafe { crate::FastMathGuard::new() };
        program.collapse_int_rows(
            PlaneRegion::pixels(range.x0(), range.y0(), range.width(), range.rows()),
            out,
            pitch,
        );
    }
}

/// A program and the plane it is drawn over.
pub struct Raster<'a> {
    program: &'a Manifold,
    plane: PitchedPlane,
    origin: [usize; 2],
    period: Option<usize>,
}

impl<'a> Raster<'a> {
    /// `program` sampled over the whole of `plane`, from the origin.
    #[must_use]
    pub fn new(program: &'a Manifold, plane: PitchedPlane) -> Self {
        assert!(plane.pitch >= plane.width, "invalid pitched raster");
        Self {
            program,
            plane,
            origin: [0, 0],
            period: None,
        }
    }

    /// The bands this program is drawn in.
    #[must_use]
    pub fn bands(&self) -> Bands {
        let PitchedPlane {
            width,
            height,
            pitch,
        } = self.plane;
        let band_rows = self.program.preferred_band_rows();
        // A shallow dense plane can have fewer bands than there are threads.
        // Pitched planes keep whole rows so no band starts in padding.
        let wide = width == pitch && width >= 16 * Manifold::SPAN_WORDS && height <= band_rows;
        let rows = Bands::of_rows(self.plane, band_rows);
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

    /// Draw packed pixels into `out`, which begins at word `start` of the plane. Padding is
    /// never written.
    pub fn pixels(&self, start: usize, out: &mut [u32]) {
        self.fill(start, out);
    }

    /// Rows of `range`, back to back.
    fn dense(program: &'a Manifold, range: IndexRange) -> Self {
        let plane = PitchedPlane {
            width: range.width(),
            height: range.rows(),
            pitch: range.width(),
        };
        Self {
            origin: [range.x0(), range.y0()],
            ..Self::new(program, plane)
        }
    }

    fn fill<T: Sample>(&self, mut start: usize, mut out: &mut [T]) {
        while !out.is_empty() {
            let x = start % self.plane.pitch;
            let y = start / self.plane.pitch;
            // Periodic demands may span the end of the plane. Keep their
            // claims within a single row for resident row specializations.
            let complete = if self.period.is_none() && x == 0 {
                out.len() / self.plane.pitch
            } else {
                0
            };
            let count = if complete > 0 {
                complete * self.plane.pitch
            } else {
                out.len().min(self.plane.pitch - x)
            };
            let count = if complete <= 1 && self.plane.pitch == self.plane.width {
                self.program.row_prefix(count)
            } else {
                count
            };
            let (region, rest) = out.split_at_mut(count);
            T::write(
                self.program,
                IndexRange::new(
                    self.origin[0].checked_add(x).expect("raster X overflow"),
                    self.origin[1].checked_add(y).expect("raster Y overflow"),
                    count.min(self.plane.width - x),
                    complete.max(1),
                ),
                region,
                self.plane.pitch,
            );
            // A periodic claim ends no later than its row. Reduce at the
            // seam before the next claim, even when the period is usize::MAX.
            start += count;
            if self.period == Some(start) {
                start = 0;
            }
            out = rest;
        }
    }
}

pub(crate) fn periodic(program: &Manifold, range: IndexRange, offset: u64, out: &mut [f32]) {
    let raster = Raster::dense(program, range);
    let len = raster.plane.width.checked_mul(raster.plane.height);
    let len = len.expect("periodic raster overflow");
    assert!(len > 0, "empty periodic raster");
    Raster {
        period: Some(len),
        ..raster
    }
    .fill((offset % len as u64) as usize, out);
}

pub(crate) fn rasterize(program: &Manifold, range: IndexRange, out: &mut [f32]) {
    Raster::dense(program, range).fill(0, out);
}

#[cfg(test)]
mod tests;
