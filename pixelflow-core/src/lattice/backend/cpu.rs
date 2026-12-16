use super::{Kernel, LatticeBackend};
use crate::{Cpu, DiscreteManifold, IndexRange, Lattice, Manifold, PlaneRegion, lattice::manifold};
use alloc::{vec, vec::Vec};
impl LatticeBackend for Cpu {
    type Baked = DiscreteManifold;

    fn bake(&self, kernel: &Kernel, extent: [u32; 2]) -> Self::Baked {
        Lattice::new(extent).bake_cpu(kernel)
    }

    type Real = Manifold;
    type Pixels = Manifold;

    fn compile(&self, kernel: &Kernel, extent: [u32; 2]) -> Manifold {
        Manifold::compile(kernel, extent)
    }

    fn compile_pixels(&self, kernel: &Kernel, extent: [u32; 2]) -> Manifold {
        Manifold::compile_pixels(kernel, extent)
    }
}

impl Lattice {
    /// Collapse one row of `kernel`: X loops across `width`, Y is fixed at
    /// row `y0` — the row-range special case of an
    /// [`IndexRange`], compiled at exactly that range's
    /// own extent (`[width, 1]`) rather than a taller frame's, since nothing
    /// above `y0` is ever asked about.
    ///
    /// Not a `Lattice` constructor: a fixed row is a coordinate, and a
    /// coordinate has nowhere to live on a domain that is only an index. A
    /// caller that wants an arbitrary (possibly fractional) fixed Y wants a
    /// contramap instead — `kernel.at(&Kernel::x(), &Kernel::constant(y))`
    /// baked with [`Lattice::frame`], the same move `eval_at` makes for a
    /// point.
    ///
    /// # Panics
    ///
    /// Whatever [`IndexRange::bake`](crate::IndexRange::bake) panics for.
    #[must_use]
    pub fn scanline(kernel: &pixelflow_ir::Kernel, width: usize, y0: usize) -> DiscreteManifold {
        if width == 0 {
            return DiscreteManifold::new(Vec::new(), 0, 1);
        }
        IndexRange::new(0, y0, width, 1).bake(kernel)
    }

    /// Evaluate `kernel` at one coordinate: the degenerate case with both
    /// axes fixed. Not a domain with a one-point extent and a weird origin —
    /// a different operation, answering a single value rather than
    /// tabulating a buffer, compiled once at `[1, 1]` and shared by the
    /// global compile cache across every coordinate this kernel is evaluated
    /// at (the coordinate is a collapse-time argument, never part of the
    /// compiled shape).
    ///
    /// # Panics
    ///
    /// Panics if `kernel` **declares a buffer it carries no data for** (see
    /// [`Lattice::bake`]'s panics for the distinction) — compile and bind it
    /// yourself, then call
    /// [`Manifold::eval_at`](crate::Manifold::eval_at). Also
    /// panics if compilation fails.
    #[must_use]
    pub fn eval_at(kernel: &pixelflow_ir::Kernel, x: f32, y: f32) -> f32 {
        manifold::Manifold::compile(kernel, [1, 1]).eval_at(x, y)
    }
}
impl Lattice {
    // ─────────────────────── collapse ────────────────────────

    /// Tabulate a compiled manifold with its inputs supplied.
    /// Samples are taken at the index itself on every axis — a plain
    /// coordinate frame is nowhere to be found.
    ///
    /// The X/Y loop nest lives *inside* the emitted code, so the whole domain
    /// is one call rather than one `extern "C"` call per row or SIMD batch.
    /// The result is a [`DiscreteManifold`] of `extent[0]` columns and
    /// `extent[1]` rows — the buffer that IS a manifold, which closes
    /// `index(collapse(f)) = f`.
    ///
    /// An empty domain collapses to an empty buffer without calling anything.
    #[must_use]
    pub fn collapse(&self, manifold: &manifold::Manifold) -> DiscreteManifold {
        let [ex, ey] = self.extent.map(|e| e as usize);
        let mut buffer = vec![0.0f32; self.len()];
        if !self.is_empty() {
            let band = manifold::PlaneRegion::at_index(ex, ey, 0, 0);
            manifold.collapse_rows(band, &mut buffer, ex);
        }
        DiscreteManifold::new(buffer, ex, ey)
    }

    /// Compile and collapse a closed field at the default uniform values.
    /// Open fields require explicit snapshots through [`Manifold::with_inputs`].
    #[must_use]
    fn bake_cpu(&self, kernel: &pixelflow_ir::Kernel) -> DiscreteManifold {
        if self.is_empty() {
            // No samples, so no code: there is no lattice for the JIT to
            // specialize to, and `Manifold::compile` refuses the degenerate
            // extent rather than emitting a loop that runs zero times.
            let [ex, ey] = self.extent.map(|e| e as usize);
            return DiscreteManifold::new(Vec::new(), ex, ey);
        }
        self.collapse(&self.compile(kernel))
    }
}

impl IndexRange {
    /// Bake `kernel` over exactly this range, in isolation: compiled at the
    /// range's own extent (`[width, rows]`) and collapsed starting at its own
    /// index `(x0, y0)`, into a buffer sized exactly `width × height` —
    /// useful standalone when a caller wants one placed piece's samples on
    /// their own rather than folded into something larger.
    /// [`Lattice::scanline`](crate::Lattice::scanline) is this at one row.
    ///
    /// # Panics
    ///
    /// Panics on empty ranges, compilation failure or missing inputs.
    ///
    /// **Not public API** (`#[doc(hidden)]`):
    /// [`Lattice::scanline`](crate::Lattice::scanline) is the one caller.
    #[doc(hidden)]
    #[must_use]
    pub fn bake(&self, kernel: &Kernel) -> DiscreteManifold {
        assert!(!self.is_empty(), "IndexRange::bake: {self:?} is empty");
        let bound = Manifold::compile(kernel, [self.width() as u32, self.rows() as u32]);
        let mut buffer = vec![0.0f32; self.width() * self.rows()];
        bound.collapse_rows(
            PlaneRegion::at_index(self.width(), self.rows(), self.x0(), self.y0()),
            &mut buffer,
            self.width(),
        );
        DiscreteManifold::new(buffer, self.width(), self.rows())
    }
}

impl crate::Manifold {
    /// Fill one row using the power-of-two regions prepared for a device pull.
    pub fn collapse_into(&self, range: IndexRange, out: &mut [f32]) {
        assert_eq!(range.rows(), 1);
        assert_eq!(range.width(), out.len());
        // A caller can precompile just the powers of two and cover
        // every shorter pull without a compile on the device thread.
        let mut x = range.x0();
        let mut remaining = out;
        while !remaining.is_empty() {
            let width = 1usize << remaining.len().ilog2();
            let (chunk, rest) = remaining.split_at_mut(width);
            self.collapse_rows(
                IndexRange::new(x, range.y0(), width, 1).into(),
                chunk,
                width,
            );
            x += width;
            remaining = rest;
        }
    }
}
