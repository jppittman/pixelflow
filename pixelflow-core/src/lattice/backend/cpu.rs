use super::{Borrowed, Collapse, Kernel, LatticeBackend};
use crate::lattice::quotient::{ProductBackend, Rates};
use crate::{Cpu, DiscreteManifold, IndexRange, Lattice, Manifold, lattice::manifold};
use alloc::{vec, vec::Vec};
impl ProductBackend for Cpu {
    type Program = Manifold;
    type Error = core::convert::Infallible;
    const RATES: Rates = crate::raster::PRODUCT_RATES;
    fn stage(&self, kernel: &Kernel, extent: [u32; 2]) -> Result<Manifold, Self::Error> {
        Ok(self.compile(kernel, extent))
    }
}

impl crate::lattice::quotient::BakeProduct for Cpu {
    fn bake_product(
        plan: Result<crate::lattice::quotient::Stages<Self::Program>, Self::Error>,
    ) -> Self::Baked {
        let Ok(plan) = plan;
        plan.collapse(&[])
    }
}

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
impl Collapse for Manifold {
    type Table = DiscreteManifold;

    fn collapse_on(&self, grid: Lattice) -> DiscreteManifold {
        let [ex, ey] = grid.extent.map(|e| e as usize);
        IndexRange::new(0, 0, ex, ey).tabulate(self)
    }
}

impl Collapse<Borrowed<'_>> for Manifold {
    type Table = ();

    fn collapse_on(&self, grid: Lattice<Borrowed<'_>>) {
        let [width, rows] = grid.extent.map(|e| e as usize);
        let Borrowed {
            origin: [x, y],
            words,
        } = grid.backend;
        assert_eq!(
            width.checked_mul(rows),
            Some(words.len()),
            "invalid dense raster length"
        );
        if !words.is_empty() {
            crate::raster::rasterize(self, IndexRange::new(x, y, width, rows), words);
        }
    }
}

impl<B> Lattice<B> {
    /// Tabulate a prepared demand into this lattice's storage.
    pub fn collapse<M: Collapse<B>>(self, manifold: &M) -> M::Table {
        manifold.collapse_on(self)
    }
}

impl Lattice {
    /// Collapse a flat interval of a repeating row-major lattice into borrowed
    /// storage. The absolute offset is reduced before forming field coordinates.
    ///
    /// # Panics
    /// The period must be nonempty and fit in the host index space.
    pub fn collapse_periodic(field: &Manifold, period: IndexRange, offset: u64, out: &mut [f32]) {
        crate::raster::periodic(field, period, offset, out);
    }

    /// Borrow dense storage for a range of global integer indices.
    #[must_use]
    pub fn from_buffer(range: IndexRange, words: &mut [f32]) -> Lattice<Borrowed<'_>> {
        assert_eq!(
            range.width().checked_mul(range.rows()),
            Some(words.len()),
            "invalid dense raster length"
        );
        Lattice {
            extent: [range.width(), range.rows()]
                .map(|n| u32::try_from(n).expect("range exceeds lattice extent")),
            backend: Borrowed {
                origin: [range.x0(), range.y0()],
                words,
            },
        }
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
        let Ok(product) = self.once(kernel);
        if let Some(plan) = product {
            return plan.collapse(&[]);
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
        self.tabulate(&bound)
    }

    fn tabulate(self, program: &Manifold) -> DiscreteManifold {
        let len = self
            .width()
            .checked_mul(self.rows())
            .expect("dense raster length overflow");
        if let Some(table) = super::tabulate_shared(self, program) {
            return table;
        }
        let mut buffer = vec![0.0f32; len];
        Lattice::from_buffer(self, &mut buffer).collapse(program);
        DiscreteManifold::new(buffer, self.width(), self.rows())
    }
}
