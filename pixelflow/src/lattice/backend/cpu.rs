use super::{Borrowed, Collapse, Kernel, LatticeBackend};
use crate::lattice::quotient::{ProductBackend, Rates};
use crate::{Cpu, DiscreteManifold, IndexRange, Lattice, Manifold, lattice::manifold};
use alloc::{vec, vec::Vec};
impl ProductBackend for Cpu {
    type Program = Manifold;
    type Error = core::convert::Infallible;
    const RATES: Rates = super::PRODUCT_RATES;
    fn stage(&self, kernel: &Kernel, extent: [u32; 2]) -> Result<Manifold, Self::Error> {
        Ok(Manifold::compile_output(kernel, extent, "product stage"))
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
    pub fn scanline(kernel: &crate::ir::Kernel, width: usize, y0: usize) -> DiscreteManifold {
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
    /// [`Manifold::eval`](crate::Manifold::eval). Also
    /// panics if compilation fails.
    #[must_use]
    pub fn eval_at(kernel: &crate::ir::Kernel, x: f32, y: f32) -> f32 {
        static AXES: std::sync::LazyLock<[crate::Uniform; 2]> =
            std::sync::LazyLock::new(|| [crate::Uniform::new(0.0), crate::Uniform::new(0.0)]);
        let [ux, uy] = *AXES;
        // Translate `(X + ux, Y + uy)` rather than replacing `(X, Y)` with
        // uniforms so symbolic derivatives `dwrt(_, X)` / `dwrt(_, Y)` still
        // see `∂/∂X (X + ux) = 1`.
        let shifted = kernel.at(Kernel::x().add(&ux.kernel()), Kernel::y().add(&uy.kernel()));
        let m = manifold::Manifold::compile(&shifted, [1, 1]);
        let mut block = m.block();
        block.set(ux, x).ok();
        block.set(uy, y).ok();
        m.with_uniforms(&block).eval()
    }
}
impl Collapse for Manifold {
    type Table = DiscreteManifold;

    fn collapse_on(&self, grid: Lattice) -> DiscreteManifold {
        let [ex, ey] = grid.extent.map(|e| e as usize);
        IndexRange::new(0, 0, ex, ey).tabulate(self)
    }
}

/// A destination word determines the sample convention and store ABI.
pub(crate) trait Sample: Copy + Send + Sized {
    const ZERO: Self;
    fn write(program: &Manifold, region: crate::PlaneRegion, out: &mut [Self]);
    fn with_scratch(len: usize, f: impl FnOnce(&mut [Self]));
}

impl Sample for f32 {
    const ZERO: Self = 0.0;
    fn write(program: &Manifold, region: crate::PlaneRegion, out: &mut [Self]) {
        // SAFETY: restore the caller's mode afterwards. Both destinations run
        // under the same denormal mode, so one manifold renders to the same
        // values whichever word it lands in.
        let _guard = unsafe { crate::FastMathGuard::new() };
        program.collapse_rows(region, out);
    }
    fn with_scratch(len: usize, f: impl FnOnce(&mut [Self])) {
        std::thread_local! {
            static SCRATCH: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with_borrow_mut(|buf| {
            if buf.len() < len {
                buf.resize(len, 0.0);
            }
            f(&mut buf[..len]);
        });
    }
}

impl Sample for u32 {
    const ZERO: Self = 0;
    fn write(program: &Manifold, region: crate::PlaneRegion, out: &mut [Self]) {
        // SAFETY: restore the caller's mode afterwards.
        let _guard = unsafe { crate::FastMathGuard::new() };
        program.collapse_int_rows(region, out);
    }
    fn with_scratch(len: usize, f: impl FnOnce(&mut [Self])) {
        std::thread_local! {
            static SCRATCH: core::cell::RefCell<Vec<u32>> = const { core::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with_borrow_mut(|buf| {
            if buf.len() < len {
                buf.resize(len, 0);
            }
            f(&mut buf[..len]);
        });
    }
}

fn bind_offset(
    program: &Manifold,
    slot: Option<crate::ir::Uniform>,
    origin: usize,
) -> Option<Manifold> {
    if origin != 0
        && let Some(u) = slot
    {
        let mut block = program.block();
        block.set(u, origin as f32).ok();
        return Some(program.with_uniforms(&block));
    }
    None
}

impl<T: Sample> Collapse<Borrowed<'_, T>> for Manifold {
    type Table = ();

    fn collapse_on(&self, grid: Lattice<Borrowed<'_, T>>) {
        let [width, rows] = grid.extent.map(|e| e as usize);
        let Borrowed {
            origin: [x, y],
            words,
        } = grid.backend;
        assert_eq!(
            width.checked_mul(rows),
            Some(words.len()),
            "invalid dense buffer length"
        );
        if words.is_empty() {
            return;
        }
        match self.chunk() {
            Some(manifold::Chunk::Row {
                width: chunk_w,
                offset_x,
            }) if rows == 1 => {
                let step = chunk_w as usize;
                let mut x = x;
                let mut rest = words;
                let mut scratch = [T::ZERO; manifold::ROW_CHUNK as usize];
                while !rest.is_empty() {
                    let bound = bind_offset(self, offset_x, x);
                    let program = bound.as_ref().unwrap_or(self);
                    let region = crate::PlaneRegion::new(step, 1);
                    if rest.len() >= step {
                        let (chunk, tail) = rest.split_at_mut(step);
                        T::write(program, region, chunk);
                        rest = tail;
                        x = x.checked_add(step).expect("row X overflow");
                    } else {
                        T::write(program, region, &mut scratch[..step]);
                        rest.copy_from_slice(&scratch[..rest.len()]);
                        break;
                    }
                }
            }
            Some(manifold::Chunk::Band {
                width: chunk_w,
                rows: chunk_h,
                offset_y,
            }) if width == chunk_w as usize => {
                let ch = chunk_h as usize;
                let band_words = width * ch;
                let mut y = y;
                let mut rest = words;
                while !rest.is_empty() {
                    let bound = bind_offset(self, offset_y, y);
                    let program = bound.as_ref().unwrap_or(self);
                    let region = crate::PlaneRegion::new(width, ch);
                    if rest.len() >= band_words {
                        let (chunk, tail) = rest.split_at_mut(band_words);
                        T::write(program, region, chunk);
                        rest = tail;
                        y = y.checked_add(ch).expect("band Y overflow");
                    } else {
                        T::with_scratch(band_words, |scratch| {
                            T::write(program, region, scratch);
                            rest.copy_from_slice(&scratch[..rest.len()]);
                        });
                        break;
                    }
                }
            }
            _ => {
                let offset = self.chunk().and_then(|c| match c {
                    manifold::Chunk::Band { offset_y, .. } => offset_y,
                    manifold::Chunk::Row { .. } => None,
                });
                let bound = bind_offset(self, offset, y);
                let program = bound.as_ref().unwrap_or(self);
                T::write(program, crate::PlaneRegion::new(width, rows), words);
            }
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
    /// Borrow dense storage for a range of global integer indices.
    #[must_use]
    pub fn from_buffer<T>(range: IndexRange, words: &mut [T]) -> Lattice<Borrowed<'_, T>> {
        assert_eq!(
            range.width().checked_mul(range.rows()),
            Some(words.len()),
            "invalid dense buffer length"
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
    fn bake_cpu(&self, kernel: &crate::ir::Kernel) -> DiscreteManifold {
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
        let shifted;
        let target = if self.x0() != 0 || self.y0() != 0 {
            let sx = if self.x0() != 0 {
                Kernel::x().add(&Kernel::constant(self.x0() as f32))
            } else {
                Kernel::x()
            };
            let sy = if self.y0() != 0 {
                Kernel::y().add(&Kernel::constant(self.y0() as f32))
            } else {
                Kernel::y()
            };
            shifted = kernel.at(sx, sy);
            &shifted
        } else {
            kernel
        };
        let bound = Manifold::compile(target, [self.width() as u32, self.rows() as u32]);
        IndexRange::new(0, 0, self.width(), self.rows()).tabulate(&bound)
    }

    fn tabulate(self, program: &Manifold) -> DiscreteManifold {
        if let Some(output) = program.product_on(self) {
            return output;
        }
        let len = self
            .width()
            .checked_mul(self.rows())
            .expect("dense raster length overflow");
        if self.x0() == 0
            && self.y0() == 0
            && len > 0
            && let Some(buffer) =
                program.collapse_padded(crate::PlaneRegion::new(self.width(), self.rows()))
        {
            return DiscreteManifold::new(buffer, self.width(), self.rows());
        }
        let mut buffer = vec![0.0f32; len];
        Lattice::from_buffer(self, &mut buffer).collapse(program);
        DiscreteManifold::new(buffer, self.width(), self.rows())
    }
}
