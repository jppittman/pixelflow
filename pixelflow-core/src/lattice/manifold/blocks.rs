//! One extracted line, specialized to a clock and a set of resident pulls.
//! A build records the exact same calls that playback binds. Captured tables
//! remain inputs, including the samples of a short periodic field.
use super::{
    EXACT_F32_INDEX, Kernel, Manifold,
    archive::{Archive, Loader},
    jit_cache, term,
};
use crate::Lattice;
use core::num::NonZeroU32;

/// Express X * numerator / denominator as two fields, an integer tap
/// and a fraction. Build the product one bit at a time so a fractional
/// tap never shares a float with a large integer, even at coprime rates.
fn sample_phase(numerator: usize, denominator: usize) -> (Kernel, Kernel) {
    let modulus = Kernel::constant(denominator as f32);
    let zero = Kernel::constant(0.);
    let one = Kernel::constant(1.);
    let add = |whole: Kernel, rem: &Kernel, rhs: &Kernel| {
        let gap = modulus.sub(rhs);
        let carry = rem.ge(&gap);
        (
            whole.add(&carry.select(&one, &zero)),
            carry.select(rem.sub(&gap), rem.add(rhs)),
        )
    };
    let x = Kernel::x();
    let (whole, rem) =
        (0..numerator.ilog2())
            .rev()
            .fold((zero.clone(), x.clone()), |(whole, rem), bit| {
                let (whole, rem) = add(whole.add(&whole), &rem, &rem);
                if numerator & (1 << bit) == 0 {
                    return (whole, rem);
                }
                add(whole, &rem, &x)
            });
    // The denominator is fixed at specialization. Round its reciprocal once
    // here instead of asking a target to approximate a varying division.
    (
        whole,
        rem.mul(&Kernel::constant((denominator as f32).recip())),
    )
}

/// Prepare a family of lines for one sample clock. A build may supply
/// extracted expressions alone or also the target's executable rows.
pub struct Blocks<'a> {
    rate: NonZeroU32,
    width: u32,
    image: Option<&'a [u8]>,
    rows: Rows<'a>,
}

enum Rows<'a> {
    Emit,
    Record(&'a mut Archive),
    Bind(Loader<'a>),
}

impl<'a> Blocks<'a> {
    /// Start at the first field written by [Lattice::export_x], or compile live.
    #[must_use]
    pub fn new(rate: NonZeroU32, width: u32, image: Option<&'a [u8]>) -> Self {
        Self {
            rate,
            width,
            image,
            rows: Rows::Emit,
        }
    }

    pub(super) fn remainder(self) -> &'a [u8] {
        self.image.expect("linked input")
    }

    /// Save executable rows for every use of the extracted terms.
    #[must_use]
    pub fn record(mut self, archive: &'a mut Archive) -> Self {
        assert!(self.image.is_some(), "recording requires extracted fields");
        self.rows = Rows::Record(archive);
        self
    }

    /// Bind previously recorded rows, rejecting a different field or shape.
    #[must_use]
    pub fn link(mut self, loader: Loader<'a>) -> Self {
        assert!(self.image.is_some(), "linking requires extracted fields");
        self.rows = Rows::Bind(loader);
        self
    }

    /// Refuse both unconsumed terms and unconsumed calls.
    pub fn finish(self) {
        assert!(
            self.image.is_none_or(|bytes| bytes.is_empty()),
            "trailing audio fields"
        );
        if let Rows::Bind(loader) = self.rows {
            loader.finish();
        }
    }

    /// Sample the field at this clock, retaining a proven integer period.
    pub fn line(
        &mut self,
        field: &Kernel,
        regions: impl IntoIterator<Item = [u32; 2]>,
    ) -> (Manifold, Option<usize>) {
        let (sampled, period) = match self.image.as_mut() {
            None => Lattice::sample_x(field, self.rate),
            Some(input) => Lattice::sample_with(field, self.rate, Some(input), |kernel, extent| {
                self.rows.prepare(kernel, extent, Manifold::spans(extent))
            }),
        };
        (self.prepare(&sampled, regions), period)
    }

    /// Bind a looping sampled table and its traversal at the new density.
    pub fn resample(
        &mut self,
        samples: &crate::DiscreteManifold,
        regions: impl IntoIterator<Item = [u32; 2]>,
    ) -> (Manifold, crate::IndexRange) {
        let field = samples.kernel();
        let (width, rows) = (samples.width(), samples.height());
        let n = self.rate.get() as usize;
        assert!(
            [width, rows, n]
                .into_iter()
                .all(|v| (1..=EXACT_F32_INDEX).contains(&v)),
            "inexact resampling extent"
        );
        let source = match self.image.as_mut() {
            Some(bytes) => term::bind(&field, bytes),
            None => field,
        };
        let (x, f) = sample_phase(width, n);
        let y = Kernel::y();
        let one = Kernel::constant(1.);
        let zero = Kernel::constant(0.);
        let next = x.add(&one);
        let edge = next.ge(&Kernel::constant(width as f32));
        let row = y.add(&one);
        let wrap = row.ge(&Kernel::constant(rows as f32)).select(&zero, &row);
        let a = source.at(&x, &y);
        let b = source.at(edge.select(&zero, &next), edge.select(&wrap, &y));
        let sampled = a.add(&f.mul(&b.sub(&a))).linked();
        let program = self.prepare(&sampled, regions);
        (program, crate::IndexRange::new(0, 0, n, rows))
    }

    fn prepare(
        &mut self,
        kernel: &Kernel,
        regions: impl IntoIterator<Item = [u32; 2]>,
    ) -> Manifold {
        let extent = [self.width, 1];
        match self.image {
            None => Manifold::compile_blocks(kernel, extent, regions),
            Some(_) => self.rows.prepare(kernel, extent, regions),
        }
    }
}

impl Rows<'_> {
    fn prepare(
        &mut self,
        kernel: &Kernel,
        extent: [u32; 2],
        regions: impl IntoIterator<Item = [u32; 2]>,
    ) -> Manifold {
        if let Self::Bind(loader) = self {
            return loader.blocks(kernel, extent, regions);
        }
        let program = Manifold::regions_with(kernel, extent, regions, |k, s| {
            jit_cache::FrameImages::new(None).extracted(k, s)
        });
        if let Self::Record(archive) = self {
            archive.blocks(kernel, &program);
        }
        program
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DiscreteManifold;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    const RATE: NonZeroU32 = NonZeroU32::new(8).unwrap();
    const WIDTH: u32 = 4;
    const EDGES: [[u32; 2]; 2] = [[1, 1], [2, 1]];

    fn table(x: f32) -> DiscreteManifold {
        DiscreteManifold::new(alloc::vec![x, 0.5, -0.5, 0.25], 4, 1)
    }

    #[test]
    fn linked_rows_use_new_tables_and_cover_partial_pulls_without_source() {
        let original = table(0.);
        let mut image = Vec::new();
        Lattice::export_x(&original.kernel(), WIDTH, &mut image);
        let mut archive = Archive::default();
        let mut build = Blocks::new(RATE, WIDTH, Some(&image)).record(&mut archive);
        let (program, _) = build.resample(&original, EDGES);
        build.finish();
        let layout = archive.take_layout();
        let (tables, text) = archive.finish();
        assert!(Loader::tables(&tables).is_empty());

        // Materialize executable test fixtures before linking. Match each
        // program against its archived bytes before handing it to playback.
        let selected = program.codes.source.kernel();
        let mut arena = pixelflow_ir::ExprArena::new();
        let root = arena.splice_term(selected.linked().term());
        let slots = &selected.link_signature().expanded;
        let (arena, root) = arena.relink(root, &slots.buffers, &slots.uniforms);
        let code: Vec<_> = program
            .codes
            .resident
            .iter()
            .map(|(shape, _)| {
                jit_cache::FrameImages::new(None)
                    .profile_extracted(arena.term(root), *shape)
                    .expect("test fixture")
                    .code
            })
            .collect();
        let entries = RefCell::new(code.into_iter());
        let resolve = |i: usize, captures: usize| {
            assert_eq!(captures, 1);
            let entry = entries.borrow_mut().next().expect("unexpected row");
            assert_eq!(entry.as_bytes(), &text[i]);
            entry
        };
        // SAFETY: the resolver checks the original text and capture count.
        let loader = unsafe { Loader::new(&layout, &[], &resolve) };
        let mut playback = Blocks::new(RATE, WIDTH, Some(&image)).link(loader);
        let (bound, range) = playback.resample(&table(1.), EDGES);
        playback.finish();
        assert_eq!(entries.borrow().len(), 0);
        assert!(matches!(
            bound.codes.source,
            super::super::SourceProgram::Linked(_)
        ));
        let mut out = [0.; 8];
        for (i, part) in out.chunks_mut(3).enumerate() {
            Lattice::collapse_periodic(&bound, range, (i * 3) as u64, part);
        }
        assert_eq!(out, [1., 0.75, 0.5, 0., -0.5, -0.125, 0.25, 0.625]);
    }

    #[test]
    #[should_panic(expected = "sampled field mismatch")]
    fn stale_clock_fails_before_loading_any_executable() {
        let field = Kernel::x();
        let mut image = Vec::new();
        Lattice::export_x(&field, WIDTH, &mut image);
        let mut archive = Archive::default();
        let mut build = Blocks::new(RATE, WIDTH, Some(&image)).record(&mut archive);
        let _build = build.line(&field, EDGES);
        build.finish();
        let layout = archive.take_layout();
        // SAFETY: a rejected shape cannot acquire executable code.
        let loader = unsafe { Loader::new(&layout, &[], &|_, _| panic!("stale call")) };
        let mut playback =
            Blocks::new(NonZeroU32::new(9).unwrap(), WIDTH, Some(&image)).link(loader);
        let _bound = playback.line(&field, EDGES);
    }
}
