//! A contraction retains its type and output domain until a schedule is chosen.
//! Its canonical term is an ordinary bounded reduction. In particular a
//! contraction can itself be an operand without an intermediate buffer.
use crate::ir::Traversal as _;
use crate::ir::{
    BitMatrix, Cost, ExprArena, Int, Kernel, KnownRange, bounds, Monoid, Word,
    arena::BufferDecl,
};
use core::marker::PhantomData;

mod sealed {
    use crate::ir::{Cost, Int, Kernel, Word};
    pub trait Sealed {}
    pub trait Element {
        fn encode(self) -> Kernel;
        fn decode(kernel: Kernel) -> Self;
    }
    impl Element for Kernel {
        fn encode(self) -> Kernel {
            self
        }
        fn decode(kernel: Kernel) -> Self {
            kernel
        }
    }
    impl Element for Kernel<Word> {
        fn encode(self) -> Kernel {
            self.into_kernel()
        }
        fn decode(kernel: Kernel) -> Self {
            kernel.bits()
        }
    }
    impl Element for Int {
        fn encode(self) -> Kernel {
            self.bits().into_kernel()
        }
        fn decode(kernel: Kernel) -> Self {
            kernel.bits().int()
        }
    }
    impl Element for Cost {
        fn encode(self) -> Kernel {
            self.bits().into_kernel()
        }
        fn decode(kernel: Kernel) -> Self {
            kernel.bits().cost()
        }
    }
}
use sealed::Element;

/// Outputs whose representation is a raw word on compute targets.
pub trait WordElement: Element {}
impl WordElement for Int {}
impl WordElement for Cost {}
impl WordElement for Kernel<Word> {}

/// The operand types, multiplication and reduction law travel together.
pub trait Algebra: sealed::Sealed {
    type Left;
    type Right;
    type Output: Element;
    const SUM: Monoid;
    fn product(a: Self::Left, b: Self::Right) -> Self::Output;
    /// Fold `⊕_{k ∈ 0..extent} (left(k) ⊗ right(k))` into a [`Kernel`].
    ///
    /// Defaults to `Kernel::over(Self::SUM, ...)` for monoidal semirings;
    /// dot-product algebras override this to accumulate directly into the
    /// hardware dot-product accumulator (`IDot`/`UDot`/`UIDot`) without a
    /// redundant wrapping addition.
    fn fold_over(
        extent: u32,
        left: impl FnOnce(&Kernel) -> Self::Left,
        right: impl FnOnce(&Kernel) -> Self::Right,
    ) -> Kernel {
        Kernel::over(Self::SUM, 0..extent, |k| {
            Self::product(left(k), right(k)).encode()
        })
    }
}

macro_rules! algebra {
    ($name:ty, $left:ty, $right:ty, $out:ty, $sum:ident, $product:path) => {
        impl sealed::Sealed for $name {}
        impl Algebra for $name {
            type Left = $left;
            type Right = $right;
            type Output = $out;
            const SUM: Monoid = Monoid::$sum;
            fn product(a: $left, b: $right) -> $out {
                $product(&a, &b)
            }
        }
    };
}

/// Real sum of products.
pub enum Real {}
/// Addition and multiplication modulo 2^32.
pub enum Wrapping {}
/// Minimum of saturating unsigned path costs. Infinity is u32::MAX.
pub enum MinPlus {}
/// XOR of ANDs, independently for every bit in the word.
pub enum Gf2 {}
/// OR of ANDs, independently for every bit in the word.
pub enum Boolean {}
/// Signed 4-byte dot-product contraction (`i8 × i8 → i32`, ARM `SDOT`).
pub enum DotSigned {}
/// Unsigned 4-byte dot-product contraction (`u8 × u8 → u32`, ARM `UDOT`).
pub enum DotUnsigned {}
/// Mixed unsigned×signed 4-byte dot-product contraction (`u8 × i8 → i32`, x86 `VPDPBUSD`).
pub enum DotUnsignedSigned {}
/// Eight shared indices per term. The left operand holds eight columns,
/// the right operand four independent eight-bit vectors.
pub struct Blocks<A>(PhantomData<A>);

algebra!(Real, Kernel, Kernel, Kernel, SUM, Kernel::mul);
algebra!(Wrapping, Int, Int, Int, ISUM, Int::mul);
algebra!(MinPlus, Cost, Cost, Cost, UMIN, Cost::add);
algebra!(
    Gf2,
    Kernel<Word>,
    Kernel<Word>,
    Kernel<Word>,
    XOR,
    Kernel::<Word>::and
);
algebra!(
    Boolean,
    Kernel<Word>,
    Kernel<Word>,
    Kernel<Word>,
    ANY,
    Kernel::<Word>::and
);
algebra!(
    Blocks<Gf2>,
    BitMatrix,
    Kernel<Word>,
    Kernel<Word>,
    XOR,
    BitMatrix::xor_of_ands
);
algebra!(
    Blocks<Boolean>,
    BitMatrix,
    Kernel<Word>,
    Kernel<Word>,
    ANY,
    BitMatrix::or_of_ands
);

macro_rules! dot_algebra {
    ($name:ty, $dot:ident) => {
        impl sealed::Sealed for $name {}
        impl Algebra for $name {
            type Left = Kernel<Word>;
            type Right = Kernel<Word>;
            type Output = Int;
            const SUM: Monoid = Monoid::ISUM;
            fn product(a: Kernel<Word>, b: Kernel<Word>) -> Int {
                a.$dot(&b, &Int::constant(0))
            }
            fn fold_over(
                extent: u32,
                left: impl FnOnce(&Kernel) -> Kernel<Word>,
                right: impl FnOnce(&Kernel) -> Kernel<Word>,
            ) -> Kernel {
                let zero = Int::constant(0).encode();
                Kernel::fold_over(&zero, 0..extent, |k, acc| {
                    left(k).$dot(&right(k), &Int::decode(acc.clone())).encode()
                })
            }
        }
    };
}

dot_algebra!(DotSigned, idot);
dot_algebra!(DotUnsigned, udot);
dot_algebra!(DotUnsignedSigned, uidot);

/// Generic inner product over any [`Algebra`] (semiring):
/// `⊕_{k ∈ 0..extent} (left(k) ⊗ right(k))`.
///
/// Works for every semiring in [`Algebra`]: [`Real`] `(+, *)`, [`Wrapping`],
/// [`MinPlus`] `(min, +_sat)`, [`Gf2`] `(xor, and)`, [`Boolean`] `(or, and)`,
/// [`DotSigned`] (`SDOT`), [`DotUnsigned`] (`UDOT`), and
/// [`DotUnsignedSigned`] (`UIDot`).
#[must_use]
pub fn inner_product<A: Algebra>(
    extent: u32,
    left: impl FnOnce(&Kernel) -> A::Left,
    right: impl FnOnce(&Kernel) -> A::Right,
) -> A::Output {
    A::Output::decode(A::fold_over(extent, left, right))
}

/// Output lattice and the number of shared indices.
#[derive(Clone, Copy, Debug)]
pub struct Domain {
    pub shape: bounds::Axes,
    pub inner: u32,
}

/// A typed high-level IR value. The constructor binds k exactly once, so
/// repricing or expanding the reduction never reruns an operand builder.
pub struct Contraction<A: Algebra> {
    kernel: Kernel,
    shape: bounds::Axes,
    inner: u32,
    algebra: PhantomData<A>,
}

impl<A: Algebra> Contraction<A> {
    /// Build a product with [rows, shared extent, columns] in algebra elements.
    /// The left function takes (row,k), the right (k,column). All three
    /// indices are zero-based. Floor maps lattice sample centers to indices.
    ///
    /// # Panics
    /// The output must be nonempty and indices must be exactly representable.
    /// The binder depth limit is the same as for [Kernel::over].
    #[must_use]
    pub fn matmul(
        [m, k, n]: [u32; 3],
        left: impl FnOnce(&Kernel, &Kernel) -> A::Left,
        right: impl FnOnce(&Kernel, &Kernel) -> A::Right,
    ) -> Self {
        Self::contract(
            Domain {
                shape: bounds::fixed([n, m]),
                inner: k,
            },
            |i| left(&Kernel::y().floor(), i),
            |i| right(i, &Kernel::x().floor()),
        )
    }

    /// Contract any two symbolic functions over a shared axis. Their free
    /// coordinates need not be independent or read from tables.
    ///
    /// # Panics
    /// As for [Self::matmul].
    #[must_use]
    pub fn contract(
        Domain { shape, inner }: Domain,
        left: impl FnOnce(&Kernel) -> A::Left,
        right: impl FnOnce(&Kernel) -> A::Right,
    ) -> Self {
        assert!(!shape.extent().contains(&0), "empty output lattice");
        assert!(
            shape
                .extent()
                .into_iter()
                .chain([inner])
                .all(|n| KnownRange::admits(&(0..u64::from(n)))),
            "inexact contraction extent"
        );
        let kernel = if inner == 0 {
            let mut arena = ExprArena::new();
            let zero = arena.push_lit(A::SUM.identity());
            Kernel::from_parts(arena, zero)
        } else {
            A::fold_over(inner, left, right)
        };
        Self {
            kernel,
            shape,
            inner,
            algebra: PhantomData,
        }
    }

    /// Capture a table before target selection.
    ///
    /// # Panics
    /// A previously bound identity must refer to the same storage.
    #[must_use]
    pub fn with_buffer_data(
        mut self,
        id: crate::ir::arena::BufferIdentity,
        data: std::sync::Arc<[f32]>,
    ) -> Self {
        self.kernel = self.kernel.with_buffer_data(id, data);
        self
    }

    #[must_use]
    pub fn shape(&self) -> bounds::Axes {
        self.shape
    }
    #[must_use]
    pub fn inner(&self) -> u32 {
        self.inner
    }
    #[must_use]
    pub fn canonical(&self) -> &Kernel {
        &self.kernel
    }

    /// Apply this expression as a typed matrix operand, without a buffer.
    #[must_use]
    pub fn at(&self, row: &Kernel, column: &Kernel) -> A::Output {
        A::Output::decode(self.kernel.at([column, row]))
    }
}

impl Contraction<Gf2> {
    /// Multiply matrices of word planes. Each bit position is an independent
    /// product over GF(2). Indices and strides are measured in words.
    #[must_use]
    pub fn word_planes(a: BufferDecl, b: BufferDecl) -> Option<Self> {
        if a.width != b.height
            || a.width == 0
            || a.height == 0
            || b.width == 0
            || (a.id == b.id && a != b)
        {
            return None;
        }
        for (m, n) in [
            (a.width, a.height),
            (b.width, b.height),
            (a.height, b.width),
        ] {
            if m.checked_mul(n)? > 1 << 24 {
                return None;
            }
        }
        Some(Self::matmul(
            [a.height, a.width, b.width],
            |row, i| read(a, i, row),
            |i, col| read(b, col, i),
        ))
    }
}

impl<A> Contraction<A>
where
    A: Algebra<Left = Kernel<Word>, Right = Kernel<Word>, Output = Int>,
{
    /// Multiply two matrices of 4-byte-packed words (`M × K_words` by
    /// `K_words × N`, inner byte dimension `4 * K_words`). Shapes are in words
    /// and may be any non-zero dimensions up to `2^24` elements; the
    /// contraction scheduler picks the grouping (`Group::One..Eight`) and emits
    /// an exact epilogue for any remainder.
    #[must_use]
    pub fn packed_bytes(a: BufferDecl, b: BufferDecl) -> Option<Self> {
        if a.width != b.height
            || a.width == 0
            || a.height == 0
            || b.width == 0
            || (a.id == b.id && a != b)
        {
            return None;
        }
        for (m, n) in [
            (a.width, a.height),
            (b.width, b.height),
            (a.height, b.width),
        ] {
            if m.checked_mul(n)? > 1 << 24 {
                return None;
            }
        }
        Some(Self::matmul(
            [a.height, a.width, b.width],
            |row, i| read(a, i, row),
            |i, col| read(b, col, i),
        ))
    }
}

fn read(buffer: BufferDecl, x: &Kernel, y: &Kernel) -> Kernel<Word> {
    let mut arena = ExprArena::new();
    let id = arena.declare_buffer(buffer);
    let x = arena.splice_term(x.term());
    let y = arena.splice_term(y.term());
    let value = arena.push_gather(id, x, y);
    Kernel::from_parts(arena, value).bits()
}

impl<A> Contraction<Blocks<A>>
where
    Blocks<A>: Algebra<Left = BitMatrix, Right = Kernel<Word>>,
{
    /// Multiply two packed bit matrices. Each buffer word is four adjacent
    /// columns of eight rows, least significant byte first. Shapes are in
    /// words. Returns None for incompatible layouts or inexact extents.
    #[must_use]
    pub fn from_strips(a: BufferDecl, b: BufferDecl) -> Option<Self> {
        if a.width != b.height.checked_mul(2)?
            || a.height == 0
            || b.width == 0
            || [a.width, a.height, b.width]
                .into_iter()
                .any(|n| !KnownRange::admits(&(0..n.into())))
        {
            return None;
        }
        Some(Self::matmul(
            [a.height, b.height, b.width],
            |row, k| {
                let col = k.mul(&Kernel::constant(2.0));
                BitMatrix::from_words([
                    read(a, &col, row),
                    read(a, &col.add(&Kernel::constant(1.0)), row),
                ])
            },
            |k, col| read(b, col, k),
        ))
    }
}
mod rows;
pub use rows::PackedRows;
