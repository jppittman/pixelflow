//! A contraction retains its type and output domain until a schedule is chosen.
//! Its canonical term is an ordinary bounded reduction. In particular a
//! contraction can itself be an operand without an intermediate buffer.
use crate::{
    BitMatrix, Bits, Bound, Cost, ExprArena, ExprId, Fold, Int, Kernel, KnownRange, LatticeShape,
    Monoid, OpKind, arena::BufferDecl,
};
use core::marker::PhantomData;

mod sealed {
    use crate::{Bits, Cost, Int, Kernel};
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
    impl Element for Bits {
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
impl WordElement for Bits {}

/// The operand types, multiplication and reduction law travel together.
/// Only the exact associative reductions admit regrouping here.
pub trait Algebra: sealed::Sealed {
    type Left;
    type Right;
    type Output: Element;
    const SUM: Monoid;
    const REGROUP: bool;
    fn product(a: Self::Left, b: Self::Right) -> Self::Output;
}

macro_rules! algebra {
    ($name:ty, $left:ty, $right:ty, $out:ty, $sum:ident, $regroup:literal, $product:path) => {
        impl sealed::Sealed for $name {}
        impl Algebra for $name {
            type Left = $left;
            type Right = $right;
            type Output = $out;
            const SUM: Monoid = Monoid::$sum;
            const REGROUP: bool = $regroup;
            fn product(a: $left, b: $right) -> $out {
                $product(&a, &b)
            }
        }
    };
}

/// Real sum of products. This picker preserves the original fold.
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

algebra!(Real, Kernel, Kernel, Kernel, SUM, false, Kernel::mul);
algebra!(Wrapping, Int, Int, Int, ISUM, true, Int::mul);
algebra!(MinPlus, Cost, Cost, Cost, UMIN, true, Cost::add);
algebra!(Gf2, Bits, Bits, Bits, XOR, true, Bits::and);
algebra!(Boolean, Bits, Bits, Bits, ANY, true, Bits::and);
algebra!(
    Blocks<Gf2>,
    BitMatrix,
    Bits,
    Bits,
    XOR,
    true,
    BitMatrix::xor_of_ands
);
algebra!(
    Blocks<Boolean>,
    BitMatrix,
    Bits,
    Bits,
    ANY,
    true,
    BitMatrix::or_of_ands
);

fn idot_term(a: &Bits, b: &Bits) -> Int {
    a.idot(b, &Int::constant(0))
}
fn udot_term(a: &Bits, b: &Bits) -> Int {
    a.udot(b, &Int::constant(0))
}
fn uidot_term(a: &Bits, b: &Bits) -> Int {
    a.uidot(b, &Int::constant(0))
}

algebra!(DotSigned, Bits, Bits, Int, ISUM, true, idot_term);
algebra!(DotUnsigned, Bits, Bits, Int, ISUM, true, udot_term);
algebra!(DotUnsignedSigned, Bits, Bits, Int, ISUM, true, uidot_term);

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
    let folded = Kernel::over(A::SUM, 0..extent, |k| {
        A::product(left(k), right(k)).encode()
    });
    A::Output::decode(folded)
}

/// Number of consecutive terms in one body of the shared-index loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    One,
    Two,
    Four,
    Eight,
}
impl Group {
    #[must_use]
    pub const fn width(self) -> u32 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Four => 4,
            Self::Eight => 8,
        }
    }
}

/// Output lattice and the number of shared indices.
#[derive(Clone, Copy, Debug)]
pub struct Domain {
    pub shape: LatticeShape,
    pub inner: u32,
}

/// A typed high-level IR value. The constructor binds k exactly once, so
/// repricing or expanding the reduction never reruns an operand builder.
pub struct Contraction<A: Algebra> {
    kernel: Kernel,
    shape: LatticeShape,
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
                shape: LatticeShape::new([n, m]),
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
            Kernel::over(A::SUM, 0..inner, |k| A::product(left(k), right(k)).encode())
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
    #[cfg(feature = "std")]
    #[must_use]
    pub fn with_buffer_data(
        mut self,
        id: crate::arena::BufferIdentity,
        data: std::sync::Arc<[f32]>,
    ) -> Self {
        self.kernel = self.kernel.with_buffer_data(id, data);
        self
    }

    #[must_use]
    pub fn shape(&self) -> LatticeShape {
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
        A::Output::decode(self.kernel.at(column, row))
    }

    /// Width one is always legal, including for an empty reduction.
    pub fn groups(&self) -> impl Iterator<Item = Group> + '_ {
        [Group::One, Group::Two, Group::Four, Group::Eight]
            .into_iter()
            .filter(|&g| g == Group::One || (A::REGROUP && g.width() <= self.inner))
    }

    /// Specialize the shared axis. A partial group is a literal epilogue,
    /// never a speculative read beyond an operand's domain.
    #[must_use]
    pub fn lower(&self, group: Group) -> Option<Kernel> {
        if !self.groups().any(|g| g == group) {
            return None;
        }
        if group == Group::One {
            return Some(self.kernel.clone());
        }
        let mut arena = ExprArena::new();
        let root = arena.splice_term(self.kernel.term());
        let node = arena.at(root);
        let fold = node.fold_header().fold();
        let body = arena.id_of(node.children().next()?);
        let var = fold.binder().var();
        let width = group.width();
        let end = self.inner - self.inner % width;
        let index = arena.push_var(var);
        // close_over chooses a slot unused by any nested fold. It is safe
        // to substitute this slot throughout the original body.
        let mut terms = [body; 8];
        for i in 1..width {
            let offset = arena.push_const(i as f32);
            let shifted = arena.push_binary(OpKind::Add, index, offset);
            terms[i as usize] = arena.substitute_vars_with(body, &[(var, shifted)]);
        }
        let op = fold.combine_op();
        let combined = tree(&mut arena, op, &terms[..width as usize]);
        let grouped = Fold::strided(A::SUM, fold.binder(), u64::from(width));
        let mut result =
            arena.push_reduce(grouped, Bound::Lit(0), Bound::Lit(end.into()), combined);
        for k in end..self.inner {
            let offset = arena.push_const(k as f32);
            let tail = arena.substitute_vars_with(body, &[(var, offset)]);
            result = arena.push_binary(op, result, tail);
        }
        let kernel = Kernel::from_parts(arena, result);
        #[cfg(feature = "std")]
        let kernel = kernel.with_reachable_buffers_from(&self.kernel);
        Some(kernel)
    }
}

fn tree(arena: &mut ExprArena, op: OpKind, terms: &[ExprId]) -> ExprId {
    if let [term] = terms {
        return *term;
    }
    let (l, r) = terms.split_at(terms.len() / 2);
    let l = tree(arena, op, l);
    let r = tree(arena, op, r);
    arena.push_binary(op, l, r)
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
    A: Algebra<Left = Bits, Right = Bits, Output = Int>,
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

fn read(buffer: BufferDecl, x: &Kernel, y: &Kernel) -> Bits {
    let mut arena = ExprArena::new();
    let id = arena.declare_buffer(buffer);
    let x = arena.splice_term(x.term());
    let y = arena.splice_term(y.term());
    let value = arena.push_gather(id, x, y);
    Kernel::from_parts(arena, value).bits()
}

impl<A> Contraction<Blocks<A>>
where
    Blocks<A>: Algebra<Left = BitMatrix, Right = Bits>,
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
