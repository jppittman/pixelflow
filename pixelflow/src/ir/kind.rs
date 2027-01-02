//! Operation Kind Enumeration.
//!
//! This enum provides a uniform representation of all operations.
//! It is used for storage in the e-graph and as the base for feature indices.
//!
//! Per-op tables belong in [`OpMap`], not in a bare `[T; OpKind::COUNT]`.
//! A bare array makes each consumer responsible for turning an op into a
//! subscript, and every consumer that did got it wrong the same way.

use core::fmt;
use core::ops::{Index, IndexMut};

use crate::ir::lit::Lit;
use crate::ir::shift::ShiftCount;

/// The base type of an IR node: what one lane holds (`Real`, `Int`, `Mask`),
/// or a non-lane value (`Buffer`, `Tuple`) that only specific operations
/// consume or produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Sort {
    /// A continuous real lane (`f32`).
    Real,
    /// A 32-bit word lane (`i32` / `u32` / bit pattern).
    Int,
    /// A comparison truth lane (all-ones or all-zero).
    Mask,
    /// A bound memory buffer (`Buffer` leaf).
    Buffer,
    /// A product of values (`Tuple`).
    Tuple,
}

impl Sort {
    /// Whether this sort is a lane value (`Real`, `Int`, or `Mask`).
    #[inline]
    #[must_use]
    pub const fn is_lane(self) -> bool {
        matches!(self, Self::Real | Self::Int | Self::Mask)
    }

    /// Whether this sort is a bit-domain lane (`Int` or `Mask`).
    #[inline]
    #[must_use]
    pub const fn is_bitwise(self) -> bool {
        matches!(self, Self::Int | Self::Mask)
    }
}

impl fmt::Display for Sort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Real => f.write_str("Real"),
            Self::Int => f.write_str("Int"),
            Self::Mask => f.write_str("Mask"),
            Self::Buffer => f.write_str("Buffer"),
            Self::Tuple => f.write_str("Tuple"),
        }
    }
}

/// What sort an operand position required when [`Signature::check`] refused a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpectedSort {
    /// A specific sort.
    Exact(Sort),
    /// Any lane sort (`Real`, `Int`, or `Mask`).
    Lane,
    /// A bit-domain lane sort (`Int` or `Mask`).
    Bitwise,
    /// Exact operand count (arity mismatch).
    Arity(usize),
}

impl fmt::Display for ExpectedSort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact(s) => write!(f, "{s}"),
            Self::Lane => f.write_str("Real | Int | Mask"),
            Self::Bitwise => f.write_str("Int | Mask"),
            Self::Arity(n) => write!(f, "{n} operands"),
        }
    }
}

/// Why constructing an IR node failed type checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeError {
    /// The operation that refused its operands.
    pub op: OpKind,
    /// Which operand position failed (0-indexed), or `None` for an arity error.
    pub operand: Option<usize>,
    /// The sort supplied at that position, or `None` for an arity error.
    pub got: Option<Sort>,
    /// What sort (or arity) was required.
    pub want: ExpectedSort,
}

impl fmt::Display for TypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.operand, self.got) {
            (Some(idx), Some(got)) => write!(
                f,
                "type error in {:?} operand {idx}: got {got}, want {}",
                self.op, self.want
            ),
            _ => write!(f, "type error in {:?}: want {}", self.op, self.want),
        }
    }
}

/// The type signature of an [`OpKind`], declared beside the op in `op_table!`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signature {
    /// Leaf node (`Var`, `Const`, `Buffer`, `Uniform`, `Param`): sort comes from
    /// the leaf payload itself, not from an operation signature.
    Leaf,
    /// Fixed operand sorts and fixed result sort.
    Fixed {
        /// Expected sort for each operand.
        params: &'static [Sort],
        /// Result sort.
        ret: Sort,
    },
    /// `If`: `Mask × S × S → S` for any lane sort `S ∈ {Real, Int, Mask}`.
    Choice,
    /// `BitAnd` / `BitOr`: `S × S → S` for `S ∈ {Mask, Int}`.
    Bitwise,
    /// `Dwrt`: `S × Real → Real` for any lane sort `S` (narrowed to `Real × Real → Real` in T5).
    Derivative,
    /// `Reduce` / `Fold`: `[init: S, step: S, lo?: Real, hi?: Real] → S`.
    Fold,
    /// `Tuple`: variadic product of its children → `Tuple`.
    Tuple,
}

impl Signature {
    const REAL1: Self = Self::Fixed {
        params: &[Sort::Real],
        ret: Sort::Real,
    };
    const REAL2: Self = Self::Fixed {
        params: &[Sort::Real, Sort::Real],
        ret: Sort::Real,
    };
    const REAL3: Self = Self::Fixed {
        params: &[Sort::Real, Sort::Real, Sort::Real],
        ret: Sort::Real,
    };
    const CMP: Self = Self::Fixed {
        params: &[Sort::Real, Sort::Real],
        ret: Sort::Mask,
    };
    const REAL_TO_INT: Self = Self::Fixed {
        params: &[Sort::Real],
        ret: Sort::Int,
    };
    const INT_TO_REAL: Self = Self::Fixed {
        params: &[Sort::Int],
        ret: Sort::Real,
    };
    const INT1: Self = Self::Fixed {
        params: &[Sort::Int],
        ret: Sort::Int,
    };
    const INT2: Self = Self::Fixed {
        params: &[Sort::Int, Sort::Int],
        ret: Sort::Int,
    };
    const INT3: Self = Self::Fixed {
        params: &[Sort::Int, Sort::Int, Sort::Int],
        ret: Sort::Int,
    };
    const SHIFT: Self = Self::Fixed {
        params: &[Sort::Int, Sort::Real],
        ret: Sort::Int,
    };
    const GATHER: Self = Self::Fixed {
        params: &[Sort::Buffer, Sort::Real, Sort::Real],
        ret: Sort::Real,
    };
    const RAW_GATHER: Self = Self::Fixed {
        params: &[Sort::Buffer, Sort::Real],
        ret: Sort::Real,
    };
    const LOOKUP: Self = Self::Fixed {
        params: &[Sort::Buffer, Sort::Real, Sort::Int],
        ret: Sort::Int,
    };

    /// Check `operands` against this signature and compute the result sort.
    ///
    /// A `None` element in `operands` represents an unconstrained fold binder
    /// (`Var(i >= REDUCE_BINDER_BASE)` or `Placeholder`) whose sort is fixed by
    /// its enclosing `Fold`. Returns `Ok(None)` only when a polymorphic op's
    /// result sort is still unconstrained (every polymorphic operand is a binder).
    ///
    /// # Errors
    ///
    /// Returns [`TypeError`] naming the op, operand position, supplied sort,
    /// and expected sort when any operand disagrees with the signature.
    pub fn check(self, op: OpKind, operands: &[Option<Sort>]) -> Result<Option<Sort>, TypeError> {
        match self {
            Self::Leaf => Err(TypeError {
                op,
                operand: None,
                got: None,
                want: ExpectedSort::Arity(0),
            }),
            Self::Fixed { params, ret } => {
                if operands.len() != params.len() {
                    return Err(TypeError {
                        op,
                        operand: None,
                        got: None,
                        want: ExpectedSort::Arity(params.len()),
                    });
                }
                for (i, (&got, &want)) in operands.iter().zip(params.iter()).enumerate() {
                    if let Some(g) = got
                        && g != want
                    {
                        return Err(TypeError {
                            op,
                            operand: Some(i),
                            got: Some(g),
                            want: ExpectedSort::Exact(want),
                        });
                    }
                }
                Ok(Some(ret))
            }
            Self::Choice => {
                if operands.len() != 3 {
                    return Err(TypeError {
                        op,
                        operand: None,
                        got: None,
                        want: ExpectedSort::Arity(3),
                    });
                }
                if let Some(g) = operands[0]
                    && g != Sort::Mask
                {
                    return Err(TypeError {
                        op,
                        operand: Some(0),
                        got: Some(g),
                        want: ExpectedSort::Exact(Sort::Mask),
                    });
                }
                if let Some(a) = operands[1]
                    && !a.is_lane()
                {
                    return Err(TypeError {
                        op,
                        operand: Some(1),
                        got: Some(a),
                        want: ExpectedSort::Lane,
                    });
                }
                if let Some(b) = operands[2]
                    && !b.is_lane()
                {
                    return Err(TypeError {
                        op,
                        operand: Some(2),
                        got: Some(b),
                        want: ExpectedSort::Lane,
                    });
                }
                match (operands[1], operands[2]) {
                    (Some(a), Some(b)) if a != b => Err(TypeError {
                        op,
                        operand: Some(2),
                        got: Some(b),
                        want: ExpectedSort::Exact(a),
                    }),
                    (a, b) => Ok(a.or(b)),
                }
            }
            Self::Bitwise => {
                if operands.len() != 2 {
                    return Err(TypeError {
                        op,
                        operand: None,
                        got: None,
                        want: ExpectedSort::Arity(2),
                    });
                }
                for (i, &got) in operands.iter().enumerate() {
                    if let Some(g) = got
                        && !g.is_bitwise()
                    {
                        return Err(TypeError {
                            op,
                            operand: Some(i),
                            got: Some(g),
                            want: ExpectedSort::Bitwise,
                        });
                    }
                }
                match (operands[0], operands[1]) {
                    (Some(a), Some(b)) if a != b => Err(TypeError {
                        op,
                        operand: Some(1),
                        got: Some(b),
                        want: ExpectedSort::Exact(a),
                    }),
                    (a, b) => Ok(a.or(b)),
                }
            }
            Self::Derivative => {
                if operands.len() != 2 {
                    return Err(TypeError {
                        op,
                        operand: None,
                        got: None,
                        want: ExpectedSort::Arity(2),
                    });
                }
                if let Some(g) = operands[0]
                    && !g.is_lane()
                {
                    return Err(TypeError {
                        op,
                        operand: Some(0),
                        got: Some(g),
                        want: ExpectedSort::Lane,
                    });
                }
                if let Some(g) = operands[1]
                    && g != Sort::Real
                {
                    return Err(TypeError {
                        op,
                        operand: Some(1),
                        got: Some(g),
                        want: ExpectedSort::Exact(Sort::Real),
                    });
                }
                Ok(Some(Sort::Real))
            }
            Self::Fold => {
                if !(2..=4).contains(&operands.len()) {
                    return Err(TypeError {
                        op,
                        operand: None,
                        got: None,
                        want: ExpectedSort::Arity(2),
                    });
                }
                if let Some(a) = operands[0]
                    && !a.is_lane()
                {
                    return Err(TypeError {
                        op,
                        operand: Some(0),
                        got: Some(a),
                        want: ExpectedSort::Lane,
                    });
                }
                if let Some(b) = operands[1]
                    && !b.is_lane()
                {
                    return Err(TypeError {
                        op,
                        operand: Some(1),
                        got: Some(b),
                        want: ExpectedSort::Lane,
                    });
                }
                if let (Some(a), Some(b)) = (operands[0], operands[1])
                    && a != b
                {
                    return Err(TypeError {
                        op,
                        operand: Some(1),
                        got: Some(b),
                        want: ExpectedSort::Exact(a),
                    });
                }
                for (i, &bound) in operands.iter().enumerate().skip(2) {
                    if let Some(g) = bound
                        && g != Sort::Real
                    {
                        return Err(TypeError {
                            op,
                            operand: Some(i),
                            got: Some(g),
                            want: ExpectedSort::Exact(Sort::Real),
                        });
                    }
                }
                Ok(operands[0].or(operands[1]))
            }
            Self::Tuple => Ok(Some(Sort::Tuple)),
        }
    }
}

/// The op table: the single place an operation is declared.
///
/// The enum, the roster, the count and both directions of the numbering are
/// all generated from this one list, so they cannot disagree and none of them
/// can be forgotten. Adding an operation is adding a line here; there is no
/// second place to update and therefore no second place to get wrong.
///
/// A macro rather than four declarations kept in step by a check, because a
/// check can only visit the variants something hands it: a variant missing
/// from the roster is exactly the one it never sees, and its absence is
/// therefore invisible. Generating all four removes that possibility instead
/// of testing for it.
///
/// The designs this replaced, and what each got wrong, are in
/// `docs/archive/designs/opkind-numbering-is-private.md` §4.
macro_rules! op_table {
    ($( $(#[$attr:meta])* $name:ident = $code:literal : $sig:expr, )+) => {
        /// Unified enumeration of all IR operations.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u8)]
        pub enum OpKind {
            $( $(#[$attr])* $name = $code, )+
        }

        impl OpKind {
            /// Total number of operations.
            ///
            /// Generated from the table, so it grows with it.
            pub(crate) const COUNT: usize = [$( stringify!($name), )+].len();

            /// Every op, in [`OpKind::index`] order.
            ///
            /// Generated from the table; [`OpKind::all`] is the public way in.
            pub(crate) const ALL: [Self; Self::COUNT] = [$( Self::$name, )+];

            /// This op's slot number — the subscript [`OpMap`] uses, and
            /// nothing else.
            ///
            /// Crate-private on purpose. It is not an opcode, not a wire byte,
            /// and carries no promise outside: it exists so a per-op table has
            /// somewhere to put things. Code that needs an op in bytes wants
            /// [`OpKind::marshal`], whose encoding this crate may change.
            #[inline]
            #[must_use]
            pub(crate) const fn index(self) -> usize {
                match self { $( Self::$name => $code, )+ }
            }

            /// Inverse of [`OpKind::index`]. `None` for any integer that names
            /// no op — no `unsafe`, so an unnamed integer cannot be conjured
            /// into a variant that does not exist.
            #[must_use]
            pub(crate) const fn from_index(idx: usize) -> Option<Self> {
                match idx { $( $code => Some(Self::$name), )+ _ => None }
            }

            /// This op's Rust variant identifier — [`OpKind::MulAdd`]'s is
            /// `"MulAdd"`.
            ///
            /// Distinct from [`OpKind::name`], which is the DSL spelling
            /// (`"mul_add"`). A code generator wants the identifier: emitting
            /// the path `OpKind::#variant` is checked by the compiler at the
            /// expansion's use site, where emitting a `from_name` call would
            /// defer a typo to a runtime `expect` inside generated code.
            ///
            /// Generated from the table like everything else here, so an op
            /// cannot be added without one — which is the point. The
            /// hand-written match this replaced lived in
            /// `pixelflow-compiler`, covered 40 of the 50 ops, and closed
            /// with `_ => panic!("Unsupported OpKind for JIT")`.
            #[must_use]
            pub const fn variant_name(self) -> &'static str {
                match self { $( Self::$name => stringify!($name), )+ }
            }

            /// This op's type signature, declared beside the op in `op_table!`.
            ///
            /// Generated from the table, so an op cannot be added without one.
            #[inline]
            #[must_use]
            pub const fn signature(self) -> Signature {
                match self { $( Self::$name => $sig, )+ }
            }
        }
    };
}

op_table! {
    // --- Basic Arithmetic ---
    Var = 0 : Signature::Leaf,
    Const = 1 : Signature::Leaf,
    Add = 2 : Signature::REAL2,
    Sub = 3 : Signature::REAL2,
    Mul = 4 : Signature::REAL2,
    Div = 5 : Signature::REAL2,
    Neg = 6 : Signature::REAL1,
    Sqrt = 7 : Signature::REAL1,
    Rsqrt = 8 : Signature::REAL1,
    Abs = 9 : Signature::REAL1,
    Min = 10 : Signature::REAL2,
    Max = 11 : Signature::REAL2,
    MulAdd = 12 : Signature::REAL3,

    // --- Extended Math ---
    Recip = 13 : Signature::REAL1,
    Floor = 14 : Signature::REAL1,
    Ceil = 15 : Signature::REAL1,
    Round = 16 : Signature::REAL1,

    // --- Trigonometry ---
    Sin = 17 : Signature::REAL1,
    Cos = 18 : Signature::REAL1,
    Tan = 19 : Signature::REAL1,
    Asin = 20 : Signature::REAL1,
    Acos = 21 : Signature::REAL1,
    Atan = 22 : Signature::REAL1,
    Atan2 = 23 : Signature::REAL2,

    // --- Exponentials ---
    Exp = 24 : Signature::REAL1,
    Exp2 = 25 : Signature::REAL1,
    Ln = 26 : Signature::REAL1,
    Log2 = 27 : Signature::REAL1,
    Log10 = 28 : Signature::REAL1,
    Pow = 29 : Signature::REAL2,

    // --- Comparison ---
    Lt = 30 : Signature::CMP,
    Le = 31 : Signature::CMP,
    Gt = 32 : Signature::CMP,
    Ge = 33 : Signature::CMP,
    Eq = 34 : Signature::CMP,
    Ne = 35 : Signature::CMP,

    // --- Control Flow ---
    /// `If(m, a, b)` is `if m then a else b`: two live cases, so it is
    /// dispatch, not a fold — everything downstream carries both arms. A
    /// batch whose mask is uniform takes one arm, and that is a jump; only
    /// a mask that varies by lane blends, and the bitwise blend is the
    /// fallback for that one case, not the definition. It was named
    /// `Select` until docs/language/2026-09-25-the-language-is-kernel.md D18:
    /// that name hid the `if`, and the emitter built on the misreading —
    /// blend by default, a branch bought per node in `emit/guards.rs` —
    /// cost 73% of a glyph bake.
    If = 36 : Signature::Choice,

    // --- Structure ---
    Tuple = 37 : Signature::Tuple,

    // --- Bit manipulation (integer-domain primitives) ---
    // These let exp/ln/log lower to arithmetic: each maps 1:1 to a single
    // hardware instruction. A lane is read as an i32 where noted; the
    // reinterpretation that gets it there is an op of its own, `Bits`, and
    // `Float` is the one back (codes 52 and 53 below).
    /// Truncate f32 lanes to i32 (`cvttps2dq` / `fcvtzs`): a *conversion*,
    /// which changes the bits. The reinterpretation is [`OpKind::Bits`].
    TruncToInt = 38 : Signature::REAL_TO_INT,
    /// Convert i32 lanes to f32 (`cvtdq2ps` / `scvtf`): a *conversion*,
    /// which changes the bits. The reinterpretation is [`OpKind::Float`].
    IntToFloat = 39 : Signature::INT_TO_REAL,
    /// Integer (i32) lane-wise add (`paddd` / `add .4s`).
    IAdd = 40 : Signature::INT2,
    /// Logical shift-left of i32 lanes; RHS is a `Const` shift amount.
    Shl = 41 : Signature::SHIFT,
    /// Logical shift-right of i32 lanes; RHS is a `Const` shift amount.
    Shr = 42 : Signature::SHIFT,
    /// Bitwise AND of lane bit patterns (`andps` / `and`).
    BitAnd = 43 : Signature::Bitwise,
    /// Bitwise OR of lane bit patterns (`orps` / `orr`).
    BitOr = 44 : Signature::Bitwise,

    // --- Differentiation ---
    /// Symbolic derivative `∂(child0)/∂(var)` where `child1` is a `Const` whose
    /// value is the variable index (0=X, 1=Y, 2=Z, 3=W). The e-graph pushes
    /// `Dwrt` toward the leaves via the chain rule at optimization time;
    /// whatever survives (budget miss, unsupported op) falls to the runtime
    /// `lower_dwrt` pass, which either eliminates it or refuses to compile.
    /// It must never reach a backend.
    Dwrt = 45 : Signature::Derivative,

    // --- Bound memory (lattices) ---
    /// Buffer leaf: a slot referencing a `BufferDecl` in the arena's buffer
    /// table. The declared extents are static IR; the contents are bound at
    /// JIT-compile time. See `docs/archive/designs/KERNELS_AND_LATTICES.md`.
    Buffer = 46 : Signature::Leaf,
    /// Read a bound buffer: `Gather(buffer, x, y)` where `buffer` is a
    /// `Buffer` leaf. Semantics match `DiscreteManifold::eval`: floor the
    /// indices, clamp to the declared extents, gather row-major.
    Gather = 47 : Signature::GATHER,
    /// Primitive gather: `RawGather(buffer, index)` reads `buffer`'s contents
    /// at the already-computed linear lane `index` (truncated to int), with no
    /// floor/clamp/row-major math. `Gather` lowers to index arithmetic (built
    /// from existing ops) plus this primitive — the analogue of `raw_mul` under
    /// `mul`. The index is trusted to be in bounds (the lowering clamps it).
    RawGather = 48 : Signature::RAW_GATHER,

    // --- Reduction (lattice fold) ---
    /// Fold a body over a bounded domain: the kind of an
    /// `ExprData::Reduce(header)` node, whose children are `body`,
    /// then each bound that is a value. The monoid it folds under, the binder
    /// `body` reads through its `Var`, and the step are a
    /// [`Fold`](crate::ir::fold::Fold) in the node, and a known bound is the node's
    /// data too, not children — see `fold.rs` for the `Const`-child encoding
    /// it replaced. Legal through codegen, which emits a surviving fold as a
    /// loop (`passes::legalize_back` leaves every one standing).
    Reduce = 49 : Signature::Fold,

    // --- Uniforms (per-call scalars) ---
    /// Uniform leaf: a slot referencing a `UniformDecl` in the arena's
    /// uniform table. A scalar invariant across the lattice, supplied per
    /// call from a block; never folded, loaded once per call.
    Uniform = 50 : Signature::Leaf,

    /// An unbound scalar slot: a leaf with no value. It is never folded,
    /// matched by no rewrite rule, and its derivative is zero.
    ///
    /// No stage of compilation builds one: `kernel!` builds none, and what
    /// does is a test, or a reader that round-trips one (the training
    /// corpus's). The JIT emitter and the compiler's emission both panic on
    /// one. The e-graph holds one only under `Vocabulary::Templates`;
    /// `Vocabulary::Runtime` declines it.
    Param = 51 : Signature::Leaf,

    // --- Reinterpretation (Real ↔ Int, the same bits) ---
    /// Read a real lane's bits as an integer: `Bits : Real → Int`. The value
    /// is the same 32 bits in the same register, so it compiles to **zero
    /// instructions** on every backend — the node *is* its operand
    /// (`program/lower.rs` maps it to the operand's `ValueId`). It exists so
    /// that a reinterpretation is written down where it happens:
    /// `expand_log2` reads an exponent field out of `Bits(x)`, where it used
    /// to shift a real and say `// int lanes` in a comment. Not a conversion:
    /// [`OpKind::TruncToInt`] computes a different pattern.
    ///
    /// It folds a [`Lit::Real`] to the [`Lit::Int`] with the same bits.
    Bits = 52 : Signature::REAL_TO_INT,
    /// Read an integer lane's bits as a real: `Float : Int → Real`, the
    /// inverse of [`OpKind::Bits`], and like it zero instructions: the node is
    /// its operand. `expand_exp2` builds `2^k` as `Float((k + 127) << 23)`.
    /// Not a conversion: [`OpKind::IntToFloat`] computes a different pattern.
    /// It folds a [`Lit::Int`] to the [`Lit::Real`] with the same bits.
    Float = 53 : Signature::INT_TO_REAL,

    // --- Word arithmetic ---
    // On a 32-bit word: exact, total and the same on every target, for every
    // pattern of either operand. `IAdd`, `BitAnd`, `BitOr` and the logical
    // shifts above are the rest of the set.
    /// Bitwise exclusive or of two words or two masks.
    BitXor = 54 : Signature::Bitwise,
    /// `a - b`, wrapping: the low 32 bits of the difference.
    ISub = 55 : Signature::INT2,
    /// `a * b`, wrapping: the low 32 bits of the product, which are the same
    /// whether the operands are read as signed or unsigned.
    IMul = 56 : Signature::INT2,
    /// The lesser of two words read as `i32`.
    IMin = 57 : Signature::INT2,
    /// The greater of two words read as `i32`.
    IMax = 58 : Signature::INT2,
    /// Arithmetic shift-right: `floor(i32 / 2^count)`, the sign bit shifted in.
    /// RHS is a `Const` shift amount, as for [`OpKind::Shr`].
    Sar = 59 : Signature::SHIFT,

    // --- Words as tables ---
    /// The number of bits set in a word, `0..=32`.
    Popcount = 60 : Signature::INT1,
    /// `Lookup(buffer, row, x)`: a sixteen-entry byte table applied to each
    /// byte of a word. Byte `k` of the result is byte `x_k & 15` of the
    /// table's row `row`, where a row is four words read as sixteen
    /// little-endian bytes. `buffer` is a `Buffer` leaf four words wide; `row`
    /// is a real, floored and clamped to the buffer's rows as `Gather`'s `y`
    /// is. The table is an operand, so a bound one is replaced per call.
    Lookup = 61 : Signature::LOOKUP,
    /// The legalized `Lookup`, as `RawGather` is to `Gather`:
    /// `RawLookup(buffer, word, x)` reads the sixteen bytes that start at the
    /// already-clamped word index `word` (a real, truncated), and byte `k` of
    /// the result is byte `x_k` of them. Its domain is a word whose every byte
    /// is below sixteen; its one builder, `passes::legalize_back`, masks `x`
    /// with `0x0f0f0f0f` first, so no other word reaches it.
    RawLookup = 62 : Signature::LOOKUP,

    // --- Costs: unsigned words that saturate ---
    // `min` and `+` on `0..=2^32 - 1`, a commutative semiring. Neither wraps
    // and neither reads a sign, so a sum too large to hold compares as the
    // greatest cost and never as a small one.
    /// `min(a + b, 2^32 - 1)` over the integers, both words unsigned.
    UAddSat = 63 : Signature::INT2,
    /// The lesser of two words read as `u32`.
    UMin = 64 : Signature::INT2,

    // --- Bit matrices ---
    // `(m0, m1, x)`: an 8×8 matrix of bits applied to each byte of a word, a
    // byte being a vector of eight bits. Byte `c` of the eight bytes of
    // `(m0, m1)`, `m0` first and each word least significant byte first, is
    // column `c`; bit `r` of that byte, of weight `2^r`, is the entry in row
    // `r`. So column `c` is what the matrix makes of the byte `1 << c`. The
    // matrix is two operands like any other: it may be constant, bound per
    // call, or differ from lane to lane.
    /// Byte `k` is the exclusive or of the columns `c` whose bit is set in
    /// byte `k` of `x`: the product over GF(2). Two terms that agree cancel.
    BitMatXor = 65 : Signature::INT3,
    /// Byte `k` is the or of the columns `c` whose bit is set in byte `k` of
    /// `x`: the product over the Boolean semiring. Nothing cancels, so it is
    /// the one that follows paths in a graph.
    BitMatOr = 66 : Signature::INT3,
    /// Fused negative multiply-add: `NegMulAdd(a, b, c) = c - a * b`.
    ///
    /// Rounds once on native FMA targets (`vfnmadd{132,213,231}ps` on
    /// AVX2/AVX-512, `FMLS` on NEON, and `fma(-(a), b, c)` in Metal).
    /// WGSL `fma(-(a), b, c)` and WebAssembly Relaxed SIMD
    /// (`f32x4.relaxed_nmadd`) are each permitted by their specs to round
    /// either once or twice depending on host hardware, and portable Wasm
    /// SIMD128 baseline lowers to `f32x4.mul` + `f32x4.sub` (two roundings)
    /// — the same precision contract as [`Self::MulAdd`]. Emitted by
    /// `NegFmaFusion` and lowering.
    NegMulAdd = 67 : Signature::REAL3,
    /// Signed 4-byte dot product accumulated into a 32-bit word:
    /// `IDot(acc, a, b) = acc + sum_{k=0..4} (a_k as i8 as i32) * (b_k as i8 as i32)`.
    /// Native on ARM `FEAT_DotProd` (`SDOT`); emulated in word arithmetic elsewhere.
    IDot = 68 : Signature::INT3,
    /// Unsigned 4-byte dot product accumulated into a 32-bit word:
    /// `UDot(acc, a, b) = acc + sum_{k=0..4} (a_k as u8 as i32) * (b_k as u8 as i32)`.
    /// Native on ARM `FEAT_DotProd` (`UDOT`); emulated in word arithmetic elsewhere.
    UDot = 69 : Signature::INT3,
    /// Mixed unsigned×signed 4-byte dot product accumulated into a 32-bit word:
    /// `UIDot(acc, a, b) = acc + sum_{k=0..4} (a_k as u8 as i32) * (b_k as i8 as i32)`.
    /// No target has an instruction for it yet: one with `IDot` gets two of
    /// those (`passes::MixedDot::ThroughSigned`), every other word arithmetic.
    UIDot = 70 : Signature::INT3,

    // --- Absolute-value fusions ---
    // Each is its meaning ([`OpKind::meaning`]) as one op, offered by a
    // rewrite rule and priced per target: one instruction on aarch64, the
    // meaning's own instructions everywhere else.
    /// Absolute difference: `AbsDiff(a, b) = |a - b|` (`FABD` on aarch64).
    AbsDiff = 71 : Signature::REAL2,
    /// `AbsLt(a, b) = |a| < |b|`: a mask, ordered like [`Self::Lt`], so false
    /// for a NaN on every target (`FACGT` with its operands swapped on
    /// aarch64).
    AbsLt = 72 : Signature::CMP,
    /// `AbsLe(a, b) = |a| <= |b|`: a mask, ordered like [`Self::Le`]
    /// (`FACGE` with its operands swapped on aarch64).
    AbsLe = 73 : Signature::CMP,
    /// `AbsGt(a, b) = |a| > |b|`: a mask. A NaN operand answers as
    /// [`Self::Gt`]'s does on the same target: true on x86, false on aarch64
    /// (`FACGT`).
    AbsGt = 74 : Signature::CMP,
    /// `AbsGe(a, b) = |a| >= |b|`: a mask, with [`Self::Ge`]'s answer for a
    /// NaN on the same target (`FACGE` on aarch64).
    AbsGe = 75 : Signature::CMP,
}

/// One primitive step in a compound [`OpKind`]'s algebraic meaning.
///
/// Operand slots `< arity` name the compound op's own arguments; slots
/// `>= arity` name outputs of earlier steps in the same [`OpMeaning`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MeaningStep {
    Unary { op: OpKind, arg: usize },
    Binary { op: OpKind, lhs: usize, rhs: usize },
}

impl MeaningStep {
    const fn op(self) -> OpKind {
        match self {
            Self::Unary { op, .. } | Self::Binary { op, .. } => op,
        }
    }
}

/// Pure-data algebraic meaning of a compound [`OpKind`], for reasoning passes.
///
/// States once what a fused op computes in terms of primitive unary and
/// binary ops — `MulAdd(a, b, c) = Add(Mul(a, b), c)`,
/// `NegMulAdd(a, b, c) = Sub(c, Mul(a, b))`, `AbsDiff(a, b) = Abs(Sub(a, b))`
/// and `AbsGt(a, b) = Gt(Abs(a), Abs(b))` with its three siblings — so
/// analyses, interval evaluators, and algebraic transfer functions read one
/// definition instead of hand-spelling each fused op.
///
/// Strictly for **reasoning**: lowering and emission never split an
/// already-selected compound op back into its constituent steps (doing so
/// would change rounding and undo e-graph selection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpMeaning {
    arity: usize,
    steps: &'static [MeaningStep],
}

impl OpMeaning {
    /// True if every primitive operation in this definition satisfies `pred`.
    #[inline]
    #[must_use]
    pub fn all_ops(self, mut pred: impl FnMut(OpKind) -> bool) -> bool {
        self.steps.iter().all(|step| pred(step.op()))
    }

    /// What this meaning's steps cost together under `prices`: the price of
    /// the compound op on a target that has no instruction for it and emits
    /// the steps.
    pub(crate) const fn steps_price(self, prices: &OpMap<usize>) -> usize {
        let mut total = 0;
        let mut i = 0;
        while i < self.steps.len() {
            total += prices.get(self.steps[i].op());
            i += 1;
        }
        total
    }

    /// Evaluate this compound op's algebraic meaning in any domain whose
    /// primitive operations are given by `unary` and `binary`.
    ///
    /// `input(i)` supplies the domain value for operand `i` (`0..arity`).
    /// Returns `None` if any input or primitive step returns `None`: a domain
    /// with no reading of a step's op has none of the compound op either.
    #[inline]
    pub fn eval<T: Clone>(
        self,
        mut input: impl FnMut(usize) -> Option<T>,
        mut unary: impl FnMut(OpKind, T) -> Option<T>,
        mut binary: impl FnMut(OpKind, T, T) -> Option<T>,
    ) -> Option<T> {
        const MAX_SLOTS: usize = 8;
        debug_assert!(self.arity + self.steps.len() <= MAX_SLOTS);
        let mut slots: [Option<T>; MAX_SLOTS] = [const { None }; MAX_SLOTS];
        for (i, slot) in slots.iter_mut().enumerate().take(self.arity) {
            *slot = Some(input(i)?);
        }
        let mut next = self.arity;
        for &step in self.steps {
            let value = match step {
                MeaningStep::Unary { op, arg } => unary(op, slots[arg].clone()?)?,
                MeaningStep::Binary { op, lhs, rhs } => {
                    binary(op, slots[lhs].clone()?, slots[rhs].clone()?)?
                }
            };
            slots[next] = Some(value);
            next += 1;
        }
        slots[next - 1].take()
    }
}

impl OpKind {
    /// Algebraic meaning of a fused compound op in terms of primitive ops,
    /// for reasoning passes (`None` for primitive ops).
    ///
    /// - `MulAdd(a, b, c)` → `Add(Mul(a, b), c)`
    /// - `NegMulAdd(a, b, c)` → `Sub(c, Mul(a, b))`
    /// - `AbsDiff(a, b)` → `Abs(Sub(a, b))`
    /// - `AbsLt(a, b)` → `Lt(Abs(a), Abs(b))`, and likewise `AbsLe`/`Le`,
    ///   `AbsGt`/`Gt`, `AbsGe`/`Ge`
    ///
    /// Strictly for analysis/reasoning — never used to split an already-selected
    /// fused op during lowering or emission.
    #[inline]
    #[must_use]
    pub const fn meaning(self) -> Option<OpMeaning> {
        const MUL_ADD: [MeaningStep; 2] = [
            MeaningStep::Binary {
                op: OpKind::Mul,
                lhs: 0,
                rhs: 1,
            },
            MeaningStep::Binary {
                op: OpKind::Add,
                lhs: 3,
                rhs: 2,
            },
        ];
        const NEG_MUL_ADD: [MeaningStep; 2] = [
            MeaningStep::Binary {
                op: OpKind::Mul,
                lhs: 0,
                rhs: 1,
            },
            MeaningStep::Binary {
                op: OpKind::Sub,
                lhs: 2,
                rhs: 3,
            },
        ];
        const ABS_DIFF: [MeaningStep; 2] = [
            MeaningStep::Binary {
                op: OpKind::Sub,
                lhs: 0,
                rhs: 1,
            },
            MeaningStep::Unary {
                op: OpKind::Abs,
                arg: 2,
            },
        ];
        /// `compare(Abs(a), Abs(b))`.
        const fn abs_compare(compare: OpKind) -> [MeaningStep; 3] {
            [
                MeaningStep::Unary {
                    op: OpKind::Abs,
                    arg: 0,
                },
                MeaningStep::Unary {
                    op: OpKind::Abs,
                    arg: 1,
                },
                MeaningStep::Binary {
                    op: compare,
                    lhs: 2,
                    rhs: 3,
                },
            ]
        }
        const ABS_LT: [MeaningStep; 3] = abs_compare(OpKind::Lt);
        const ABS_LE: [MeaningStep; 3] = abs_compare(OpKind::Le);
        const ABS_GT: [MeaningStep; 3] = abs_compare(OpKind::Gt);
        const ABS_GE: [MeaningStep; 3] = abs_compare(OpKind::Ge);
        const fn binary(steps: &'static [MeaningStep]) -> Option<OpMeaning> {
            Some(OpMeaning { arity: 2, steps })
        }
        match self {
            Self::MulAdd => Some(OpMeaning {
                arity: 3,
                steps: &MUL_ADD,
            }),
            Self::NegMulAdd => Some(OpMeaning {
                arity: 3,
                steps: &NEG_MUL_ADD,
            }),
            Self::AbsDiff => binary(&ABS_DIFF),
            Self::AbsLt => binary(&ABS_LT),
            Self::AbsLe => binary(&ABS_LE),
            Self::AbsGt => binary(&ABS_GT),
            Self::AbsGe => binary(&ABS_GE),
            _ => None,
        }
    }

    /// Monoid identity for an op usable as a reduction combiner
    /// (`Add`→0, `Mul`→1, `Min`→+∞, `Max`→−∞, `BitOr`→false, `BitAnd`→true,
    /// and on words `IAdd`, `BitXor` and `UAddSat`→0, `UMin`→`2^32 - 1`).
    /// `None` if `self` is not a valid combiner.
    #[must_use]
    pub(crate) const fn monoid_identity(self) -> Option<Lit> {
        match self {
            Self::Add => Some(Lit::Real(0.0)),
            Self::Mul => Some(Lit::Real(1.0)),
            Self::Min => Some(Lit::Real(f32::INFINITY)),
            Self::Max => Some(Lit::Real(f32::NEG_INFINITY)),
            // Mask monoids — the existential and universal quantifiers over a
            // bounded domain. Their identities are masks, which every backend
            // tabulates as the all-clear and all-set lanes.
            Self::BitOr => Some(Lit::Mask(false)),
            Self::BitAnd => Some(Lit::Mask(true)),
            // The word monoids. Two's complement addition is associative
            // because it wraps, where `Add` on reals is only nearly so.
            Self::IAdd | Self::BitXor | Self::UAddSat => Some(Lit::Int(0)),
            Self::UMin => Some(Lit::Int(-1)),
            _ => None,
        }
    }

    /// Whether folding this op on `args` would bake in a **platform-specific**
    /// answer.
    ///
    /// The FP contract (AGENTS.md, "Floating point at the edges") is hardware
    /// semantics — but the hardwares disagree in specific places, so for these
    /// (op, operand) combinations the language promises nothing:
    ///
    /// - `Min`/`Max` with a NaN operand: x86 `minps`/`maxps` compute
    ///   `(a OP b) ? a : b`, yielding the SECOND operand; aarch64 `FMIN`/`FMAX`
    ///   propagate the NaN. `min(NaN, 1.0)` is `1.0` on x86, `NaN` on aarch64.
    /// - `Min`/`Max` on **opposite-signed zeros**: the same operand-order rule
    ///   returns the second zero on x86 (since `-0.0 < 0.0` is false), while
    ///   `FMIN` selects `-0.0` and `FMAX` selects `+0.0`. `==` cannot see this
    ///   — `-0.0 == 0.0` — but `1.0 / x` turns it into `+inf` vs `-inf`.
    /// - `Gt`/`Ge` with a NaN operand: x86 uses the unordered predicates
    ///   (imm8 6/5), TRUE for NaN; aarch64 `FCMGT`/`FCMGE` are ordered, FALSE.
    ///   `AbsGt`/`AbsGe` are those two on magnitudes and diverge the same way
    ///   (`FACGT`/`FACGE` are ordered). `AbsLt`/`AbsLe` and `AbsDiff` have one
    ///   answer everywhere.
    /// - `Recip`/`Rsqrt` **always**. Both x86 tiers divide one by the operand
    ///   or its square root. NEON refines a hardware estimate. Equality
    ///   with the host folder is never guaranteed across targets.
    ///
    /// Note that `MulAdd` and `NegMulAdd` are **not** refused by this
    /// predicate: one rounding versus two is precision within the documented
    /// tolerance, not an unpromised edge divergence. Native x86-64
    /// (`vfmadd`/`vfnmadd`) and aarch64 (`FMLA`/`FMLS`) round once (matching
    /// the folder's `libm::fmaf`), Wasm Baseline (`f32x4.mul` +
    /// `f32x4.add`/`f32x4.sub`) rounds twice, and Wasm Relaxed
    /// (`f32x4.relaxed_madd`/`f32x4.relaxed_nmadd`, like WGSL `fma`) may round
    /// once or twice per spec depending on host hardware.
    /// `mul_add(1.0000001, 4097.0, 4097.0)` is `8194.001` with one rounding
    /// and `8194.0` with two.
    ///
    /// `Round` is not refused either, at a tie or anywhere else. Every target
    /// rounds to nearest with ties to even and keeps the sign of a zero
    /// (`vroundps` imm 0x00, `FRINTN`, `f32x4.nearest`, Metal `rint`, WGSL
    /// `round`), which is what the folder computes (`libm::rintf`).
    ///
    /// NaN and signed-zero blending costs extra instructions, so unifying any
    /// of the rows above would spend hot-path work on cases the language does
    /// not promise.
    ///
    /// **Why a fold in particular must decline:** constant folding happens on
    /// the BUILD host at macro-expansion time, but the constant it produces
    /// executes on the TARGET. Folding one of these bakes the build machine's
    /// arithmetic into a binary that may run somewhere computing differently —
    /// so this is not merely an optimized-vs-unoptimized discrepancy.
    ///
    /// `eval_unary`/`eval_binary` still return a value for these; it is this
    /// build's behavior and no promise about any other.
    #[must_use]
    pub fn fold_is_platform_specific(self, args: &[f32]) -> bool {
        match self {
            Self::Min | Self::Max => match args {
                // Equal but distinguishable is exactly ±0.0: x86 picks by
                // operand order, ARM by sign.
                [a, b] => a.is_nan() || b.is_nan() || (a == b && a.to_bits() != b.to_bits()),
                _ => false,
            },
            // `AbsGt`/`AbsGe` are `Gt`/`Ge` of two magnitudes, and a NaN's
            // magnitude is a NaN: unordered `vcmpps` on x86, ordered
            // `FACGT`/`FACGE` on aarch64.
            Self::Gt | Self::Ge | Self::AbsGt | Self::AbsGe => args.iter().any(|a| a.is_nan()),
            // A build host cannot replace a target's estimate with an
            // exact quotient even when the host emitter would divide.
            Self::Recip | Self::Rsqrt => true,
            // An invalid float->int conversion diverges in exactly two
            // places, and only two. x86 `cvttps2dq` yields the "integer
            // indefinite" 0x8000_0000 for every invalid input; aarch64
            // `FCVTZS` saturates to the destination's min/max with NaN going
            // to 0; and Rust's `as i32`, which `eval_unary` uses, saturates
            // like aarch64. So:
            //
            //   NaN        x86 -> i32::MIN,  aarch64 -> 0          DIVERGES
            //   x >= 2^31  x86 -> i32::MIN,  aarch64 -> i32::MAX   DIVERGES
            //   x < -2^31  x86 -> i32::MIN,  aarch64 -> i32::MIN   agrees
            //   -inf       x86 -> i32::MIN,  aarch64 -> i32::MIN   agrees
            //
            // The negative overflow direction agrees by arithmetic accident:
            // the integer-indefinite pattern IS i32::MIN, which is also what
            // saturation produces there. Refusing it too would cost ~19% of
            // the f32 space for nothing, so the predicate names the two real
            // cases rather than the convenient superset `!is_finite()`.
            //
            // The limit is 2^31 rather than `i32::MAX as f32`, because that
            // cast rounds UP to 2^31 and would admit values above the range.
            Self::TruncToInt => match args {
                [x] => {
                    const I32_LIMIT: f32 = 2_147_483_648.0; // 2^31
                    x.is_nan() || *x >= I32_LIMIT
                }
                _ => false,
            },

            // A count outside `0..WORD_BITS`, or a non-integral one, has
            // no one answer: x86 (V)PSLLD/(V)PSRLD zero the whole destination
            // for any count > 31 where (V)PSRAD fills it with the sign (Intel
            // SDM); and aarch64's immediate encoding silently changes
            // ELEMENT SIZE — `emit_shl` computes `immh:immb = shift + 32`, so
            // at shift >= 32 `immh` becomes `1xxx`, which decodes as `.2D`
            // and shifts bits across the 32-bit lane boundary. A non-integral
            // count is refused for the same reason: the tiers disagree on how
            // to narrow it. The emitters assert the same range, so a refused
            // fold cannot be laundered into a bad encoding either. The arm
            // declines exactly what `ShiftCount::from_literal` refuses.
            Self::Shl | Self::Shr | Self::Sar => match args {
                [_, count] => ShiftCount::from_literal(*count).is_none(),
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether `self` is a valid reduction combiner (an associative monoid op
    /// with an identity).
    #[must_use]
    pub(crate) const fn is_monoid(self) -> bool {
        self.monoid_identity().is_some()
    }

    /// Every op, in [`OpKind::index`] order.
    ///
    /// Prefer this to walking `0..COUNT` and calling [`OpKind::from_index`] —
    /// that spelling is why the three ops sitting past the old discriminant
    /// gaps were never visited by any table-filling loop.
    pub fn all() -> impl Iterator<Item = Self> + Clone {
        Self::ALL.into_iter()
    }

    /// Whether a node of this operation may have `count` children: its own
    /// arity, or any count for `Tuple`, the one operation of variable arity
    /// (its [`Self::arity`] is 0). A node's arity view is its child count, so
    /// a two-child `Tuple` is read, written and rebuilt as a binary node.
    #[must_use]
    pub fn takes(self, count: usize) -> bool {
        self.arity() == count || self == Self::Tuple
    }

    /// Get the arity of the operation.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Var | Self::Const | Self::Tuple | Self::Buffer | Self::Uniform | Self::Param => 0,

            Self::Neg
            | Self::Sqrt
            | Self::Rsqrt
            | Self::Abs
            | Self::Recip
            | Self::Floor
            | Self::Ceil
            | Self::Round
            | Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::Asin
            | Self::Acos
            | Self::Atan
            | Self::Exp
            | Self::Exp2
            | Self::Ln
            | Self::Log2
            | Self::Log10
            | Self::TruncToInt
            | Self::IntToFloat
            | Self::Bits
            | Self::Float
            | Self::Popcount => 1,

            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Min
            | Self::Max
            | Self::Atan2
            | Self::Pow
            | Self::Lt
            | Self::Le
            | Self::Gt
            | Self::Ge
            | Self::Eq
            | Self::Ne
            | Self::IAdd
            | Self::Shl
            | Self::Shr
            | Self::BitAnd
            | Self::BitOr
            | Self::BitXor
            | Self::ISub
            | Self::IMul
            | Self::IMin
            | Self::IMax
            | Self::Sar
            | Self::UAddSat
            | Self::UMin
            | Self::Dwrt
            | Self::RawGather
            | Self::AbsDiff
            | Self::AbsLt
            | Self::AbsLe
            | Self::AbsGt
            | Self::AbsGe => 2,

            Self::MulAdd
            | Self::NegMulAdd
            | Self::If
            | Self::Gather
            | Self::Lookup
            | Self::RawLookup
            | Self::BitMatXor
            | Self::BitMatOr
            | Self::IDot
            | Self::UDot
            | Self::UIDot => 3,

            // The body. The algebra, the binder and a known bound are the
            // node's own metadata ([`FoldHeader`](crate::ir::FoldHeader)) rather
            // than `Const` children, so nothing that walks operands can reach
            // them. A bound that is a value is a further edge, counted by the
            // node's header (`FoldHeader::arity`), not by the op.
            Self::Reduce => 1,
        }
    }

    /// Get the display name of the operation.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Var => "var",
            Self::Const => "const",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Neg => "neg",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Abs => "abs",
            Self::Min => "min",
            Self::Max => "max",
            Self::MulAdd => "mul_add",
            Self::Recip => "recip",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Round => "round",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Asin => "asin",
            Self::Acos => "acos",
            Self::Atan => "atan",
            Self::Atan2 => "atan2",
            Self::Exp => "exp",
            Self::Exp2 => "exp2",
            Self::Ln => "ln",
            Self::Log2 => "log2",
            Self::Log10 => "log10",
            Self::Pow => "pow",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::Eq => "eq",
            Self::Ne => "ne",
            // Spelled as the `kernel!` method that lowers to it, which keeps its
            // name until Phase B of docs/language/2026-09-25-the-language-is-kernel.md
            // renames it `if`. This string is also what the training corpus
            // fingerprint, the arena's `Display` and `cost_by_name` carry, so
            // renaming the variant does not reach it. (`variant_name`, which
            // `kernel!`'s expansion spells `OpKind::` paths with, and the derived
            // `Debug`, which Guide datasets and checkpoints persist, did follow.)
            Self::If => "select",
            Self::Tuple => "tuple",
            Self::TruncToInt => "trunc_to_int",
            Self::IntToFloat => "int_to_float",
            Self::IAdd => "iadd",
            Self::Shl => "shl",
            Self::Shr => "shr",
            Self::BitAnd => "bitand",
            Self::BitOr => "bitor",
            Self::Dwrt => "dwrt",
            Self::Buffer => "buffer",
            Self::Gather => "gather",
            Self::RawGather => "raw_gather",
            Self::Reduce => "reduce",
            Self::Uniform => "uniform",
            Self::Param => "param",
            Self::Bits => "bits",
            Self::Float => "float",
            Self::BitXor => "bitxor",
            Self::ISub => "isub",
            Self::IMul => "imul",
            Self::IMin => "imin",
            Self::IMax => "imax",
            Self::Sar => "sar",
            Self::Popcount => "popcount",
            Self::Lookup => "lookup",
            Self::RawLookup => "raw_lookup",
            Self::UAddSat => "uaddsat",
            Self::UMin => "umin",
            Self::BitMatXor => "bitmat_xor",
            Self::BitMatOr => "bitmat_or",
            Self::NegMulAdd => "neg_mul_add",
            Self::IDot => "idot",
            Self::UDot => "udot",
            Self::UIDot => "uidot",
            Self::AbsDiff => "abs_diff",
            Self::AbsLt => "abs_lt",
            Self::AbsLe => "abs_le",
            Self::AbsGt => "abs_gt",
            Self::AbsGe => "abs_ge",
        }
    }

    /// Parse OpKind from its string name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "var" => Some(Self::Var),
            "const" => Some(Self::Const),
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "mul" => Some(Self::Mul),
            "div" => Some(Self::Div),
            "neg" => Some(Self::Neg),
            "sqrt" => Some(Self::Sqrt),
            "rsqrt" => Some(Self::Rsqrt),
            "abs" => Some(Self::Abs),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "mul_add" => Some(Self::MulAdd),
            "recip" => Some(Self::Recip),
            "floor" => Some(Self::Floor),
            "ceil" => Some(Self::Ceil),
            "round" => Some(Self::Round),
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "tan" => Some(Self::Tan),
            "asin" => Some(Self::Asin),
            "acos" => Some(Self::Acos),
            "atan" => Some(Self::Atan),
            "atan2" => Some(Self::Atan2),
            "exp" => Some(Self::Exp),
            "exp2" => Some(Self::Exp2),
            "ln" => Some(Self::Ln),
            "log2" => Some(Self::Log2),
            "log10" => Some(Self::Log10),
            "pow" | "powf" => Some(Self::Pow),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            "eq" => Some(Self::Eq),
            "ne" => Some(Self::Ne),
            // The method's spelling, and the persisted one — see `name`.
            "select" => Some(Self::If),
            "tuple" => Some(Self::Tuple),
            "trunc_to_int" => Some(Self::TruncToInt),
            "int_to_float" => Some(Self::IntToFloat),
            "iadd" => Some(Self::IAdd),
            "shl" => Some(Self::Shl),
            "shr" => Some(Self::Shr),
            "bitand" => Some(Self::BitAnd),
            "bitor" => Some(Self::BitOr),
            "dwrt" => Some(Self::Dwrt),
            "buffer" => Some(Self::Buffer),
            "gather" => Some(Self::Gather),
            "raw_gather" => Some(Self::RawGather),
            "reduce" => Some(Self::Reduce),
            "uniform" => Some(Self::Uniform),
            "param" => Some(Self::Param),
            "bits" => Some(Self::Bits),
            "float" => Some(Self::Float),
            "bitxor" => Some(Self::BitXor),
            "isub" => Some(Self::ISub),
            "imul" => Some(Self::IMul),
            "imin" => Some(Self::IMin),
            "imax" => Some(Self::IMax),
            "sar" => Some(Self::Sar),
            "popcount" => Some(Self::Popcount),
            "lookup" => Some(Self::Lookup),
            "raw_lookup" => Some(Self::RawLookup),
            "uaddsat" => Some(Self::UAddSat),
            "umin" => Some(Self::UMin),
            "bitmat_xor" => Some(Self::BitMatXor),
            "bitmat_or" => Some(Self::BitMatOr),
            "neg_mul_add" => Some(Self::NegMulAdd),
            "idot" => Some(Self::IDot),
            "udot" => Some(Self::UDot),
            "uidot" => Some(Self::UIDot),
            "abs_diff" => Some(Self::AbsDiff),
            "abs_lt" => Some(Self::AbsLt),
            "abs_le" => Some(Self::AbsLe),
            "abs_gt" => Some(Self::AbsGt),
            "abs_ge" => Some(Self::AbsGe),
            _ => None,
        }
    }

    /// True for ops a kernel body may call as `.method(args)` — the surface
    /// set [`OpKind::from_method_call`] resolves into.
    ///
    /// Stricter than "not structural". The structural ops — leaves, memory,
    /// binders, and `Dwrt` — have no method spelling at all; beyond
    /// them, [`Self::Add`]/[`Self::Sub`]/[`Self::Mul`]/[`Self::Div`] are real
    /// ops but are spelled `+ - * /`, never `.add(y)`, and
    /// [`Self::TruncToInt`]/[`Self::IAdd`]/[`Self::Shl`]/[`Self::Shr`]/
    /// [`Self::BitAnd`]/[`Self::BitOr`]/[`Self::IntToFloat`]/[`Self::Bits`]/
    /// [`Self::Float`] and the word arithmetic after it
    /// ([`Self::BitXor`]..[`Self::Sar`]) act on words, which a kernel body
    /// cannot spell: they arise from lowering passes (`Gather`/`Reduce`/
    /// transcendental expansion) and from a [`Bits`](crate::ir::Bits) value.
    #[must_use]
    const fn is_dsl_method(self) -> bool {
        matches!(
            self,
            Self::Neg
                | Self::Sqrt
                | Self::Rsqrt
                | Self::Abs
                | Self::Recip
                | Self::Floor
                | Self::Ceil
                | Self::Round
                | Self::Sin
                | Self::Cos
                | Self::Tan
                | Self::Asin
                | Self::Acos
                | Self::Atan
                | Self::Exp
                | Self::Exp2
                | Self::Ln
                | Self::Log2
                | Self::Log10
                | Self::Min
                | Self::Max
                | Self::Atan2
                | Self::Pow
                | Self::Lt
                | Self::Le
                | Self::Gt
                | Self::Ge
                | Self::Eq
                | Self::Ne
                | Self::MulAdd
                | Self::If
        )
    }

    /// Resolve a DSL method call — as written in a `kernel!` body, e.g.
    /// `.sqrt()` or `.min(y)` — to the primitive op it denotes.
    ///
    /// `arg_count` is the call's argument list length, not counting the
    /// receiver; this checks it against the op's arity, so `"sqrt"` at
    /// `arg_count` 1 is rejected exactly as an unrecognized name would be.
    /// `None` for anything [`OpKind::is_dsl_method`] excludes, or a name
    /// [`OpKind::from_name`] doesn't recognize at all.
    ///
    /// This is the one place `(name, arity) -> op` is decided; a compiler
    /// front end that re-lists method names itself is a second place for that
    /// mapping to drift from this one.
    ///
    /// `.select(a, b)` resolves to [`OpKind::If`], the node `if m { a } else
    /// { b }` lowers to. `if` is the spelling; the method keeps working
    /// until Phase B of docs/language/2026-09-25-the-language-is-kernel.md
    /// removes it (D15).
    #[must_use]
    pub fn from_method_call(name: &str, arg_count: usize) -> Option<Self> {
        let op = Self::from_name(name)?;
        if !op.is_dsl_method() {
            return None;
        }
        (op.arity() == arg_count + 1).then_some(op)
    }

    /// Get the canonical baseline cost estimate for this operation (in cycles).
    ///
    /// Delegates to [`crate::ir::cost::PlatformCostVector::NEUTRAL`] so there is
    /// one single source of truth across IR, search, and codegen.
    #[must_use]
    pub const fn default_cost(self) -> usize {
        crate::ir::cost::PlatformCostVector::NEUTRAL.op_cost(self)
    }

    /// Returns true if the operation is commutative (a op b == b op a), among
    /// the ops a rewrite rule may name. The word ops and the mask connectives
    /// are not listed whatever their algebra: no rule names one.
    #[must_use]
    pub const fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add | Self::Mul | Self::Min | Self::Max | Self::Eq | Self::Ne
        )
    }

    /// Returns true if the operation is associative ((a op b) op c == a op (b op c)),
    /// among the ops a rewrite rule may name, as for [`Self::is_commutative`].
    /// Which op a *fold* may combine with is [`Monoid`](crate::ir::Monoid)'s.
    #[must_use]
    pub const fn is_associative(self) -> bool {
        matches!(self, Self::Add | Self::Mul | Self::Min | Self::Max)
    }

    /// Returns the identity element if one exists (a op identity == a).
    #[must_use]
    pub const fn identity(self) -> Option<f32> {
        match self {
            Self::Add | Self::Sub => Some(0.0),
            Self::Mul | Self::Div => Some(1.0),
            _ => None,
        }
    }

    /// Returns the annihilator element if one exists (a op annihilator == annihilator).
    #[must_use]
    pub const fn annihilator(self) -> Option<f32> {
        match self {
            Self::Mul => Some(0.0),
            _ => None,
        }
    }

    /// Returns true if the operation is idempotent (a op a == a).
    #[must_use]
    pub const fn is_idempotent(self) -> bool {
        matches!(self, Self::Min | Self::Max | Self::Abs)
    }

    /// Returns true if this op should appear in randomly generated seed expressions
    /// fed to the JIT training pipeline.
    ///
    /// Excludes:
    /// - Var/Const (leaves, not ops)
    /// - Tuple (structural, not computational)
    /// - MulAdd, NegMulAdd, AbsDiff, AbsLt..AbsGe (fused — should only arise
    ///   from rewrite rules)
    /// - Lt/Le/Gt/Ge/Eq/Ne (return masks, not floats — type-invalid in arithmetic)
    /// - If (needs mask input — only valid composed with a comparison)
    /// - Buffer/Gather (memory ops — require a bound buffer, not synthesizable)
    /// - Uniform/Param (unbound scalar slots — a uniform's value arrives per
    ///   call and a `Param` has none, so a generator cannot synthesize one
    ///   that evaluates)
    /// - `BitXor`..`BitMatOr` (word arithmetic, tables and bit matrices — type-invalid on a
    ///   float, and a lookup reads a bound table)
    #[must_use]
    pub const fn is_seed_op(self) -> bool {
        !matches!(
            self,
            Self::Var
                | Self::Const
                | Self::Tuple
                | Self::MulAdd
                | Self::NegMulAdd
                | Self::AbsDiff
                | Self::AbsLt
                | Self::AbsLe
                | Self::AbsGt
                | Self::AbsGe
                | Self::Lt
                | Self::Le
                | Self::Gt
                | Self::Ge
                | Self::Eq
                | Self::Ne
                | Self::If
                | Self::Buffer
                | Self::Gather
                | Self::RawGather
                | Self::Reduce
                | Self::Uniform
                | Self::Param
                | Self::BitXor
                | Self::ISub
                | Self::IMul
                | Self::IMin
                | Self::IMax
                | Self::Sar
                | Self::Popcount
                | Self::Lookup
                | Self::RawLookup
                | Self::UAddSat
                | Self::UMin
                | Self::BitMatXor
                | Self::BitMatOr
                | Self::IDot
                | Self::UDot
                | Self::UIDot
        )
    }

    /// Evaluate a unary operation on a constant argument.
    ///
    /// Returns `None` for non-unary operations, operations that can't be
    /// evaluated at compile time, and an argument of the wrong type: `Float`,
    /// `IntToFloat` and `Popcount` take an integer, every other unary op a
    /// real.
    #[must_use]
    pub fn eval_unary(self, x: Lit) -> Option<Lit> {
        let x = match x {
            Lit::Real(x) => x,
            Lit::Int(i) => {
                return match self {
                    Self::IntToFloat => Some(Lit::Real(i as f32)),
                    Self::Float => Some(Lit::Real(f32::from_bits(i as u32))),
                    Self::Popcount => Some(Lit::Int(i.count_ones() as i32)),
                    _ => None,
                };
            }
            Lit::Mask(_) => return None,
        };
        let real = match self {
            Self::TruncToInt => return Some(Lit::Int(x as i32)),
            Self::Bits => return Some(Lit::Int(x.to_bits() as i32)),
            Self::Neg => -x,
            Self::Sqrt => libm::sqrtf(x),
            Self::Rsqrt => 1.0 / libm::sqrtf(x),
            Self::Abs => x.abs(),
            Self::Recip => 1.0 / x,
            Self::Floor => libm::floorf(x),
            Self::Ceil => libm::ceilf(x),
            // Nearest, ties to even, the sign of a zero kept: what every
            // target's instruction computes (`vroundps` imm 0x00, `FRINTN`).
            Self::Round => libm::rintf(x),

            // Transcendentals have no arm on purpose. `f32::sin` and friends
            // are std-only (absent from `core`) and would be a *second*
            // definition of a function the compiler already defines by
            // expansion. Callers lower first — `expand_transcendentals` — and
            // then only the primitives above are ever evaluated. Same
            // discipline as `Dwrt`, which is also lowered rather than
            // interpreted.
            _ => return None,
        };
        Some(Lit::Real(real))
    }

    /// Evaluate a binary operation on constant arguments.
    ///
    /// Returns `None` for non-binary operations and for arguments of the
    /// wrong type: `BitAnd`/`BitOr` take two masks or two integers (and
    /// `BitOr` a word beside the clear mask, its identity), the other
    /// integer-domain ops two integers, a shift an integer and its count, and
    /// every other binary op two reals. A comparison's answer is a
    /// [`Lit::Mask`].
    ///
    /// A shift's count is a real, as the arena spells it, and folds only when
    /// it is a [`ShiftCount`]: any other has no one answer across targets.
    #[must_use]
    pub fn eval_binary(self, x: Lit, y: Lit) -> Option<Lit> {
        // A fused binary op folds as its meaning does, step by step: none of
        // them rounds differently from its steps, so there is one definition
        // and the folder reads it.
        if let Some(meaning) = self.meaning() {
            return meaning.eval(
                |i| [x, y].get(i).copied(),
                Self::eval_unary,
                Self::eval_binary,
            );
        }
        let (x, y) = match (x, y) {
            (Lit::Mask(a), Lit::Mask(b)) => {
                return match self {
                    Self::BitAnd => Some(Lit::Mask(a && b)),
                    Self::BitOr => Some(Lit::Mask(a || b)),
                    Self::BitXor => Some(Lit::Mask(a ^ b)),
                    _ => None,
                };
            }
            (Lit::Int(a), Lit::Int(b)) => return self.eval_integers(a, b).map(Lit::Int),
            // `ANY`'s identity beside a word: a word fold under `ANY`
            // (`Bits::or_over`) unrolls to an or with the clear mask, and an
            // identity gives back the other operand, whatever its sort.
            (Lit::Int(word), Lit::Mask(false)) | (Lit::Mask(false), Lit::Int(word)) => {
                return matches!(self, Self::BitOr).then_some(Lit::Int(word));
            }
            (Lit::Int(a), Lit::Real(count)) => {
                return self
                    .eval_shift(a, ShiftCount::from_literal(count)?)
                    .map(Lit::Int);
            }
            (Lit::Real(x), Lit::Real(y)) => (x, y),
            _ => return None,
        };
        let real = match self {
            Self::Add => x + y,
            Self::Sub => x - y,
            Self::Mul => x * y,
            Self::Div => x / y,
            // `minps`/`maxps` semantics on x86: `(a OP b) ? a : b`, so a NaN in
            // EITHER operand yields the second. aarch64 `FMIN`/`FMAX` propagate
            // the NaN instead — see `fold_is_platform_specific`. This arm
            // is x86's answer and is not a promise for other targets.
            Self::Min => {
                if x < y {
                    x
                } else {
                    y
                }
            }
            Self::Max => {
                if x > y {
                    x
                } else {
                    y
                }
            }
            Self::Lt => return Some(Lit::Mask(x < y)),
            Self::Le => return Some(Lit::Mask(x <= y)),
            // Gt/Ge are x86's UNORDERED predicates (imm8 6 = NLE_US, 5 =
            // NLT_US), so unlike Lt/Le they are TRUE when either operand is
            // NaN. ARM's FCMGT/FCMGE are ordered and give FALSE — see
            // `fold_is_platform_specific`.
            // Spelled as the ordered comparison plus the unordered case rather
            // than as `!(x <= y)`: same answer, but it says which part is the
            // NaN behavior instead of hiding it inside a negation.
            Self::Gt => return Some(Lit::Mask(x > y || x.is_nan() || y.is_nan())),
            Self::Ge => return Some(Lit::Mask(x >= y || x.is_nan() || y.is_nan())),
            // Exact, as every emitter compares. The old `(x-y).abs() < EPSILON`
            // made the folder disagree with the JIT for ordinary finite values:
            // 0.5 and its next representable neighbour differ by less than
            // EPSILON, so folding said "equal" where the hardware says "not".
            // NaN is false here and in `cmpps`/`FCMEQ` alike.
            Self::Eq => return Some(Lit::Mask(x == y)),
            // Exact, and true for NaN — matching `NEQ_UQ` and an inverted
            // `FCMEQ`. Same epsilon bug as `Eq` above.
            Self::Ne => return Some(Lit::Mask(x != y)),
            _ => return None,
        };
        Some(Lit::Real(real))
    }

    /// A binary op on two words, `None` if it is not one of the integer
    /// domain's. Total on every pair, and the same on every target.
    fn eval_integers(self, a: i32, b: i32) -> Option<i32> {
        Some(match self {
            Self::IAdd => a.wrapping_add(b),
            Self::BitAnd => a & b,
            Self::BitOr => a | b,
            Self::BitXor => a ^ b,
            Self::ISub => a.wrapping_sub(b),
            Self::IMul => a.wrapping_mul(b),
            Self::IMin => a.min(b),
            Self::IMax => a.max(b),
            Self::UAddSat => (a as u32).saturating_add(b as u32) as i32,
            Self::UMin => (a as u32).min(b as u32) as i32,
            _ => return None,
        })
    }

    /// A shift of a word by a count, `None` if this is not a shift. `Shl` and
    /// `Shr` fill with zeros, `Sar` with the sign bit.
    fn eval_shift(self, word: i32, count: ShiftCount) -> Option<i32> {
        let bits = count.bits();
        Some(match self {
            Self::Shl => word << bits,
            Self::Shr => (word as u32 >> bits) as i32,
            Self::Sar => word >> bits,
            _ => return None,
        })
    }

    /// Evaluate a ternary operation on constant arguments.
    ///
    /// `If` takes a mask and selects whichever arm it names, of any type;
    /// `MulAdd` takes three reals, a bit matrix product three integers.
    /// Anything else is `None`.
    #[must_use]
    pub fn eval_ternary(self, x: Lit, y: Lit, z: Lit) -> Option<Lit> {
        match self {
            // One rounding, always. `MulAdd` denotes `x*y + z`, and every
            // target spells it as one instruction (`vfmadd`, `FMLA`), so it
            // folds unconditionally. `libm::fmaf` rather than `x * y + z`
            // because the latter is whatever the compiler that built THIS
            // crate chose to contract it into: under `-fp-contract=fast` a
            // fold's answer must not depend on the folder's build profile.
            Self::MulAdd => {
                let (Lit::Real(x), Lit::Real(y), Lit::Real(z)) = (x, y, z) else {
                    return None;
                };
                Some(Lit::Real(libm::fmaf(x, y, z)))
            }
            // One rounding on native FMA targets (`vfnmadd`, `FMLS`, Metal `fma`);
            // WGSL `fma` and Wasm Relaxed (`f32x4.relaxed_nmadd`) allow one or two
            // roundings depending on host hardware per their specs, and portable
            // Wasm SIMD128 baseline rounds twice (`mul` + `sub`), matching
            // `MulAdd`'s precision contract. Folds unconditionally with
            // `libm::fmaf`.
            Self::NegMulAdd => {
                let (Lit::Real(x), Lit::Real(y), Lit::Real(z)) = (x, y, z) else {
                    return None;
                };
                Some(Lit::Real(libm::fmaf(-x, y, z)))
            }
            // What the bitwise blend every backend emits (`vandps`/`vandnps`/
            // `vorps` on AVX2, one `vpternlogd 0xCA` on AVX-512, `BSL` on
            // aarch64) computes for a mask: the arm it names, whole. A
            // condition that is not a mask has no answer here.
            Self::If => {
                let Lit::Mask(m) = x else { return None };
                Some(if m { y } else { z })
            }
            Self::BitMatXor => bit_matrix_product([x, y, z], |a, b| a ^ b),
            Self::BitMatOr => bit_matrix_product([x, y, z], |a, b| a | b),
            Self::IDot => byte_dot_product([x, y, z], DotSign::Signed, DotSign::Signed),
            Self::UDot => byte_dot_product([x, y, z], DotSign::Unsigned, DotSign::Unsigned),
            Self::UIDot => byte_dot_product([x, y, z], DotSign::Unsigned, DotSign::Signed),
            _ => None,
        }
    }
}

#[derive(Copy, Clone)]
enum DotSign {
    Signed,
    Unsigned,
}

fn byte_dot_product([acc, a, b]: [Lit; 3], a_sign: DotSign, b_sign: DotSign) -> Option<Lit> {
    let (Lit::Int(acc), Lit::Int(a), Lit::Int(b)) = (acc, a, b) else {
        return None;
    };
    let extend = |byte: u8, sign: DotSign| match sign {
        DotSign::Signed => i32::from(byte as i8),
        DotSign::Unsigned => i32::from(byte),
    };
    let sum = a
        .to_le_bytes()
        .into_iter()
        .zip(b.to_le_bytes())
        .fold(acc, |acc, (ba, bb)| {
            acc.wrapping_add(extend(ba, a_sign).wrapping_mul(extend(bb, b_sign)))
        });
    Some(Lit::Int(sum))
}

/// `x`'s four bytes through the 8×8 bit matrix `(m0, m1)`, the columns a byte
/// picks joined by `join`: what [`OpKind::BitMatXor`] and
/// [`OpKind::BitMatOr`] mean, read off their definition. `None` unless all
/// three are integers.
fn bit_matrix_product([m0, m1, x]: [Lit; 3], join: fn(u8, u8) -> u8) -> Option<Lit> {
    let (Lit::Int(m0), Lit::Int(m1), Lit::Int(x)) = (m0, m1, x) else {
        return None;
    };
    let columns = [m0, m1].map(i32::to_le_bytes);
    let product = x.to_le_bytes().map(|byte| {
        columns
            .as_flattened()
            .iter()
            .enumerate()
            .filter(|&(c, _)| byte >> c & 1 == 1)
            .fold(0, |sum, (_, &column)| join(sum, column))
    });
    Some(Lit::Int(i32::from_le_bytes(product)))
}

// `op_table!` makes the enum, the roster, the count and both directions agree
// by generating them from one list — but it takes the numbers on faith. It
// cannot tell whether the numbers written there are dense.
//
// That is what this checks. Give an entry a number that skips one (`Const = 5`
// after `Var = 0`) and every generated item is still internally consistent,
// while `ALL[1]` no longer sits at index 1 — a per-op table would then have a
// slot nothing reaches, and the ops past the gap would run off its end. Which
// is the original bug, and the reason `COUNT` counts entries rather than
// naming the largest number.
//
// Duplicates need no help here: two entries sharing a number is E0081 on the
// discriminants before this block ever runs.
const _: () = {
    let mut i = 0;
    while i < OpKind::COUNT {
        let op = OpKind::ALL[i];
        assert!(op.index() == i, "OpKind::ALL is out of index() order");
        assert!(op as usize == i, "discriminant disagrees with index()");
        match OpKind::from_index(i) {
            Some(back) => assert!(back.index() == i, "from_index is not index()'s inverse"),
            None => panic!("from_index has a gap inside 0..COUNT"),
        }
        i += 1;
    }
    assert!(
        OpKind::from_index(OpKind::COUNT).is_none(),
        "from_index answers past COUNT"
    );
};

// ============================================================================
// Marshalling
// ============================================================================

/// An [`OpKind`] in transit — the form it takes in a byte stream.
///
/// **The bytes are this crate's business, not yours.** What is promised is the
/// round trip: [`OpKind::unmarshal`] undoes [`OpKind::marshal`] for every op,
/// and [`OpCode::SIZE`] is however wide that happens to be right now. What is
/// *not* promised is which value any op encodes to, that the value is stable
/// across releases, or that `SIZE` stays 1. Persisted data must therefore
/// carry a format version and refuse anything it does not recognise, the way
/// the training corpus does — a stale file has to fail loudly rather than
/// decode into the wrong ops.
///
/// Handing out the table subscript instead would leak: a consumer that writes
/// `index()` into its own format has made this crate's private numbering part
/// of that format, and owes it a version bump for a change it cannot see.
/// See `docs/archive/designs/opkind-numbering-is-private.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpCode(u8);

impl OpCode {
    /// Width of an encoded op, in bytes.
    ///
    /// A `const`, not a literal, so that widening the encoding is a
    /// recompile at every call site rather than a silent truncation.
    pub const SIZE: usize = 1;

    /// The encoded bytes, to hand to a writer.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; Self::SIZE] {
        [self.0]
    }

    /// Rebuild from bytes previously produced by [`OpCode::to_bytes`].
    ///
    /// Any byte is accepted here; whether it names an op is
    /// [`OpKind::unmarshal`]'s answer.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; Self::SIZE]) -> Self {
        Self(bytes[0])
    }
}

impl OpKind {
    /// Encode for transmission or storage. See [`OpCode`].
    #[must_use]
    pub const fn marshal(self) -> OpCode {
        // The subscript is a convenient encoding today. Nothing outside may
        // depend on that staying true, which is the whole point of `OpCode`.
        OpCode(self.index() as u8)
    }

    /// Decode. `None` if the code names no op — which is what a truncated,
    /// corrupt, or stale-format stream looks like from in here.
    #[must_use]
    pub const fn unmarshal(code: OpCode) -> Option<Self> {
        Self::from_index(code.0 as usize)
    }
}

// `marshal` narrows the subscript to one byte. That is sound only while the
// op set fits in a byte, and it would otherwise wrap silently — so it is
// checked here rather than left to whoever adds the 257th op.
const _: () = assert!(
    OpKind::COUNT <= u8::MAX as usize + 1,
    "op set outgrew OpCode's width: widen OpCode::SIZE"
);

// ============================================================================
// OpMap
// ============================================================================

/// A total map from every [`OpKind`] to a `T`.
///
/// This exists because the obvious alternative — `[T; OpKind::COUNT]`
/// subscripted by `OpKind::index()` — spread the same defect to every consumer
/// that reached for it. Four of them did: the latency-prior cost table, the
/// learned cost model, the NNUE op embeddings, and its gradient buffer.
///
/// Two things go wrong with the bare array, and both went wrong here:
///
/// 1. **The subscript escapes.** `index() -> usize` hands out an integer with
///    no memory of the bound it is valid against, so each consumer re-derives
///    the same unchecked cast. When the discriminants had gaps, every one of
///    them was out of bounds for the last three ops — and the workaround that
///    appeared was a local `if op.index() < OpKind::COUNT` guard that
///    *silently skipped* those ops rather than failing.
/// 2. **Positional literals drift.** A `[T; COUNT]` written out in order is
///    aligned to the discriminants only by convention, and nothing checks the
///    convention. The latency prior was written densely while `index()` was
///    sparse, so 13 of 50 ops read a neighbour's cost — `Dwrt` was priced at
///    10 instead of the 1000 that keeps extraction away from it.
///
/// [`OpMap::from_fn`] closes the second hole: an exhaustive `match` on
/// `OpKind` is checked by the compiler, so a table cannot silently misalign
/// and cannot silently omit an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpMap<T> {
    slots: [T; OpKind::COUNT],
}

impl<T> OpMap<T> {
    /// Number of slots — one per op.
    ///
    /// This is the public spelling of "how many ops are there", for sizing
    /// things built alongside a per-op table. It says nothing about which
    /// number any particular op sits at.
    pub const LEN: usize = OpKind::COUNT;

    /// Build a table by answering for every op. Write the body as a `match`
    /// and the compiler will not let you forget one.
    pub fn from_fn(mut f: impl FnMut(OpKind) -> T) -> Self {
        Self {
            slots: core::array::from_fn(|i| f(OpKind::ALL[i])),
        }
    }

    /// Iterate in [`OpKind::index`] order — the order [`OpMap::as_slice`]
    /// serializes in.
    pub fn iter(&self) -> impl Iterator<Item = (OpKind, &T)> {
        OpKind::ALL.into_iter().zip(self.slots.iter())
    }

    /// The backing slots in `index()` order. For serialization; prefer
    /// indexing by [`OpKind`] for lookups.
    pub fn as_slice(&self) -> &[T] {
        &self.slots
    }

    /// Mutable backing slots in `index()` order. For deserialization.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.slots
    }
}

impl<T: Copy> OpMap<T> {
    /// A table where every op answers `value`.
    pub const fn splat(value: T) -> Self {
        Self {
            slots: [value; OpKind::COUNT],
        }
    }

    /// Construct from crate-internal canonical slots in [`OpKind::ALL`] order.
    pub(crate) const fn from_slots(slots: [T; OpKind::COUNT]) -> Self {
        Self { slots }
    }

    /// Read the slot for `op` in a `const` context.
    #[inline]
    #[must_use]
    pub const fn get(self, op: OpKind) -> T {
        self.slots[op.index()]
    }

    /// Return a copy of this table with `op` updated to `value`.
    #[must_use]
    pub const fn with(mut self, op: OpKind, value: T) -> Self {
        self.slots[op.index()] = value;
        self
    }
}

impl<T: Default + Copy> Default for OpMap<T> {
    fn default() -> Self {
        Self::splat(T::default())
    }
}

impl<T> Index<OpKind> for OpMap<T> {
    type Output = T;

    #[inline]
    fn index(&self, op: OpKind) -> &T {
        // With `OpSet`'s bit positions, the only place in the workspace
        // where an op becomes a subscript.
        &self.slots[op.index()]
    }
}

impl<T> IndexMut<OpKind> for OpMap<T> {
    #[inline]
    fn index_mut(&mut self, op: OpKind) -> &mut T {
        &mut self.slots[op.index()]
    }
}

// ============================================================================
// OpSet
// ============================================================================

// One bit per op in a `u128`. Like `OpCode`'s width, this is checked where it
// would otherwise wrap silently: the 129th op fails the build, not a shift.
const _: () = assert!(
    OpKind::COUNT <= u128::BITS as usize,
    "op set outgrew OpSet's width: widen its backing integer"
);

/// A set of [`OpKind`]s: [`OpMap<bool>`] in one `u128`.
///
/// A set is a different object from a table of booleans, and a hot path asks
/// different questions of it: "does any member of this class have one of
/// these kinds" is an AND of two integers, not a walk over a table. With
/// [`OpMap`], it is the only way the numbering is turned into a subscript —
/// here, a bit position — so callers never see which bit an op is, and its
/// `Debug` lists the ops rather than the bits.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct OpSet(u128);

impl core::fmt::Debug for OpSet {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl OpSet {
    /// The set holding no op.
    pub const EMPTY: Self = Self(0);

    /// This set and `kind`.
    #[must_use]
    pub const fn with(self, kind: OpKind) -> Self {
        Self(self.0 | 1 << kind.index())
    }

    /// Everything in this set or in `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether `kind` is in the set.
    #[must_use]
    pub const fn contains(self, kind: OpKind) -> bool {
        self.0 >> kind.index() & 1 == 1
    }

    /// The ops in the set, in [`OpMap::iter`] order.
    pub fn iter(self) -> impl Iterator<Item = OpKind> {
        let mut remaining = self.0;
        core::iter::from_fn(move || {
            if remaining == 0 {
                return None;
            }
            let bit = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            Some(OpKind::ALL[bit])
        })
    }
}

/// Every op name the surface language accepts as a method — see
/// [`OpKind::is_dsl_method`] for exactly which ops that is and why it is
/// narrower than "not structural".
///
/// This used to walk a parallel array of one zero-sized type per op, each
/// implementing an `OpMeta`/`Op`/arity-marker trait family, purely to answer
/// this question. `OpKind` already knows every op's name, so the family and
/// its 230-line module are gone.
pub fn known_method_names() -> impl Iterator<Item = &'static str> {
    OpKind::all()
        .filter(|op| op.is_dsl_method())
        .map(OpKind::name)
        .chain(METHOD_ALIASES.iter().map(|(spelling, _)| *spelling))
}

/// Accepted spellings that are not their op's canonical [`OpKind::name`].
///
/// `from_name` takes `"powf"` because `f32::powf` is what a Rust programmer
/// types; the canonical name is `"pow"`. Both resolve, so both must be
/// advertised — a spelling the front end accepts but never lists is one no
/// sweep exercises and no consumer can discover, which is exactly how a later
/// stage could drop `powf` with every test still green.
///
/// The aliases live here, beside [`known_method_names`], rather than only
/// inside `from_name`'s match: accepting a name and advertising it are the
/// same fact, and this is the one place that says so.
const METHOD_ALIASES: &[(&str, OpKind)] = &[("powf", OpKind::Pow)];

#[cfg(test)]
mod index_space {
    use super::{OpCode, OpKind, OpSet};

    /// Density, totality and round-tripping are proved at compile time by the
    /// `const` block above, so there is no runtime test for them here.
    ///
    /// There is deliberately no test pinning op N to a particular number.
    /// The numbering is this crate's own business — see [`OpCode`] — and a
    /// test asserting `Add == 2` would turn an internal detail into a promise
    /// that consumers can quietly build on, leaving this crate owing a version
    /// bump to every format that took it up. Persisted data is protected by
    /// its own format version, not by freezing these values.
    ///
    /// What the round trip must do is survive the trip.
    #[test]
    fn every_op_survives_marshalling() {
        for op in OpKind::all() {
            let bytes = op.marshal().to_bytes();
            let back = OpKind::unmarshal(OpCode::from_bytes(bytes));
            assert_eq!(back, Some(op), "{op:?} did not survive marshalling");
        }
    }

    /// A code naming no op is a `None`, not a wrong op and not a panic — this
    /// is the untrusted-input path (a truncated or stale stream).
    #[test]
    fn codes_naming_no_op_decode_to_none() {
        let live: alloc::vec::Vec<[u8; OpCode::SIZE]> =
            OpKind::all().map(|op| op.marshal().to_bytes()).collect();
        for b in 0..=u8::MAX {
            let decoded = OpKind::unmarshal(OpCode::from_bytes([b]));
            assert_eq!(
                decoded.is_some(),
                live.contains(&[b]),
                "byte {b} decoded to {decoded:?}"
            );
        }
    }

    /// A set holds exactly the ops put in it, and iterates them back.
    #[test]
    fn an_op_set_holds_what_was_put_in_it() {
        let evens: OpSet = OpKind::all()
            .enumerate()
            .filter(|(i, _)| i % 2 == 0)
            .fold(OpSet::EMPTY, |set, (_, op)| set.with(op));
        for (i, op) in OpKind::all().enumerate() {
            assert_eq!(evens.contains(op), i % 2 == 0, "{op:?}");
        }
        let expected: alloc::vec::Vec<OpKind> = OpKind::all()
            .enumerate()
            .filter(|(i, _)| i % 2 == 0)
            .map(|(_, op)| op)
            .collect();
        assert_eq!(evens.iter().collect::<alloc::vec::Vec<_>>(), expected);
        assert_eq!(OpSet::EMPTY.iter().count(), 0);
        let odds = OpKind::all()
            .enumerate()
            .filter(|(i, _)| i % 2 == 1)
            .fold(OpSet::EMPTY, |set, (_, op)| set.with(op));
        assert_eq!(evens.union(odds).iter().count(), OpKind::COUNT);
    }

    /// `from_name` matches on `&str` and can never be exhaustive, so nothing
    /// makes a new op's name mandatory. Written name-first because the reverse
    /// is not injective: `"pow"` and `"powf"` both parse to `Pow`.
    #[test]
    fn every_op_round_trips_through_its_name() {
        for op in OpKind::all() {
            assert_eq!(
                OpKind::from_name(op.name()),
                Some(op),
                "{op:?} names {:?}, which does not parse back",
                op.name()
            );
        }
    }
}

#[cfg(test)]
mod op_map {
    use super::{OpKind, OpMap};
    use alloc::vec::Vec;

    #[test]
    fn iter_yields_every_op_paired_with_its_own_slot_in_index_order() {
        let map = OpMap::from_fn(OpKind::index);
        let collected: Vec<(OpKind, usize)> = map.iter().map(|(op, v)| (op, *v)).collect();

        assert_eq!(collected.len(), OpKind::COUNT);
        for (i, (op, value)) in collected.iter().enumerate() {
            assert_eq!(op.index(), i, "iter() is not in index() order at slot {i}");
            assert_eq!(*value, i, "slot {i} does not hold its own op's value");
        }
    }

    #[test]
    fn as_slice_exposes_the_same_values_iter_yields_in_the_same_order() {
        let map = OpMap::from_fn(|op| op.index());

        let via_slice: Vec<usize> = map.as_slice().to_vec();
        let via_iter: Vec<usize> = map.iter().map(|(_, v)| *v).collect();

        assert_eq!(via_slice, via_iter);
    }

    #[test]
    fn as_mut_slice_writes_are_visible_through_indexing_by_op() {
        let mut map: OpMap<usize> = OpMap::splat(0);
        map.as_mut_slice()[OpKind::Add.index()] = 99;

        assert_eq!(map[OpKind::Add], 99, "write through as_mut_slice was lost");
        assert_eq!(
            map[OpKind::Sub],
            0,
            "as_mut_slice write bled into a neighboring op's slot"
        );
    }

    #[test]
    fn default_matches_splat_of_the_value_type_default() {
        let defaulted: OpMap<usize> = OpMap::default();
        let splatted: OpMap<usize> = OpMap::splat(usize::default());

        assert_eq!(defaulted, splatted);
    }
}

#[cfg(test)]
mod method_names {
    use super::{OpKind, known_method_names};
    use alloc::vec::Vec;

    /// Every advertised name must resolve. Not every advertised name is its
    /// own canonical spelling — `from_name` is deliberately non-injective, and
    /// `"powf"` resolves to `Pow`, whose `name()` is `"pow"`. This asserted
    /// the stronger property while aliases were unadvertised, which is a fine
    /// thing to have asserted and the wrong thing to keep asserting: it would
    /// now forbid advertising exactly the spellings that most need it.
    #[test]
    fn every_returned_name_resolves() {
        for name in known_method_names() {
            assert!(
                OpKind::from_name(name).is_some(),
                "known_method_names() produced {name:?}, which from_name() cannot parse"
            );
        }
    }

    /// Each alias resolves to the op it claims, and is genuinely an alias
    /// rather than a name that has quietly become canonical.
    #[test]
    fn every_alias_resolves_to_its_op_under_a_different_canonical_name() {
        for (spelling, op) in super::METHOD_ALIASES {
            assert_eq!(OpKind::from_name(spelling), Some(*op));
            assert_ne!(
                *spelling,
                op.name(),
                "{spelling:?} is the canonical name, so it does not belong in METHOD_ALIASES"
            );
        }
    }

    /// Leaves, memory, binders and effects: no kernel body spells one as
    /// `.method(args)`.
    #[test]
    fn excludes_every_structural_op() {
        let names: std::collections::HashSet<&str> = known_method_names().collect();

        for op in [
            OpKind::Var,
            OpKind::Const,
            OpKind::Tuple,
            OpKind::Param,
            OpKind::Dwrt,
            OpKind::Buffer,
            OpKind::Gather,
            OpKind::RawGather,
            OpKind::Lookup,
            OpKind::RawLookup,
            OpKind::Uniform,
            OpKind::Reduce,
        ] {
            assert!(
                !names.contains(op.name()),
                "{op:?} is structural and must not have a method spelling"
            );
        }
    }

    #[test]
    fn includes_an_ordinary_binary_op_by_its_method_name() {
        let names: Vec<&str> = known_method_names().collect();
        assert!(
            names.contains(&"min"),
            "Min is an ordinary binary op and should surface as a known method"
        );
    }

    #[test]
    fn excludes_infix_arithmetic_spelled_as_operators_not_methods() {
        let names: Vec<&str> = known_method_names().collect();
        for op in ["add", "sub", "mul", "div"] {
            assert!(
                !names.contains(&op),
                "{op:?} is spelled with an operator, not a method call"
            );
        }
    }

    #[test]
    fn excludes_lowering_only_bit_manipulation_primitives() {
        let names: Vec<&str> = known_method_names().collect();
        for op in [
            "trunc_to_int",
            "int_to_float",
            "iadd",
            "shl",
            "shr",
            "bitand",
            "bitor",
            "bits",
            "float",
            "bitxor",
            "isub",
            "imul",
            "imin",
            "imax",
            "sar",
            "uaddsat",
            "umin",
        ] {
            assert!(
                !names.contains(&op),
                "{op:?} only arises from lowering passes, never surface syntax"
            );
        }
    }
}

#[cfg(test)]
mod from_method_call {
    use super::OpKind;

    #[test]
    fn resolves_a_unary_method_at_zero_args() {
        assert_eq!(OpKind::from_method_call("sqrt", 0), Some(OpKind::Sqrt));
    }

    #[test]
    fn resolves_a_binary_method_at_one_arg() {
        assert_eq!(OpKind::from_method_call("min", 1), Some(OpKind::Min));
    }

    #[test]
    fn resolves_a_ternary_method_at_two_args() {
        assert_eq!(OpKind::from_method_call("mul_add", 2), Some(OpKind::MulAdd));
        assert_eq!(OpKind::from_method_call("select", 2), Some(OpKind::If));
    }

    #[test]
    fn resolves_neg_as_a_method_despite_its_prefix_operator_spelling() {
        assert_eq!(OpKind::from_method_call("neg", 0), Some(OpKind::Neg));
    }

    #[test]
    fn accepts_the_powf_alias_for_pow() {
        assert_eq!(OpKind::from_method_call("powf", 1), Some(OpKind::Pow));
    }

    #[test]
    fn rejects_a_wrong_arg_count() {
        assert_eq!(OpKind::from_method_call("sqrt", 1), None);
        assert_eq!(OpKind::from_method_call("min", 0), None);
        assert_eq!(OpKind::from_method_call("min", 2), None);
    }

    #[test]
    fn rejects_infix_arithmetic() {
        assert_eq!(OpKind::from_method_call("add", 1), None);
    }

    #[test]
    fn rejects_lowering_only_primitives() {
        assert_eq!(OpKind::from_method_call("trunc_to_int", 0), None);
        assert_eq!(OpKind::from_method_call("shl", 1), None);
        assert_eq!(OpKind::from_method_call("bits", 0), None);
        assert_eq!(OpKind::from_method_call("float", 0), None);
    }

    #[test]
    fn rejects_an_unrecognized_name() {
        assert_eq!(OpKind::from_method_call("not_a_real_op", 0), None);
    }
}

#[cfg(test)]
mod algebraic_properties {
    use super::{OpKind, Signature, Sort};
    use crate::ir::lit::Lit;

    const COMMUTATIVE: &[OpKind] = &[
        OpKind::Add,
        OpKind::Mul,
        OpKind::Min,
        OpKind::Max,
        OpKind::Eq,
        OpKind::Ne,
    ];

    #[test]
    fn flag_add_mul_min_max_eq_ne_as_commutative_and_no_other_op() {
        for op in OpKind::all() {
            assert_eq!(
                op.is_commutative(),
                COMMUTATIVE.contains(&op),
                "{op:?} commutativity mismatch"
            );
        }
    }

    const ASSOCIATIVE: &[OpKind] = &[OpKind::Add, OpKind::Mul, OpKind::Min, OpKind::Max];

    #[test]
    fn flag_add_mul_min_max_as_associative_and_no_other_op() {
        for op in OpKind::all() {
            assert_eq!(
                op.is_associative(),
                ASSOCIATIVE.contains(&op),
                "{op:?} associativity mismatch"
            );
        }
    }

    #[test]
    fn return_zero_for_add_sub_one_for_mul_div_and_none_otherwise() {
        for op in OpKind::all() {
            let want = match op {
                OpKind::Add | OpKind::Sub => Some(0.0),
                OpKind::Mul | OpKind::Div => Some(1.0),
                _ => None,
            };
            assert_eq!(op.identity(), want, "{op:?} identity mismatch");
        }
    }

    #[test]
    fn return_zero_annihilator_only_for_mul() {
        for op in OpKind::all() {
            let want = if op == OpKind::Mul { Some(0.0) } else { None };
            assert_eq!(op.annihilator(), want, "{op:?} annihilator mismatch");
        }
    }

    const IDEMPOTENT: &[OpKind] = &[OpKind::Min, OpKind::Max, OpKind::Abs];

    #[test]
    fn flag_min_max_abs_as_idempotent_and_no_other_op() {
        for op in OpKind::all() {
            assert_eq!(
                op.is_idempotent(),
                IDEMPOTENT.contains(&op),
                "{op:?} idempotence mismatch"
            );
        }
    }

    const NOT_SEED_OPS: &[OpKind] = &[
        OpKind::Var,
        OpKind::Const,
        OpKind::Tuple,
        OpKind::MulAdd,
        OpKind::NegMulAdd,
        OpKind::AbsDiff,
        OpKind::AbsLt,
        OpKind::AbsLe,
        OpKind::AbsGt,
        OpKind::AbsGe,
        OpKind::Lt,
        OpKind::Le,
        OpKind::Gt,
        OpKind::Ge,
        OpKind::Eq,
        OpKind::Ne,
        OpKind::If,
        OpKind::Buffer,
        OpKind::Gather,
        OpKind::RawGather,
        OpKind::Reduce,
        OpKind::Uniform,
        OpKind::Param,
        OpKind::BitXor,
        OpKind::ISub,
        OpKind::IMul,
        OpKind::IMin,
        OpKind::IMax,
        OpKind::Sar,
        OpKind::Popcount,
        OpKind::Lookup,
        OpKind::RawLookup,
        OpKind::UAddSat,
        OpKind::UMin,
        OpKind::BitMatXor,
        OpKind::BitMatOr,
        OpKind::IDot,
        OpKind::UDot,
        OpKind::UIDot,
    ];

    #[test]
    fn exclude_leaves_masks_and_memory_ops_from_seed_ops() {
        for op in OpKind::all() {
            assert_eq!(
                op.is_seed_op(),
                !NOT_SEED_OPS.contains(&op),
                "{op:?} seed-op eligibility mismatch"
            );
        }
    }

    #[test]
    fn every_ops_signature_matches_its_arity() {
        for op in OpKind::all() {
            match op.signature() {
                Signature::Leaf | Signature::Tuple => assert_eq!(op.arity(), 0, "{op:?}"),
                Signature::Fixed { params, .. } => assert_eq!(op.arity(), params.len(), "{op:?}"),
                Signature::Choice => assert_eq!(op.arity(), 3, "{op:?}"),
                Signature::Bitwise | Signature::Derivative => assert_eq!(op.arity(), 2, "{op:?}"),
                Signature::Fold => assert_eq!(op.arity(), 1, "{op:?}"),
            }
        }
    }

    /// A reinterpretation is unary, costs nothing, has no method spelling, and
    /// folds to the literal of the other sort with the same bits, for every
    /// pattern: signed zeros and NaN payloads included.
    #[test]
    fn bits_and_float_are_free_unspellable_and_fold_to_the_same_bits() {
        for op in [OpKind::Bits, OpKind::Float] {
            assert_eq!(op.arity(), 1, "{op:?}");
            assert_eq!(op.default_cost(), 0, "{op:?} is the same register");
            assert_eq!(OpKind::from_method_call(op.name(), 0), None, "{op:?}");
        }
        for word in [0u32, 0x8000_0000, 127, 0x3f80_0000, 0x7fc0_0001, u32::MAX] {
            let (real, int) = (Lit::Real(f32::from_bits(word)), Lit::Int(word as i32));
            assert_eq!(OpKind::Bits.eval_unary(real), Some(int), "{word:#010x}");
            assert_eq!(OpKind::Float.eval_unary(int), Some(real), "{word:#010x}");
            assert_eq!(OpKind::Bits.eval_unary(int), None);
            assert_eq!(OpKind::Float.eval_unary(real), None);
        }
        assert_eq!(
            OpKind::Bits.signature(),
            Signature::Fixed {
                params: &[Sort::Real],
                ret: Sort::Int,
            }
        );
        assert_eq!(
            OpKind::Float.signature(),
            Signature::Fixed {
                params: &[Sort::Int],
                ret: Sort::Real,
            }
        );
    }

    #[test]
    fn match_each_ops_actual_operand_count() {
        for op in OpKind::all() {
            let want = match op {
                OpKind::Var
                | OpKind::Const
                | OpKind::Tuple
                | OpKind::Buffer
                | OpKind::Uniform
                | OpKind::Param => 0,

                OpKind::Neg
                | OpKind::Sqrt
                | OpKind::Rsqrt
                | OpKind::Abs
                | OpKind::Recip
                | OpKind::Floor
                | OpKind::Ceil
                | OpKind::Round
                | OpKind::Sin
                | OpKind::Cos
                | OpKind::Tan
                | OpKind::Asin
                | OpKind::Acos
                | OpKind::Atan
                | OpKind::Exp
                | OpKind::Exp2
                | OpKind::Ln
                | OpKind::Log2
                | OpKind::Log10
                | OpKind::TruncToInt
                | OpKind::IntToFloat
                | OpKind::Bits
                | OpKind::Float
                | OpKind::Popcount => 1,

                OpKind::Add
                | OpKind::Sub
                | OpKind::Mul
                | OpKind::Div
                | OpKind::Min
                | OpKind::Max
                | OpKind::Atan2
                | OpKind::Pow
                | OpKind::Lt
                | OpKind::Le
                | OpKind::Gt
                | OpKind::Ge
                | OpKind::Eq
                | OpKind::Ne
                | OpKind::IAdd
                | OpKind::Shl
                | OpKind::Shr
                | OpKind::BitAnd
                | OpKind::BitOr
                | OpKind::BitXor
                | OpKind::ISub
                | OpKind::IMul
                | OpKind::IMin
                | OpKind::IMax
                | OpKind::Sar
                | OpKind::UAddSat
                | OpKind::UMin
                | OpKind::Dwrt
                | OpKind::RawGather
                | OpKind::AbsDiff
                | OpKind::AbsLt
                | OpKind::AbsLe
                | OpKind::AbsGt
                | OpKind::AbsGe => 2,

                OpKind::MulAdd
                | OpKind::NegMulAdd
                | OpKind::If
                | OpKind::Gather
                | OpKind::Lookup
                | OpKind::RawLookup
                | OpKind::BitMatXor
                | OpKind::BitMatOr
                | OpKind::IDot
                | OpKind::UDot
                | OpKind::UIDot => 3,

                OpKind::Reduce => 1,
            };
            assert_eq!(op.arity(), want, "{op:?} arity mismatch");
        }
    }

    #[test]
    fn distinguish_leaf_arithmetic_memory_and_transcendental_costs() {
        // Not exhaustive (unlike the predicates above): default_cost delegates
        // to PlatformCostVector::NEUTRAL, so a sample across tiers verifies the
        // unified table without freezing every entry.
        assert_eq!(OpKind::Var.default_cost(), 0);
        assert_eq!(OpKind::Neg.default_cost(), 3);
        assert_eq!(OpKind::Add.default_cost(), 4);
        assert_eq!(OpKind::Mul.default_cost(), 5);
        assert_eq!(OpKind::Gather.default_cost(), 10);
        assert_eq!(OpKind::Sin.default_cost(), 70);
        assert_eq!(
            OpKind::Dwrt.default_cost(),
            crate::ir::cost::PlatformCostVector::LEGALIZATION_PRICE,
            "Dwrt must outprice every real op so a surviving one is never preferred"
        );
    }
}

#[cfg(test)]
mod from_name {
    use super::OpKind;

    #[test]
    fn round_trip_every_ops_own_name_including_structural_ops() {
        // `method_names::every_returned_name_resolves` only walks
        // `known_method_names()`, which deliberately excludes every
        // structural op (`method_names::excludes_every_structural_op`) — so
        // those ops' `from_name` arms need their own coverage here.
        for op in OpKind::all() {
            assert_eq!(
                OpKind::from_name(op.name()),
                Some(op),
                "{op:?}'s own name does not parse back to itself"
            );
        }
    }

    #[test]
    fn accept_the_powf_alias_for_pow() {
        assert_eq!(OpKind::from_name("powf"), Some(OpKind::Pow));
    }

    #[test]
    fn reject_an_unrecognized_name() {
        assert_eq!(OpKind::from_name("not_a_real_op"), None);
    }
}

#[cfg(test)]
mod eval_unary_libm_arms {
    use super::OpKind;
    use crate::ir::lit::Lit;

    fn real(v: f32) -> Lit {
        Lit::Real(v)
    }

    #[test]
    fn ceil_rounds_toward_positive_infinity() {
        assert_eq!(OpKind::Ceil.eval_unary(real(1.2)), Some(real(2.0)));
        assert_eq!(OpKind::Ceil.eval_unary(real(-1.2)), Some(real(-1.0)));
    }

    #[test]
    fn round_ties_to_even_matching_x86s_vroundps() {
        assert_eq!(OpKind::Round.eval_unary(real(2.5)), Some(real(2.0)));
        assert_eq!(OpKind::Round.eval_unary(real(3.5)), Some(real(4.0)));
        assert_eq!(OpKind::Round.eval_unary(real(1.2)), Some(real(1.0)));
    }

    /// The two conversions change sort, and each takes only its own.
    #[test]
    fn the_conversions_cross_between_a_real_and_an_integer() {
        assert_eq!(
            OpKind::IntToFloat.eval_unary(Lit::Int(-7)),
            Some(real(-7.0))
        );
        assert_eq!(OpKind::IntToFloat.eval_unary(real(1.0)), None);
        assert_eq!(
            OpKind::TruncToInt.eval_unary(real(-7.75)),
            Some(Lit::Int(-7))
        );
        assert_eq!(OpKind::TruncToInt.eval_unary(Lit::Int(1)), None);
    }

    #[test]
    fn recip_is_the_exact_reciprocal() {
        assert_eq!(OpKind::Recip.eval_unary(real(4.0)), Some(real(0.25)));
    }

    /// Every unary op is a function of a real; a mask has no negation, no
    /// square root and no floor.
    #[test]
    fn decline_a_mask_argument() {
        assert_eq!(OpKind::Neg.eval_unary(Lit::Mask(true)), None);
        assert_eq!(OpKind::Floor.eval_unary(Lit::Mask(false)), None);
    }
}

#[cfg(test)]
mod eval_binary_arms {
    use super::OpKind;
    use crate::ir::lit::Lit;

    fn real(v: f32) -> Lit {
        Lit::Real(v)
    }

    /// A folded comparison is a mask, never a float.
    const TRUE: Option<Lit> = Some(Lit::Mask(true));
    const FALSE: Option<Lit> = Some(Lit::Mask(false));

    #[test]
    fn compute_ordinary_arithmetic_for_add_sub_mul_div() {
        assert_eq!(
            OpKind::Add.eval_binary(real(2.0), real(3.0)),
            Some(real(5.0))
        );
        assert_eq!(
            OpKind::Sub.eval_binary(real(5.0), real(3.0)),
            Some(real(2.0))
        );
        assert_eq!(
            OpKind::Mul.eval_binary(real(2.0), real(3.0)),
            Some(real(6.0))
        );
        assert_eq!(
            OpKind::Div.eval_binary(real(6.0), real(3.0)),
            Some(real(2.0))
        );
    }

    #[test]
    fn pick_the_second_operand_for_min_and_max_on_a_tie() {
        // x86 minps/maxps: `(a OP b) ? a : b`, so equal operands return the
        // SECOND one — see `fold_is_platform_specific`'s doc. `0.0` and
        // `-0.0` are the tie that can actually prove this: they compare
        // equal under `<`/`>` but carry different bit patterns, so unlike a
        // same-value tie (e.g. `1.0, 1.0`) the result reveals which operand
        // was returned instead of leaving it ambiguous. `Lit` compares a real
        // by its bits, so the assertion sees the sign.
        assert_eq!(
            OpKind::Min.eval_binary(real(0.0), real(-0.0)),
            Some(real(-0.0))
        );
        assert_eq!(
            OpKind::Min.eval_binary(real(-0.0), real(0.0)),
            Some(real(0.0))
        );
        assert_eq!(
            OpKind::Max.eval_binary(real(0.0), real(-0.0)),
            Some(real(-0.0))
        );
        assert_eq!(
            OpKind::Max.eval_binary(real(-0.0), real(0.0)),
            Some(real(0.0))
        );
        assert_eq!(
            OpKind::Min.eval_binary(real(1.0), real(2.0)),
            Some(real(1.0))
        );
        assert_eq!(
            OpKind::Min.eval_binary(real(2.0), real(1.0)),
            Some(real(1.0))
        );
        assert_eq!(
            OpKind::Max.eval_binary(real(1.0), real(2.0)),
            Some(real(2.0))
        );
        assert_eq!(
            OpKind::Max.eval_binary(real(2.0), real(1.0)),
            Some(real(2.0))
        );
    }

    #[test]
    fn agree_on_strict_and_equal_operands_for_lt_and_le() {
        assert_eq!(OpKind::Lt.eval_binary(real(1.0), real(2.0)), TRUE);
        assert_eq!(OpKind::Lt.eval_binary(real(2.0), real(2.0)), FALSE);
        assert_eq!(OpKind::Le.eval_binary(real(2.0), real(2.0)), TRUE);
        assert_eq!(OpKind::Le.eval_binary(real(3.0), real(2.0)), FALSE);
    }

    #[test]
    fn treat_gt_and_ge_as_unordered_true_for_a_nan_operand() {
        // x86's imm8 6/5 (NLE_US/NLT_US): NaN in EITHER operand is TRUE.
        assert_eq!(OpKind::Gt.eval_binary(real(f32::NAN), real(1.0)), TRUE);
        assert_eq!(OpKind::Gt.eval_binary(real(1.0), real(f32::NAN)), TRUE);
        assert_eq!(OpKind::Gt.eval_binary(real(2.0), real(1.0)), TRUE);
        assert_eq!(OpKind::Gt.eval_binary(real(1.0), real(2.0)), FALSE);
        assert_eq!(OpKind::Gt.eval_binary(real(1.0), real(1.0)), FALSE);
        assert_eq!(OpKind::Ge.eval_binary(real(f32::NAN), real(1.0)), TRUE);
        assert_eq!(OpKind::Ge.eval_binary(real(1.0), real(f32::NAN)), TRUE);
        assert_eq!(OpKind::Ge.eval_binary(real(1.0), real(1.0)), TRUE);
        assert_eq!(OpKind::Ge.eval_binary(real(1.0), real(2.0)), FALSE);
    }

    #[test]
    fn treat_eq_and_ne_as_exact_and_disagree_only_on_nan() {
        assert_eq!(OpKind::Eq.eval_binary(real(1.0), real(1.0)), TRUE);
        assert_eq!(OpKind::Eq.eval_binary(real(1.0), real(2.0)), FALSE);
        assert_eq!(
            OpKind::Eq.eval_binary(real(f32::NAN), real(f32::NAN)),
            FALSE
        );
        assert_eq!(OpKind::Ne.eval_binary(real(1.0), real(2.0)), TRUE);
        assert_eq!(OpKind::Ne.eval_binary(real(1.0), real(1.0)), FALSE);
        assert_eq!(OpKind::Ne.eval_binary(real(f32::NAN), real(f32::NAN)), TRUE);
    }

    #[test]
    fn iadd_wraps_in_two_s_complement() {
        assert_eq!(
            OpKind::IAdd.eval_binary(Lit::Int(i32::MAX), Lit::Int(1)),
            Some(Lit::Int(i32::MIN))
        );
    }

    /// A shift moves the word by the count its real names, filling with
    /// zeros, and has no answer for a real that is not a [`ShiftCount`].
    #[test]
    fn a_shift_folds_by_a_shift_count_and_by_nothing_else() {
        let word = Lit::Int(i32::MIN | 1);
        assert_eq!(OpKind::Shl.eval_binary(word, real(1.0)), Some(Lit::Int(2)));
        assert_eq!(OpKind::Shr.eval_binary(word, real(31.0)), Some(Lit::Int(1)));
        assert_eq!(
            OpKind::Sar.eval_binary(word, real(31.0)),
            Some(Lit::Int(-1))
        );
        assert_eq!(
            OpKind::Sar.eval_binary(Lit::Int(-7), real(1.0)),
            Some(Lit::Int(-4)),
            "toward negative infinity, not toward zero"
        );
        for op in [OpKind::Shl, OpKind::Shr, OpKind::Sar] {
            for count in [32.0, 33.0, -1.0, 1.5, f32::NAN] {
                assert_eq!(op.eval_binary(word, real(count)), None, "{op:?} by {count}");
            }
            assert_eq!(op.eval_binary(word, Lit::Int(1)), None, "{op:?}");
        }
    }

    /// The word arithmetic on the patterns where a signed, an unsigned and a
    /// widened reading of it differ. Each expectation is a literal.
    #[test]
    fn word_arithmetic_wraps_or_saturates_and_orders_as_its_name_says() {
        const MIN: i32 = i32::MIN;
        const MAX: i32 = i32::MAX;
        for (op, a, b, want) in [
            (OpKind::BitXor, 0b1100, 0b1010, 0b0110),
            (OpKind::BitXor, -1, MIN, MAX),
            (OpKind::ISub, MIN, 1, MAX),
            (OpKind::ISub, 0, MIN, MIN),
            (OpKind::IMul, MIN, -1, MIN),
            (OpKind::IMul, 0x0001_0001, 0x0001_0001, 0x0002_0001),
            (OpKind::IMul, -3, 5, -15),
            (OpKind::IMin, -1, 0, -1),
            (OpKind::IMin, MIN, MAX, MIN),
            (OpKind::IMax, -1, 0, 0),
            (OpKind::IMax, MIN, MAX, MAX),
            // `-1` is `2^32 - 1`: the greatest word, not the least.
            (OpKind::UMin, -1, 0, 0),
            (OpKind::UMin, MIN, MAX, MAX),
            (OpKind::UAddSat, MAX, 1, MIN),
            (OpKind::UAddSat, MAX, MAX, -2),
            (OpKind::UAddSat, MIN, MIN, -1),
            (OpKind::UAddSat, -1, 1, -1),
            (OpKind::UAddSat, -2, 1, -1),
        ] {
            let got = op.eval_binary(Lit::Int(a), Lit::Int(b));
            assert_eq!(got, Some(Lit::Int(want)), "{op:?}({a}, {b})");
            assert_eq!(op.eval_binary(real(1.0), real(2.0)), None, "{op:?}");
            assert_eq!(op.eval_binary(Lit::Int(a), real(2.0)), None, "{op:?}");
            let mask = Lit::Mask(true);
            let want_mask = (op == OpKind::BitXor).then_some(Lit::Mask(false));
            assert_eq!(op.eval_binary(mask, mask), want_mask, "{op:?}");
        }
    }

    /// `(UMin, UAddSat)` is a commutative semiring on the 32-bit words, by the
    /// folder's evaluation. The laws relate two ops and their identities, so
    /// they are checked here and not with either monoid alone.
    #[test]
    fn costs_are_a_commutative_semiring() {
        const FREE: Lit = Lit::Int(0);
        const DEAREST: Lit = Lit::Int(-1);
        // Both sides of zero, of the sign bit and of the ceiling, and pairs
        // whose sums land on each.
        let words = [
            0,
            1,
            2,
            0x3FFF_FFFF,
            0x7FFF_FFFE,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
            0xBFFF_FFFF,
            0xFFFF_FFFD,
            0xFFFF_FFFE,
            u32::MAX,
        ]
        .map(|word| Lit::Int(word as i32));
        let of = |op: OpKind, a, b| op.eval_binary(a, b).expect("total on words");
        let add = |a, b| of(OpKind::UAddSat, a, b);
        let min = |a, b| of(OpKind::UMin, a, b);
        for &a in &words {
            assert_eq!(add(a, FREE), a);
            assert_eq!(min(a, DEAREST), a);
            assert_eq!(add(a, DEAREST), DEAREST, "the dearest absorbs {a:?}");
            for &b in &words {
                assert_eq!(add(a, b), add(b, a), "{a:?} {b:?}");
                assert_eq!(min(a, b), min(b, a), "{a:?} {b:?}");
                for &c in &words {
                    assert_eq!(add(add(a, b), c), add(a, add(b, c)), "{a:?} {b:?} {c:?}");
                    assert_eq!(min(min(a, b), c), min(a, min(b, c)), "{a:?} {b:?} {c:?}");
                    assert_eq!(
                        add(a, min(b, c)),
                        min(add(a, b), add(a, c)),
                        "{a:?} {b:?} {c:?}"
                    );
                }
            }
        }
    }

    /// The bitwise ops take two words, and no real: the bits of a real are a
    /// word only through [`OpKind::Bits`].
    #[test]
    fn bitand_and_bitor_take_two_integers_and_no_real() {
        let (a, b) = (Lit::Int(0b1010), Lit::Int(0b0110));
        assert_eq!(OpKind::BitAnd.eval_binary(a, b), Some(Lit::Int(0b0010)));
        assert_eq!(OpKind::BitOr.eval_binary(a, b), Some(Lit::Int(0b1110)));
        for op in [OpKind::BitAnd, OpKind::BitOr, OpKind::IAdd] {
            assert_eq!(op.eval_binary(a, real(1.0)), None, "{op:?}");
            assert_eq!(op.eval_binary(real(1.0), b), None, "{op:?}");
            assert_eq!(op.eval_binary(real(1.0), real(1.0)), None, "{op:?}");
            assert_eq!(op.eval_binary(a, Lit::Mask(true)), None, "{op:?}");
        }
        assert_eq!(OpKind::Add.eval_binary(a, b), None);
        assert_eq!(OpKind::Lt.eval_binary(a, b), None);
    }

    /// The clear mask is `BitOr`'s identity, so it gives a word back; it is
    /// no other op's, and a set mask is no identity of `BitOr`.
    #[test]
    fn the_clear_mask_or_a_word_is_the_word() {
        let (word, clear) = (Lit::Int(5), Lit::Mask(false));
        assert_eq!(OpKind::BitOr.eval_binary(word, clear), Some(word));
        assert_eq!(OpKind::BitOr.eval_binary(clear, word), Some(word));
        assert_eq!(OpKind::BitOr.eval_binary(word, Lit::Mask(true)), None);
        assert_eq!(OpKind::BitOr.eval_binary(real(5.0), clear), None);
        for op in [OpKind::BitAnd, OpKind::BitXor, OpKind::IAdd] {
            assert_eq!(op.eval_binary(word, clear), None, "{op:?}");
        }
    }

    /// Two masks conjoin and disjoin as truths; a mask against a real has no
    /// meaning and is declined rather than blended.
    #[test]
    fn conjoin_and_disjoin_two_masks_and_decline_a_mask_against_a_real() {
        let (t, f) = (Lit::Mask(true), Lit::Mask(false));
        assert_eq!(OpKind::BitAnd.eval_binary(t, f), Some(f));
        assert_eq!(OpKind::BitAnd.eval_binary(t, t), Some(t));
        assert_eq!(OpKind::BitOr.eval_binary(t, f), Some(t));
        assert_eq!(OpKind::BitOr.eval_binary(f, f), Some(f));
        assert_eq!(OpKind::BitAnd.eval_binary(t, real(1.0)), None);
        assert_eq!(OpKind::Add.eval_binary(t, t), None);
        assert_eq!(OpKind::Lt.eval_binary(real(1.0), f), None);
    }

    #[test]
    fn return_none_from_eval_binary_for_a_unary_op() {
        assert_eq!(OpKind::Neg.eval_binary(real(1.0), real(2.0)), None);
    }
}

#[cfg(test)]
mod eval_ternary_arms {
    use super::OpKind;
    use crate::ir::lit::Lit;

    fn real(v: f32) -> Lit {
        Lit::Real(v)
    }

    #[test]
    fn compute_x_times_y_plus_z_for_mul_add() {
        assert_eq!(
            OpKind::MulAdd.eval_ternary(real(2.0), real(3.0), real(4.0)),
            Some(real(10.0))
        );
        assert_eq!(
            OpKind::MulAdd.eval_ternary(Lit::Mask(true), real(3.0), real(4.0)),
            None
        );
    }

    #[test]
    fn compute_z_minus_x_times_y_for_neg_mul_add() {
        assert_eq!(
            OpKind::NegMulAdd.eval_ternary(real(2.0), real(3.0), real(10.0)),
            Some(real(4.0))
        );
        assert_eq!(
            OpKind::NegMulAdd.eval_ternary(Lit::Mask(true), real(3.0), real(4.0)),
            None
        );
    }

    /// A bit matrix product by hand: which byte is which column, which bit is
    /// which row, and that each byte of the operand is its own vector.
    #[test]
    fn a_bit_matrix_product_joins_the_columns_a_byte_picks() {
        // Columns 0..8 are the bytes 0x10, 0x32, .., 0xfe.
        let (m0, m1) = (Lit::Int(0x7654_3210), Lit::Int(0xfedc_ba98_u32 as i32));
        // Bytes: none, bit 0, bit 7, bits 1 and 4.
        let x = Lit::Int(0x1280_0100);
        let xor = i32::from_le_bytes([0, 0x10, 0xfe, 0x32 ^ 0x98]);
        let or = i32::from_le_bytes([0, 0x10, 0xfe, 0x32 | 0x98]);
        assert_eq!(
            OpKind::BitMatXor.eval_ternary(m0, m1, x),
            Some(Lit::Int(xor))
        );
        assert_eq!(OpKind::BitMatOr.eval_ternary(m0, m1, x), Some(Lit::Int(or)));
        for op in [OpKind::BitMatXor, OpKind::BitMatOr] {
            assert_eq!(op.eval_ternary(real(1.0), m1, x), None, "{op:?}");
            assert_eq!(op.eval_ternary(m0, m1, real(1.0)), None, "{op:?}");
        }
    }

    /// `If` names an arm, whole: what the backends' bitwise blend computes
    /// for a mask. The arms may be of either type, and a condition that is
    /// not a mask has no answer.
    #[test]
    fn select_the_named_arm_by_the_mask_for_if() {
        let (t, f) = (Lit::Mask(true), Lit::Mask(false));
        let (y, z) = (real(7.0), real(9.0));
        assert_eq!(OpKind::If.eval_ternary(t, y, z), Some(y));
        assert_eq!(OpKind::If.eval_ternary(f, y, z), Some(z));
        assert_eq!(OpKind::If.eval_ternary(t, f, t), Some(f));
        assert_eq!(OpKind::If.eval_ternary(real(1.0), y, z), None);
        assert_eq!(
            OpKind::If.eval_ternary(real(f32::from_bits(u32::MAX)), y, z),
            None
        );
    }

    #[test]
    fn return_none_from_eval_ternary_for_a_binary_op() {
        assert_eq!(
            OpKind::Add.eval_ternary(real(1.0), real(2.0), real(3.0)),
            None
        );
    }
}

#[cfg(test)]
mod fold_is_platform_specific {
    use super::OpKind;
    use crate::ir::ShiftCount;
    use crate::ir::lit::Lit;

    #[test]
    fn decline_to_fold_min_and_max_on_nan_or_a_signed_zero_mismatch() {
        assert!(OpKind::Min.fold_is_platform_specific(&[f32::NAN, 1.0]));
        assert!(OpKind::Min.fold_is_platform_specific(&[1.0, f32::NAN]));
        assert!(OpKind::Max.fold_is_platform_specific(&[f32::NAN, 1.0]));
        assert!(OpKind::Min.fold_is_platform_specific(&[0.0, -0.0]));
        assert!(OpKind::Max.fold_is_platform_specific(&[-0.0, 0.0]));
        assert!(!OpKind::Min.fold_is_platform_specific(&[1.0, 2.0]));
        assert!(!OpKind::Max.fold_is_platform_specific(&[0.0, 0.0]));
        // No [a, b] pattern applies to the wrong arity, so it falls to `false`.
        assert!(!OpKind::Min.fold_is_platform_specific(&[1.0, 2.0, 3.0]));
    }

    #[test]
    fn decline_to_fold_gt_and_ge_only_when_an_operand_is_nan() {
        assert!(OpKind::Gt.fold_is_platform_specific(&[f32::NAN, 1.0]));
        assert!(OpKind::Ge.fold_is_platform_specific(&[1.0, f32::NAN]));
        assert!(!OpKind::Gt.fold_is_platform_specific(&[1.0, 2.0]));
        assert!(!OpKind::Ge.fold_is_platform_specific(&[1.0, 2.0]));
    }

    /// Every target rounds ties to even and keeps a zero's sign, so `Round`
    /// folds everywhere, and to that answer.
    #[test]
    fn round_folds_at_a_tie_and_keeps_the_sign_of_zero() {
        for (x, want) in [
            (2.5f32, 2.0f32),
            (3.5, 4.0),
            (-0.5, -0.0),
            (-1.5, -2.0),
            (-0.25, -0.0),
            (0.25, 0.0),
            (2.3, 2.0),
        ] {
            assert!(!OpKind::Round.fold_is_platform_specific(&[x]), "round({x})");
            let got = OpKind::Round
                .eval_unary(Lit::Real(x))
                .and_then(Lit::real)
                .expect("Round folds a real");
            assert_eq!(got.to_bits(), want.to_bits(), "round({x}) = {got}");
        }
    }

    #[test]
    fn decline_to_fold_trunc_to_int_on_nan_and_values_at_or_above_two_pow_31() {
        assert!(OpKind::TruncToInt.fold_is_platform_specific(&[f32::NAN]));
        assert!(OpKind::TruncToInt.fold_is_platform_specific(&[2_147_483_648.0]));
        // 2^31 - 128: the nearest f32 below the limit that is exactly
        // representable (2^31 - 1 itself rounds UP to 2^31 as an f32 literal).
        assert!(!OpKind::TruncToInt.fold_is_platform_specific(&[2_147_483_520.0]));
        // Both tiers agree in the negative-overflow direction — see the
        // function's doc for why.
        assert!(!OpKind::TruncToInt.fold_is_platform_specific(&[-2_147_483_648.0]));
        assert!(!OpKind::TruncToInt.fold_is_platform_specific(&[f32::NEG_INFINITY]));
    }

    #[test]
    fn decline_to_fold_shl_and_shr_on_a_count_outside_0_to_32_or_non_integral() {
        assert!(OpKind::Shl.fold_is_platform_specific(&[1.0, 32.0]));
        assert!(OpKind::Shr.fold_is_platform_specific(&[1.0, -1.0]));
        assert!(OpKind::Shl.fold_is_platform_specific(&[1.0, 1.5]));
        assert!(!OpKind::Shl.fold_is_platform_specific(&[1.0, 5.0]));
        assert!(!OpKind::Shr.fold_is_platform_specific(&[1.0, 0.0]));
        // `-0.0` is the integer 0, which every target shifts by: it folds.
        assert!(!OpKind::Shl.fold_is_platform_specific(&[1.0, -0.0]));
        assert!(!OpKind::Shr.fold_is_platform_specific(&[1.0, -0.0]));
    }

    /// The folder declines exactly the counts that are not a `ShiftCount`:
    /// one definition of a valid count, so no value is a count to one reader
    /// and not to another.
    #[test]
    fn the_folder_declines_a_shift_exactly_when_its_count_is_not_a_shift_count() {
        for count in [
            0.0,
            -0.0,
            1.0,
            31.0,
            32.0,
            -1.0,
            0.5,
            2.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            for op in [OpKind::Shl, OpKind::Shr, OpKind::Sar] {
                assert_eq!(
                    op.fold_is_platform_specific(&[1.0, count]),
                    ShiftCount::from_literal(count).is_none(),
                    "{op:?} by {count}"
                );
            }
        }
    }

    #[test]
    fn always_fold_mul_add_and_round_it_once() {
        // The inputs where one rounding and two disagree are the whole point:
        // that gap is precision, inside the contract, and never blocks a fold.
        let (a, b, c) = (1.0000001f32, 4097.0, 4097.0);
        assert_ne!(
            libm::fmaf(a, b, c).to_bits(),
            (core::hint::black_box(a * b) + c).to_bits()
        );
        assert!(!OpKind::MulAdd.fold_is_platform_specific(&[a, b, c]));
        assert_eq!(
            OpKind::MulAdd.eval_ternary(Lit::Real(a), Lit::Real(b), Lit::Real(c)),
            Some(Lit::Real(libm::fmaf(a, b, c)))
        );
    }

    #[test]
    fn always_fold_neg_mul_add_and_round_it_once() {
        // Cancellation witness: `a * b` rounds to `c`, so two-rounding `c - (a*b)`
        // collapses to 0 while single-rounding `fmaf(-a, b, c)` preserves the tail.
        let (a, b, c) = (1.0000001f32, 4097.0, 4097.0);
        assert_ne!(
            libm::fmaf(-a, b, c).to_bits(),
            (c - core::hint::black_box(a * b)).to_bits()
        );
        assert!(!OpKind::NegMulAdd.fold_is_platform_specific(&[a, b, c]));
        assert_eq!(
            OpKind::NegMulAdd.eval_ternary(Lit::Real(a), Lit::Real(b), Lit::Real(c)),
            Some(Lit::Real(libm::fmaf(-a, b, c)))
        );
    }

    #[test]
    fn always_decline_to_fold_recip_and_rsqrt() {
        assert!(OpKind::Recip.fold_is_platform_specific(&[2.0]));
        assert!(OpKind::Rsqrt.fold_is_platform_specific(&[4.0]));
    }

    #[test]
    fn never_decline_to_fold_an_ordinary_op_like_add_or_lt() {
        assert!(!OpKind::Add.fold_is_platform_specific(&[1.0, 2.0]));
        assert!(!OpKind::Lt.fold_is_platform_specific(&[1.0, 2.0]));
    }

    #[test]
    fn op_meaning_matches_ternary_semantics_on_exact_inputs() {
        let inputs = [Lit::Real(3.0), Lit::Real(5.0), Lit::Real(22.0)];
        for op in [OpKind::MulAdd, OpKind::NegMulAdd] {
            let meaning = op.meaning().expect("compound op has a meaning");
            assert!(meaning.all_ops(|p| matches!(p, OpKind::Add | OpKind::Sub | OpKind::Mul)));
            let via_meaning = meaning
                .eval(
                    |i| Some(inputs[i]),
                    |prim, v| prim.eval_unary(v),
                    |prim, l, r| prim.eval_binary(l, r),
                )
                .expect("meaning evaluates");
            let direct = op
                .eval_ternary(inputs[0], inputs[1], inputs[2])
                .expect("ternary evaluates");
            assert_eq!(via_meaning, direct, "mismatch for {op:?}");
        }
        assert!(OpKind::Add.meaning().is_none());
        assert!(OpKind::Sub.meaning().is_none());
        assert!(OpKind::Mul.meaning().is_none());
    }

    const SAMPLES: [f32; 9] = [
        0.0,
        -0.0,
        1.5,
        -1.5,
        3.0,
        -7.25,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];

    /// `Lit`'s equality is a real's, so a NaN is unequal to itself: compare
    /// folds by their bits.
    fn bits(lit: Option<Lit>) -> Option<u32> {
        lit.map(Lit::bits)
    }

    #[test]
    fn abs_diff_folds_as_the_magnitude_of_the_difference() {
        for a in SAMPLES {
            for b in SAMPLES {
                let difference = OpKind::Sub.eval_binary(Lit::Real(a), Lit::Real(b));
                let want = difference.and_then(|d| OpKind::Abs.eval_unary(d));
                let got = OpKind::AbsDiff.eval_binary(Lit::Real(a), Lit::Real(b));
                assert_eq!(bits(got), bits(want), "|{a} - {b}|");
            }
        }
        assert_eq!(
            OpKind::AbsDiff.eval_binary(Lit::Real(3.0), Lit::Real(5.0)),
            Some(Lit::Real(2.0))
        );
        // A real op: neither a mask nor a word is an operand.
        assert_eq!(
            OpKind::AbsDiff.eval_binary(Lit::Mask(true), Lit::Real(1.0)),
            None
        );
        assert_eq!(OpKind::AbsDiff.eval_binary(Lit::Int(3), Lit::Int(5)), None);
    }

    #[test]
    fn a_magnitude_comparison_folds_as_the_comparison_of_two_magnitudes() {
        for (fused, plain) in [
            (OpKind::AbsLt, OpKind::Lt),
            (OpKind::AbsLe, OpKind::Le),
            (OpKind::AbsGt, OpKind::Gt),
            (OpKind::AbsGe, OpKind::Ge),
        ] {
            for a in SAMPLES {
                for b in SAMPLES {
                    let want = plain.eval_binary(Lit::Real(a.abs()), Lit::Real(b.abs()));
                    let got = fused.eval_binary(Lit::Real(a), Lit::Real(b));
                    assert_eq!(got, want, "{fused:?}({a}, {b})");
                    assert!(
                        matches!(got, Some(Lit::Mask(_))),
                        "{fused:?} answers a mask, never a number"
                    );
                }
            }
            assert_eq!(fused.eval_binary(Lit::Mask(true), Lit::Real(1.0)), None);
        }
        // The sign of an operand is not read: -3 is the greater magnitude.
        assert_eq!(
            OpKind::AbsGt.eval_binary(Lit::Real(-3.0), Lit::Real(2.0)),
            Some(Lit::Mask(true))
        );
        assert_eq!(
            OpKind::AbsLt.eval_binary(Lit::Real(-3.0), Lit::Real(2.0)),
            Some(Lit::Mask(false))
        );
    }

    #[test]
    fn decline_to_fold_a_magnitude_gt_or_ge_with_a_nan_and_fold_the_rest() {
        for op in [OpKind::AbsGt, OpKind::AbsGe] {
            assert!(op.fold_is_platform_specific(&[f32::NAN, 1.0]));
            assert!(op.fold_is_platform_specific(&[1.0, f32::NAN]));
            assert!(!op.fold_is_platform_specific(&[-1.0, 2.0]));
            assert!(!op.fold_is_platform_specific(&[-0.0, 0.0]));
        }
        // Ordered on every target, like `Lt`/`Le`: a NaN answers false.
        for op in [OpKind::AbsLt, OpKind::AbsLe] {
            assert!(!op.fold_is_platform_specific(&[f32::NAN, 1.0]));
            assert_eq!(
                op.eval_binary(Lit::Real(f32::NAN), Lit::Real(1.0)),
                Some(Lit::Mask(false))
            );
        }
        // `FABD` and a subtract then a cleared sign bit agree everywhere.
        assert!(!OpKind::AbsDiff.fold_is_platform_specific(&[f32::NAN, 1.0]));
        assert!(!OpKind::AbsDiff.fold_is_platform_specific(&[-0.0, 0.0]));
    }

    #[test]
    fn the_absolute_fusions_state_their_meaning_in_unary_and_binary_steps() {
        let seen = |op: OpKind| {
            let mut steps = alloc::vec::Vec::new();
            assert!(op.meaning().expect("a meaning").all_ops(|p| {
                steps.push(p);
                true
            }));
            steps
        };
        assert_eq!(seen(OpKind::AbsDiff), [OpKind::Sub, OpKind::Abs]);
        assert_eq!(seen(OpKind::AbsLt), [OpKind::Abs, OpKind::Abs, OpKind::Lt]);
        assert_eq!(seen(OpKind::AbsLe), [OpKind::Abs, OpKind::Abs, OpKind::Le]);
        assert_eq!(seen(OpKind::AbsGt), [OpKind::Abs, OpKind::Abs, OpKind::Gt]);
        assert_eq!(seen(OpKind::AbsGe), [OpKind::Abs, OpKind::Abs, OpKind::Ge]);
        // A domain with no reading of a step has none of the op.
        let unreadable = OpKind::AbsDiff.meaning().expect("a meaning").eval(
            |_| Some(1u8),
            |_, _| None,
            |_, a, _| Some(a),
        );
        assert_eq!(unreadable, None);
    }
}
