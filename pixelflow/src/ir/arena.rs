//! Arena-allocated expression storage.
//!
//! [`ExprArena`] is a [`Dag`] of expression data, indexed by
//! [`ExprId`] (a 4-byte Copy handle, translated to and from the DAG's own
//! opaque `Id` at this file's boundary — `ExprId`'s numeric value tracks the
//! DAG's own dense position, so the translation is free). This eliminates
//! per-node Arc overhead and gives O(1) `len()` for node counting.
//! docs/archive/plans/2026-09-09-exprarena-on-dag.md is the staged migration that got
//! it here; [`crate::ir::dag`]'s module doc has the design this file follows.
//!
//! Construction interns: `push_var`/`push_binary`/… structurally
//! hash-cons, so two pushes of the same value — same shape, same children —
//! return the same [`ExprId`]. Kernels are pure, so that is simply the right
//! answer, not a cache: nothing downstream of an arena can observe *how many*
//! times equal content was pushed, only what is reachable from a root. What a
//! caller must not assume any more is that a `push_*` call returns a *fresh*
//! id — see docs/archive/plans/2026-09-09-exprarena-on-dag.md §5.2 for the callers
//! that assumption used to reach and how each was made safe under interning.
//!
//! The DAG's own storage is append-only and never deallocates before the
//! whole arena drops. [`ExprArena::clear`] truncates without deallocating,
//! ready for reuse.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::ir::KernelRef;
use crate::ir::dag::{Builder, Dag, Id, Node};
use crate::ir::expr::{Environment, ExprData};
use crate::ir::fold::{Binder, Bound, BoundEnd, Fold, FoldHeader, Monoid, Placeholder};
use crate::ir::kind::{ExpectedSort, OpKind, Signature, Sort, TypeError};
use crate::ir::lit::Lit;
use crate::ir::term::Term;

// An arena stores [`ExprData`], the one payload a term graph has in either
// phase (docs/compiler/2026-12-14-one-term-two-phases.md, P1): an operation
// is `Op(OpKind)` and its arity is its edge count, so a node is a function of
// what it is, never of which `push_*` built it — a `push_nary` over two
// children and a `push_binary` over the same two are one node. Its width is
// pinned in `expr.rs` (`what_a_node_costs_is_measured_not_budgeted`).

/// [`ExprId`] ⇄ [`Id`]: `ExprId`'s numeric value *is* the DAG's own dense
/// position, so the translation costs nothing and needs no side table.
/// Free functions, not methods, because both directions are used before an
/// `ExprArena` is fully in scope (building the children slice to pass to
/// `Builder::intern`).
fn to_dag_id(id: ExprId) -> Id {
    Id::from_index(id.0)
}

fn from_dag_id(id: Id) -> ExprId {
    ExprId(id.index())
}

/// The identity literal for `monoid` at `body_sort`: `BitOr` and `BitAnd` are
/// polymorphic over `Mask` and `Int`, so an `Int` body folds from `0i` / `-1i`
/// rather than `false` / `true`.
fn monoid_identity_for(monoid: Monoid, body_sort: Option<Sort>) -> Lit {
    match (monoid.op(), body_sort) {
        (OpKind::BitOr, Some(Sort::Int)) => Lit::Int(0),
        (OpKind::BitAnd, Some(Sort::Int)) => Lit::Int(-1),
        _ => monoid.identity(),
    }
}

/// Coordinate axes a lattice has, and so the coordinate `Var` indices: `X = 0`,
/// `Y = 1`.
///
/// There were four. Z and W had extent 1 in every production call — an axis
/// that never varies is not an axis — so they left the language and the
/// scalars they carried became [`UniformDecl`]s
/// (docs/archive/plans/2026-09-06-lattice-is-the-index.md).
pub const COORD_AXES: usize = 2;

/// Binder slots a backend's lattice traversal reserves around every kernel
/// (the CPU's: row, column and lane), so a kernel may nest only
/// [`KERNEL_BINDER_CAPACITY`] folds of its own. The language's side of a
/// contract the backend's traversal (`pixelflow-codegen`'s `Collapse`) keeps.
pub const COLLAPSE_BINDERS: usize = 3;

/// Maximum number of user folds that may be live when a kernel is collapsed.
pub const KERNEL_BINDER_CAPACITY: usize = (Binder::COUNT - COLLAPSE_BINDERS) / 2;

const _: () = assert!(Binder::COUNT >= COLLAPSE_BINDERS);

/// One of the [`COORD_AXES`]: the `Var` a kernel reads a coordinate
/// through, and the axis a derivative is taken along.
///
/// The one numbering of the axes: `Kernel::x`/`y` and `kernel!`'s `X`/`Y`
/// read them by it, and a derivative names its axis by it
/// ([`library::derivative`](crate::ir::library::derivative)).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Axis {
    /// `Var(0)`: the column.
    X = 0,
    /// `Var(1)`: the row.
    Y = 1,
}

impl Axis {
    /// Every axis, in `Var` order: axis `i` is `ALL[i]`.
    pub(crate) const ALL: [Self; COORD_AXES] = [Self::X, Self::Y];

    /// The `Var` index this axis is read through.
    #[must_use]
    pub const fn var(self) -> u8 {
        self as u8
    }

    /// Zero-based axis ordinal (`0..COORD_AXES`).
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// Look up an axis by its zero-based ordinal.
    #[must_use]
    pub(crate) const fn from_index(index: usize) -> Option<Self> {
        if index < COORD_AXES {
            Some(Self::ALL[index])
        } else {
            None
        }
    }

    /// The axis a derivative's second operand spells: the literal
    /// [`library::derivative`](crate::ir::library::derivative) writes, `0.0` for
    /// `X` and `1.0` for `Y`. `None` for any other number. `-0.0` is the
    /// integer 0, so it names `X`.
    #[must_use]
    pub fn from_literal(literal: f32) -> Option<Self> {
        Self::ALL.into_iter().find(|axis| axis.literal() == literal)
    }

    /// The literal that spells this axis as a derivative's second operand.
    #[must_use]
    pub fn literal(self) -> f32 {
        f32::from(self.var())
    }
}

/// Why [`ExprArena::close_over`] built no fold: the body already binds every
/// [`Binder`], so the fold would be one deeper than the index space
/// ([`Binder::COUNT`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IndexSpaceFull;

/// A fold whose body is being built: what [`ExprArena::open_fold`] hands
/// out and [`ExprArena::close_fold`] takes back — the arena the fold is
/// built into, set aside while its body is built in a copy, and the
/// placeholder the body reads as its index.
///
/// Not `Clone`: one fold is closed once, and the arena it holds is put back
/// exactly then.
#[must_use = "an open fold is closed with `ExprArena::close_fold`, which restores the arena"]
pub struct OpenFold {
    enclosing: ExprArena,
    placeholder: Placeholder,
    index: ExprId,
}

impl OpenFold {
    /// The fold's index, as the body reads it: a placeholder identity until
    /// [`ExprArena::close_fold`] chooses the binder and renames it.
    #[must_use]
    pub fn index(&self) -> ExprId {
        self.index
    }
}

/// What a builder closes a fold's body over ([`ExprArena::close_over`]): the
/// fold's algebra and its bounds, each a literal or a term in the arena the
/// body is built in. The binder is `close_over`'s to choose, so it is not
/// here.
///
/// A value bound is a term like any other, built where the body is before the
/// fold closes (`Kernel::over_values` splices it beside the body). One that is
/// a literal naming a count is read into the fold when it closes, and is not
/// copied.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FoldTerms {
    /// The algebra the fold combines under.
    pub monoid: Monoid,
    /// The first bound.
    pub lo: Bound<ExprId>,
    /// The last bound.
    pub hi: Bound<ExprId>,
}

/// Parts of a general fold `Fold { init, lo..hi, |i, acc| step }` to close
/// over its two placeholders via [`ExprArena::close_over_fold`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FoldClosure {
    /// Initial accumulator value.
    pub init: ExprId,
    /// Step body reading `index` and `acc`.
    pub step: ExprId,
    /// Placeholder standing for the loop index.
    pub index: Placeholder,
    /// Placeholder standing for the loop-carried accumulator.
    pub acc: Placeholder,
    /// Half-open `[lo, hi)` bounds.
    pub bounds: [Bound<ExprId>; 2],
}

/// The `Var` indices Z and W had. Reserved, never reissued: a reduction
/// binder taking one of them would make an arena written before the change
/// read back as a different program.
pub(crate) const RETIRED_COORD_AXES: [u8; 2] = [2, 3];

/// The first `Var` index a reduction binder takes.
///
/// Binder indices are dense from here, and *here* is past the reserved
/// `RETIRED_COORD_AXES` rather than past [`COORD_AXES`] — which is what
/// keeps them where they were when there were four axes. The gap between
/// the two is the reason `Var`'s three meanings do not collide.
pub const REDUCE_BINDER_BASE: u8 = COORD_AXES as u8 + RETIRED_COORD_AXES.len() as u8;

/// How many reduction binders the index space holds, starting at
/// [`REDUCE_BINDER_BASE`] — the depth of nested folds a program may carry.
///
/// Every bit of a [`Variance`](crate::ir::variance::Variance) past the
/// coordinates and the retired axes, and not a number chosen on its own:
/// the control plane is 64-bit, so the bitset is a `u64` and the binders
/// are what it has room for. It was four, sized to the deepest kernel then
/// written; the lattice's own three folds (docs/archive/plans/2026-09-16-collapse-is-a-fold.md
/// §2.1) nest *outside* a kernel's, and would have left one for the kernel.
pub(crate) const REDUCE_BINDERS: u8 = u64::BITS as u8 - REDUCE_BINDER_BASE;

// ───────────────────────────────────────── ExprId ─────────────────────────────

/// A node's position in one [`ExprArena`]. Copy, 4 bytes, no refcount.
///
/// Only the arena mints one (a `push_*`, [`ExprArena::id_of`]) and only the
/// arena reads it ([`ExprArena::at`]): the field is private, so an id cannot
/// be forged from an integer or spent as an index into a side array. A side
/// table is [`Dag::side_table`](crate::ir::dag::Dag::side_table), indexed by
/// [`Node`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct ExprId(u32);

// ───────────────────────────────────────── Buffers ────────────────────────────

/// Slot index into an [`ExprArena`]'s buffer table. Copy, 2 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct BufferId(pub u16);

/// Which block of memory a declaration refers to, independent of any arena.
///
/// [`BufferId`] is a slot index into *one* arena's table, so it cannot answer
/// "the same buffer?" across a merge — two fragments each call their own
/// buffer slot 0. Extents cannot answer it either: two atlases of equal size
/// are a coincidence, not a fact, and treating them as one would bind a single
/// pointer for both and silently read the wrong pixels.
///
/// So identity is provenance. You get one by minting it, and copy it into
/// every declaration that names that memory; nothing else can collide with it.
///
/// Still 32 bits, unlike [`UniformIdentity`]: buffers are leaving the
/// language (docs/language/2026-09-25-the-language-is-kernel.md §1.6), so their
/// widths are left where they are rather than widened on the way out.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct BufferIdentity(u32);

impl BufferIdentity {
    /// The counter value it was minted at: unique among buffers.
    pub(crate) fn instance(self) -> u64 {
        u64::from(self.0)
    }

    /// Mint an identity distinct from every other in this process.
    ///
    /// # Panics
    ///
    /// Panics if the counter is exhausted, rather than wrapping onto a live
    /// identity and aliasing two unrelated buffers.
    #[must_use]
    pub fn mint() -> Self {
        static NEXT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
        let id = u32::try_from(mint_identity(&NEXT, "BufferIdentity"))
            .unwrap_or_else(|_| panic!("BufferIdentity: counter exhausted"));
        Self(id)
    }
}

/// The one counter discipline behind every provenance identity, at the
/// control plane's width.
///
/// `fetch_add` + assert was wrong: the add WRAPS before the assert fires, so
/// if that panic is ever caught — or merely unwinds a non-fatal worker thread
/// — the counter has already returned to 0 and the next mint hands out an
/// identity that is still live. Two unrelated buffers (or uniforms) would
/// then compare identical and merge into one splice/JIT slot. `try_update`
/// declining to store leaves the counter permanently exhausted instead.
fn mint_identity(counter: &core::sync::atomic::AtomicU64, what: &str) -> u64 {
    counter
        .try_update(
            core::sync::atomic::Ordering::Relaxed,
            core::sync::atomic::Ordering::Relaxed,
            |n| n.checked_add(1),
        )
        .unwrap_or_else(|_| panic!("{what}: counter exhausted"))
}

/// Declaration of a bound memory buffer: the static shape of a collapsed
/// lattice. The extents are part of the IR (like a `Const`) even though the
/// contents are bound later, at JIT-compile time. Static extents are what
/// allow the emitter to fold address arithmetic, drop provably in-bounds
/// clamps, and unroll reduction loops.
///
/// Layout is row-major with `stride == width`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct BufferDecl {
    /// Which memory this names. Two declarations of the same buffer must carry
    /// the same identity — that is what lets a merge collapse them into one
    /// slot instead of binding the pointer twice.
    pub id: BufferIdentity,
    /// X extent (samples per row).
    pub width: u32,
    /// Y extent (number of rows).
    pub height: u32,
}

// ───────────────────────────────────────── Uniforms ───────────────────────────

/// Slot index into an [`ExprArena`]'s uniform table. Copy, 8 bytes. Not an
/// identity: two arenas each call their own first uniform slot 0.
///
/// 64 bits because nothing bounds how many arguments a program takes — a
/// glyph carries ten per piece and a font decides the piece count — and a
/// narrower slot was a limit on the language nobody chose (the `u16` it used
/// to be capped a kernel at 65,535 arguments through an assertion in
/// [`ExprArena::declare_uniform`]). The hardware's widths are applied where
/// the hardware sets them: the encoder that turns a slot into a
/// displacement.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct UniformId(pub u64);

/// Which uniform a declaration refers to, independent of any arena.
///
/// A uniform is a scalar that is invariant across the lattice and supplied
/// at call time — the JIT tier's spelling of a builder's struct field. Its
/// identity is the *instance*: two instances of the same builder are two
/// factors of the kernel's parameter space, and one instance read from
/// twenty places is one factor. Neither a name nor a fragment-local index can
/// say that across a splice, so, exactly as for [`BufferIdentity`], identity
/// is provenance: minted once, copied into every declaration of the instance.
///
/// It also remembers which [`Parameter`] it is an instance of, when it is one:
/// a composition keeps identities, so it keeps what each argument is for.
#[derive(Clone, Copy, Debug)]
pub struct UniformIdentity {
    instance: u64,
    parameter: Option<&'static Parameter>,
}

/// Intern an unnamed portable [`Parameter`] carrying `admits` and `stage` so
/// [`UniformIdentity`] stays 16 bytes (keeping [`UniformDecl`] at 24 bytes and
/// `ENode` at 32 bytes) without losing portable domain or binding-stage
/// assumptions.
fn intern_portable(admits: Admits, stage: BindingStage) -> &'static Parameter {
    use alloc::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    type InternKey = (BindingStage, (u8, u32, u32));
    type InternMap = BTreeMap<InternKey, &'static Parameter>;
    static INTERNED: OnceLock<Mutex<InternMap>> = OnceLock::new();
    let map = INTERNED.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = map
        .lock()
        .expect("the admits intern table's lock is poisoned: an insert panicked");
    guard
        .entry((stage, admits.canonical_bits()))
        .or_insert_with(|| {
            alloc::boxed::Box::leak(alloc::boxed::Box::new(Parameter {
                of: "",
                name: "",
                admits,
                stage,
            }))
        })
}

/// When a value is supplied and held fixed
/// (`docs/language/2026-12-23-schedule-parameters.md`).
///
/// The stage order is `Static ≤ Schedule ≤ Frame ≤ Evaluation`. An earlier
/// value may be read later; a later value (such as a per-frame [`Uniform`](crate::Uniform))
/// may never silently satisfy an earlier stage (such as a loop bound).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BindingStage {
    /// Fixed at Rust / AOT build time (literals, static trip counts).
    Static = 0,
    /// Fixed for one scheduled plan / setup (extents, loop counts).
    Schedule = 1,
    /// Supplied per frame / call (gain, tint, animation time, branch selector).
    Frame = 2,
    /// Varying across lattice coordinates or fold binders (`X`, `Y`, `i`).
    Evaluation = 3,
}

impl BindingStage {
    /// Wire/ABI byte tag for this binding stage.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    /// Decode a binding stage from its wire/ABI byte tag.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Static),
            1 => Some(Self::Schedule),
            2 => Some(Self::Frame),
            3 => Some(Self::Evaluation),
            _ => None,
        }
    }
}

/// A parameter as its author wrote it: `name`, of the kernel `of`.
///
/// Two parameters are the same when they are one `static`, never when they
/// are spelled alike: two entries may both be called `hero`.
#[derive(Debug)]
pub struct Parameter {
    /// The kernel it is a parameter of.
    pub of: &'static str,
    /// Its name there; a record's field is `param.field`.
    pub name: &'static str,
    /// The values its type has.
    pub admits: Admits,
    /// When this parameter is supplied (`Frame` for ordinary uniforms,
    /// `Schedule` for loop-bound / schedule parameters).
    pub stage: BindingStage,
}

/// Which values an argument takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Admits {
    /// Any finite number.
    Finite,
    /// A finite number between these two, both inside.
    Within([f32; 2]),
    /// A whole number from 0 to this one: which variant of an enum it is.
    Whole(u32),
    /// An inclusive interval of integer counts.
    Count([u32; 2]),
}

impl Admits {
    /// Whether `value` is one of them.
    #[must_use]
    pub fn contains(self, value: f32) -> bool {
        value.is_finite()
            && match self {
                Self::Finite => true,
                Self::Within([lo, hi]) => (lo..=hi).contains(&value),
                // `f64` holds every `u32` and every `f32` exactly.
                Self::Count([lo, hi]) => {
                    let x = f64::from(value);
                    (f64::from(lo)..=f64::from(hi)).contains(&x) && x % 1.0 == 0.0
                }
                Self::Whole(greatest) => {
                    let value = f64::from(value);
                    (0.0..=f64::from(greatest)).contains(&value) && value % 1.0 == 0.0
                }
            }
    }

    /// Whether this domain is well-formed (no NaN endpoints and `lo <= hi`).
    /// Open-ended `Within` bounds (`-inf` / `+inf`) are valid.
    #[must_use]
    pub fn is_valid(self) -> bool {
        match self {
            Self::Finite | Self::Whole(_) => true,
            Self::Within([lo, hi]) => !lo.is_nan() && !hi.is_nan() && lo <= hi,
            Self::Count([lo, hi]) => lo <= hi,
        }
    }

    /// Whether every value admitted by `self` is also admitted by `superset`.
    /// Used at link boundaries so a wider caller can never silently satisfy a
    /// narrower specialization.
    #[must_use]
    pub fn is_subset_of(self, superset: Self) -> bool {
        if !self.is_valid() || !superset.is_valid() {
            return false;
        }
        match (self, superset) {
            (_, Self::Finite) => true,
            (Self::Finite, Self::Within([lo, hi])) => {
                lo == f32::NEG_INFINITY && hi == f32::INFINITY
            }
            (Self::Finite, Self::Whole(_) | Self::Count(_)) => false,
            (Self::Count([a, b]), Self::Count([c, d])) => a >= c && b <= d,
            (Self::Count([_, b]), Self::Whole(m)) => b <= m,
            (Self::Count([a, b]), Self::Within([lo, hi])) => {
                f64::from(a) >= f64::from(lo) && f64::from(b) <= f64::from(hi)
            }
            (Self::Whole(m), Self::Whole(n)) => m <= n,
            (Self::Whole(m), Self::Count([c, d])) => c == 0 && m <= d,
            (Self::Whole(m), Self::Within([lo, hi])) => {
                f64::from(lo) <= 0.0 && f64::from(m) <= f64::from(hi)
            }
            (Self::Within([a, b]), Self::Within([c, d])) => a >= c && b <= d,
            (Self::Within([a, b]), Self::Count([c, d])) => {
                a == b && Self::Count([c, d]).contains(a)
            }
            (Self::Within([a, b]), Self::Whole(m)) => a == b && Self::Whole(m).contains(a),
        }
    }

    /// Portable canonical key tuple `(tag, lo_bits, hi_bits)` for hashing and
    /// ordering without process-local state (`-0.0` canonicalized to `+0.0`).
    #[must_use]
    pub fn canonical_bits(self) -> (u8, u32, u32) {
        let canon = |x: f32| {
            if x == 0.0 {
                0.0f32.to_bits()
            } else {
                x.to_bits()
            }
        };
        match self {
            Self::Finite => (0, 0, 0),
            Self::Within([lo, hi]) => (1, canon(lo), canon(hi)),
            Self::Whole(max) => (2, 0, max),
            Self::Count([lo, hi]) => (3, lo, hi),
        }
    }

    /// Append the canonical portable byte encoding of `self` to `out`.
    pub fn encode_canonical(self, out: &mut alloc::vec::Vec<u8>) {
        let (tag, a, b) = self.canonical_bits();
        out.push(tag);
        match self {
            Self::Finite => {}
            Self::Within(_) | Self::Count(_) => {
                out.extend_from_slice(&a.to_le_bytes());
                out.extend_from_slice(&b.to_le_bytes());
            }
            Self::Whole(_) => {
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
    }

    /// Decode a canonical portable byte encoding of [`Admits`], advancing
    /// `input` on success. Rejects unknown tags and malformed bounds.
    #[must_use]
    pub fn decode_canonical(input: &mut &[u8]) -> Option<Self> {
        let (&tag, rest) = input.split_first()?;
        let (admits, rest) = match tag {
            0 => (Self::Finite, rest),
            1 => {
                if rest.len() < 8 {
                    return None;
                }
                let lo = f32::from_le_bytes(rest[0..4].try_into().ok()?);
                let hi = f32::from_le_bytes(rest[4..8].try_into().ok()?);
                (Self::Within([lo, hi]), &rest[8..])
            }
            2 => {
                if rest.len() < 4 {
                    return None;
                }
                let max = u32::from_le_bytes(rest[0..4].try_into().ok()?);
                (Self::Whole(max), &rest[4..])
            }
            3 => {
                if rest.len() < 8 {
                    return None;
                }
                let lo = u32::from_le_bytes(rest[0..4].try_into().ok()?);
                let hi = u32::from_le_bytes(rest[4..8].try_into().ok()?);
                (Self::Count([lo, hi]), &rest[8..])
            }
            _ => return None,
        };
        if !admits.is_valid() {
            return None;
        }
        *input = rest;
        Some(admits)
    }
}

impl core::fmt::Display for Admits {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Finite => write!(f, "a finite number"),
            Self::Within([lo, hi]) => write!(f, "in {lo}..={hi}"),
            Self::Count([lo, hi]) => write!(f, "a count in {lo}..={hi}"),
            Self::Whole(greatest) => write!(f, "a whole number in 0..={greatest}"),
        }
    }
}

impl core::fmt::Display for Parameter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "`{}.{}`", self.of, self.name)
    }
}

impl core::fmt::Display for UniformIdentity {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.parameter {
            Some(parameter) if !parameter.of.is_empty() || !parameter.name.is_empty() => {
                write!(f, "{parameter}")
            }
            _ => write!(f, "unnamed uniform {}", self.instance),
        }
    }
}

// The instance alone: what an argument is called is not which one it is.
impl PartialEq for UniformIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.instance == other.instance
    }
}

impl Eq for UniformIdentity {}

impl core::hash::Hash for UniformIdentity {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.instance.hash(state);
    }
}

impl PartialOrd for UniformIdentity {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for UniformIdentity {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.instance.cmp(&other.instance)
    }
}

impl UniformIdentity {
    /// The counter value it was minted at: unique among uniforms.
    pub(crate) fn instance(self) -> u64 {
        self.instance
    }

    /// The values it takes: its parameter's or minted portable domain.
    #[must_use]
    pub fn admits(self) -> Admits {
        self.parameter.map_or(Admits::Finite, |p| p.admits)
    }

    /// When this parameter is supplied: [`BindingStage::Schedule`] for a
    /// schedule parameter (loop count), [`BindingStage::Frame`] for an
    /// ordinary uniform.
    #[must_use]
    pub fn stage(self) -> BindingStage {
        self.parameter.map_or(BindingStage::Frame, |p| p.stage)
    }

    /// Mint an identity for a [`ScheduleParam`](crate::ir::ScheduleParam),
    /// fixed at [`BindingStage::Schedule`] with count domain
    /// `0..=Fold::EXACT_BOUND`.
    ///
    /// # Panics
    ///
    /// As [`UniformIdentity::mint`].
    #[must_use]
    pub fn mint_schedule() -> Self {
        let admits = Admits::Count([0, crate::ir::fold::Fold::EXACT_BOUND as u32]);
        Self {
            parameter: Some(intern_portable(admits, BindingStage::Schedule)),
            ..Self::mint()
        }
    }

    /// A fresh instance of `parameter`.
    ///
    /// # Panics
    ///
    /// As [`UniformIdentity::mint`].
    #[must_use]
    pub fn of(parameter: &'static Parameter) -> Self {
        Self {
            parameter: Some(parameter),
            ..Self::mint()
        }
    }

    /// Mint a fresh unnamed identity carrying a portable admitted domain
    /// (used when deserializing constrained wire IR without a `'static Parameter`).
    ///
    /// # Panics
    ///
    /// Panics if `admits` is malformed (`!admits.is_valid()`) or if the counter
    /// is exhausted.
    #[must_use]
    pub fn mint_admitting(admits: Admits) -> Self {
        Self::mint_admitting_at_stage(admits, BindingStage::Frame)
    }

    /// Mint a fresh unnamed identity carrying a portable admitted domain and
    /// [`BindingStage`] (used when deserializing wire IR without a `'static Parameter`).
    ///
    /// # Panics
    ///
    /// Panics if `admits` is malformed (`!admits.is_valid()`) or if the counter
    /// is exhausted.
    #[must_use]
    pub fn mint_admitting_at_stage(admits: Admits, stage: BindingStage) -> Self {
        assert!(admits.is_valid(), "malformed uniform admits: {admits:?}");
        if admits == Admits::Finite && stage == BindingStage::Frame {
            return Self::mint();
        }
        Self {
            parameter: Some(intern_portable(admits, stage)),
            ..Self::mint()
        }
    }

    /// Whether this is an instance of `parameter`: that very `static`.
    #[must_use]
    pub fn is(self, parameter: &'static Parameter) -> bool {
        self.parameter.is_some_and(|p| core::ptr::eq(p, parameter))
    }

    /// Mint an identity distinct from every other in this process.
    ///
    /// # Panics
    ///
    /// Panics if the counter is exhausted, rather than wrapping onto a live
    /// identity and aliasing two unrelated uniforms.
    #[must_use]
    pub fn mint() -> Self {
        static NEXT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
        Self {
            instance: mint_identity(&NEXT, "UniformIdentity"),
            parameter: None,
        }
    }
}

/// Declaration of a uniform: its identity plus the value the kernel holds
/// for it when nothing has been bound, or none, for an argument that must be
/// bound before the kernel runs.
///
/// Compared and hashed by the default's *bit pattern*, so a declaration is a
/// plain key: `-0.0` and `0.0` are two defaults, and a NaN default is equal
/// to itself.
#[derive(Clone, Copy, Debug)]
pub struct UniformDecl {
    /// Which instance this names.
    pub id: UniformIdentity,
    /// The value bound when no block supplies one; `None` when a block must.
    pub default: Option<f32>,
}

impl UniformDecl {
    fn default_bits(&self) -> Option<u32> {
        self.default.map(f32::to_bits)
    }
}

impl PartialEq for UniformDecl {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.default_bits() == other.default_bits()
    }
}

impl Eq for UniformDecl {}

impl core::hash::Hash for UniformDecl {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.default_bits().hash(state);
    }
}

// By the default's bits, as `Eq` and `Hash` are: an order on the `f32` itself
// would not be total (NaN) and would tie `-0.0` with `0.0`, two declarations
// this type distinguishes.
impl PartialOrd for UniformDecl {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for UniformDecl {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.id
            .cmp(&other.id)
            .then_with(|| self.default_bits().cmp(&other.default_bits()))
    }
}

// ───────────────────────────────────── ExprArena ─────────────────────────────

/// Arena-allocated expression storage. Append-only, O(1) drop.
///
/// A [`Builder<ExprData>`](crate::ir::dag::Builder) rather than a
/// [`Dag`]: unlike `Kernel`, which builds once per
/// combinator call and freezes into a [`Rooted`](crate::ir::dag::Rooted), an
/// `ExprArena` is grown by an unbounded number of `push_*` calls over its
/// whole lifetime — every combinator, every rewrite, every corpus read —
/// so it needs the always-growable builder, never the frozen shape.
#[derive(Clone)]
pub struct ExprArena {
    builder: Builder<ExprData>,
    /// Per-node sort column, parallel to `builder.dag()` (indexed by `ExprId`).
    /// Filled at push from the node's signature and its children's sorts.
    /// `None` only for an unconstrained fold binder (`Var(i >= REDUCE_BINDER_BASE)`
    /// or `Placeholder`) or a polymorphic op over bare binders.
    sorts: Vec<Option<Sort>>,
    /// The buffer and uniform declarations, indexed by [`BufferId`] and
    /// [`UniformId`]: the same [`Environment`] a finished kernel carries
    /// (docs/compiler/2026-12-14-one-term-two-phases.md §1.2). Shapes are
    /// static IR and contents are bound at JIT time; uniform values are
    /// bound per call.
    env: Environment,
}

impl Default for ExprArena {
    fn default() -> Self {
        Self::new()
    }
}

// A splice either substitutes existing values or follows one certified
// implementation of each encountered precision obligation.
enum Substitution<'a> {
    Values(&'a [(ExprId, ExprId)]),
    Precision(&'a dyn Fn(ExprId) -> usize),
}

impl ExprArena {
    /// Create an empty arena.
    #[must_use]
    pub fn new() -> Self {
        Self {
            builder: Builder::new(),
            sorts: Vec::new(),
            env: Environment::new(),
        }
    }

    /// Create an arena pre-allocated for `n` nodes.
    #[must_use]
    pub fn with_capacity(n: usize) -> Self {
        Self {
            builder: Builder::with_capacity(n, n),
            sorts: Vec::with_capacity(n),
            env: Environment::new(),
        }
    }

    /// Truncate to zero nodes without deallocating backing storage.
    pub fn clear(&mut self) {
        self.builder.clear();
        self.sorts.clear();
        self.env.buffers.clear();
        self.env.uniforms.clear();
    }

    /// Number of nodes in the arena. This is the O(1) node count.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.builder.dag().len()
    }

    /// Returns `true` if the arena contains no nodes.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.builder.dag().is_empty()
    }

    // ───────────────────── the term view ──────────────────────

    /// The term rooted at `id`: its node and this arena's declarations,
    /// borrowed (docs/compiler/2026-12-14-one-term-two-phases.md, P2).
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of bounds.
    #[must_use]
    pub fn term(&self, id: ExprId) -> Term<'_> {
        Term::new(self.at(id), &self.env)
    }

    /// The node at `id`, as the handle every reader takes.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of bounds.
    #[must_use]
    pub fn at(&self, id: ExprId) -> Node<'_, ExprData> {
        self.builder.dag().get(id.0)
    }

    /// The id naming `node` in this arena: [`at`](Self::at)'s inverse.
    ///
    /// # Panics
    ///
    /// Panics if `node` belongs to another graph — another arena, a clone
    /// of this one, or a kernel's layout — whose position would name an
    /// unrelated node here.
    #[must_use]
    pub fn id_of(&self, node: Node<'_, ExprData>) -> ExprId {
        assert!(
            self.builder.dag().owns(node),
            "ExprArena::id_of: the node belongs to another graph; splice its term in first"
        );
        ExprId(node.index())
    }

    /// The graph built so far.
    #[must_use]
    pub fn dag(&self) -> &Dag<ExprData> {
        self.builder.dag()
    }

    /// Build `term` in this arena, returning its root here: the one copy of
    /// a term into an open graph (P4, `⟦self.term(splice_term(t))⟧ = ⟦t⟧`,
    /// with an equal canonical form).
    ///
    /// Every declaration `term`'s environment makes joins this arena's, in
    /// the term's own order and read or not, before any node is built — a
    /// declaration order is a positional binding, and a composition keeps
    /// the receiver's then each operand's (`expr::splice`, and
    /// docs/language/2026-12-14-composition-shares.md). One identity is one
    /// slot; one identity declared two ways is refused.
    ///
    /// The nodes `term` reaches, and only those, are interned in their
    /// graph's order, children first: into an empty arena that reproduces
    /// the positions a whole-graph conversion gives a graph with no garbage.
    ///
    /// # Panics
    ///
    /// Panics on a declaration this arena already holds with other extents
    /// or another default, and on anything the `push_*` it is built through
    /// refuses.
    pub fn splice_term(&mut self, term: Term<'_>) -> ExprId {
        let source = term.env();
        let buffer_slot: Vec<BufferId> = source
            .buffers
            .iter()
            .map(|&decl| self.env.slot_for_buffer(decl))
            .collect();
        let uniform_slot: Vec<UniformId> = source
            .uniforms
            .iter()
            .map(|&decl| self.env.slot_for_uniform(decl))
            .collect();
        let root = term.node();
        let dag = root.dag();
        let mut reached = dag.side_table(false);
        for n in root.descendants() {
            reached[n] = true;
        }
        let mut built = dag.side_table(None);
        for n in dag.iter().filter(|&n| reached[n]) {
            let children: Vec<ExprId> = n
                .children()
                .map(|c| built[c].expect("splice_term: a child is built before its parent"))
                .collect();
            let id = match n.get() {
                ExprData::Var(i) => self.push_var(*i),
                ExprData::Placeholder(identity) => self.push_placeholder(*identity),
                ExprData::Const(lit) => self.push_lit(*lit),
                ExprData::Param(i) => self.push_param(*i),
                ExprData::Buffer(b) => self.push_buffer(buffer_slot[b.0 as usize]),
                ExprData::Uniform(u) => self.push_uniform(uniform_slot[u.0 as usize]),
                ExprData::Ref(referent) => self.push_ref(referent.clone()),
                ExprData::Apply(referent) => {
                    self.push_apply(referent.clone(), children[0], children[1])
                }
                ExprData::Precision(c) => self.push_precision(c.clone(), &children),
                ExprData::Fold(header) => {
                    let (lo, hi) = header.attach(children[2..].iter().copied());
                    self.push_fold(header.fold(), [lo, hi], [children[0], children[1]])
                }
                ExprData::Op(op) => match *children.as_slice() {
                    [a] => self.push_unary(*op, a),
                    [a, b] => self.push_binary(*op, a, b),
                    [a, b, c] => self.push_ternary(*op, a, b, c),
                    _ => self.push_nary(*op, &children),
                },
            };
            built[n] = Some(id);
        }
        built[root].expect("splice_term: the root is reached from itself")
    }

    // ───────────────────── push helpers ──────────────────────

    /// The `Sort` of the node at `id`, filled at push time from its
    /// signature and its children's sorts.
    ///
    /// A bare fold binder (`Var(i >= REDUCE_BINDER_BASE)` or `Placeholder`)
    /// reports `Sort::Real` here (fold indices are `Real` until T6);
    /// `Self::node_sort` preserves its unconstrained standing for
    /// signature checking.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of bounds.
    #[inline]
    #[must_use]
    pub fn sort(&self, id: ExprId) -> Sort {
        self.sorts[id.0 as usize].unwrap_or(Sort::Real)
    }

    /// The raw per-node sort entry: `None` for an unconstrained fold binder.
    #[inline]
    #[must_use]
    pub(crate) fn node_sort(&self, id: ExprId) -> Option<Sort> {
        self.sorts[id.0 as usize]
    }

    /// Intern `data` with `children`, translating to and from this file's
    /// [`ExprId`] boundary — the one choke point every `push_*` method
    /// spends its arguments through. Structural: two pushes of equal `data`
    /// over equal `children` return the same id (see the module doc).
    fn intern(&mut self, data: ExprData, children: &[ExprId], _sort: Option<Sort>) -> ExprId {
        let dag_children: Vec<Id> = children.iter().copied().map(to_dag_id).collect();
        let id = from_dag_id(super::variance::At::compose(
            &mut self.builder,
            data,
            &dag_children,
        ));
        while self.sorts.len() < self.builder.dag().len() {
            let idx = self.sorts.len() as u32;
            self.sorts
                .push(super::expr::sort_of(self.builder.dag().get(idx)));
        }
        id
    }

    /// Push a `Var(i)` node.
    ///
    /// Only `0..COORD_AXES` are lattice coordinates. [`RETIRED_COORD_AXES`]
    /// are the Z and W axes, which no longer exist: an arena that names one
    /// is refused where it would become code
    /// ([`Kernel::from_parts`](crate::ir::Kernel::from_parts), and the JIT cache),
    /// rather than here, because the same node is also a reduction binder's
    /// index and a rewrite rule's pattern metavariable, and those namespaces
    /// are dense from zero.
    pub fn push_var(&mut self, i: u8) -> ExprId {
        let sort = (i < REDUCE_BINDER_BASE).then_some(Sort::Real);
        self.intern(ExprData::Var(i), &[], sort)
    }

    pub(crate) fn push_placeholder(&mut self, identity: u64) -> ExprId {
        self.intern(ExprData::Placeholder(identity), &[], None)
    }

    /// The retired coordinate axis reachable from `root`, if any — the guard
    /// [`Kernel::from_parts`](crate::ir::Kernel::from_parts) and
    /// `emit::compile` apply before an arena can become a compiled kernel.
    ///
    /// A `Var(2)` reaching the emitter would read the third base coordinate,
    /// which a collapse passes as zero and no longer means anything: the
    /// pixels would be plausible and wrong. Refusing it is what makes "no
    /// emitted kernel reads the retired lanes" a fact rather than a habit.
    ///
    /// **Reachable from `root`, not every node.** An arena is a bump list and
    /// nothing prunes it: `substitute_vars_with` rewrites the reachable graph
    /// and leaves what it replaced behind, so an arena whose retired axes were
    /// correctly substituted still *holds* the original `Var(2)` nodes. They
    /// are not emitted, because nothing reaches them. Scanning every node
    /// refuses that arena and is simply wrong — it cost this change a CI round
    /// trip.
    #[must_use]
    pub fn retired_axis(&self, root: ExprId) -> Option<u8> {
        let mut seen = self.dag().side_table(false);
        let mut stack = alloc::vec![self.at(root)];
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            if let ExprData::Var(i) = *n
                && RETIRED_COORD_AXES.contains(&i)
            {
                return Some(i);
            }
            stack.extend(n.children());
        }
        None
    }

    /// The lowest index `root` reads that no fold within it binds — a
    /// reduction binder's `Var`, or a placeholder's — or `None` when `root`
    /// is **closed**: every index it reads is bound by a `Reduce` around the
    /// read, inside `root`.
    ///
    /// `Var`'s index space is three namespaces stacked in one integer —
    /// coordinates, then the reserved retired axes, then reduction binders,
    /// then a binder's under-construction placeholder. A coordinate is read,
    /// never bound, and is not an index; everything from the first binder up
    /// is one, and a term that reads one it does not bind means nothing on
    /// its own: its value depends on a fold outside it. That is the question
    /// a name ([`Kernel::by_ref`](crate::ir::Kernel::by_ref)) and a kernel-typed
    /// argument ([`ExprArena::admit`]) both ask, so it is asked here once.
    ///
    /// Scoped, not a scan: a binder read under the `Reduce` that binds it is
    /// bound, and the same `Var` read outside it is free. Asking only whether
    /// some `Var` above a floor is reachable — what this replaced — saw a
    /// placeholder and missed a free binder, which the next fold built around
    /// the term could then choose, and capture. A fold's bound is read outside
    /// the fold's binding, so a binder its bound reads is free in the fold
    /// (L4's shape).
    ///
    /// Reachable from `root`, not every node, for
    /// [`retired_axis`](ExprArena::retired_axis)'s reason: an arena keeps the
    /// nodes a rebuild replaced, and nothing evaluates those.
    #[must_use]
    pub fn free_index(&self, root: ExprId) -> Option<u8> {
        self.at(root).free_index()
    }

    /// Push a real constant, `Const(Lit::Real(v))`.
    pub fn push_const(&mut self, v: f32) -> ExprId {
        self.push_lit(Lit::Real(v))
    }

    /// Push a literal of any type.
    pub fn push_lit(&mut self, lit: Lit) -> ExprId {
        self.intern(ExprData::Const(lit), &[], Some(lit.sort()))
    }

    /// Push a `Param(i)` node.
    pub fn push_param(&mut self, i: u8) -> ExprId {
        self.intern(ExprData::Param(i), &[], Some(Sort::Real))
    }

    /// The buffer slot naming `decl`'s memory, declaring one if this is the
    /// first time its [`BufferIdentity`] has been seen: declaring one buffer
    /// twice is one slot.
    ///
    /// # Panics
    ///
    /// Panics if `decl`'s identity is already declared with other extents,
    /// or if a new slot is needed and the table is full (`u16::MAX` slots).
    pub fn declare_buffer(&mut self, decl: BufferDecl) -> BufferId {
        let declared = self.env.buffers.find(&decl).is_some();
        assert!(
            declared || self.env.buffers.len() < u16::MAX as usize,
            "declare_buffer: buffer table full ({} slots)",
            self.env.buffers.len()
        );
        self.env.slot_for_buffer(decl)
    }

    /// Push a `Buffer(id)` leaf node.
    ///
    /// # Panics
    ///
    /// Panics if `id` has not been declared via [`ExprArena::declare_buffer`].
    pub fn push_buffer(&mut self, id: BufferId) -> ExprId {
        assert!(
            (id.0 as usize) < self.env.buffers.len(),
            "push_buffer: BufferId({}) not declared (table has {} entries)",
            id.0,
            self.env.buffers.len()
        );
        self.intern(ExprData::Buffer(id), &[], Some(Sort::Buffer))
    }

    /// The uniform slot naming `decl`'s instance, declaring one if this is
    /// the first time its [`UniformIdentity`] has been seen: declaring one
    /// instance twice is one slot. The table has no cap of its own: a slot is
    /// 64 bits wide, and how many arguments a program takes is the program's
    /// business.
    ///
    /// # Panics
    ///
    /// Panics if `decl`'s identity is already declared with another default, or
    /// if its default is not finite.
    pub fn declare_uniform(&mut self, decl: UniformDecl) -> UniformId {
        if let Some(Err(refused)) = decl.default.map(|value| decl.id.admit(value)) {
            panic!("{refused}");
        }
        self.env.slot_for_uniform(decl)
    }

    /// Push a `Uniform(id)` leaf node.
    ///
    /// # Panics
    ///
    /// Panics if `id` has not been declared via [`ExprArena::declare_uniform`].
    pub fn push_uniform(&mut self, id: UniformId) -> ExprId {
        assert!(
            (id.0 as usize) < self.env.uniforms.len(),
            "push_uniform: UniformId({}) not declared (table has {} entries)",
            id.0,
            self.env.uniforms.len()
        );
        self.intern(ExprData::Uniform(id), &[], Some(Sort::Real))
    }

    /// Push a `Ref(referent)` leaf — a kernel named by content rather than
    /// spliced in, owning its interned referent directly.
    pub fn push_ref(&mut self, referent: KernelRef) -> ExprId {
        let sort = Some(referent.sort());
        self.intern(ExprData::Ref(referent), &[], sort)
    }

    /// Preserve all legal representations across application and splicing.
    ///
    /// # Panics
    /// Refuses invalid or over-budget certificates, or alternatives whose sorts disagree.
    pub fn push_precision(
        &mut self,
        proof: alloc::sync::Arc<crate::ir::requirement::Precision>,
        children: &[ExprId],
    ) -> ExprId {
        proof.check(children.len());
        let mut sort: Option<Sort> = None;
        for &c in children {
            if let Some(cs) = self.node_sort(c) {
                if let Some(prev) = sort {
                    assert_eq!(
                        prev, cs,
                        "push_precision: alternatives disagree on sort ({prev} vs {cs})"
                    );
                } else {
                    sort = Some(cs);
                }
            }
        }
        self.intern(ExprData::Precision(proof), children, sort)
    }

    /// Push an `Apply(referent, cx, cy)` — the kernel `referent` names,
    /// evaluated at the coordinates `cx`, `cy` (see [`ExprData::Apply`]).
    ///
    /// `Apply(k, X, Y)` is `Ref(k)` — the identity warp — so it is pushed as
    /// one: a meaning has one node.
    ///
    /// # Panics
    ///
    /// Panics if `cx` or `cy` is not of sort `Sort::Real`.
    pub fn push_apply(&mut self, referent: KernelRef, cx: ExprId, cy: ExprId) -> ExprId {
        for (axis, coord) in [(Axis::X, cx), (Axis::Y, cy)] {
            if let Some(s) = self.node_sort(coord) {
                assert_eq!(
                    s,
                    Sort::Real,
                    "push_apply: coordinate {axis:?} has sort {s}, want Real"
                );
            }
        }
        let sort = Some(referent.sort());
        self.intern(ExprData::Apply(referent), &[cx, cy], sort)
    }

    /// Get the declaration for a uniform slot.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of bounds.
    #[inline]
    #[must_use]
    pub fn uniform_decl(&self, id: UniformId) -> &UniformDecl {
        &self.env.uniforms[id.0 as usize]
    }

    /// All declared uniforms, indexed by [`UniformId`].
    #[inline]
    #[must_use]
    pub fn uniforms(&self) -> &[UniformDecl] {
        &self.env.uniforms
    }

    /// Push a `Gather(buffer, x, y)` read of a declared buffer.
    ///
    /// Semantics: floor the indices, clamp to the declared extents, gather
    /// row-major. `DiscreteManifold::kernel` is exactly one of these.
    pub fn push_gather(&mut self, buffer: BufferId, x: ExprId, y: ExprId) -> ExprId {
        let buf = self.push_buffer(buffer);
        self.push_ternary(OpKind::Gather, buf, x, y)
    }

    /// Push the fold `fold` performs over `body`, from `lo` to `hi` — a `⊕`
    /// over a range. A known bound is the node's data; a bound that is a value
    /// is a child after the body (`lo`'s, then `hi`'s).
    ///
    /// **Constness is discovered here, never declared**
    /// (docs/language/2026-10-20-a-bound-is-a-value.md §3.1): a value bound
    /// whose term is a `Const` naming a count is that count
    /// ([`Bound::discover`]), so every constructor — a builder, a copier,
    /// extraction's `embed` — holds a known bound as data. A `Const` naming no
    /// count (not an integer, or outside `0..=Fold::EXACT_BOUND`) stays a value
    /// bound, whose guard makes the fold NaN (L5: the guard `passes::legalize_back`
    /// ends with): a literal a rule or the folder made never panics here.
    /// `Kernel::over_values` refuses one by name
    /// ([`BoundRefusal::BoundOutOfDomain`](crate::ir::fold::BoundRefusal::BoundOutOfDomain)),
    /// and `Kernel::over` refuses a literal range past 2²⁴ in
    /// `KnownRange::new`'s words.
    ///
    /// [`Fold`] is the metadata: which algebra, which index, which step.
    /// Every one of those was an assertion here — a combiner that is a
    /// monoid, a var index inside the binder space — and each is now a thing
    /// the type will not build. The bounds are the node's own, four arguments
    /// because they are the node's fields, as [`ExprArena::push_ternary`]'s
    /// are. A survivor reaches codegen as a loop.
    ///
    /// The sort of a value bound is checked of its term as written: a mask
    /// *literal* is refused, and a computed bound that is a mask (only a
    /// hand-built call makes one; `over_values` takes a leaf) is admitted here.
    /// If the folder turns it into a mask literal, materializing it panics with
    /// the same refusal, loudly, and lowering refuses one the emitter holds as a
    /// mask by that refusal too. Giving a bound a sort (T6) closes the rest.
    ///
    /// # Panics
    ///
    /// In this order, cheapest first: a value bound whose term is a mask
    /// literal
    /// ([`BoundRefusal::BoundSort`](crate::ir::fold::BoundRefusal::BoundSort)); what
    /// [`FoldHeader::new`] refuses (a literal pair `KnownRange::new` refuses, a
    /// value bound under `ANY`, `ALL` or `SEQ`, a stride other than 1 beside a
    /// value bound, a literal past the domain beside one); and a value bound
    /// that varies with a coordinate or with this fold's own binder
    /// ([`BoundRefusal::BoundVaries`](crate::ir::fold::BoundRefusal::BoundVaries),
    /// L3), computed from the bound's term alone.
    pub fn push_fold(
        &mut self,
        fold: Fold,
        [lo, hi]: [Bound<ExprId>; 2],
        [init, step]: [ExprId; 2],
    ) -> ExprId {
        let (lo, hi) = Bound::discover(lo, hi, |id| self.literal_at(id))
            .unwrap_or_else(|refusal| panic!("{refusal}: {fold:?}"));
        let header = FoldHeader::new(fold, lo.erased(), hi.erased());
        for (end, bound) in [(BoundEnd::Lo, lo), (BoundEnd::Hi, hi)] {
            let Bound::Value(term) = bound else {
                continue;
            };
            if let Err(refusal) =
                fold.admits_bound(end, crate::ir::variance::variance_from(self, term))
            {
                panic!("{refusal}: {fold:?}");
            }
        }
        let init_var = crate::ir::variance::variance_from(self, init);
        assert!(
            fold.init_may_read(init_var),
            "a fold's init may not read its own index or accumulator binder: {fold:?} (reads {init_var:?})"
        );
        let mut children = [init, step, init, init];
        let mut len = 2;
        for value in [lo.value(), hi.value()].into_iter().flatten() {
            children[len] = value;
            len += 1;
        }
        let child_sorts: [Option<Sort>; 4] = core::array::from_fn(|i| {
            if i < len {
                self.node_sort(children[i])
            } else {
                None
            }
        });
        let sort = Signature::Fold
            .check(OpKind::Reduce, &child_sorts[..len])
            .unwrap_or_else(|err| panic!("push_fold: {err}"));
        self.intern(ExprData::Fold(header), &children[..len], sort)
    }

    /// Fallible version of [`Self::push_fold`]: checks operand sorts before
    /// interning, returning `Err(TypeError)` if `init`/`step` disagree or a
    /// value bound is not `Real`.
    ///
    /// # Errors
    ///
    /// Returns `TypeError` on a sort mismatch.
    pub fn try_push_fold(
        &mut self,
        fold: Fold,
        [lo, hi]: [Bound<ExprId>; 2],
        [init, step]: [ExprId; 2],
    ) -> Result<ExprId, TypeError> {
        let (lo, hi) = Bound::discover(lo, hi, |id| self.literal_at(id))
            .unwrap_or_else(|refusal| panic!("{refusal}: {fold:?}"));
        let header = FoldHeader::new(fold, lo.erased(), hi.erased());
        for (end, bound) in [(BoundEnd::Lo, lo), (BoundEnd::Hi, hi)] {
            let Bound::Value(term) = bound else {
                continue;
            };
            if let Err(refusal) =
                fold.admits_bound(end, crate::ir::variance::variance_from(self, term))
            {
                panic!("{refusal}: {fold:?}");
            }
        }
        let init_var = crate::ir::variance::variance_from(self, init);
        assert!(
            fold.init_may_read(init_var),
            "a fold's init may not read its own index or accumulator binder: {fold:?} (reads {init_var:?})"
        );
        let mut children = [init, step, init, init];
        let mut len = 2;
        for value in [lo.value(), hi.value()].into_iter().flatten() {
            children[len] = value;
            len += 1;
        }
        let child_sorts: [Option<Sort>; 4] = core::array::from_fn(|i| {
            if i < len {
                self.node_sort(children[i])
            } else {
                None
            }
        });
        let sort = Signature::Fold.check(OpKind::Reduce, &child_sorts[..len])?;
        Ok(self.intern(ExprData::Fold(header), &children[..len], sort))
    }

    /// Test helper: construct a monoidal fold (`init = monoid.identity()`,
    /// `step = monoid.op()(acc, body)`) with an unused accumulator binder.
    #[cfg(test)]
    pub(crate) fn push_monoid_fold(
        &mut self,
        spec: (crate::ir::fold::Monoid, Binder),
        bounds: [Bound<ExprId>; 2],
        body: ExprId,
    ) -> ExprId {
        let (monoid, binder) = spec;
        self.push_monoid_strided((monoid, binder, 1), bounds, body)
    }

    /// Test helper: construct a strided monoidal fold.
    #[cfg(test)]
    pub(crate) fn push_monoid_strided(
        &mut self,
        spec: (crate::ir::fold::Monoid, Binder, u64),
        [lo, hi]: [Bound<ExprId>; 2],
        body: ExprId,
    ) -> ExprId {
        let (monoid, binder, stride) = spec;
        let (lo, hi) = Bound::discover(lo, hi, |id| self.literal_at(id))
            .unwrap_or_else(|refusal| panic!("{refusal}: a {monoid:?} fold"));
        if let Some(end) = match (lo, hi) {
            (Bound::Value(_), _) => Some(BoundEnd::Lo),
            (_, Bound::Value(_)) => Some(BoundEnd::Hi),
            _ => None,
        } {
            assert!(
                monoid.takes_a_value_bound(),
                "{}: a {monoid:?} fold",
                crate::ir::fold::BoundRefusal::BoundSort { end }
            );
        }
        let mut roots = alloc::vec![body];
        roots.extend(lo.value());
        roots.extend(hi.value());
        let mut taken = [false; Binder::COUNT];
        taken[usize::from(binder.slot())] = true;
        let mut seen = self.dag().side_table(false);
        let mut stack: Vec<Node<'_, ExprData>> = roots.iter().map(|&r| self.at(r)).collect();
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            match *n {
                ExprData::Fold(header) => {
                    taken[usize::from(header.fold().binder().slot())] = true;
                    taken[usize::from(header.fold().acc().slot())] = true;
                }
                ExprData::Var(index) => {
                    if let Some(b) = Binder::from_var(index) {
                        taken[usize::from(b.slot())] = true;
                    }
                }
                _ => {}
            }
            stack.extend(n.children());
        }
        let acc = Binder::all()
            .find(|b| !taken[usize::from(b.slot())])
            .expect("free acc binder for test fold");
        let init_lit = monoid_identity_for(monoid, self.node_sort(body));
        let init = self.push_lit(init_lit);
        let acc_var = self.push_var(acc.var());
        let step = self.push_binary(monoid.op(), body, acc_var);
        self.push_fold(Fold::strided(binder, acc, stride), [lo, hi], [init, step])
    }

    /// The literal at `id`, when the node there is a `Const`: what discovery
    /// reads a bound's term as.
    fn literal_at(&self, id: ExprId) -> Option<Lit> {
        match *self.builder.dag().get(id.0) {
            ExprData::Const(lit) => Some(lit),
            _ => None,
        }
    }

    /// Get the declaration for a buffer slot.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of bounds.
    #[inline]
    #[must_use]
    pub fn buffer_decl(&self, id: BufferId) -> &BufferDecl {
        &self.env.buffers[id.0 as usize]
    }

    /// All declared buffers, indexed by [`BufferId`].
    #[inline]
    #[must_use]
    pub fn buffers(&self) -> &[BufferDecl] {
        &self.env.buffers
    }

    /// Fallible version of [`Self::push_unary`].
    ///
    /// # Errors
    ///
    /// Returns `TypeError` if `op` does not accept 1 operand or `child`'s
    /// sort disagrees with `op.signature()`.
    pub fn try_push_unary(&mut self, op: OpKind, child: ExprId) -> Result<ExprId, TypeError> {
        if !op.takes(1) {
            return Err(TypeError {
                op,
                operand: None,
                got: None,
                want: ExpectedSort::Arity(op.arity()),
            });
        }
        let sort = op.signature().check(op, &[self.node_sort(child)])?;
        Ok(self.intern(ExprData::Op(op), &[child], sort))
    }

    /// Push a unary operation node.
    ///
    /// # Panics
    ///
    /// Panics if `op` is not a unary op ([`OpKind::arity`] is not 1) and not
    /// `Tuple`, or if `child`'s sort disagrees with `op.signature()`.
    pub fn push_unary(&mut self, op: OpKind, child: ExprId) -> ExprId {
        assert!(op.takes(1), "{op:?} is not a unary op");
        self.try_push_unary(op, child)
            .unwrap_or_else(|err| panic!("push_unary: {err}"))
    }

    /// Fallible version of [`Self::push_binary`].
    ///
    /// # Errors
    ///
    /// Returns `TypeError` if `op` does not accept 2 operands or an operand's
    /// sort disagrees with `op.signature()`.
    pub fn try_push_binary(
        &mut self,
        op: OpKind,
        a: ExprId,
        b: ExprId,
    ) -> Result<ExprId, TypeError> {
        if !op.takes(2) {
            return Err(TypeError {
                op,
                operand: None,
                got: None,
                want: ExpectedSort::Arity(op.arity()),
            });
        }
        let sort = op
            .signature()
            .check(op, &[self.node_sort(a), self.node_sort(b)])?;
        Ok(self.intern(ExprData::Op(op), &[a, b], sort))
    }

    /// Push a binary operation node.
    ///
    /// # Panics
    ///
    /// Panics if `op` is not a binary op ([`OpKind::arity`] is not 2) and not
    /// `Tuple`, or if an operand's sort disagrees with `op.signature()`.
    pub fn push_binary(&mut self, op: OpKind, a: ExprId, b: ExprId) -> ExprId {
        assert!(op.takes(2), "{op:?} is not a binary op");
        self.try_push_binary(op, a, b)
            .unwrap_or_else(|err| panic!("push_binary: {err}"))
    }

    /// Fallible version of [`Self::push_ternary`].
    ///
    /// # Errors
    ///
    /// Returns `TypeError` if `op` does not accept 3 operands or an operand's
    /// sort disagrees with `op.signature()`.
    pub fn try_push_ternary(
        &mut self,
        op: OpKind,
        [a, b, c]: [ExprId; 3],
    ) -> Result<ExprId, TypeError> {
        if !op.takes(3) {
            return Err(TypeError {
                op,
                operand: None,
                got: None,
                want: ExpectedSort::Arity(op.arity()),
            });
        }
        let sort = op.signature().check(
            op,
            &[self.node_sort(a), self.node_sort(b), self.node_sort(c)],
        )?;
        Ok(self.intern(ExprData::Op(op), &[a, b, c], sort))
    }

    /// Push a ternary operation node.
    ///
    /// # Panics
    ///
    /// Panics if `op` is not a ternary op ([`OpKind::arity`] is not 3) and not
    /// `Tuple`, or if an operand's sort disagrees with `op.signature()`.
    pub fn push_ternary(&mut self, op: OpKind, a: ExprId, b: ExprId, c: ExprId) -> ExprId {
        assert!(op.takes(3), "{op:?} is not a ternary op");
        self.try_push_ternary(op, [a, b, c])
            .unwrap_or_else(|err| panic!("push_ternary: {err}"))
    }

    /// Fallible version of [`Self::push_nary`].
    ///
    /// # Errors
    ///
    /// Returns `TypeError` if `children` disagrees with `op.signature()`.
    pub fn try_push_nary(&mut self, op: OpKind, children: &[ExprId]) -> Result<ExprId, TypeError> {
        assert!(
            children.len() <= u16::MAX as usize,
            "push_nary: {} children exceeds u16::MAX",
            children.len()
        );
        let child_sorts: Vec<Option<Sort>> = children.iter().map(|&c| self.node_sort(c)).collect();
        let sort = op.signature().check(op, &child_sorts)?;
        Ok(self.intern(ExprData::Op(op), children, sort))
    }

    /// Push an operation over any number of children — a variable-arity op
    /// (`Tuple`) at whatever arity it has.
    ///
    /// The node is `Op(op)` over `children`: one, two or three children are
    /// the same node
    /// [`push_unary`](Self::push_unary)/[`push_binary`](Self::push_binary)/[`push_ternary`](Self::push_ternary)
    /// would build, since an operation's arity is its edge count.
    ///
    /// # Panics
    ///
    /// Panics if `children.len()` exceeds `u16::MAX` (the content key
    /// `KernelKey` writes a variable count in two bytes), or if `children`
    /// disagrees with `op.signature()`.
    pub fn push_nary(&mut self, op: OpKind, children: &[ExprId]) -> ExprId {
        assert!(
            children.len() <= u16::MAX as usize,
            "push_nary: {} children exceeds u16::MAX",
            children.len()
        );
        // `push_nary` is also used by tests to build malformed-arity nodes
        // (e.g. `Declined::Arity` in `insert.rs`) where `children.len() != op.arity()`.
        // When the arity matches, type-check normally; otherwise allow only if
        // the caller explicitly bypassed `push_unary`/`push_binary`/`push_ternary`.
        if !op.takes(children.len()) {
            let sort = match op.signature() {
                Signature::Fixed { ret, .. } => Some(ret),
                Signature::Derivative => Some(Sort::Real),
                Signature::Tuple => Some(Sort::Tuple),
                _ => None,
            };
            return self.intern(ExprData::Op(op), children, sort);
        }
        self.try_push_nary(op, children)
            .unwrap_or_else(|err| panic!("push_nary: {err}"))
    }

    // ───────────────────── traversal ─────────────────────────

    /// Compute the depth of the subtree rooted at `root` (iterative).
    #[must_use]
    pub fn depth(&self, root: ExprId) -> usize {
        let mut stack: Vec<(Node<'_, ExprData>, usize)> = Vec::new();
        stack.push((self.at(root), 1));
        let mut max_depth: usize = 0;

        while let Some((n, d)) = stack.pop() {
            match (n.get(), &*n.kids()) {
                (
                    ExprData::Var(_)
                    | ExprData::Placeholder(_)
                    | ExprData::Const(_)
                    | ExprData::Param(_)
                    | ExprData::Buffer(_)
                    | ExprData::Uniform(_)
                    | ExprData::Ref(_),
                    _,
                ) => {
                    max_depth = max_depth.max(d);
                }
                (ExprData::Op(_), &[a]) => {
                    stack.push((a, d + 1));
                }
                (ExprData::Op(_), &[a, b]) | (ExprData::Apply(_), &[a, b]) => {
                    stack.push((a, d + 1));
                    stack.push((b, d + 1));
                }
                (ExprData::Op(_), &[a, b, c]) => {
                    stack.push((a, d + 1));
                    stack.push((b, d + 1));
                    stack.push((c, d + 1));
                }
                (ExprData::Op(_), kids @ ([] | [_, _, _, _, ..])) => {
                    if kids.is_empty() {
                        max_depth = max_depth.max(d);
                    } else {
                        for child in kids {
                            stack.push((*child, d + 1));
                        }
                    }
                }
                (ExprData::Fold(_) | ExprData::Precision(_), kids) => {
                    for child in kids {
                        stack.push((*child, d + 1));
                    }
                }
                (data, kids) => panic!(
                    "ExprArena::depth: {data:?} has {} children, which no node of its kind has",
                    kids.len()
                ),
            }
        }
        max_depth
    }

    /// Whether any node of this arena names a kernel by content — a
    /// [`Ref`](ExprData::Ref) or an [`Apply`](ExprData::Apply) — which every
    /// pass that reads structure must expand, refuse, or hold as a unit. The
    /// guard that keeps a term with no name on exactly the path it always
    /// took, uncloned.
    #[must_use]
    pub fn names_a_kernel(&self) -> bool {
        self.dag()
            .iter()
            .any(|n| crate::ir::expr::names_a_kernel(&n))
    }

    /// Returns `true` if the subtree rooted at `root` contains at least one `Var` node.
    #[must_use]
    pub fn has_var(&self, root: ExprId) -> bool {
        let mut stack: Vec<Node<'_, ExprData>> = Vec::new();
        stack.push(self.at(root));

        while let Some(n) = stack.pop() {
            match (n.get(), &*n.kids()) {
                (ExprData::Var(_) | ExprData::Placeholder(_), _) => return true,
                (
                    ExprData::Const(_)
                    | ExprData::Param(_)
                    | ExprData::Buffer(_)
                    | ExprData::Uniform(_)
                    | ExprData::Ref(_),
                    _,
                ) => {}
                (ExprData::Op(_), &[a]) => stack.push(a),
                (ExprData::Op(_), &[a, b]) | (ExprData::Apply(_), &[a, b]) => {
                    stack.push(a);
                    stack.push(b);
                }
                (ExprData::Op(_), &[a, b, c]) => {
                    stack.push(a);
                    stack.push(b);
                    stack.push(c);
                }
                (ExprData::Op(_), kids @ ([] | [_, _, _, _, ..])) => {
                    for child in kids {
                        stack.push(*child);
                    }
                }
                (ExprData::Fold(_) | ExprData::Precision(_), kids) => {
                    stack.extend(kids.iter().copied())
                }
                (data, kids) => panic!(
                    "ExprArena::has_var: {data:?} has {} children, which no node of its kind has",
                    kids.len()
                ),
            }
        }
        false
    }

    /// Returns `true` if the subtree contains degenerate subexpressions:
    /// NaN/Inf constants, `recip(0)`, `div(_, 0)`.
    #[must_use]
    pub fn has_degenerate(&self, root: ExprId) -> bool {
        let mut stack: Vec<Node<'_, ExprData>> = vec![self.at(root)];

        while let Some(n) = stack.pop() {
            match (n.get(), &*n.kids()) {
                (ExprData::Const(Lit::Real(v)), _) if !v.is_finite() => return true,
                (ExprData::Op(OpKind::Recip), &[a]) => {
                    if matches!(*a, ExprData::Const(Lit::Real(v)) if v == 0.0) {
                        return true;
                    }
                    stack.push(a);
                }
                (ExprData::Op(OpKind::Div), &[a, b]) => {
                    if matches!(*b, ExprData::Const(Lit::Real(v)) if v == 0.0) {
                        return true;
                    }
                    stack.push(a);
                    stack.push(b);
                }
                (
                    ExprData::Var(_)
                    | ExprData::Placeholder(_)
                    | ExprData::Const(_)
                    | ExprData::Param(_)
                    | ExprData::Buffer(_)
                    | ExprData::Uniform(_)
                    | ExprData::Ref(_),
                    _,
                ) => {}
                (ExprData::Apply(_), &[a, b]) => {
                    stack.push(a);
                    stack.push(b);
                }
                (ExprData::Op(_), &[a]) => stack.push(a),
                (ExprData::Op(_), &[a, b]) => {
                    stack.push(a);
                    stack.push(b);
                }
                (ExprData::Op(_), &[a, b, c]) => {
                    stack.push(a);
                    stack.push(b);
                    stack.push(c);
                }
                (ExprData::Op(_), kids @ ([] | [_, _, _, _, ..])) => {
                    for child in kids {
                        stack.push(*child);
                    }
                }
                (ExprData::Fold(_) | ExprData::Precision(_), kids) => {
                    stack.extend(kids.iter().copied())
                }
                (data, kids) => panic!(
                    "ExprArena::has_degenerate: {data:?} has {} children, which no node of its kind has",
                    kids.len()
                ),
            }
        }
        false
    }

    /// Count total nodes reachable from `root` (iterative).
    ///
    /// Note: if the DAG shares subtrees (same ExprId referenced multiple times),
    /// shared nodes are counted once per reference. This matches `Expr::node_count`
    /// behavior on Arc trees (where shared subtrees are traversed per reference).
    #[must_use]
    pub fn node_count_subtree(&self, root: ExprId) -> usize {
        let mut stack: Vec<Node<'_, ExprData>> = Vec::new();
        stack.push(self.at(root));
        let mut count: usize = 0;

        while let Some(n) = stack.pop() {
            count += 1;
            match (n.get(), &*n.kids()) {
                (
                    ExprData::Var(_)
                    | ExprData::Placeholder(_)
                    | ExprData::Const(_)
                    | ExprData::Param(_)
                    | ExprData::Buffer(_)
                    | ExprData::Uniform(_)
                    | ExprData::Ref(_),
                    _,
                ) => {}
                (ExprData::Op(_), &[a]) => stack.push(a),
                (ExprData::Op(_), &[a, b]) | (ExprData::Apply(_), &[a, b]) => {
                    stack.push(a);
                    stack.push(b);
                }
                (ExprData::Op(_), &[a, b, c]) => {
                    stack.push(a);
                    stack.push(b);
                    stack.push(c);
                }
                (ExprData::Op(_), kids @ ([] | [_, _, _, _, ..])) => {
                    for child in kids {
                        stack.push(*child);
                    }
                }
                (ExprData::Fold(_) | ExprData::Precision(_), kids) => {
                    stack.extend(kids.iter().copied())
                }
                (data, kids) => panic!(
                    "ExprArena::node_count_subtree: {data:?} has {} children, which no node of its kind has",
                    kids.len()
                ),
            }
        }
        count
    }

    // ───────────────────── composition (P4: arena splicing) ─────────────────

    /// Copy the fragment reachable from `root` in `other` into this arena,
    /// returning the fragment's new root here. Shared subexpressions are
    /// copied once, so a DAG stays a DAG. This is the substrate of kernel
    /// composition: the spliced fragment reads this arena's coordinate
    /// variables directly (an identity contramap); warp it afterwards with
    /// [`ExprArena::substitute_vars_with`].
    ///
    /// Buffers the fragment reads are merged into this arena's table by
    /// [`BufferIdentity`] and its `Buffer` leaves remapped, so a sampler
    /// composes like anything else and reading the same memory from twenty
    /// places still binds one pointer. Uniforms merge the same way, by
    /// [`UniformIdentity`]: one instance read from twenty places is one slot,
    /// and two instances of one builder stay two.
    pub fn splice(&mut self, other: &ExprArena, root: ExprId) -> ExprId {
        self.splice_replacing(other, root, &[])
    }

    /// Splice a fragment, stopping at source nodes already computed in this arena.
    /// Each pair maps a source expression to its destination value.
    pub fn splice_replacing(
        &mut self,
        other: &ExprArena,
        root: ExprId,
        replacements: &[(ExprId, ExprId)],
    ) -> ExprId {
        self.splice_selecting(other, root, Substitution::Values(replacements))
    }

    /// Copy just the chosen implementation at every reachable precision site.
    /// The callback is indexed by source identity and returns a zero-based
    /// alternative. The mathematical source and unused captures stay behind.
    /// This walk treats named bodies as opaque. Expose any precision sites
    /// inside callees before selecting a program across that boundary.
    /// Panics if any reachable choice is outside the certified alternatives.
    pub fn splice_precision(
        &mut self,
        other: &ExprArena,
        root: ExprId,
        select: impl Fn(ExprId) -> usize,
    ) -> ExprId {
        self.splice_selecting(other, root, Substitution::Precision(&select))
    }

    fn splice_selecting(
        &mut self,
        other: &ExprArena,
        root: ExprId,
        substitution: Substitution<'_>,
    ) -> ExprId {
        self.splice_with(other, root, substitution, |arena, slot| {
            let found = arena.declare_uniform(other.env.uniforms[slot.0 as usize]);
            arena.push_uniform(found)
        })
        .0
    }

    /// The walk [`splice`](Self::splice) is: `other`'s fragment copied in,
    /// each uniform slot it reads becoming the node `input` builds for it
    /// here, built once however often the slot is read. `splice` places
    /// each by identity. Buffers merge by identity, as `splice`'s do.
    fn splice_with<F>(
        &mut self,
        other: &ExprArena,
        root: ExprId,
        substitution: Substitution<'_>,
        mut input: F,
    ) -> (ExprId, crate::ir::SideTable<Option<ExprId>>)
    where
        F: FnMut(&mut ExprArena, UniformId) -> ExprId,
    {
        let mut id_map = other.dag().side_table(None::<ExprId>);
        let replacements = match &substitution {
            Substitution::Values(pairs) => *pairs,
            Substitution::Precision(_) => &[],
        };
        for &(old, new) in replacements {
            assert!(
                (new.0 as usize) < self.len(),
                "replacement is outside destination"
            );
            assert!(
                id_map[other.at(old)].replace(new).is_none(),
                "duplicate replacement"
            );
        }
        // Fragment-local BufferId -> this arena's slot, filled lazily.
        let mut buf_map: Vec<Option<BufferId>> = vec![None; other.env.buffers.len()];
        // Fragment-local UniformId -> the node `input` built for it.
        let mut uni_map: Vec<Option<ExprId>> = vec![None; other.env.uniforms.len()];

        enum Task<'a> {
            Descend(Node<'a, ExprData>),
            Emit(Node<'a, ExprData>),
            Selected(Node<'a, ExprData>, Node<'a, ExprData>),
        }
        let mut work: Vec<Task<'_>> = vec![Task::Descend(other.at(root))];

        while let Some(task) = work.pop() {
            match task {
                Task::Descend(n) => {
                    if id_map[n].is_some() {
                        continue;
                    }
                    if let ExprData::Precision(p) = n.get()
                        && let Substitution::Precision(select) = &substitution
                    {
                        p.check(n.child_count());
                        let index = select(other.id_of(n));
                        assert!(index < p.alternatives.len(), "uncertified precision choice");
                        let chosen = n.kids()[1 + index];
                        work.push(Task::Selected(n, chosen));
                        work.push(Task::Descend(chosen));
                        continue;
                    }
                    work.push(Task::Emit(n));
                    for child in n.kids().iter().rev() {
                        work.push(Task::Descend(*child));
                    }
                }
                Task::Selected(site, choice) => {
                    id_map[site] =
                        Some(id_map[choice].expect("selected child must have been visited"));
                }
                Task::Emit(n) => {
                    if id_map[n].is_some() {
                        continue;
                    }
                    let m = |old: Node<'_, ExprData>| {
                        id_map[old].expect("splice: child copied before parent")
                    };
                    let new_id = match (n.get(), &*n.kids()) {
                        (ExprData::Var(i), _) => self.push_var(*i),
                        (ExprData::Placeholder(identity), _) => self.push_placeholder(*identity),
                        (ExprData::Const(v), _) => self.push_lit(*v),
                        (ExprData::Param(i), _) => self.push_param(*i),
                        // Content-addressed, so a reference means the same
                        // kernel in every arena and needs no remapping.
                        (ExprData::Ref(k), _) => self.push_ref(k.clone()),
                        (ExprData::Apply(k), &[cx, cy]) => self.push_apply(k.clone(), m(cx), m(cy)),
                        (ExprData::Buffer(b), _) => {
                            let slot = match buf_map[b.0 as usize] {
                                Some(slot) => slot,
                                None => {
                                    let slot = self.declare_buffer(other.env.buffers[b.0 as usize]);
                                    buf_map[b.0 as usize] = Some(slot);
                                    slot
                                }
                            };
                            self.push_buffer(slot)
                        }
                        (ExprData::Uniform(u), _) => match uni_map[u.0 as usize] {
                            Some(node) => node,
                            None => {
                                let node = input(self, *u);
                                uni_map[u.0 as usize] = Some(node);
                                node
                            }
                        },
                        (ExprData::Op(op), &[a]) => {
                            let a = m(a);
                            self.push_unary(*op, a)
                        }
                        (ExprData::Op(op), &[a, b]) => {
                            let (a, b) = (m(a), m(b));
                            self.push_binary(*op, a, b)
                        }
                        (ExprData::Op(op), &[a, b, c]) => {
                            let (a, b, c) = (m(a), m(b), m(c));
                            self.push_ternary(*op, a, b, c)
                        }
                        (ExprData::Op(op), kids @ ([] | [_, _, _, _, ..])) => {
                            let mapped: Vec<ExprId> = kids.iter().map(|c| m(*c)).collect();
                            self.push_nary(*op, &mapped)
                        }
                        (ExprData::Precision(p), kids) => {
                            let mapped: Vec<_> = kids.iter().copied().map(m).collect();
                            self.push_precision(p.clone(), &mapped)
                        }
                        (ExprData::Fold(header), &[init, step, ref values @ ..]) => {
                            let (lo, hi) = header.attach(values.iter().copied());
                            let (lo, hi, init, step) = (lo.map(m), hi.map(m), m(init), m(step));
                            self.push_fold(header.fold(), [lo, hi], [init, step])
                        }
                        (data, kids) => panic!(
                            "ExprArena::splice: {data:?} has {} children, which no node of its kind has",
                            kids.len()
                        ),
                    };
                    id_map[n] = Some(new_id);
                }
            }
        }

        (
            id_map[other.at(root)].expect("splice: root was never copied"),
            id_map,
        )
    }

    /// This arena's `body`, built against `placeholder`, closed into the fold
    /// `terms` names: `Reduce(fold(b), body[placeholder := Var(b)], lo, hi)`, as
    /// an arena of its own.
    ///
    /// `b` is the lowest [`Binder`] no fold reachable from `body` or from a
    /// value bound of `terms` binds, and no `Var` there reads. So binders are
    /// chosen inside-out: a fold sees every inner fold's slot and takes the next
    /// free one, and distinct live binders never share an index. It is chosen
    /// here, after the body exists, because which slots the body binds decides
    /// it — the reason a body is built against a placeholder at all.
    ///
    /// The one definition of that rule and of the rename: `Kernel::over`
    /// and `kernel!`'s lowering each build a fold through it,
    /// so a fold written in the syntax and the same fold built with the
    /// builder are one program.
    ///
    /// **Constness is discovered first** ([`Bound::discover`]): a bound whose
    /// term is a literal naming a count is the fold's data, and its term is not
    /// copied — so a fold closed over two such terms is the fold over the
    /// literals, node for node, and a pair that discovery makes known runs
    /// forwards (L2). A literal naming no count stays a value bound, as
    /// `push_reduce` keeps one.
    ///
    /// The arena returned holds this arena's buffer and uniform tables, slot
    /// for slot — every declaration, read or not, since a positional binding
    /// supplies them in that order — then the binder's `Var`, then the body,
    /// then each value bound's term, then the fold, and nothing else: what the
    /// placeholder read, and what renaming it left behind, stay in this arena.
    /// The body is copied as a `Kernel` copies a term, through its DAG, from the
    /// root and last child first: the layout a `Kernel` has always given a fold,
    /// so that one built through here moves no node of its arena (a copy first
    /// child first moved a sum's operands, measured: one term, one key, a
    /// different arena).
    ///
    /// # Errors
    ///
    /// [`IndexSpaceFull`] when the body binds every binder.
    ///
    /// # Panics
    ///
    /// A value bound whose term is a mask literal
    /// ([`BoundRefusal::BoundSort`](crate::ir::fold::BoundRefusal::BoundSort)), and
    /// what [`ExprArena::push_fold`] refuses of the closed fold.
    pub fn close_over(
        &self,
        body: ExprId,
        placeholder: Placeholder,
        terms: FoldTerms,
    ) -> Result<(ExprArena, ExprId), IndexSpaceFull> {
        let FoldTerms { monoid, lo, hi } = terms;
        // Discovered before anything is copied: a bound whose term is a literal
        // naming a count is the fold's data and not a root, so nothing is copied
        // for it, and a fold over two such bounds is the one over literals, node
        // for node (L1).
        let (lo, hi) = Bound::discover(lo, hi, |id| self.literal_at(id))
            .unwrap_or_else(|refusal| panic!("{refusal}: a {monoid:?} fold"));
        if let Some(end) = match (lo, hi) {
            (Bound::Value(_), _) => Some(BoundEnd::Lo),
            (_, Bound::Value(_)) => Some(BoundEnd::Hi),
            _ => None,
        } {
            assert!(
                monoid.takes_a_value_bound(),
                "{}: a {monoid:?} fold",
                crate::ir::fold::BoundRefusal::BoundSort { end }
            );
        }
        let mut roots = alloc::vec![body];
        roots.extend(lo.value());
        roots.extend(hi.value());
        let (binder, acc) = self.lowest_two_free_binders(&roots).ok_or(IndexSpaceFull)?;
        let fold = Fold::new(binder, acc);

        use crate::ir::expr::{arena_of, close_placeholder, layout_of};
        let (open, tables) = layout_of(self, &roots);
        let mut closed = Builder::new();
        let index = closed.push_var(binder.var());
        let renamed: Vec<Id> = open
            .entries()
            .map(|root| close_placeholder(&mut closed, root, placeholder.identity(), index))
            .collect();
        let closed = closed.finish(&renamed);
        let entries: Vec<_> = closed.entries().collect();
        let (mut arena, ids) = arena_of(&closed, &entries, &tables);
        let mut values = ids[1..].iter().copied();
        let mut next = |_| values.next().expect("one closed root per value bound");
        let (lo, hi) = (lo.map(&mut next), hi.map(&mut next));
        let init_lit = monoid_identity_for(monoid, arena.node_sort(ids[0]));
        let init = arena.push_lit(init_lit);
        let acc_var = arena.push_var(acc.var());
        let step = arena.push_binary(monoid.op(), ids[0], acc_var);
        let root = arena.push_fold(fold, [lo, hi], [init, step]);
        Ok((arena, root))
    }

    /// Close a general fold `Fold { init, lo..hi, |i, acc| step }` built
    /// against `index` and `acc` placeholders.
    pub fn close_over_fold(
        &self,
        closure: FoldClosure,
    ) -> Result<(ExprArena, ExprId), IndexSpaceFull> {
        let FoldClosure {
            init,
            step,
            index: index_ph,
            acc: acc_ph,
            bounds: [lo, hi],
        } = closure;
        let (lo, hi) = Bound::discover(lo, hi, |id| self.literal_at(id))
            .unwrap_or_else(|refusal| panic!("{refusal}: a fold"));
        let mut roots = alloc::vec![init, step];
        roots.extend(lo.value());
        roots.extend(hi.value());
        let (binder, acc) = self.lowest_two_free_binders(&roots).ok_or(IndexSpaceFull)?;
        let fold = Fold::new(binder, acc);

        use crate::ir::expr::{arena_of, close_placeholder, layout_of};
        let (open, tables) = layout_of(self, &roots);
        let mut b1 = Builder::new();
        let idx_id = b1.push_var(binder.var());
        let r1: Vec<Id> = open
            .entries()
            .map(|root| close_placeholder(&mut b1, root, index_ph.identity(), idx_id))
            .collect();
        let mid = b1.finish(&r1);
        let mut b2 = Builder::new();
        let acc_id = b2.push_var(acc.var());
        let r2: Vec<Id> = mid
            .entries()
            .map(|root| close_placeholder(&mut b2, root, acc_ph.identity(), acc_id))
            .collect();
        let closed = b2.finish(&r2);
        let entries: Vec<_> = closed.entries().collect();
        let (mut arena, ids) = arena_of(&closed, &entries, &tables);
        let mut values = ids[2..].iter().copied();
        let mut next = |_| values.next().expect("one closed root per value bound");
        let (lo, hi) = (lo.map(&mut next), hi.map(&mut next));
        let root = arena.push_fold(fold, [lo, hi], [ids[0], ids[1]]);
        Ok((arena, root))
    }

    /// Begin a fold's body in this arena, the `depth`th fold open at once:
    /// this arena becomes a copy of itself, the body is built in it against
    /// the returned fold's [`index`](OpenFold::index), and
    /// [`close_fold`](Self::close_fold) puts the enclosing arena back with
    /// only the closed fold added.
    ///
    /// The two are the one definition of building a fold where its body is
    /// written — `kernel!`'s lowering, at expansion, and an entry that takes
    /// a kernel-typed argument, which runs lowering's steps when it is called
    /// (docs/language/2026-09-25-the-language-is-kernel.md, Phase D-a) — so a
    /// fold built either way lays out its arena the same way. Every id bound
    /// before the fold opened means the same node in the copy, which is what
    /// lets the body read them; what the placeholder read, and what renaming
    /// it leaves behind, stay in the copy and go with it.
    ///
    /// One placeholder per fold open at once, the `depth`th for `depth`
    /// open, so a nested fold's rename never reaches its enclosing fold's
    /// index. `None` past [`Binder::COUNT`] folds deep: a program cannot
    /// nest more than it has binders.
    #[must_use]
    pub fn open_fold(&mut self, depth: usize) -> Option<OpenFold> {
        let placeholder = Placeholder::nth(depth).filter(|_| depth < Binder::COUNT)?;
        let copy = self.clone();
        let enclosing = core::mem::replace(self, copy);
        let index = self.push_placeholder(placeholder.identity());
        Some(OpenFold {
            enclosing,
            placeholder,
            index,
        })
    }

    /// End the fold [`open_fold`](Self::open_fold) began: its `body`, built
    /// in this arena, closed by [`close_over`](Self::close_over) into the fold
    /// `terms` names, and spliced into the enclosing arena, which this arena
    /// becomes again. Returns the fold's node there.
    ///
    /// A value bound's term is built in this arena (the copy) before the fold
    /// closes, and an id bound before the fold opened means the same node in the
    /// copy ([`open_fold`](Self::open_fold)), so a front end can lower a bound
    /// before it opens its fold.
    ///
    /// # Errors
    ///
    /// [`IndexSpaceFull`] when the body binds every binder; the enclosing
    /// arena is restored either way.
    pub fn close_fold(
        &mut self,
        open: OpenFold,
        body: ExprId,
        terms: FoldTerms,
    ) -> Result<ExprId, IndexSpaceFull> {
        let OpenFold {
            enclosing,
            placeholder,
            ..
        } = open;
        let copy = core::mem::replace(self, enclosing);
        let (closed, root) = copy.close_over(body, placeholder, terms)?;
        Ok(self.splice(&closed, root))
    }

    /// The fragment at `root` and nothing else: every node `root` reaches,
    /// in this arena's order, and every buffer and uniform this arena
    /// declares, slot for slot — read or not, since a positional binding
    /// supplies them in that order. What building left behind (a node a
    /// substitution replaced, a `let` nothing read) is dropped.
    ///
    /// It matters because some passes ask questions of a *whole* arena — a
    /// fast path that skips a rebuild when no node needs one — and a rebuild
    /// can move nodes, so an arena carrying construction garbage could
    /// compile to other bytes than the same program without it, under one
    /// cache key.
    #[must_use]
    pub fn compact(&self, root: ExprId) -> (ExprArena, ExprId) {
        self.relink(root, &self.env.buffers, &self.env.uniforms)
    }

    /// Copy a rooted expression in first-use order, keeping its declaration
    /// slots and the image of every reachable node. A discarded argument
    /// has no image. This lets a linker retain the location of an
    /// application without expanding it again after compaction.
    #[must_use]
    pub fn compact_tracked(
        &self,
        root: ExprId,
    ) -> (Self, ExprId, crate::ir::SideTable<Option<ExprId>>) {
        let mut out = Self::new();
        out.env = self.env.clone();
        let (root, map) = out.splice_with(self, root, Substitution::Values(&[]), |a, id| {
            a.push_uniform(id)
        });
        (out, root, map)
    }

    /// The lowest binder no `Reduce` reachable from `roots` binds and no `Var`
    /// reachable from them reads, or `None` when every one is taken:
    /// [`ExprArena::close_over`]'s choice. `roots` are a fold's body and its
    /// value bounds: a bound is read where the fold is, so a slot it reads is
    /// not one the fold may take (L3 forbids a fold rebinding a slot its bounds
    /// read), and a body that reads a slot it does not bind — a term open in a
    /// binder — is not captured either.
    fn lowest_two_free_binders(&self, roots: &[ExprId]) -> Option<(Binder, Binder)> {
        let mut taken = [false; Binder::COUNT];
        let mut seen = self.dag().side_table(false);
        let mut stack: Vec<Node<'_, ExprData>> = roots.iter().map(|&root| self.at(root)).collect();
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut seen[n], true) {
                continue;
            }
            match *n {
                ExprData::Fold(header) => {
                    taken[usize::from(header.fold().binder().slot())] = true;
                    taken[usize::from(header.fold().acc().slot())] = true;
                }
                ExprData::Var(index) => {
                    if let Some(binder) = Binder::from_var(index) {
                        taken[usize::from(binder.slot())] = true;
                    }
                }
                _ => {}
            }
            stack.extend(n.children());
        }
        let mut free = Binder::all().filter(|binder| !taken[usize::from(binder.slot())]);
        Some((free.next()?, free.next()?))
    }

    /// The field at `root` observed at `(u, v)`: contramap,
    /// `⟦warp(f, u, v)⟧(x, y) = ⟦f⟧(⟦u⟧(x, y), ⟦v⟧(x, y))`. `u` and `v` are
    /// fields of the outer coordinates, nodes of this arena, and the two
    /// substitutions are simultaneous: `(X − Y)` at `(Y, X)` is `Y − X`.
    ///
    /// The one arena-level definition. `kernel!`'s `.at` lowers to it at
    /// both of its sites, and a kernel-typed argument's application is a
    /// splice and then this ([`ExprArena::apply`]); `Kernel::at` is the same
    /// substitution over a `Kernel`'s DAG, and `kernel!`'s tests pin the two
    /// to one program.
    ///
    /// **A derivative is of the warped field.** `Dwrt` is left for the
    /// runtime tier to resolve, so the substitution reaches its operand:
    /// `DX(f)` at `(u, v)` is `∂/∂X (f ∘ (u, v))`, the chain rule, not
    /// `(∂f/∂X) ∘ (u, v)`. That is deliberate — it is what keeps a glyph's
    /// antialiasing ramp one *screen* pixel wide at any scale — and the two
    /// readings agree wherever the warp is a translation, its Jacobian being
    /// the identity (`pixelflow-compiler/tests/derivative_under_warp.rs`).
    ///
    /// **Fold binders are not substituted, and cannot be captured.** Only
    /// the coordinate axes are rewritten. A binder free in `u` or `v` is a
    /// fold's placeholder while that fold's body is built, outside every
    /// slot an inner fold of `f` can hold, and the slot it is renamed to on
    /// closing is the lowest one nothing in the body binds — `f`'s folds
    /// included ([`ExprArena::close_over`]).
    ///
    /// **A name is carried through the warp, not expanded.** A substitution
    /// cannot reach through a [`ExprData::Ref`] — it has no `Var` to rewrite
    /// here, only a key — but it reads the coordinates, so under a warp it is
    /// the [`ExprData::Apply`] of that key at the warped coordinates: the
    /// composite, named. Left as a `Ref` it would sample its referent at the
    /// *outer* coordinates: plausible pixels, wrong ones. At `(X, Y)` there
    /// is nothing to substitute and `root` is returned as it stands, a name
    /// still a name and still its own optimization unit.
    pub fn warp(&mut self, root: ExprId, args: [ExprId; 2]) -> ExprId {
        crate::ir::passes::Substitutions::default().warp(self, root, args)
    }

    /// Rebuild the subgraph at `root`, replacing every `Var(i)` for which
    /// `subs` has an entry with the given (already existing) node — the
    /// generic substitution [`warp`](Self::warp) is built on, which is what
    /// `Kernel::at` is built from.
    ///
    /// Entries must reference nodes already in this arena (e.g. from
    /// [`ExprArena::splice`]). Unlisted variables are preserved. Returns the
    /// new root in the same arena; old nodes become unreachable garbage,
    /// which is fine for an append-only arena.
    ///
    /// **Precondition: `subs` names no slot a fold inside `root` rebinds.** The
    /// rebuild enters every fold's body and bounds alike and replaces every
    /// `Var(i)` it meets, so substituting a slot a nested fold binds would
    /// replace that fold's own index — capture, plausible wrong pixels. Its
    /// callers substitute coordinates (`ExprArena::apply`,
    /// `program::lattice::collapse`), retired axes (`pixelflow-pipeline`'s
    /// `bind_retired_axes`), or a rewrite template's metavariables
    /// (`template.rs`'s `shift_vars` and `canonicalize_vars`, over templates
    /// that hold no fold), none of which a fold binds. This is not the plan's
    /// L7 substitution: that is the e-graph's `PlanBuilder::substitute`, which
    /// names a fold that rebinds the slot instead of entering it.
    pub fn substitute_vars_with(&mut self, root: ExprId, subs: &[(u8, ExprId)]) -> ExprId {
        crate::ir::passes::Substitutions::default().apply(self, root, subs)
    }

    // ───────────────────── linking ───────────────────────────

    /// This arena with its buffer and uniform tables replaced slot for slot:
    /// slot `i` names `buffers[i]` / `uniforms[i]`, and no node moves.
    ///
    /// The second half of sharing one optimization between two compositions
    /// of one shape (`pixelflow-search`'s runtime cache): the saturated graph
    /// carries the first composition's names in its leaves, and this gives
    /// the extracted term the second's. Positional, so the tables must
    /// already agree on everything but the names — the slot count, and a
    /// buffer's extents, which the code folds its addressing against. A
    /// uniform's default is the block's business, not the code's, and may
    /// differ.
    ///
    /// # Panics
    ///
    /// Panics if a table's length differs from this arena's, or a buffer's
    /// extents differ from the one whose slot it takes.
    #[must_use]
    pub fn with_tables(mut self, buffers: Vec<BufferDecl>, uniforms: Vec<UniformDecl>) -> Self {
        assert_eq!(
            self.env.buffers.len(),
            buffers.len(),
            "with_tables: the buffer tables differ in length"
        );
        for (slot, (mine, theirs)) in self.env.buffers.iter().zip(&buffers).enumerate() {
            assert!(
                mine.width == theirs.width && mine.height == theirs.height,
                "with_tables: buffer slot {slot} changes extents: {mine:?} -> {theirs:?}"
            );
        }
        assert_eq!(
            self.env.uniforms.len(),
            uniforms.len(),
            "with_tables: the uniform tables differ in length"
        );
        self.env.buffers = buffers.into();
        self.env.uniforms = uniforms.into();
        self
    }

    /// The subgraph reachable from `root`, with its buffer and uniform tables
    /// replaced by the given orders — the link step: slot `i` of the result
    /// names `buffers[i]` / `uniforms[i]` and every reachable leaf is
    /// remapped to its slot there. Reachable nodes keep their relative order
    /// (ascending id, so still topological), which is the order a schedule
    /// is built in; construction garbage is dropped, which no schedule ever
    /// saw. So nothing downstream of the tables — the schedule, the
    /// registers, the bytes — can move.
    ///
    /// A declaration this arena holds but no reachable node reads is left
    /// behind with the garbage: `Kernel::at` splices all four coordinate
    /// fragments whether or not the receiver reads that axis, so a table
    /// routinely names an instance the graph does not, and the link — which
    /// is computed over the reachable subgraph — rightly omits it. The orders
    /// may likewise declare identities nothing here reads; those slots exist
    /// in the result unread.
    ///
    /// # Panics
    ///
    /// Panics if a *reachable* leaf's declaration has no entry in the given
    /// order, or disagrees with it (extents, default).
    #[must_use]
    pub fn relink(
        &self,
        root: ExprId,
        buffers: &[BufferDecl],
        uniforms: &[UniformDecl],
    ) -> (ExprArena, ExprId) {
        let mut reachable = self.dag().side_table(false);
        let mut stack = vec![self.at(root)];
        while let Some(n) = stack.pop() {
            if core::mem::replace(&mut reachable[n], true) {
                continue;
            }
            stack.extend(n.children());
        }

        let buffer_slot = |b: BufferId| -> BufferId {
            let decl = self.env.buffers[b.0 as usize];
            let i = buffers
                .iter()
                .position(|d| d.id == decl.id)
                .unwrap_or_else(|| panic!("relink: reachable {decl:?} is not in the link"));
            assert_eq!(buffers[i], decl, "relink: buffer declaration disagrees");
            BufferId(i as u16)
        };
        let mut out = ExprArena::with_capacity(self.len());
        out.env.buffers = buffers.to_vec().into();
        out.env.uniforms = uniforms.to_vec().into();
        let mut dense = self.dag().side_table(None::<ExprId>);
        for node in self.dag().iter() {
            if !reachable[node] {
                continue;
            }
            let m = |old: Node<'_, ExprData>| {
                dense[old].expect("relink: child densified before parent")
            };
            let new_id = match (node.get(), &*node.kids()) {
                (ExprData::Var(i), _) => out.push_var(*i),
                (ExprData::Placeholder(identity), _) => out.push_placeholder(*identity),
                (ExprData::Const(v), _) => out.push_lit(*v),
                (ExprData::Param(i), _) => out.push_param(*i),
                (ExprData::Buffer(b), _) => out.push_buffer(buffer_slot(*b)),
                (ExprData::Uniform(u), _) => {
                    let decl = self.env.uniforms[u.0 as usize];
                    // Found in the link by identity, never declared: the
                    // link was computed over what is reachable.
                    let slot =
                        out.env.uniforms.find(&decl).unwrap_or_else(|| {
                            panic!("relink: reachable {decl:?} is not in the link")
                        });
                    assert_eq!(
                        uniforms[slot as usize], decl,
                        "relink: uniform declaration disagrees"
                    );
                    out.push_uniform(UniformId(slot))
                }
                (ExprData::Ref(k), _) => out.push_ref(k.clone()),
                (ExprData::Apply(k), &[cx, cy]) => out.push_apply(k.clone(), m(cx), m(cy)),
                (ExprData::Op(op), &[a]) => out.push_unary(*op, m(a)),
                (ExprData::Op(op), &[a, b]) => out.push_binary(*op, m(a), m(b)),
                (ExprData::Op(op), &[a, b, c]) => out.push_ternary(*op, m(a), m(b), m(c)),
                (ExprData::Op(op), kids @ ([] | [_, _, _, _, ..])) => {
                    let mapped: Vec<ExprId> = kids.iter().map(|c| m(*c)).collect();
                    out.push_nary(*op, &mapped)
                }
                (ExprData::Precision(p), kids) => {
                    let mapped: Vec<_> = kids.iter().copied().map(m).collect();
                    out.push_precision(p.clone(), &mapped)
                }
                (ExprData::Fold(header), &[init, step, ref values @ ..]) => {
                    let (lo, hi) = header.attach(values.iter().copied());
                    let (lo, hi, init, step) = (lo.map(m), hi.map(m), m(init), m(step));
                    out.push_fold(header.fold(), [lo, hi], [init, step])
                }
                (data, kids) => panic!(
                    "ExprArena::relink: {data:?} has {} children, which no node of its kind has",
                    kids.len()
                ),
            };
            dense[node] = Some(new_id);
        }
        let new_root = dense[self.at(root)].expect("relink: root is reachable from itself");
        (out, new_root)
    }

    // ───────────────────── display ───────────────────────────

    /// Format the subtree rooted at `root` as an S-expression, matching the
    /// `Expr` display format.
    pub(crate) fn fmt_expr(&self, root: ExprId, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Task<'a> {
            Visit(Node<'a, ExprData>),
            WriteStr(&'static str),
        }

        let mut stack: Vec<Task<'_>> = vec![Task::Visit(self.at(root))];

        while let Some(task) = stack.pop() {
            match task {
                Task::WriteStr(s) => f.write_str(s)?,
                Task::Visit(n) => match (n.get(), &*n.kids()) {
                    (ExprData::Var(i), _) => write!(f, "Var({})", i)?,
                    (ExprData::Placeholder(identity), _) => write!(f, "Placeholder({identity})")?,
                    (ExprData::Const(v), _) => write!(f, "Const({})", v)?,
                    (ExprData::Param(i), _) => write!(f, "Param({})", i)?,
                    (ExprData::Buffer(b), _) => write!(f, "Buffer({})", b.0)?,
                    (ExprData::Uniform(u), _) => write!(f, "Uniform({})", u.0)?,
                    (ExprData::Ref(k), _) => write!(f, "Ref({:#018x})", k.key().bits())?,
                    (ExprData::Apply(k), &[cx, cy]) => {
                        stack.push(Task::WriteStr(")"));
                        stack.push(Task::Visit(cy));
                        stack.push(Task::WriteStr(", "));
                        stack.push(Task::Visit(cx));
                        write!(f, "Apply({:#018x}, ", k.key().bits())?;
                    }
                    (ExprData::Op(op), &[a]) => {
                        stack.push(Task::WriteStr(")"));
                        stack.push(Task::Visit(a));
                        f.write_str(op.name())?;
                        f.write_str("(")?;
                    }
                    (ExprData::Op(op), &[a, b]) => {
                        stack.push(Task::WriteStr(")"));
                        stack.push(Task::Visit(b));
                        stack.push(Task::WriteStr(", "));
                        stack.push(Task::Visit(a));
                        f.write_str(op.name())?;
                        f.write_str("(")?;
                    }
                    (ExprData::Op(op), &[a, b, c]) => {
                        stack.push(Task::WriteStr(")"));
                        stack.push(Task::Visit(c));
                        stack.push(Task::WriteStr(", "));
                        stack.push(Task::Visit(b));
                        stack.push(Task::WriteStr(", "));
                        stack.push(Task::Visit(a));
                        f.write_str(op.name())?;
                        f.write_str("(")?;
                    }
                    (ExprData::Precision(p), kids) => {
                        write!(f, "abs_error({}/{}, ", p.abs_error.0, p.abs_error.1)?;
                        stack.push(Task::WriteStr(")"));
                        stack.push(Task::Visit(kids[0]));
                    }
                    (ExprData::Op(op), kids @ ([] | [_, _, _, _, ..])) => {
                        stack.push(Task::WriteStr(")"));
                        for (i, child) in kids.iter().enumerate().rev() {
                            stack.push(Task::Visit(*child));
                            if i > 0 {
                                stack.push(Task::WriteStr(", "));
                            }
                        }
                        f.write_str(op.name())?;
                        f.write_str("(")?;
                    }
                    (ExprData::Fold(header), &[init, step, ref values @ ..]) => {
                        let (lo, hi) = header.attach(values.iter().copied());
                        stack.push(Task::WriteStr(")"));
                        for value in [hi.value(), lo.value()].into_iter().flatten() {
                            stack.push(Task::Visit(value));
                            stack.push(Task::WriteStr(", "));
                        }
                        stack.push(Task::Visit(step));
                        stack.push(Task::WriteStr(", "));
                        stack.push(Task::Visit(init));
                        write!(f, "{}[{}](", OpKind::Reduce.name(), header)?;
                    }
                    (data, kids) => panic!(
                        "ExprArena::fmt_expr: {data:?} has {} children, which no node of its kind has",
                        kids.len()
                    ),
                },
            }
        }
        Ok(())
    }

    /// Return a [`Display`](core::fmt::Display)-able wrapper for the subtree rooted at `root`.
    #[must_use]
    pub fn display(&self, root: ExprId) -> DisplayExpr<'_> {
        DisplayExpr { arena: self, root }
    }

    /// Compare two subtrees for structural equality without allocating `Expr` trees.
    ///
    /// `self[a]` is compared against `other[b]` node-by-node in lockstep using an
    /// iterative work stack. Both subtrees may live in the same arena (pass `self`
    /// for both `self` and `other`) or in different arenas.
    ///
    /// Constant nodes are compared as [`Lit`]s: a real by exact bit equality,
    /// a mask by its truth. Var and Param indices are compared by value.
    #[must_use]
    pub fn subtree_eq(&self, a: ExprId, other: &ExprArena, b: ExprId) -> bool {
        // Stack of (self-node, other-node) pairs still to be compared.
        let mut stack: Vec<(Node<'_, ExprData>, Node<'_, ExprData>)> = Vec::with_capacity(16);
        stack.push((self.at(a), other.at(b)));

        while let Some((s_n, o_n)) = stack.pop() {
            match ((s_n.get(), &*s_n.kids()), (o_n.get(), &*o_n.kids())) {
                ((ExprData::Var(si), _), (ExprData::Var(oi), _)) => {
                    if si != oi {
                        return false;
                    }
                }
                ((ExprData::Const(sv), _), (ExprData::Const(ov), _)) => {
                    // By typed value: a real bit-exactly, a word by its value,
                    // a mask by its truth.
                    if sv != ov {
                        return false;
                    }
                }
                ((ExprData::Param(si), _), (ExprData::Param(oi), _)) => {
                    if si != oi {
                        return false;
                    }
                }
                // Buffer slots compare by id AND declared shape, so the
                // comparison is meaningful across arenas with different tables.
                ((ExprData::Buffer(sb), _), (ExprData::Buffer(ob), _)) => {
                    if sb != ob
                        || self.env.buffers[sb.0 as usize] != other.env.buffers[ob.0 as usize]
                    {
                        return false;
                    }
                }
                // Uniform slots likewise: by slot AND declaration.
                ((ExprData::Uniform(su), _), (ExprData::Uniform(ou), _)) => {
                    if su != ou
                        || self.env.uniforms[su.0 as usize] != other.env.uniforms[ou.0 as usize]
                    {
                        return false;
                    }
                }
                // A key IS the content, so comparing keys compares the
                // kernels named — no arena is needed to say so.
                ((ExprData::Ref(sk), _), (ExprData::Ref(ok), _)) => {
                    if sk != ok {
                        return false;
                    }
                }
                ((ExprData::Apply(sk), &[s_x, s_y]), (ExprData::Apply(ok), &[o_x, o_y])) => {
                    if sk != ok {
                        return false;
                    }
                    stack.push((s_x, o_x));
                    stack.push((s_y, o_y));
                }
                ((ExprData::Op(s_op), &[s_a]), (ExprData::Op(o_op), &[o_a])) => {
                    if s_op != o_op {
                        return false;
                    }
                    stack.push((s_a, o_a));
                }
                ((ExprData::Op(s_op), &[s_a, s_b]), (ExprData::Op(o_op), &[o_a, o_b])) => {
                    if s_op != o_op {
                        return false;
                    }
                    stack.push((s_a, o_a));
                    stack.push((s_b, o_b));
                }
                (
                    (ExprData::Op(s_op), &[s_a, s_b, s_c]),
                    (ExprData::Op(o_op), &[o_a, o_b, o_c]),
                ) => {
                    if s_op != o_op {
                        return false;
                    }
                    stack.push((s_a, o_a));
                    stack.push((s_b, o_b));
                    stack.push((s_c, o_c));
                }
                ((ExprData::Precision(p), x), (ExprData::Precision(q), y)) => {
                    if p != q || x.len() != y.len() {
                        return false;
                    }
                    stack.extend(x.iter().copied().zip(y.iter().copied()));
                }
                (
                    (ExprData::Fold(s_header), &[s_init, s_step, ref s_values @ ..]),
                    (ExprData::Fold(o_header), &[o_init, o_step, ref o_values @ ..]),
                ) => {
                    let (s_lo, s_hi) = s_header.attach(s_values.iter().copied());
                    let (o_lo, o_hi) = o_header.attach(o_values.iter().copied());
                    if s_header.fold() != o_header.fold()
                        || s_lo.erased() != o_lo.erased()
                        || s_hi.erased() != o_hi.erased()
                    {
                        return false;
                    }
                    stack.push((s_init, o_init));
                    stack.push((s_step, o_step));
                    for (s_value, o_value) in
                        [(s_lo.value(), o_lo.value()), (s_hi.value(), o_hi.value())]
                    {
                        if let (Some(s_value), Some(o_value)) = (s_value, o_value) {
                            stack.push((s_value, o_value));
                        }
                    }
                }
                (
                    (ExprData::Op(s_op), s_kids @ ([] | [_, _, _, _, ..])),
                    (ExprData::Op(o_op), o_kids @ ([] | [_, _, _, _, ..])),
                ) => {
                    if s_op != o_op || s_kids.len() != o_kids.len() {
                        return false;
                    }
                    for (s_kid, o_kid) in s_kids.iter().zip(o_kids) {
                        stack.push((*s_kid, *o_kid));
                    }
                }
                // Different node variants — structurally unequal.
                _ => return false,
            }
        }

        true
    }
}

// ───────────────────────────────────── DisplayExpr ───────────────────────────

/// Wrapper that implements [`fmt::Display`] for an arena subtree.
pub struct DisplayExpr<'a> {
    arena: &'a ExprArena,
    root: ExprId,
}

impl fmt::Display for DisplayExpr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.arena.fmt_expr(self.root, f)
    }
}

// ───────────────────────────────────── Tests ─────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::fold::{Binder, Monoid};
    use alloc::format;

    // ───────────────────────── close_over ─────────────────────────

    /// The ids of `id`'s children, in order.
    fn child_ids(arena: &ExprArena, id: ExprId) -> Vec<ExprId> {
        arena.at(id).children().map(|c| arena.id_of(c)).collect()
    }

    /// A body `X·p + Y` over the `n`th placeholder `p`, and the arena it is
    /// built in.
    fn open_body(n: usize) -> (ExprArena, ExprId, Placeholder) {
        let placeholder = Placeholder::nth(n).expect("a placeholder");
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(Axis::X.var()), a.push_var(Axis::Y.var()));
        let p = a.push_placeholder(placeholder.identity());
        let xp = a.push_binary(OpKind::Mul, x, p);
        let body = a.push_binary(OpKind::Add, xp, y);
        (a, body, placeholder)
    }

    /// Whether an unclosed placeholder is anywhere in `a`.
    fn holds_a_placeholder(a: &ExprArena) -> bool {
        a.dag()
            .iter()
            .any(|node| matches!(*node, ExprData::Placeholder(_)))
    }

    /// The `slot`-th binder.
    fn b(slot: u8) -> Binder {
        Binder::from_slot(slot).expect("a binder slot")
    }

    /// The fold binding the `slot`-th binder with `slot + 1` as accumulator.
    fn sum(slot: u8) -> Fold {
        Fold::new(b(slot), b(slot + 1))
    }

    /// What a builder closes a fold over.
    fn terms(monoid: Monoid, lo: Bound<ExprId>, hi: Bound<ExprId>) -> FoldTerms {
        FoldTerms { monoid, lo, hi }
    }

    /// `close_over` binds the lowest slot the body leaves free, renames the
    /// placeholder to it, and hands back only the fold: here, over a body
    /// already holding a fold at slot 0, slot 1.
    #[test]
    fn close_over_binds_the_lowest_free_binder_and_renames_the_placeholder() {
        let placeholder = Placeholder::nth(0).expect("a placeholder");
        let mut a = ExprArena::new();
        let x = a.push_var(Axis::X.var());
        let slot0 = Binder::from_slot(0).expect("slot 0");
        let inner = a.push_monoid_fold((Monoid::SUM, slot0), [Bound::Lit(0), Bound::Lit(3)], x);
        let p = a.push_placeholder(placeholder.identity());
        let body = a.push_binary(OpKind::Mul, inner, p);

        let (closed, root) = a
            .close_over(
                body,
                placeholder,
                terms(Monoid::SUM, Bound::Lit(0), Bound::Lit(4)),
            )
            .expect("a free binder");
        let n = closed.at(root);
        let (ExprData::Fold(header), &[_init, step, ..]) = (n.get(), &*n.kids()) else {
            panic!("a fold, got {}", closed.display(root));
        };
        let fold = header.fold();
        assert_eq!(fold.binder().slot(), 2, "slots 0..=1 are bound inside");
        let (ExprData::Op(OpKind::Add), &[prod, _acc]) = (step.get(), &*step.kids()) else {
            panic!("the sum step, got {}", closed.display(closed.id_of(step)));
        };
        let (ExprData::Op(OpKind::Mul), &[_, index]) = (prod.get(), &*prod.kids()) else {
            panic!("the product, got {}", closed.display(closed.id_of(prod)));
        };
        assert_eq!(*index, ExprData::Var(fold.binder().var()));
        assert!(!holds_a_placeholder(&closed), "{}", closed.display(root));
    }

    /// The closed arena keeps every declaration of the one the body was
    /// built in, read or not and in order, since a positional binding
    /// supplies them so.
    #[test]
    fn close_over_keeps_every_declaration_in_order() {
        let (mut a, body, placeholder) = open_body(3);
        let unread = UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(1.0),
        };
        a.declare_uniform(unread);
        let (closed, _) = a
            .close_over(
                body,
                placeholder,
                terms(Monoid::MAX, Bound::Lit(0), Bound::Lit(2)),
            )
            .expect("a free binder");
        assert_eq!(closed.uniforms(), [unread]);
    }

    /// A body binding every slot has none left: the fold would be one
    /// deeper than the index space.
    #[test]
    fn close_over_refuses_a_body_that_binds_every_binder() {
        let (mut a, mut body, placeholder) = open_body(0);
        let init = a.push_const(0.0);
        let mut binders = Binder::all();
        while let (Some(idx), Some(acc)) = (binders.next(), binders.next()) {
            body = a.push_fold(
                Fold::new(idx, acc),
                [Bound::Lit(0), Bound::Lit(1)],
                [init, body],
            );
        }
        let unclosed = a.close_over(
            body,
            placeholder,
            terms(Monoid::SUM, Bound::Lit(0), Bound::Lit(1)),
        );
        assert_eq!(unclosed.err(), Some(IndexSpaceFull));
    }

    // 1. test_push_and_access
    #[test]
    fn push_and_access() {
        let mut arena = ExprArena::new();

        let v = arena.push_var(0);
        assert_eq!(arena.at(v).kind(), OpKind::Var);
        assert_eq!(arena.at(v).children().count(), 0);

        let c = arena.push_const(core::f32::consts::PI);
        assert_eq!(arena.at(c).kind(), OpKind::Const);
        assert_eq!(arena.at(c).children().count(), 0);

        let p = arena.push_param(1);
        assert_eq!(arena.at(p).kind(), OpKind::Const); // Param maps to Const kind
        assert_eq!(arena.at(p).children().count(), 0);

        let u = arena.push_unary(OpKind::Neg, v);
        assert_eq!(arena.at(u).kind(), OpKind::Neg);
        let u_children = child_ids(&arena, u);
        assert_eq!(u_children, vec![v]);

        let b = arena.push_binary(OpKind::Add, v, c);
        assert_eq!(arena.at(b).kind(), OpKind::Add);
        let b_children = child_ids(&arena, b);
        assert_eq!(b_children, vec![v, c]);

        let t = arena.push_ternary(OpKind::MulAdd, v, c, p);
        assert_eq!(arena.at(t).kind(), OpKind::MulAdd);
        let t_children = child_ids(&arena, t);
        assert_eq!(t_children, vec![v, c, p]);
    }

    // 2. test_node_count
    #[test]
    fn node_count() {
        let mut arena = ExprArena::new();
        let v0 = arena.push_var(0);
        let c1 = arena.push_const(1.0);
        let root = arena.push_binary(OpKind::Add, v0, c1);
        assert_eq!(arena.len(), 3);
        assert_eq!(arena.node_count_subtree(root), 3);

        let mut arena2 = ExprArena::new();
        let a0 = arena2.push_var(0);
        let a1 = arena2.push_var(1);
        let add = arena2.push_binary(OpKind::Add, a0, a1);
        let c2 = arena2.push_const(2.0);
        let root2 = arena2.push_binary(OpKind::Mul, add, c2);
        assert_eq!(arena2.len(), 5);
        assert_eq!(arena2.node_count_subtree(root2), 5);
    }

    // 3. test_depth
    #[test]
    fn verify_depth() {
        let mut arena = ExprArena::new();
        let v0 = arena.push_var(0);
        let v1 = arena.push_var(1);
        let c3 = arena.push_const(3.0);
        let mul = arena.push_binary(OpKind::Mul, v1, c3);
        let root = arena.push_binary(OpKind::Add, v0, mul);
        assert_eq!(arena.depth(root), 3);
    }

    // 4. test_has_var
    #[test]
    fn verify_has_var() {
        let mut arena1 = ExprArena::new();
        let v0 = arena1.push_var(0);
        let c1 = arena1.push_const(1.0);
        let root1 = arena1.push_binary(OpKind::Add, v0, c1);
        assert!(arena1.has_var(root1));

        let mut arena2 = ExprArena::new();
        let c1 = arena2.push_const(1.0);
        let c2 = arena2.push_const(2.0);
        let root2 = arena2.push_binary(OpKind::Add, c1, c2);
        assert!(!arena2.has_var(root2));
    }

    // 5. test_has_degenerate
    #[test]
    fn verify_has_degenerate() {
        let mut arena1 = ExprArena::new();
        let root1 = arena1.push_const(f32::NAN);
        assert!(arena1.has_degenerate(root1));

        let mut arena2 = ExprArena::new();
        let root2 = arena2.push_const(f32::INFINITY);
        assert!(arena2.has_degenerate(root2));

        let mut arena3 = ExprArena::new();
        let v0 = arena3.push_var(0);
        let c0 = arena3.push_const(0.0);
        let root3 = arena3.push_binary(OpKind::Div, v0, c0);
        assert!(arena3.has_degenerate(root3));

        let mut arena4 = ExprArena::new();
        let c0 = arena4.push_const(0.0);
        let root4 = arena4.push_unary(OpKind::Recip, c0);
        assert!(arena4.has_degenerate(root4));

        let mut arena5 = ExprArena::new();
        let v0 = arena5.push_var(0);
        let c1 = arena5.push_const(1.0);
        let root5 = arena5.push_binary(OpKind::Add, v0, c1);
        assert!(!arena5.has_degenerate(root5));
    }

    // 7. test_clear_preserves_capacity
    #[test]
    fn clear_preserves_capacity() {
        let mut arena = ExprArena::with_capacity(64);
        let v = arena.push_var(0);
        let _c = arena.push_const(1.0);
        assert_eq!(arena.len(), 2);

        arena.clear();
        assert_eq!(arena.len(), 0);
        assert!(arena.is_empty());

        // Push again — should work fine, capacity preserved.
        let v2 = arena.push_var(1);
        assert_eq!(v2, v, "clearing restarts the ids from the first position");
        assert_eq!(arena.len(), 1);
    }

    #[test]
    fn push_gather_should_create_node_when_valid() {
        let mut arena = ExprArena::new();
        let buf = arena.declare_buffer(BufferDecl {
            id: crate::ir::arena::BufferIdentity::mint(),
            width: 16,
            height: 8,
        });
        assert_eq!(arena.buffers().len(), 1);
        assert_eq!(arena.buffer_decl(buf).width, 16);

        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let gather = arena.push_gather(buf, x, y);

        // Gather is a ternary whose first child is the Buffer leaf.
        assert_eq!(arena.at(gather).kind(), OpKind::Gather);
        let children = child_ids(&arena, gather);
        assert_eq!(children.len(), 3);
        assert!(matches!(*arena.at(children[0]), ExprData::Buffer(b) if b == buf));
        assert_eq!(arena.at(children[0]).kind(), OpKind::Buffer);
        assert_eq!(arena.at(children[0]).children().count(), 0); // Buffer is a leaf

        assert_eq!(format!("{}", arena.display(children[0])), "Buffer(0)");
    }

    #[test]
    #[should_panic(expected = "not declared")]
    fn push_buffer_should_panic_when_undeclared() {
        let mut arena = ExprArena::new();
        let _ = arena.push_buffer(BufferId(0));
    }

    /// A fold's metadata is a [`Fold`], so the two things `push_reduce` used
    /// to assert — a combiner that is a monoid, a var index inside the binder
    /// space — are no longer states this function can be *called* in. The
    /// tests that pinned those panics could not be written any more, and the
    /// properties they guarded are in `crate::ir::fold`'s own tests instead. This
    /// is the whole point of the retype: an assertion you delete because the
    /// argument type refuses the value is the one kind you never have to
    /// maintain.
    #[test]
    fn a_fold_carries_its_own_metadata() {
        let mut arena = ExprArena::new();
        let init = arena.push_const(0.0);
        let body = arena.push_var(REDUCE_BINDER_BASE);
        let binder = Binder::from_var(REDUCE_BINDER_BASE).expect("the first binder");
        let acc = Binder::from_slot(1).expect("the second binder");
        let fold = Fold::new(binder, acc);
        let red = arena.push_fold(fold, [Bound::Lit(0), Bound::Lit(4)], [init, body]);

        assert_eq!(arena.at(red).kind(), OpKind::Reduce);
        // Two children — init and step. The binders and extent are
        // not expressions, so nothing that walks children can reach them.
        let children = child_ids(&arena, red);
        assert_eq!(children, alloc::vec![init, body]);
        assert!(matches!(*arena.at(red), ExprData::Fold(h) if h.fold() == fold));
    }

    /// A known bound is the node's data and not a node: a literal pushed after
    /// the fold, equal to its bound, is a fresh node after it, since there is
    /// nothing the fold holds for it to intern to (docs/language/2026-10-20-a-bound-is-a-value.md,
    /// L1). The fold's children are its init and step, and the node reads back
    /// what it was pushed with.
    #[test]
    fn a_literal_bound_is_the_nodes_data() {
        let mut arena = ExprArena::new();
        let init = arena.push_const(0.0);
        let body = arena.push_var(REDUCE_BINDER_BASE);
        let binder = Binder::from_var(REDUCE_BINDER_BASE).expect("the first binder");
        let acc = Binder::from_slot(1).expect("the second binder");
        let fold = Fold::new(binder, acc);
        let red = arena.push_fold(fold, [Bound::Lit(0), Bound::Lit(7)], [init, body]);
        let seven = arena.push_const(7.0);
        let position = |id: ExprId| {
            arena
                .dag()
                .iter()
                .position(|n| arena.id_of(n) == id)
                .expect("an id this arena returned")
        };
        assert_eq!(
            position(seven),
            position(red) + 1,
            "the literal follows the fold"
        );

        assert_eq!(child_ids(&arena, red), [init, body]);
        let n = arena.at(red);
        assert_eq!(
            *n,
            ExprData::Fold(FoldHeader::new(fold, Bound::Lit(0), Bound::Lit(7)))
        );
        assert_eq!(&*n.kids(), &[arena.at(init), arena.at(body)]);
        assert_eq!(
            arena.at(red).fold_header(),
            FoldHeader::new(fold, Bound::Lit(0), Bound::Lit(7))
        );
        assert_eq!(arena.at(red).known_range().expect("known").range(), 0..7);
    }

    /// Constness is discovered where a fold is pushed: a value bound whose
    /// term is a constant naming a count is that count. The fold is the one
    /// over the literal, the same node, with init and step its only children (L1).
    #[test]
    fn push_reduce_reads_a_literal_bound_into_the_node() {
        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(b(0).var());
        let seven = a.push_const(7.0);
        let discovered = a.push_fold(sum(0), [Bound::Lit(0), Bound::Value(seven)], [init, body]);
        let literal = a.push_fold(sum(0), [Bound::Lit(0), Bound::Lit(7)], [init, body]);
        assert_eq!(discovered, literal);
        assert_eq!(child_ids(&a, discovered), [init, body]);
        assert_eq!(a.at(discovered).known_range().expect("known").range(), 0..7);
    }

    /// A constant that names no count stays a value bound — a fraction, a
    /// negative, a count past the domain, a NaN, an infinity — so a literal a
    /// rule or the folder made never panics here; its guard makes the fold NaN
    /// (L5).
    #[test]
    fn push_reduce_keeps_a_literal_naming_no_count_as_a_value() {
        for no_count in [2.5, -1.0, 16_777_218.0, f32::NAN, f32::INFINITY] {
            let mut a = ExprArena::new();
            let init = a.push_const(0.0);
            let body = a.push_var(b(0).var());
            let c = a.push_const(no_count);
            let fold = a.push_fold(sum(0), [Bound::Lit(0), Bound::Value(c)], [init, body]);
            let n = a.at(fold);
            let (ExprData::Fold(header), &[_, _, ref values @ ..]) = (n.get(), &*n.kids()) else {
                panic!("a fold, got {}", a.display(fold));
            };
            let (_, hi) = header.attach(values.iter().copied());
            assert_eq!(hi, Bound::Value(a.at(c)), "{no_count} stays a value");
            assert_eq!(child_ids(&a, fold), [init, body, c]);
            assert_eq!(a.at(fold).known_range(), None);
        }
    }

    /// A mask names no count: a sort error, whatever the fold.
    #[test]
    #[should_panic(expected = "BoundSort")]
    fn push_reduce_refuses_a_mask_bound() {
        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(b(0).var());
        let mask = a.push_lit(Lit::Mask(true));
        let _refused = a.push_fold(sum(0), [Bound::Lit(0), Bound::Value(mask)], [init, body]);
    }

    /// L3: a bound that reads X would make the trip count a function of the
    /// pixel.
    #[test]
    #[should_panic(expected = "BoundVaries")]
    fn push_reduce_refuses_a_bound_reading_x() {
        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(b(0).var());
        let x = a.push_var(Axis::X.var());
        let _refused = a.push_fold(sum(0), [Bound::Lit(0), Bound::Value(x)], [init, body]);
    }

    /// L3, for Y.
    #[test]
    #[should_panic(expected = "BoundVaries")]
    fn push_reduce_refuses_a_bound_reading_y() {
        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(b(0).var());
        let y = a.push_var(Axis::Y.var());
        let _refused = a.push_fold(sum(0), [Bound::Value(y), Bound::Lit(3)], [init, body]);
    }

    /// L3: nor its own binder, which would make the trip count a function of
    /// itself.
    #[test]
    #[should_panic(expected = "BoundVaries")]
    fn push_reduce_refuses_a_bound_reading_its_own_binder() {
        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(b(0).var());
        let own = a.push_var(b(0).var());
        let _refused = a.push_fold(sum(0), [Bound::Lit(0), Bound::Value(own)], [init, body]);
    }

    /// L3 sees through a name: a `Ref` to an X-varying kernel varies as its
    /// referent does.
    #[test]
    #[should_panic(expected = "BoundVaries")]
    fn push_reduce_refuses_a_bound_reading_an_x_varying_ref() {
        use crate::ir::{Kernel, KernelStore};

        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(b(0).var());
        let key = KernelStore::intern(&Kernel::x().add(&Kernel::constant(1.0)));
        let named = a.push_ref(key);
        let _refused = a.push_fold(sum(0), [Bound::Lit(0), Bound::Value(named)], [init, body]);
    }

    /// What L3 admits: an enclosing fold's index (a triangular `0..i`), a
    /// uniform (a per-call count), and a placeholder, an enclosing fold's index
    /// before its slot is chosen.
    #[test]
    fn push_reduce_takes_a_bound_reading_an_enclosing_binder_a_uniform_or_a_placeholder() {
        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(b(0).var());
        let decl = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(3.0),
        });
        let enclosing = a.push_var(b(2).var());
        let uniform = a.push_uniform(decl);
        let placeholder =
            a.push_placeholder(Placeholder::nth(0).expect("a placeholder").identity());
        for bound in [enclosing, uniform, placeholder] {
            let fold = a.push_fold(sum(0), [Bound::Lit(0), Bound::Value(bound)], [init, body]);
            let n = a.at(fold);
            let (ExprData::Fold(header), &[_, _, ref values @ ..]) = (n.get(), &*n.kids()) else {
                panic!("a fold, got {}", a.display(fold));
            };
            let (_, hi) = header.attach(values.iter().copied());
            assert_eq!(hi, Bound::Value(a.at(bound)));
        }
    }

    /// The sort is refused before the variance: a mask fold with a value bound
    /// that also reads X is a sort error (the plan's §1.4), not a variance
    /// error, because `close_over` makes the cheap check first.
    #[test]
    #[should_panic(expected = "BoundSort")]
    fn the_sort_is_refused_before_the_variance() {
        let (mut a, body, placeholder) = open_body(0);
        let x = a.push_var(Axis::X.var());
        let _refused = a.close_over(
            body,
            placeholder,
            terms(Monoid::ANY, Bound::Lit(0), Bound::Value(x)),
        );
    }

    /// A fold's bound is read outside the fold's binding: a binder it reads is
    /// free in the fold, and bound again only by a fold around it.
    #[test]
    fn free_index_reads_a_value_bound_unmasked() {
        let mut a = ExprArena::new();
        let init = a.push_const(0.0);
        let body = a.push_var(b(0).var());
        let enclosing = a.push_var(b(2).var());
        let inner = a.push_fold(
            sum(0),
            [Bound::Lit(0), Bound::Value(enclosing)],
            [init, body],
        );
        assert_eq!(a.free_index(inner), Some(b(2).var()));
        let outer = a.push_fold(sum(2), [Bound::Lit(0), Bound::Lit(3)], [init, inner]);
        assert_eq!(a.free_index(outer), None);
    }

    /// A value bound's term is copied into the closed arena after the body,
    /// and the uniform tables are the open arena's.
    #[test]
    fn close_over_copies_a_value_bound_after_the_body() {
        let (mut a, body, placeholder) = open_body(0);
        let decl = UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(5.0),
        };
        let slot = a.declare_uniform(decl);
        let count = a.push_uniform(slot);
        let (closed, root) = a
            .close_over(
                body,
                placeholder,
                terms(Monoid::SUM, Bound::Lit(0), Bound::Value(count)),
            )
            .expect("a free binder");

        let nodes: Vec<Node<'_, ExprData>> = closed.dag().iter().collect();
        assert_eq!(*nodes[0], ExprData::Var(b(0).var()), "the binder's Var");
        let fold = closed.at(root);
        let (ExprData::Fold(header), &[_, _, ref values @ ..]) = (fold.get(), &*fold.kids()) else {
            panic!("a fold last, got {}", closed.display(root));
        };
        let (_, hi) = header.attach(values.iter().copied());
        let Bound::Value(term) = hi else {
            panic!("a value bound, got {hi:?}");
        };
        assert_eq!(*term, ExprData::Uniform(UniformId(0)));
        assert_eq!(closed.uniforms(), a.uniforms());
    }

    /// A bound whose term is a constant naming a count is the fold's data and
    /// copies nothing: closed over that constant, the arena is the one closed
    /// over the literal, node for node, and holds no `Const(4.0)` (L1).
    #[test]
    fn close_over_reads_a_literal_bound_and_copies_nothing_for_it() {
        let (mut a, body, placeholder) = open_body(0);
        let four = a.push_const(4.0);
        let (by_term, _) = a
            .close_over(
                body,
                placeholder,
                terms(Monoid::SUM, Bound::Lit(0), Bound::Value(four)),
            )
            .expect("a free binder");
        let (by_literal, _) = a
            .close_over(
                body,
                placeholder,
                terms(Monoid::SUM, Bound::Lit(0), Bound::Lit(4)),
            )
            .expect("a free binder");
        let nodes = |arena: &ExprArena| {
            arena
                .dag()
                .iter()
                .map(|n| (n.get().clone(), child_ids(arena, arena.id_of(n))))
                .collect::<Vec<_>>()
        };
        assert_eq!(nodes(&by_term), nodes(&by_literal));
        assert!(
            !nodes(&by_term)
                .iter()
                .any(|(data, _)| matches!(data, ExprData::Const(Lit::Real(v)) if *v == 4.0)),
            "the constant 4.0 was read into the header, not copied"
        );
    }

    /// A fold may not take a slot its bound reads (L3), so `lowest_two_free_binders`
    /// sees the bound: here `hi` reads slot 0 free, and the fold binds slot 1.
    #[test]
    fn close_over_binds_past_a_slot_its_bound_reads() {
        let (mut a, body, placeholder) = open_body(0);
        let free = a.push_var(b(0).var());
        let (closed, root) = a
            .close_over(
                body,
                placeholder,
                terms(Monoid::SUM, Bound::Lit(0), Bound::Value(free)),
            )
            .expect("a free binder");
        let ExprData::Fold(header) = *closed.at(root) else {
            panic!("a fold, got {}", closed.display(root));
        };
        assert_eq!(header.fold().binder(), b(1));
        assert_eq!(closed.free_index(root), Some(b(0).var()));
    }

    /// The fold's own placeholder is its binder after the rename, and a bound
    /// may not read its own fold's binder (L3).
    #[test]
    #[should_panic(expected = "BoundVaries")]
    fn close_over_refuses_a_bound_reading_its_own_placeholder() {
        let (mut a, body, placeholder) = open_body(0);
        let own = a.push_placeholder(placeholder.identity());
        let _refused = a.close_over(
            body,
            placeholder,
            terms(Monoid::SUM, Bound::Lit(0), Bound::Value(own)),
        );
    }

    /// A fold prints its header, then its init and step.
    #[test]
    fn a_fold_displays_its_header_then_its_body() {
        let mut arena = ExprArena::new();
        let binder = Binder::from_slot(0).expect("slot 0");
        let body = arena.push_var(binder.var());
        let fold = arena.push_monoid_strided(
            (Monoid::MAX, binder, 2),
            [Bound::Lit(0), Bound::Lit(8)],
            body,
        );
        assert_eq!(
            format!("{}", arena.display(fold)),
            "reduce[fold_4,5[0..8) step 2](Const(-inf), max(Var(4), Var(5)))"
        );
    }

    /// Two folds that differ only in a bound are different terms. The bounds
    /// left `Fold`, which `subtree_eq` compared whole, so they are compared
    /// here by name.
    #[test]
    fn subtree_eq_compares_a_folds_bounds() {
        let mut arena = ExprArena::new();
        let init = arena.push_const(0.0);
        let binder = Binder::from_slot(0).expect("slot 0");
        let body = arena.push_var(binder.var());
        let fold = sum(0);
        let to_four = arena.push_fold(fold, [Bound::Lit(0), Bound::Lit(4)], [init, body]);
        let to_five = arena.push_fold(fold, [Bound::Lit(0), Bound::Lit(5)], [init, body]);
        let from_one = arena.push_fold(fold, [Bound::Lit(1), Bound::Lit(4)], [init, body]);
        assert!(arena.subtree_eq(to_four, &arena, to_four));
        assert!(!arena.subtree_eq(to_four, &arena, to_five), "hi differs");
        assert!(!arena.subtree_eq(to_four, &arena, from_one), "lo differs");
    }

    // 8. test_nary
    #[test]
    fn nary() {
        let mut arena = ExprArena::new();
        let v0 = arena.push_var(0);
        let v1 = arena.push_var(1);
        let c = arena.push_const(42.0);

        let tup = arena.push_nary(OpKind::Tuple, &[v0, v1, c]);
        assert_eq!(arena.at(tup).kind(), OpKind::Tuple);

        let children = child_ids(&arena, tup);
        assert_eq!(children, vec![v0, v1, c]);
        assert_eq!(arena.at(tup).children().len(), 3);
    }

    // 9. test_display
    #[test]
    fn verify_display() {
        let mut arena = ExprArena::new();
        let v0 = arena.push_var(0);
        let v1 = arena.push_var(1);
        let c2 = arena.push_const(2.0);
        let root = arena.push_ternary(OpKind::MulAdd, v0, v1, c2);
        // `display` matches the canonical `Expr` S-expression format.
        assert_eq!(
            format!("{}", arena.display(root)),
            "mul_add(Var(0), Var(1), Const(2))"
        );
    }

    #[test]
    fn a_nodes_children_know_their_count() {
        let mut arena = ExprArena::new();
        let v = arena.push_var(0);
        let c = arena.push_const(1.0);
        let bin = arena.push_binary(OpKind::Add, v, c);

        assert_eq!(arena.at(v).children().len(), 0);
        assert_eq!(arena.at(bin).children().len(), 2);
    }

    // ───────────────────────── free_index ─────────────────────────

    /// An index is free where no fold around the read binds it: a
    /// placeholder always, a binder outside its `Reduce`, and neither a
    /// coordinate nor a binder under the `Reduce` that binds it.
    #[test]
    fn an_index_is_free_only_outside_the_fold_that_binds_it() {
        let mut a = ExprArena::new();
        let x = a.push_var(Axis::X.var());
        assert_eq!(a.free_index(x), None, "a coordinate is read, never bound");

        let binder = Binder::from_slot(1).expect("a binder");
        let i = a.push_var(binder.var());
        assert_eq!(a.free_index(i), Some(binder.var()));
        let body = a.push_binary(OpKind::Mul, x, i);
        let fold = a.push_monoid_fold((Monoid::SUM, binder), [Bound::Lit(0), Bound::Lit(4)], body);
        assert_eq!(a.free_index(fold), None, "bound under its fold");

        // The same binder read beside the fold, outside it, is free: a
        // scan for "some binder Var is reachable" cannot tell this from the
        // line above.
        let beside = a.push_binary(OpKind::Add, fold, i);
        assert_eq!(a.free_index(beside), Some(binder.var()));

        let placeholder = Placeholder::nth(0).expect("a placeholder");
        let p = a.push_placeholder(placeholder.identity());
        let both = a.push_binary(OpKind::Add, beside, p);
        assert_eq!(
            a.free_index(both),
            Some(binder.var()),
            "the lowest free index, the binder below the placeholder"
        );
        let open = a.push_binary(OpKind::Add, fold, p);
        assert_eq!(a.free_index(open), Some(REDUCE_BINDER_BASE));
    }

    // ───────────────────── open_fold / close_fold ─────────────────────

    /// A fold built where its body is written is `close_over`'s fold of
    /// that body, spliced into the enclosing arena — and the enclosing arena
    /// gains that and nothing else: the placeholder stayed in the copy.
    #[test]
    fn a_fold_opened_and_closed_is_close_overs_and_leaves_nothing_behind() {
        let mut a = ExprArena::new();
        let x = a.push_var(Axis::X.var());
        let before = a.len();
        let open = a.open_fold(0).expect("depth 0 is in range");
        let index = open.index();
        let body = a.push_binary(OpKind::Mul, x, index);
        let fold = a
            .close_fold(open, body, terms(Monoid::SUM, Bound::Lit(0), Bound::Lit(4)))
            .expect("one fold binds one binder");

        let (range, step) = {
            let n = a.at(fold);
            let (ExprData::Fold(header), &[_init, step, ..]) = (n.get(), &*n.kids()) else {
                panic!("a fold, got {}", a.display(fold));
            };
            (header.fold(), a.id_of(step))
        };
        assert_eq!(range.binder().slot(), 0);
        let index = a.push_var(range.binder().var());
        let step_node = a.at(step);
        assert_eq!(*step_node, ExprData::Op(OpKind::Add));
        let product = step_node.kids()[0];
        assert_eq!(*product, ExprData::Op(OpKind::Mul));
        assert_eq!(&*product.kids(), &[a.at(x), a.at(index)]);
        assert_eq!(a.free_index(fold), None);
        assert_eq!(
            a.len(),
            before + 6,
            "the binder's Var, the product, init, acc Var, step Add and the fold; no placeholder"
        );
    }

    /// No deeper than the index space: one fold per binder.
    #[test]
    fn a_fold_opens_no_deeper_than_the_binders() {
        let mut a = ExprArena::new();
        assert!(a.open_fold(Binder::COUNT - 1).is_some());
        assert!(a.open_fold(Binder::COUNT).is_none());
    }

    // ───────────────────────── compact ─────────────────────────

    /// What `root` does not reach is dropped, and every declaration is kept
    /// in its slot, read or not.
    #[test]
    fn compact_keeps_the_program_and_every_declaration() {
        let mut a = ExprArena::new();
        let unread = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(1.0),
        });
        let read = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(2.0),
        });
        let _garbage = a.push_uniform(unread);
        let x = a.push_var(Axis::X.var());
        let _also_garbage = a.push_binary(OpKind::Sub, x, x);
        let u = a.push_uniform(read);
        let root = a.push_binary(OpKind::Add, x, u);

        let (compact, compact_root) = a.compact(root);
        assert_eq!(compact.len(), 3, "X, the read uniform, the sum");
        assert_eq!(compact.uniforms(), a.uniforms(), "every slot, in order");
        assert!(compact.subtree_eq(compact_root, &a, root));
    }
}

#[cfg(test)]
mod composition_tests {
    use super::*;
    #[test]
    fn precision_splice_only_visits_chosen_dag_once() {
        use crate::ir::requirement::{Certificate, Encoding, Precision};
        use core::cell::Cell;
        let mut src = ExprArena::new();
        let spec = Precision {
            inputs: vec![],
            scheduled: 0,
            abs_error: (1, core::num::NonZeroU64::MIN),
            alternatives: vec![
                Certificate {
                    encoding: Encoding::Binary32,
                    error: (0, 1)
                };
                2
            ],
        };
        let zero = src.push_const(0.);
        let x = src.push_var(0);
        let decl = BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 1,
        };
        let slot = src.declare_buffer(decl);
        let sample = src.push_gather(slot, x, zero);
        let padding = src.push_binary(OpKind::Mul, sample, zero);
        let unused = src.push_binary(OpKind::Add, x, padding);
        let inner = src.push_precision(spec.clone().into(), &[x, unused, x]);
        let unreachable = src.push_precision(spec.clone().into(), &[x, x, unused]);
        let outer = src.push_precision(spec.into(), &[x, unreachable, inner]);
        let root = src.push_binary(OpKind::Mul, outer, outer);
        let visited = Cell::new(0);
        let mut dst = ExprArena::new();
        let target = dst.splice_precision(&src, root, |id| {
            assert!(id == outer || id == inner, "visited a rejected alternative");
            visited.set(visited.get() + 1);
            1
        });
        assert_eq!(visited.get(), 2);
        assert_eq!(dst.buffers().len(), 0);
        let node = dst.at(target);
        assert_eq!(node.kind(), OpKind::Mul);
        assert!(node.children().all(|n| matches!(*n, ExprData::Var(0))));
    }

    // ───────────────────────── uniforms ─────────────────────────

    /// A fragment reading one uniform, as `Uniform::kernel` would build it.
    fn uniform_fragment(decl: UniformDecl) -> (ExprArena, ExprId) {
        let mut a = ExprArena::new();
        let slot = a.declare_uniform(decl);
        let root = a.push_uniform(slot);
        (a, root)
    }

    fn uniform_decl(default: f32) -> UniformDecl {
        UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(default),
        }
    }

    /// The order agrees with `Eq` on the default's bits: `-0.0` and `0.0` are
    /// two declarations and order apart, and a NaN default orders against
    /// itself as equal.
    #[test]
    fn a_uniform_declaration_orders_by_the_defaults_bits() {
        use core::cmp::Ordering;
        let id = UniformIdentity::mint();
        let at = |default: f32| UniformDecl {
            id,
            default: Some(default),
        };
        assert_eq!(at(f32::NAN).cmp(&at(f32::NAN)), Ordering::Equal);
        assert_ne!(at(-0.0).cmp(&at(0.0)), Ordering::Equal);
        assert_eq!(
            at(-0.0).cmp(&at(0.0)),
            (-0.0f32).to_bits().cmp(&0.0f32.to_bits())
        );
        let later = UniformIdentity::mint();
        assert_eq!(
            at(5.0).cmp(&UniformDecl {
                id: later,
                default: Some(1.0)
            }),
            Ordering::Less,
            "the identity orders before the default"
        );
    }

    #[test]
    #[should_panic(expected = "disagree on default")]
    fn one_identity_with_two_defaults_is_refused() {
        let id = UniformIdentity::mint();
        let (donor, r) = uniform_fragment(UniformDecl {
            id,
            default: Some(1.0),
        });
        let mut host = ExprArena::new();
        let _ = host.declare_uniform(UniformDecl {
            id,
            default: Some(2.0),
        });
        let _ = host.splice(&donor, r);
    }

    #[test]
    fn subtree_eq_distinguishes_uniform_declarations() {
        let (a, ra) = uniform_fragment(uniform_decl(1.0));
        let (b, rb) = uniform_fragment(uniform_decl(1.0));
        assert!(a.subtree_eq(ra, &a, ra));
        assert!(!a.subtree_eq(ra, &b, rb), "same slot, different instance");
    }

    /// A fragment spliced with its uniforms placed by the caller is one
    /// application of a function of them: `u·s + X` over an input `u` and
    /// a shared term `s`, applied at two of the host's uniforms, is the two
    /// terms written in the host by hand — each input built once however
    /// often it is read, the shared term one node, and nothing declared.
    #[test]
    fn splicing_with_placed_uniforms_applies_the_fragment() {
        let mut template = ExprArena::new();
        let [u, s] = [0, 1].map(|_| template.declare_uniform(uniform_decl(0.0)));
        let (u, s) = (template.push_uniform(u), template.push_uniform(s));
        let x = template.push_var(0);
        let us = template.push_binary(OpKind::Mul, u, s);
        let uu = template.push_binary(OpKind::Mul, u, u);
        let body = template.push_binary(OpKind::Add, us, x);
        let body = template.push_binary(OpKind::Sub, body, uu);

        let mut host = ExprArena::new();
        let slots = [1.0, 2.0].map(|v| host.declare_uniform(uniform_decl(v)));
        let x = host.push_var(0);
        let shared = host.push_unary(OpKind::Sqrt, x);
        let mut built = 0;
        let copies = slots.map(|slot| {
            host.splice_with(
                &template,
                body,
                Substitution::Values(&[]),
                |arena, input| {
                    built += 1;
                    match input.0 {
                        0 => arena.push_uniform(slot),
                        _ => shared,
                    }
                },
            )
            .0
        });
        assert_eq!(
            built, 4,
            "each input built once per copy, though `u` is read thrice"
        );
        assert_eq!(host.uniforms().len(), 2, "nothing declared");

        let by_hand = slots.map(|slot| {
            let u = host.push_uniform(slot);
            let us = host.push_binary(OpKind::Mul, u, shared);
            let uu = host.push_binary(OpKind::Mul, u, u);
            let term = host.push_binary(OpKind::Add, us, x);
            host.push_binary(OpKind::Sub, term, uu)
        });
        assert_eq!(copies, by_hand, "hash-consed onto the same nodes");
        assert_ne!(copies[0], copies[1]);
    }

    // ───────────────────── typed arena (T3) ──────────────────────

    #[test]
    fn sort_column_records_every_node_sort() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let r = a.push_const(1.5);
        let i = a.push_lit(Lit::Int(42));
        let m = a.push_lit(Lit::Mask(true));
        let p = a.push_param(0);
        let u_slot = a.declare_uniform(uniform_decl(3.0));
        let u = a.push_uniform(u_slot);
        let b_slot = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        });
        let buf = a.push_buffer(b_slot);

        assert_eq!(a.sort(x), Sort::Real);
        assert_eq!(a.sort(r), Sort::Real);
        assert_eq!(a.sort(i), Sort::Int);
        assert_eq!(a.sort(m), Sort::Mask);
        assert_eq!(a.sort(p), Sort::Real);
        assert_eq!(a.sort(u), Sort::Real);
        assert_eq!(a.sort(buf), Sort::Buffer);

        let sum = a.push_binary(OpKind::Add, x, y);
        let cmp = a.push_binary(OpKind::Lt, x, y);
        let trunc = a.push_unary(OpKind::TruncToInt, x);
        let to_f = a.push_unary(OpKind::IntToFloat, i);
        let bits = a.push_unary(OpKind::Bits, x);
        let flt = a.push_unary(OpKind::Float, bits);
        let isum = a.push_binary(OpKind::IAdd, trunc, i);
        let mand = a.push_binary(OpKind::BitAnd, cmp, m);
        let wand = a.push_binary(OpKind::BitAnd, bits, i);
        let mxor = a.push_binary(OpKind::BitXor, cmp, m);
        let wxor = a.push_binary(OpKind::BitXor, bits, i);
        let if_r = a.push_ternary(OpKind::If, cmp, x, r);
        let if_i = a.push_ternary(OpKind::If, cmp, bits, i);
        let if_m = a.push_ternary(OpKind::If, cmp, cmp, m);
        let gather = a.push_gather(b_slot, x, y);
        let lookup = a.push_ternary(OpKind::Lookup, buf, y, i);
        let tup = a.push_nary(OpKind::Tuple, &[x, i, m]);

        assert_eq!(a.sort(sum), Sort::Real);
        assert_eq!(a.sort(cmp), Sort::Mask);
        assert_eq!(a.sort(trunc), Sort::Int);
        assert_eq!(a.sort(to_f), Sort::Real);
        assert_eq!(a.sort(bits), Sort::Int);
        assert_eq!(a.sort(flt), Sort::Real);
        assert_eq!(a.sort(isum), Sort::Int);
        assert_eq!(a.sort(mand), Sort::Mask);
        assert_eq!(a.sort(wand), Sort::Int);
        assert_eq!(a.sort(mxor), Sort::Mask);
        assert_eq!(a.sort(wxor), Sort::Int);
        assert_eq!(a.sort(if_r), Sort::Real);
        assert_eq!(a.sort(if_i), Sort::Int);
        assert_eq!(a.sort(if_m), Sort::Mask);
        assert_eq!(a.sort(gather), Sort::Real);
        assert_eq!(a.sort(lookup), Sort::Int);
        assert_eq!(a.sort(tup), Sort::Tuple);

        let b0 = Binder::from_slot(0).unwrap();
        let fold_r = a.push_monoid_fold((Monoid::SUM, b0), [Bound::Lit(0), Bound::Lit(4)], sum);
        let fold_i = a.push_monoid_fold((Monoid::ISUM, b0), [Bound::Lit(0), Bound::Lit(4)], isum);
        let fold_m = a.push_monoid_fold((Monoid::ANY, b0), [Bound::Lit(0), Bound::Lit(4)], cmp);
        assert_eq!(a.sort(fold_r), Sort::Real);
        assert_eq!(a.sort(fold_i), Sort::Int);
        assert_eq!(a.sort(fold_m), Sort::Mask);
    }

    #[test]
    fn try_push_rejects_ill_typed_constructions_with_structured_type_error() {
        let mut a = ExprArena::new();
        let r = a.push_var(0);
        let i = a.push_lit(Lit::Int(7));
        let m = a.push_lit(Lit::Mask(true));
        let b_slot = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        });
        let buf = a.push_buffer(b_slot);

        assert_eq!(
            a.try_push_binary(OpKind::Add, r, m),
            Err(TypeError {
                op: OpKind::Add,
                operand: Some(1),
                got: Some(Sort::Mask),
                want: ExpectedSort::Exact(Sort::Real),
            })
        );
        assert_eq!(
            a.try_push_binary(OpKind::Add, r, i),
            Err(TypeError {
                op: OpKind::Add,
                operand: Some(1),
                got: Some(Sort::Int),
                want: ExpectedSort::Exact(Sort::Real),
            })
        );
        assert_eq!(
            a.try_push_binary(OpKind::IAdd, r, i),
            Err(TypeError {
                op: OpKind::IAdd,
                operand: Some(0),
                got: Some(Sort::Real),
                want: ExpectedSort::Exact(Sort::Int),
            })
        );
        assert_eq!(
            a.try_push_unary(OpKind::Bits, i),
            Err(TypeError {
                op: OpKind::Bits,
                operand: Some(0),
                got: Some(Sort::Int),
                want: ExpectedSort::Exact(Sort::Real),
            })
        );
        assert_eq!(
            a.try_push_unary(OpKind::Float, r),
            Err(TypeError {
                op: OpKind::Float,
                operand: Some(0),
                got: Some(Sort::Real),
                want: ExpectedSort::Exact(Sort::Int),
            })
        );
        assert_eq!(
            a.try_push_binary(OpKind::BitAnd, m, i),
            Err(TypeError {
                op: OpKind::BitAnd,
                operand: Some(1),
                got: Some(Sort::Int),
                want: ExpectedSort::Exact(Sort::Mask),
            })
        );
        assert_eq!(
            a.try_push_binary(OpKind::BitOr, r, r),
            Err(TypeError {
                op: OpKind::BitOr,
                operand: Some(0),
                got: Some(Sort::Real),
                want: ExpectedSort::Bitwise,
            })
        );
        assert_eq!(
            a.try_push_ternary(OpKind::If, [r, r, r]),
            Err(TypeError {
                op: OpKind::If,
                operand: Some(0),
                got: Some(Sort::Real),
                want: ExpectedSort::Exact(Sort::Mask),
            })
        );
        assert_eq!(
            a.try_push_ternary(OpKind::If, [m, r, i]),
            Err(TypeError {
                op: OpKind::If,
                operand: Some(2),
                got: Some(Sort::Int),
                want: ExpectedSort::Exact(Sort::Real),
            })
        );
        assert_eq!(
            a.try_push_ternary(OpKind::If, [m, buf, buf]),
            Err(TypeError {
                op: OpKind::If,
                operand: Some(1),
                got: Some(Sort::Buffer),
                want: ExpectedSort::Lane,
            })
        );
        assert_eq!(
            a.try_push_ternary(OpKind::Gather, [r, r, r]),
            Err(TypeError {
                op: OpKind::Gather,
                operand: Some(0),
                got: Some(Sort::Real),
                want: ExpectedSort::Exact(Sort::Buffer),
            })
        );
        assert_eq!(
            a.try_push_ternary(OpKind::Lookup, [buf, r, r]),
            Err(TypeError {
                op: OpKind::Lookup,
                operand: Some(2),
                got: Some(Sort::Real),
                want: ExpectedSort::Exact(Sort::Int),
            })
        );

        let fold = Fold::new(Binder::from_slot(0).unwrap(), Binder::from_slot(1).unwrap());
        assert_eq!(
            a.try_push_fold(fold, [Bound::Lit(0), Bound::Lit(4)], [r, i]),
            Err(TypeError {
                op: OpKind::Reduce,
                operand: Some(1),
                got: Some(Sort::Int),
                want: ExpectedSort::Exact(Sort::Real),
            })
        );
        let u_slot = a.declare_uniform(uniform_decl(4.0));
        let u = a.push_uniform(u_slot);
        let u_mask = a.push_binary(OpKind::Lt, u, u);
        assert_eq!(
            a.try_push_fold(fold, [Bound::Lit(0), Bound::Value(u_mask)], [r, r]),
            Err(TypeError {
                op: OpKind::Reduce,
                operand: Some(2),
                got: Some(Sort::Mask),
                want: ExpectedSort::Exact(Sort::Real),
            })
        );
    }

    #[test]
    #[should_panic(expected = "type error in Add operand 1: got Mask, want Real")]
    fn infallible_push_panics_naming_op_and_sorts() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let m = a.push_lit(Lit::Mask(true));
        let _ = a.push_binary(OpKind::Add, x, m);
    }

    #[test]
    fn arena_clear_resets_sort_column() {
        let mut a = ExprArena::new();
        let m = a.push_lit(Lit::Mask(true));
        assert_eq!(a.sort(m), Sort::Mask);
        a.clear();
        let i = a.push_lit(Lit::Int(9));
        assert_eq!(a.sort(i), Sort::Int);
    }
}
