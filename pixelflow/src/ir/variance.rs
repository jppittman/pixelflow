//! # Dependency keys and variance
//!
//! `At` represents one layer of a residual by its original operator and
//! live operands. [`factor_key`] interprets these without copying the DAG. Raw
//! axes form a particularly cheap key, [`Variance`]. A bounded producer
//! can instead seed intermediate labels and keep their identities even
//! when two labels depend on exactly the same axes.
//!
//! Which variables an expression depends on, as a bitset. This is the shared
//! type used by both the e-graph's extractor (`pixelflow-search`, which prices
//! a node by [`LatticeShape::evals`] of it) and codegen's loop placement
//! (`pixelflow-codegen`'s `arena_to_schedule`, which carries each node's
//! variance onto the def it lowers to, and `place_roots`, which places by it).
//!
//! ## Variable Mapping
//!
//! - Bit 0 (X): pixel column — varies per pixel
//! - Bit 1 (Y): pixel row — varies per scanline
//! - Bits 2..4: retired. They were the Z and W axes; a lattice has
//!   [`COORD_AXES`](crate::ir::arena::COORD_AXES) axes and a per-call scalar is a
//!   uniform, whose variance is `CONST`.
//! - Bits 4..64: the reduction index slots — vary per step of the binder
//!   that binds them. Every bit the word has past the axes: the control
//!   plane is 64-bit, and how deep folds may nest is what the word holds,
//!   not a count chosen on its own.
//!
//! ## Scopes are binders
//!
//! A scope is something that binds a variable, and the bitset says which scopes
//! enclose an expression. Coordinates are bound by the lattice nest, reduction
//! indices by [`Kernel::over`](crate::ir::Kernel::over) — the same kind of thing,
//! so they share the bitset.
//!
//! | Variance | Scope | Meaning |
//! |----------|-------|---------|
//! | `0b0000_0000` | Const | Compile-time constant — a uniform is here |
//! | `0b0000_0010` | Scanline | Y-only, compute once per scanline |
//! | `0b0000_0001` | Pixel | X-dependent, compute per pixel |
//! | `0b0001_0000` | Binder | varies with reduction slot 4 only |
//!
//! The rule: the shallowest scope that binds every variable in the bitset. That
//! one rule is loop-invariant code motion, hoisting out of a reduction, and
//! constant folding — see `docs/archive/designs/lattice-scheduling-types.md`.

/// Which variables an expression depends on: one bit per variable.
///
/// Coordinates X=bit0, Y=bit1; reduction index slots in bits `4..64`.
/// Bits 2 and 3 are the retired Z and W axes and are never set. Operations:
/// - `union`: bitwise OR (join — a binary op depends on both operands' vars)
/// - `intersection`: bitwise AND (meet — what every one of several equal
///   terms is free of, the whole term is free of)
/// - `without`: set difference — what a binder does to its own index
///
/// This type is `no_std` compatible and zero-cost (single `u64`). It was a
/// `u8`, which capped nesting at four folds — a width no measurement asked
/// for, and one the lattice's own three folds would have all but used up.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Variance(u64);

/// Bit positions for each variable.
impl Variance {
    /// No dependencies — compile-time constant.
    pub const CONST: Self = Self(0);

    /// Depends on X (pixel column). Bit 0.
    pub const X: Self = Self(1 << 0);

    /// Depends on Y (pixel row). Bit 1.
    pub const Y: Self = Self(1 << 1);

    /// The coordinates the lattice nest binds (X, Y).
    pub const COORDS: Self = Self(0b0000_0011);

    /// How many variable indices the bitset names: the coordinates, the two
    /// retired axes, and every reduction index slot. [`Self::from_var`]
    /// accepts `0..VARIABLES`, and a `Var` past it is not a variable this
    /// analysis knows.
    pub const VARIABLES: u8 = u64::BITS as u8;

    /// The reduction index slots a binder can bind: every bit past the
    /// coordinates and the retired axes.
    pub const BINDERS: Self = Self(u64::MAX << crate::ir::arena::REDUCE_BINDER_BASE);

    /// Every variable — the top of the lattice, and the answer whenever the
    /// analysis cannot prove something narrower.
    pub const ALL: Self = Self(u64::MAX);

    /// Create from a variable index: `0..2` are the coordinates X/Y,
    /// `4..VARIABLES` the reduction index slots.
    ///
    /// Indices 2 and 3 were the Z and W axes.
    /// [`ExprArena::push_var`](crate::ir::arena::ExprArena::push_var) still
    /// builds them — `Var` is also a rewrite metavariable — and it is
    /// `emit::compile` that refuses one, so the bits stay constructible
    /// and belong to no scope.
    ///
    /// **Note what that costs, because it is a trap.** Bits 2 and 3 are
    /// outside *both* [`Self::COORDS`] and [`Self::BINDERS`], so a value
    /// naming a retired axis names no scope, and placement would send it to
    /// the per-call prologue. When they were `Z`/`W` inside `COORDS` they
    /// were never hoisted. The failure mode got strictly worse when the axes
    /// retired, which is exactly why the emitter's refusal is unconditional
    /// rather than advisory.
    ///
    /// # Panics
    ///
    /// Panics if `var_idx >= VARIABLES`.
    #[inline]
    #[must_use]
    pub const fn from_var(var_idx: u8) -> Self {
        assert!(
            var_idx < Self::VARIABLES,
            "variable index must be below Variance::VARIABLES"
        );
        Self(1 << var_idx)
    }

    /// What a `Var` leaf whose index is `index` varies with: its own bit for a
    /// coordinate, a retired axis or a binder slot (`0..VARIABLES`,
    /// [`Self::from_var`]); nothing for a placeholder, an enclosing fold's
    /// index before `ExprArena::close_over` chooses its slot (the
    /// [`Placeholder::COUNT`](crate::ir::fold::Placeholder::COUNT) indices from
    /// `VARIABLES`); and every variable for an index past them, which this
    /// analysis does not know.
    ///
    /// A placeholder names no bit because the bit it will have is chosen when
    /// its fold closes, and is none the term reading it binds or reads
    /// (`close_over` takes the lowest slot no fold reachable from the body or
    /// its bounds binds and no `Var` there reads). A placeholder is a
    /// binder-to-be, never a coordinate, and L3 is checked again when
    /// `close_over` renames it into a slot and re-pushes the fold. So the one
    /// question a placeholder's variance is asked — L3's, inside
    /// `close_over`: does this bound vary with a coordinate, or with its own
    /// fold's binder? — has the answer no, which is exact, and a triangular
    /// fold built through the builder is accepted.
    ///
    /// That answer is *not* "closed". A placeholder can escape its builder (a
    /// closure may keep a clone of the index it was given), and the term that
    /// holds it is open while its variance is empty. So a variance never
    /// decides that a term is closed: a closedness check asks
    /// [`ExprArena::free_index`], which counts a placeholder free
    /// (`Kernel::by_ref`, and the runtime tier's unit walk beside its
    /// variance assertion). Placement does read a variance, and reads it only
    /// of a term from which a `Var` that is no fold's binder has already been
    /// refused (codegen's lowering, in its `Var` arm), so a placeholder is
    /// never placed as a constant.
    #[inline]
    #[must_use]
    pub const fn of_var(index: u8) -> Self {
        if index < Self::VARIABLES {
            return Self::from_var(index);
        }
        if (index as usize)
            < crate::ir::fold::PLACEHOLDER_BASE as usize + crate::ir::fold::Placeholder::COUNT
        {
            return Self::CONST;
        }
        Self::ALL
    }

    /// Size of this projection in a rectangular domain. Resolve axes at the
    /// current lexical site, since sibling folds can reuse an index slot.
    /// Missing axes and products exceeding u128 have no representable size.
    #[must_use]
    pub fn cardinality(self, mut extent: impl FnMut(u8) -> Option<u64>) -> Option<u128> {
        let mut axes = self.bits();
        let mut cells = Some(1u128);
        while axes != 0 {
            let axis = axes.trailing_zeros() as u8;
            axes &= axes - 1;
            let n = extent(axis)?;
            // An empty dimension also annihilates an overflowing prefix.
            cells = match n {
                0 => Some(0),
                _ => cells.and_then(|v| v.checked_mul(u128::from(n))),
            };
        }
        cells
    }

    /// Get the raw bits.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    // --- Lattice operations ---

    /// Union (join): the result depends on everything either operand depends on.
    /// Used WITHIN a single expression node (a binary op joins its children).
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Set difference: drop `other`'s variables from this set.
    ///
    /// This is what a binder does. Every other node either preserves its
    /// children's variance or unions it; `⊕_{i∈D}` is the only construct that
    /// *shrinks* the set, because it binds `i` and so `i` is no longer free in
    /// the result:
    ///
    /// ```text
    /// deps(⊕_{i∈D} body) = deps(body) \ {i}
    /// ```
    #[inline]
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Intersection (meet): the variables both operands depend on.
    ///
    /// Used ACROSS terms known to be equal. Each term's variance is an
    /// over-approximation of the one function they all denote, so a variable
    /// absent from *any* of them is absent from the function:
    ///
    /// ```text
    /// var(C) = ⋂_{n ∈ C} var(n)
    /// ```
    ///
    /// This is the lattice meet, not a choice of representative: `X ∩ Y` is
    /// `CONST`, because a function that is constant along `Y` (the first
    /// term says so) and constant along `X` (the second does) is constant.
    #[inline]
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    // --- Queries ---

    /// True if no variable dependencies (compile-time constant).
    #[inline]
    #[must_use]
    pub const fn is_const(self) -> bool {
        self.0 == 0
    }

    /// True if this depends on variable `var_idx` — i.e. it must be evaluated
    /// inside the scope that binds it.
    ///
    /// # Panics
    ///
    /// Panics if `var_idx >= VARIABLES`.
    #[inline]
    #[must_use]
    pub const fn depends_on(self, var_idx: u8) -> bool {
        self.0 & Self::from_var(var_idx).0 != 0
    }

    /// True if this can be hoisted out of the scope binding `var_idx`.
    ///
    /// The one question the schedule asks, at every level: the X loop asks it of
    /// `0`, a scanline of `1`, a reduction of its own index slot. `is_x_invariant`
    /// is this with `0` written in.
    ///
    /// # Panics
    ///
    /// Panics if `var_idx >= VARIABLES`.
    #[inline]
    #[must_use]
    pub const fn is_invariant_in(self, var_idx: u8) -> bool {
        !self.depends_on(var_idx)
    }

    /// True if depends on X (must be in the inner pixel loop).
    #[inline]
    #[must_use]
    pub const fn depends_on_x(self) -> bool {
        self.0 & Self::X.0 != 0
    }

    /// True if does NOT depend on X (can be hoisted out of the pixel loop).
    #[inline]
    #[must_use]
    pub const fn is_x_invariant(self) -> bool {
        !self.depends_on_x()
    }

    /// True if this depends on any reduction index — it lives inside a binder
    /// body and cannot be hoisted past it.
    #[inline]
    #[must_use]
    pub const fn depends_on_binder(self) -> bool {
        self.0 & Self::BINDERS.0 != 0
    }

    /// Project axis-indexed values onto the coordinates read by this term.
    /// An unused axis has extent one, read coordinate zero, or no argument
    /// dependencies, according to the caller. Free fold indices are separate.
    #[must_use]
    pub fn project_coordinates<T: Clone>(self, [x, y]: [T; 2], unused: T) -> [T; 2] {
        [
            if self.depends_on_x() {
                x
            } else {
                unused.clone()
            },
            if self.depends_on_y() { y } else { unused },
        ]
    }

    /// Which caller binders this piece reads after coordinate substitution.
    /// A fold index in an actual argument remains a caller binder.
    #[must_use]
    pub fn pullback(self, args: [Self; 2]) -> Self {
        Self::at(self, args)
    }

    /// Return the live actuals in formal order. Identity on the live ports
    /// alone is enough to keep the original name.
    pub(crate) fn application<T: Copy>(
        self,
        args: [T; 2],
        reads: impl Fn(T, crate::ir::arena::Axis) -> bool,
    ) -> Option<[Option<T>; 2]> {
        let live = self.project_coordinates(args.map(Some), None);
        if live
            .iter()
            .zip(crate::ir::arena::Axis::ALL)
            .all(|(&arg, axis)| arg.is_none_or(|id| reads(id, axis)))
        {
            return None;
        }
        Some(live)
    }

    /// True if depends on Y.
    #[inline]
    #[must_use]
    pub const fn depends_on_y(self) -> bool {
        self.0 & Self::Y.0 != 0
    }
}

impl core::fmt::Debug for Variance {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.is_const() {
            return write!(f, "Variance(CONST)");
        }
        write!(f, "Variance{{")?;
        let mut first = true;
        for bit in 0..Self::VARIABLES {
            if self.0 & (1 << bit) == 0 {
                continue;
            }
            if !first {
                write!(f, ",")?;
            }
            first = false;
            match bit {
                0 => write!(f, "X")?,
                1 => write!(f, "Y")?,
                // A retired axis: no arena can name one, but the macro
                // tier's e-graph indexes its names in the same space.
                2 | 3 => write!(f, "?{bit}")?,
                // Reduction index slots print as the slot they bind, so a
                // variance set reads back as the binders that enclose the node.
                slot => write!(f, "i{slot}")?,
            }
        }
        write!(f, "}}")
    }
}

impl core::fmt::Display for Variance {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Debug::fmt(self, f)
    }
}

// ───────────────────── Arena-level variance analysis ─────────────────────

use crate::ir::{
    Kernel, Term,
    arena::{BufferDecl, UniformDecl},
};
use alloc::collections::{BTreeMap, BTreeSet};

use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::dag::{Dag, Node, SideTable};
use crate::ir::expr::ExprData;
use crate::ir::fold::KnownRange;

/// A sufficient dependency key, possibly finer than the cofactor partition. Equal keys must give equal results
/// for each fixed assignment of the free inputs. Joining child keys gives
/// a sufficient cut through an operation, without enumerating assignments.
pub(crate) trait SufficientKey: Clone {
    const EMPTY: Self;
    fn join(self, other: Self) -> Self;

    fn joint(keys: impl Iterator<Item = Self>) -> Self {
        keys.fold(Self::EMPTY, Self::join)
    }
}

/// Keys that can be substituted into an expression.
pub(crate) trait DependencyKey: SufficientKey {
    fn projection(axes: Variance) -> Self;
    /// Discharge the index bound by a reduction.
    fn bind(self, index: Variance) -> Self;

    /// Compose a formal projection with the supplied argument keys.
    /// An unused argument cannot invalidate the cut or introduce a binder.
    fn at(formal: Variance, actual: [Self; 2]) -> Self {
        let free = Self::projection(formal.without(Variance::COORDS));
        formal
            .project_coordinates(actual, Self::EMPTY)
            .into_iter()
            .fold(free, Self::join)
    }

    /// A bound is both a value dependency and a schedule dependency.
    fn into_bound(self) -> Self {
        self
    }

    fn schedules_on(&self, _acc: u8) -> bool {
        false
    }

    /// Only the step binds the index and accumulator. An empty fold reads just init.
    fn fold_key(
        header: &crate::ir::fold::FoldHeader,
        mut keys: impl Iterator<Item = Self>,
    ) -> Self {
        let init = keys.next().expect("a fold requires init");
        if header.known_range().is_some_and(KnownRange::is_empty) {
            return init;
        }
        let step = keys.next().expect("a fold requires a step");
        let fold = header.fold();
        let acc = fold.acc().var();
        let feedback = step.schedules_on(acc);
        let bound = Variance::from_var(fold.binder().var()).union(Variance::from_var(acc));
        let mut result = init.join(step.bind(bound));
        // A nested endpoint reading the accumulator sees init and prior steps.
        if feedback {
            result = result.into_bound();
        }
        keys.map(Self::into_bound).fold(result, Self::join)
    }
}

impl SufficientKey for Variance {
    const EMPTY: Self = Self::CONST;
    fn join(self, other: Self) -> Self {
        self.union(other)
    }
}

impl DependencyKey for Variance {
    fn projection(axes: Variance) -> Self {
        axes
    }
    fn bind(self, index: Variance) -> Self {
        self.without(index)
    }
}

// A binding query has just two keys: no inputs, or the entire selected
// tuple. Coordinates and local binders are fixed across those bindings.
impl SufficientKey for bool {
    const EMPTY: Self = false;
    fn join(self, other: Self) -> Self {
        self || other
    }
}

impl DependencyKey for bool {
    fn projection(_: Variance) -> Self {
        false
    }
    fn bind(self, _: Variance) -> Self {
        self
    }
}

/// An input to a closed kernel. Identities survive arena remapping and
/// distinguish separate arguments with the same default or table shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) enum KernelInput {
    /// Horizontal sample coordinate.
    X,
    /// Vertical sample coordinate.
    Y,
    /// A scalar binding, including a count.
    Uniform(UniformDecl),
    /// The contents of a bound table.
    Buffer(BufferDecl),
}

impl From<crate::ir::Uniform> for KernelInput {
    fn from(u: crate::ir::Uniform) -> Self {
        Self::Uniform(u.decl())
    }
}

/// Sufficient projections of a selected bound set. All other inputs are
/// held fixed. Equal values on the key imply equal results. The key may
/// contain redundant inputs when an arithmetic identity cancels a read.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct InputFactors {
    /// Inputs needed for the output, including those controlling loop bounds.
    pub(crate) value: BTreeSet<KernelInput>,
    /// Inputs used to compute reachable fold endpoints.
    pub(crate) schedule: BTreeSet<KernelInput>,
    // Lexical dependencies are discharged before returning a closed key.
    reads: Variance,
    bound_reads: Variance,
}

/// A residual is a source expression with holes at the producer nodes.
/// Holes are identified by DAG identity, so fan-out never adds a port.
/// Coordinates remain ordinary free variables unless explicitly abstracted.
pub(crate) struct Residual<A, I = ExprId> {
    pub(crate) source: A,
    pub(crate) root: I,
    pub(crate) key: Vec<I>,
}

impl<A: core::borrow::Borrow<ExprArena>> Residual<A> {
    pub(crate) fn producers(&self) -> impl ExactSizeIterator<Item = Term<'_>> {
        self.key.iter().map(|&id| self.source.borrow().term(id))
    }

    pub(crate) fn apply(&self, dst: &mut ExprArena, actual: &[ExprId]) -> ExprId {
        assert_eq!(actual.len(), self.key.len(), "residual arity mismatch");
        let edits: Vec<_> = self
            .key
            .iter()
            .copied()
            .zip(actual.iter().copied())
            .collect();
        dst.splice_replacing(self.source.borrow(), self.root, &edits)
    }
}

impl<'a> Residual<&'a ExprArena> {
    /// Realize a proven two-coordinate cut, verifying that substitution
    /// recovers the exact original expression, including captures.
    pub(crate) fn axes(
        source: &'a ExprArena,
        root: ExprId,
        labels: [Option<ExprId>; 2],
    ) -> (ExprArena, ExprId) {
        let mut body = ExprArena::new();
        let mut check = ExprArena::new();
        let mut ports = Vec::new();
        let mut undo = Vec::new();
        let mut key = Vec::new();
        for (i, label) in labels.into_iter().enumerate() {
            if let Some(label) = label {
                let port = body.push_var(i as u8);
                key.push(label);
                ports.push(port);
                undo.push((port, check.splice(source, label)));
            }
        }
        let value = Self { source, root, key }.apply(&mut body, &ports);
        assert_eq!(
            check.splice_replacing(&body, value, &undo),
            check.splice(source, root),
            "residual substitution lost an input"
        );
        (body, value)
    }
}

impl Kernel {
    /// Compute support from the symbolic call graph. The second projection
    /// opens names only if a consumer requests the executable residual.
    pub(crate) fn factor_over(
        &self,
        select: impl Fn(KernelInput) -> bool,
    ) -> (InputFactors, impl FnOnce() -> Residual<ExprArena>) {
        assert!(
            self.root().free_index().is_none(),
            "factor_over requires a closed kernel"
        );
        let mut support = inputs(self.term());
        support.value.retain(|&i| select(i));
        support.schedule.retain(|i| support.value.contains(i));
        (support, move || {
            let mut source = ExprArena::new();
            let root = source.splice_term(self.linked().term());
            // Give the residual two formal axes: the bound tuple and
            // the free tuple. Lexical slots keep their ordinary meanings.
            // Exactly BOUND rules out constants, mixed nodes and open steps.
            const BOUND: Variance = Variance::X;
            const FREE: Variance = Variance::Y;
            let sides = project(source.dag(), |n| {
                KernelInput::leaf(source.term(source.id_of(n)))
                    .map(|i| if select(i) { BOUND } else { FREE })
            });
            let key = frontier(source.at(root), |_, n| {
                let lift = sides[n] == BOUND;
                (lift, !lift)
            })
            .map(|n| source.id_of(n))
            .collect();
            Residual { source, root, key }
        })
    }
}

impl KernelInput {
    fn leaf(t: Term<'_>) -> Option<Self> {
        match *t.node() {
            ExprData::Var(0) => Some(Self::X),
            ExprData::Var(1) => Some(Self::Y),
            ExprData::Uniform(u) => Some(Self::Uniform(*t.uniform_decl(u))),
            ExprData::Buffer(b) => Some(Self::Buffer(*t.buffer_decl(b))),
            _ => None,
        }
    }
}

/// Each edge chooses whether to publish a producer and whether to
/// descend into it. A single residual stops there. A definition also
/// publishes nested cuts for subsequent placement decisions.
/// A node reached both directly and through another producer can still
/// be a port in its own right. Maintain source order for reproducibility.
pub(crate) fn frontier<'a>(
    root: Node<'a, ExprData>,
    mut cut: impl FnMut(Option<Node<'a, ExprData>>, Node<'a, ExprData>) -> (bool, bool),
) -> impl Iterator<Item = Node<'a, ExprData>> {
    let dag = root.dag();
    let mut ports = dag.side_table(false);
    let mut live = dag.side_table(false);
    (ports[root], live[root]) = cut(None, root);
    for n in dag.iter().rev() {
        if live[n] {
            for c in live_children(n) {
                let (publish, descend) = cut(Some(n), c);
                ports[c] |= publish;
                live[c] |= descend;
            }
        }
    }
    dag.iter().filter(move |&n| ports[n])
}

impl InputFactors {
    pub(crate) fn changes(
        &self,
        uniform: impl Fn(&UniformDecl) -> bool,
        buffer: impl Fn(&BufferDecl) -> bool,
    ) -> bool {
        self.value.iter().any(|input| match input {
            KernelInput::Uniform(u) => uniform(u),
            KernelInput::Buffer(b) => buffer(b),
            KernelInput::X | KernelInput::Y => unreachable!("coordinate in captures"),
        })
    }
}

impl Default for InputFactors {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl SufficientKey for InputFactors {
    const EMPTY: Self = Self {
        value: BTreeSet::new(),
        schedule: BTreeSet::new(),
        reads: Variance::CONST,
        bound_reads: Variance::CONST,
    };
    fn join(mut self, mut other: Self) -> Self {
        if self.value.len() < other.value.len() {
            core::mem::swap(&mut self, &mut other);
        }
        self.reads = self.reads.union(other.reads);
        self.bound_reads = self.bound_reads.union(other.bound_reads);
        self.value.extend(other.value);
        self.schedule.extend(other.schedule);
        self
    }
}

impl DependencyKey for InputFactors {
    fn projection(axes: Variance) -> Self {
        let mut key = Self::EMPTY;
        key.reads = axes.intersection(Variance::BINDERS);
        if axes.depends_on_x() {
            key.value.insert(KernelInput::X);
        }
        if axes.depends_on_y() {
            key.value.insert(KernelInput::Y);
        }
        key
    }
    fn bind(mut self, vars: Variance) -> Self {
        self.reads = self.reads.without(vars);
        self.bound_reads = self.bound_reads.without(vars);
        self
    }
    fn schedules_on(&self, acc: u8) -> bool {
        self.bound_reads.depends_on(acc)
    }
    fn into_bound(mut self) -> Self {
        self.bound_reads = self.reads;
        self.schedule.clone_from(&self.value);
        self
    }
}

// Move a key at its last use. A chain with many distinct arguments should
// never keep a growing copy of the entire prefix at every node.
fn inputs(term: Term<'_>) -> InputFactors {
    let root = term.node();
    let mut uses = live_uses(root);
    let mut keys = root.dag().side_table(InputFactors::EMPTY);
    for n in root.dag().iter() {
        if uses[n] == 0 {
            continue;
        }
        keys[n] = At::new(n).interpret(
            |c| {
                uses[c] -= 1;
                if uses[c] == 0 {
                    core::mem::take(&mut keys[c])
                } else {
                    keys[c].clone()
                }
            },
            |leaf| {
                if let ExprData::Ref(k) | ExprData::Apply(k) = leaf {
                    return k.captures().clone();
                }
                let mut key = InputFactors::EMPTY;
                key.value.insert(
                    KernelInput::leaf(term.at(n))
                        .unwrap_or_else(|| panic!("unresolved input in closed kernel: {leaf:?}")),
                );
                key
            },
        );
    }
    core::mem::take(&mut keys[root])
}

pub(crate) fn live_uses(root: Node<'_, ExprData>) -> SideTable<usize> {
    uses_from(&[root])
}

pub(crate) fn uses_from(roots: &[Node<'_, ExprData>]) -> SideTable<usize> {
    let dag = roots.first().expect("a residual needs a root").dag();
    let mut uses = dag.side_table(0usize);
    for &root in roots {
        uses[root] += 1;
    }
    for n in dag.iter().rev() {
        if uses[n] != 0 {
            for c in live_children(n) {
                uses[c] += 1;
            }
        }
    }
    uses
}

/// Direct dependencies in evaluation order. An empty fold only reads init.
pub(crate) fn live_children(n: Node<'_, ExprData>) -> impl Iterator<Item = Node<'_, ExprData>> {
    At::new(n).ports()
}

/// Compare evaluations at the same point with caller-selected bindings.
pub(crate) fn binding_changes(
    term: Term<'_>,
    keys: &SideTable<bool>,
    uniform: impl Fn(&crate::ir::arena::UniformDecl) -> bool,
    buffer: impl Fn(&crate::ir::arena::BufferDecl) -> bool,
) -> bool {
    At::new(term.node()).interpret(
        |c| keys[c],
        |leaf| match leaf {
            ExprData::Uniform(u) => uniform(term.uniform_decl(*u)),
            ExprData::Buffer(b) => buffer(term.buffer_decl(*b)),
            ExprData::Param(_) | ExprData::Placeholder(_) => true,
            ExprData::Ref(k) | ExprData::Apply(k) => k.captures().changes(uniform, buffer),
            _ => unreachable!("only bindings enter the capture query"),
        },
    )
}

// Preserve port order. None means an uncovered path or more distinct
// labels than the realization admits. The empty tuple is a constant.
impl<T: Copy + Eq, const N: usize> SufficientKey for Option<[Option<T>; N]> {
    const EMPTY: Self = Some([None; N]);
    fn join(self, other: Self) -> Self {
        let mut labels = self?;
        for label in other?.into_iter().flatten() {
            if !labels.contains(&Some(label)) {
                *labels.iter_mut().find(|x| x.is_none())? = Some(label);
            }
        }
        Some(labels)
    }
}

impl DependencyKey for Option<[Option<ExprId>; 2]> {
    fn projection(axes: Variance) -> Self {
        axes.is_const().then_some([None; 2])
    }
    fn bind(self, _: Variance) -> Self {
        // A label may itself mention the index.
        None
    }
}

/// Propagate one cut through a node. A discovery pass may seed a proven
/// intermediate label instead of descending further. The raw projection
/// specialization computes variance with one word per node.
///
/// # Panics
/// An application must have two argument slots and a reduction a body.
pub(crate) fn factor_key<'a, K: DependencyKey>(
    node: Node<'a, ExprData>,
    child: impl Fn(Node<'a, ExprData>) -> K,
) -> K {
    At::new(node).interpret(child, |_| K::EMPTY)
}

/// One layer of a symbolic residual. The original DAG is the program:
/// operands are ports, with named calls binding only the used formals.
/// No graph is copied until a consumer substitutes new producers.
#[derive(Clone, Copy)]
struct At<'a> {
    body: Node<'a, ExprData>,
    // Bit mask for the two actuals of a named application. Ordinary
    // operations retain every operand, including arbitrarily wide nodes.
    call: Option<Variance>,
}

impl<'a> At<'a> {
    fn new(body: Node<'a, ExprData>) -> Self {
        let call = match body.get() {
            ExprData::Apply(k) => {
                assert_eq!(
                    body.child_count(),
                    2,
                    "an application needs both coordinates"
                );
                Some(k.variance())
            }
            _ => None,
        };
        Self { body, call }
    }

    fn ports(self) -> impl Iterator<Item = Node<'a, ExprData>> {
        let empty = matches!(self.body.get(), ExprData::Fold(h) if h.known_range().is_some_and(KnownRange::is_empty));
        self.body.children().enumerate().filter_map(move |(i, c)| {
            let live = self
                .call
                .map_or(!empty || i == 0, |v| v.depends_on(i as u8));
            live.then_some(c)
        })
    }

    fn interpret<K: DependencyKey>(
        self,
        child: impl FnMut(Node<'a, ExprData>) -> K,
        capture: impl FnOnce(&ExprData) -> K,
    ) -> K {
        let args = self.ports().map(child);
        match self.body.get() {
            ExprData::Var(idx) => K::projection(Variance::of_var(*idx)),
            ExprData::Const(_) => K::EMPTY,
            leaf @ (ExprData::Placeholder(_) | ExprData::Buffer(_) | ExprData::Uniform(_)) => {
                capture(leaf)
            }
            leaf @ ExprData::Param(_) => K::projection(Variance::ALL).join(capture(leaf)),
            leaf @ ExprData::Ref(k) => K::projection(k.variance()).join(capture(leaf)),
            leaf @ ExprData::Apply(_) => {
                let free = self
                    .call
                    .expect("missing call signature")
                    .without(Variance::COORDS);
                K::projection(free).join(K::joint(args)).join(capture(leaf))
            }
            ExprData::Op(_) | ExprData::Precision(_) => K::joint(args),
            ExprData::Fold(h) => K::fold_key(h, args),
        }
    }
}

/// What every node of `dag` varies with, as a side table: one forward pass,
/// since a graph lists children before parents.
///
/// Read by `pixelflow-search`'s `nnue::factored::variance_histogram` (the
/// classification behind `Extraction::chosen_variance`), by
/// `passes::lower_dwrt`'s tabulation rule, and by `pixelflow-codegen`'s
/// lowering, which carries each node's entry onto the def it becomes.
#[must_use]
pub fn table(dag: &Dag<ExprData>) -> SideTable<Variance> {
    project(dag, |_| None)
}

// Evaluate the same formal ports under a new assignment of input axes.
fn project<'a>(
    dag: &'a Dag<ExprData>,
    seed: impl Fn(Node<'a, ExprData>) -> Option<Variance>,
) -> SideTable<Variance> {
    let mut keys = dag.side_table(Variance::CONST);
    for n in dag.iter() {
        keys[n] = seed(n).unwrap_or_else(|| factor_key(n, |c| keys[c]));
    }
    keys
}

impl Node<'_, ExprData> {
    /// What the term at this node varies with: the transfer run from here
    /// over what it reaches, each node once — `table(dag)[node]`, for the
    /// price of the term rather than of its graph.
    ///
    /// The rooted driver exists for L3 (`ExprArena::push_reduce`): a fold's
    /// bound is a leaf at the user surfaces and a few nodes after a rule, the
    /// graph holding it is the whole kernel, and every rebuild re-pushes every
    /// value-bounded fold. A graph-sized table per push is the shape
    /// `passes::differentiate` measured at 86 s on a 613-piece text run, so
    /// the memo is keyed, not graph-sized, and a `Ref` the term does not reach
    /// is not resolved.
    ///
    /// A named definition supplies its own cached variance. Only the
    /// actual arguments of the application belong to this walk.
    #[must_use]
    pub fn variance(self) -> Variance {
        let mut memo: BTreeMap<u32, Variance> = BTreeMap::new();
        let mut stack = alloc::vec![(self, false)];
        while let Some((node, expanded)) = stack.pop() {
            if memo.contains_key(&node.index()) {
                continue;
            }
            if expanded {
                let v = factor_key(node, |c| memo[&c.index()]);
                memo.insert(node.index(), v);
                continue;
            }
            stack.push((node, true));
            stack.extend(live_children(node).map(|c| (c, false)));
        }
        memo[&self.index()]
    }
}

/// What the term at `root` varies with: [`Node::variance`] of it.
#[must_use]
pub(crate) fn variance_from(arena: &ExprArena, root: ExprId) -> Variance {
    arena.at(root).variance()
}

/// The extents of the lattice a kernel is compiled for: samples per axis,
/// `[x, y]`.
///
/// A kernel together with its lattice is a closed, finite, loop-free
/// expression: every axis has a static extent, so the whole program is one
/// straight-line DAG and a loop is only its run-length-encoded form. This is
/// the compile-time half of `pixelflow_core::Lattice` — the same `extent`,
/// with `origin` erased and nothing else erased. It is part of every compile
/// cache key, so a lattice of a different size is a different kernel:
/// resizing is recompilation, by decision
/// (`docs/archive/plans/2026-09-01-loop-aware-codegen.md`).
///
/// An axis of extent 1 is a per-call constant; an axis of larger extent is a
/// binder the emitted code loops over: `program::lattice::collapse` wraps the
/// kernel in one fold per axis, and codegen emits each as a loop.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LatticeShape([u32; crate::ir::arena::COORD_AXES]);

impl LatticeShape {
    /// No lattice: one batch of caller-supplied points per call. Nothing is a
    /// binder.
    pub const POINT: Self = Self([1; crate::ir::arena::COORD_AXES]);

    /// A lattice with these samples per axis.
    #[inline]
    #[must_use]
    pub const fn new(extent: [u32; crate::ir::arena::COORD_AXES]) -> Self {
        Self(extent)
    }

    /// Samples per axis, `[x, y]`.
    #[inline]
    #[must_use]
    pub const fn extent(self) -> [u32; crate::ir::arena::COORD_AXES] {
        self.0
    }

    /// One exact integer domain per lattice axis, before origin and warp.
    #[must_use]
    pub fn indices(self) -> [crate::ir::fold::IndexDomain; crate::ir::arena::COORD_AXES] {
        self.0
            .map(|n| crate::ir::fold::IndexDomain::new(0..n.into(), 1))
    }

    /// How many times this lattice evaluates a value whose dependencies are
    /// `deps` — the weight its cost carries in the whole program.
    ///
    /// The loop nest runs Y outermost to X innermost, and nothing is
    /// materialized, so a value is recomputed once per iteration of the
    /// innermost axis it depends on: the product of the extents from that
    /// axis outward. A value depending on X runs at every sample; one
    /// depending only on Y runs once per row; one depending on nothing — a
    /// uniform's arithmetic included — runs once per call. That single rule
    /// is loop-invariant code motion and constant folding, priced.
    ///
    /// A dependency on a reduction binder counts as the innermost scope,
    /// every sample: this type carries neither the binder's trip count nor
    /// where codegen places its fold (one that reads no coordinate runs once
    /// per call, outside the lattice's folds). The case arises whenever a fold
    /// survives saturation — `pixelflow-search`'s extractor weights every node
    /// of a fold's body by this — so a node that reads a binder weighs what a
    /// per-sample node weighs, whatever else it reads, and the fold's trip
    /// count is not in the weight at all.
    #[inline]
    #[must_use]
    pub const fn evals(self, deps: Variance) -> u64 {
        let innermost = if deps.depends_on_binder() {
            0
        } else {
            let bits = deps.bits();
            if bits == 0 {
                return 1;
            }
            bits.trailing_zeros() as usize
        };
        let mut count: u64 = 1;
        let mut axis = innermost;
        while axis < crate::ir::arena::COORD_AXES {
            count *= self.0[axis] as u64;
            axis += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_each_coordinate_and_lexical_index_once() {
        let i = Variance::from_var(crate::ir::arena::REDUCE_BINDER_BASE);
        let j = Variance::from_var(Variance::VARIABLES - 1);
        let extent = |axis| match axis {
            0 => Some(13),
            1 => Some(7),
            a if i.depends_on(a) => Some(11),
            a if j.depends_on(a) => Some(3),
            _ => None,
        };
        let product = Variance::X.union(i).union(Variance::Y.union(i)).union(j);
        assert_eq!(product.cardinality(extent), Some(13 * 7 * 11 * 3));
        assert_eq!(product.without(i).cardinality(extent), Some(13 * 7 * 3));
        assert_eq!(Variance::CONST.cardinality(|_| None), Some(1));
        assert_eq!(product.cardinality(|_| None), None);
        assert_eq!(product.cardinality(|_| Some(u64::MAX)), None);
        assert_eq!(
            product.cardinality(|a| Some(if j.depends_on(a) { 0 } else { u64::MAX })),
            Some(0)
        );
    }

    #[test]
    fn symbolic_exponential_residuals_replay_and_rebind_without_saturation() {
        use crate::lattice::Lattice;
        let x = Kernel::x();
        let y = Kernel::y();
        let exp = x.mul(&y).exp().by_ref();
        for producer in [x.clone(), x.mul(&x), x.sin()] {
            let f = exp.at(&producer, &y);
            let (support, open) = f.factor_over(|i| i == KernelInput::X);
            let r = open();
            assert_eq!(support.value, [KernelInput::X].into());
            let [port] = *r.key.as_slice() else {
                panic!("expected one producer");
            };
            assert_eq!(r.producers().next().unwrap().key(), producer.term().key());
            let mut proof = ExprArena::new();
            let original = proof.splice(&r.source, port);
            assert_eq!(
                r.apply(&mut proof, &[original]),
                proof.splice(&r.source, r.root)
            );
            let mut out = ExprArena::new();
            let arg = out.push_var(0);
            let value = r.apply(&mut out, &[arg]);
            let residual = Kernel::from_parts(out, value);
            for (a, b) in [(-2., 0.25), (0., -1.), (1., 0.5)] {
                let k = Lattice::eval_at(&producer, a, b);
                assert_eq!(
                    Lattice::eval_at(&residual, k, b),
                    Lattice::eval_at(&f, a, b)
                );
            }
        }
    }

    #[test]
    fn shared_producers_have_one_port_and_dead_actuals_have_none() {
        let sine = Kernel::x().sin();
        let f = sine.mul(&Kernel::y()).add(&sine);
        let (_, open) = f.factor_over(|i| i == KernelInput::X);
        let r = open();
        assert_eq!(r.key.len(), 1);
        let mut out = ExprArena::new();
        let two = out.push_const(2.);
        let value = r.apply(&mut out, &[two]);
        assert_eq!(out.at(value).variance(), Variance::Y);
        let g = Kernel::y().cos().by_ref().at(&sine, Kernel::y());
        assert!(g.factor_over(|i| i == KernelInput::X).1().key.is_empty());
        assert_eq!(g.root().variance(), Variance::Y);
    }

    #[test]
    fn subsets_commute_with_named_application_and_preserve_count_roles() {
        use crate::ir::{Monoid, Uniform, operations::FoldSchedule};
        let [n, gain, shift, dead] = std::array::from_fn(|_| Uniform::new(4.));
        let body = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.), &n.kernel(), |i| {
            Kernel::x().mul(&gain.kernel()).add(i)
        });
        let field = body
            .by_ref()
            .at(Kernel::y().add(&shift.kernel()), dead.kernel())
            .by_ref();
        let all = [
            KernelInput::X,
            KernelInput::Y,
            n.into(),
            gain.into(),
            shift.into(),
            dead.into(),
        ];
        let linked = field.linked();
        for mask in 0..64 {
            let selected = |i| mask & (1 << all.iter().position(|&a| a == i).unwrap()) != 0;
            let (key, open) = field.factor_over(selected);
            let residual = open();
            let mut proof = ExprArena::new();
            let args: Vec<_> = residual
                .producers()
                .map(|term| {
                    assert!(term.node().free_index().is_none());
                    let deps = inputs(term);
                    assert!(!deps.value.is_empty() && deps.value.iter().copied().all(selected));
                    proof.splice_term(term)
                })
                .collect();
            assert_eq!(args.is_empty(), key.value.is_empty());
            assert_eq!(
                residual.apply(&mut proof, &args),
                proof.splice(&residual.source, residual.root)
            );
            assert_eq!(key, linked.factor_over(selected).0);
            assert_eq!(
                key.value,
                all[1..5].iter().copied().filter(|&i| selected(i)).collect()
            );
            assert_eq!(
                key.schedule,
                [n.into()].into_iter().filter(|&i| selected(i)).collect()
            );
        }
        let symbolic = field.operations().symbolic(FoldSchedule::Inline).unwrap();
        assert_eq!(symbolic.parameters(), &[n.identity()]);
        assert_eq!(field.root().variance(), Variance::Y);
    }

    #[test]
    fn a_bound_set_can_exceed_a_machine_word_and_share_subgraphs() {
        let vars: [crate::ir::Uniform; 96] = std::array::from_fn(|_| crate::ir::Uniform::new(1.));
        let sum = vars.iter().fold(Kernel::x(), |s, u| s.add(&u.kernel()));
        let field = sum.mul(&sum);
        let even = vars
            .iter()
            .step_by(2)
            .copied()
            .map(KernelInput::from)
            .collect::<BTreeSet<_>>();
        let (key, residual) = field.factor_over(|i| even.contains(&i));
        assert_eq!(residual().producers().len(), 48);
        assert_eq!(key.value, even);
        assert!(key.schedule.is_empty());
    }

    #[test]
    fn selected_bindings_are_independent_of_spatial_support() {
        use crate::ir::{Kernel, Uniform};
        let gain = Uniform::new(2.);
        let count = Uniform::new(4.);
        let field = Kernel::x().mul(&gain.kernel()).add(&count.kernel());
        let term = field.term();
        let dag = term.node().dag();
        let mut varies = dag.side_table(false);
        for n in dag.iter() {
            varies[n] = binding_changes(
                term.at(n),
                &varies,
                |u| u.id == count.decl().id,
                |_| panic!("unexpected buffer"),
            );
        }
        assert_eq!(term.node().variance(), Variance::X);
        assert!(!varies[term.node().kids()[0]]);
        assert!(varies[term.node()]);
    }

    #[test]
    fn labels_distinguish_same_support_and_merge_identical_producers() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let sum = a.push_binary(crate::ir::OpKind::Add, x, y);
        let product = a.push_binary(crate::ir::OpKind::Mul, x, y);
        let distinct = a.push_binary(crate::ir::OpKind::Add, sum, product);
        let shared = a.push_binary(crate::ir::OpKind::Add, sum, sum);
        let key = |id| factor_key(a.at(id), |c| Some([Some(a.id_of(c)), None]));
        assert_eq!(key(distinct), Some([Some(sum), Some(product)]));
        assert_eq!(key(shared), Some([Some(sum), None]));
        assert_eq!(key(distinct).join(Some([Some(x), None])), None);
        let label = Some([Some(sum), None]);
        assert_eq!(DependencyKey::at(Variance::X, [label, None]), label);
        assert_eq!(DependencyKey::at(Variance::COORDS, [label, label]), label);
        assert_eq!(DependencyKey::at(Variance::COORDS, [label, None]), None);
        for id in [distinct, shared] {
            let support = key(id)
                .unwrap()
                .into_iter()
                .flatten()
                .map(|label| a.at(label).variance())
                .fold(Variance::CONST, Variance::union);
            assert_eq!(support, a.at(id).variance());
        }
    }

    #[test]
    fn projecting_twice_keeps_the_intersection_of_the_axes() {
        let axes = [Variance::CONST, Variance::X, Variance::Y, Variance::COORDS];
        for a in axes {
            for b in axes {
                let shape = [37, 43];
                assert_eq!(
                    a.project_coordinates(b.project_coordinates(shape, 1), 1),
                    a.intersection(b).project_coordinates(shape, 1)
                );
            }
        }
        assert_eq!(Variance::Y.project_coordinates([37, 43], 1), [1, 43]);
        assert_eq!(Variance::X.project_coordinates([7, 9], 0), [7, 0]);
    }

    #[test]
    fn verify_from_var() {
        assert_eq!(Variance::from_var(0), Variance::X);
        assert_eq!(Variance::from_var(1), Variance::Y);
        // The reduction index slots are variables in the same space, so the
        // hoisting question can be asked of them too — every slot a binder
        // can take, and no other bit.
        let binders = crate::ir::fold::Binder::all()
            .map(|b| Variance::from_var(b.var()))
            .fold(Variance::CONST, Variance::union);
        assert_eq!(binders, Variance::BINDERS);
        assert_eq!(
            Variance::BINDERS.bits().count_ones() as usize,
            crate::ir::fold::Binder::COUNT
        );
        // The retired axes' bits sit between the two, in no scope at all.
        assert!(Variance::COORDS.union(Variance::BINDERS) != Variance::ALL);
        assert_eq!(
            Variance::COORDS
                .union(Variance::from_var(2))
                .union(Variance::from_var(3))
                .union(Variance::BINDERS),
            Variance::ALL
        );
    }

    #[test]
    fn verify_union() {
        assert_eq!(Variance::X.union(Variance::Y).bits(), 0b0011);
        assert_eq!(Variance::CONST.union(Variance::Y), Variance::Y);
        assert_eq!(Variance::X.union(Variance::X), Variance::X);
        assert_eq!(Variance::X.union(Variance::Y), Variance::COORDS);
    }

    #[test]
    fn verify_intersection() {
        assert_eq!(Variance::CONST.intersection(Variance::X), Variance::CONST);
        assert_eq!(Variance::X.intersection(Variance::CONST), Variance::CONST);

        // Two single, different variables share nothing: a function constant
        // along each is constant. A popcount minimum would have answered `X`.
        assert_eq!(Variance::X.intersection(Variance::Y), Variance::CONST);
        assert_eq!(Variance::Y.intersection(Variance::X), Variance::CONST);

        let xy = Variance::X.union(Variance::Y);
        let slot = Variance::from_var(4);
        assert_eq!(xy.intersection(slot), Variance::CONST);
        assert_eq!(xy.intersection(Variance::Y), Variance::Y);
        assert_eq!(xy.union(slot).intersection(slot), slot);
        assert_eq!(Variance::ALL.intersection(xy), xy);
    }

    #[test]
    fn queries() {
        assert!(Variance::CONST.is_const());
        assert!(!Variance::X.is_const());

        assert!(Variance::X.depends_on_x());
        assert!(!Variance::Y.depends_on_x());

        assert!(Variance::Y.is_x_invariant());
        assert!(!Variance::X.is_x_invariant());

        // A uniform is CONST, and CONST is what lands in the per-call
        // prologue: a coordinate or a binder keeps a value out of it.
        assert!(Variance::CONST.is_const());
        assert!(!Variance::X.is_const());
        assert!(!Variance::from_var(4).is_const());
    }

    #[test]
    fn debug_format() {
        assert_eq!(format!("{:?}", Variance::CONST), "Variance(CONST)");
        assert_eq!(format!("{:?}", Variance::X), "Variance{X}");
        assert_eq!(
            format!("{:?}", Variance::X.union(Variance::from_var(4))),
            "Variance{X,i4}"
        );
        assert_eq!(format!("{:?}", Variance::COORDS), "Variance{X,Y}");
        // Binder slots print as the slot they bind.
        assert_eq!(format!("{:?}", Variance::from_var(4)), "Variance{i4}");
        assert_eq!(
            format!("{:?}", Variance::Y.union(Variance::from_var(5))),
            "Variance{Y,i5}"
        );
        // Every variable, the last binder included.
        let all = format!("{:?}", Variance::ALL);
        assert!(all.starts_with("Variance{X,Y,?2,?3,i4,i5,"), "{all}");
        let last = Variance::VARIABLES - 1;
        assert!(all.ends_with(&format!(",i{last}}}")), "{all}");
    }

    /// A reference's variance is its referent's — resolved, not guessed. A
    /// blanket `ALL` would be safe but would stop LICM hoisting anything a
    /// named kernel feeds; a blanket `CONST` would hoist a Y-varying value
    /// out of the row loop and render the wrong picture.
    #[test]
    fn a_reference_varies_as_its_referent_does() {
        use crate::ir::kernel::Kernel;

        // X-only, Y-only, and constant referents: each must come back with
        // exactly the referent's own free coordinates.
        let cases = [
            (Kernel::x().sqrt(), Variance::X),
            (Kernel::y().neg(), Variance::Y),
            (Kernel::constant(4.0), Variance::CONST),
            (
                Kernel::x().add(&Kernel::y()),
                Variance::X.union(Variance::Y),
            ),
        ];
        for (referent, expected) in cases {
            let named = referent.by_ref();
            assert_eq!(named.root().variance(), expected);
        }

        // And it composes: a reference to an X-only kernel plus Y varies in
        // both, exactly as the spliced form would.
        let mixed = Kernel::x().sqrt().by_ref().add(&Kernel::y());
        assert_eq!(mixed.root().variance(), Variance::X.union(Variance::Y));
    }

    /// An `Apply` varies as its referent does *at the warp*: the axes the
    /// referent reads are replaced by what the warp varies with, and an axis
    /// it does not read contributes nothing.
    #[test]
    fn an_apply_varies_with_its_warp_where_the_referent_reads_it() {
        use crate::ir::kernel::Kernel;

        let cases = [
            // Reads X only: the warp's X varies as Y, its Y is never read.
            (Kernel::x().sqrt(), Kernel::y(), Kernel::x(), Variance::Y),
            // Reads Y only.
            (Kernel::y().neg(), Kernel::y(), Kernel::x(), Variance::X),
            // Reads nothing: constant under any warp.
            (
                Kernel::constant(4.0),
                Kernel::x(),
                Kernel::y(),
                Variance::CONST,
            ),
            // Reads X, warped to a constant.
            (
                Kernel::x().sqrt(),
                Kernel::constant(2.0),
                Kernel::x(),
                Variance::CONST,
            ),
            // Both axes, swapped.
            (
                Kernel::x().add(&Kernel::y().mul(&Kernel::y())),
                Kernel::y(),
                Kernel::x(),
                Variance::X.union(Variance::Y),
            ),
        ];
        for (referent, cx, cy, expected) in cases {
            let applied = referent.by_ref().at(&cx, &cy);
            assert_eq!(applied.root().variance(), expected);
        }
    }

    #[test]
    fn verify_variance_table() {
        use crate::ir::arena::ExprArena;
        use crate::ir::kind::OpKind;

        let mut arena = ExprArena::new();
        // Build: sin(u * 0.3) * (X + Y), where `u` is a uniform — the shape
        // the old `sin(Z * 0.3)` becomes, and CONST rather than a coordinate.
        let u = arena.declare_uniform(crate::ir::Uniform::new(0.0).decl());
        let z = arena.push_uniform(u); // u → {}
        let c03 = arena.push_const(0.3); // 0.3 → {}
        let z_mul = arena.push_binary(OpKind::Mul, z, c03); // u*0.3 → {}
        let sin_z = arena.push_unary(OpKind::Sin, z_mul); // sin(u*0.3) → {}
        let x = arena.push_var(0); // X → {X}
        let y = arena.push_var(1); // Y → {Y}
        let x_add_y = arena.push_binary(OpKind::Add, x, y); // X+Y → {X,Y}
        let result = arena.push_binary(OpKind::Mul, sin_z, x_add_y); // → {X,Y}

        let v = table(arena.dag());

        assert_eq!(v[arena.at(z)], Variance::CONST);
        assert_eq!(v[arena.at(c03)], Variance::CONST);
        assert_eq!(v[arena.at(z_mul)], Variance::CONST);
        assert_eq!(v[arena.at(sin_z)], Variance::CONST);
        assert!(v[arena.at(sin_z)].is_x_invariant());
        assert_eq!(v[arena.at(x)], Variance::X);
        assert_eq!(v[arena.at(y)], Variance::Y);
        assert_eq!(v[arena.at(x_add_y)], Variance::X.union(Variance::Y));
        assert_eq!(v[arena.at(result)], Variance::X.union(Variance::Y));
    }

    /// `deps(⊕_{i∈D} body) = deps(body) \ {i}` — REDUCTIONS_AND_FOLDS.md:32.
    /// The binder is the only construct that shrinks the set.
    #[test]
    fn binder_consumes_its_index() {
        use crate::ir::Kernel;

        // Σ_{i<4} (i + X) depends on X, not on the index it binds.
        let k = Kernel::sum_over(4, |i| i.add(&Kernel::x()));
        assert_eq!(k.root().variance(), Variance::X);

        // Σ_{i<4} i depends on nothing at all: the index is bound, and it was
        // the body's only variable. This is the case that used to come back as
        // ALL — the analysis claimed maximal dependency for a closed term.
        let closed = Kernel::sum_over(4, Clone::clone);
        assert!(
            closed.root().variance().is_const(),
            "Σ_i i has no free variables, got {:?}",
            closed.root().variance()
        );
    }

    /// Inside the body, the index IS free — and it is distinct from the
    /// coordinates, so `Y`-invariance and index-invariance are separate facts.
    #[test]
    fn binder_index_is_a_variable_like_any_other() {
        use crate::ir::Kernel;

        // Σ_{i<4} (i · Y): the product depends on both the index and Y.
        let k = Kernel::sum_over(4, |i| i.mul(&Kernel::y()));

        // The body — a fold's one child.
        assert!(
            matches!(*k.root(), crate::ir::expr::ExprData::Fold(_)),
            "expected a Fold at the root"
        );
        let body = k.root().kids()[1];
        let body_v = body.variance();

        assert!(
            body_v.depends_on_binder(),
            "body reads the index: {body_v:?}"
        );
        assert!(body_v.depends_on(4), "slot 4 is the only live binder");
        assert!(body_v.depends_on_y());
        assert!(body_v.is_x_invariant(), "nothing here reads X");
        assert!(
            !body_v.is_const(),
            "a value that changes per fold step cannot lift to frame scope"
        );
        // The result, by contrast, has lost the index.
        assert_eq!(k.root().variance(), Variance::Y);
    }

    /// Nested binders occupy distinct slots, and each consumes exactly its own.
    #[test]
    fn nested_binders_consume_one_index_each() {
        use crate::ir::Kernel;

        // Σ_{i<3} Σ_{j<4} (i + j + X) — both indices bound, X survives.
        let k = Kernel::sum_over(3, |i| {
            let i = i.clone();
            Kernel::sum_over(4, move |j| i.add(j).add(&Kernel::x()))
        });
        assert_eq!(k.root().variance(), Variance::X);
    }

    /// Folds nest past four. Each level takes the lowest free slot, so six
    /// nested sums bind six slots — the fifth and sixth were unrepresentable
    /// when the bitset was a byte — and every one is bound by the time the
    /// root is reached.
    #[test]
    fn six_nested_binders_each_take_a_slot() {
        use crate::ir::Kernel;
        use crate::ir::expr::ExprData;

        // Past four: the depth the byte-wide bitset could not hold.
        const DEPTH: usize = 6;
        let mut k = Kernel::x();
        for _ in 0..DEPTH {
            let inner = k.clone();
            k = Kernel::sum_over(2, move |i| inner.add(i));
        }
        assert_eq!(
            k.root().variance(),
            Variance::X,
            "every binder is bound at the root"
        );

        let mut slots: alloc::vec::Vec<u8> = k
            .dag()
            .iter()
            .filter_map(|n| match *n {
                ExprData::Fold(header) => Some(header.fold().binder().slot()),
                _ => None,
            })
            .collect();
        slots.sort_unstable();
        assert_eq!(slots.len(), DEPTH);

        for n in k.dag().iter() {
            let ExprData::Fold(header) = *n else {
                continue;
            };
            let own = header.fold().binder().var();
            let body = n.kids()[1];
            let reads_own = body
                .descendants()
                .any(|d| matches!(*d, ExprData::Var(v) if v == own));
            assert!(
                reads_own,
                "the fold binding slot {} lost its own index",
                header.fold().binder().slot()
            );
        }
    }

    /// A `Var` names its own bit below the bitset, nothing as a placeholder (an
    /// enclosing fold's index before its slot is chosen), and everything past
    /// the placeholders, which this analysis does not know.
    #[test]
    fn of_var_names_a_coordinate_and_a_binder_and_no_placeholder() {
        assert_eq!(Variance::of_var(0), Variance::X);
        assert_eq!(Variance::of_var(1), Variance::Y);
        assert_eq!(Variance::of_var(2), Variance::from_var(2));
        assert_eq!(Variance::of_var(4), Variance::from_var(4));
        assert_eq!(Variance::of_var(63), Variance::from_var(63));
        assert_eq!(Variance::of_var(128), Variance::ALL);
        assert_eq!(Variance::of_var(255), Variance::ALL);
    }

    /// L4: `var(Reduce) = (var(body) \ b) ∪ var(lo) ∪ var(hi)`. A bound is read
    /// outside the fold's binding, so what it reads is free in the fold, and a
    /// fold over a known empty range is a constant, whatever its body reads.
    #[test]
    fn a_fold_varies_with_its_bounds_and_its_body_less_its_index() {
        use crate::ir::fold::{Binder, Bound, Monoid};
        use crate::ir::kind::OpKind;

        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let own = Binder::from_slot(0).expect("slot 0");
        let index = arena.push_var(own.var());
        let enclosing = arena.push_var(5);
        let body = arena.push_binary(OpKind::Mul, index, x);
        let uniform = {
            let decl = arena.declare_uniform(crate::ir::Uniform::new(3.0).decl());
            arena.push_uniform(decl)
        };
        let by_uniform = arena.push_monoid_fold(
            (Monoid::SUM, own),
            [Bound::Lit(0), Bound::Value(uniform)],
            body,
        );
        let by_index = arena.push_monoid_fold(
            (Monoid::SUM, own),
            [Bound::Lit(0), Bound::Value(enclosing)],
            body,
        );
        let empty =
            arena.push_monoid_fold((Monoid::SUM, own), [Bound::Lit(2), Bound::Lit(2)], body);

        let v = table(arena.dag());
        assert_eq!(v[arena.at(by_uniform)], Variance::X);
        assert_eq!(
            v[arena.at(by_index)],
            Variance::X.union(Variance::from_var(5))
        );
        assert_eq!(v[arena.at(empty)], Variance::CONST);
    }

    /// Whether the rooted walk gives, at every node of `arena`, what the
    /// forward pass does.
    fn rooted_agrees_with_forward(arena: &ExprArena) -> bool {
        let forward = table(arena.dag());
        arena
            .dag()
            .iter()
            .all(|n| variance_from(arena, arena.id_of(n)) == forward[n])
    }

    /// Whether the rooted walk gives, at every node of `dag`, what its forward
    /// table does.
    fn dag_agrees_with_table(dag: &crate::ir::dag::Dag<crate::ir::expr::ExprData>) -> bool {
        let forward = table(dag);
        dag.iter().all(|n| n.variance() == forward[n])
    }

    /// The rooted walk and the forward pass are one transfer function in two
    /// traversal orders, so they agree at every node: a fold with a value bound,
    /// a store, nested binders, and a name.
    #[test]
    fn the_rooted_walk_is_the_forward_pass_at_every_node() {
        use crate::ir::Kernel;
        use crate::ir::fold::{Binder, Bound, Monoid};
        use crate::ir::kind::OpKind;

        let nested = Kernel::sum_over(3, |i| {
            let i = i.clone();
            Kernel::sum_over(4, move |j| i.add(j).add(&Kernel::x()))
        });
        assert!(dag_agrees_with_table(nested.dag()));

        let slot = |s: u8| Binder::from_slot(s).expect("a binder slot");
        let mut folds = ExprArena::new();
        let x = folds.push_var(0);
        let index = folds.push_var(slot(0).var());
        let enclosing = folds.push_var(slot(1).var());
        let body = folds.push_binary(OpKind::Mul, index, x);
        folds.push_monoid_fold(
            (Monoid::SUM, slot(0)),
            [Bound::Lit(0), Bound::Value(enclosing)],
            body,
        );
        folds.push_monoid_fold((Monoid::SUM, slot(0)), [Bound::Lit(2), Bound::Lit(2)], body);
        assert!(rooted_agrees_with_forward(&folds));

        {
            let named = Kernel::x().sqrt().by_ref().add(&Kernel::y());
            assert!(dag_agrees_with_table(named.dag()));
        }
    }
}

#[cfg(test)]
mod lattice_shape_tests {
    use super::{LatticeShape, Variance};

    #[test]
    fn evals_counts_the_iterations_of_the_innermost_binder_depended_on() {
        let frame = LatticeShape::new([1920, 1080]);
        // Per sample, per row, per call — the three scopes the collapse loop
        // already has, as numbers.
        assert_eq!(frame.evals(Variance::X), 1920 * 1080);
        assert_eq!(frame.evals(Variance::X.union(Variance::Y)), 1920 * 1080);
        assert_eq!(frame.evals(Variance::Y), 1080);
        // A uniform is CONST, so it is evaluated once per call — which is the
        // whole reason a per-call scalar stopped being an axis of extent 1.
        assert_eq!(frame.evals(Variance::CONST), 1);

        // No lattice: everything is evaluated exactly once, so weighting a
        // cost by `evals` leaves it unchanged.
        for deps in [Variance::CONST, Variance::X, Variance::COORDS] {
            assert_eq!(LatticeShape::POINT.evals(deps), 1);
        }

        // A reduction binder sits inside the coordinate nest, and this type
        // does not carry its extent: count it as the innermost scope.
        assert_eq!(frame.evals(Variance::from_var(4)), 1920 * 1080);
    }
}
