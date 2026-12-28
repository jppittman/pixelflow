//! Scoping: a flat schedule to the nest the allocator and the emitter walk.
//!
//! Lowering ([`super::lower`]) produces one flat schedule. Scoping carves each
//! surviving `Reduce` out into a scope of its own and moves every value to the
//! outermost scope that binds what it depends on. [`Nest`] is the one way in;
//! nothing here names a register or a byte.

use alloc::collections::{BTreeSet, BinaryHeap};
use alloc::vec::Vec;
use core::cmp::Reverse;

use pixelflow_ir::PlatformCostVector;
use pixelflow_ir::fold::{Binder, Bound, FoldHeader};
use pixelflow_ir::variance::Variance;

use super::demand::scheduled_op_cost;
use super::lattice::{SweepOrder, Traversal};
use super::ownership::{FoldReads, Ownership, Positions, reads};
use super::{
    Def, FoldOutput, Looping, Lowered, ScheduledOp, Scope, ScopeFold, ScopeRegion, ScopedSchedule,
    ValueId, all_operands, structural_children,
};
use crate::error::CompileError;
use crate::pass::Pass;

/// Target-supplied register-pressure policy for sibling reduction fusion.
///
/// [`Nest`] checks fusion legality (identical loop domain, dependency
/// independence, and guard equivalence) in this module; scheduling supplies a
/// `FusionBudget` derived from the target so tuning choices do not become
/// semantic invariants of scoping.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FusionBudget {
    /// Maximum number of accumulators carried by one fused reduction loop
    /// (`1` disables sibling fusion; `None` imposes no accumulator cap).
    max_accumulators: Option<usize>,
    /// Maximum total loop-carried values (`accumulators + live_inputs`,
    /// excluding constants) allowed in one fused reduction loop (`None`
    /// imposes no live-value cap).
    max_live_values: Option<usize>,
}

impl FusionBudget {
    /// No register-pressure cap (for virtual-register targets or legality-only
    /// scoping).
    pub(crate) const UNBOUNDED: Self = Self {
        max_accumulators: None,
        max_live_values: None,
    };

    /// Construct a budget with explicit accumulator and live-value limits.
    #[must_use]
    pub(crate) const fn new(
        max_accumulators: Option<usize>,
        max_live_values: Option<usize>,
    ) -> Self {
        Self {
            max_accumulators,
            max_live_values,
        }
    }

    /// Whether this budget permits fusing at least two sibling reductions.
    const fn allows_fusion(self) -> bool {
        match self.max_accumulators {
            Some(max) => max >= 2,
            None => true,
        }
    }

    /// Whether a fused loop carrying `accumulators` outputs and `live_inputs`
    /// non-constant loop-invariant inputs fits within this budget.
    const fn allows(self, accumulators: usize, live_inputs: usize) -> bool {
        if let Some(max_acc) = self.max_accumulators
            && accumulators > max_acc
        {
            return false;
        }
        if let Some(max_live) = self.max_live_values
            && accumulators + live_inputs > max_live
        {
            return false;
        }
        true
    }
}

impl Default for FusionBudget {
    fn default() -> Self {
        Self::UNBOUNDED
    }
}

/// Split a flat schedule into its nest, placing every value in the outermost
/// scope that binds all the binders it depends on.
///
/// [`extract_folds`] carves each surviving `Reduce`'s closure out into a scope
/// of its own, one level per fold, and in the same walk sorts the closure in
/// two: a value whose variance names no binder deeper than the fold's parent
/// is invariant in the fold, so the parent computes it once and the fold
/// *reads* it — the fold's `outer`, its free variables — while the fold's
/// schedule holds only what the fold defines. That is loop-invariant code
/// motion out of every fold at once — the lattice's rows and columns
/// included, so a per-call value is computed per call and a per-row one per
/// row (docs/archive/plans/2026-09-16-collapse-is-a-fold.md §2.2) — asked as one
/// question of the variance rather than as a tier per loop.
///
/// The factorization is the first thing `Nest` does: the lattice's row, column
/// and lane loops are written around the kernel's value
/// ([`write_traversal`]), so the carving below sees them as it sees any fold.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Nest {
    fusion: FusionBudget,
    costs: PlatformCostVector,
}

impl Default for Nest {
    fn default() -> Self {
        Self::new(FusionBudget::UNBOUNDED)
    }
}

impl Nest {
    /// Construct a scoping pass with the target-supplied sibling fusion budget.
    #[must_use]
    pub(crate) const fn new(fusion: FusionBudget) -> Self {
        Self {
            fusion,
            costs: PlatformCostVector::NEUTRAL,
        }
    }

    /// Supply the target's [`PlatformCostVector`] used to price fused vs.
    /// unfused sibling reductions.
    #[must_use]
    pub(crate) const fn with_costs(mut self, costs: PlatformCostVector) -> Self {
        self.costs = costs;
        self
    }
}

impl Pass for Nest {
    type Input = Lowered;
    type Output = ScopedSchedule<()>;

    fn run(self, lowered: Lowered) -> Result<ScopedSchedule<()>, CompileError> {
        let Lowered {
            mut schedule,
            value,
            traversal,
        } = lowered;
        write_traversal(&mut schedule, &traversal, value);
        // The carving asks for an operand's variance by `ValueId` at every
        // level of the nest, so one table, from the full schedule before it
        // is split. Lowering numbers its defs `0..len`, so every slot is
        // written; an id past `len` panics here rather than read another's.
        let mut variance = alloc::vec![Variance::ALL; schedule.len()];
        for def in &schedule {
            variance[def.value.0 as usize] = def.variance;
        }
        let (body, pending) = extract_folds(schedule, &variance, self);
        let mut scoped = ScopedSchedule {
            product: None,
            body: ScopeRegion {
                schedule: body,
                analysis: (),
            },
            folds: Vec::new(),
        };
        attach_folds(&mut scoped, pending);
        Ok(scoped)
    }
}

impl<A> ScopedSchedule<A> {
    /// The closure of one scope, which [`Own`](super::Own) asserts of each
    /// scope before it reads off the scope's ownership: every value a def of
    /// the scope reads is a def of it or in its `outer`. Ownership sees a
    /// loop's reads at its `Reduce`, one level down
    /// ([`super::ownership::FoldReads`]), so a read it did not see would let an
    /// arm own a value a loop outside the arm reads.
    ///
    /// What carving makes true by construction (a fold's `outer` is the
    /// hoisted boundary of its closure; its `Reduce` is a def of its parent) is
    /// not asserted again. This is the part that rests on the variance
    /// contract, a def's variance including its operands', which the carving
    /// trusts to decide where an operand goes.
    ///
    /// Linear: this scope's defs and its `outer` are indexed densely by
    /// `ValueId` once.
    pub(super) fn assert_closed(&self, scope: Scope) {
        let (schedule, outer, _) = self.at(scope);
        let defined = Positions::of(schedule);
        // Ids are dense (handed out sequentially), so membership is one index.
        let capacity = outer.iter().map(|id| id.0 as usize + 1).max().unwrap_or(0);
        let mut from_outside = alloc::vec![false; capacity];
        for id in outer {
            from_outside[id.0 as usize] = true;
        }
        let read_from_outside =
            |id: ValueId| from_outside.get(id.0 as usize).copied().unwrap_or(false);

        for def in schedule {
            for read in all_operands(&def.op) {
                assert!(
                    defined.get(read).is_some() || read_from_outside(read),
                    "{:?} reads {read:?}, which {scope:?} neither defines nor reads from outside",
                    def.value
                );
            }
        }

        for fold in &self.folds {
            if fold.parent != scope {
                continue;
            }
            let anchor = defined
                .get(fold.reduce)
                .unwrap_or_else(|| panic!("anchor {:?} missing from {scope:?}", fold.reduce));
            for output in &fold.extra {
                let pos = defined
                    .get(output.reduce)
                    .unwrap_or_else(|| panic!("fused {:?} missing from {scope:?}", output.reduce));
                assert!(
                    anchor < pos,
                    "fused reduction {:?} at {pos} precedes anchor {:?} at {anchor} in {scope:?}",
                    output.reduce,
                    fold.reduce,
                );
            }
        }
    }
}

/// Place each pixel store under both sweeps. A mixed-width row needs a
/// sequence of two pieces. For a uniform batch width either sweep can
/// enclose the other. Changing that order leaves every reduction inside
/// the expression intact, including its lane order and accumulations.
fn write_traversal(schedule: &mut Vec<Def>, traversal: &Traversal, value: ValueId) {
    let kernel = schedule[value.0 as usize].variance;
    let bit = |binder: Binder| Variance::from_var(binder.var());
    let mut push = |op: ScheduledOp, variance: Variance| {
        let id = ValueId(schedule.len() as u64);
        schedule.push(Def {
            value: id,
            op,
            variance,
        });
        (id, variance)
    };
    // A store reads its three binders for the address, so it sits inside all
    // three loops; the lane fold it is closes the lane binder.
    let stored = kernel.union(traversal.variance());
    let columns = traversal.pieces();
    let row = (
        Looping::Sweep {
            binder: traversal.row,
            stride: 1,
        },
        [0, u64::from(traversal.extent[1])],
    );
    let outer = match traversal.order {
        SweepOrder::Rows => row,
        SweepOrder::Columns => {
            let [column] = columns.as_slice() else {
                panic!("column sweep requires uniform batches")
            };
            (column.col, column.range)
        }
    };
    let mut pieces = Vec::new();
    for piece in columns {
        let inner = match traversal.order {
            SweepOrder::Rows => (piece.col, piece.range),
            SweepOrder::Columns => row,
        };
        let (write, in_lane) = push(
            ScheduledOp::Write {
                row: traversal.row,
                col: traversal.col,
                lane: traversal.lane,
                lanes: piece.lanes,
                value,
            },
            stored.without(bit(traversal.lane)),
        );
        let (looping, [lo, hi]) = inner;
        pieces.push(push(
            ScheduledOp::Reduce {
                looping,
                lo: Bound::Lit(lo),
                hi: Bound::Lit(hi),
                body: write,
            },
            in_lane.without(bit(looping.binder())),
        ));
    }
    let (walk, variance) = pieces
        .into_iter()
        .reduce(|(main, main_variance), (tail, tail_variance)| {
            push(
                ScheduledOp::Seq(main, tail),
                main_variance.union(tail_variance),
            )
        })
        .expect("a traversal has a piece");
    let (looping, [lo, hi]) = outer;
    push(
        ScheduledOp::Reduce {
            looping,
            lo: Bound::Lit(lo),
            hi: Bound::Lit(hi),
            body: walk,
        },
        variance.without(bit(looping.binder())),
    );
}

/// The lane binders a scope binds by holding a store: the lane fold is
/// executed by lanes, inlined into the scope its `Write` def sits in, so
/// that scope is where a lane-varying value lives — nothing deeper binds
/// the lane, and nothing shallower may compute a value that varies by it.
fn lane_binders(schedule: &[Def]) -> pixelflow_ir::variance::Variance {
    use pixelflow_ir::variance::Variance;
    schedule
        .iter()
        .fold(Variance::CONST, |acc, def| match def.op {
            ScheduledOp::Write { lane, .. } => acc.union(Variance::from_var(lane.var())),
            _ => acc,
        })
}

/// A fold `extract_folds` carved out of a flat schedule, still looking for
/// its position: everything the body's closure computed, in topological
/// order, ending at the value(s) the `Reduce`(s) combine each iteration.
struct PendingFold {
    /// The primary `Reduce` def in the parent schedule that opens this loop.
    reduce: ValueId,
    /// Additional co-ranging sibling `Reduce` defs fused into this loop, in
    /// schedule order. Empty for sweeps and unfused reductions.
    extra: Vec<FoldOutput>,
    /// The fold's own per-iteration computation, in topological order,
    /// ending at each body's root unless that root is read from `outer`.
    schedule: Vec<Def>,
    /// What the body reads that its parent computes: the closure's hoisted
    /// boundary, in schedule order.
    outer: Vec<ValueId>,
    /// The folds whose `Reduce` def sits in `schedule`: a fold inside this
    /// one's body. The nest is a tree, and this is the recursion.
    children: Vec<PendingFold>,
}

/// Loop domain key shared by fusible sibling reductions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct FoldKey {
    binder: Binder,
    lo: Bound<ValueId>,
    hi: Bound<ValueId>,
    stride: u64,
}

fn fold_key(looping: Looping, lo: Bound<ValueId>, hi: Bound<ValueId>) -> Option<FoldKey> {
    let Looping::Fold(fold) = looping else {
        return None;
    };
    let stride = FoldHeader::new(fold, lo.map(|_| ()), hi.map(|_| ()))
        .index_domain()
        .stride();
    Some(FoldKey {
        binder: fold.binder(),
        lo,
        hi,
        stride,
    })
}

/// A pre-recursion fold closure in the current scope, before sibling fusion.
struct CandidateFold {
    reduce: ValueId,
    body: ValueId,
    looping: Looping,
    extra: Vec<FoldOutput>,
    key: Option<FoldKey>,
    mark: Vec<bool>,
    placeholder_here: Vec<bool>,
    outer: Vec<ValueId>,
}

impl CandidateFold {
    fn output_count(&self) -> usize {
        1 + self.extra.len()
    }

    fn reduces(&self) -> impl Iterator<Item = ValueId> + '_ {
        core::iter::once(self.reduce).chain(self.extra.iter().map(|output| output.reduce))
    }
}

/// Carve every surviving `Reduce`'s body out of `schedule`.
///
/// A fold inside a fold's body is carved the same way, one level down: the
/// outer fold's closure is a schedule like any other, and the inner fold is
/// a `Reduce` def in it. `variance` is every def's [`Def::variance`] by
/// `ValueId`, built once by [`Nest`]; a fold's
/// schedule keeps its parent's ids, which is what lets one array answer an
/// operand's variance at every level.
fn extract_folds(
    schedule: Vec<Def>,
    variance: &[pixelflow_ir::variance::Variance],
    nest: Nest,
) -> (Vec<Def>, Vec<PendingFold>) {
    let top = alloc::vec![false; variance.len()];
    extract_folds_bound_by(
        schedule,
        variance,
        pixelflow_ir::variance::Variance::CONST,
        &top,
        nest,
    )
}

/// [`extract_folds`] for one scope, `bound` being the binders that scope is
/// *inside*: none at the top, a fold's own binder and its ancestors' for
/// that fold's body.
///
/// `bound` is what decides which values leave. Nothing outside a fold can
/// read its own binder — that is what makes it a binder — so a value whose
/// variance names a binder this scope is *not* inside can only belong to a
/// fold nested deeper, and dropping it here is safe by construction. A value
/// a fold's closure also reached but whose variance names no deeper binder
/// (a shared invariant leaf, or one that varies only with an enclosing
/// binder) is not dropped: it stays here too, and the fold records it as
/// `outer`, to be read from the enclosing scope. Getting this backwards —
/// removing the whole closure — would orphan exactly that shared leaf's
/// other consumer. The closure ends at such a value: what it is built from
/// is the computing scope's business, not the fold's, and is not carried in
/// behind it.
///
/// The one thing that is *not* recomputed inside a fold is another fold
/// that does not depend on its binder: a whole loop per iteration is the
/// glyph's winding sum run once per piece of its distance fold, and once
/// more at the top for the coverage that reads it. Such a `Reduce` stays
/// the enclosing scope's fold, and the fold that reads its result keeps its
/// def as a **placeholder** — in the schedule, so the closure walk
/// resolves, but opening no scope here; it is one of the fold's `outer`, the
/// result the enclosing scope's loop bound.
/// `placeholder` is that verdict from the level above, by `ValueId`, so a
/// level never mistakes one for a fold of its own.
fn extract_folds_bound_by(
    schedule: Vec<Def>,
    variance: &[pixelflow_ir::variance::Variance],
    bound: pixelflow_ir::variance::Variance,
    placeholder: &[bool],
    nest: Nest,
) -> (Vec<Def>, Vec<PendingFold>) {
    use pixelflow_ir::variance::Variance;

    // `ValueId` space, not this schedule's length: a fold's schedule is a
    // subset of its parent's, keeping the parent's ids.
    let n = variance.len();
    let mut position: Vec<Option<usize>> = alloc::vec![None; n];
    for (i, def) in schedule.iter().enumerate() {
        position[def.value.0 as usize] = Some(i);
    }
    // The lane fold is executed by lanes, inlined into the scope holding its
    // store — so that scope binds its binder, and a lane-varying value is
    // computed here, not somewhere deeper.
    let bound = bound.union(lane_binders(&schedule));
    let deeper = Variance::BINDERS.bits() & !bound.bits();
    let hoisted =
        |v: ValueId| placeholder[v.0 as usize] || variance[v.0 as usize].bits() & deeper == 0;

    let mut candidates: Vec<CandidateFold> = Vec::new();
    // A `Reduce` inside another's closure is that one's child, not this
    // scope's own fold. The schedule is topological, so an outer fold's def
    // comes after everything its body reaches; walking it backwards meets
    // the outer fold first, and what its closure claims is skipped here and
    // carved out by the recursion instead.
    let mut claimed = alloc::vec![false; n];

    for def in schedule.iter().rev() {
        let ScheduledOp::Reduce {
            looping,
            lo,
            hi,
            body: body_vid,
        } = def.op
        else {
            continue;
        };
        if claimed[def.value.0 as usize] || placeholder[def.value.0 as usize] {
            continue;
        }
        // The fold's own closure: everything its body needs, reachable by
        // operand from its root. This *includes* any invariant leaf it
        // shares with code outside it (a `Uniform`, a shared sub-expression)
        // — reachability says nothing about whether such a value depends on
        // *this* binder, which is why it is not what decides removal below.
        //
        // It stops *at* such a leaf, though. A value the enclosing scope
        // computes is a placeholder in this fold and in every fold inside
        // it — read from its park, never emitted — so nothing behind it is
        // this fold's to read. Following through would carry its operands
        // in as placeholders no def here reads: roots the computing scope
        // must then park, for nobody. The `Uniform`s' base pointer was that
        // root, stored to the frame once per call for a fold that reads only
        // the uniforms themselves.
        //
        // A nested `Reduce` that depends on a binder bound here is followed
        // *into*: its body is not an operand (`operands` says so —
        // the def's own emission never reads it), but it is this closure's
        // to carry — `structural_children`, which the walk below
        // follows, yields it, and its value bounds, which a deeper fold may
        // compute — so the recursion below can carve it out again
        // one level down. One that does not is a placeholder like any other
        // hoisted value, remembered so the level below does not mistake it
        // for a fold of its own.
        let mut mark = alloc::vec![false; n];
        let mut placeholder_here = alloc::vec![false; n];
        let op_of = |v: ValueId| position[v.0 as usize].map(|p| &schedule[p].op);
        let is_fold = |v: ValueId| matches!(op_of(v), Some(ScheduledOp::Reduce { .. }));
        let mut stack = Vec::new();
        mark[body_vid.0 as usize] = true;
        // The root too: a body that *is* another fold's result reads that
        // result from the enclosing scope, and the whole schedule is the placeholder.
        if hoisted(body_vid) {
            placeholder_here[body_vid.0 as usize] = is_fold(body_vid);
        } else {
            stack.push(body_vid);
        }
        while let Some(v) = stack.pop() {
            let at = position[v.0 as usize].unwrap_or_else(|| {
                panic!(
                    "{v:?} is read by {:?}'s body but is not in its scope",
                    def.value
                )
            });
            let op = &schedule[at].op;
            if matches!(op, ScheduledOp::Reduce { .. }) {
                claimed[v.0 as usize] = true;
            }
            for operand in structural_children(op) {
                if mark[operand.0 as usize] {
                    continue;
                }
                mark[operand.0 as usize] = true;
                if hoisted(operand) {
                    placeholder_here[operand.0 as usize] = is_fold(operand);
                    continue;
                }
                stack.push(operand);
            }
        }
        let outer: Vec<ValueId> = schedule
            .iter()
            .filter(|d| mark[d.value.0 as usize] && hoisted(d.value))
            .map(|d| d.value)
            .collect();
        candidates.push(CandidateFold {
            reduce: def.value,
            body: body_vid,
            looping,
            extra: Vec::new(),
            key: fold_key(looping, lo, hi),
            mark,
            placeholder_here,
            outer,
        });
    }
    // Schedule order, so fold indices are stable whichever way this walked.
    candidates.reverse();

    if candidates.is_empty() {
        return (schedule, Vec::new());
    }

    let mut remaining: Vec<Def> = schedule
        .iter()
        .filter(|def| def.variance.bits() & deeper == 0)
        .cloned()
        .collect();

    if candidates.len() >= 2 && nest.fusion.allows_fusion() {
        SiblingFusion {
            schedule: &schedule,
            hoisted: &hoisted,
            budget: nest.fusion,
            costs: nest.costs,
        }
        .run(&mut remaining, &mut candidates);
    }

    let mut pending = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let fold_schedule: Vec<Def> = schedule
            .iter()
            .filter(|d| candidate.mark[d.value.0 as usize])
            .cloned()
            .collect();
        let inside = bound.union(Variance::from_var(candidate.looping.binder().var()));
        let (fold_schedule, children) = extract_folds_bound_by(
            fold_schedule,
            variance,
            inside,
            &candidate.placeholder_here,
            nest,
        );
        // What the parent computes is read, not recomputed: the closure's
        // hoisted values leave the fold's schedule and become its `outer`.
        let (outer, fold_schedule): (Vec<Def>, Vec<Def>) =
            fold_schedule.into_iter().partition(|d| hoisted(d.value));
        pending.push(PendingFold {
            reduce: candidate.reduce,
            extra: candidate.extra,
            schedule: fold_schedule,
            outer: outer.into_iter().map(|d| d.value).collect(),
            children,
        });
    }

    (remaining, pending)
}

/// Fuses co-ranging, independent sibling reductions in one parent scope when
/// they live in identical guard regions, fit within the target-supplied
/// [`FusionBudget`], and reduce per-trip op cost under [`PlatformCostVector`].
struct SiblingFusion<'a, F> {
    schedule: &'a [Def],
    hoisted: &'a F,
    budget: FusionBudget,
    costs: PlatformCostVector,
}

impl<F: Fn(ValueId) -> bool> SiblingFusion<'_, F> {
    fn run(&self, remaining: &mut Vec<Def>, candidates: &mut Vec<CandidateFold>) {
        loop {
            let folds = build_fold_reads(candidates);
            let own = Ownership::of(remaining, &folds);
            let state = FusionState {
                remaining,
                folds: &folds,
                own: &own,
                positions: Positions::of(remaining),
            };
            let Some((i, j)) = self.find_pair(&state, candidates) else {
                break;
            };
            let absorbed = candidates.remove(j);
            let Looping::Fold(absorbed_fold) = absorbed.looping else {
                unreachable!("only Looping::Fold candidates fuse");
            };
            let target = &mut candidates[i];
            target.extra.push(FoldOutput {
                reduce: absorbed.reduce,
                body: absorbed.body,
                fold: absorbed_fold,
            });
            target.extra.extend(absorbed.extra);
            for (dst, src) in target.mark.iter_mut().zip(absorbed.mark) {
                *dst |= src;
            }
            for (dst, src) in target
                .placeholder_here
                .iter_mut()
                .zip(absorbed.placeholder_here)
            {
                *dst |= src;
            }
            target.outer = self
                .schedule
                .iter()
                .filter(|d| target.mark[d.value.0 as usize] && (self.hoisted)(d.value))
                .map(|d| d.value)
                .collect();
            let updated_folds = build_fold_reads(candidates);
            reorder_grouped(remaining, candidates, &updated_folds);
        }
    }

    fn find_pair(
        &self,
        state: &FusionState<'_>,
        candidates: &[CandidateFold],
    ) -> Option<(usize, usize)> {
        let mut best: Option<((usize, usize), usize)> = None;
        for i in 0..candidates.len() {
            if candidates[i].key.is_none() {
                continue;
            }
            for j in (i + 1)..candidates.len() {
                if !self.is_legal_pair(state, &candidates[i], &candidates[j]) {
                    continue;
                }
                if !self.within_budget(&candidates[i], &candidates[j]) {
                    continue;
                }
                let Some(savings) = self.fusion_savings(&candidates[i], &candidates[j]) else {
                    continue;
                };
                if best.is_none_or(|(_, best_savings)| savings > best_savings) {
                    best = Some(((i, j), savings));
                }
            }
        }
        best.map(|(pair, _)| pair)
    }

    /// Fusion legality: identical loop domain, identical guard region and
    /// demand union, and mutual independence in the parent schedule DAG.
    fn is_legal_pair(&self, state: &FusionState<'_>, a: &CandidateFold, b: &CandidateFold) -> bool {
        let Some(key_a) = a.key else {
            return false;
        };
        if b.key != Some(key_a) {
            return false;
        }
        let pos_a = state
            .own
            .position(a.reduce)
            .expect("candidate fold in parent schedule");
        let pos_b = state
            .own
            .position(b.reduce)
            .expect("candidate fold in parent schedule");
        if state.own.region_of(pos_a) != state.own.region_of(pos_b)
            || state.own.unions.guards.get(&pos_a) != state.own.unions.guards.get(&pos_b)
        {
            return false;
        }
        state.are_independent(a, b)
    }

    /// Target-supplied register-pressure policy: whether fusing `a` and `b`
    /// stays within [`Self::budget`] for accumulators and non-constant live
    /// inputs.
    fn within_budget(&self, a: &CandidateFold, b: &CandidateFold) -> bool {
        let accumulators = a.output_count() + b.output_count();
        let live_inputs = self.combined_live_inputs(a, b);
        self.budget.allows(accumulators, live_inputs)
    }

    fn combined_live_inputs(&self, a: &CandidateFold, b: &CandidateFold) -> usize {
        self.schedule
            .iter()
            .filter(|d| {
                let idx = d.value.0 as usize;
                (a.mark[idx] || b.mark[idx])
                    && (self.hoisted)(d.value)
                    && !matches!(d.op, ScheduledOp::Const(_))
            })
            .count()
    }

    fn body_cost(&self, mark: &[bool]) -> usize {
        self.schedule
            .iter()
            .filter(|d| mark[d.value.0 as usize] && !(self.hoisted)(d.value))
            .fold(0usize, |acc, d| {
                acc.saturating_add(scheduled_op_cost(&d.op, &self.costs))
            })
    }

    fn fused_body_cost(&self, a: &CandidateFold, b: &CandidateFold) -> usize {
        self.schedule
            .iter()
            .filter(|d| {
                let idx = d.value.0 as usize;
                (a.mark[idx] || b.mark[idx]) && !(self.hoisted)(d.value)
            })
            .fold(0usize, |acc, d| {
                acc.saturating_add(scheduled_op_cost(&d.op, &self.costs))
            })
    }

    /// Net per-trip cycle savings from fusing `a` and `b` under [`Self::costs`]:
    /// `Some(unfused - fused)` when `fused < unfused`, `None` otherwise.
    fn fusion_savings(&self, a: &CandidateFold, b: &CandidateFold) -> Option<usize> {
        let unfused = self
            .body_cost(&a.mark)
            .saturating_add(self.body_cost(&b.mark));
        let fused = self.fused_body_cost(a, b);
        (fused < unfused).then(|| unfused - fused)
    }
}

fn build_fold_reads(candidates: &[CandidateFold]) -> FoldReads {
    let mut folds = FoldReads::new();
    for c in candidates {
        for vid in c.reduces() {
            folds.insert(vid, c.outer.clone());
        }
    }
    folds
}

struct FusionState<'a> {
    remaining: &'a [Def],
    folds: &'a FoldReads,
    own: &'a Ownership,
    positions: Positions,
}

impl FusionState<'_> {
    /// Whether no member of `group_a` reaches `group_b` and no member of
    /// `group_b` reaches `group_a` in `remaining`.
    fn are_independent(&self, group_a: &CandidateFold, group_b: &CandidateFold) -> bool {
        !self.reaches(group_a, group_b) && !self.reaches(group_b, group_a)
    }

    /// Whether any value in `sources` reaches any value in `targets` in `remaining`.
    fn reaches(&self, sources: &CandidateFold, targets: &CandidateFold) -> bool {
        let mut is_source = alloc::vec![false; self.remaining.len()];
        for src in sources.reduces() {
            if let Some(pos) = self.positions.get(src) {
                is_source[pos] = true;
            }
        }
        let mut visited = alloc::vec![false; self.remaining.len()];
        let mut stack: Vec<usize> = Vec::new();
        for dst in targets.reduces() {
            if let Some(pos) = self.positions.get(dst)
                && !visited[pos]
            {
                visited[pos] = true;
                stack.push(pos);
            }
        }
        while let Some(pos) = stack.pop() {
            for dep in reads(self.folds, &self.remaining[pos]) {
                let Some(dep_pos) = self.positions.get(dep) else {
                    continue;
                };
                if is_source[dep_pos] {
                    return true;
                }
                if !visited[dep_pos] {
                    visited[dep_pos] = true;
                    stack.push(dep_pos);
                }
            }
        }
        false
    }
}

/// Topologically reorder `remaining` so every fused group's `Reduce` defs sit
/// contiguously after all of the group's ancestors and before all descendants.
fn reorder_grouped(remaining: &mut Vec<Def>, candidates: &mut [CandidateFold], folds: &FoldReads) {
    let m = remaining.len();
    let positions = Positions::of(remaining);
    let mut group: Vec<usize> = (0..m).collect();
    for c in candidates.iter_mut() {
        if c.extra.is_empty() {
            continue;
        }
        let Looping::Fold(anchor_fold) = c.looping else {
            unreachable!("only Looping::Fold candidates have extra outputs");
        };
        let mut member_positions: Vec<(usize, FoldOutput)> = Vec::with_capacity(c.output_count());
        member_positions.push((
            positions.get(c.reduce).expect("fused reduce in parent"),
            FoldOutput {
                reduce: c.reduce,
                body: c.body,
                fold: anchor_fold,
            },
        ));
        for output in c.extra.drain(..) {
            member_positions.push((
                positions
                    .get(output.reduce)
                    .expect("fused reduce in parent"),
                output,
            ));
        }
        member_positions.sort_unstable_by_key(|&(pos, _)| pos);
        let leader = member_positions[0].0;
        for &(pos, _) in &member_positions {
            group[pos] = leader;
        }
        let mut ordered_members = member_positions.into_iter().map(|(_, output)| output);
        let anchor = ordered_members.next().expect("non-empty fused group");
        c.reduce = anchor.reduce;
        c.body = anchor.body;
        c.looping = Looping::Fold(anchor.fold);
        c.extra = ordered_members.collect();
    }

    let mut members: Vec<Vec<usize>> = alloc::vec![Vec::new(); m];
    for (pos, &leader) in group.iter().enumerate() {
        members[leader].push(pos);
    }

    let mut adj: Vec<BTreeSet<usize>> = alloc::vec![BTreeSet::new(); m];
    let mut in_deg: Vec<usize> = alloc::vec![0; m];
    for pos in 0..m {
        let u = group[pos];
        for dep in reads(folds, &remaining[pos]) {
            let Some(dep_pos) = positions.get(dep) else {
                continue;
            };
            let v = group[dep_pos];
            if v != u && adj[v].insert(u) {
                in_deg[u] += 1;
            }
        }
    }

    let mut ready = BinaryHeap::new();
    for g in 0..m {
        if !members[g].is_empty() && in_deg[g] == 0 {
            ready.push(Reverse(g));
        }
    }

    let mut ordered = Vec::with_capacity(m);
    while let Some(Reverse(g)) = ready.pop() {
        for &pos in &members[g] {
            ordered.push(remaining[pos].clone());
        }
        for &next in &adj[g] {
            in_deg[next] -= 1;
            if in_deg[next] == 0 {
                ready.push(Reverse(next));
            }
        }
    }
    assert_eq!(
        ordered.len(),
        m,
        "fusing independent sibling reductions must preserve acyclicity"
    );
    *remaining = ordered;
}

/// Record each [`PendingFold`] of the body as a [`ScopeFold`], and its
/// children inside it.
///
/// A fold names the `Reduce` def(s) it opens at by value, not by position: a
/// schedule permutation moves a `Def` without renaming the `ValueId` it
/// defines.
fn attach_folds(scoped: &mut ScopedSchedule<()>, pending: Vec<PendingFold>) {
    for fold in pending {
        attach_fold(scoped, fold, Scope::Body);
    }
}

/// Record `fold` as a [`ScopeFold`] opening in `parent`, then each of its
/// children inside it — depth first, so a parent's index is always below its
/// children's, which is the order the `LinearScan` allocator (`regalloc::local`) and
/// the frame layout both walk the tree in.
fn attach_fold(scoped: &mut ScopedSchedule<()>, fold: PendingFold, parent: Scope) {
    let PendingFold {
        reduce,
        extra,
        schedule,
        outer,
        children,
    } = fold;
    let index = scoped.folds.len();
    scoped.folds.push(ScopeFold {
        parent,
        reduce,
        extra,
        outer,
        schedule,
        analysis: (),
    });
    for child in children {
        attach_fold(scoped, child, Scope::Fold(index));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{BinaryOp, CompareOp, Own};
    use pixelflow_ir::Lit;
    use pixelflow_ir::fold::{Fold, Monoid};

    fn def(id: u64, op: ScheduledOp, variance: Variance) -> Def {
        Def {
            value: ValueId(id),
            op,
            variance,
        }
    }

    fn run_extract(schedule: Vec<Def>) -> ScopedSchedule<()> {
        run_extract_with_budget(schedule, FusionBudget::UNBOUNDED)
    }

    fn run_extract_with_budget(schedule: Vec<Def>, budget: FusionBudget) -> ScopedSchedule<()> {
        run_extract_with_nest(schedule, Nest::new(budget))
    }

    fn run_extract_with_nest(schedule: Vec<Def>, nest: Nest) -> ScopedSchedule<()> {
        let mut variance = alloc::vec![Variance::ALL; schedule.len()];
        for d in &schedule {
            variance[d.value.0 as usize] = d.variance;
        }
        let (body, pending) = extract_folds(schedule, &variance, nest);
        let mut scoped = ScopedSchedule {
            product: None,
            body: ScopeRegion {
                schedule: body,
                analysis: (),
            },
            folds: Vec::new(),
        };
        attach_folds(&mut scoped, pending);
        // Every carved/fused scope must pass closure and ownership invariants.
        let _ = Own
            .run(ScopedSchedule {
                product: None,
                body: ScopeRegion {
                    schedule: scoped.body.schedule.clone(),
                    analysis: (),
                },
                folds: scoped
                    .folds
                    .iter()
                    .map(|f| ScopeFold {
                        parent: f.parent,
                        reduce: f.reduce,
                        extra: f.extra.clone(),
                        outer: f.outer.clone(),
                        schedule: f.schedule.clone(),
                        analysis: (),
                    })
                    .collect(),
            })
            .expect("ownership succeeds");
        scoped
    }

    #[test]
    fn coranging_independent_sum_siblings_fuse() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let schedule = alloc::vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Const(Lit::Real(3.0)), Variance::CONST),
            def(2, ScheduledOp::Var(b), bv),
            // Shared binder-dependent computation: b * 2.0
            def(
                3,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(2), ValueId(0)),
                bv,
            ),
            // Body 1: (b * 2.0) + 2.0
            def(
                4,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(3), ValueId(0)),
                bv,
            ),
            def(
                5,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(4),
                },
                Variance::CONST,
            ),
            // Body 2: (b * 2.0) + 3.0
            def(
                6,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(3), ValueId(1)),
                bv,
            ),
            def(
                7,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(6),
                },
                Variance::CONST,
            ),
            def(
                8,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(5), ValueId(7)),
                Variance::CONST,
            ),
        ];

        let scoped = run_extract(schedule);
        assert_eq!(scoped.folds.len(), 1, "siblings must fuse into 1 loop");
        assert_eq!(scoped.folds[0].reduce, ValueId(5));
        assert_eq!(
            scoped.folds[0].extra,
            [FoldOutput {
                reduce: ValueId(7),
                body: ValueId(6),
                fold: Fold::new(Monoid::SUM, b),
            }]
        );
        // Shared def ValueId(3) must appear exactly once in the fused body.
        assert_eq!(
            scoped.folds[0]
                .schedule
                .iter()
                .filter(|d| d.value == ValueId(3))
                .count(),
            1
        );
    }

    #[test]
    fn coranging_different_monoid_siblings_fuse() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let max = Looping::Fold(Fold::new(Monoid::MAX, b));
        let schedule = alloc::vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Var(b), bv),
            def(
                2,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(1), ValueId(0)),
                bv,
            ),
            def(
                3,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
            def(
                4,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(2), ValueId(0)),
                bv,
            ),
            def(
                5,
                ScheduledOp::Reduce {
                    looping: max,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(4),
                },
                Variance::CONST,
            ),
            def(
                6,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(3), ValueId(5)),
                Variance::CONST,
            ),
        ];

        let scoped = run_extract(schedule);
        assert_eq!(scoped.folds.len(), 1);
        assert_eq!(scoped.folds[0].reduce, ValueId(3));
        assert_eq!(
            scoped.folds[0].extra,
            [FoldOutput {
                reduce: ValueId(5),
                body: ValueId(4),
                fold: Fold::new(Monoid::MAX, b),
            }]
        );
    }

    #[test]
    fn dependent_siblings_do_not_fuse() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let schedule = alloc::vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Var(b), bv),
            def(
                2,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(1), ValueId(0)),
                bv,
            ),
            def(
                3,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
            // Second sibling reads the first sibling's result (ValueId(3)) as an outer value!
            def(
                4,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(2), ValueId(3)),
                bv,
            ),
            def(
                5,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(4),
                },
                Variance::CONST,
            ),
        ];

        let scoped = run_extract(schedule);
        assert_eq!(scoped.folds.len(), 2, "dependent siblings must not fuse");
    }

    #[test]
    fn mismatched_bound_siblings_do_not_fuse() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let schedule = alloc::vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Var(b), bv),
            def(
                2,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(1), ValueId(0)),
                bv,
            ),
            def(
                3,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
            def(
                4,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(6),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
            def(
                5,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(3), ValueId(4)),
                Variance::CONST,
            ),
        ];

        let scoped = run_extract(schedule);
        assert_eq!(
            scoped.folds.len(),
            2,
            "mismatched-bound siblings must not fuse"
        );
    }

    #[test]
    fn siblings_under_incompatible_if_guards_do_not_fuse() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let schedule = alloc::vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Const(Lit::Real(0.0)), Variance::CONST),
            def(
                2,
                ScheduledOp::Compare(CompareOp::Gt, ValueId(0), ValueId(1)),
                Variance::CONST,
            ),
            def(3, ScheduledOp::Var(b), bv),
            def(
                4,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(3), ValueId(0)),
                bv,
            ),
            def(
                5,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(4),
                },
                Variance::CONST,
            ),
            def(
                6,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(4), ValueId(0)),
                bv,
            ),
            def(
                7,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(6),
                },
                Variance::CONST,
            ),
            // ValueId(5) is in the true arm, ValueId(7) is in the false arm: incompatible!
            def(
                8,
                ScheduledOp::If(ValueId(2), ValueId(5), ValueId(7)),
                Variance::CONST,
            ),
        ];

        let scoped = run_extract(schedule);
        assert_eq!(
            scoped.folds.len(),
            2,
            "siblings in opposite If arms must not fuse"
        );
    }

    #[test]
    fn siblings_under_same_if_guard_fuse() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let schedule = alloc::vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Const(Lit::Real(0.0)), Variance::CONST),
            def(
                2,
                ScheduledOp::Compare(CompareOp::Gt, ValueId(0), ValueId(1)),
                Variance::CONST,
            ),
            def(3, ScheduledOp::Var(b), bv),
            def(
                4,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(3), ValueId(0)),
                bv,
            ),
            def(
                5,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(4),
                },
                Variance::CONST,
            ),
            def(
                6,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(4), ValueId(0)),
                bv,
            ),
            def(
                7,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(6),
                },
                Variance::CONST,
            ),
            // Both ValueId(5) and ValueId(7) are guarded by the exact same true arm of ValueId(2).
            def(
                8,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(5), ValueId(7)),
                Variance::CONST,
            ),
            def(
                9,
                ScheduledOp::If(ValueId(2), ValueId(8), ValueId(1)),
                Variance::CONST,
            ),
        ];

        let scoped = run_extract(schedule);
        assert_eq!(
            scoped.folds.len(),
            1,
            "siblings in the same If arm should fuse"
        );
        assert_eq!(
            scoped.folds[0].reduces().collect::<Vec<_>>(),
            [ValueId(5), ValueId(7)]
        );
    }

    #[test]
    fn same_five_sibling_group_respects_accumulator_budget() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let mut schedule = alloc::vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Var(b), bv),
            def(
                2,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(1), ValueId(0)),
                bv,
            ),
        ];
        let mut next = 3u64;
        let mut reduces = Vec::new();
        for _ in 0..5 {
            let body = ValueId(next);
            schedule.push(def(
                next,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(2), ValueId(0)),
                bv,
            ));
            next += 1;
            let red = ValueId(next);
            schedule.push(def(
                next,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body,
                },
                Variance::CONST,
            ));
            reduces.push(red);
            next += 1;
        }
        let mut acc = reduces[0];
        for &r in &reduces[1..] {
            schedule.push(def(
                next,
                ScheduledOp::Binary(BinaryOp::Add, acc, r),
                Variance::CONST,
            ));
            acc = ValueId(next);
            next += 1;
        }

        // Tight accumulator budget (e.g. 16-register target): 5 splits into 4 + 1.
        let tight = run_extract_with_budget(schedule.clone(), FusionBudget::new(Some(4), Some(10)));
        assert_eq!(tight.folds.len(), 2, "tight budget splits 5 into 4 + 1");
        assert_eq!(tight.folds[0].reduces().count(), 4);
        assert_eq!(tight.folds[1].reduces().count(), 1);

        // Ample accumulator budget (e.g. 32-register target): same legal group fuses all 5.
        let ample = run_extract_with_budget(schedule, FusionBudget::new(Some(8), Some(20)));
        assert_eq!(ample.folds.len(), 1, "ample budget fuses all 5 siblings");
        assert_eq!(ample.folds[0].reduces().count(), 5);
    }

    #[test]
    fn same_four_sibling_group_respects_live_input_budget() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let mut schedule = alloc::vec![def(0, ScheduledOp::Var(b), bv)];
        // 8 non-constant hoisted live inputs read inside the shared loop body.
        let mut next = 1u64;
        let mut live_inputs = Vec::new();
        for slot in 0..8u8 {
            let vid = ValueId(next);
            schedule.push(def(next, ScheduledOp::Argument(slot), Variance::CONST));
            live_inputs.push(vid);
            next += 1;
        }
        let mut shared = ValueId(0);
        for &inp in &live_inputs {
            let out = ValueId(next);
            schedule.push(def(
                next,
                ScheduledOp::Binary(BinaryOp::Add, shared, inp),
                bv,
            ));
            shared = out;
            next += 1;
        }
        let mut reduces = Vec::new();
        for &inp in live_inputs.iter().take(4) {
            let body = ValueId(next);
            schedule.push(def(
                next,
                ScheduledOp::Binary(BinaryOp::Mul, shared, inp),
                bv,
            ));
            next += 1;
            let red = ValueId(next);
            schedule.push(def(
                next,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body,
                },
                Variance::CONST,
            ));
            reduces.push(red);
            next += 1;
        }
        let mut acc = reduces[0];
        for &r in &reduces[1..] {
            schedule.push(def(
                next,
                ScheduledOp::Binary(BinaryOp::Add, acc, r),
                Variance::CONST,
            ));
            acc = ValueId(next);
            next += 1;
        }

        // Tight live-value budget (max_accumulators = 4, max_live_values = 10):
        // 8 live inputs + 2 accumulators = 10 fits, so 4 siblings split into 2 + 2.
        let tight = run_extract_with_budget(schedule.clone(), FusionBudget::new(Some(4), Some(10)));
        assert_eq!(
            tight.folds.len(),
            2,
            "8 live inputs under max_live_values=10 must split 4 siblings into 2 + 2"
        );
        assert_eq!(tight.folds[0].reduces().count(), 2);
        assert_eq!(tight.folds[1].reduces().count(), 2);

        // Ample live-value budget (max_live_values = 15): 8 live inputs + 4 accumulators = 12 fits.
        let ample = run_extract_with_budget(schedule, FusionBudget::new(Some(4), Some(15)));
        assert_eq!(
            ample.folds.len(),
            1,
            "ample live-value budget fuses all 4 siblings"
        );
        assert_eq!(ample.folds[0].reduces().count(), 4);
    }

    #[test]
    fn fusion_reorders_intervening_outer_def_before_anchor() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));
        let schedule = alloc::vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Var(b), bv),
            def(
                2,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(1), ValueId(0)),
                bv,
            ),
            // First sibling: Reduce(b * 2.0)
            def(
                3,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
            // Intervening parent-scope def used as outer input of the second sibling!
            def(
                4,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(0), ValueId(0)),
                Variance::CONST,
            ),
            // Second sibling: Reduce((b * 2.0) + outer(4))
            def(
                5,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(2), ValueId(4)),
                bv,
            ),
            def(
                6,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(5),
                },
                Variance::CONST,
            ),
            def(
                7,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(3), ValueId(6)),
                Variance::CONST,
            ),
        ];

        let scoped = run_extract(schedule);
        assert_eq!(scoped.folds.len(), 1);
        let pos_outer = scoped
            .body
            .schedule
            .iter()
            .position(|d| d.value == ValueId(4))
            .unwrap();
        let pos_anchor = scoped
            .body
            .schedule
            .iter()
            .position(|d| d.value == ValueId(3))
            .unwrap();
        assert!(
            pos_outer < pos_anchor,
            "intervening outer def must be reordered ahead of the fused anchor"
        );
    }

    #[test]
    fn cost_model_selects_higher_savings_pair_under_tight_budget() {
        use pixelflow_ir::OpKind;

        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));

        // Three siblings under max_accumulators = 2:
        // - Fold 0 (Reduce 5) uses both `shared_add` (2) and `shared_div` (3)
        // - Fold 1 (Reduce 6) shares `shared_add` (2) with Fold 0
        // - Fold 2 (Reduce 7) shares `shared_div` (3) with Fold 0
        let schedule = vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Var(b), bv),
            def(
                2,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(1), ValueId(0)),
                bv,
            ),
            def(
                3,
                ScheduledOp::Binary(BinaryOp::Div, ValueId(1), ValueId(0)),
                bv,
            ),
            def(
                4,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(2), ValueId(3)),
                bv,
            ),
            def(
                5,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(4),
                },
                Variance::CONST,
            ),
            def(
                6,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
            def(
                7,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(3),
                },
                Variance::CONST,
            ),
        ];

        let budget = FusionBudget::new(Some(2), None);

        // When Div (11) > Add (4), Fold 0 must fuse with Fold 2 (ValueId(7)).
        let div_expensive = PlatformCostVector::NEUTRAL
            .with_op(OpKind::Add, 4)
            .with_op(OpKind::Div, 11);
        let scoped_div = run_extract_with_nest(
            schedule.clone(),
            Nest::new(budget).with_costs(div_expensive),
        );
        assert_eq!(scoped_div.folds.len(), 2);
        assert!(
            scoped_div
                .folds
                .iter()
                .any(|f| f.reduce == ValueId(5) && f.contains(ValueId(7))),
            "higher Div cost should fuse Reduce(5) with Reduce(7)"
        );

        // When Add (20) > Div (2), Fold 0 must fuse with Fold 1 (ValueId(6)).
        let add_expensive = PlatformCostVector::NEUTRAL
            .with_op(OpKind::Add, 20)
            .with_op(OpKind::Div, 2);
        let scoped_add =
            run_extract_with_nest(schedule, Nest::new(budget).with_costs(add_expensive));
        assert_eq!(scoped_add.folds.len(), 2);
        assert!(
            scoped_add
                .folds
                .iter()
                .any(|f| f.reduce == ValueId(5) && f.contains(ValueId(6))),
            "higher Add cost should fuse Reduce(5) with Reduce(6)"
        );
    }

    #[test]
    fn zero_cost_shared_ops_do_not_fuse() {
        use pixelflow_ir::OpKind;

        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(Monoid::SUM, b));

        let schedule = vec![
            def(0, ScheduledOp::Const(Lit::Real(2.0)), Variance::CONST),
            def(1, ScheduledOp::Var(b), bv),
            def(
                2,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(1), ValueId(0)),
                bv,
            ),
            def(
                3,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
            def(
                4,
                ScheduledOp::Reduce {
                    looping: sum,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
        ];

        let free_add = PlatformCostVector::NEUTRAL.with_op(OpKind::Add, 0);
        let scoped = run_extract_with_nest(
            schedule,
            Nest::new(FusionBudget::UNBOUNDED).with_costs(free_add),
        );
        assert_eq!(
            scoped.folds.len(),
            2,
            "shared op priced at 0 yields no savings and must not fuse"
        );
    }

    #[test]
    #[should_panic(expected = "precedes anchor")]
    fn assert_closed_rejects_extra_before_anchor() {
        let b = Binder::from_slot(0).unwrap();
        let sum = Fold::new(Monoid::SUM, b);
        let looping = Looping::Fold(sum);

        let scoped = ScopedSchedule {
            product: None,
            body: ScopeRegion {
                schedule: vec![
                    def(
                        1,
                        ScheduledOp::Reduce {
                            looping,
                            lo: Bound::Lit(0),
                            hi: Bound::Lit(5),
                            body: ValueId(0),
                        },
                        Variance::CONST,
                    ),
                    def(
                        2,
                        ScheduledOp::Reduce {
                            looping,
                            lo: Bound::Lit(0),
                            hi: Bound::Lit(5),
                            body: ValueId(0),
                        },
                        Variance::CONST,
                    ),
                ],
                analysis: (),
            },
            folds: vec![ScopeFold {
                parent: Scope::Body,
                reduce: ValueId(2),
                extra: vec![FoldOutput {
                    reduce: ValueId(1),
                    body: ValueId(0),
                    fold: sum,
                }],
                outer: Vec::new(),
                schedule: vec![def(0, ScheduledOp::Var(b), Variance::from_var(b.var()))],
                analysis: (),
            }],
        };

        scoped.assert_closed(Scope::Body);
    }
}
