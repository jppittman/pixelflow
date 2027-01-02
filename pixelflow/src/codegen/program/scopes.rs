//! Scoping: a flat schedule to the nest the allocator and the emitter walk.
//!
//! Lowering ([`super::lower`]) produces one flat schedule. Scoping carves each
//! surviving `Reduce` out into a scope of its own and moves every value to the
//! outermost scope that binds what it depends on. [`Nest`] is the one way in;
//! nothing here names a register or a byte.

use alloc::collections::{BTreeSet, BinaryHeap};
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::ir::fold::{Binder, Bound, FoldHeader};
use crate::ir::variance::Variance;

use super::lattice::{SweepOrder, Traversal};
use super::ownership::{FoldReads, Ownership, Positions, reads};
use super::{
    Def, FoldOutput, Looping, Lowered, ScheduledOp, Scope, ScopeFold, ScopeRegion, ScopedSchedule,
    ValueId, all_operands, structural_children,
};
use crate::codegen::error::CompileError;
use crate::codegen::pass::Pass;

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
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Nest;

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
        let (body, pending) = extract_folds(schedule, &mut variance);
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
    // A store reads its axis binders and lane binder for the address, so it
    // sits inside all axis loops; the lane fold closes the lane binder.
    let stored = kernel.union(traversal.variance());
    let columns = traversal.pieces();
    let outer_axes: Vec<_> = traversal
        .outer_axes()
        .iter()
        .map(|axis| {
            (
                Looping::Sweep {
                    binder: axis.binder,
                    stride: 1,
                },
                [0, u64::from(axis.extent)],
            )
        })
        .collect();
    let outer = match traversal.order {
        SweepOrder::Rows => outer_axes.clone(),
        SweepOrder::Columns => {
            let [column] = columns.as_slice() else {
                panic!("column sweep requires uniform batches")
            };
            let mut axes = alloc::vec![(column.col, column.range)];
            axes.extend_from_slice(&outer_axes[1..]);
            axes
        }
    };
    let mut pieces = Vec::new();
    for piece in columns {
        let inner = match traversal.order {
            SweepOrder::Rows => (piece.col, piece.range),
            SweepOrder::Columns => outer_axes[0],
        };
        let (write, in_lane) = push(
            ScheduledOp::Write {
                row: traversal.row(),
                col: traversal.col(),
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
    let walk = pieces
        .into_iter()
        .reduce(|(main, main_variance), (tail, tail_variance)| {
            push(
                ScheduledOp::Seq(main, tail),
                main_variance.union(tail_variance),
            )
        })
        .expect("a traversal has a piece");
    outer
        .into_iter()
        .fold(walk, |(body, variance), (looping, [lo, hi])| {
            push(
                ScheduledOp::Reduce {
                    looping,
                    lo: Bound::Lit(lo),
                    hi: Bound::Lit(hi),
                    body,
                },
                variance.without(bit(looping.binder())),
            )
        });
}

/// The lane binders a scope binds by holding a store: the lane fold is
/// executed by lanes, inlined into the scope its `Write` def sits in, so
/// that scope is where a lane-varying value lives — nothing deeper binds
/// the lane, and nothing shallower may compute a value that varies by it.
fn lane_binders(schedule: &[Def]) -> crate::ir::variance::Variance {
    use crate::ir::variance::Variance;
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
    let Looping::Fold(fold, _) = looping else {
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
    variance: &mut Vec<crate::ir::variance::Variance>,
) -> (Vec<Def>, Vec<PendingFold>) {
    let top = alloc::vec![false; variance.len()];
    extract_folds_bound_by(
        schedule,
        variance,
        crate::ir::variance::Variance::CONST,
        &top,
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
    mut schedule: Vec<Def>,
    variance: &mut Vec<crate::ir::variance::Variance>,
    bound: crate::ir::variance::Variance,
    placeholder: &[bool],
) -> (Vec<Def>, Vec<PendingFold>) {
    use crate::ir::variance::Variance;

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
    let is_hoisted = |v: ValueId, variance: &[Variance]| {
        placeholder.get(v.0 as usize).copied().unwrap_or(false)
            || variance[v.0 as usize].bits() & deeper == 0
    };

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
        if is_hoisted(body_vid, variance) {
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
                if is_hoisted(operand, variance) {
                    placeholder_here[operand.0 as usize] = is_fold(operand);
                    continue;
                }
                stack.push(operand);
            }
        }
        let outer: Vec<ValueId> = schedule
            .iter()
            .filter(|d| mark[d.value.0 as usize] && is_hoisted(d.value, variance))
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

    if candidates.len() >= 2 {
        let mut used_binders = bound.bits();
        for def in &schedule {
            used_binders |= def.variance.bits();
            if let ScheduledOp::Reduce { looping, .. } = def.op {
                used_binders |= looping.binders().bits();
            }
        }
        SiblingFusion {
            schedule: &mut schedule,
            variance,
            placeholder,
            deeper,
            used_binders,
        }
        .run(&mut remaining, &mut candidates);
    }

    let mut pending = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let fold_schedule: Vec<Def> = schedule
            .iter()
            .filter(|d| {
                candidate
                    .mark
                    .get(d.value.0 as usize)
                    .copied()
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        let mut inside = bound.union(candidate.looping.binders());
        for extra in &candidate.extra {
            inside = inside.union(Variance::from_var(extra.fold.acc().var()));
        }
        let (fold_schedule, children) =
            extract_folds_bound_by(fold_schedule, variance, inside, &candidate.placeholder_here);
        // What the parent computes is read, not recomputed: the closure's
        // hoisted values leave the fold's schedule and become its `outer`.
        let (outer, fold_schedule): (Vec<Def>, Vec<Def>) = fold_schedule
            .into_iter()
            .partition(|d| is_hoisted(d.value, variance));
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

#[derive(Copy, Clone)]
struct AccRename {
    old: Binder,
    new: Binder,
}

/// Fuses co-ranging, independent sibling reductions in one parent scope when
/// they live in identical guard regions.
struct SiblingFusion<'a> {
    schedule: &'a mut Vec<Def>,
    variance: &'a mut Vec<Variance>,
    placeholder: &'a [bool],
    deeper: u64,
    used_binders: u64,
}

impl SiblingFusion<'_> {
    fn is_hoisted(&self, v: ValueId) -> bool {
        self.placeholder.get(v.0 as usize).copied().unwrap_or(false)
            || self.variance[v.0 as usize].bits() & self.deeper == 0
    }

    fn alloc_binder(&mut self) -> Option<Binder> {
        let b =
            Binder::all().find(|b| self.used_binders & Variance::from_var(b.var()).bits() == 0)?;
        self.used_binders |= Variance::from_var(b.var()).bits();
        Some(b)
    }

    fn free_binder_count(&self) -> usize {
        Binder::all()
            .filter(|b| self.used_binders & Variance::from_var(b.var()).bits() == 0)
            .count()
    }

    /// Alpha-rename `old_acc` to `new_acc` across `absorbed`'s accumulator-
    /// dependent definitions so it can share one loop body with a sibling that
    /// already binds `old_acc`.
    fn rename_acc(
        &mut self,
        absorbed: &mut CandidateFold,
        rename: AccRename,
        remaining: &mut [Def],
    ) {
        let AccRename {
            old: old_acc,
            new: new_acc,
        } = rename;
        let mut remap = alloc::collections::BTreeMap::new();
        let mut cloned = Vec::new();
        for def in self.schedule.iter() {
            let idx = def.value.0 as usize;
            if !absorbed.mark.get(idx).copied().unwrap_or(false)
                || self.is_hoisted(def.value)
                || !def.variance.depends_on(old_acc.var())
            {
                continue;
            }
            let new_vid = ValueId(self.variance.len() as u64);
            let new_var = def
                .variance
                .without(Variance::from_var(old_acc.var()))
                .union(Variance::from_var(new_acc.var()));
            self.variance.push(new_var);
            remap.insert(def.value, new_vid);
            let new_op = remap_op(&def.op, &remap, rename);
            cloned.push(Def {
                value: new_vid,
                op: new_op,
                variance: new_var,
            });
            absorbed.mark[idx] = false;
        }
        let new_len = self.variance.len();
        absorbed.mark.resize(new_len, false);
        absorbed.placeholder_here.resize(new_len, false);
        for def in &cloned {
            absorbed.mark[def.value.0 as usize] = true;
        }
        self.schedule.extend(cloned);
        if let Some(&new_body) = remap.get(&absorbed.body) {
            absorbed.body = new_body;
        }
        if let Looping::Fold(f, init) = absorbed.looping
            && f.acc() == old_acc
        {
            let new_fold = crate::ir::fold::Fold::strided(f.binder(), new_acc, f.stride());
            absorbed.looping = Looping::Fold(new_fold, init);
            if let Some(rem) = remaining.iter_mut().find(|d| d.value == absorbed.reduce)
                && let ScheduledOp::Reduce { looping, body, .. } = &mut rem.op
            {
                *looping = absorbed.looping;
                *body = absorbed.body;
            }
        }
        for output in &mut absorbed.extra {
            if output.fold.acc() == old_acc {
                output.fold = crate::ir::fold::Fold::strided(
                    output.fold.binder(),
                    new_acc,
                    output.fold.stride(),
                );
                if let Some(&new_body) = remap.get(&output.body) {
                    output.body = new_body;
                }
                if let Some(rem) = remaining.iter_mut().find(|d| d.value == output.reduce)
                    && let ScheduledOp::Reduce { looping, body, .. } = &mut rem.op
                {
                    *looping = Looping::Fold(output.fold, output.init);
                    *body = output.body;
                }
            }
        }
    }

    fn run(&mut self, remaining: &mut Vec<Def>, candidates: &mut Vec<CandidateFold>) {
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
            let mut absorbed = candidates.remove(j);
            let mut target_accs = Vec::with_capacity(1 + candidates[i].extra.len());
            if let Looping::Fold(f, _) = candidates[i].looping {
                target_accs.push(f.acc());
            }
            target_accs.extend(candidates[i].extra.iter().map(|o| o.fold.acc()));
            let mut absorbed_accs = Vec::with_capacity(1 + absorbed.extra.len());
            if let Looping::Fold(f, _) = absorbed.looping {
                absorbed_accs.push(f.acc());
            }
            absorbed_accs.extend(absorbed.extra.iter().map(|o| o.fold.acc()));
            for old_acc in absorbed_accs {
                if target_accs.contains(&old_acc) {
                    let new_acc = self
                        .alloc_binder()
                        .expect("is_legal_pair checked free binders");
                    self.rename_acc(
                        &mut absorbed,
                        AccRename {
                            old: old_acc,
                            new: new_acc,
                        },
                        remaining,
                    );
                }
            }
            let new_len = self.variance.len();
            for c in candidates.iter_mut() {
                c.mark.resize(new_len, false);
                c.placeholder_here.resize(new_len, false);
            }
            let Looping::Fold(absorbed_fold, absorbed_init) = absorbed.looping else {
                unreachable!("only Looping::Fold candidates fuse");
            };
            let target = &mut candidates[i];
            target.extra.push(FoldOutput {
                reduce: absorbed.reduce,
                init: absorbed_init,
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
                .filter(|d| {
                    target
                        .mark
                        .get(d.value.0 as usize)
                        .copied()
                        .unwrap_or(false)
                        && self.is_hoisted(d.value)
                })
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
        for i in 0..candidates.len() {
            if candidates[i].key.is_none() {
                continue;
            }
            for j in (i + 1)..candidates.len() {
                if self.is_legal_pair(state, &candidates[i], &candidates[j]) {
                    return Some((i, j));
                }
            }
        }
        None
    }

    /// Fusion legality: identical loop domain, identical guard region and
    /// demand union, enough free binders for any colliding accumulators, and
    /// mutual independence in the parent schedule DAG.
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
        let mut accs_a = Vec::with_capacity(1 + a.extra.len());
        if let Looping::Fold(f, _) = a.looping {
            accs_a.push(f.acc());
        }
        accs_a.extend(a.extra.iter().map(|o| o.fold.acc()));
        let mut accs_b = Vec::with_capacity(1 + b.extra.len());
        if let Looping::Fold(f, _) = b.looping {
            accs_b.push(f.acc());
        }
        accs_b.extend(b.extra.iter().map(|o| o.fold.acc()));
        let collisions = accs_b.iter().filter(|x| accs_a.contains(x)).count();
        if collisions > self.free_binder_count() {
            return false;
        }
        state.are_independent(a, b)
    }
}

fn remap_op(
    op: &ScheduledOp,
    remap: &alloc::collections::BTreeMap<ValueId, ValueId>,
    rename: AccRename,
) -> ScheduledOp {
    let AccRename {
        old: old_acc,
        new: new_acc,
    } = rename;
    let r = |v: ValueId| remap.get(&v).copied().unwrap_or(v);
    let rb = |b: Bound<ValueId>| b.map(r);
    match *op {
        ScheduledOp::Var(b) if b == old_acc => ScheduledOp::Var(new_acc),
        ScheduledOp::Var(b) => ScheduledOp::Var(b),
        ScheduledOp::Lanes
        | ScheduledOp::Argument(_)
        | ScheduledOp::Const(_)
        | ScheduledOp::Table(_)
        | ScheduledOp::Context(_) => op.clone(),
        ScheduledOp::Uniform(base, idx) => ScheduledOp::Uniform(r(base), idx),
        ScheduledOp::Unary(u, a) => ScheduledOp::Unary(u, r(a)),
        ScheduledOp::UnaryTranscendental(u, a) => ScheduledOp::UnaryTranscendental(u, r(a)),
        ScheduledOp::Popcount(a) => ScheduledOp::Popcount(r(a)),
        ScheduledOp::NibbleColumns(j, a) => ScheduledOp::NibbleColumns(j, r(a)),
        ScheduledOp::ShiftImm(d, a, c) => ScheduledOp::ShiftImm(d, r(a), c),
        ScheduledOp::Binary(b, x, y) => ScheduledOp::Binary(b, r(x), r(y)),
        ScheduledOp::BinaryTranscendental(b, x, y) => {
            ScheduledOp::BinaryTranscendental(b, r(x), r(y))
        }
        ScheduledOp::Compare(c, x, y) => ScheduledOp::Compare(c, r(x), r(y)),
        ScheduledOp::MulAdd(a, b, c) => ScheduledOp::MulAdd(r(a), r(b), r(c)),
        ScheduledOp::NegMulAdd(a, b, c) => ScheduledOp::NegMulAdd(r(a), r(b), r(c)),
        ScheduledOp::If(m, t, f) => ScheduledOp::If(r(m), r(t), r(f)),
        ScheduledOp::Gather(idx, base) => ScheduledOp::Gather(r(idx), r(base)),
        ScheduledOp::Gather2D(x, y, base) => ScheduledOp::Gather2D(r(x), r(y), r(base)),
        ScheduledOp::Broadcast(idx, base) => ScheduledOp::Broadcast(r(idx), r(base)),
        ScheduledOp::LoadContiguous(start, base) => {
            let start = match start {
                super::LoadStart::Sweep(s) => super::LoadStart::Sweep(s),
                super::LoadStart::Sample(v) => super::LoadStart::Sample(r(v)),
            };
            ScheduledOp::LoadContiguous(start, r(base))
        }
        ScheduledOp::TableRow(idx, base) => ScheduledOp::TableRow(r(idx), r(base)),
        ScheduledOp::Shuffle(a, b) => ScheduledOp::Shuffle(r(a), r(b)),
        ScheduledOp::SaturatingAdd(a, b) => ScheduledOp::SaturatingAdd(r(a), r(b)),
        ScheduledOp::MatrixRows(l, a, b) => ScheduledOp::MatrixRows(l, r(a), r(b)),
        ScheduledOp::MatrixProduct(a, b) => ScheduledOp::MatrixProduct(r(a), r(b)),
        ScheduledOp::Dot(s, a, b, c) => ScheduledOp::Dot(s, r(a), r(b), r(c)),
        ScheduledOp::LanewiseMatrixProduct(a, b, c) => {
            ScheduledOp::LanewiseMatrixProduct(r(a), r(b), r(c))
        }
        ScheduledOp::NibbleProduct(j, a, b, c) => ScheduledOp::NibbleProduct(j, r(a), r(b), r(c)),
        ScheduledOp::Call(c, a, b) => ScheduledOp::Call(c, r(a), r(b)),
        ScheduledOp::Write {
            row,
            col,
            lane,
            lanes,
            value,
        } => ScheduledOp::Write {
            row,
            col,
            lane,
            lanes,
            value: r(value),
        },
        ScheduledOp::Seq(a, b) => ScheduledOp::Seq(r(a), r(b)),
        ScheduledOp::Reduce {
            looping,
            lo,
            hi,
            body,
        } => {
            let looping = match looping {
                Looping::Fold(f, init) => Looping::Fold(f, r(init)),
                other => other,
            };
            ScheduledOp::Reduce {
                looping,
                lo: rb(lo),
                hi: rb(hi),
                body: r(body),
            }
        }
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
        let Looping::Fold(anchor_fold, anchor_init) = c.looping else {
            unreachable!("only Looping::Fold candidates have extra outputs");
        };
        let mut member_positions: Vec<(usize, FoldOutput)> = Vec::with_capacity(c.output_count());
        member_positions.push((
            positions.get(c.reduce).expect("fused reduce in parent"),
            FoldOutput {
                reduce: c.reduce,
                init: anchor_init,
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
        c.looping = Looping::Fold(anchor.fold, anchor.init);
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
    use crate::codegen::program::{BinaryOp, CompareOp, Own};
    use crate::ir::Lit;
    use crate::ir::fold::Fold;

    fn def(id: u64, op: ScheduledOp, variance: Variance) -> Def {
        Def {
            value: ValueId(id),
            op,
            variance,
        }
    }

    fn run_extract(schedule: Vec<Def>) -> ScopedSchedule<()> {
        let mut variance = alloc::vec![Variance::ALL; schedule.len()];
        for d in &schedule {
            variance[d.value.0 as usize] = d.variance;
        }
        let (body, pending) = extract_folds(schedule, &mut variance);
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
        let acc0 = Binder::from_slot(1).unwrap();
        let acc1 = Binder::from_slot(2).unwrap();
        let bv = Variance::from_var(b.var());
        let sum0 = Looping::Fold(Fold::new(b, acc0), ValueId(0));
        let sum1 = Looping::Fold(Fold::new(b, acc1), ValueId(0));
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
                    looping: sum0,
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
                    looping: sum1,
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
                init: ValueId(0),
                body: ValueId(6),
                fold: Fold::new(b, acc1),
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
        let acc0 = Binder::from_slot(1).unwrap();
        let acc1 = Binder::from_slot(2).unwrap();
        let bv = Variance::from_var(b.var());
        let sum = Looping::Fold(Fold::new(b, acc0), ValueId(0));
        let max = Looping::Fold(Fold::new(b, acc1), ValueId(0));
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
                init: ValueId(0),
                body: ValueId(4),
                fold: Fold::new(b, acc1),
            }]
        );
    }

    #[test]
    fn dependent_siblings_do_not_fuse() {
        let b = Binder::from_slot(0).unwrap();
        let acc0 = Binder::from_slot(1).unwrap();
        let acc1 = Binder::from_slot(2).unwrap();
        let bv = Variance::from_var(b.var());
        let sum0 = Looping::Fold(Fold::new(b, acc0), ValueId(0));
        let sum1 = Looping::Fold(Fold::new(b, acc1), ValueId(0));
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
                    looping: sum0,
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
                    looping: sum1,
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
        let acc0 = Binder::from_slot(1).unwrap();
        let acc1 = Binder::from_slot(2).unwrap();
        let bv = Variance::from_var(b.var());
        let sum0 = Looping::Fold(Fold::new(b, acc0), ValueId(0));
        let sum1 = Looping::Fold(Fold::new(b, acc1), ValueId(0));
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
                    looping: sum0,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(5),
                    body: ValueId(2),
                },
                Variance::CONST,
            ),
            def(
                4,
                ScheduledOp::Reduce {
                    looping: sum1,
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
        let acc0 = Binder::from_slot(1).unwrap();
        let acc1 = Binder::from_slot(2).unwrap();
        let bv = Variance::from_var(b.var());
        let sum0 = Looping::Fold(Fold::new(b, acc0), ValueId(1));
        let sum1 = Looping::Fold(Fold::new(b, acc1), ValueId(1));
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
                    looping: sum0,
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
                    looping: sum1,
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
        let acc0 = Binder::from_slot(1).unwrap();
        let acc1 = Binder::from_slot(2).unwrap();
        let bv = Variance::from_var(b.var());
        let sum0 = Looping::Fold(Fold::new(b, acc0), ValueId(1));
        let sum1 = Looping::Fold(Fold::new(b, acc1), ValueId(1));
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
                    looping: sum0,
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
                    looping: sum1,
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
    fn six_coranging_siblings_fuse_into_single_loop() {
        let b = Binder::from_slot(0).unwrap();
        let bv = Variance::from_var(b.var());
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
        for k in 0..6u8 {
            let acc = Binder::from_slot(1 + k).unwrap();
            let sum = Looping::Fold(Fold::new(b, acc), ValueId(0));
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

        let scoped = run_extract(schedule);
        assert_eq!(
            scoped.folds.len(),
            1,
            "all 6 legal siblings fuse into 1 loop"
        );
        assert_eq!(scoped.folds[0].reduces().count(), 6);
    }

    #[test]
    fn fusion_reorders_intervening_outer_def_before_anchor() {
        let b = Binder::from_slot(0).unwrap();
        let acc0 = Binder::from_slot(1).unwrap();
        let acc1 = Binder::from_slot(2).unwrap();
        let bv = Variance::from_var(b.var());
        let sum0 = Looping::Fold(Fold::new(b, acc0), ValueId(0));
        let sum1 = Looping::Fold(Fold::new(b, acc1), ValueId(0));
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
                    looping: sum0,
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
                    looping: sum1,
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
    #[should_panic(expected = "precedes anchor")]
    fn assert_closed_rejects_extra_before_anchor() {
        let b = Binder::from_slot(0).unwrap();
        let acc = Binder::from_slot(1).unwrap();
        let sum = Fold::new(b, acc);
        let looping = Looping::Fold(sum, ValueId(10));

        let scoped = ScopedSchedule {
            product: None,
            body: ScopeRegion {
                schedule: vec![
                    def(10, ScheduledOp::Const(Lit::Real(0.0)), Variance::CONST),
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
                    init: ValueId(10),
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

    #[test]
    fn disjoint_body_siblings_fuse_into_single_loop() {
        let b = Binder::from_slot(0).unwrap();
        let acc0 = Binder::from_slot(1).unwrap();
        let acc1 = Binder::from_slot(2).unwrap();
        let bv = Variance::from_var(b.var());
        let sum0 = Looping::Fold(Fold::new(b, acc0), ValueId(1));
        let sum1 = Looping::Fold(Fold::new(b, acc1), ValueId(1));
        // Two co-ranging reductions whose bodies share zero computed
        // binder-dependent definitions (only the loop binder `Var(b)`).
        let schedule = alloc::vec![
            def(0, ScheduledOp::Var(b), bv),
            def(1, ScheduledOp::Argument(0), Variance::CONST),
            def(2, ScheduledOp::Argument(1), Variance::CONST),
            def(
                3,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(0), ValueId(1)),
                bv,
            ),
            def(
                4,
                ScheduledOp::Reduce {
                    looping: sum0,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(8),
                    body: ValueId(3),
                },
                Variance::CONST,
            ),
            def(
                5,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(0), ValueId(2)),
                bv,
            ),
            def(
                6,
                ScheduledOp::Reduce {
                    looping: sum1,
                    lo: Bound::Lit(0),
                    hi: Bound::Lit(8),
                    body: ValueId(5),
                },
                Variance::CONST,
            ),
            def(
                7,
                ScheduledOp::Binary(BinaryOp::Add, ValueId(4), ValueId(6)),
                Variance::CONST,
            ),
        ];

        let scoped = run_extract(schedule);
        assert_eq!(
            scoped.folds.len(),
            1,
            "independent co-ranging siblings with disjoint bodies must fuse into 1 loop"
        );
        assert_eq!(scoped.folds[0].reduces().count(), 2);
    }
}
