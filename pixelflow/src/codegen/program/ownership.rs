//! Who a value is computed for: the arm of an `If` that owns it, read off the
//! DAG.
//!
//! An `If` has two cases, and a value computed for exactly one of them is
//! dead weight whenever the other is taken. Which values those are is a fact
//! about the **DAG** — who reads whom — and no order of the schedule changes
//! it. So it is stated here once, as a function of the reads, instead of being
//! recovered from the order the values happen to sit in.
//!
//! The denotation. Sibling `If`s testing the same mask share two **regions**,
//! one per polarity, under their common parent. The `If` reads its mask in its own
//! region and each arm's operand in that arm's region. A value belongs to the
//! **lowest common ancestor** of the regions that read it. Reads in matching
//! sibling arms keep a value guarded. Opposite arms or a use by the mask
//! itself require the value in the enclosing region. A loop reads
//! what it reads at its `Reduce` ([`FoldReads`]), so a value only the loops in
//! one arm read is that arm's, and a batch that skips them skips it too.
//!
//! One reverse pass finds these regions. Skip pointers bound the cost of
//! ancestor queries on deep ladders. Within a region, [demand](super::demand)
//! then guards work shared by distinct siblings if their masks are available.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::codegen::error::CompileError;
use crate::codegen::guards::{Guards, Region};
use crate::codegen::pass::Pass;
use crate::codegen::program::{Def, IfArm, ScheduledOp, ScopedSchedule, ValueId, all_operands};

/// One use of an arm region by an `If`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Arm {
    /// The position of the `If` in the schedule.
    pub(super) at: usize,
    /// The `If`'s mask.
    pub(super) mask: ValueId,
    /// Which arm.
    pub(super) arm: IfArm,
    /// The region the arm's values belong to.
    pub(super) region: Region,
}

/// The backward pass: every scope's [`Ownership`], read off the nest.
///
/// Its own stage, between [`Nest`](super::Nest) and [`Layout`](super::Layout),
/// because ownership is a fact about the DAG that layout uses and neither
/// computes the other.
///
/// # Panics
///
/// If a scope is not closed ([`ScopedSchedule::assert_closed`]): ownership
/// sees a loop's reads only at its `Reduce`, so a read the nest did not name
/// would let an arm own a value a loop outside the arm reads.
pub(crate) struct Own;

impl Pass for Own {
    type Input = ScopedSchedule<()>;
    type Output = ScopedSchedule<Ownership>;

    fn run(self, scoped: ScopedSchedule<()>) -> Result<ScopedSchedule<Ownership>, CompileError> {
        Ok(scoped.analyze(|nest, scope| {
            nest.assert_closed(scope);
            let (schedule, _, ()) = nest.at(scope);
            Ownership::of(schedule, &nest.opened(scope))
        }))
    }
}

impl<A> ScopedSchedule<A> {
    /// The same reads constrain ownership and subsequent scheduling.
    pub(super) fn opened(&self, scope: super::Scope) -> FoldReads {
        let mut reads = FoldReads::new();
        for fold in self.folds.iter().filter(|fold| fold.parent == scope) {
            let values: Vec<ValueId> = fold.reads().collect();
            for output in &fold.extra {
                reads.insert(output.reduce, values.clone());
            }
            reads.insert(fold.reduce, values);
        }
        reads
    }
}

/// What each loop a scope opens reads, keyed by the loop's `Reduce` def: the
/// ids its body names, which the scope's own schedule holds or an enclosing
/// scope does (`ScopeFold::reads`).
///
/// To [`operands`](crate::codegen::program::operands) a `Reduce` def reads its value
/// bounds, the seed and the end its loop reads (none for a literal fold), and
/// never its body: once `scopes::extract_folds` has carved a fold's body into
/// a scope of its own, the def is where the loop opens. But the loop *runs*
/// there, and its body reads this scope: a sibling fold's result from its
/// accumulator slot, a value invariant in the fold from the park this scope
/// leaves it in. Without these edges a guard could skip a fold whose result a
/// sibling fold's body still reads, or a value a fold reads, which the fold
/// then finds unwritten (`pixelflow-core/tests/guard_sibling_fold.rs` pins
/// both).
///
/// They take no walk of a body: a fold's schedule keeps its parent's `ValueId`s,
/// so what it reads from its parent is among the ids it names, and a fold
/// nested in it reads nothing its parent does not name
/// (`ScopedSchedule::assert_closed`, run before this). Every named id is an
/// edge, a leaf the body rebuilds for itself included, which over-approximates
/// (such a leaf is kept out of an arm the fold does not run in); one this scope
/// does not define is not a position here and is ignored.
pub(super) type FoldReads = BTreeMap<ValueId, Vec<ValueId>>;

/// Everything the def `def` reads: its operands of both register classes, and,
/// for a `Reduce` that opens a fold, what the fold reads.
pub(super) fn reads<'a>(folds: &'a FoldReads, def: &'a Def) -> impl Iterator<Item = ValueId> + 'a {
    let fold = folds.get(&def.value).into_iter().flatten().copied();
    all_operands(&def.op).chain(fold)
}

/// Ownership of one scope's schedule.
pub(crate) struct Ownership {
    pub(super) unions: super::demand::Unions,
    /// The region each schedule position belongs to.
    region_of: Vec<Region>,
    /// The regions, nested as the `If`s are.
    regions: usize,
    /// Every arm of every `If`, in schedule order, true arm first.
    arms: Vec<Arm>,
    /// Dense `ValueId` -> schedule index map for this scope, retained so
    /// [`Layout`](super::Layout) can classify intra-block single uses without
    /// rebuilding it.
    positions: Positions,
    /// `Some(reader_pos)` when `schedule[pos]` has exactly one operand read
    /// across the entire nest and that reader is an ordinary lane operation
    /// (not `If`, `Reduce`, `Write`, `Call`, or `FoldReads`).
    sole_reader: Vec<Option<usize>>,
}

/// Per-def reader tally accumulated during [`Ownership::of`]'s reverse walk.
#[derive(Copy, Clone)]
enum Reader {
    None,
    One(usize),
    Many,
}

/// Where a value sits in the scope's schedule, by `ValueId`: dense, because
/// ids are handed out sequentially. Absent for a value this scope does not
/// define (a live-in from an enclosing scope).
pub(super) struct Positions(Vec<Option<usize>>);

impl Positions {
    pub(super) fn of(schedule: &[Def]) -> Self {
        let len = schedule
            .iter()
            .map(|def| def.value.0 as usize + 1)
            .max()
            .unwrap_or(0);
        let mut at = alloc::vec![None; len];
        for (pos, def) in schedule.iter().enumerate() {
            at[def.value.0 as usize] = Some(pos);
        }
        Self(at)
    }

    pub(super) fn get(&self, value: ValueId) -> Option<usize> {
        self.0.get(value.0 as usize).copied().flatten()
    }
}

impl Ownership {
    /// The ownership of `schedule`.
    ///
    /// `folds` is what each loop the scope opens reads from it, which makes
    /// the loop's `Reduce` def a reader of each of those values.
    pub(super) fn of(schedule: &[Def], folds: &FoldReads) -> Self {
        let positions = Positions::of(schedule);
        let mut me = Self {
            unions: Default::default(),
            region_of: alloc::vec![Region::SCOPE; schedule.len()],
            regions: 0,
            arms: Vec::new(),
            positions,
            sole_reader: Vec::new(),
        };
        // The region every reader of each position agrees on so far.
        let mut readers: Vec<Option<Region>> = alloc::vec![None; schedule.len()];
        // Reader multiplicity for target-agnostic `UseKind` classification.
        let mut reader_kind: Vec<Reader> = alloc::vec![Reader::None; schedule.len()];

        let mut guards = Guards::new();
        for (pos, def) in schedule.iter().enumerate().rev() {
            // A value nothing reads is the scope's own: the scope's result, or
            // an effect.
            let here = readers[pos].unwrap_or(Region::SCOPE);
            me.region_of[pos] = here;

            let mut read = |guards: &Guards<ValueId>,
                            value: ValueId,
                            region: Region,
                            local_reader: Option<usize>| {
                let Some(at) = me.positions.get(value) else {
                    return;
                };
                readers[at] = Some(match readers[at] {
                    None => region,
                    Some(known) => guards.enclosing(known, region),
                });
                reader_kind[at] = match (reader_kind[at], local_reader) {
                    (Reader::None, Some(r)) => Reader::One(r),
                    _ => Reader::Many,
                };
            };

            match &def.op {
                ScheduledOp::If(mask, if_true, if_false) => {
                    let [on_true, on_false] = guards.split(here, *mask);
                    // Pushed false arm first: the sweep meets the `If`s
                    // last-to-first and the list is reversed once at the end.
                    me.arms.push(Arm {
                        at: pos,
                        mask: *mask,
                        arm: IfArm::False,
                        region: on_false,
                    });
                    me.arms.push(Arm {
                        at: pos,
                        mask: *mask,
                        arm: IfArm::True,
                        region: on_true,
                    });
                    // Guards and selects read across arm/mask boundaries, so
                    // none of their operands may defer into them.
                    read(&guards, *mask, here, None);
                    read(&guards, *if_true, on_true, None);
                    read(&guards, *if_false, on_false, None);
                }
                ScheduledOp::Reduce { .. } | ScheduledOp::Write { .. } | ScheduledOp::Call(..) => {
                    // Loops (bounds + `FoldReads`), stores, and calls cross
                    // scope/effect boundaries; every operand they read is shared.
                    for value in reads(folds, def) {
                        read(&guards, value, here, None);
                    }
                }
                _ => {
                    for value in reads(folds, def) {
                        read(&guards, value, here, Some(pos));
                    }
                }
            }
        }

        me.regions = guards.len();
        me.arms.reverse();
        me.sole_reader = reader_kind
            .into_iter()
            .map(|r| match r {
                Reader::One(reader) => Some(reader),
                Reader::None | Reader::Many => None,
            })
            .collect();
        me.unions = super::demand::Unions::of(schedule, folds, &me.positions, &me, &guards);
        me
    }

    /// Every arm of every `If`, in schedule order, an `If`'s true arm first.
    pub(super) fn arms(&self) -> &[Arm] {
        &self.arms
    }

    /// The region the value at `pos` belongs to.
    pub(super) fn region_of(&self, pos: usize) -> Region {
        self.region_of[pos]
    }

    /// Number of region queues needed by layout.
    pub(super) fn region_count(&self) -> usize {
        self.regions
    }

    /// The schedule index of `value` in this scope, if defined here.
    pub(super) fn position(&self, value: ValueId) -> Option<usize> {
        self.positions.get(value)
    }

    /// The sole ordinary lane-op consumer of `schedule[pos]`, if any.
    pub(super) fn sole_reader(&self, pos: usize) -> Option<usize> {
        self.sole_reader[pos]
    }
}
