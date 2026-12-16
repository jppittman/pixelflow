//! Instruction selection: a scoped schedule to a machine function over values.
//!
//! The driver is generic over the machine ([`IsaBackend`]) and names no
//! register, opcode or encoding. It binds every scheduled value to the
//! backend's [`IsaBackend::Lane`] and hands lanes back, never looking inside
//! one. What it owns is the shape: the body, each surviving fold as a loop of
//! blocks, and the lattice's store.

use super::build::{Builder, Pending};
use super::traffic::{Trips, scope_ix};
use super::{
    Edges, Entry, Function, Integer, IsaBackend, Label, LaneOp, Pointer, Target, Test, Value,
    ValueName,
};
use crate::error::CompileError;
use crate::pass::Pass;
use crate::program::{
    BinaryOp, CompareOp, Def, Flow, IfArm, Item, Looping, ScheduledOp, Scope, ScopedSchedule,
    ValueId, lane_pattern, legal,
};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::marker::PhantomData;
use pixelflow_ir::fold::{Binder, Bound};

/// The step beside a value bound: `FoldHeader::new` admits no other there.
const UNIT_STRIDE: u64 = 1;

/// Selection: a scoped schedule as one machine function.
pub(super) struct Select<B: IsaBackend>(pub(super) PhantomData<fn() -> B>);

impl<B: IsaBackend> Pass for Select<B> {
    type Input = ScopedSchedule<Flow>;
    type Output = Function<B>;

    /// # Errors
    ///
    /// [`CompileError::BudgetExceeded`] when the backend refuses a constant.
    fn run(self, scoped: ScopedSchedule<Flow>) -> Result<Function<B>, CompileError> {
        let (mut b, entry) = Builder::<B>::new();
        B::enter(&mut b);
        let mut selector = Selector {
            scoped: &scoped,
            b,
            entry,
            frames: Vec::new(),
            binders: Vec::new(),
            loops: Vec::new(),
            batches: 1,
            scheduled: alloc::vec![0; scoped.folds.len() + 1],
        };
        selector.scope(Scope::Body, None)?;
        B::ret(&mut selector.b);
        let mut function = selector.b.finish();
        function.scheduled = selector.scheduled;
        function.batches = selector.batches;
        Ok(function)
    }
}

/// The loop nest as it is entered: one binding frame per open scope, and the
/// binders and loops the code being selected is inside.
struct Selector<'s, B: IsaBackend> {
    scoped: &'s ScopedSchedule<Flow>,
    b: Builder<B>,
    entry: Entry,
    /// Values by name, one frame per open scope, innermost last. Sibling folds
    /// share the `ValueId`s of what they carve out, so each binds in a frame
    /// of its own and a lookup searches outward.
    frames: Vec<Frame<B>>,
    /// Innermost last. A coordinate read projects an index into a lane,
    /// while a store uses the exact index directly.
    binders: Vec<(Binder, Binding<B::Lane>)>,
    /// Each open loop's index in the function's loops, and how many times its
    /// body runs per call, or an estimate's price where a fold's range is not
    /// known.
    loops: Vec<(usize, Trips)>,
    /// Peak independent vectors sharing the register file.
    batches: u32,
    /// Scheduled ops selected, per scope.
    scheduled: Vec<u64>,
}

#[derive(Clone, Copy)]
enum Binding<L> {
    Index(Value<Integer>),
    Sample(L),
}

impl<L> Binding<L> {
    fn index(self) -> Value<Integer> {
        let Self::Index(index) = self else {
            unreachable!("a store must use traversal indices")
        };
        index
    }
}

/// A surviving `Reduce` as selection meets it: one field per field of
/// [`ScheduledOp::Reduce`].
#[derive(Clone, Copy)]
struct Looped {
    looping: Looping,
    lo: Bound<ValueId>,
    hi: Bound<ValueId>,
    body: ValueId,
}

/// Independent vectors computed by one column loop iteration.
struct ColumnGroup {
    binder: Binder,
    index: Value<Integer>,
    stride: u32,
    factor: u32,
}

/// What one scope has defined. An operand knows by position which class it
/// reads (a `Uniform`'s base is an address, everything else is a lane), so a
/// value is looked up in the table of its class and the class check is that
/// lookup.
struct Frame<B: IsaBackend> {
    lanes: BTreeMap<ValueId, B::Lane>,
    pointers: BTreeMap<ValueId, Value<Pointer>>,
}

impl<B: IsaBackend> Frame<B> {
    fn new() -> Self {
        Self {
            lanes: BTreeMap::new(),
            pointers: BTreeMap::new(),
        }
    }
}

impl<B: IsaBackend> Selector<'_, B> {
    /// Select `scope`'s schedule, and return the lane of `root`, the value it
    /// computes: `None` when it computes an effect (a store, a sequence, a
    /// fold over the unit monoid) and not a value. A fold's root may be a
    /// value an enclosing scope computed, which its schedule does not hold.
    fn scope(
        &mut self,
        scope: Scope,
        root: Option<ValueId>,
    ) -> Result<Option<B::Lane>, CompileError> {
        let scoped = self.scoped;
        let (schedule, flow) = match scope {
            Scope::Body => (&scoped.body.schedule, &scoped.body.analysis),
            Scope::Fold(j) => (&scoped.folds[j].schedule, &scoped.folds[j].analysis),
        };
        self.frames.push(Frame::new());
        self.items(scope, schedule, flow, &flow.items)?;
        let result = root.map(|root| self.lookup(root));
        self.frames.pop();
        Ok(result)
    }

    fn items(
        &mut self,
        scope: Scope,
        schedule: &[Def],
        flow: &Flow,
        items: &[Item],
    ) -> Result<(), CompileError> {
        // The blocks being walked, innermost last, each arm with the block
        // that follows it. One explicit stack: arms nest as deep as a program
        // likes, and a call stack does not.
        let mut open = alloc::vec![(items.iter(), None)];
        while let Some((items, _)) = open.last_mut() {
            let Some(&item) = items.next() else {
                let (_, past) = open.pop().expect("a block is open");
                if let Some(past) = past {
                    self.close_arm(past);
                }
                continue;
            };
            match item {
                Item::Def(at) => self.definition(scope, &schedule[at])?,
                Item::Arm(arm) => {
                    let arm = &flow.arms[arm];
                    let cond = self.lookup(arm.mask);
                    let past = self.open_arm(scope, cond, arm.arm);
                    open.push((arm.items.iter(), Some(past)));
                }
            }
        }
        Ok(())
    }

    fn columns(
        &mut self,
        j: usize,
        body: ValueId,
        group: ColumnGroup,
    ) -> Result<Vec<B::Lane>, CompileError> {
        let scope = Scope::Fold(j);
        let fold = &self.scoped.folds[j];
        let flow = &fold.analysis;
        let ColumnGroup {
            binder,
            index,
            stride,
            factor,
        } = group;
        let mut batches: Vec<_> = (0..factor)
            .map(|i| {
                let column = if i == 0 {
                    index
                } else {
                    B::advance(&mut self.b, index, i * stride)
                };
                (column, Frame::new())
            })
            .collect();
        self.batches = self.batches.max(factor);
        // Traverse the schedule once. Each item has one independent binding
        // frame per vector. A guarded arm stays intact under its own mask.
        for item in &flow.items {
            for (column, frame) in &mut batches {
                self.binders.push((binder, Binding::Index(*column)));
                self.frames.push(core::mem::replace(frame, Frame::new()));
                match *item {
                    Item::Def(at) => self.definition(scope, &fold.schedule[at])?,
                    Item::Arm(_) => {
                        self.items(scope, &fold.schedule, flow, core::slice::from_ref(item))?
                    }
                }
                *frame = self.frames.pop().expect("batch frame");
                self.binders.pop();
            }
        }
        Ok(batches
            .into_iter()
            .map(|(_, frame)| frame.lanes[&body])
            .collect())
    }

    /// Select `def`, a def of `scope`'s schedule, and bind the value it
    /// defines.
    fn definition(&mut self, scope: Scope, def: &Def) -> Result<(), CompileError> {
        let scoped = self.scoped;
        // A sequence and a binder's alias select nothing; a `Reduce`
        // counts once it is known to open a loop; a constant counts only
        // when its instruction is not one the allocator places at each
        // read, where it is counted as a remat.
        if !matches!(
            def.op,
            ScheduledOp::Const(_)
                | ScheduledOp::Seq(..)
                | ScheduledOp::Var(_)
                | ScheduledOp::Reduce { .. }
        ) {
            self.scheduled[scope_ix(scope)] += 1;
        }
        let value = match &def.op {
            ScheduledOp::Seq(..) => return Ok(()),
            // The column loop consumes this value and carries the advanced
            // output pointer on its back edge.
            ScheduledOp::Write { value, .. } => self.lookup(*value),
            &ScheduledOp::Reduce {
                looping,
                lo,
                hi,
                body,
            } => {
                let j = scoped
                    .folds
                    .iter()
                    .position(|f| f.parent == scope && f.reduce == def.value)
                    .unwrap_or_else(|| panic!("{:?} opens no fold in its scope", def.value));
                self.scheduled[scope_ix(scope)] += 1;
                match self.fold(
                    scope,
                    j,
                    Looped {
                        looping,
                        lo,
                        hi,
                        body,
                    },
                )? {
                    Some(result) => result,
                    None => return Ok(()),
                }
            }
            ScheduledOp::Var(binder) => match self.binder(*binder) {
                Binding::Sample(value) => value,
                Binding::Index(index) => B::coordinate(&mut self.b, index),
            },
            ScheduledOp::Const(value) => {
                let lane = self.lane(LaneOp::Const(*value))?;
                if !self.b.ends_rematerializable() {
                    self.scheduled[scope_ix(scope)] += 1;
                }
                lane
            }
            ScheduledOp::Lanes => self.lane(LaneOp::Lanes)?,
            ScheduledOp::Unary(op, a) => {
                let a = self.lookup(*a);
                self.lane(LaneOp::Unary(*op, a))?
            }
            ScheduledOp::Binary(op, a, b) => {
                let (a, b) = (self.lookup(*a), self.lookup(*b));
                self.lane(LaneOp::Binary(*op, a, b))?
            }
            ScheduledOp::Compare(op, a, b) => {
                let (a, b) = (self.lookup(*a), self.lookup(*b));
                self.lane(LaneOp::Compare(*op, a, b))?
            }
            ScheduledOp::ShiftImm(op, a, amount) => {
                let a = self.lookup(*a);
                self.lane(LaneOp::Shift(*op, a, *amount))?
            }
            ScheduledOp::MulAdd(a, b, c) => {
                let (a, b, c) = (self.lookup(*a), self.lookup(*b), self.lookup(*c));
                self.lane(LaneOp::MulAdd(a, b, c))?
            }
            ScheduledOp::If(cond, if_true, if_false) => {
                let (cond, if_true, if_false) = (
                    self.lookup(*cond),
                    self.lookup(*if_true),
                    self.lookup(*if_false),
                );
                self.lane(LaneOp::Blend {
                    cond,
                    if_true,
                    if_false,
                })?
            }
            ScheduledOp::Table(slot) => {
                let directory = B::context(&mut self.b, self.entry.ctx, 2)?;
                let pointer = B::context(&mut self.b, directory, u64::from(*slot))?;
                self.frame().pointers.insert(def.value, pointer);
                return Ok(());
            }
            ScheduledOp::Context(slot) => {
                let ctx = self.entry.ctx;
                let pointer = B::context(&mut self.b, ctx, u64::from(*slot))?;
                self.frame().pointers.insert(def.value, pointer);
                return Ok(());
            }
            ScheduledOp::Uniform(base, element) => {
                let base = self.pointer(*base);
                self.lane(LaneOp::Uniform {
                    base,
                    element: *element,
                })?
            }
            ScheduledOp::Gather(index, base) => {
                let (base, index) = (self.pointer(*base), self.lookup(*index));
                self.lane(LaneOp::Gather { base, index })?
            }
            ScheduledOp::Broadcast(index, base) => {
                let (base, index) = (self.pointer(*base), self.lookup(*index));
                self.lane(LaneOp::Broadcast { base, index })?
            }
        };
        self.bind(def.value, value);
        Ok(())
    }

    /// Start a loop with one block parameter per seed. The back edge
    /// supplies the same types, enforced by the builder.
    fn loop_head<const N: usize>(
        &mut self,
        j: usize,
        trips: Trips,
        seeds: [ValueName; N],
    ) -> (Label, [ValueName; N]) {
        let head = self.b.block(&seeds.map(|seed| seed.class), Scope::Fold(j));
        let label = head.label();
        let params = head.params().try_into().expect("one parameter per seed");
        let parent = self.loops.last().map(|&(index, _)| index);
        let index = self.b.open_loop(label, parent, trips);
        self.loops.push((index, trips));
        B::jump(
            &mut self.b,
            Target {
                label,
                args: seeds.into(),
            },
            label,
        );
        self.b.enter(head);
        (label, params)
    }

    /// Lattice sweeps count exact indices. A kernel reduction still carries
    /// its sample-domain binder and monoidal accumulator, including when
    /// either bound comes from a lane of an enclosing scope.
    fn fold(
        &mut self,
        parent: Scope,
        j: usize,
        looped: Looped,
    ) -> Result<Option<B::Lane>, CompileError> {
        let Looped {
            looping,
            lo,
            hi,
            body,
        } = looped;
        let range = looping.range(lo, hi);
        assert!(
            range.is_none_or(|range| !range.empty),
            "an empty fold is its monoid's identity before it reaches selection"
        );
        let parent_trips = self.loops.last().map_or(Trips::ONCE, |&(_, trips)| trips);
        let trips = Trips::of(range.map(|range| range.trips)).nested_in(parent_trips);
        let exit = self.b.block(&[], parent);
        let edges = |label, args| Edges {
            taken: Target { label, args },
            next: exit.label(),
        };
        let accumulated = match looping {
            Looping::Sweep { binder, stride } => {
                let literal = |bound: Bound<ValueId>| {
                    u32::try_from(bound.lit().expect("literal sweep bound"))
                        .expect("lattice extent fits u32")
                };
                let (start, end) = (literal(lo), literal(hi));
                let stride = u32::try_from(stride).expect("sweep stride");
                assert_eq!(
                    (end - start) % stride,
                    0,
                    "sweep must land exactly on its end"
                );
                let seed = B::index(&mut self.b, start);
                let limit = B::index(&mut self.b, end);
                let column = self.scoped.folds[j]
                    .schedule
                    .iter()
                    .find_map(|def| match def.op {
                        ScheduledOp::Write {
                            row, col, lanes, ..
                        } => {
                            assert_eq!(col, binder);
                            assert_eq!(def.value, body);
                            Some((self.binder(row).index(), lanes))
                        }
                        _ => None,
                    });
                let (head, step, args) = if let Some((row, lanes)) = column {
                    let batches = (end - start) / stride;
                    // The remainder has its own one-trip scope. Keep nested
                    // reductions single so their loops and feedback stay intact.
                    let factor = if batches.is_multiple_of(B::COLUMN_BATCHES)
                        && !self.scoped.folds[j]
                            .schedule
                            .iter()
                            .any(|def| matches!(def.op, ScheduledOp::Reduce { .. }))
                    {
                        B::COLUMN_BATCHES
                    } else {
                        1
                    };
                    let trips =
                        Trips::of(Some(u64::from(batches / factor))).nested_in(parent_trips);
                    let base = B::address(&mut self.b, self.entry.out, self.entry.pitch, row, seed);
                    let (head, [index, cursor]) =
                        self.loop_head(j, trips, [seed.name(), base.name()]);
                    let index = index.typed();
                    let values = self.columns(
                        j,
                        body,
                        ColumnGroup {
                            binder,
                            index,
                            stride,
                            factor,
                        },
                    )?;
                    let cursor = B::store(&mut self.b, cursor.typed(), &values, lanes);
                    let step = B::advance(&mut self.b, index, stride * factor);
                    (head, step, alloc::vec![step.name(), cursor.name()])
                } else {
                    let (head, [index]) = self.loop_head(j, trips, [seed.name()]);
                    let index = index.typed();
                    self.binders.push((binder, Binding::Index(index)));
                    self.scope(Scope::Fold(j), None)?;
                    self.binders.pop();
                    let step = B::advance(&mut self.b, index, stride);
                    (head, step, alloc::vec![step.name()])
                };
                self.loops.pop();
                B::repeat(&mut self.b, step, limit, edges(head, args));
                None
            }
            Looping::Fold(fold) => {
                let seed = self.bound(lo)?;
                // A dynamic -0 lower bound must start at the same +0 as a literal.
                let start = match lo {
                    Bound::Lit(_) => seed,
                    Bound::Value(_) => {
                        let zero = self.constant(0.0)?;
                        self.binary(BinaryOp::Add, seed, zero)?
                    }
                };
                let identity = self.constant(lane_pattern(fold.monoid().identity()))?;
                let (head, [lane, acc]) =
                    self.loop_head(j, trips, [B::lane_name(start), B::lane_name(identity)]);
                let lane = B::param_lane(lane);
                self.binders.push((fold.binder(), Binding::Sample(lane)));
                let value = self
                    .scope(Scope::Fold(j), Some(body))?
                    .expect("reduction body");
                self.binders.pop();
                self.loops.pop();
                let sum = self.binary(legal(fold.combine_op()), B::param_lane(acc), value)?;
                let stride =
                    self.constant(range.map_or(UNIT_STRIDE, |range| range.stride) as f32)?;
                let step = self.binary(BinaryOp::Add, lane, stride)?;
                let end = self.bound(hi)?;
                let done = self.lane(LaneOp::Compare(CompareOp::Ge, step, end))?;
                B::branch(
                    &mut self.b,
                    Test {
                        cond: done,
                        dead: IfArm::True,
                    },
                    edges(head, alloc::vec![B::lane_name(step), B::lane_name(sum)]),
                );
                Some(sum)
            }
        };
        self.b.enter(exit);
        Ok(accumulated)
    }

    /// Open the arm `dead` names: skipped, to the block after it, when no lane
    /// of `cond` selects it. It returns that block, to be entered where the
    /// arm ends.
    fn open_arm(&mut self, scope: Scope, cond: B::Lane, dead: IfArm) -> Pending {
        let (arm, past) = (self.b.block(&[], scope), self.b.block(&[], scope));
        let taken = Target {
            label: past.label(),
            args: Vec::new(),
        };
        let edges = Edges {
            taken,
            next: arm.label(),
        };
        B::branch(&mut self.b, Test { cond, dead }, edges);
        self.b.enter(arm);
        past
    }

    /// End the arm in the open block and enter the block after it.
    fn close_arm(&mut self, past: Pending) {
        let label = past.label();
        let to = Target {
            label,
            args: Vec::new(),
        };
        B::jump(&mut self.b, to, label);
        self.b.enter(past);
    }

    fn lane(&mut self, op: LaneOp<B>) -> Result<B::Lane, CompileError> {
        B::lane(&mut self.b, op)
    }

    fn constant(&mut self, value: f32) -> Result<B::Lane, CompileError> {
        self.lane(LaneOp::Const(value))
    }

    /// The lane of a fold's bound: a literal is a constant, a value is the
    /// lane its scope (or an enclosing one) defined.
    fn bound(&mut self, bound: Bound<ValueId>) -> Result<B::Lane, CompileError> {
        match bound {
            Bound::Lit(n) => self.constant(n as f32),
            Bound::Value(value) => Ok(self.lookup(value)),
        }
    }

    fn binary(&mut self, op: BinaryOp, a: B::Lane, b: B::Lane) -> Result<B::Lane, CompileError> {
        self.lane(LaneOp::Binary(op, a, b))
    }

    fn frame(&mut self) -> &mut Frame<B> {
        self.frames.last_mut().expect("a scope is open")
    }

    fn bind(&mut self, value: ValueId, lane: B::Lane) {
        let bound = self.frame().lanes.insert(value, lane);
        assert!(bound.is_none(), "{value:?} is defined twice in one scope");
    }

    /// The lane `value` lives in: the innermost scope that bound it.
    fn lookup(&self, value: ValueId) -> B::Lane {
        let found = self
            .frames
            .iter()
            .rev()
            .find_map(|frame| frame.lanes.get(&value));
        *found.unwrap_or_else(|| panic!("{value:?} is read as a lane before any scope defines it"))
    }

    /// The address `value` is: the innermost scope that bound it.
    fn pointer(&self, value: ValueId) -> Value<Pointer> {
        let found = self
            .frames
            .iter()
            .rev()
            .find_map(|frame| frame.pointers.get(&value));
        *found.unwrap_or_else(|| {
            panic!("{value:?} is read as an address before any scope defines it")
        })
    }

    /// The lane of `binder`, in the innermost fold that binds it.
    fn binder(&self, binder: Binder) -> Binding<B::Lane> {
        let found = self.binders.iter().rev().find(|(b, _)| *b == binder);
        let (_, lane) = found.unwrap_or_else(|| {
            panic!(
                "binder slot {} is read where no enclosing fold binds it",
                binder.slot()
            )
        });
        *lane
    }
}
