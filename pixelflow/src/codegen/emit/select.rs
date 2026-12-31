//! Native implementation of structured selection. Only this adapter names
//! the allocator's block arguments, labels and loop traffic.
use super::build::{Builder, Pending};
use super::{
    Cell, Edges, Entry, Function, Integer, IsaBackend, Label, LaneOp, Pointer, Prices, Target,
    Test, Trips, Value, ValueName,
};
use crate::codegen::{
    error::CompileError,
    program::{IfArm, Scope, UseKind},
    selection::{Count, LoopHeader, LoopScope, Selection},
};
use crate::ir::kind::OpSet;
use alloc::vec::Vec;

pub(super) struct Native<'m, B: IsaBackend, M> {
    b: Builder<B>,
    entry: Entry,
    induction: Option<B::Lane>,
    loops: Vec<(usize, Trips)>,
    prices: &'m M,
}

pub(super) struct Loop {
    head: Label,
    exit: Pending,
}
impl Loop {
    fn edges(&self, args: Vec<ValueName>) -> Edges {
        Edges {
            taken: Target {
                label: self.head,
                args,
            },
            next: self.exit.label(),
        }
    }
}

impl<'m, B: IsaBackend, M: Prices> Native<'m, B, M> {
    pub(super) fn new(prices: &'m M) -> Self {
        let (mut b, entry) = Builder::new();
        B::enter(&mut b);
        Self {
            b,
            entry,
            induction: None,
            loops: Vec::new(),
            prices,
        }
    }
    /// Start a loop with one block parameter per seed. The back edge
    /// supplies the same types, enforced by the builder.
    fn loop_head<const N: usize>(
        &mut self,
        j: usize,
        parent_scope: Scope,
        count: Count,
        seeds: [ValueName; N],
    ) -> Result<(Loop, [ValueName; N]), CompileError> {
        let mut inputs = Vec::from(seeds);
        let extra = self.induction.take();
        if let Some(seed) = extra {
            inputs.push(B::materialize(&mut self.b, seed)?);
        }
        let (head, mut params) = self.loop_params(j, parent_scope, count, inputs);
        if extra.is_some() {
            self.induction = Some(B::param_lane(params.pop().expect("missing induction lane")));
        }
        Ok((head, params.try_into().expect("one parameter per seed")))
    }
    fn loop_params(
        &mut self,
        j: usize,
        parent_scope: Scope,
        count: Count,
        seeds: Vec<ValueName>,
    ) -> (Loop, Vec<ValueName>) {
        let exit = self.b.block(&[], parent_scope);
        let trips = Trips::of(count, self.prices)
            .nested_in(self.loops.last().map_or(Trips::ONCE, |&(_, t)| t));
        let head = self.b.block(
            &seeds.iter().map(|seed| seed.class).collect::<Vec<_>>(),
            Scope::Fold(j),
        );
        let label = head.label();
        let params = head.params().to_vec();
        let parent = self.loops.last().map(|&(index, _)| index);
        let index = self.b.open_loop(label, parent, trips);
        self.loops.push((index, trips));
        B::jump(&mut self.b, Target { label, args: seeds }, label);
        self.b.enter(head);
        (Loop { head: label, exit }, params)
    }

    fn end_loop(&mut self, head: Loop) {
        self.loops.pop().expect("open loop");
        self.b.enter(head.exit);
    }
}

impl<B: IsaBackend, M: Prices + super::ColumnPrices> Selection for Native<'_, B, M> {
    type Output = Function<B>;
    type Index = Value<Integer>;
    type Pointer = Value<Pointer>;
    type Lane = B::Lane;
    type Arm = Pending;
    type Loop = Loop;
    fn column_batches(&self, batches: u32, definitions: usize, arms: usize) -> u32 {
        B::COLUMN_FACTORS
            .iter()
            .copied()
            .filter(|&width| batches.is_multiple_of(width))
            .min_by_key(|&width| {
                self.prices
                    .column_cost(width, batches / width, super::Column { definitions, arms })
            })
            .expect("the single-vector column store is always legal")
    }
    const NATIVE: OpSet = B::NATIVE;
    fn cost_vector(&self) -> &crate::ir::PlatformCostVector {
        self.prices.costs()
    }
    fn finish(mut self, scheduled: Vec<u64>, batches: u32) -> Self::Output {
        assert!(self.induction.is_none(), "unconsumed loop argument");
        assert!(self.loops.is_empty(), "unclosed loop");
        B::ret(&mut self.b);
        let mut function = self.b.finish();
        function.scheduled = scheduled;
        function.batches = batches;
        function
    }
    fn constant_is_rematerializable(&self) -> bool {
        B::constant_is_rematerializable(&self.b)
    }
    fn index(&mut self, v: u32) -> Self::Index {
        B::index(&mut self.b, v)
    }
    fn advance(&mut self, i: Self::Index, stride: u32) -> Self::Index {
        B::advance(&mut self.b, i, stride)
    }
    fn coordinate(&mut self, i: Self::Index) -> Self::Lane {
        B::coordinate(&mut self.b, i)
    }
    fn call(
        &mut self,
        key: crate::ir::KernelKey,
        x: Self::Lane,
        y: Self::Lane,
    ) -> Result<Self::Lane, CompileError> {
        B::call(
            &mut self.b,
            super::Callee {
                ctx: self.entry.ctx,
                symbol: key.bits(),
            },
            [x, y],
        )
    }
    fn argument(&mut self, axis: u8) -> Self::Lane {
        B::argument(&mut self.b, self.entry.out, axis)
    }
    fn table(&mut self, slot: u16) -> Result<Self::Pointer, CompileError> {
        let directory = B::context(&mut self.b, self.entry.ctx, 2)?;
        B::context(&mut self.b, directory, u64::from(slot))
    }
    fn context(&mut self, slot: u32) -> Result<Self::Pointer, CompileError> {
        B::context(&mut self.b, self.entry.ctx, u64::from(slot))
    }
    fn carry_lane(&mut self, lane: Self::Lane) {
        assert!(
            self.induction.replace(lane).is_none(),
            "duplicate induction lane"
        );
    }
    fn take_lane(&mut self) -> Self::Lane {
        self.induction.take().expect("missing induction lane")
    }
    fn begin_sweep(
        &mut self,
        scope: LoopScope,
        index: Self::Index,
    ) -> Result<(Loop, Self::Index), CompileError> {
        let (head, [i]) = self.loop_head(scope.fold, scope.parent, scope.count, [index.name()])?;
        Ok((head, i.typed()))
    }
    fn output(&mut self, row: Self::Index, col: Self::Index) -> Self::Pointer {
        B::address(&mut self.b, self.entry, Cell { row, col })
    }
    fn begin_columns(
        &mut self,
        scope: LoopScope,
        row: Self::Index,
        index: Self::Index,
    ) -> Result<LoopHeader<Loop, Self::Index, Self::Pointer>, CompileError> {
        let base = self.output(row, index);
        let (head, [i, p]) = self.loop_head(
            scope.fold,
            scope.parent,
            scope.count,
            [index.name(), base.name()],
        )?;
        Ok(LoopHeader {
            head,
            counter: i.typed(),
            state: p.typed(),
        })
    }
    fn store(
        &mut self,
        p: Self::Pointer,
        values: &[Self::Lane],
        lanes: u32,
    ) -> Result<Self::Pointer, CompileError> {
        B::store(&mut self.b, p, values, lanes)
    }
    fn repeat(
        &mut self,
        head: Loop,
        step: Self::Index,
        end: Self::Index,
        cursor: Option<Self::Pointer>,
    ) -> Result<(), CompileError> {
        let mut args = alloc::vec![step.name()];
        if let Some(p) = cursor {
            args.push(p.name());
        }
        if let Some(next) = self.induction.take() {
            args.push(B::materialize(&mut self.b, next)?);
        }
        B::repeat(&mut self.b, step, end, head.edges(args));
        self.end_loop(head);
        Ok(())
    }
    fn begin_counted(
        &mut self,
        scope: LoopScope,
        index: Self::Index,
        identities: &[Self::Lane],
    ) -> Result<LoopHeader<Loop, Self::Index, Vec<Self::Lane>>, CompileError> {
        let mut seeds = Vec::with_capacity(identities.len() + 1);
        seeds.push(index.name());
        for &identity in identities {
            seeds.push(B::materialize(&mut self.b, identity)?);
        }
        let (head, params) = self.loop_params(scope.fold, scope.parent, scope.count, seeds);
        Ok(LoopHeader {
            head,
            counter: params[0].typed(),
            state: params[1..].iter().copied().map(B::param_lane).collect(),
        })
    }
    fn next_counted(
        &mut self,
        head: Loop,
        remaining: core::ops::Range<Self::Index>,
        sums: &[Self::Lane],
    ) -> Result<(), CompileError> {
        let mut args = Vec::with_capacity(sums.len() + 1);
        args.push(remaining.start.name());
        for &sum in sums {
            args.push(B::materialize(&mut self.b, sum)?);
        }
        B::repeat(
            &mut self.b,
            remaining.start,
            remaining.end,
            head.edges(args),
        );
        self.end_loop(head);
        Ok(())
    }
    fn fold_coordinate(&mut self, index: Self::Index) -> Result<Self::Lane, CompileError> {
        let lane = B::coordinate(&mut self.b, index);
        let name = B::materialize(&mut self.b, lane)?;
        self.b.remember_coordinate(name, index);
        Ok(lane)
    }
    fn begin_fold(
        &mut self,
        scope: LoopScope,
        start: Self::Lane,
        identities: &[Self::Lane],
    ) -> Result<LoopHeader<Loop, Self::Lane, Vec<Self::Lane>>, CompileError> {
        let mut seeds = Vec::with_capacity(identities.len() + 1);
        seeds.push(B::materialize(&mut self.b, start)?);
        for &identity in identities {
            seeds.push(B::materialize(&mut self.b, identity)?);
        }
        let (head, params) = self.loop_params(scope.fold, scope.parent, scope.count, seeds);
        Ok(LoopHeader {
            head,
            counter: B::param_lane(params[0]),
            state: params[1..].iter().copied().map(B::param_lane).collect(),
        })
    }
    fn next_fold(
        &mut self,
        head: Loop,
        done: Self::Lane,
        step: Self::Lane,
        sums: &[Self::Lane],
    ) -> Result<(), CompileError> {
        self.next_product(head, done, step, sums)
    }
    fn begin_product(
        &mut self,
        scope: LoopScope,
        start: Self::Lane,
        identity: Self::Lane,
        count: usize,
    ) -> Result<LoopHeader<Loop, Self::Lane, Vec<Self::Lane>>, CompileError> {
        let start = B::materialize(&mut self.b, start)?;
        let id = B::materialize(&mut self.b, identity)?;
        let mut seeds = alloc::vec![id; count + 1];
        seeds[0] = start;
        let (head, params) = self.loop_params(scope.fold, scope.parent, scope.count, seeds);
        Ok(LoopHeader {
            head,
            counter: B::param_lane(params[0]),
            state: params[1..].iter().copied().map(B::param_lane).collect(),
        })
    }
    fn next_product(
        &mut self,
        head: Loop,
        done: Self::Lane,
        step: Self::Lane,
        sums: &[Self::Lane],
    ) -> Result<(), CompileError> {
        let mut args = Vec::with_capacity(sums.len() + 1);
        args.push(B::materialize(&mut self.b, step)?);
        for &sum in sums {
            args.push(B::materialize(&mut self.b, sum)?);
        }
        B::branch(
            &mut self.b,
            Test {
                cond: done,
                dead: IfArm::True,
            },
            head.edges(args),
        )?;
        self.end_loop(head);
        Ok(())
    }
    /// Open the arm `dead` names: skipped, to the block after it, when no lane
    /// of `cond` selects it. It returns that block, to be entered where the
    /// arm ends.
    fn open_arm(
        &mut self,
        scope: Scope,
        cond: B::Lane,
        dead: IfArm,
    ) -> Result<Pending, CompileError> {
        let (arm, past) = (self.b.block(&[], scope), self.b.block(&[], scope));
        let taken = Target {
            label: past.label(),
            args: Vec::new(),
        };
        let edges = Edges {
            taken,
            next: arm.label(),
        };
        B::branch(&mut self.b, Test { cond, dead }, edges)?;
        self.b.enter(arm);
        Ok(past)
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

    fn byte_indices(
        &mut self,
        bytes: crate::codegen::packed::register_map::Mask,
    ) -> Result<B::Lane, CompileError> {
        B::byte_indices(&mut self.b, bytes)
    }
    fn half(
        &mut self,
        op: crate::codegen::program::HalfOp,
        x: B::Lane,
        y: B::Lane,
    ) -> Result<B::Lane, CompileError> {
        B::half(&mut self.b, op, [x, y])
    }
    fn load_sweep(
        &mut self,
        base: Value<Pointer>,
        counter: Value<Integer>,
    ) -> Result<B::Lane, CompileError> {
        Ok(B::load_batch(&mut self.b, base, counter))
    }
    fn lane(&mut self, op: LaneOp<B::Lane>) -> Result<B::Lane, CompileError> {
        B::lane(&mut self.b, op)
    }
    fn lane_with_use(
        &mut self,
        op: LaneOp<B::Lane>,
        use_kind: UseKind,
    ) -> Result<B::Lane, CompileError> {
        B::lane_with_use(&mut self.b, op, use_kind)
    }
}
