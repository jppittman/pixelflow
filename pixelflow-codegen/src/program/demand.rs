//! Refine a common enclosing region with the union of its sibling uses.
//! Only predicates available in that region can participate. A definition
//! used to decide its own demand must remain outside the branch.
use super::ownership::{FoldReads, Ownership, Positions, reads};
use super::{ArmBlock, Def, Guard, IfArm, Item, ScheduledOp, ValueId, all_operands};
use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};
use pixelflow_ir::{OpKind, PlatformCostVector};

pub(crate) type Paths = Arc<BTreeMap<ValueId, IfArm>>;

#[derive(Clone, Default)]
enum Demand {
    #[default]
    Unused,
    Any(Paths),
    Always,
}

impl Demand {
    fn include(&mut self, mask: ValueId, arm: IfArm) {
        if matches!(self, Self::Unused) {
            *self = Self::Any(Arc::default());
        }
        if let Self::Any(paths) = self
            && Arc::make_mut(paths)
                .insert(mask, arm)
                .is_some_and(|old| old != arm)
        {
            *self = Self::Always;
        }
    }

    fn extend(&mut self, other: &Self) {
        match (&*self, other) {
            (_, Self::Unused) => unreachable!("a scheduled consumer has demand"),
            (Self::Always, _) => (),
            (Self::Unused, _) | (_, Self::Always) => *self = other.clone(),
            (Self::Any(ours), Self::Any(paths)) => {
                if Arc::ptr_eq(ours, paths) {
                    return;
                }
                for (&m, &a) in paths.iter() {
                    self.include(m, a);
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Unions {
    pub(super) guards: BTreeMap<usize, Paths>,
    pub(super) order: Vec<usize>,
}

impl Unions {
    pub(super) fn of(
        schedule: &[Def],
        folds: &FoldReads,
        positions: &Positions,
        ownership: &Ownership,
        tree: &crate::guards::Guards<ValueId>,
    ) -> Self {
        let owner = |i| ownership.region_of(i);
        let arms = ownership.arms();
        let mut plan = Self::default();
        // A single select has no siblings.
        if arms.len() <= 2 {
            return plan;
        }
        let mut parent = alloc::vec![None; ownership.region_count()];
        for &edge in arms {
            parent[edge.region.0] = Some(edge);
        }
        let inputs =
            |pos: usize| all_operands(&schedule[pos].op).filter_map(|id| positions.get(id));
        // Earliest legal slot for a predicate. Pure definitions can move as
        // a group within their region. Keep branches and loops in place.
        let mut earliest = Vec::with_capacity(schedule.len());
        for (pos, def) in schedule.iter().enumerate() {
            let at = match def.op {
                ScheduledOp::If(..)
                | ScheduledOp::Reduce { .. }
                | ScheduledOp::Write { .. }
                | ScheduledOp::Seq(..) => pos + 1,
                _ => inputs(pos)
                    .map(|i| {
                        if owner(i) == owner(pos) {
                            earliest[i]
                        } else {
                            i + 1
                        }
                    })
                    .max()
                    .unwrap_or(0),
            };
            earliest.push(at);
        }
        let mut deadlines: Vec<_> = (0..schedule.len()).collect();
        let mut demand: Vec<_> = schedule.iter().map(|_| Demand::Unused).collect();
        for (pos, def) in schedule.iter().enumerate().rev() {
            let here = owner(pos);
            let mut need = core::mem::take(&mut demand[pos]);
            if let Demand::Any(paths) = &need
                && paths.len() > 1
                && matches!(
                    def.op,
                    ScheduledOp::Unary(..)
                        | ScheduledOp::UnaryTranscendental(..)
                        | ScheduledOp::Binary(..)
                        | ScheduledOp::BinaryTranscendental(..)
                        | ScheduledOp::MulAdd(..)
                        | ScheduledOp::NegMulAdd(..)
                        | ScheduledOp::ShiftImm(..)
                        | ScheduledOp::Call(..)
                        | ScheduledOp::Gather(..)
                        | ScheduledOp::Gather2D(..)
                        | ScheduledOp::Broadcast(..)
                        | ScheduledOp::LoadContiguous(..)
                        | ScheduledOp::TableRow(..)
                        | ScheduledOp::Shuffle(..)
                        | ScheduledOp::Popcount(..)
                        | ScheduledOp::SaturatingAdd(..)
                        | ScheduledOp::MatrixRows(..)
                        | ScheduledOp::MatrixProduct(..)
                        | ScheduledOp::LanewiseMatrixProduct(..)
                        | ScheduledOp::NibbleColumns(..)
                        | ScheduledOp::NibbleProduct(..)
                        | ScheduledOp::Reduce { .. }
                )
                && paths
                    .keys()
                    .filter_map(|&id| positions.get(id))
                    .all(|i| i < pos || (owner(i) == here && earliest[i] <= pos))
            {
                for i in paths.keys().filter_map(|&id| positions.get(id)) {
                    deadlines[i] = deadlines[i].min(pos);
                }
                plan.guards.insert(pos, paths.clone());
            } else {
                need = Demand::Always;
            }

            // An edge crossing a region boundary already has its enclosing
            // guard. A strict edge within the region inherits the reader's
            // demand. A mask itself is always read at its select.
            let mut read = |id, arm: Option<(ValueId, IfArm)>| {
                let Some(i) = positions.get(id) else { return };
                if owner(i) == here {
                    if let Some((m, a)) = arm {
                        demand[i].include(m, a);
                    } else {
                        demand[i].extend(&need);
                    }
                } else if let Some(child) = tree.child_toward(owner(i), here) {
                    // Every path to this read passes through that first arm.
                    // Its mask is visible at the common owner. A deeper mask
                    // might only be defined inside the skipped region.
                    let edge = parent[child.0].expect("each child has an incoming select");
                    assert_eq!(owner(edge.at), owner(i), "guard escaped its owner");
                    demand[i].include(edge.mask, edge.arm);
                } else {
                    // A select can read a result owned by its own arm.
                    // Placement already accounts for that edge.
                    demand[i] = Demand::Always;
                }
            };
            match def.op {
                ScheduledOp::If(m, t, f) => {
                    read(m, None);
                    read(t, Some((m, IfArm::True)));
                    read(f, Some((m, IfArm::False)));
                }
                _ => {
                    for id in reads(folds, def) {
                        read(id, None);
                    }
                }
            }
        }
        if deadlines.iter().copied().eq(0..schedule.len()) {
            return plan;
        }
        // Propagate earlier deadlines only through predicate inputs. Stable
        // ties keep each definition ahead of its users, including the guard.
        for pos in (0..schedule.len()).rev() {
            if deadlines[pos] < pos {
                for i in inputs(pos) {
                    deadlines[i] = deadlines[i].min(deadlines[pos]);
                }
            }
        }
        plan.order = (0..schedule.len()).collect();
        plan.order
            .sort_by_key(|&i| (deadlines[i], i == deadlines[i]));
        plan
    }
}

/// Map a pure lane [`ScheduledOp`] to its [`OpKind`] for cost pricing, or
/// `None` for memory reads, calls, control flow, and ABI leaves that
/// [`ArmBlock::needs_guard`] must keep guarded unconditionally.
pub(super) fn pure_op_kind(op: &ScheduledOp) -> Option<OpKind> {
    match op {
        ScheduledOp::Unary(op, _) => Some((*op).into()),
        ScheduledOp::UnaryTranscendental(op, _) => Some((*op).into()),
        ScheduledOp::Binary(op, ..) => Some((*op).into()),
        ScheduledOp::BinaryTranscendental(op, ..) => Some((*op).into()),
        ScheduledOp::Compare(op, ..) => Some((*op).into()),
        ScheduledOp::MulAdd(..) => Some(OpKind::MulAdd),
        ScheduledOp::NegMulAdd(..) => Some(OpKind::NegMulAdd),
        ScheduledOp::ShiftImm(op, ..) => Some((*op).into()),
        ScheduledOp::If(..) => Some(OpKind::If),
        ScheduledOp::Shuffle(..) => Some(OpKind::RawLookup),
        ScheduledOp::Popcount(_) => Some(OpKind::Popcount),
        ScheduledOp::SaturatingAdd(..) => Some(OpKind::UAddSat),
        ScheduledOp::MatrixProduct(..) | ScheduledOp::LanewiseMatrixProduct(..) => {
            Some(OpKind::BitMatXor)
        }
        ScheduledOp::NibbleProduct(super::NibbleJoin::Or, ..) => Some(OpKind::BitMatOr),
        ScheduledOp::NibbleProduct(super::NibbleJoin::Xor, ..) => Some(OpKind::BitMatXor),
        ScheduledOp::Const(_) | ScheduledOp::Var(_) | ScheduledOp::Lanes => Some(OpKind::Const),
        ScheduledOp::Call(..)
        | ScheduledOp::Argument(..)
        | ScheduledOp::Gather(..)
        | ScheduledOp::Gather2D(..)
        | ScheduledOp::Broadcast(..)
        | ScheduledOp::LoadContiguous(..)
        | ScheduledOp::TableRow(..)
        | ScheduledOp::Reduce { .. }
        | ScheduledOp::Write { .. }
        | ScheduledOp::Seq(..)
        | ScheduledOp::Uniform(..)
        | ScheduledOp::Table(..)
        | ScheduledOp::Context(..)
        | ScheduledOp::MatrixRows(..)
        | ScheduledOp::NibbleColumns(..) => None,
    }
}

/// Target cycle cost of one scheduled definition under `costs`.
pub(super) fn scheduled_op_cost(op: &ScheduledOp, costs: &PlatformCostVector) -> usize {
    if let Some(kind) = pure_op_kind(op) {
        return costs.op_cost(kind);
    }
    match op {
        ScheduledOp::Gather(..)
        | ScheduledOp::Gather2D(..)
        | ScheduledOp::Broadcast(..)
        | ScheduledOp::LoadContiguous(..)
        | ScheduledOp::TableRow(..)
        | ScheduledOp::Call(..) => costs.op_cost(OpKind::RawGather),
        ScheduledOp::MatrixRows(..) | ScheduledOp::NibbleColumns(..) => {
            costs.op_cost(OpKind::BitMatXor)
        }
        _ => 0,
    }
}

impl ArmBlock {
    /// Decide whether this guarded block warrants emitting a branch under the
    /// target's [`PlatformCostVector`].
    ///
    /// Trapping memory reads (`Gather`, `Broadcast`, `TableRow`), loops
    /// (`Reduce`), nested arms, and effects are always guarded for safety.
    /// Pure lane arithmetic may run unconditionally when its total work does
    /// not exceed the target's guard overhead (`branch_cycles` + mask-combining
    /// ops for `Guard::Any`, or `< guard_edge_min_work` for `Guard::Edge`).
    pub(crate) fn needs_guard(&self, schedule: &[Def], costs: &PlatformCostVector) -> bool {
        let overhead = match &self.guard {
            Guard::Edge(..) => {
                let min_work = costs.guard_edge_min_work();
                if min_work == 0 {
                    return true;
                }
                min_work - 1
            }
            Guard::Any(paths) => {
                let positive = paths.values().filter(|&&arm| arm == IfArm::True).count();
                let negative = paths.len() - positive;
                // The selector folds each polarity separately and blends mixed signs.
                costs
                    .branch_cycles()
                    .saturating_add(
                        positive
                            .saturating_sub(1)
                            .saturating_mul(costs.op_cost(OpKind::BitOr)),
                    )
                    .saturating_add(
                        negative
                            .saturating_sub(1)
                            .saturating_mul(costs.op_cost(OpKind::BitAnd)),
                    )
                    .saturating_add(
                        usize::from(positive > 0 && negative > 0)
                            .saturating_mul(costs.op_cost(OpKind::If)),
                    )
            }
        };
        let mut work = 0usize;
        for &item in &self.items {
            let Item::Def(pos) = item else {
                return true;
            };
            // A call may hide a trapping table read. Keep calls, memory reads,
            // control flow, and ABI loads under their guards unconditionally.
            let Some(kind) = pure_op_kind(&schedule[pos].op) else {
                return true;
            };
            work = work.saturating_add(costs.op_cost(kind));
            if work > overhead {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{BinaryOp, UnaryOp};
    use pixelflow_ir::Variance;

    fn def(id: u64, op: ScheduledOp) -> Def {
        Def {
            value: ValueId(id),
            op,
            variance: Variance::COORDS,
        }
    }

    #[test]
    fn needs_guard_uses_supplied_cost_model_for_any_unions() {
        // One Sqrt (15c) + one Mul (5c) = 20c total work under latency_prior.
        let schedule = [
            def(0, ScheduledOp::Unary(UnaryOp::Sqrt, ValueId(10))),
            def(
                1,
                ScheduledOp::Binary(BinaryOp::Mul, ValueId(0), ValueId(11)),
            ),
        ];
        let mut paths = BTreeMap::new();
        paths.insert(ValueId(20), IfArm::True);
        paths.insert(ValueId(21), IfArm::True);
        let arm = ArmBlock {
            guard: Guard::Any(Arc::new(paths)),
            items: alloc::vec![Item::Def(0), Item::Def(1)],
        };

        // Overhead = branch_cycles + BitOr (1).
        // At branch_cycles=16 -> overhead=17 < 20 -> guarded.
        let cpu = PlatformCostVector::NEUTRAL.with_branch_cycles(16);
        assert!(arm.needs_guard(&schedule, &cpu));

        // At branch_cycles=24 -> overhead=25 >= 20 -> not guarded.
        let gpu_high_branch = PlatformCostVector::NEUTRAL.with_branch_cycles(24);
        assert!(!arm.needs_guard(&schedule, &gpu_high_branch));
    }

    #[test]
    fn needs_guard_respects_guard_edge_min_work_while_always_guarding_trapping_ops() {
        let alu_schedule = [def(
            0,
            ScheduledOp::Binary(BinaryOp::Add, ValueId(1), ValueId(2)),
        )];
        let alu_arm = ArmBlock {
            guard: Guard::Edge(ValueId(9), IfArm::True),
            items: alloc::vec![Item::Def(0)],
        };

        // Default threshold 0: always guards Guard::Edge.
        let default_costs = PlatformCostVector::NEUTRAL;
        assert_eq!(default_costs.guard_edge_min_work(), 0);
        assert!(alu_arm.needs_guard(&alu_schedule, &default_costs));

        // Threshold above Add (4c): pure ALU arm runs unconditionally.
        let high_threshold = PlatformCostVector::NEUTRAL.with_guard_edge_min_work(8);
        assert!(!alu_arm.needs_guard(&alu_schedule, &high_threshold));

        // Threshold equal to Add (4c): pure ALU arm stays guarded.
        let exact_threshold = PlatformCostVector::NEUTRAL.with_guard_edge_min_work(4);
        assert!(alu_arm.needs_guard(&alu_schedule, &exact_threshold));

        // Trapping memory ops MUST remain guarded even at usize::MAX threshold.
        let max_threshold = PlatformCostVector::NEUTRAL.with_guard_edge_min_work(usize::MAX);
        for op in [
            ScheduledOp::Gather(ValueId(1), ValueId(2)),
            ScheduledOp::Gather2D(ValueId(1), ValueId(2), ValueId(3)),
            ScheduledOp::Broadcast(ValueId(1), ValueId(2)),
            ScheduledOp::LoadContiguous(ValueId(1), ValueId(2)),
            ScheduledOp::TableRow(ValueId(1), ValueId(2)),
        ] {
            let mem_schedule = [def(0, op)];
            let mem_arm = ArmBlock {
                guard: Guard::Edge(ValueId(9), IfArm::True),
                items: alloc::vec![Item::Def(0)],
            };
            assert!(
                mem_arm.needs_guard(&mem_schedule, &max_threshold),
                "memory read must always stay guarded"
            );
        }
    }
}
