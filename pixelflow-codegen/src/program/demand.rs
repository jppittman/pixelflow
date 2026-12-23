//! Refine a common enclosing region with the union of its sibling uses.
//! Only predicates available in that region can participate. A definition
//! used to decide its own demand must remain outside the branch.
use super::ownership::{FoldReads, Ownership, Positions, reads};
use super::{ArmBlock, Def, Guard, IfArm, Item, ScheduledOp, ValueId, all_operands};
use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};
use pixelflow_ir::OpKind;
use pixelflow_search::egraph::CostModel;
use std::sync::LazyLock;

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
                        | ScheduledOp::Binary(..)
                        | ScheduledOp::MulAdd(..)
                        | ScheduledOp::ShiftImm(..)
                        | ScheduledOp::Gather(..)
                        | ScheduledOp::Broadcast(..)
                        | ScheduledOp::TableRow(..)
                        | ScheduledOp::Shuffle(..)
                        | ScheduledOp::Popcount(..)
                        | ScheduledOp::SaturatingAdd(..)
                        | ScheduledOp::MatrixRows(..)
                        | ScheduledOp::MatrixProduct(..)
                        | ScheduledOp::LanewiseMatrixProduct(..)
                        | ScheduledOp::UnionColumns(..)
                        | ScheduledOp::UnionProduct(..)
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
                } else if let Some(edge) = parent[here.0]
                    && owner(edge.at) == owner(i)
                {
                    demand[i].include(edge.mask, edge.arm);
                } else {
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

/// Historical CPU branch allowance from the pre-#1360 selector. This is a
/// heuristic for a new branch. GPU divergence costs can differ.
const BRANCH_CYCLES: usize = 16;

impl ArmBlock {
    /// Only extra unions over pure lane arithmetic may run unconditionally.
    /// Price the whole coalesced block once. The final blends happen either way.
    pub(crate) fn needs_guard(&self, schedule: &[Def]) -> bool {
        let Guard::Any(paths) = &self.guard else {
            return true;
        };
        static COSTS: LazyLock<CostModel> = LazyLock::new(CostModel::latency_prior);
        let positive = paths.values().filter(|&&arm| arm == IfArm::True).count();
        let negative = paths.len() - positive;
        // The selector folds each polarity separately and blends mixed signs.
        let overhead = BRANCH_CYCLES
            + positive.saturating_sub(1) * COSTS.cost(OpKind::BitOr)
            + negative.saturating_sub(1) * COSTS.cost(OpKind::BitAnd)
            + usize::from(positive > 0 && negative > 0) * COSTS.cost(OpKind::If);
        let mut work = 0;
        for &item in &self.items {
            let Item::Def(pos) = item else {
                return true;
            };
            let kind = match schedule[pos].op {
                ScheduledOp::Unary(op, _) => op.into(),
                ScheduledOp::Binary(op, ..) => op.into(),
                ScheduledOp::MulAdd(..) => OpKind::MulAdd,
                ScheduledOp::ShiftImm(op, ..) => op.into(),
                // A skipped table access can trap. Folds can contain such reads.
                _ => return true,
            };
            work += COSTS.cost(kind);
            if work > overhead {
                return true;
            }
        }
        false
    }
}
