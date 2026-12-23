//! Fixed-shape platform cost vector shared across IR, e-graph search, and codegen.
//!
//! Every target (x86-64 AVX2 / AVX-512 with or without GFNI, aarch64 NEON,
//! WebAssembly SIMD128, Metal, WebGPU) populates the exact same fixed-length
//! schema:
//!
//! - slots `0..OpMap::<usize>::LEN`: per-op cycle latency for every [`OpKind`]
//!   in canonical [`OpKind::all`] order (native cost where the target has a
//!   hardware instruction, software-emulated cost where `legalize_back` lowers
//!   it into word/scalar arithmetic);
//! - slot `OpMap::<usize>::LEN`: `branch_cycles` — overhead for emitting a
//!   branch/guard over a coalesced demand union;
//! - slot `OpMap::<usize>::LEN + 1`: `guard_edge_min_work` — minimum pure-ALU
//!   work required before a single-edge `Guard::Edge` emits a branch (trapping
//!   memory reads and loops are always guarded regardless of this threshold).

use crate::kind::{OpKind, OpMap};

/// Total number of scalar entries in a [`PlatformCostVector`]:
/// every [`OpKind`] plus `branch_cycles` and `guard_edge_min_work`.
pub const PLATFORM_COST_LEN: usize = OpMap::<usize>::LEN + 2;

/// Fixed-shape platform cost vector covering every [`OpKind`] plus shared
/// branch and guard-threshold slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlatformCostVector {
    ops: OpMap<usize>,
    branch_cycles: usize,
    guard_edge_min_work: usize,
}

/// Canonical neutral/baseline cycle latency for each [`OpKind`].
///
/// Exhaustive `match`: adding a new [`OpKind`] is a compile error until priced.
/// Non-trivial entries are measured on Apple M2 Max (aarch64 NEON JIT,
/// normalized to `Add = 4`), with conservative estimates for optional word ops
/// and `LEGALIZATION_PRICE` for unlowered `Dwrt`.
const fn neutral_op_cost(op: OpKind) -> usize {
    match op {
        // Leaves and structural markers.
        OpKind::Var
        | OpKind::Const
        | OpKind::Param
        | OpKind::Tuple
        | OpKind::Buffer
        | OpKind::Uniform => 0,
        // A reinterpretation is the same register: zero instructions on every
        // backend.
        OpKind::Bits | OpKind::Float => 0,
        // Priced by `CostModel::fold_cost` from its trip count, monoid, and body.
        OpKind::Reduce => 0,
        // Unlowered symbolic derivative: dear enough that the chain rule wins
        // wherever saturation produced one, finite so extraction can hand a
        // surviving one to `passes::lower_dwrt`.
        OpKind::Dwrt => PlatformCostVector::LEGALIZATION_PRICE,

        // Basic arithmetic.
        OpKind::Add => 4,
        OpKind::Sub => 4,
        OpKind::Mul => 5,
        OpKind::Div => 11,
        OpKind::Neg => 3,
        OpKind::Sqrt => 15,
        OpKind::Rsqrt => 21,
        OpKind::Abs => 3,
        OpKind::Min => 3,
        OpKind::Max => 3,
        OpKind::MulAdd => 5,

        // Extended math.
        OpKind::Recip => 16,
        OpKind::Floor => 4,
        OpKind::Ceil => 4,
        OpKind::Round => 4,

        // Transcendentals (expanded polynomial + bit-manipulation form).
        OpKind::Sin => 70,
        OpKind::Cos => 75,
        OpKind::Tan => 87,
        OpKind::Asin => 103,
        OpKind::Acos => 103,
        OpKind::Atan => 79,
        OpKind::Atan2 => 79,
        OpKind::Exp => 75,
        OpKind::Exp2 => 69,
        OpKind::Ln => 128,
        OpKind::Log2 => 122,
        OpKind::Log10 => 134,
        OpKind::Pow => 196,

        // Comparisons and control-flow blend.
        OpKind::Lt | OpKind::Le | OpKind::Gt | OpKind::Ge | OpKind::Eq | OpKind::Ne => 3,
        OpKind::If => 4,

        // Single-instruction integer / bitwise / conversion primitives.
        OpKind::TruncToInt
        | OpKind::IntToFloat
        | OpKind::IAdd
        | OpKind::Shl
        | OpKind::Shr
        | OpKind::BitAnd
        | OpKind::BitOr
        | OpKind::BitXor
        | OpKind::ISub
        | OpKind::IMin
        | OpKind::IMax
        | OpKind::Sar
        | OpKind::UMin => 1,
        OpKind::IMul => 10,

        // Optional word/table/matrix ops (emulated baseline; backends with
        // native instructions override these downward).
        OpKind::UAddSat => 3,
        OpKind::Popcount | OpKind::Lookup | OpKind::RawLookup => 12,
        OpKind::BitMatXor | OpKind::BitMatOr => 40,

        // Memory gathers.
        OpKind::Gather | OpKind::RawGather => 10,
    }
}

const fn build_neutral_ops() -> OpMap<usize> {
    let mut slots = [0usize; OpKind::COUNT];
    let mut i = 0;
    while i < OpKind::COUNT {
        slots[i] = neutral_op_cost(OpKind::ALL[i]);
        i += 1;
    }
    OpMap::from_slots(slots)
}

impl PlatformCostVector {
    /// Fixed number of entries in every platform cost vector.
    pub const LEN: usize = PLATFORM_COST_LEN;

    /// Index of the `branch_cycles` slot in [`Self::to_array`].
    pub const BRANCH_CYCLES_INDEX: usize = OpKind::COUNT;

    /// Index of the `guard_edge_min_work` slot in [`Self::to_array`].
    pub const GUARD_EDGE_MIN_WORK_INDEX: usize = OpKind::COUNT + 1;

    /// Canonical price of an unlowered `Dwrt` node so extraction takes any
    /// chain-rule derivation over a symbolic derivative while remaining finite.
    pub const LEGALIZATION_PRICE: usize = 1000;

    /// Default CPU branch/guard overhead (in cycles) for coalesced demand unions.
    pub const DEFAULT_BRANCH_CYCLES: usize = 16;

    /// Default minimum pure-ALU work before a single-edge guard branches (`0`
    /// keeps all edge guards enabled).
    pub const DEFAULT_GUARD_EDGE_MIN_WORK: usize = 0;

    /// Neutral/baseline latency-prior vector shared as the single default table
    /// across `pixelflow-ir`, `pixelflow-search`, and `pixelflow-codegen`.
    pub const NEUTRAL: Self = Self {
        ops: build_neutral_ops(),
        branch_cycles: Self::DEFAULT_BRANCH_CYCLES,
        guard_edge_min_work: Self::DEFAULT_GUARD_EDGE_MIN_WORK,
    };

    /// All-zero cost vector (useful only for structural tests independent of
    /// hardware latency).
    pub const ZERO: Self = Self {
        ops: OpMap::splat(0),
        branch_cycles: 0,
        guard_edge_min_work: 0,
    };

    /// Construct a platform cost vector from an explicit [`OpMap`] and shared
    /// branch/guard slots.
    #[must_use]
    pub const fn new(ops: OpMap<usize>, branch_cycles: usize, guard_edge_min_work: usize) -> Self {
        Self {
            ops,
            branch_cycles,
            guard_edge_min_work,
        }
    }

    /// Construct a platform cost vector by pricing every [`OpKind`] with an
    /// exhaustive closure.
    #[must_use]
    pub fn from_fn(
        branch_cycles: usize,
        guard_edge_min_work: usize,
        f: impl FnMut(OpKind) -> usize,
    ) -> Self {
        Self {
            ops: OpMap::from_fn(f),
            branch_cycles,
            guard_edge_min_work,
        }
    }

    /// Per-op cost in cycles.
    #[inline]
    #[must_use]
    pub const fn op_cost(&self, op: OpKind) -> usize {
        self.ops.get(op)
    }

    /// Read-only view of the per-op cost map.
    #[inline]
    #[must_use]
    pub const fn ops(&self) -> &OpMap<usize> {
        &self.ops
    }

    /// Mutable view of the per-op cost map.
    #[inline]
    pub fn ops_mut(&mut self) -> &mut OpMap<usize> {
        &mut self.ops
    }

    /// Overhead (in cycles) for emitting a branch over a coalesced demand union.
    #[inline]
    #[must_use]
    pub const fn branch_cycles(&self) -> usize {
        self.branch_cycles
    }

    /// Minimum pure-ALU work (in cycles) before a single-edge guard emits a
    /// branch. Trapping memory reads and loops are always guarded regardless.
    #[inline]
    #[must_use]
    pub const fn guard_edge_min_work(&self) -> usize {
        self.guard_edge_min_work
    }

    /// Return a copy of this vector with `op`'s cost replaced by `cost`.
    #[must_use]
    pub const fn with_op(mut self, op: OpKind, cost: usize) -> Self {
        self.ops = self.ops.with(op, cost);
        self
    }

    /// Return a copy of this vector with `branch_cycles` replaced.
    #[must_use]
    pub const fn with_branch_cycles(mut self, branch_cycles: usize) -> Self {
        self.branch_cycles = branch_cycles;
        self
    }

    /// Return a copy of this vector with `guard_edge_min_work` replaced.
    #[must_use]
    pub const fn with_guard_edge_min_work(mut self, guard_edge_min_work: usize) -> Self {
        self.guard_edge_min_work = guard_edge_min_work;
        self
    }

    /// Flatten into the canonical fixed-size `[usize; PLATFORM_COST_LEN]` array:
    /// all [`OpKind`]s in [`OpKind::all`] order, followed by `branch_cycles`
    /// and `guard_edge_min_work`.
    #[must_use]
    pub const fn to_array(&self) -> [usize; PLATFORM_COST_LEN] {
        let mut out = [0; PLATFORM_COST_LEN];
        let mut i = 0;
        while i < OpKind::COUNT {
            out[i] = self.ops.get(OpKind::ALL[i]);
            i += 1;
        }
        out[Self::BRANCH_CYCLES_INDEX] = self.branch_cycles;
        out[Self::GUARD_EDGE_MIN_WORK_INDEX] = self.guard_edge_min_work;
        out
    }

    /// Inverse of [`Self::to_array`].
    #[must_use]
    pub const fn from_array(values: [usize; PLATFORM_COST_LEN]) -> Self {
        let mut slots = [0; OpKind::COUNT];
        let mut i = 0;
        while i < OpKind::COUNT {
            slots[i] = values[i];
            i += 1;
        }
        Self {
            ops: OpMap::from_slots(slots),
            branch_cycles: values[Self::BRANCH_CYCLES_INDEX],
            guard_edge_min_work: values[Self::GUARD_EDGE_MIN_WORK_INDEX],
        }
    }

    /// Canonical column names matching [`Self::to_array`] index-for-index.
    #[must_use]
    pub const fn column_names() -> [&'static str; PLATFORM_COST_LEN] {
        let mut names = [""; PLATFORM_COST_LEN];
        let mut i = 0;
        while i < OpKind::COUNT {
            names[i] = OpKind::ALL[i].name();
            i += 1;
        }
        names[Self::BRANCH_CYCLES_INDEX] = "branch_cycles";
        names[Self::GUARD_EDGE_MIN_WORK_INDEX] = "guard_edge_min_work";
        names
    }

    /// Whether `op` is a real computational or memory operation that must carry
    /// a strictly positive cost on every platform (excludes leaves, structural
    /// markers, zero-instruction bit reinterpretations, and `Reduce` which is
    /// priced via `fold_cost`).
    #[must_use]
    pub const fn is_priced_real_op(op: OpKind) -> bool {
        !matches!(
            op,
            OpKind::Var
                | OpKind::Const
                | OpKind::Param
                | OpKind::Tuple
                | OpKind::Buffer
                | OpKind::Uniform
                | OpKind::Bits
                | OpKind::Float
                | OpKind::Reduce
        )
    }
}

impl Default for PlatformCostVector {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_vector_round_trips_through_fixed_array_and_names() {
        let arr = PlatformCostVector::NEUTRAL.to_array();
        assert_eq!(arr.len(), PLATFORM_COST_LEN);
        assert_eq!(
            PlatformCostVector::from_array(arr),
            PlatformCostVector::NEUTRAL
        );

        let names = PlatformCostVector::column_names();
        assert_eq!(names.len(), PLATFORM_COST_LEN);
        assert_eq!(
            names[PlatformCostVector::BRANCH_CYCLES_INDEX],
            "branch_cycles"
        );
        assert_eq!(
            names[PlatformCostVector::GUARD_EDGE_MIN_WORK_INDEX],
            "guard_edge_min_work"
        );
        for (i, op) in OpKind::all().enumerate() {
            assert_eq!(names[i], op.name());
            assert_eq!(arr[i], PlatformCostVector::NEUTRAL.op_cost(op));
            assert_eq!(arr[i], op.default_cost());
        }
    }

    #[test]
    fn every_real_op_is_strictly_positive_in_neutral_vector() {
        for op in OpKind::all() {
            let cost = PlatformCostVector::NEUTRAL.op_cost(op);
            if PlatformCostVector::is_priced_real_op(op) {
                assert!(cost > 0, "real op {op:?} must have non-zero cost");
            } else {
                assert_eq!(
                    cost, 0,
                    "leaf/structural/reinterpret op {op:?} must be free"
                );
            }
        }
    }
}
