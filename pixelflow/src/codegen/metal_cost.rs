//! What Metal charges for an operation. Apart from `metal`, which needs macOS,
//! so that every host checks the table.

/// Fixed-shape platform cost vector for Metal (Apple Silicon GPU, MSL).
///
/// Reflects 32-wide SIMD-group divergence (`branch_cycles = 20`), single-issue
/// GPU FMA (`Mul`/`MulAdd = 4`), native SFU `rsqrt` and trig/exp ratios,
/// native MSL `popcount` and `addsat`, device-memory `Gather`, and
/// software-emulated table/matrix ops.
const COST_VECTOR: crate::ir::PlatformCostVector = crate::ir::PlatformCostVector::NEUTRAL
    .with_op(crate::ir::OpKind::Neg, 1)
    .with_op(crate::ir::OpKind::Abs, 1)
    .with_op(crate::ir::OpKind::Mul, 4)
    .with_op(crate::ir::OpKind::MulAdd, 4)
    .with_op(crate::ir::OpKind::NegMulAdd, 4)
    .with_op(crate::ir::OpKind::Min, 4)
    .with_op(crate::ir::OpKind::Max, 4)
    .with_op(crate::ir::OpKind::Div, 12)
    .with_op(crate::ir::OpKind::Sqrt, 18)
    .with_op(crate::ir::OpKind::Rsqrt, 12)
    .with_op(crate::ir::OpKind::Recip, 12)
    .with_op(crate::ir::OpKind::Sin, 24)
    .with_op(crate::ir::OpKind::Cos, 24)
    .with_op(crate::ir::OpKind::Tan, 32)
    .with_op(crate::ir::OpKind::Asin, 40)
    .with_op(crate::ir::OpKind::Acos, 40)
    .with_op(crate::ir::OpKind::Atan, 32)
    .with_op(crate::ir::OpKind::Atan2, 32)
    .with_op(crate::ir::OpKind::Exp, 20)
    .with_op(crate::ir::OpKind::Exp2, 20)
    .with_op(crate::ir::OpKind::Ln, 24)
    .with_op(crate::ir::OpKind::Log2, 24)
    .with_op(crate::ir::OpKind::Log10, 24)
    .with_op(crate::ir::OpKind::Pow, 48)
    .with_op(crate::ir::OpKind::IMul, 4)
    .with_op(crate::ir::OpKind::Gather, 16)
    .with_op(crate::ir::OpKind::RawGather, 16)
    .with_op(crate::ir::OpKind::Lookup, 12)
    .with_op(crate::ir::OpKind::RawLookup, 12)
    .with_op(crate::ir::OpKind::Popcount, 2)
    .with_op(crate::ir::OpKind::UAddSat, 1)
    .with_op(crate::ir::OpKind::IDot, 3)
    .with_op(crate::ir::OpKind::UDot, 3)
    .with_op(crate::ir::OpKind::UIDot, 3)
    .with_op(crate::ir::OpKind::BitMatXor, 40)
    .with_op(crate::ir::OpKind::BitMatOr, 40)
    // `abs(a - b)` and `abs(a) > abs(b)`: MSL has no single builtin.
    .with_absolute_fusions_as_steps()
    .with_branch_cycles(20)
    .with_guard_edge_min_work(0);

/// Fixed-shape platform cost vector for Metal (MSL).
#[must_use]
pub fn cost_vector() -> &'static crate::ir::PlatformCostVector {
    &COST_VECTOR
}

/// Cost model for Metal (MSL), constructed from [`cost_vector`].
#[must_use]
pub fn cost_model() -> &'static crate::search::egraph::CostModel {
    static MODEL: std::sync::LazyLock<crate::search::egraph::CostModel> =
        std::sync::LazyLock::new(|| {
            crate::search::egraph::CostModel::from_platform_vector(COST_VECTOR)
        });
    &MODEL
}
