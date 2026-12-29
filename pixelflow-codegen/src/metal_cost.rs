//! What Metal charges for an operation. Apart from `metal`, which needs macOS,
//! so that every host checks the table.

/// Fixed-shape platform cost vector for Metal (Apple Silicon GPU, MSL).
///
/// Reflects 32-wide SIMD-group divergence (`branch_cycles = 20`), single-issue
/// GPU FMA (`Mul`/`MulAdd = 4`), native SFU `rsqrt` and trig/exp ratios,
/// native MSL `popcount` and `addsat`, device-memory `Gather`, and
/// software-emulated table/matrix ops.
const COST_VECTOR: pixelflow_ir::PlatformCostVector = pixelflow_ir::PlatformCostVector::NEUTRAL
    .with_op(pixelflow_ir::OpKind::Neg, 1)
    .with_op(pixelflow_ir::OpKind::Abs, 1)
    .with_op(pixelflow_ir::OpKind::Mul, 4)
    .with_op(pixelflow_ir::OpKind::MulAdd, 4)
    .with_op(pixelflow_ir::OpKind::NegMulAdd, 4)
    .with_op(pixelflow_ir::OpKind::Min, 4)
    .with_op(pixelflow_ir::OpKind::Max, 4)
    .with_op(pixelflow_ir::OpKind::Div, 12)
    .with_op(pixelflow_ir::OpKind::Sqrt, 18)
    .with_op(pixelflow_ir::OpKind::Rsqrt, 12)
    .with_op(pixelflow_ir::OpKind::Recip, 12)
    .with_op(pixelflow_ir::OpKind::Sin, 24)
    .with_op(pixelflow_ir::OpKind::Cos, 24)
    .with_op(pixelflow_ir::OpKind::Tan, 32)
    .with_op(pixelflow_ir::OpKind::Asin, 40)
    .with_op(pixelflow_ir::OpKind::Acos, 40)
    .with_op(pixelflow_ir::OpKind::Atan, 32)
    .with_op(pixelflow_ir::OpKind::Atan2, 32)
    .with_op(pixelflow_ir::OpKind::Exp, 20)
    .with_op(pixelflow_ir::OpKind::Exp2, 20)
    .with_op(pixelflow_ir::OpKind::Ln, 24)
    .with_op(pixelflow_ir::OpKind::Log2, 24)
    .with_op(pixelflow_ir::OpKind::Log10, 24)
    .with_op(pixelflow_ir::OpKind::Pow, 48)
    .with_op(pixelflow_ir::OpKind::IMul, 4)
    .with_op(pixelflow_ir::OpKind::Gather, 16)
    .with_op(pixelflow_ir::OpKind::RawGather, 16)
    .with_op(pixelflow_ir::OpKind::Lookup, 12)
    .with_op(pixelflow_ir::OpKind::RawLookup, 12)
    .with_op(pixelflow_ir::OpKind::Popcount, 2)
    .with_op(pixelflow_ir::OpKind::UAddSat, 1)
    .with_op(pixelflow_ir::OpKind::BitMatXor, 40)
    .with_op(pixelflow_ir::OpKind::BitMatOr, 40)
    // `abs(a - b)` and `abs(a) > abs(b)`: MSL has no single builtin.
    .with_absolute_fusions_as_steps()
    .with_branch_cycles(20)
    .with_guard_edge_min_work(0);

/// Fixed-shape platform cost vector for Metal (MSL).
#[must_use]
pub fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
    &COST_VECTOR
}

/// Cost model for Metal (MSL), constructed from [`cost_vector`].
#[must_use]
pub fn cost_model() -> &'static pixelflow_search::egraph::CostModel {
    static MODEL: std::sync::LazyLock<pixelflow_search::egraph::CostModel> =
        std::sync::LazyLock::new(|| {
            pixelflow_search::egraph::CostModel::from_platform_vector(COST_VECTOR)
        });
    &MODEL
}
