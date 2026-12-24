//! One shader dialect for pixel centers and integer lattice coordinates.
use crate::shader::{Dialect, Sort, sample};
use pixelflow_ir::kind::{OpKind, OpSet};
use pixelflow_ir::{ExprArena, ExprId};
const HEADER: &str = r#"
@group(0) @binding(0) var<storage,read> args: array<f32>;
@group(0) @binding(1) var<storage,read> tables: array<u32>;

@vertex fn triangle(@builtin(vertex_index) index:u32)->@builtin(position) vec4f {
    let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
    return vec4f(p[index],0,1);
}
@fragment fn pixels(@builtin(position) xy:vec4f)->@location(0) vec4f {
"#;

pub(super) struct Wgsl<'a> {
    pub(super) tables: &'a [(u32, u32)],
    // Canonical table indices backed by individual storage bindings.
    pub(super) planes: &'a [usize],
}

/// Fixed-shape platform cost vector for WebGPU (WGSL).
///
/// Reflects portable 32/64-wide GPU subgroup divergence (`branch_cycles = 24`),
/// single-pipeline GPU FMA (`Mul`/`MulAdd = 4`), native SFU `inverseSqrt`,
/// `countOneBits`, and trig/exp ratios, storage-buffer `Gather`, and
/// software-emulated `UAddSat` and table/matrix ops.
pub(crate) const COST_VECTOR: pixelflow_ir::PlatformCostVector =
    pixelflow_ir::PlatformCostVector::NEUTRAL
        .with_op(pixelflow_ir::OpKind::Neg, 1)
        .with_op(pixelflow_ir::OpKind::Abs, 1)
        .with_op(pixelflow_ir::OpKind::Mul, 4)
        .with_op(pixelflow_ir::OpKind::MulAdd, 4)
        .with_op(pixelflow_ir::OpKind::Min, 4)
        .with_op(pixelflow_ir::OpKind::Max, 4)
        .with_op(pixelflow_ir::OpKind::Div, 14)
        .with_op(pixelflow_ir::OpKind::Sqrt, 22)
        .with_op(pixelflow_ir::OpKind::Rsqrt, 14)
        .with_op(pixelflow_ir::OpKind::Recip, 14)
        .with_op(pixelflow_ir::OpKind::Sin, 28)
        .with_op(pixelflow_ir::OpKind::Cos, 28)
        .with_op(pixelflow_ir::OpKind::Tan, 36)
        .with_op(pixelflow_ir::OpKind::Asin, 44)
        .with_op(pixelflow_ir::OpKind::Acos, 44)
        .with_op(pixelflow_ir::OpKind::Atan, 36)
        .with_op(pixelflow_ir::OpKind::Atan2, 36)
        .with_op(pixelflow_ir::OpKind::Exp, 24)
        .with_op(pixelflow_ir::OpKind::Exp2, 24)
        .with_op(pixelflow_ir::OpKind::Ln, 28)
        .with_op(pixelflow_ir::OpKind::Log2, 28)
        .with_op(pixelflow_ir::OpKind::Log10, 28)
        .with_op(pixelflow_ir::OpKind::Pow, 56)
        .with_op(pixelflow_ir::OpKind::IMul, 4)
        .with_op(pixelflow_ir::OpKind::Gather, 18)
        .with_op(pixelflow_ir::OpKind::RawGather, 18)
        .with_op(pixelflow_ir::OpKind::Lookup, 12)
        .with_op(pixelflow_ir::OpKind::RawLookup, 12)
        .with_op(pixelflow_ir::OpKind::Popcount, 2)
        .with_op(pixelflow_ir::OpKind::UAddSat, 3)
        .with_op(pixelflow_ir::OpKind::BitMatXor, 40)
        .with_op(pixelflow_ir::OpKind::BitMatOr, 40)
        .with_branch_cycles(24)
        .with_guard_edge_min_work(0);

#[must_use]
pub(crate) fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
    &COST_VECTOR
}

impl Dialect for Wgsl<'_> {
    const NATIVE: OpSet = OpSet::EMPTY.with(OpKind::Popcount);
    const LET: &str = "let ";
    const VAR: &str = "var ";
    const LOOP: &str = "loop {";
    const ROUND: &str = "round";
    const RSQRT: &str = "inverseSqrt";
    const POPCOUNT: &str = "countOneBits";
    const TO_BITS: &str = "bitcast<u32>";
    const TO_REAL: &str = "bitcast<f32>";
    const TO_SIGNED: &str = "bitcast<i32>";
    fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
        cost_vector()
    }
    fn trunc(value: String) -> String {
        format!("u32(i32({value}))")
    }
    fn int_to_float(bits: String) -> String {
        format!("f32(bitcast<i32>({bits}))")
    }
    fn declare(line: usize, sort: Sort) -> String {
        let ty = match sort {
            Sort::Real => "f32",
            Sort::Mask => "bool",
            Sort::Word => "u32",
        };
        format!("var v{line}:{ty};")
    }
    fn select(no: String, yes: String, cond: String) -> String {
        format!("select({no},{yes},{cond})")
    }
    fn uniform(&self, slot: usize) -> String {
        format!("args[{slot}u]")
    }
    fn gather(&self, slot: usize, index: String) -> String {
        let (start, len) = self.tables[slot];
        if let Some(p) = self.planes.iter().position(|&i| i == slot) {
            return format!("plane{p}[min(u32({index}),{}u)]", len - 1);
        }
        format!("tables[{start}u + min(u32({index}),{}u)]", len - 1)
    }
}

pub(super) fn pixels(
    arena: &ExprArena,
    root: ExprId,
    tables: &[(u32, u32)],
) -> Result<String, Box<dyn std::error::Error>> {
    let shader = sample(
        arena,
        root,
        Wgsl {
            tables,
            planes: &[],
        },
        Sort::Word,
    )?;
    Ok(format!(
        "{HEADER}{}\nreturn unpack4x8unorm({});\n}}",
        shader.body, shader.value
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::OpKind;

    /// The word ops wrap on `u32`, and the three that read a sign do it on
    /// `i32` and come back: WGSL's `min`, `max` and `>>` are the signed ones
    /// there.
    #[test]
    fn a_word_op_is_unsigned_unless_it_reads_the_sign() {
        for (op, spelled) in [
            (OpKind::BitXor, " ^ v"),
            (OpKind::ISub, " - v"),
            (OpKind::IMul, " * v"),
            (OpKind::IMin, "bitcast<u32>(min(bitcast<i32>(v"),
            (OpKind::IMax, "bitcast<u32>(max(bitcast<i32>(v"),
            (OpKind::Sar, "bitcast<u32>(bitcast<i32>(v"),
            (OpKind::UMin, " = min(v"),
        ] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let left = a.push_unary(OpKind::TruncToInt, x);
            let right = if op == OpKind::Sar {
                a.push_const(3.0)
            } else {
                a.push_lit(pixelflow_ir::Lit::Int(-9))
            };
            let root = a.push_binary(op, left, right);
            let wgsl = pixels(&a, root, &[]).unwrap();
            let body = wgsl.lines().filter(|line| line.contains(spelled));
            assert_eq!(body.count(), 1, "{op:?}: {wgsl}");
        }
    }

    /// WGSL has no bit matrix product, so it arrives as eight products of
    /// words joined by the op that names it.
    #[test]
    fn a_bit_matrix_product_is_word_arithmetic() {
        for (op, join) in [(OpKind::BitMatXor, " ^ v"), (OpKind::BitMatOr, " | v")] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let word = a.push_unary(OpKind::TruncToInt, x);
            let root = a.push_ternary(op, word, word, word);
            let wgsl = pixels(&a, root, &[]).unwrap();
            let count = |spelled| wgsl.lines().filter(|line| line.contains(spelled)).count();
            assert_eq!(count(" * v"), 8, "{op:?}: {wgsl}");
            assert_eq!(count(join), 7, "{op:?}: {wgsl}");
        }
    }
}
