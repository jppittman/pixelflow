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

#[allow(dead_code)]
#[must_use]
pub(crate) fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
    &COST_VECTOR
}

#[must_use]
pub(crate) fn cost_model() -> &'static pixelflow_search::egraph::CostModel {
    static MODEL: std::sync::LazyLock<pixelflow_search::egraph::CostModel> =
        std::sync::LazyLock::new(|| {
            pixelflow_search::egraph::CostModel::from_platform_vector(COST_VECTOR)
        });
    &MODEL
}

#[allow(dead_code)]
#[must_use]
pub(crate) fn search_model() -> &'static pixelflow_search::egraph::decision::SearchModel {
    static MODEL: std::sync::LazyLock<pixelflow_search::egraph::decision::SearchModel> =
        std::sync::LazyLock::new(|| {
            pixelflow_search::egraph::decision::SearchModel::from_cost_model(cost_model().clone())
        });
    &MODEL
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

#[allow(dead_code)]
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

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) enum ComputeKind {
    RealIndices,
    WordPixels,
}

// WebGPU guarantees 65,535 workgroups per axis. Both the shader and
// host dispatch use this same row pitch, independent of lattice width.
const LANES: u32 = 64;
#[allow(dead_code)]
pub(super) fn grid([w, h]: [u32; 2]) -> Result<[u32; 2], Box<dyn std::error::Error>> {
    const LIMIT: u32 = 65_535;
    let total = w
        .checked_mul(h)
        .filter(|&n| n > 0 && n <= u32::MAX / 4)
        .ok_or("WebGPU output must fit a nonempty 32-bit byte range")?;
    if u64::from(w.max(h) - 1) > pixelflow_ir::Fold::EXACT_BOUND {
        return Err("WebGPU lattice coordinates must be exact in f32".into());
    }
    let groups = total.div_ceil(LANES);
    let rows = groups.div_ceil(LIMIT);
    Ok([groups.div_ceil(rows), rows])
}

#[allow(dead_code)]
pub(super) fn compute(
    arena: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
    bindings: Wgsl<'_>,
    kind: ComputeKind,
) -> Result<String, Box<dyn std::error::Error>> {
    let [w, h] = extent;
    let [cols, _] = grid(extent)?;
    let total = w * h;
    let stride = cols * LANES;
    let mut declarations = String::new();
    for p in 0..bindings.planes.len() {
        use std::fmt::Write;
        writeln!(
            declarations,
            "@group(0) @binding({}) var<storage,read> plane{p}: array<u32>;",
            p + 3
        )?;
    }
    let (sort, ty, offset) = match kind {
        ComputeKind::RealIndices => (Sort::Real, "f32", "0.0"),
        ComputeKind::WordPixels => (Sort::Word, "u32", "0.5"),
    };
    let shader = sample(arena, root, bindings, sort)?;
    Ok(format!(
        "@group(0) @binding(0) var<storage,read_write> out: array<{ty}>;\n\
         @group(0) @binding(1) var<storage,read> args: array<f32>;\n\
         @group(0) @binding(2) var<storage,read> tables: array<u32>;\n\
         {declarations}@compute @workgroup_size({LANES}) fn collapse(@builtin(global_invocation_id) gid: vec3u) {{\n\
         let idx = gid.x + gid.y * {stride}u;\n\
         if (idx >= {total}u) {{ return; }}\n\
         let xy = vec2f(f32(idx % {w}u) + {offset}, f32(idx / {w}u) + {offset});\n\
         {}\n\
         out[idx] = {};\n\
         }}",
        shader.body, shader.value
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{
        OpKind,
        arena::{BufferDecl, BufferIdentity},
    };

    #[test]
    fn compute_real_uses_index_coordinates_and_f32_output() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let slot = a.declare_uniform(pixelflow_ir::Uniform::new(1.5).decl());
        let u = a.push_uniform(slot);
        let sum = a.push_binary(OpKind::Add, x, y);
        let root = a.push_binary(OpKind::Add, sum, u);
        let wgsl = compute(
            &a,
            root,
            [8, 4],
            Wgsl {
                tables: &[],
                planes: &[],
            },
            ComputeKind::RealIndices,
        )
        .unwrap();
        assert!(
            wgsl.contains("var<storage,read_write> out: array<f32>;"),
            "{wgsl}"
        );
        assert!(
            wgsl.contains("@compute @workgroup_size(64) fn collapse"),
            "{wgsl}"
        );
        assert!(wgsl.contains("if (idx >= 32u) { return; }"), "{wgsl}");
        assert!(wgsl.contains("f32(idx % 8u) + 0.0"), "{wgsl}");
        assert!(wgsl.contains("args[0u]"), "{wgsl}");
    }

    /// A word constant is printed as its bits, never as the float sharing
    /// them, and a table's word reaches an integer op without passing through
    /// `f32`, where a NaN payload may be canonicalized.
    #[test]
    fn a_word_never_passes_through_a_float() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let table = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        });
        let gathered = a.push_gather(table, x, y);
        let word = a.push_unary(OpKind::Bits, gathered);
        let one = a.push_lit(pixelflow_ir::Lit::Int(0x3f80_0000));
        let root = a.push_binary(OpKind::BitAnd, word, one);
        let wgsl = compute(
            &a,
            root,
            [4, 2],
            Wgsl {
                tables: &[(0, 8)],
                planes: &[],
            },
            ComputeKind::WordPixels,
        )
        .unwrap();
        assert!(wgsl.contains("1065353216u"), "{wgsl}");
        assert!(!wgsl.contains("bitcast<"), "{wgsl}");
    }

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

    /// WGSL has `countOneBits` for `Popcount`, while `UAddSat` still lowers to
    /// word arithmetic.
    #[test]
    fn wgsl_emits_native_popcount_and_lowers_uaddsat() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let word = a.push_unary(OpKind::TruncToInt, x);
        let bits = a.push_unary(OpKind::Popcount, word);
        let root = a.push_binary(OpKind::UAddSat, bits, word);
        let wgsl = compute(
            &a,
            root,
            [4, 2],
            Wgsl {
                tables: &[],
                planes: &[],
            },
            ComputeKind::WordPixels,
        )
        .unwrap();
        assert!(wgsl.contains("= countOneBits(v"), "{wgsl}");
        assert!(wgsl.contains("= min(v"), "{wgsl}");
        assert!(!wgsl.contains("addsat"), "{wgsl}");
        assert!(!wgsl.contains("bitcast<f32>"), "{wgsl}");
    }

    #[test]
    fn compute_word_uses_pixel_centers_tables_and_u32_output() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let table = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        });
        let gathered = a.push_gather(table, x, y);
        let root = a.push_unary(OpKind::TruncToInt, gathered);
        let wgsl = compute(
            &a,
            root,
            [5, 3],
            Wgsl {
                tables: &[(0, 8)],
                planes: &[],
            },
            ComputeKind::WordPixels,
        )
        .unwrap();
        assert!(
            wgsl.contains("var<storage,read_write> out: array<u32>;"),
            "{wgsl}"
        );
        assert!(wgsl.contains("if (idx >= 15u) { return; }"), "{wgsl}");
        assert!(wgsl.contains("f32(idx % 5u) + 0.5"), "{wgsl}");
        assert!(wgsl.contains("tables[0u + min(u32("), "{wgsl}");
        assert!(
            wgsl.contains("var<storage,read> tables: array<u32>;"),
            "{wgsl}"
        );
    }

    #[test]
    fn bound_and_open_tables_share_link_order() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let [left, right] = [7, 13].map(|width| {
            let slot = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width,
                height: 1,
            });
            a.push_gather(slot, x, y)
        });
        let root = a.push_binary(OpKind::Add, left, right);
        let source = compute(
            &a,
            root,
            [4_194_305, 1],
            Wgsl {
                tables: &[(0, 7), (0, 13)],
                planes: &[0],
            },
            ComputeKind::RealIndices,
        )
        .unwrap();
        assert!(source.contains("@binding(3) var<storage,read> plane0: array<u32>;"));
        assert!(source.contains("plane0[min(u32("));
        assert!(source.contains("tables[0u + min(u32("));
        assert!(source.contains("gid.x + gid.y * 2097216u"));
    }

    #[test]
    fn dispatch_covers_the_exact_half_open_domain() {
        for n in [
            1,
            63,
            64,
            65,
            65535 * 64,
            65535 * 64 + 1,
            1 << 24,
            (1 << 24) + 1,
        ] {
            let [x, y] = grid([n, 1]).unwrap();
            assert!(x <= 65535 && y <= 65535);
            assert!(x * y * LANES >= n && x * y * LANES < n + y * LANES);
        }
        for extent in [
            [0, 1],
            [1, 0],
            [1 << 22, 1 << 22],
            [(1 << 24) + 2, 1],
            [1, (1 << 24) + 2],
        ] {
            assert!(grid(extent).is_err());
        }
    }
}
