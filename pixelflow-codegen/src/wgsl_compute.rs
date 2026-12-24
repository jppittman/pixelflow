//! The compute shader a WebGPU lattice is tabulated by, and the grid it is
//! dispatched over. Apart from `webgpu`, which needs a browser, so that every
//! host checks the source it emits.
use crate::shader::{Sort, sample};
use crate::wgsl::{COST_VECTOR, Wgsl};
use pixelflow_ir::{ExprArena, ExprId};

#[must_use]
pub(crate) fn cost_model() -> &'static pixelflow_search::egraph::CostModel {
    static MODEL: std::sync::LazyLock<pixelflow_search::egraph::CostModel> =
        std::sync::LazyLock::new(|| {
            pixelflow_search::egraph::CostModel::from_platform_vector(COST_VECTOR)
        });
    &MODEL
}

#[derive(Clone, Copy)]
pub(super) enum ComputeKind {
    RealIndices,
    WordPixels,
    WordIndices,
}

// WebGPU guarantees 65,535 workgroups per axis. Both the shader and
// host dispatch use this same row pitch, independent of lattice width.
const LANES: u32 = 64;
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
        ComputeKind::WordIndices => (Sort::Word, "u32", "0.0"),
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
    fn packed_rows_sample_indices() {
        let decl = |height| BufferDecl {
            id: BufferIdentity::mint(),
            width: 1,
            height,
        };
        let product = pixelflow_ir::contraction::PackedRows::new(decl(3), decl(32)).unwrap();
        let mut arena = ExprArena::new();
        let root = arena.splice_term(product.kernel().term());
        let source = compute(
            &arena,
            root,
            [1, 3],
            Wgsl {
                tables: &[(0, 3), (3, 32)],
                planes: &[],
            },
            ComputeKind::WordIndices,
        )
        .unwrap();
        assert!(source.contains("f32(idx % 1u) + 0.0"));
        assert!(source.contains("out: array<u32>"));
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
