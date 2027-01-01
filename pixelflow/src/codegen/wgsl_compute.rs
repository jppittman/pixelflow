//! The compute shader a WebGPU lattice is tabulated by, and the grid it is
//! dispatched over. Apart from `webgpu`, which needs a browser, so that every
//! host checks the source it emits.
use crate::codegen::shader::{Sort, WideSpec, emit};
use crate::codegen::wgsl::{
    MIN_STORAGE_BUFFERS_PER_SHADER_STAGE, TableBindings, WgslBindings, WgslCaps, WgslOptions,
    WgslTarget,
};

#[derive(Clone, Copy)]
enum ComputeStore {
    Grid2D {
        extent: [u32; 2],
        rows_per_thread: u32,
    },
    Chunked1D {
        stride: u32,
        total: u32,
    },
}

impl WgslTarget for ComputeStore {
    fn emit_store(&self, [_col, row]: [&str; 2], value: &str) -> String {
        match *self {
            Self::Grid2D {
                extent: [w, h],
                rows_per_thread,
            } => {
                let py = if rows_per_thread == 1 {
                    "tg.y * 8u + (lane >> 3u)".to_owned()
                } else {
                    format!("(tg.y * 8u + (lane >> 3u)) * {rows_per_thread}u + ({row})")
                };
                format!(
                    "{{ let px = tg.x * 8u + (lane & 7u); let py = {py}; if (px < {w}u && py < {h}u) {{ out[py * {w}u + px] = {value}; }} }}"
                )
            }
            Self::Chunked1D { stride, total } => {
                format!(
                    "{{ let idx = tg.x * 64u + tg.y * {stride}u + lane; if (idx < {total}u) {{ out[idx] = {value}; }} }}"
                )
            }
        }
    }
}
use crate::ir::kind::OpKind;
use crate::ir::{ExprArena, ExprId, LatticeShape, Lit};

/// Number of vertically adjacent samples evaluated per thread when multi-row runs are active.
pub(crate) const RUN_ROWS: u32 = 4;

/// Feature bit for WebGPU `shader-f16` (`enable f16;`), shared across the `webgpu` WASI bridge.
pub(crate) const CAP_SHADER_F16: u32 = 1 << 0;

/// Feature bit for WebGPU `subgroups` (`enable subgroups;`), shared across the `webgpu` WASI bridge.
pub(crate) const CAP_SUBGROUPS: u32 = 1 << 1;

/// Decode capabilities reported across the `webgpu` WASI bridge.
///
/// Fails loudly if `max_storage_buffers` is below WebGPU's guaranteed minimum
/// (`8`), rather than silently clamping an invalid host reply.
pub(crate) fn decode_device_caps(
    feature_bits: u32,
    max_storage_buffers: u32,
) -> Result<WgslCaps, Box<dyn std::error::Error>> {
    if max_storage_buffers < MIN_STORAGE_BUFFERS_PER_SHADER_STAGE {
        return Err(format!(
            "invalid WebGPU maxStorageBuffersPerShaderStage: {max_storage_buffers} \
             (minimum is {MIN_STORAGE_BUFFERS_PER_SHADER_STAGE})"
        )
        .into());
    }
    Ok(WgslCaps {
        shader_f16: (feature_bits & CAP_SHADER_F16) != 0,
        subgroups: (feature_bits & CAP_SUBGROUPS) != 0,
        max_storage_buffers_per_shader_stage: max_storage_buffers,
    })
}

/// Number of vertically adjacent samples each 2D compute invocation evaluates.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum VerticalRuns {
    /// One sample per invocation.
    #[default]
    Single,
    /// Four (`RUN_ROWS`) vertically adjacent samples per invocation when the 2D
    /// lattice height is a multiple of 4. Unlike Metal's cost-modeled
    /// `Grid::Runs`, this lifts only the scalar `x` coordinate out of the loop;
    /// hoisting any further x-only work inside `shader.body` relies on the GPU
    /// shader compiler.
    Multi,
}

#[must_use]
pub(crate) fn cost_model() -> &'static crate::search::egraph::CostModel {
    &crate::codegen::wgsl::search_model().costs
}

#[derive(Clone, Copy)]
pub(super) enum ComputeKind {
    RealIndices,
    WordPixels,
    WordIndices,
}

// WebGPU guarantees 65,535 workgroups per axis and >= 256 invocations per
// workgroup. 2D lattices dispatch 8x8 workgroups (zero integer div/mod);
// 1D extents (width == 1 or height == 1) and extreme extents exceeding the
// 2D workgroup limit use 1D-chunked 64-lane workgroups so lane occupancy stays
// 100% and tight half-open bounds hold across all representable domains.
const LANES: u32 = 64;
const WORKGROUP_2D_X: u32 = 8;
const WORKGROUP_2D_Y: u32 = 8;
const MAX_WORKGROUPS_PER_DIM: u32 = 65_535;

/// Resolved compute dispatch geometry shared between WGSL emission and host launch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DispatchGrid {
    /// 2D `@workgroup_size(8, 8)` dispatch with zero integer div/mod.
    Grid2D {
        /// `[x, y]` workgroup counts passed to `dispatchWorkgroups`.
        workgroups: [u32; 2],
        /// Rows evaluated per invocation (`1` or [`RUN_ROWS`]).
        rows_per_thread: u32,
        /// Active invocation rows (`height / rows_per_thread`).
        thread_rows: u32,
    },
    /// 1D-chunked `@workgroup_size(64)` dispatch.
    Chunked1D {
        /// `[cols, rows]` workgroup counts passed to `dispatchWorkgroups`.
        workgroups: [u32; 2],
        /// Linear invocation stride between Y chunks (`cols * 64`).
        stride: u32,
        /// Total output elements (`width * height`).
        total: u32,
    },
}

impl DispatchGrid {
    /// `[cols, rows]` workgroup counts for `dispatchWorkgroups`.
    #[must_use]
    pub(super) const fn workgroups(self) -> [u32; 2] {
        match self {
            Self::Grid2D { workgroups, .. } | Self::Chunked1D { workgroups, .. } => workgroups,
        }
    }
}

/// Plan the dispatch geometry shared by [`ComputeSpec::emit`] and host submission.
pub(super) fn plan_grid(
    [w, h]: [u32; 2],
    runs: VerticalRuns,
) -> Result<DispatchGrid, Box<dyn std::error::Error>> {
    let total = w
        .checked_mul(h)
        .filter(|&n| n > 0 && n <= u32::MAX / 4)
        .ok_or("WebGPU output must fit a nonempty 32-bit byte range")?;
    if u64::from(w.max(h) - 1) > crate::ir::Fold::EXACT_BOUND {
        return Err("WebGPU lattice coordinates must be exact in f32".into());
    }

    if w > 1 && h > 1 {
        let rows_per_thread = match runs {
            VerticalRuns::Single => 1,
            VerticalRuns::Multi if h.is_multiple_of(RUN_ROWS) => RUN_ROWS,
            VerticalRuns::Multi => 1,
        };
        let thread_rows = h / rows_per_thread;
        let wg_x = w.div_ceil(WORKGROUP_2D_X);
        let wg_y = thread_rows.div_ceil(WORKGROUP_2D_Y);
        if wg_x <= MAX_WORKGROUPS_PER_DIM && wg_y <= MAX_WORKGROUPS_PER_DIM {
            return Ok(DispatchGrid::Grid2D {
                workgroups: [wg_x, wg_y],
                rows_per_thread,
                thread_rows,
            });
        }
    }

    let groups = total.div_ceil(LANES);
    let rows = groups.div_ceil(MAX_WORKGROUPS_PER_DIM);
    let cols = groups.div_ceil(rows);
    Ok(DispatchGrid::Chunked1D {
        workgroups: [cols, rows],
        stride: cols * LANES,
        total,
    })
}

#[cfg(test)]
pub(super) fn grid(extent: [u32; 2]) -> Result<[u32; 2], Box<dyn std::error::Error>> {
    Ok(plan_grid(extent, VerticalRuns::Single)?.workgroups())
}

#[derive(Clone, Copy)]
pub(super) struct ComputeSpec<'a> {
    pub(super) extent: [u32; 2],
    pub(super) bindings: TableBindings<'a>,
    pub(super) kind: ComputeKind,
    pub(super) options: WgslOptions,
    pub(super) runs: VerticalRuns,
}

impl ComputeSpec<'_> {
    pub(super) fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let [w, h] = self.extent;
        let dispatch = plan_grid(self.extent, self.runs)?;
        let mut declarations = String::new();
        for p in 0..self.bindings.planes.len() {
            use std::fmt::Write;
            writeln!(
                declarations,
                "@group(0) @binding({}) var<storage,read> plane{p}: array<u32>;",
                p + 3
            )?;
        }
        let (sort, ty, center_offset) = match self.kind {
            ComputeKind::RealIndices => (Sort::Real, "f32", None),
            ComputeKind::WordIndices => (Sort::Word, "u32", None),
            ComputeKind::WordPixels => (Sort::Word, "u32", Some(0.5f32)),
        };
        let store = match dispatch {
            DispatchGrid::Grid2D {
                rows_per_thread, ..
            } => ComputeStore::Grid2D {
                extent: [w, h],
                rows_per_thread,
            },
            DispatchGrid::Chunked1D { stride, total, .. } => {
                ComputeStore::Chunked1D { stride, total }
            }
        };
        let dialect = WgslBindings::with_store(self.bindings, arena, store);
        let storage_bindings =
            self.bindings.planes.len() + if dialect.args.is_storage() { 3 } else { 2 };
        self.options
            .caps
            .validate_storage_bindings(storage_bindings)?;
        let directives = self.options.caps.directives();
        let args_decl = dialect.args.declaration(1);

        // Contramap `(X, Y)` onto the linear 64-lane vector `Var(0) ∈ 0..64`
        // (plus `Var(1) ∈ 0..rows` for multi-row sweeps) so `Selection` runs
        // WebGPU as a regular 64-lane linear ISA with `8×8` tile sampling.
        let mut mapped = arena.clone();
        let tg_base = u64::try_from(mapped.uniforms().len()).expect("wgsl uniform overflow");
        let tgx_id = mapped.declare_uniform(crate::ir::arena::UniformDecl {
            id: crate::ir::arena::UniformIdentity::mint(),
            default: None,
        });
        let tgy_id = mapped.declare_uniform(crate::ir::arena::UniformDecl {
            id: crate::ir::arena::UniformIdentity::mint(),
            default: None,
        });
        let tgx = mapped.push_uniform(tgx_id);
        let tgy = mapped.push_uniform(tgy_id);
        let var_lane = mapped.push_var(0);
        let (mut px, mut py, per_tg_shape, preamble) = match dispatch {
            DispatchGrid::Grid2D {
                rows_per_thread, ..
            } => {
                let xi = mapped.push_unary(OpKind::TruncToInt, var_lane);
                let mask = mapped.push_lit(Lit::Int((WORKGROUP_2D_X - 1) as i32));
                let shift = mapped.push_lit(Lit::Real(3.0));
                let lx_i = mapped.push_binary(OpKind::BitAnd, xi, mask);
                let ly_i = mapped.push_binary(OpKind::Shr, xi, shift);
                let lx = mapped.push_unary(OpKind::IntToFloat, lx_i);
                let ly = mapped.push_unary(OpKind::IntToFloat, ly_i);
                let x_coord = mapped.push_binary(OpKind::Add, tgx, lx);
                let y_coord = if rows_per_thread == 1 {
                    mapped.push_binary(OpKind::Add, tgy, ly)
                } else {
                    let y_group = mapped.push_binary(OpKind::Add, tgy, ly);
                    let scale = mapped.push_lit(Lit::Real(rows_per_thread as f32));
                    let y_base = mapped.push_binary(OpKind::Mul, y_group, scale);
                    let var_row = mapped.push_var(1);
                    mapped.push_binary(OpKind::Add, y_base, var_row)
                };
                let pre = format!(
                    "let xy = vec2f(f32(tg.x * {WORKGROUP_2D_X}u), f32(tg.y * {WORKGROUP_2D_Y}u));\n"
                );
                (
                    x_coord,
                    y_coord,
                    LatticeShape::new([LANES, rows_per_thread]),
                    pre,
                )
            }
            DispatchGrid::Chunked1D { stride, .. } => {
                let idx = mapped.push_binary(OpKind::Add, tgx, var_lane);
                let (x_coord, y_coord) = if h == 1 {
                    (idx, mapped.push_lit(Lit::Real(0.0)))
                } else if w == 1 {
                    (mapped.push_lit(Lit::Real(0.0)), idx)
                } else {
                    let wf = mapped.push_lit(Lit::Real(w as f32));
                    let div = mapped.push_binary(OpKind::Div, idx, wf);
                    let row = mapped.push_unary(OpKind::Floor, div);
                    let row_w = mapped.push_binary(OpKind::Mul, row, wf);
                    let col = mapped.push_binary(OpKind::Sub, idx, row_w);
                    (col, row)
                };
                let pre =
                    format!("let xy = vec2f(f32(tg.x * {LANES}u + tg.y * {stride}u), 0.0);\n");
                (x_coord, y_coord, LatticeShape::new([LANES, 1]), pre)
            }
        };
        if let Some(half) = center_offset {
            let h_lit = mapped.push_lit(Lit::Real(half));
            px = mapped.push_binary(OpKind::Add, px, h_lit);
            py = mapped.push_binary(OpKind::Add, py, h_lit);
        }
        let mapped_root = mapped.substitute_vars_with(root, &[(0, px), (1, py)]);

        let lanes = core::num::NonZeroU32::new(LANES).expect("nonzero lanes");
        let super::shader::Module { definitions, body } = emit(
            mapped.term(mapped_root),
            WideSpec {
                shape: per_tg_shape,
                lanes,
                tg_base,
                want: sort,
                product: false,
            },
            dialect,
        )?;
        let header = format!(
            "{directives}@group(0) @binding(0) var<storage,read_write> out: array<{ty}>;\n\
             {args_decl}\n\
             @group(0) @binding(2) var<storage,read> tables: array<u32>;\n\
             {declarations}"
        );
        Ok(format!(
            "{header}{definitions}@compute @workgroup_size({LANES}) \
             fn collapse(@builtin(workgroup_id) tg: vec3u, @builtin(local_invocation_index) lane: u32) {{\n\
             {preamble}{body}\n\
             }}"
        ))
    }
}

#[cfg(test)]
pub(super) fn compute(
    arena: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
    bindings: TableBindings<'_>,
    kind: ComputeKind,
) -> Result<String, Box<dyn std::error::Error>> {
    ComputeSpec {
        extent,
        bindings,
        kind,
        options: WgslOptions::default(),
        runs: VerticalRuns::Single,
    }
    .emit(arena, root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::wgsl::MAX_UNIFORM_FLOATS;
    use crate::ir::{
        OpKind,
        arena::{BufferDecl, BufferIdentity},
    };

    #[test]
    fn compute_real_uses_index_coordinates_and_f32_output() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let slot = a.declare_uniform(crate::ir::Uniform::new(1.5).decl());
        let u = a.push_uniform(slot);
        let sum = a.push_binary(OpKind::Add, x, y);
        let root = a.push_binary(OpKind::Add, sum, u);
        let wgsl = compute(
            &a,
            root,
            [8, 4],
            TableBindings {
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
            wgsl.contains("@group(0) @binding(1) var<uniform> args: array<vec4f, 1>;"),
            "{wgsl}"
        );
        assert!(
            wgsl.contains("@compute @workgroup_size(64) fn collapse"),
            "{wgsl}"
        );
        assert!(wgsl.contains("f32(lane)"), "{wgsl}");
        assert!(wgsl.contains("if (px < 8u && py < 4u)"), "{wgsl}");
        assert!(wgsl.contains("out[py * 8u + px] ="), "{wgsl}");
        assert!(wgsl.contains("args[0u][0u]"), "{wgsl}");
        assert!(!wgsl.contains("idx %"), "{wgsl}");
        assert!(!wgsl.contains("idx /"), "{wgsl}");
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
        let one = a.push_lit(crate::ir::Lit::Int(0x3f80_0000));
        let root = a.push_binary(OpKind::BitAnd, word, one);
        let wgsl = compute(
            &a,
            root,
            [4, 2],
            TableBindings {
                tables: &[(0, 8)],
                planes: &[],
            },
            ComputeKind::WordPixels,
        )
        .unwrap();
        assert!(wgsl.contains("1065353216u"), "{wgsl}");
        assert!(!wgsl.contains("bitcast<f32>"), "{wgsl}");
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
            TableBindings {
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
        let product = crate::ir::contraction::PackedRows::new(decl(3), decl(32)).unwrap();
        let mut arena = ExprArena::new();
        let root = arena.splice_term(product.kernel().term());
        let source = compute(
            &arena,
            root,
            [1, 3],
            TableBindings {
                tables: &[(0, 3), (3, 32)],
                planes: &[],
            },
            ComputeKind::WordIndices,
        )
        .unwrap();
        assert!(source.contains("@compute @workgroup_size(64) fn collapse"));
        assert!(source.contains("f32(lane)"));
        assert!(source.contains("out: array<u32>"));
        assert!(!source.contains("idx %"));
        assert!(!source.contains("idx /"));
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
            TableBindings {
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
        assert!(wgsl.contains("if (px < 5u && py < 3u)"), "{wgsl}");
        assert!(wgsl.contains("0x1.000000p-1f"), "{wgsl}");
        assert!(wgsl.contains("out[py * 5u + px] ="), "{wgsl}");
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
            TableBindings {
                tables: &[(0, 7), (0, 13)],
                planes: &[0],
            },
            ComputeKind::RealIndices,
        )
        .unwrap();
        assert!(source.contains("@binding(3) var<storage,read> plane0: array<u32>;"));
        assert!(source.contains("plane0[min(u32("));
        assert!(source.contains("tables[0u + min(u32("));
        assert!(source.contains("tg.x * 64u + tg.y * 2097216u"));
        assert!(source.contains("f32(lane)"));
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
        for [w, h] in [[2, 2], [5, 3], [8, 8], [9, 17], [960, 540], [524_280, 2]] {
            let [x, y] = grid([w, h]).unwrap();
            assert!(x <= 65535 && y <= 65535);
            assert!(x * WORKGROUP_2D_X >= w && x * WORKGROUP_2D_X < w + WORKGROUP_2D_X);
            assert!(y * WORKGROUP_2D_Y >= h && y * WORKGROUP_2D_Y < h + WORKGROUP_2D_Y);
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

    #[test]
    fn grid_and_compute_agree_across_2d_limits_and_1d_fallback() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let root = a.push_binary(OpKind::Add, x, y);

        // Exact 2D maximum width (65,535 * 8 = 524,280): stays 2D with zero div/mod.
        let at_limit = [MAX_WORKGROUPS_PER_DIM * WORKGROUP_2D_X, 2];
        assert_eq!(
            plan_grid(at_limit, VerticalRuns::Single).unwrap(),
            DispatchGrid::Grid2D {
                workgroups: [MAX_WORKGROUPS_PER_DIM, 1],
                rows_per_thread: 1,
                thread_rows: 2,
            }
        );
        let wgsl_2d = compute(
            &a,
            root,
            at_limit,
            TableBindings {
                tables: &[],
                planes: &[],
            },
            ComputeKind::RealIndices,
        )
        .unwrap();
        assert!(wgsl_2d.contains("@workgroup_size(64)"), "{wgsl_2d}");
        assert!(wgsl_2d.contains("lane & 7u"), "{wgsl_2d}");
        assert!(!wgsl_2d.contains("idx %"), "{wgsl_2d}");

        // One element wider than 2D limit: falls back to 1D-chunked dispatch.
        let past_limit = [MAX_WORKGROUPS_PER_DIM * WORKGROUP_2D_X + 1, 2];
        let planned = plan_grid(past_limit, VerticalRuns::Single).unwrap();
        let DispatchGrid::Chunked1D {
            workgroups,
            stride,
            total,
        } = planned
        else {
            panic!("expected 1D-chunked fallback for {past_limit:?}, got {planned:?}");
        };
        assert_eq!(workgroups, grid(past_limit).unwrap());
        assert_eq!(total, past_limit[0] * past_limit[1]);
        let wgsl_1d = compute(
            &a,
            root,
            past_limit,
            TableBindings {
                tables: &[],
                planes: &[],
            },
            ComputeKind::RealIndices,
        )
        .unwrap();
        assert!(wgsl_1d.contains("@workgroup_size(64)"), "{wgsl_1d}");
        assert!(
            wgsl_1d.contains(&format!("tg.x * 64u + tg.y * {stride}u")),
            "{wgsl_1d}"
        );
        assert!(wgsl_1d.contains("floor("), "{wgsl_1d}");

        // Tall 2D extent past single-row Y limit fits 2D under 4-row vertical runs.
        let tall = [2, MAX_WORKGROUPS_PER_DIM * WORKGROUP_2D_Y + RUN_ROWS];
        assert!(matches!(
            plan_grid(tall, VerticalRuns::Single).unwrap(),
            DispatchGrid::Chunked1D { .. }
        ));
        assert_eq!(
            plan_grid(tall, VerticalRuns::Multi).unwrap(),
            DispatchGrid::Grid2D {
                workgroups: [1, (tall[1] / RUN_ROWS).div_ceil(WORKGROUP_2D_Y)],
                rows_per_thread: RUN_ROWS,
                thread_rows: tall[1] / RUN_ROWS,
            }
        );
    }

    #[test]
    fn multi_row_vertical_runs_hoist_x_and_fallback_when_height_not_divisible() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let sum = a.push_binary(OpKind::Add, x, y);
        let root = a.push_unary(OpKind::TruncToInt, sum);

        assert_eq!(
            plan_grid([960, 540], VerticalRuns::Multi).unwrap(),
            DispatchGrid::Grid2D {
                workgroups: [120, 17],
                rows_per_thread: RUN_ROWS,
                thread_rows: 135,
            }
        );
        let wgsl = ComputeSpec {
            extent: [960, 540],
            bindings: TableBindings {
                tables: &[],
                planes: &[],
            },
            kind: ComputeKind::WordPixels,
            options: WgslOptions::default(),
            runs: VerticalRuns::Multi,
        }
        .emit(&a, root)
        .unwrap();
        assert!(wgsl.contains("@workgroup_size(64)"), "{wgsl}");
        assert!(wgsl.contains("if (px < 960u && py < 540u)"), "{wgsl}");
        assert!(wgsl.contains("loop {"), "{wgsl}");
        assert!(wgsl.contains(">= 4u) { break; }"), "{wgsl}");
        assert!(wgsl.contains("out[py * 960u + px] ="), "{wgsl}");

        // Non-multiple-of-4 height falls back cleanly to single-row 2D without a run loop.
        assert_eq!(
            plan_grid([8, 5], VerticalRuns::Multi).unwrap(),
            DispatchGrid::Grid2D {
                workgroups: [1, 1],
                rows_per_thread: 1,
                thread_rows: 5,
            }
        );
        let single_fallback = ComputeSpec {
            extent: [8, 5],
            bindings: TableBindings {
                tables: &[],
                planes: &[],
            },
            kind: ComputeKind::WordPixels,
            options: WgslOptions::default(),
            runs: VerticalRuns::Multi,
        }
        .emit(&a, root)
        .unwrap();
        assert!(!single_fallback.contains("loop {"), "{single_fallback}");
        assert!(
            single_fallback.contains("if (px < 8u && py < 5u)"),
            "{single_fallback}"
        );
    }

    /// Independent dispatch oracle: simulate every invocation in the planned grid
    /// and verify every `(x, y)` in `[0, w) x [0, h)` writes `out[y * w + x]` once.
    #[test]
    fn dispatch_oracle_visits_every_lattice_coordinate_exactly_once() {
        let cases = [
            ([1, 1], VerticalRuns::Single),
            ([1, 3], VerticalRuns::Single),
            ([1, 65], VerticalRuns::Multi),
            ([63, 1], VerticalRuns::Single),
            ([64, 1], VerticalRuns::Multi),
            ([65, 1], VerticalRuns::Single),
            ([2, 2], VerticalRuns::Single),
            ([5, 3], VerticalRuns::Single),
            ([5, 3], VerticalRuns::Multi),
            ([8, 4], VerticalRuns::Single),
            ([8, 4], VerticalRuns::Multi),
            ([17, 16], VerticalRuns::Single),
            ([17, 16], VerticalRuns::Multi),
            ([33, 20], VerticalRuns::Multi),
            ([19, 13], VerticalRuns::Multi),
        ];

        for ([w, h], runs) in cases {
            let total = (w * h) as usize;
            let mut visited = vec![0u32; total];
            let mut coords = vec![(u32::MAX, u32::MAX); total];
            match plan_grid([w, h], runs).unwrap() {
                DispatchGrid::Grid2D {
                    workgroups: [wg_x, wg_y],
                    rows_per_thread,
                    thread_rows,
                } => {
                    assert!(wg_x <= MAX_WORKGROUPS_PER_DIM && wg_y <= MAX_WORKGROUPS_PER_DIM);
                    for gy in 0..(wg_y * WORKGROUP_2D_Y) {
                        for gx in 0..(wg_x * WORKGROUP_2D_X) {
                            if gx >= w || gy >= thread_rows {
                                continue;
                            }
                            let base_y = gy * rows_per_thread;
                            for row in 0..rows_per_thread {
                                let y = base_y + row;
                                let idx = (y * w + gx) as usize;
                                visited[idx] += 1;
                                coords[idx] = (gx, y);
                            }
                        }
                    }
                }
                DispatchGrid::Chunked1D {
                    workgroups: [cols, rows],
                    stride,
                    total: planned_total,
                } => {
                    assert_eq!(planned_total as usize, total);
                    assert!(cols <= MAX_WORKGROUPS_PER_DIM && rows <= MAX_WORKGROUPS_PER_DIM);
                    for gy in 0..rows {
                        for gx in 0..(cols * LANES) {
                            let idx = gx + gy * stride;
                            if idx >= planned_total {
                                continue;
                            }
                            let (x, y) = if h == 1 {
                                (idx, 0)
                            } else if w == 1 {
                                (0, idx)
                            } else {
                                (idx % w, idx / w)
                            };
                            let slot = idx as usize;
                            visited[slot] += 1;
                            coords[slot] = (x, y);
                        }
                    }
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) as usize;
                    assert_eq!(
                        visited[idx], 1,
                        "extent [{w}, {h}] {runs:?}: wrong visit count at ({x}, {y})"
                    );
                    assert_eq!(
                        coords[idx],
                        (x, y),
                        "extent [{w}, {h}] {runs:?}: wrong coordinate at index {idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn compute_packs_uniforms_falls_back_to_storage_and_emits_cap_directives() {
        let mut a = ExprArena::new();
        let mut acc = a.push_var(0);
        for i in 0..6 {
            let slot = a.declare_uniform(crate::ir::Uniform::new(i as f32).decl());
            let u = a.push_uniform(slot);
            acc = a.push_binary(OpKind::Add, acc, u);
        }
        let caps = decode_device_caps(CAP_SHADER_F16 | CAP_SUBGROUPS, 16).unwrap();
        assert!(caps.shader_f16 && caps.subgroups);
        assert_eq!(caps.max_storage_buffers_per_shader_stage, 16);
        // Host reports below WebGPU's guaranteed minimum of 8 fail loudly.
        assert!(decode_device_caps(0, 7).is_err());
        assert!(decode_device_caps(CAP_SUBGROUPS, 0).is_err());

        let wgsl = ComputeSpec {
            extent: [16, 8],
            bindings: TableBindings {
                tables: &[],
                planes: &[],
            },
            kind: ComputeKind::RealIndices,
            options: WgslOptions { caps },
            runs: VerticalRuns::Multi,
        }
        .emit(&a, acc)
        .unwrap();
        assert!(
            wgsl.starts_with(
                "enable f16;\nenable subgroups;\n@group(0) @binding(0) var<storage,read_write>"
            ),
            "{wgsl}"
        );
        assert!(
            wgsl.contains("@group(0) @binding(1) var<uniform> args: array<vec4f, 2>;"),
            "{wgsl}"
        );
        assert!(wgsl.contains("args[0u][3u]"), "{wgsl}");
        assert!(wgsl.contains("args[1u][1u]"), "{wgsl}");

        // Exceeding negotiated storage-buffer capacity fails loudly at emission time.
        let too_many_planes = [0, 1, 2, 3, 4, 5, 6];
        let mut planes_arena = ExprArena::new();
        let px = planes_arena.push_var(0);
        let py = planes_arena.push_var(1);
        let mut psum = px;
        for _ in 0..too_many_planes.len() {
            let slot = planes_arena.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 4,
                height: 2,
            });
            let g = planes_arena.push_gather(slot, px, py);
            psum = planes_arena.push_binary(OpKind::Add, psum, g);
        }
        let plane_tables = [(0, 8); 7];
        assert!(
            ComputeSpec {
                extent: [4, 2],
                bindings: TableBindings {
                    tables: &plane_tables,
                    planes: &too_many_planes,
                },
                kind: ComputeKind::RealIndices,
                options: WgslOptions::default(), // limit = 8; 7 planes + out + tables = 9 > 8
                runs: VerticalRuns::Single,
            }
            .emit(&planes_arena, psum)
            .is_err()
        );
        assert!(
            ComputeSpec {
                extent: [4, 2],
                bindings: TableBindings {
                    tables: &plane_tables,
                    planes: &too_many_planes,
                },
                kind: ComputeKind::RealIndices,
                options: WgslOptions { caps }, // limit = 16; 7 + 2 = 9 <= 16
                runs: VerticalRuns::Single,
            }
            .emit(&planes_arena, psum)
            .is_ok()
        );

        // Over 64 KiB of scalar uniforms falls back to read-only storage.
        let mut large = ExprArena::new();
        let x = large.push_var(0);
        let mut last = None;
        for _ in 0..=MAX_UNIFORM_FLOATS {
            last = Some(large.declare_uniform(crate::ir::Uniform::new(1.0).decl()));
        }
        let u = large.push_uniform(last.unwrap());
        let root = large.push_binary(OpKind::Add, x, u);
        let overflow = compute(
            &large,
            root,
            [8, 4],
            TableBindings {
                tables: &[],
                planes: &[],
            },
            ComputeKind::RealIndices,
        )
        .unwrap();
        assert!(
            overflow.contains("@group(0) @binding(1) var<storage,read> args: array<f32>;"),
            "{overflow}"
        );
        assert!(
            overflow.contains(&format!("args[{MAX_UNIFORM_FLOATS}u]")),
            "{overflow}"
        );
    }

    #[test]
    fn multi_row_runs_preserve_nested_guards_and_fold_loops_with_balanced_braces() {
        use crate::ir::fold::{Binder, Bound, Monoid};
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let binder = Binder::from_slot(0).unwrap();
        let i = a.push_var(binder.var());
        let step = a.push_binary(OpKind::Add, i, x);
        let sum = a.push_monoid_fold((Monoid::SUM, binder), [Bound::Lit(0), Bound::Lit(8)], step);
        let cond = a.push_binary(OpKind::Gt, x, y);
        let root = a.push_ternary(OpKind::If, cond, sum, y);
        let wgsl = ComputeSpec {
            extent: [16, 8],
            bindings: TableBindings {
                tables: &[],
                planes: &[],
            },
            kind: ComputeKind::RealIndices,
            options: WgslOptions::default(),
            runs: VerticalRuns::Multi,
        }
        .emit(&a, root)
        .unwrap();

        let opens = wgsl.matches('{').count();
        let closes = wgsl.matches('}').count();
        assert_eq!(opens, closes, "unbalanced braces:\n{wgsl}");
        // Both the 4-row vertical sweep and the hoisted 0..8 fold emit `loop {`.
        assert_eq!(wgsl.matches("loop {").count(), 2, "{wgsl}");
        assert!(wgsl.contains(">= 4u) { break; }"), "{wgsl}");
        assert!(wgsl.contains("0x1.000000p3f"), "{wgsl}");
    }

    #[test]
    fn wgsl_emits_native_dot4_packed_for_idot_and_udot() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let w1 = a.push_unary(OpKind::TruncToInt, x);
        let w2 = a.push_unary(OpKind::TruncToInt, y);
        let zero = a.push_lit(Lit::Int(0));
        let idot = a.push_ternary(OpKind::IDot, zero, w1, w2);
        let udot = a.push_ternary(OpKind::UDot, idot, w1, w2);
        let wgsl = compute(
            &a,
            udot,
            [16, 8],
            TableBindings {
                tables: &[],
                planes: &[],
            },
            ComputeKind::WordIndices,
        )
        .unwrap();
        assert!(wgsl.contains("dot4I8Packed("), "{wgsl}");
        assert!(wgsl.contains("dot4U8Packed("), "{wgsl}");
    }
}
