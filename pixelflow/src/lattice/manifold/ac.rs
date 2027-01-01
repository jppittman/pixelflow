//! Ashenhurst-Curtis axis factorization and fixed cacheline-strip execution.
//!
//! Any 2D kernel `f(x, y)` factors by axis variance into:
//! - 1D `Y`-only factors `g_j(y)` evaluated once per row in fixed `[Y_CHUNK, 1]`
//!   chunks (`16` elements = 1 cache line, a multiple of every SIMD width),
//! - 1D `X`-only factors `k_i(x)` evaluated once per column strip across a tile
//!   of rows in fixed `[STRIP_W, 1]` chunks (`64` elements = 4 cache lines),
//! - a combiner `h(x, y, k_i, g_j)` evaluated in fixed `[STRIP_W, 1]` strips
//!   reading `g_j[r]` as loop-invariant uniforms and `k_i[0..STRIP_W]` via
//!   `LoadContiguous` vector loads.
//!
//! Whether factoring `X` or `Y` pays off is decided by contracting the kernel's
//! [`OperationMatrix`](crate::ir::operations::OperationMatrix) against the
//! platform cost vector and comparing visit vectors `vᵀ M w`.
//!
//! Every compiled piece has a fixed cacheline-aligned width (`64` or `16`), so:
//! - the call ABI stays `fn(ctx, out)` with no runtime loop bounds,
//! - resizing `(W, H)` recompiles nothing (every piece hits the global JIT cache),
//! - uneven strip tails render into a 256-byte stack scratch buffer and copy
//!   the live prefix, with zero heap allocations on the hot path.

use super::DiscreteParam;
use crate::IndexRange;
use crate::codegen::emit::{CallContext, CompiledKernel};
use crate::codegen::jit_cache;
use crate::ir::arena::{BufferDecl, BufferId, ExprArena, ExprId, UniformDecl, UniformId};
use crate::ir::key::Canonical;
use crate::ir::{ExprData, Kernel, LatticeShape, Lit, OpKind, SideTable, Uniform, Variance};
use crate::search::egraph::CostFunction;
use alloc::sync::Arc;
use alloc::vec::Vec;

/// Fixed cacheline-aligned inner-axis strip width (64 elements = 256 bytes =
/// 4 cache lines; an exact multiple of 4, 8, and 16 SIMD lanes).
pub(crate) const STRIP_W: u32 = 64;

/// Fixed cacheline-aligned outer-axis chunk height for `Y`-only factors and
/// L1-resident vertical tiling (16 elements = 64 bytes = 1 cache line).
pub(crate) const Y_CHUNK: u32 = 16;

/// Maximum number of axis-cut factors per axis so L1 stack working sets stay
/// small and bounded.
const MAX_FACTORS: usize = 8;

const INLINE_SLOTS: usize = 16;

/// Compiled 1D factor kernel for either `X`-only (`[STRIP_W, 1]`) or `Y`-only
/// (`[Y_CHUNK, 1]`).
pub(crate) struct AxisFactor {
    pub(crate) code: Arc<CompiledKernel>,
    origin_slot: Option<usize>,
    /// `(factor_uniform_slot, outer_uniform_slot)`.
    uniform_map: Vec<(usize, usize)>,
    /// `outer_buffer_slot` in factor buffer slot order.
    buffer_map: Vec<usize>,
    uniform_len: usize,
}

impl AxisFactor {
    unsafe fn run(&self, call: FactorCall<'_>, scratch: &mut FactorScratch<'_>) {
        for &(dst, src) in &self.uniform_map {
            scratch.uniforms[dst] = call.args.uniforms[src];
        }
        if let Some(slot) = self.origin_slot {
            scratch.uniforms[slot] = call.origin;
        }
        for (dst, &src) in self.buffer_map.iter().enumerate() {
            // SAFETY: `src` is a valid outer buffer slot in `call.args.tables`.
            scratch.tables[dst] = unsafe { *call.args.tables.add(src) };
        }
        let ctx = CallContext {
            tables: scratch.tables.as_ptr(),
            uniforms: scratch.uniforms.as_ptr(),
        };
        // SAFETY: caller ensures `call.out` holds `STRIP_W` or `Y_CHUNK` writable f32s.
        unsafe { self.code.call_tables(ctx, call.out) };
    }
}

/// Which backing pointer feeds one buffer slot of the combiner kernel.
#[derive(Clone, Copy)]
enum CombinerBuffer {
    Outer(usize),
    XFactor(usize),
}

/// AC-factored fixed-strip execution plan for a 2D kernel.
pub(crate) struct StripPlan {
    combiner: Arc<CompiledKernel>,
    comb_uniform_len: usize,
    comb_x0: Option<usize>,
    comb_y0: Option<usize>,
    /// `(combiner_uniform_slot, outer_uniform_slot)`.
    comb_uniform_map: Vec<(usize, usize)>,
    /// `(combiner_uniform_slot, y_factor_index)`.
    comb_y_slots: Vec<(usize, usize)>,
    comb_buffers: Vec<CombinerBuffer>,
    x_factors: Vec<AxisFactor>,
    y_factors: Vec<AxisFactor>,
}

/// Caller inputs supplied to [`StripPlan::execute`].
#[derive(Clone, Copy)]
pub(crate) struct StripArgs<'a> {
    pub(crate) uniforms: &'a [f32],
    pub(crate) tables: *const *const f32,
}

#[derive(Clone, Copy)]
struct StripCall<'a> {
    args: StripArgs<'a>,
    range: IndexRange,
    out: *mut f32,
}

#[derive(Clone, Copy)]
struct FactorCall<'a> {
    args: StripArgs<'a>,
    origin: f32,
    out: *mut f32,
}

struct FactorScratch<'a> {
    uniforms: &'a mut [f32],
    tables: &'a mut [*const f32],
}

struct Workspace<'a> {
    comb_u: &'a mut [f32],
    comb_t: &'a mut [*const f32],
    factor: FactorScratch<'a>,
    x_bufs: &'a mut [[f32; STRIP_W as usize]],
    y_bufs: &'a mut [[f32; Y_CHUNK as usize]],
}

struct CutSelection {
    x_cuts: Vec<ExprId>,
    y_cuts: Vec<ExprId>,
}

struct Legalized<'a> {
    outer: &'a Kernel,
    abi: &'a Canonical,
    arena: ExprArena,
    root: ExprId,
}

struct CombinerUniformInputs<'a> {
    outer: &'a [UniformDecl],
    origins: [Uniform; 2],
    y_uniforms: &'a [Uniform],
}

struct AxisCost<'a> {
    arena: &'a ExprArena,
    scopes: &'a SideTable<Variance>,
    costs: &'a crate::search::egraph::CostModel,
}

impl Legalized<'_> {
    fn compile_x_factor(&self, cut_id: ExprId) -> AxisFactor {
        let (sub, sub_root) = self.arena.clone().compact(cut_id);
        let sub_kernel = super::term::capture(self.outer, Kernel::from_parts(sub, sub_root));
        let x0 = Uniform::new(0.0);
        let shifted = sub_kernel.at(Kernel::x().add(&x0.kernel()), Kernel::constant(0.0));
        let linked = jit_cache::compile(&shifted, LatticeShape::new([STRIP_W, 1]))
            .expect("StripPlan: X factor failed to compile");
        axis_factor_from_link(linked, x0, self.abi)
    }

    fn compile_y_factor(&self, cut_id: ExprId) -> AxisFactor {
        let (sub, sub_root) = self.arena.clone().compact(cut_id);
        let sub_kernel = super::term::capture(self.outer, Kernel::from_parts(sub, sub_root));
        let y0 = Uniform::new(0.0);
        let shifted = sub_kernel.at(Kernel::constant(0.0), Kernel::x().add(&y0.kernel()));
        let linked = jit_cache::compile(&shifted, LatticeShape::new([Y_CHUNK, 1]))
            .expect("StripPlan: Y factor failed to compile");
        axis_factor_from_link(linked, y0, self.abi)
    }

    fn compile_plan(&self, cuts: CutSelection) -> StripPlan {
        let x_params: Vec<DiscreteParam> = cuts
            .x_cuts
            .iter()
            .map(|_| DiscreteParam::new([STRIP_W, 1]))
            .collect();
        let y_uniforms: Vec<Uniform> = cuts.y_cuts.iter().map(|_| Uniform::new(0.0)).collect();

        let x_factors: Vec<AxisFactor> = cuts
            .x_cuts
            .iter()
            .map(|&cut_id| self.compile_x_factor(cut_id))
            .collect();
        let y_factors: Vec<AxisFactor> = cuts
            .y_cuts
            .iter()
            .map(|&cut_id| self.compile_y_factor(cut_id))
            .collect();

        let x0 = Uniform::new(0.0);
        let y0 = Uniform::new(0.0);
        let mut comb = self.arena.clone();
        let x0_id = comb.declare_uniform(x0.decl());
        let y0_id = comb.declare_uniform(y0.decl());
        let x_bufs: Vec<BufferId> = x_params
            .iter()
            .map(|p| comb.declare_buffer(p.declaration()))
            .collect();
        let y_unis: Vec<UniformId> = y_uniforms
            .iter()
            .map(|u| comb.declare_uniform(u.decl()))
            .collect();

        let comb_root =
            crate::ir::passes::rebuild_arena_from(&mut comb, self.root, |a, id, data, _| {
                if let Some(i) = cuts.x_cuts.iter().position(|&c| c == id) {
                    let buf = a.push_buffer(x_bufs[i]);
                    let x = a.push_var(0);
                    let zero = a.push_const(0.0);
                    return Some(a.push_ternary(OpKind::Gather, buf, x, zero));
                }
                if let Some(j) = cuts.y_cuts.iter().position(|&c| c == id) {
                    return Some(a.push_uniform(y_unis[j]));
                }
                match *data {
                    ExprData::Var(0) => {
                        let x = a.push_var(0);
                        let ux = a.push_uniform(x0_id);
                        Some(a.push_binary(OpKind::Add, x, ux))
                    }
                    ExprData::Var(1) => Some(a.push_uniform(y0_id)),
                    _ => None,
                }
            });
        let (comb, comb_root) = comb.compact(comb_root);
        let comb_kernel = super::term::capture(self.outer, Kernel::from_parts(comb, comb_root));
        let linked = jit_cache::compile(&comb_kernel, LatticeShape::new([STRIP_W, 1]))
            .expect("StripPlan: combiner failed to compile");

        let (comb_x0, comb_y0, comb_uniform_map, comb_y_slots) = map_combiner_uniforms(
            &linked.uniforms,
            CombinerUniformInputs {
                outer: &self.abi.uniforms,
                origins: [x0, y0],
                y_uniforms: &y_uniforms,
            },
        );
        let comb_buffers = map_combiner_buffers(&linked.buffers, &self.abi.buffers, &x_params);

        StripPlan {
            combiner: linked.kernel,
            comb_uniform_len: linked.uniforms.len(),
            comb_x0,
            comb_y0,
            comb_uniform_map,
            comb_y_slots,
            comb_buffers,
            x_factors,
            y_factors,
        }
    }
}

impl StripPlan {
    /// Analyze `outer` at nominal `extent`, factor profitable `X`-only and
    /// `Y`-only sub-DAGs via `vᵀ M w`, and compile every piece at a fixed
    /// cacheline-aligned strip shape.
    pub(crate) fn build(outer: &Kernel, extent: [u32; 2]) -> Self {
        let abi = &outer.link_signature().expanded;
        let mut src = ExprArena::new();
        let src_root = src.splice_term(outer.term());
        let Ok((arena, root)) = crate::ir::passes::legalize_front(&src, src_root) else {
            return Self::unfactored(outer, abi);
        };
        let cuts = select_cuts(&arena, root, extent);
        Legalized {
            outer,
            abi,
            arena,
            root,
        }
        .compile_plan(cuts)
    }

    fn unfactored(outer: &Kernel, abi: &Canonical) -> Self {
        Self::build_unfactored_with(outer, abi, jit_cache::compile)
    }

    /// Compile `outer` as one unfactored `[STRIP_W, 1]` kernel using `compile`
    /// (preserving an explicit [`FrameImages`](jit_cache::FrameImages) policy
    /// and an already-extracted expression's exact rounding).
    pub(crate) fn build_unfactored_with(
        outer: &Kernel,
        abi: &Canonical,
        mut compile: impl FnMut(
            &Kernel,
            LatticeShape,
        ) -> Result<jit_cache::Linked, crate::codegen::CompileError>,
    ) -> Self {
        let x0 = Uniform::new(0.0);
        let y0 = Uniform::new(0.0);
        let shifted = outer.at(Kernel::x().add(&x0.kernel()), y0.kernel());
        let linked = compile(&shifted, LatticeShape::new([STRIP_W, 1]))
            .expect("StripPlan: unfactored combiner failed to compile");
        let (comb_x0, comb_y0, comb_uniform_map, comb_y_slots) = map_combiner_uniforms(
            &linked.uniforms,
            CombinerUniformInputs {
                outer: &abi.uniforms,
                origins: [x0, y0],
                y_uniforms: &[],
            },
        );
        let comb_buffers = map_combiner_buffers(&linked.buffers, &abi.buffers, &[]);
        Self {
            combiner: linked.kernel,
            comb_uniform_len: linked.uniforms.len(),
            comb_x0,
            comb_y0,
            comb_uniform_map,
            comb_y_slots,
            comb_buffers,
            x_factors: Vec::new(),
            y_factors: Vec::new(),
        }
    }

    /// Wrap one pre-compiled `[STRIP_W, 1]` 1D row kernel (with optional
    /// X-offset uniform `origin_x`) into a [`StripPlan`].
    pub(crate) fn from_row(linked: jit_cache::Linked, origin_x: Uniform, abi: &Canonical) -> Self {
        let mut comb_x0 = None;
        let mut comb_uniform_map = Vec::new();
        for (slot, decl) in linked.uniforms.iter().enumerate() {
            if decl.id == origin_x.identity() {
                comb_x0 = Some(slot);
            } else {
                let outer_slot = abi
                    .uniforms
                    .iter()
                    .position(|d| d.id == decl.id)
                    .expect("row uniform missing from outer link");
                comb_uniform_map.push((slot, outer_slot));
            }
        }
        let comb_buffers = map_combiner_buffers(&linked.buffers, &abi.buffers, &[]);
        Self {
            combiner: linked.kernel,
            comb_uniform_len: linked.uniforms.len(),
            comb_x0,
            comb_y0: None,
            comb_uniform_map,
            comb_y_slots: Vec::new(),
            comb_buffers,
            x_factors: Vec::new(),
            y_factors: Vec::new(),
        }
    }

    /// Every compiled entry in this plan (combiner + X-factors + Y-factors),
    /// for resident inspection and Wasm worker module linking.
    pub(crate) fn entries(&self) -> Vec<(LatticeShape, Arc<CompiledKernel>)> {
        let mut out = Vec::with_capacity(1 + self.x_factors.len() + self.y_factors.len());
        out.push((LatticeShape::new([STRIP_W, 1]), Arc::clone(&self.combiner)));
        for f in &self.x_factors {
            out.push((LatticeShape::new([STRIP_W, 1]), Arc::clone(&f.code)));
        }
        for f in &self.y_factors {
            out.push((LatticeShape::new([Y_CHUNK, 1]), Arc::clone(&f.code)));
        }
        out
    }

    /// Number of factored `X`-only and `Y`-only 1D producers chosen by `vᵀ M w`.
    #[cfg(test)]
    pub(crate) fn factor_counts(&self) -> (usize, usize) {
        (self.x_factors.len(), self.y_factors.len())
    }

    /// Collapse `range` densely into `out` (4-byte words, `range.rows() * range.width()`
    /// elements) using fixed `[STRIP_W, 1]` strips and L1 stack factor buffers.
    ///
    /// # Safety
    ///
    /// - `out` must be writable for `range.rows() * range.width()` 4-byte words.
    /// - `args.tables` and `args.uniforms` must satisfy the outer manifold's link
    ///   and remain live for the duration of this call.
    pub(crate) unsafe fn execute(&self, args: StripArgs<'_>, range: IndexRange, out: *mut f32) {
        let call = StripCall { args, range, out };
        let use_stack = self.comb_uniform_len <= INLINE_SLOTS
            && self.comb_buffers.len() <= INLINE_SLOTS
            && self.x_factors.len() <= MAX_FACTORS
            && self.y_factors.len() <= MAX_FACTORS
            && self
                .x_factors
                .iter()
                .chain(&self.y_factors)
                .all(|f| f.uniform_len <= INLINE_SLOTS && f.buffer_map.len() <= INLINE_SLOTS);
        if use_stack {
            let mut comb_u = [0.0f32; INLINE_SLOTS];
            let mut comb_t = [core::ptr::null::<f32>(); INLINE_SLOTS];
            let mut factor_u = [0.0f32; INLINE_SLOTS];
            let mut factor_t = [core::ptr::null::<f32>(); INLINE_SLOTS];
            let mut x_bufs = [[0.0f32; STRIP_W as usize]; MAX_FACTORS];
            let mut y_bufs = [[0.0f32; Y_CHUNK as usize]; MAX_FACTORS];
            let mut ws = Workspace {
                comb_u: &mut comb_u[..self.comb_uniform_len],
                comb_t: &mut comb_t[..self.comb_buffers.len()],
                factor: FactorScratch {
                    uniforms: &mut factor_u,
                    tables: &mut factor_t,
                },
                x_bufs: &mut x_bufs[..self.x_factors.len()],
                y_bufs: &mut y_bufs[..self.y_factors.len()],
            };
            // SAFETY: caller upholds `out` and `args` contracts.
            unsafe { self.run_with_workspace(call, &mut ws) };
        } else {
            let max_fu = self
                .x_factors
                .iter()
                .chain(&self.y_factors)
                .map(|f| f.uniform_len)
                .max()
                .unwrap_or(0);
            let max_ft = self
                .x_factors
                .iter()
                .chain(&self.y_factors)
                .map(|f| f.buffer_map.len())
                .max()
                .unwrap_or(0);
            let mut comb_u = alloc::vec![0.0f32; self.comb_uniform_len];
            let mut comb_t = alloc::vec![core::ptr::null::<f32>(); self.comb_buffers.len()];
            let mut factor_u = alloc::vec![0.0f32; max_fu];
            let mut factor_t = alloc::vec![core::ptr::null::<f32>(); max_ft];
            let mut x_bufs = alloc::vec![[0.0f32; STRIP_W as usize]; self.x_factors.len()];
            let mut y_bufs = alloc::vec![[0.0f32; Y_CHUNK as usize]; self.y_factors.len()];
            let mut ws = Workspace {
                comb_u: &mut comb_u,
                comb_t: &mut comb_t,
                factor: FactorScratch {
                    uniforms: &mut factor_u,
                    tables: &mut factor_t,
                },
                x_bufs: &mut x_bufs,
                y_bufs: &mut y_bufs,
            };
            // SAFETY: caller upholds `out` and `args` contracts.
            unsafe { self.run_with_workspace(call, &mut ws) };
        }
    }

    unsafe fn run_with_workspace(&self, call: StripCall<'_>, ws: &mut Workspace<'_>) {
        let width = call.range.width();
        let rows = call.range.rows();
        let base_x = call.range.x0();
        let base_y = call.range.y0();

        for &(dst, src) in &self.comb_uniform_map {
            ws.comb_u[dst] = call.args.uniforms[src];
        }
        for (slot, &buf) in self.comb_buffers.iter().enumerate() {
            ws.comb_t[slot] = match buf {
                // SAFETY: `src` is a valid outer buffer slot in `call.args.tables`.
                CombinerBuffer::Outer(src) => unsafe { *call.args.tables.add(src) },
                CombinerBuffer::XFactor(i) => ws.x_bufs[i].as_ptr(),
            };
        }

        let strip_w = STRIP_W as usize;
        let y_chunk = Y_CHUNK as usize;
        let mut scratch = [0.0f32; STRIP_W as usize];

        let mut by = 0usize;
        while by < rows {
            let bh = (rows - by).min(y_chunk);
            let tile_y = base_y + by;

            for (j, factor) in self.y_factors.iter().enumerate() {
                // SAFETY: `args` satisfies the outer link; `y_bufs[j]` holds `Y_CHUNK` f32s.
                unsafe {
                    factor.run(
                        FactorCall {
                            args: call.args,
                            origin: tile_y as f32,
                            out: ws.y_bufs[j].as_mut_ptr(),
                        },
                        &mut ws.factor,
                    );
                }
            }

            let mut sx = 0usize;
            while sx < width {
                let sw = (width - sx).min(strip_w);
                let strip_x = base_x + sx;

                for (i, factor) in self.x_factors.iter().enumerate() {
                    // SAFETY: `args` satisfies the outer link; `x_bufs[i]` holds `STRIP_W` f32s.
                    unsafe {
                        factor.run(
                            FactorCall {
                                args: call.args,
                                origin: strip_x as f32,
                                out: ws.x_bufs[i].as_mut_ptr(),
                            },
                            &mut ws.factor,
                        );
                    }
                }

                if let Some(slot) = self.comb_x0 {
                    ws.comb_u[slot] = strip_x as f32;
                }

                for r in 0..bh {
                    if let Some(slot) = self.comb_y0 {
                        ws.comb_u[slot] = (tile_y + r) as f32;
                    }
                    for &(slot, j) in &self.comb_y_slots {
                        ws.comb_u[slot] = ws.y_bufs[j][r];
                    }
                    let ctx = CallContext {
                        tables: ws.comb_t.as_ptr(),
                        uniforms: ws.comb_u.as_ptr(),
                    };
                    // SAFETY: `(by + r) * width + sx + sw <= rows * width`.
                    let dst = unsafe { call.out.add((by + r) * width + sx) };
                    if sw == strip_w {
                        // SAFETY: `dst` has `STRIP_W` writable 4-byte words.
                        unsafe { self.combiner.call_tables(ctx, dst) };
                    } else {
                        // SAFETY: `scratch` holds `STRIP_W` writable 4-byte words;
                        // `dst` has `sw` writable 4-byte words.
                        unsafe {
                            self.combiner.call_tables(ctx, scratch.as_mut_ptr());
                            core::ptr::copy_nonoverlapping(scratch.as_ptr(), dst, sw);
                        }
                    }
                }

                sx += sw;
            }

            by += bh;
        }
    }
}

fn axis_factor_from_link(
    linked: jit_cache::Linked,
    origin: Uniform,
    abi: &Canonical,
) -> AxisFactor {
    let mut origin_slot = None;
    let mut uniform_map = Vec::new();
    for (slot, decl) in linked.uniforms.iter().enumerate() {
        if decl.id == origin.identity() {
            origin_slot = Some(slot);
        } else {
            let outer_slot = abi
                .uniforms
                .iter()
                .position(|d| d.id == decl.id)
                .expect("factor uniform missing from outer link");
            uniform_map.push((slot, outer_slot));
        }
    }
    let buffer_map = linked
        .buffers
        .iter()
        .map(|decl| {
            abi.buffers
                .iter()
                .position(|d| d.id == decl.id)
                .expect("factor buffer missing from outer link")
        })
        .collect();
    AxisFactor {
        code: linked.kernel,
        origin_slot,
        uniform_map,
        buffer_map,
        uniform_len: linked.uniforms.len(),
    }
}

type CombinerUniforms = (
    Option<usize>,
    Option<usize>,
    Vec<(usize, usize)>,
    Vec<(usize, usize)>,
);

fn map_combiner_uniforms(
    linked: &[UniformDecl],
    inputs: CombinerUniformInputs<'_>,
) -> CombinerUniforms {
    let mut comb_x0 = None;
    let mut comb_y0 = None;
    let mut uniform_map = Vec::new();
    let mut y_slots = Vec::new();
    for (slot, decl) in linked.iter().enumerate() {
        if decl.id == inputs.origins[0].identity() {
            comb_x0 = Some(slot);
        } else if decl.id == inputs.origins[1].identity() {
            comb_y0 = Some(slot);
        } else if let Some(j) = inputs
            .y_uniforms
            .iter()
            .position(|u| u.identity() == decl.id)
        {
            y_slots.push((slot, j));
        } else {
            let outer_slot = inputs
                .outer
                .iter()
                .position(|d| d.id == decl.id)
                .expect("combiner uniform missing from outer link");
            uniform_map.push((slot, outer_slot));
        }
    }
    (comb_x0, comb_y0, uniform_map, y_slots)
}

fn map_combiner_buffers(
    linked: &[BufferDecl],
    outer: &[BufferDecl],
    x_params: &[DiscreteParam],
) -> Vec<CombinerBuffer> {
    linked
        .iter()
        .map(|decl| {
            if let Some(i) = x_params.iter().position(|p| p.matches(decl)) {
                CombinerBuffer::XFactor(i)
            } else {
                let outer_slot = outer
                    .iter()
                    .position(|d| d.id == decl.id)
                    .expect("combiner buffer missing from outer link");
                CombinerBuffer::Outer(outer_slot)
            }
        })
        .collect()
}

/// Real-domain predicate: only pure real-valued nodes may cross an AC factor
/// boundary (never masks or raw integer words).
fn real_domain(arena: &ExprArena) -> SideTable<bool> {
    let mut real = arena.dag().side_table(false);
    for n in arena.dag().iter() {
        let is_real = match (n.get(), &*n.kids()) {
            (
                ExprData::Const(Lit::Real(_))
                | ExprData::Var(_)
                | ExprData::Uniform(_)
                | ExprData::Buffer(_),
                _,
            ) => true,
            (ExprData::Op(OpKind::IntToFloat), _) => true,
            (ExprData::Op(OpKind::If), &[_, t, f]) => real[t] && real[f],
            (ExprData::Op(op), _) => !op.is_bitwise_domain(),
            (ExprData::Fold(_), &[init, step, ..]) => real[init] && real[step],
            _ => false,
        };
        real[n] = is_real;
    }
    real
}

/// Unconditionally demanded nodes from `root`: never hoist a sub-DAG out of an
/// `If` arm whose condition depends on another axis.
fn unconditional(arena: &ExprArena, root: ExprId, scopes: &SideTable<Variance>) -> SideTable<bool> {
    let mut uncond = arena.dag().side_table(false);
    uncond[arena.at(root)] = true;
    for n in arena.dag().iter().rev() {
        if !uncond[n] {
            continue;
        }
        match (n.get(), &*n.kids()) {
            (ExprData::Op(OpKind::If), &[cond, t, f]) => {
                uncond[cond] = true;
                let cv = scopes[cond];
                if cv == Variance::CONST || cv == scopes[t] {
                    uncond[t] = true;
                }
                if cv == Variance::CONST || cv == scopes[f] {
                    uncond[f] = true;
                }
            }
            _ => {
                for child in n.children() {
                    uncond[child] = true;
                }
            }
        }
    }
    uncond
}

/// Pick maximal `X`-only and `Y`-only cut nodes and price them against inline
/// strip evaluation via `vᵀ M w`.
fn select_cuts(arena: &ExprArena, root: ExprId, extent: [u32; 2]) -> CutSelection {
    let scopes = crate::ir::variance::table(arena.dag());
    let real = real_domain(arena);
    let uncond = unconditional(arena, root, &scopes);
    let cost = AxisCost {
        arena,
        scopes: &scopes,
        costs: crate::codegen::platform_cost_model(),
    };

    let mut has_non_x_user = arena.dag().side_table(false);
    let mut has_non_y_user = arena.dag().side_table(false);
    has_non_x_user[arena.at(root)] = true;
    has_non_y_user[arena.at(root)] = true;
    for n in arena.dag().iter() {
        let nv = scopes[n];
        for child in n.children() {
            if nv != Variance::X {
                has_non_x_user[child] = true;
            }
            if nv != Variance::Y {
                has_non_y_user[child] = true;
            }
        }
    }

    // Derive boundary transfer costs directly from the platform cost model so
    // trivial affine shifts (e.g. `(X + 0.5) * k`) stay fused in registers while
    // transcendentals, divides, gathers and folds factor cleanly.
    let load_cost = (cost.costs.cost(OpKind::Add) as u128).max(1);
    let store_cost = load_cost.saturating_mul(2);
    let min_cut_cost = load_cost.saturating_mul(4);

    let collect_axis = |axis: Variance, boundary: &SideTable<bool>| -> Vec<(ExprId, u128)> {
        let mut candidates = Vec::new();
        for n in arena.dag().iter() {
            if scopes[n] != axis || !boundary[n] || !uncond[n] || !real[n] {
                continue;
            }
            if matches!(
                n.get(),
                ExprData::Var(_) | ExprData::Const(_) | ExprData::Uniform(_) | ExprData::Buffer(_)
            ) {
                continue;
            }
            let sub = cost.subdag(n, axis);
            if sub >= min_cut_cost {
                candidates.push((arena.id_of(n), sub));
            }
        }
        candidates.sort_by_key(|a| core::cmp::Reverse(a.1));
        candidates.truncate(MAX_FACTORS);
        candidates
    };

    let x_candidates = collect_axis(Variance::X, &has_non_x_user);
    let y_candidates = collect_axis(Variance::Y, &has_non_y_user);

    let strips = u128::from(extent[0].div_ceil(STRIP_W));
    let band_h = u128::from(extent[1].min(Y_CHUNK));

    let x_cuts = if band_h > 1 && !x_candidates.is_empty() {
        let cut_ids: Vec<ExprId> = x_candidates.iter().map(|&(id, _)| id).collect();
        let cut_cost = cost.union(&cut_ids, Variance::X);
        let inline = band_h.saturating_mul(cut_cost);
        let factored = cut_cost.saturating_add(
            (cut_ids.len() as u128)
                .saturating_mul(store_cost.saturating_add(band_h.saturating_mul(load_cost))),
        );
        if factored < inline {
            cut_ids
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let y_cuts = if strips > 1 && !y_candidates.is_empty() {
        let cut_ids: Vec<ExprId> = y_candidates.iter().map(|&(id, _)| id).collect();
        let cut_cost = cost.union(&cut_ids, Variance::Y);
        let inline = strips.saturating_mul(cut_cost);
        let factored = cut_cost.saturating_add(
            (cut_ids.len() as u128)
                .saturating_mul(store_cost.saturating_add(strips.saturating_mul(load_cost))),
        );
        if factored < inline {
            cut_ids
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    CutSelection { x_cuts, y_cuts }
}

impl AxisCost<'_> {
    fn node(&self, node: crate::ir::Node<'_, ExprData>) -> u128 {
        match *node {
            ExprData::Fold(header) => {
                let summary = crate::ir::operations::OperationSummary::from_linked(
                    self.arena,
                    self.arena.id_of(node),
                );
                let rows = summary
                    .matrix(|h| self.costs.trips(h))
                    .contract(self.costs.costs())
                    .unwrap_or([u128::MAX / 4; 4]);
                let total = rows.into_iter().fold(0u128, u128::saturating_add);
                total.max(u128::from(self.costs.trips(header)))
            }
            _ => self.costs.cost(node.kind()) as u128,
        }
    }

    fn subdag(&self, root: crate::ir::Node<'_, ExprData>, axis: Variance) -> u128 {
        root.descendants()
            .filter(|&d| self.scopes[d] == axis)
            .fold(0u128, |sum, d| sum.saturating_add(self.node(d)))
    }

    fn union(&self, cuts: &[ExprId], axis: Variance) -> u128 {
        let mut seen = self.arena.dag().side_table(false);
        let mut total = 0u128;
        for &cut in cuts {
            for d in self.arena.at(cut).descendants() {
                if self.scopes[d] == axis && !seen[d] {
                    seen[d] = true;
                    total = total.saturating_add(self.node(d));
                }
            }
        }
        total
    }
}
