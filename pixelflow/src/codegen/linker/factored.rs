//! Internal Ashenhurst–Curtis (AC) spatial factorization stages for [`Manifold`](crate::Manifold).
//!
//! Splits a [`Kernel`] — including arbitrarily nested `Ref`/`Apply` callees,
//! without inlining their residual bodies — along strict spatial cut boundaries
//! (`CONST`, `X`, `Y`) using the exact pullback rules of [`Factorization`]:
//!
//! - **`CONST` cuts** compile once at `LatticeShape::new([1, 1])` and run once
//!   per collapse into scalar wire [`UniformIdentity`] slots.
//! - X and Y cuts and the residual share the scheduled span ABI. A tile
//!   binds the global sample origin and each strip's local origin. Strip
//!   capacity is fixed, active lengths come from the caller.
//!
//! [`CutStages`] is `Send + Sync` and `&self`-callable across parallel worker
//! threads; per-thread scratch storage is reused with zero steady-state heap
//! allocation.

extern crate std;

#[cfg(test)]
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use crate::codegen::emit::CallContext;
use crate::codegen::error::CompileError;
use crate::codegen::jit_cache;
use crate::codegen::linker::v1alpha1::{Factorization, strict_bound_index};
use crate::ir::LatticeShape;
use crate::ir::arena::{
    BufferDecl, BufferId, BufferIdentity, ExprArena, ExprId, UniformDecl, UniformId,
    UniformIdentity,
};
use crate::ir::dag::{Node, SideTable};
use crate::ir::expr::ExprData;
use crate::ir::kernel::Kernel;
use crate::ir::kind::OpKind;
use crate::ir::store::KernelStore;
use crate::ir::term::Term;
use crate::ir::variance::{self, Variance};
use crate::search::egraph::CostModel;

/// Caller-supplied uniform and buffer bindings resolved by each cut stage.
pub struct CallerBindings<'a> {
    pub uniform_decls: &'a [UniformDecl],
    pub uniform_values: &'a [f32],
    pub buffer_decls: &'a [BufferDecl],
    pub table_bases: *const *const f32,
}

/// Dense output plane written by a cut stage or final residual.
#[derive(Clone, Copy)]
pub struct OutputPlane {
    pub ptr: *mut f32,
}

struct StageRunner<'a> {
    stages: &'a CutStages,
    tile: [usize; 2],
    bindings: CallerBindings<'a>,
    scratch: &'a mut StageScratch,
}

impl StageRunner<'_> {
    unsafe fn run(
        &mut self,
        stage: &jit_cache::Linked,
        out: OutputPlane,
        span: Option<([usize; 2], usize)>,
    ) {
        self.scratch.uniform_values.clear();
        for decl in &stage.uniforms {
            let val = if decl.id == self.stages.strip_origin_x {
                self.tile[0] as f32
            } else if decl.id == self.stages.strip_origin_y {
                self.tile[1] as f32
            } else if let Some(axis) = self.stages.origin.iter().position(|&id| id == decl.id) {
                span.expect("missing stage origin").0[axis] as f32
            } else if let Some(&(_, v)) = self
                .scratch
                .const_values
                .iter()
                .find(|&&(id, _)| id == decl.id)
            {
                v
            } else if let Some(slot) = self
                .bindings
                .uniform_decls
                .iter()
                .position(|u| u.id == decl.id)
            {
                self.bindings.uniform_values[slot]
            } else {
                decl.default.expect("missing cut argument")
            };
            self.scratch.uniform_values.push(val);
        }

        if let Some((_, count)) = span {
            assert!((1..=CAPACITY).contains(&count));
            self.scratch.uniform_values.push(count as f32);
        }
        self.scratch.table_ptrs.clear();
        for decl in &stage.buffers {
            let ptr = if let Some(i) = self
                .stages
                .x_cut_kernels
                .iter()
                .position(|(id, _)| *id == decl.id)
            {
                // SAFETY: `x_strips` was sized to at least `x_cut_kernels.len() * CAPACITY`.
                unsafe { self.scratch.x_strips.as_ptr().add(i * CAPACITY) }
            } else if let Some(i) = self
                .stages
                .y_cut_kernels
                .iter()
                .position(|(id, _)| *id == decl.id)
            {
                // SAFETY: `y_strips` was sized to at least `y_cut_kernels.len() * CAPACITY`.
                unsafe { self.scratch.y_strips.as_ptr().add(i * CAPACITY) }
            } else if let Some(slot) = self
                .bindings
                .buffer_decls
                .iter()
                .position(|b| b.id == decl.id)
            {
                // SAFETY: `table_bases` has `buffer_decls.len()` valid entries.
                unsafe { *self.bindings.table_bases.add(slot) }
            } else {
                panic!(
                    "Manifold: missing buffer binding for {:?} ({}x{})",
                    decl.id, decl.width, decl.height
                );
            };
            self.scratch.table_ptrs.push(ptr);
        }

        let ctx = CallContext {
            tables: self.scratch.table_ptrs.as_ptr(),
            uniforms: self.scratch.uniform_values.as_ptr(),
        };
        // SAFETY: `table_ptrs`, `uniform_values`, and `out` are live
        // for the synchronous call and match `stage`'s linked slot schema.
        unsafe {
            stage.kernel.call_tables(ctx, out.ptr);
        }
    }
}

/// Per-thread reusable scratch buffers for [`CutStages::collapse`].
///
/// Compiled JIT stages are leaf machine code and never re-enter
/// `CutStages::collapse`, so a thread-local `RefCell` provides zero-contention,
/// zero-allocation scratch storage across parallel worker threads.
struct StageScratch {
    const_values: Vec<(UniformIdentity, f32)>,
    x_strips: Vec<f32>,
    y_strips: Vec<f32>,
    uniform_values: Vec<f32>,
    table_ptrs: Vec<*const f32>,
}

impl StageScratch {
    const fn new() -> Self {
        Self {
            const_values: Vec::new(),
            x_strips: Vec::new(),
            y_strips: Vec::new(),
            uniform_values: Vec::new(),
            table_ptrs: Vec::new(),
        }
    }
}

std::thread_local! {
    static STAGE_SCRATCH: RefCell<StageScratch> = const { RefCell::new(StageScratch::new()) };
}

const CAPACITY: usize = crate::Manifold::SPAN_WORDS;

/// Hoisted AC-factorization cut stages owned directly by [`Manifold`](crate::Manifold).
///
/// Always `Send + Sync` and `&self`-callable for any `PlaneRegion`
/// origin and `[width, rows]` extent.
pub struct CutStages {
    strip_origin_x: UniformIdentity,
    strip_origin_y: UniformIdentity,
    const_cuts: Vec<(UniformIdentity, jit_cache::Linked)>,
    origin: [UniformIdentity; 2],
    x_cut_kernels: Vec<(BufferIdentity, jit_cache::Linked)>,
    y_cut_kernels: Vec<(BufferIdentity, jit_cache::Linked)>,
    residual: jit_cache::Linked,
}

impl CutStages {
    /// Inspect `kernel` at `extent` and, if AC factorization is strictly
    /// cheaper than unfactored execution under `CostModel::latency_prior()`,
    /// split and compile its cut stages plus initial residual.
    ///
    /// Returns `Ok(None)` when the extent is 1D, the kernel exposes no
    /// profitable cuts, or all cuts collapse to the residual.
    pub fn try_compile(kernel: &Kernel, extent: [u32; 2]) -> Result<Option<Self>, CompileError> {
        let [width, height] = extent;
        if width <= 1 || height <= 1 {
            return Ok(None);
        }

        let factorization = Factorization::from_term(kernel.term());
        if factorization.is_empty() || !worth_factoring(kernel, &factorization, extent) {
            return Ok(None);
        }

        let shape = LatticeShape::new([CAPACITY as u32; 2]);
        let strip_origin_x = crate::ScheduleParam::new(0).identity();
        let strip_origin_y = crate::ScheduleParam::new(0).identity();
        let mut split = Splitter {
            shape,
            strip_origin_x,
            strip_origin_y,
            const_cuts: Vec::new(),
            x_cuts: Vec::new(),
            y_cuts: Vec::new(),
        };

        let root_warp = WarpContext {
            warp_vars: [Variance::X, Variance::Y],
            warp_axes: [Some(0), Some(1)],
            warp_kernels: [Kernel::x(), Kernel::y()],
        };
        let root_out = variance::table(kernel.term().node().dag())[kernel.term().node()];
        let residual_kernel = split.split_kernel(kernel, &root_warp, root_out)?;

        if split.const_cuts.is_empty() && split.x_cuts.is_empty() && split.y_cuts.is_empty() {
            return Ok(None);
        }

        let const_shape = LatticeShape::new([1, 1]);
        let mut const_cuts = Vec::with_capacity(split.const_cuts.len());
        for (uid, cut_kernel) in split.const_cuts {
            const_cuts.push((uid, jit_cache::compile(&cut_kernel, const_shape)?));
        }

        let origin = [crate::ScheduleParam::new(0), crate::ScheduleParam::new(0)];
        let compile = |field: &Kernel| {
            let shifted = crate::Manifold::span_field(field, origin);
            jit_cache::compile_span(&shifted)
        };
        let x_cut_kernels = split
            .x_cuts
            .into_iter()
            .map(|(id, k)| Ok((id, compile(&k)?)))
            .collect::<Result<_, CompileError>>()?;
        let y_cut_kernels = split
            .y_cuts
            .into_iter()
            .map(|(id, k)| {
                let column = k.at([Kernel::constant(0.), Kernel::x()]);
                Ok((id, compile(&column)?))
            })
            .collect::<Result<_, CompileError>>()?;
        Ok(Some(Self {
            strip_origin_x,
            strip_origin_y,
            const_cuts,
            origin: origin.map(|p| p.identity()),
            x_cut_kernels,
            y_cut_kernels,
            residual: compile(&residual_kernel)?,
        }))
    }

    pub fn cut_counts(&self) -> (usize, usize, usize) {
        (
            self.const_cuts.len(),
            self.x_cut_kernels.len(),
            self.y_cut_kernels.len(),
        )
    }

    /// Execute all cut stages in topological order (`CONST` -> `X` -> `Y` ->
    /// `XY` residual) into `out` for an arbitrary region.
    ///
    /// # Safety
    ///
    /// - `out.ptr` must be writable for `(region.rows - 1) * out.stride + region.width`
    ///   4-byte elements.
    /// - `bindings.table_bases` must point to at least `bindings.buffer_decls.len()`
    ///   valid buffer base pointers (matching `bindings.buffer_decls`) that outlive
    ///   this call.
    /// - `bindings.uniform_values.len()` must equal `bindings.uniform_decls.len()`.
    pub unsafe fn collapse(
        &self,
        region: PlaneRegion,
        origin: [usize; 2],
        bindings: CallerBindings<'_>,
        out: OutputPlane,
    ) {
        let width = region.width;
        let rows = region.rows;
        let [x0, y0] = origin;
        for (base, n) in origin.into_iter().zip([width, rows]) {
            assert!(
                base.checked_add(n)
                    .is_some_and(|end| end as u64 <= crate::ir::Fold::EXACT_BOUND + 1)
            );
        }
        STAGE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let mut runner = StageRunner {
                stages: self,
                tile: [0, 0],
                bindings,
                scratch: &mut scratch,
            };

            // Stage 1: CONST cuts at [1, 1].
            runner.scratch.const_values.clear();
            for (uid, stage) in &self.const_cuts {
                let mut scalar = [0.0_f32; 1];
                // SAFETY: caller pointers are valid and `scalar` holds 1 element.
                unsafe {
                    runner.run(
                        stage,
                        OutputPlane {
                            ptr: scalar.as_mut_ptr(),
                        },
                        None,
                    );
                }
                runner.scratch.const_values.push((*uid, scalar[0]));
            }

            // Strip storage matches the bounds declared to Gather, including
            // lanes outside the active prefix in a partial vector.
            runner
                .scratch
                .x_strips
                .resize(self.x_cut_kernels.len() * CAPACITY, 0.);
            runner
                .scratch
                .y_strips
                .resize(self.y_cut_kernels.len() * CAPACITY, 0.);
            for top in (0..rows).step_by(CAPACITY) {
                let h = (rows - top).min(CAPACITY);
                runner.tile = [x0, y0 + top];
                for (i, (_, stage)) in self.y_cut_kernels.iter().enumerate() {
                    // SAFETY: the column is transposed, with h <= CAPACITY.
                    unsafe {
                        let ptr = runner.scratch.y_strips.as_mut_ptr().add(i * CAPACITY);
                        runner.run(stage, OutputPlane { ptr }, Some(([y0 + top, 0], h)));
                    }
                }
                for left in (0..width).step_by(CAPACITY) {
                    let w = (width - left).min(CAPACITY);
                    runner.tile[0] = x0 + left;
                    for (i, (_, stage)) in self.x_cut_kernels.iter().enumerate() {
                        // SAFETY: each cut owns one full strip.
                        unsafe {
                            let ptr = runner.scratch.x_strips.as_mut_ptr().add(i * CAPACITY);
                            runner.run(stage, OutputPlane { ptr }, Some(([x0 + left, 0], w)));
                        }
                    }
                    for y in top..top + h {
                        // SAFETY: this tile covers [left,left+w) of row y.
                        unsafe {
                            let ptr = out.ptr.add(y * width + left);
                            runner.run(
                                &self.residual,
                                OutputPlane { ptr },
                                Some(([x0 + left, y0 + y], w)),
                            );
                        }
                    }
                }
            }
        });
    }
}

/// Principled cost-model gate deciding whether AC factorization is strictly
/// cheaper than unfactored execution on `extent`.
///
/// - On flat kernels (no `Ref`/`Apply`), `Nest` already hoists `CONST` and `Y`
///   into outer loops, so only `X`-cut savings justify splitting.
/// - On kernels with `Ref`/`Apply` calls, hoisting `CONST`, `X`, and `Y` cuts
///   out of callees before residual compilation saves across all three axes.
fn worth_factoring(kernel: &Kernel, factorization: &Factorization, extent: [u32; 2]) -> bool {
    let w = u128::from(extent[0]);
    let h = u128::from(extent[1]);
    let model = CostModel::latency_prior();
    let gather_cost = model.cost(OpKind::Gather) as u128;

    let cut_cost = |bound: Variance| -> (u128, u128) {
        factorization.cut(bound).map_or((0, 0), |c| {
            let cost = c
                .ops
                .iter()
                .map(|e| e.count.saturating_mul(model.cost(e.op) as u128))
                .sum();
            (c.wire_fields.len() as u128, cost)
        })
    };

    let (_const_wires, const_cost) = cut_cost(Variance::CONST);
    let (x_wires, x_cost) = cut_cost(Variance::X);
    let (y_wires, y_cost) = cut_cost(Variance::Y);

    let x_wire_cost = x_wires
        .saturating_mul(gather_cost)
        .saturating_mul(w)
        .saturating_mul(h);
    let y_wire_cost = y_wires.saturating_mul(gather_cost).saturating_mul(h);
    let x_savings = x_cost.saturating_mul(w).saturating_mul(h.saturating_sub(1));

    if kernel.root().names_a_kernel() {
        let const_savings = const_cost.saturating_mul(w.saturating_mul(h).saturating_sub(1));
        let y_savings = y_cost.saturating_mul(h).saturating_mul(w.saturating_sub(1));
        const_savings
            .saturating_add(x_savings)
            .saturating_add(y_savings)
            > x_wire_cost.saturating_add(y_wire_cost)
    } else {
        x_savings > x_wire_cost.saturating_add(y_wire_cost)
    }
}

/// Composed coordinate warp from the top-level frame `(X_top, Y_top)` into the
/// currently visited callee's formal coordinates `(Var(0), Var(1))`.
struct WarpContext {
    /// Spatial variance of the callee's formal `[X, Y]` in top-level coordinates.
    warp_vars: [Variance; 2],
    /// Which formal axis (`Some(0)` or `Some(1)`) of this callee is literally
    /// top-level `X_top` (`warp_axes[0]`) or `Y_top` (`warp_axes[1]`).
    warp_axes: [Option<u8>; 2],
    /// Top-level [`Kernel`] expressions supplying this callee's formal `[X, Y]`.
    warp_kernels: [Kernel; 2],
}

impl WarpContext {
    /// Compose this warp with a child call's warp arguments `[wx, wy]` expressed
    /// in the current callee's term.
    fn compose(
        &self,
        term: Term<'_>,
        [wx, wy]: [Node<'_, ExprData>; 2],
        scopes: &SideTable<Variance>,
    ) -> Self {
        let wx_kernel = substitute_kernel_vars(
            &extract_subkernel_from_term(term.at(wx)),
            &self.warp_kernels,
        );
        let wy_kernel = substitute_kernel_vars(
            &extract_subkernel_from_term(term.at(wy)),
            &self.warp_kernels,
        );
        let vx = scopes[wx].pullback(self.warp_vars);
        let vy = scopes[wy].pullback(self.warp_vars);
        let x_axis = if is_bare_var(&wx_kernel, 0) {
            Some(0)
        } else if is_bare_var(&wy_kernel, 0) {
            Some(1)
        } else {
            None
        };
        let y_axis = if is_bare_var(&wx_kernel, 1) {
            Some(0)
        } else if is_bare_var(&wy_kernel, 1) {
            Some(1)
        } else {
            None
        };
        Self {
            warp_vars: [vx, vy],
            warp_axes: [x_axis, y_axis],
            warp_kernels: [wx_kernel, wy_kernel],
        }
    }
}

struct Splitter {
    shape: LatticeShape,
    strip_origin_x: UniformIdentity,
    strip_origin_y: UniformIdentity,
    const_cuts: Vec<(UniformIdentity, Kernel)>,
    x_cuts: Vec<(BufferIdentity, Kernel)>,
    y_cuts: Vec<(BufferIdentity, Kernel)>,
}

impl Splitter {
    /// Split `kernel` under `warp`, lifting its strict spatial cuts (and its
    /// nested callees' strict spatial cuts, without inlining their residuals)
    /// into `self.const_cuts`, `self.x_cuts`, and `self.y_cuts`, and returning
    /// the residual [`Kernel`].
    fn split_kernel(
        &mut self,
        kernel: &Kernel,
        warp: &WarpContext,
        top_out: Variance,
    ) -> Result<Kernel, CompileError> {
        // Differentiate before splitting this definition. Replacing any
        // operand with a strip read would destroy its derivative.
        let lowered;
        let kernel = if kernel
            .root()
            .descendants()
            .any(|n| matches!(*n, ExprData::Op(OpKind::Dwrt)))
        {
            let mut arena = ExprArena::new();
            let root = arena.splice_term(kernel.term());
            let root = crate::ir::passes::link_derivative_operands(&mut arena, root);
            let root = crate::ir::passes::lower_dwrt(&mut arena, root)
                .map_err(crate::search::runtime::OptimizationError::Derivative)?;
            let (arena, root) = arena.compact(root);
            lowered = Kernel::from_parts(arena, root).with_reachable_buffers_from(kernel);
            &lowered
        } else {
            kernel
        };
        let term = kernel.term();
        let root = term.node();
        let dag = root.dag();
        let scopes = variance::table(dag);
        let out = scopes[root];

        // Mirror Factorization::from_term_with_contracts guard.
        if term.has_precision()
            || root.free_index().is_some()
            || !out.without(Variance::COORDS).is_const()
            || out == Variance::CONST
        {
            return Ok(kernel.clone());
        }

        // Pass 1: Top-down liveness and local spatial cut boundary discovery
        // (matching `Factorization::from_term_with_contracts`).
        let mut live = dag.side_table(false);
        let mut boundary = dag.side_table(false);
        live[root] = true;
        for n in dag.iter().rev() {
            if !live[n] {
                continue;
            }
            if matches!(
                n.get(),
                ExprData::Fold(h)
                    if h.known_range()
                        .is_some_and(crate::ir::fold::KnownRange::is_empty)
            ) {
                continue;
            }
            let apply_used = match n.get() {
                ExprData::Apply(k) => {
                    let v = k.variance();
                    Some([
                        v.depends_on(crate::ir::internal::AXIS_ALL[0].var()),
                        v.depends_on(crate::ir::internal::AXIS_ALL[1].var()),
                    ])
                }
                _ => None,
            };
            let parent_spatial = scopes[n].without(Variance::BINDERS);
            for (i, c) in n.children().enumerate() {
                if apply_used.is_some_and(|used| i < 2 && !used[i]) {
                    continue;
                }
                live[c] = true;
                let v = scopes[c];
                if v != parent_spatial
                    && v != out
                    && !v.depends_on_binder()
                    && v.without(Variance::COORDS).is_const()
                    && v.without(out).is_const()
                    && c.free_index().is_none()
                    && (!c.is_leaf() || matches!(c.get(), ExprData::Ref(_)))
                {
                    boundary[c] = true;
                }
            }
        }

        // Pass 2: Bottom-up rewrite into `res_arena`, lifting strict boundaries
        // and recursively splitting nested `Ref`/`Apply` callees without inlining.
        let mut res_arena = ExprArena::new();
        let mut buf_map: Vec<BufferId> = Vec::with_capacity(term.env().buffers.len());
        for decl in term.env().buffers.iter() {
            buf_map.push(res_arena.declare_buffer(*decl));
        }
        let mut uni_map: Vec<UniformId> = Vec::with_capacity(term.env().uniforms.len());
        for decl in term.env().uniforms.iter() {
            uni_map.push(res_arena.declare_uniform(*decl));
        }

        // Lazily declare the two origin-offset uniforms at most once per arena.
        let mut origin_x_slot: Option<UniformId> = None;
        let mut origin_y_slot: Option<UniformId> = None;

        let mut mapped: Vec<Option<ExprId>> = vec![None; dag.len()];

        for n in dag.iter() {
            if !live[n] {
                continue;
            }
            let local_v = scopes[n];

            let pulled_v = local_v.pullback(warp.warp_vars);
            let lift_target = if boundary[n]
                && !pulled_v.depends_on_binder()
                && pulled_v.without(Variance::COORDS).is_const()
                && pulled_v != Variance::COORDS
                && pulled_v != top_out
                && pulled_v.without(top_out).is_const()
                && strict_bound_index(pulled_v).is_some()
            {
                match pulled_v {
                    Variance::CONST => Some(LiftStage::Const),
                    Variance::X => warp.warp_axes[0].map(LiftStage::X),
                    Variance::Y => warp.warp_axes[1].map(LiftStage::Y),
                    _ => None,
                }
            } else {
                None
            };

            let built = match n.get() {
                ExprData::Ref(k) if k.body().is_some() => {
                    let child_top_out = if lift_target.is_some() {
                        pulled_v
                    } else {
                        top_out
                    };
                    let child_res = self.split_kernel(k.kernel(), warp, child_top_out)?;
                    res_arena.push_ref(KernelStore::intern(&child_res))
                }
                ExprData::Apply(k) if k.body().is_some() => {
                    let kids = n.kids();
                    let wx = kids[0];
                    let wy = kids[1];
                    let child_warp = warp.compose(term, [wx, wy], &scopes);
                    let child_top_out = if lift_target.is_some() {
                        pulled_v
                    } else {
                        top_out
                    };
                    let child_res = self.split_kernel(k.kernel(), &child_warp, child_top_out)?;
                    let m_wx = mapped[crate::ir::internal::node_index(wx) as usize]
                        .unwrap_or_else(|| res_arena.push_const(0.0));
                    let m_wy = mapped[crate::ir::internal::node_index(wy) as usize]
                        .unwrap_or_else(|| res_arena.push_const(0.0));
                    res_arena.push_apply(KernelStore::intern(&child_res), m_wx, m_wy)
                }
                _ => NodeRemap {
                    nodes: &mapped,
                    buffers: &buf_map,
                    uniforms: &uni_map,
                }
                .copy_node(&mut res_arena, n),
            };

            let final_id = match lift_target {
                None => built,
                Some(LiftStage::Const) => {
                    let cut_raw = extract_subkernel(&res_arena, built);
                    let cut_kernel = substitute_kernel_vars(&cut_raw, &warp.warp_kernels);
                    let uid = UniformIdentity::mint();
                    let u_slot = res_arena.declare_uniform(UniformDecl {
                        id: uid,
                        default: Some(0.0),
                    });
                    self.const_cuts.push((uid, cut_kernel));
                    res_arena.push_uniform(u_slot)
                }
                Some(LiftStage::X(x_axis)) => {
                    let cut_raw = extract_subkernel(&res_arena, built);
                    let cut_kernel = substitute_kernel_vars(&cut_raw, &warp.warp_kernels);
                    let bid = BufferIdentity::mint();
                    let b_slot = res_arena.declare_buffer(BufferDecl {
                        id: bid,
                        width: self.shape.extent()[0],
                        height: 1,
                    });
                    self.x_cuts.push((bid, cut_kernel));
                    let u_slot = *origin_x_slot.get_or_insert_with(|| {
                        res_arena.declare_uniform(UniformDecl {
                            id: self.strip_origin_x,
                            default: Some(0.0),
                        })
                    });
                    let coord = axis_index_uniform(&mut res_arena, x_axis, u_slot);
                    let zero = res_arena.push_const(0.0);
                    res_arena.push_gather(b_slot, coord, zero)
                }
                Some(LiftStage::Y(y_axis)) => {
                    let cut_raw = extract_subkernel(&res_arena, built);
                    let cut_kernel = substitute_kernel_vars(&cut_raw, &warp.warp_kernels);
                    let bid = BufferIdentity::mint();
                    let b_slot = res_arena.declare_buffer(BufferDecl {
                        id: bid,
                        width: 1,
                        height: self.shape.extent()[1],
                    });
                    self.y_cuts.push((bid, cut_kernel));
                    let u_slot = *origin_y_slot.get_or_insert_with(|| {
                        res_arena.declare_uniform(UniformDecl {
                            id: self.strip_origin_y,
                            default: Some(0.0),
                        })
                    });
                    let zero = res_arena.push_const(0.0);
                    let coord = axis_index_uniform(&mut res_arena, y_axis, u_slot);
                    res_arena.push_gather(b_slot, zero, coord)
                }
            };

            mapped[crate::ir::internal::node_index(n) as usize] = Some(final_id);
        }

        let res_root =
            mapped[crate::ir::internal::node_index(root) as usize].expect("root must be mapped");
        let (compacted, compacted_root) = res_arena.compact(res_root);
        Ok(Kernel::from_parts(compacted, compacted_root))
    }
}

#[derive(Clone, Copy)]
enum LiftStage {
    Const,
    X(u8),
    Y(u8),
}

/// Build the 0-based strip index expression `Var(axis) - Uniform(origin_slot)`.
fn axis_index_uniform(arena: &mut ExprArena, axis: u8, origin_slot: UniformId) -> ExprId {
    let v = arena.push_var(axis);
    let off = arena.push_uniform(origin_slot);
    arena.push_binary(OpKind::Sub, v, off)
}

/// Remapping tables for copying nodes from a source DAG into a target arena.
struct NodeRemap<'a> {
    nodes: &'a [Option<ExprId>],
    buffers: &'a [BufferId],
    uniforms: &'a [UniformId],
}

impl NodeRemap<'_> {
    /// Copy one node from a source DAG into `dst`, remapping its children,
    /// buffer ids, and uniform ids through `self`.
    fn copy_node(&self, dst: &mut ExprArena, node: Node<'_, ExprData>) -> ExprId {
        let child_id = |c: Node<'_, ExprData>| {
            self.nodes[crate::ir::internal::node_index(c) as usize]
                .expect("child must be mapped before parent in topological order")
        };
        match node.get() {
            ExprData::Var(i) => dst.push_var(*i),
            ExprData::Const(lit) => dst.push_lit(*lit),
            ExprData::Param(i) => dst.push_param(*i),
            ExprData::Buffer(id) => dst.push_buffer(self.buffers[id.0 as usize]),
            ExprData::Uniform(id) => dst.push_uniform(self.uniforms[id.0 as usize]),
            ExprData::Ref(k) => dst.push_ref(k.clone()),
            ExprData::Apply(k) => {
                let kids = node.kids();
                let wx = self.nodes[crate::ir::internal::node_index(kids[0]) as usize]
                    .unwrap_or_else(|| dst.push_const(0.0));
                let wy = self.nodes[crate::ir::internal::node_index(kids[1]) as usize]
                    .unwrap_or_else(|| dst.push_const(0.0));
                dst.push_apply(k.clone(), wx, wy)
            }
            ExprData::Op(op) => {
                let kids: Vec<ExprId> = node.children().map(child_id).collect();
                dst.push_nary(*op, &kids)
            }
            ExprData::Fold(header) => {
                let kids = node.kids();
                let init = child_id(kids[0]);
                let step = child_id(kids[1]);
                let mut val_iter = kids[2..].iter().map(|&c| child_id(c));
                let (lo, hi) = header.attach(&mut val_iter);
                dst.push_fold(header.fold(), [lo, hi], [init, step])
            }
            ExprData::Precision(spec) => {
                let kids: Vec<ExprId> = node.children().map(child_id).collect();
                dst.push_precision(spec.clone(), &kids)
            }
            ExprData::Placeholder(id) => crate::ir::internal::push_placeholder(dst, *id),
        }
    }
}

/// Extract the compacted sub-kernel rooted at `root` from `arena`.
fn extract_subkernel(arena: &ExprArena, root: ExprId) -> Kernel {
    extract_subkernel_from_term(arena.term(root))
}

/// Extract a compacted standalone [`Kernel`] from a [`Term`].
fn extract_subkernel_from_term(term: Term<'_>) -> Kernel {
    let mut sub = ExprArena::new();
    let new_root = sub.splice_term(term);
    let (compacted, compacted_root) = sub.compact(new_root);
    Kernel::from_parts(compacted, compacted_root)
}

/// Substitute `Var(0) -> coords[0]` and `Var(1) -> coords[1]` inside `kernel`.
///
/// Fast-paths the identity substitution `(Var(0), Var(1))` with a cheap clone.
fn substitute_kernel_vars(kernel: &Kernel, coords: &[Kernel; 2]) -> Kernel {
    if is_bare_var(&coords[0], 0) && is_bare_var(&coords[1], 1) {
        return kernel.clone();
    }
    let mut arena = ExprArena::new();
    let root = arena.splice_term(kernel.term());
    let x_id = arena.splice_term(coords[0].term());
    let y_id = arena.splice_term(coords[1].term());
    let substituted = arena.substitute_vars_with(root, &[(0, x_id), (1, y_id)]);
    let (compacted, compacted_root) = arena.compact(substituted);
    Kernel::from_parts(compacted, compacted_root)
}

/// True when `kernel` is a bare coordinate leaf `Var(axis)`.
fn is_bare_var(kernel: &Kernel, axis: u8) -> bool {
    matches!(*kernel.term().node().get(), ExprData::Var(v) if v == axis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::linker::v1alpha1::Contract;
    use crate::ir::Uniform;
    use crate::{Lattice, Manifold};

    /// Build a `depth`-level chain `L_depth -> ... -> L_1 -> L_0` where every
    /// layer has substantial `CONST`, `X`-only, `Y`-only, and `XY` residual
    /// work, calling its child via `by_ref()` without inlining.
    fn build_nested_chain(depth: usize, gain: &Uniform) -> Kernel {
        let x = Kernel::x();
        let y = Kernel::y();
        let g = gain.kernel();

        // Layer 0 (leaf): CONST + X + Y + XY.
        let c0 = g.mul(&Kernel::constant(0.25)).exp();
        let x0 = x
            .mul(&Kernel::constant(0.05))
            .sin()
            .add(&x.mul(&Kernel::constant(0.03)).cos());
        let y0 = y
            .mul(&Kernel::constant(0.04))
            .cos()
            .add(&y.mul(&Kernel::constant(0.02)).sin());
        let mut cur = x0
            .mul(&y0)
            .add(&c0)
            .add(&x.mul(&y).mul(&Kernel::constant(1e-5)));

        for level in 1..=depth {
            let s = level as f32;
            let ck = g.mul(&Kernel::constant(0.1 * s)).sin();
            let xk = x
                .mul(&Kernel::constant(0.02 * s))
                .sin()
                .mul(&x.mul(&Kernel::constant(0.015 * s)).cos());
            let yk = y
                .mul(&Kernel::constant(0.03 * s))
                .sin()
                .add(&Kernel::constant(0.5));
            cur = cur
                .by_ref()
                .mul(&Kernel::constant(0.75))
                .add(&xk.mul(&yk))
                .add(&ck);
        }
        cur
    }

    fn eval_linked(linked: &jit_cache::Linked, shape: LatticeShape, _origin: [f32; 2]) -> Vec<f32> {
        let [w, h] = shape.extent().map(|n| n as usize);
        let uniforms: Vec<f32> = linked
            .uniforms
            .iter()
            .map(|u| u.default.unwrap_or(0.0))
            .collect();
        let ctx = CallContext {
            tables: core::ptr::null(),
            uniforms: uniforms.as_ptr(),
        };
        let mut out = vec![0.0_f32; w * h];
        // SAFETY: `uniforms` and `out` are valid for `w * h` elements.
        unsafe {
            linked.kernel.call_tables(ctx, out.as_mut_ptr());
        }
        out
    }

    #[test]
    fn nested_chains_collapse_via_manifold_and_match_inlined_at_depths_1_2_4_6() {
        let extent = [32_u32, 24];
        let shape = LatticeShape::new(extent);
        let [w, h] = extent.map(|n| n as usize);
        let gain = Uniform::new(1.25);

        for depth in [1, 2, 4, 6] {
            let nested = build_nested_chain(depth, &gain);
            let inlined = nested.linked();

            let compiled_inlined = jit_cache::compile(&inlined, shape).expect("compile inlined");
            let manifold = Manifold::compile(&nested, extent);

            let fact = Contract::from_kernel(&nested).factorization;
            let (cc, xc, yc) = manifold
                .cut_counts()
                .expect("nested chain must automatically activate AC factorization");
            assert_eq!(
                cc,
                fact.cut(Variance::CONST).map_or(0, |c| c.wire_fields.len()),
                "CONST cut count mismatch at depth {depth}"
            );
            assert_eq!(
                xc,
                fact.cut(Variance::X).map_or(0, |c| c.wire_fields.len()),
                "X cut count mismatch at depth {depth}"
            );
            assert_eq!(
                yc,
                fact.cut(Variance::Y).map_or(0, |c| c.wire_fields.len()),
                "Y cut count mismatch at depth {depth}"
            );
            assert!(cc > depth);
            assert!(xc > depth);
            assert!(yc > depth);

            let ref_inlined = eval_linked(&compiled_inlined, shape, [0.0, 0.0]);
            let collapsed = Lattice::frame(w, h).collapse(&manifold);
            let baked = Lattice::frame(w, h).bake(&nested);

            let mut max_err_collapse = 0.0_f32;
            let mut max_err_bake = 0.0_f32;
            for (i, &want) in ref_inlined.iter().enumerate() {
                max_err_collapse = max_err_collapse.max((collapsed.buffer()[i] - want).abs());
                max_err_bake = max_err_bake.max((baked.buffer()[i] - want).abs());
            }
            assert!(
                max_err_collapse <= 1e-5,
                "depth {depth}: collapse vs inlined max abs err {max_err_collapse}"
            );
            assert!(
                max_err_bake <= 1e-5,
                "depth {depth}: bake vs inlined max abs err {max_err_bake}"
            );
        }
    }

    #[test]
    fn transpose_warp_lifts_child_x_cut_to_y_stage() {
        let extent = [24_u32, 16];
        let shape = LatticeShape::new(extent);
        let [w, h] = extent.map(|n| n as usize);
        let x = Kernel::x();
        let y = Kernel::y();

        let child = x.mul(&Kernel::constant(0.1)).sin().add(&y);
        let parent = child.by_ref().at([&y, &x]).mul(&Kernel::constant(2.0));

        let manifold = Manifold::compile(&parent, extent);
        let (cc, xc, yc) = manifold
            .cut_counts()
            .expect("transpose warp must activate AC factorization");
        assert_eq!(cc, 0);
        assert_eq!(xc, 0);
        assert_eq!(yc, 1);

        let reference = jit_cache::compile(&parent.linked(), shape).expect("compile ref");
        let expected = eval_linked(&reference, shape, [0.0, 0.0]);
        let got = Lattice::frame(w, h).collapse(&manifold);

        let max_err = got
            .buffer()
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err <= 1e-5, "transpose warp max abs err {max_err}");
    }

    #[test]
    fn coupled_warp_collapses_child_x_cut_to_residual_while_preserving_y_and_const() {
        let extent = [24_u32, 16];
        let shape = LatticeShape::new(extent);
        let [w, h] = extent.map(|n| n as usize);
        let gain = Uniform::new(0.75);
        let x = Kernel::x();
        let y = Kernel::y();

        let child = x
            .mul(&Kernel::constant(0.1))
            .sin()
            .add(&y.mul(&Kernel::constant(0.2)).cos())
            .add(&gain.kernel().exp());
        let parent = child
            .by_ref()
            .at([Kernel::from(x.add(&y)), Kernel::from(&y)]);

        let manifold = Manifold::compile(&parent, extent);
        let (cc, xc, yc) = manifold
            .cut_counts()
            .expect("coupled warp must preserve CONST and Y cuts");
        assert_eq!(cc, 1);
        assert_eq!(xc, 0);
        assert_eq!(yc, 1);

        let reference = jit_cache::compile(&parent.linked(), shape).expect("compile ref");
        let expected = eval_linked(&reference, shape, [0.0, 0.0]);
        let got = Lattice::frame(w, h).collapse(&manifold);

        let max_err = got
            .buffer()
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err <= 1e-5, "coupled warp max abs err {max_err}");
    }

    #[test]
    fn constant_warp_lifts_child_x_cut_to_const_stage() {
        let extent = [20_u32, 12];
        let shape = LatticeShape::new(extent);
        let [w, h] = extent.map(|n| n as usize);
        let u = Uniform::new(1.5);
        let x = Kernel::x();
        let y = Kernel::y();

        let child = x
            .mul(&Kernel::constant(0.5))
            .sin()
            .add(&y.mul(&Kernel::constant(0.2)).cos());
        let parent = child
            .by_ref()
            .at([Kernel::from(u.kernel()), Kernel::from(&y)])
            .add(&x);

        let manifold = Manifold::compile(&parent, extent);
        let (cc, xc, yc) = manifold
            .cut_counts()
            .expect("const warp must lift CONST and Y cuts");
        assert_eq!(cc, 1);
        assert_eq!(xc, 0);
        assert_eq!(yc, 1);

        let reference = jit_cache::compile(&parent.linked(), shape).expect("compile ref");
        let expected = eval_linked(&reference, shape, [0.0, 0.0]);
        let got = Lattice::frame(w, h).collapse(&manifold);

        let max_err = got
            .buffer()
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err <= 1e-5, "const warp max abs err {max_err}");
    }

    #[test]
    fn multithreaded_striped_collapse_and_uniform_overrides_match_reference() {
        let extent = [37_u32, 32];
        let [w, h] = extent.map(|n| n as usize);
        let gain = Uniform::new(1.0);
        let band_y = Uniform::new(0.0);
        let nested = build_nested_chain(3, &gain);
        let shifted = nested.at([Kernel::x(), Kernel::y().add(&band_y.kernel())]);

        let manifold = Arc::new(Manifold::compile(&shifted, extent));
        assert!(manifold.cut_counts().is_some());

        // Collapse across 4 parallel threads on 8-row stripes using explicit `band_y`.
        let threads = 4;
        let band_rows = h / threads;
        let mut out = vec![0.0_f32; w * h];
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (t, chunk) in out.chunks_mut(w * band_rows).enumerate() {
                let prog = Arc::clone(&manifold);
                let y0 = t * band_rows;
                handles.push(s.spawn(move || {
                    let mut block = prog.block();
                    block.set(gain, 2.75).expect("set gain uniform");
                    block.set(band_y, y0 as f32).expect("set band_y uniform");
                    let bound = prog.with_uniforms(&block);
                    Lattice::from_buffer(crate::IndexRange::new(0, 0, w, band_rows), chunk)
                        .collapse(&bound);
                }));
            }
            for h in handles {
                h.join().expect("worker thread panicked");
            }
        });

        let mut block0 = manifold.block();
        block0.set(gain, 2.75).expect("set gain uniform");
        block0.set(band_y, 0.0).expect("set band_y uniform");
        let bound = manifold.with_uniforms(&block0);

        // Compare against raw unfactored linked reference at lattice indices.
        let reference =
            jit_cache::compile(&nested.linked(), LatticeShape::new(extent)).expect("compile ref");
        let uniforms: Vec<f32> = reference
            .uniforms
            .iter()
            .map(|u| {
                if u.id == gain.decl().id {
                    2.75
                } else {
                    u.default.unwrap_or(0.0)
                }
            })
            .collect();
        let ctx = CallContext {
            tables: core::ptr::null(),
            uniforms: uniforms.as_ptr(),
        };
        let mut expected = vec![0.0_f32; w * h];
        // SAFETY: buffers match extent.
        unsafe {
            reference.kernel.call_tables(ctx, expected.as_mut_ptr());
        }

        let max_err = out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= 1e-5,
            "multithreaded striped collapse + uniform override max abs err {max_err}"
        );

        // Also verify `eval()` (1x1 origin) on the same factored manifold.
        let pt = bound.eval();
        let want_pt = expected[0];
        assert!(
            (pt - want_pt).abs() <= 1e-5,
            "eval mismatch: got {pt}, want {want_pt}"
        );
    }

    #[test]
    fn trivial_kernels_do_not_trigger_factorization() {
        let trivial = Kernel::x().add(&Kernel::y());
        let manifold = Manifold::compile(&trivial, [64, 64]);
        assert!(
            manifold.cut_counts().is_none(),
            "trivial x + y must not trigger factorization"
        );

        let linear = Kernel::x().mul(&Kernel::constant(100.0)).add(&Kernel::y());
        let manifold_linear = Manifold::compile(&linear, [64, 64]);
        assert!(
            manifold_linear.cut_counts().is_none(),
            "cheap linear x * 100 + y must not trigger factorization"
        );
    }
}
