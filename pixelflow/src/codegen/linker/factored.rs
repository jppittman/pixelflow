//! A demanded integer lattice, its projected producers and one residual.
//! Every shape gets its own proof and compiled schedule. A fresh binding
//! runs the same schedule against the caller's current tables and uniforms.

use alloc::{sync::Arc, vec::Vec};
use core::cell::RefCell;
use std::sync::RwLock;

use crate::codegen::{emit::CallContext, error::CompileError, jit_cache, platform_frame_model};
use crate::ir::{
    ExprArena, ExprData, ExprId, Kernel, LatticeShape, OpKind, Variance,
    arena::{BufferDecl, BufferIdentity, UniformDecl, UniformIdentity},
    variance::{self, Residual, SpatialImage},
};
use crate::search::{
    representation::JointKey,
    runtime::tiles::{Frequencies, cache_cost::Inputs, operation_matrix},
};

/// Caller-supplied bindings in the order of the original program.
pub struct CallerBindings<'a> {
    pub uniform_decls: &'a [UniformDecl],
    pub uniform_values: &'a [f32],
    pub buffer_decls: &'a [BufferDecl],
    pub table_bases: *const *const f32,
}

/// Dense destination in the caller's current extent.
pub struct OutputPlane {
    pub ptr: *mut f32,
}

#[derive(Clone, Copy)]
enum Wire {
    Output,
    Scalar(UniformIdentity),
    Table(BufferIdentity),
}

struct Stage {
    code: jit_cache::Linked,
    wire: Wire,
    offset: usize,
    image: SpatialImage,
}

enum Output {
    Evaluate(jit_cache::Linked),
    Expand(SpatialImage),
}

struct Plan {
    stages: Vec<Stage>,
    words: usize,
    output: Output,
}

/// Each entry owns its producer shapes, slot declarations and consumer.
pub struct CutStages {
    source: Kernel,
    initial: (LatticeShape, Plan),
    other: RwLock<Vec<(LatticeShape, Arc<Plan>)>>,
}

impl CutStages {
    /// Compile only profitable projections. A direct program remains
    /// available for a different extent even if the initial shape shares work.
    pub fn try_compile(kernel: &Kernel, extent: [u32; 2]) -> Result<Option<Self>, CompileError> {
        let shape = LatticeShape::new(extent);
        let Some(plan) = Plan::project(kernel, shape)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            source: kernel.clone(),
            initial: (shape, plan),
            other: RwLock::default(),
        }))
    }

    fn resized(&self, shape: LatticeShape) -> Arc<Plan> {
        let find = |entries: &[(LatticeShape, Arc<Plan>)]| {
            entries
                .iter()
                .find(|(s, _)| *s == shape)
                .map(|(_, p)| Arc::clone(p))
        };
        if let Some(plan) = find(&self.other.read().expect("cut cache poisoned")) {
            return plan;
        }
        let plan = Plan::project(&self.source, shape)
            .expect("failed to compile resized image")
            .unwrap_or_else(|| Plan {
                stages: Vec::new(),
                words: 0,
                output: Output::Evaluate(
                    jit_cache::compile(&self.source, shape)
                        .expect("failed to compile direct resized program"),
                ),
            });
        let mut table = self.other.write().expect("cut cache poisoned");
        if let Some(hit) = find(&table) {
            return hit;
        }
        let plan = Arc::new(plan);
        table.push((shape, Arc::clone(&plan)));
        plan
    }

    /// Counts of the scalar and two single-axis projections at the initial extent.
    pub fn cut_counts(&self) -> (usize, usize, usize) {
        let mut counts = (0, 0, 0);
        for stage in &self.initial.1.stages {
            match stage.image {
                SpatialImage::POINT => counts.0 += 1,
                SpatialImage::Grid([_, 0]) => counts.1 += 1,
                SpatialImage::Grid([0, _]) => counts.2 += 1,
                _ => {}
            }
        }
        counts
    }

    /// # Safety
    /// The caller provides one live base pointer per declared table and
    /// writable, disjoint storage for the full dense output.
    pub unsafe fn collapse(
        &self,
        extent: [usize; 2],
        bindings: CallerBindings<'_>,
        out: OutputPlane,
    ) {
        let shape =
            LatticeShape::new(extent.map(|n| u32::try_from(n).expect("extent exceeds lattice")));
        let resized;
        let plan = if shape == self.initial.0 {
            &self.initial.1
        } else {
            resized = self.resized(shape);
            &resized
        };
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.values.resize(plan.words, 0.);
            // SAFETY: the allocation stays fixed until all stages return.
            // Each producer writes its own disjoint range.
            unsafe {
                for (i, stage) in plan.stages.iter().enumerate() {
                    let dst = scratch.values.as_mut_ptr().add(stage.offset);
                    let ctx = scratch.bind(&stage.code, &plan.stages[..i], &bindings);
                    stage.code.kernel.call_tables(ctx, dst);
                }
                match &plan.output {
                    Output::Evaluate(code) => {
                        let ctx = scratch.bind(code, &plan.stages, &bindings);
                        code.kernel.call_tables(ctx, out.ptr);
                    }
                    Output::Expand(image) => out.expand(extent, *image, &scratch.values),
                }
            }
        });
    }
}

#[derive(Default)]
struct Scratch {
    values: Vec<f32>,
    uniforms: Vec<f32>,
    tables: Vec<*const f32>,
}

std::thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

impl Scratch {
    unsafe fn bind(
        &mut self,
        code: &jit_cache::Linked,
        stages: &[Stage],
        caller: &CallerBindings<'_>,
    ) -> CallContext {
        self.uniforms.clear();
        for decl in &code.uniforms {
            let value = if let Some(stage) = stages
                .iter()
                .find(|p| matches!(p.wire, Wire::Scalar(id) if id == decl.id))
            {
                self.values[stage.offset]
            } else {
                let slot = caller
                    .uniform_decls
                    .iter()
                    .position(|u| u.id == decl.id)
                    .expect("missing projected uniform binding");
                caller.uniform_values[slot]
            };
            self.uniforms.push(value);
        }
        self.tables.clear();
        for decl in &code.buffers {
            let ptr = if let Some(stage) = stages
                .iter()
                .find(|p| matches!(p.wire, Wire::Table(id) if id == decl.id))
            {
                self.values[stage.offset..].as_ptr()
            } else {
                let slot = caller
                    .buffer_decls
                    .iter()
                    .position(|b| b.id == decl.id)
                    .expect("missing projected table binding");
                // SAFETY: one live base per caller declaration.
                unsafe { *caller.table_bases.add(slot) }
            };
            self.tables.push(ptr);
        }
        CallContext {
            tables: self.tables.as_ptr(),
            uniforms: self.uniforms.as_ptr(),
        }
    }
}

impl OutputPlane {
    unsafe fn expand(&self, [width, height]: [usize; 2], image: SpatialImage, values: &[f32]) {
        let len = width.checked_mul(height).expect("output size overflow");
        // SAFETY: collapse requires disjoint storage for this full extent.
        let output = unsafe { core::slice::from_raw_parts_mut(self.ptr, len) };
        match image {
            SpatialImage::Row { step, .. } => {
                for (i, row) in output.chunks_exact_mut(width).enumerate() {
                    row.copy_from_slice(&values[i * step..][..width]);
                }
            }
            SpatialImage::Grid([dx, dy]) => {
                let dx = if dx == 0 { width } else { dx };
                let dy = if dy == 0 { height } else { dy };
                let cols = width.div_ceil(dx);
                assert_eq!(
                    values.len(),
                    cols * height.div_ceil(dy),
                    "wrong producer extent"
                );
                let band = width.checked_mul(dy).expect("band size overflow");
                for (rows, cells) in output.chunks_mut(band).zip(values.chunks_exact(cols)) {
                    let (first, rest) = rows.split_at_mut(width);
                    if dx == 1 {
                        first.copy_from_slice(cells);
                    } else {
                        for (span, &value) in first.chunks_mut(dx).zip(cells) {
                            span.fill(value);
                        }
                    }
                    for row in rest.chunks_exact_mut(width) {
                        row.copy_from_slice(first);
                    }
                }
            }
        }
    }
}

fn producer(source: &ExprArena, id: ExprId, image: SpatialImage) -> Kernel {
    let mut body = ExprArena::new();
    let mut value = body.splice(source, id);
    if let SpatialImage::Grid(steps) = image {
        let mut replacements = Vec::new();
        for (axis, d) in [0u8, 1].into_iter().zip(steps) {
            if d > 1 {
                let x = body.push_var(axis);
                let scale = body.push_const(d as f32);
                replacements.push((axis, body.push_binary(OpKind::Mul, x, scale)));
            }
        }
        if !replacements.is_empty() {
            value = body.substitute_vars_with(value, &replacements);
        }
    }
    Kernel::from_parts(body, value)
}

fn address(arena: &mut ExprArena, image: SpatialImage) -> [ExprId; 2] {
    match image {
        SpatialImage::Row { step, .. } => {
            let x = arena.push_var(0);
            let y = arena.push_var(1);
            let s = arena.push_const(step as f32);
            let offset = arena.push_binary(OpKind::Mul, y, s);
            [
                arena.push_binary(OpKind::Add, x, offset),
                arena.push_const(0.),
            ]
        }
        SpatialImage::Grid(steps) => core::array::from_fn(|i| match steps[i] {
            0 => arena.push_const(0.),
            1 => arena.push_var(i as u8),
            d => {
                let x = arena.push_var(i as u8);
                let size = arena.push_const(d as f32);
                let pos = arena.push_binary(OpKind::Div, x, size);
                arena.push_unary(OpKind::Floor, pos)
            }
        }),
    }
}

fn lookup(image: SpatialImage, [width, height]: [u32; 2]) -> (Wire, Kernel) {
    let mut a = ExprArena::new();
    let (wire, read) = if image == SpatialImage::POINT {
        let id = UniformIdentity::mint();
        let slot = a.declare_uniform(UniformDecl { id, default: None });
        (Wire::Scalar(id), a.push_uniform(slot))
    } else {
        let id = BufferIdentity::mint();
        let slot = a.declare_buffer(BufferDecl { id, width, height });
        let [x, y] = address(&mut a, image);
        (Wire::Table(id), a.push_gather(slot, x, y))
    };
    (wire, Kernel::from_parts(a, read))
}

impl Plan {
    fn project(kernel: &Kernel, shape: LatticeShape) -> Result<Option<Self>, CompileError> {
        use SpatialImage as S;
        let extent = shape.extent();
        if extent
            .iter()
            .any(|&n| n <= 1 || u64::from(n) > crate::ir::Fold::EXACT_BOUND)
        {
            return Ok(None);
        }
        // A bare table application only changes the address. The
        // ordinary traversal already hoists its invariant arithmetic.
        let named = kernel.root().descendants().any(|n| match n.get() {
            ExprData::Ref(k) | ExprData::Apply(k) => {
                !matches!(*k.kernel().root(), ExprData::Op(OpKind::Gather))
            }
            _ => false,
        });
        let linked = kernel.linked();
        // Substitution under a derivative would change its calculus. A
        // raw read may require a guard that only exists in the consumer.
        if linked.term().has_precision()
            || linked.root().descendants().any(|n| {
                matches!(
                    *n,
                    ExprData::Op(OpKind::Dwrt | OpKind::RawGather)
                        | ExprData::Param(_)
                        | ExprData::Placeholder(_)
                )
            })
        {
            return Ok(None);
        }
        let mut source = ExprArena::new();
        let root = source.splice_term(linked.term());
        let term = source.term(root);
        let images = JointKey::integer_images(term, shape);
        let dag = source.dag();
        let output = term.node();
        let image = images[output];
        let is_address = |n: crate::ir::Node<'_, ExprData>| {
            matches!(images[n], S::Row { .. }) && n.children().all(|c| images[c] != images[n])
        };
        let size = |image: S| {
            let [w, h] = image.extent(extent);
            u64::from(w) * u64::from(h)
        };
        // Compare the same operation matrix at the two schedules. A named
        // reader can call its producer at every point. An ordinary row traversal
        // already hoists its invariant and second-axis operations.
        let model = platform_frame_model();
        let profitable = |field: &Kernel, image: S, read: Option<&Kernel>| {
            let counts = operation_matrix(field, &model.costs);
            let grid = image.extent(shape.extent());
            let area = shape.evals(Variance::COORDS);
            let visits = if named && read.is_some() {
                Frequencies([area; 4])
            } else {
                Frequencies::rows(shape)
            };
            let removed = visits.price(&counts, &model.costs);
            let stores = u128::from(grid[0]) * u128::from(grid[1]);
            let fill = Frequencies::rows(LatticeShape::new(grid)).price(&counts, &model.costs);
            let mut inputs = Inputs {
                removed,
                ..Inputs::plane(
                    fill.checked_add(stores).expect("fill cost overflow"),
                    stores,
                )
            };
            match (image, read) {
                (_, None) => inputs.read = area.into(),
                (SpatialImage::POINT, _) => {}
                (SpatialImage::Grid([0, _]), _) => inputs.y_reads = shape.extent()[1].into(),
                (SpatialImage::Grid([_, 0]), _) => inputs.x_reads = area.into(),
                (SpatialImage::Row { .. }, _) => inputs.read = area.into(),
                // Price the actual address program, including its gather, when
                // replacing a read with the same repeated-index traversal.
                (SpatialImage::Grid([dx, dy]), Some(read)) if dx > 1 && dy > 1 => {
                    let ops = operation_matrix(read, &model.costs);
                    inputs.read = Frequencies::rows(shape).price(&ops, &model.costs);
                }
                (SpatialImage::Grid(_), _) => inputs.xy_reads = area.into(),
            }
            let scores = model.calls.score(inputs);
            scores.materialize < scores.direct
        };
        if !matches!(image, S::POINT | S::FULL | S::Grid([1, 0] | [0, 1]))
            && size(image) <= crate::ir::Fold::EXACT_BOUND
            && !is_address(output)
            && profitable(&linked, image, None)
        {
            let field = producer(&source, root, image);
            let code = jit_cache::compile(&field, LatticeShape::new(image.extent(extent)))?;
            let stage = Stage {
                code,
                wire: Wire::Output,
                offset: 0,
                image,
            };
            return Ok(Some(Self {
                stages: alloc::vec![stage],
                words: usize::try_from(size(image)).expect("image exceeds address space"),
                output: Output::Expand(image),
            }));
        }

        let mut boundary = dag.side_table(false);
        for n in output.descendants() {
            for c in variance::live_children(n) {
                // Avoid separating a product from the operation that
                // can consume it with a single rounding.
                let fused =
                    matches!(n.kind(), OpKind::Add | OpKind::Sub) && c.kind() == OpKind::Mul;
                boundary[c] |= !fused && size(images[c]) < size(images[n]);
            }
        }
        let mut stages = Vec::new();
        let mut words = 0usize;
        let mut consumer = ExprArena::new();
        let mut residual = Residual {
            source: &source,
            root,
            key: Vec::new(),
        };
        let mut reads = Vec::new();
        for n in dag.iter().filter(|&n| boundary[n]) {
            let image = images[n];
            if image == S::FULL
                || size(image) > crate::ir::Fold::EXACT_BOUND
                || !matches!(*n, ExprData::Op(_))
                || n.free_index().is_some()
                || is_address(n)
                || (n.kind() == OpKind::Floor && matches!(image, S::Grid([0, d] | [d, 0]) if d > 1))
            {
                continue;
            }
            let extent = image.extent(extent);
            residual.root = source.id_of(n);
            let id = residual.apply(&mut consumer, &reads);
            let field = producer(&consumer, id, S::FULL);
            let (wire, read) = lookup(image, extent);
            if !profitable(&field, image, Some(&read)) {
                continue;
            }
            let field = if matches!(image, S::Grid([x,y]) if x>1 || y>1) {
                producer(&consumer, id, image)
            } else {
                field
            };
            let code = jit_cache::compile(&field, LatticeShape::new(extent))?;
            stages.push(Stage {
                code,
                wire,
                offset: words,
                image,
            });
            words = words
                .checked_add(usize::try_from(size(image)).expect("image exceeds address space"))
                .expect("producer scratch overflow");
            residual.key.push(source.id_of(n));
            reads.push(consumer.splice_term(read.term()));
        }
        residual.root = root;
        if stages.is_empty() {
            return Ok(None);
        }
        let value = residual.apply(&mut consumer, &reads);
        let (consumer, value) = consumer.compact(value);
        let field = Kernel::from_parts(consumer, value);
        let code = jit_cache::compile(&field, shape)?;
        Ok(Some(Self {
            stages,
            words,
            output: Output::Evaluate(code),
        }))
    }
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
        // Each X read is paid at every point. Use three transcendental
        // operations per X field so every target profits from the cut.
        let x0 = x
            .mul(&Kernel::constant(0.05))
            .sin()
            .add(&x.mul(&Kernel::constant(0.03)).cos())
            .sin();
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
                .mul(&x.mul(&Kernel::constant(0.015 * s)).cos())
                .sin();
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

    fn eval_linked(linked: &jit_cache::Linked, shape: LatticeShape) -> Vec<f32> {
        let [w, h] = shape.extent().map(|n| n as usize);
        assert!(linked.buffers.is_empty(), "reference requires a table");
        let uniforms: Vec<f32> = linked
            .uniforms
            .iter()
            .map(|u| u.default.expect("missing default in reference"))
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

            let ref_inlined = eval_linked(&compiled_inlined, shape);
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
        let parent = child.by_ref().at(&y, &x).mul(&Kernel::constant(2.0));

        let manifold = Manifold::compile(&parent, extent);
        let (cc, xc, yc) = manifold
            .cut_counts()
            .expect("transpose warp must activate AC factorization");
        assert_eq!(cc, 0);
        assert_eq!(xc, 0);
        assert_eq!(yc, 1);

        let reference = jit_cache::compile(&parent.linked(), shape).expect("compile ref");
        let expected = eval_linked(&reference, shape);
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
        let parent = child.by_ref().at(x.add(&y), &y);

        let manifold = Manifold::compile(&parent, extent);
        let (cc, xc, yc) = manifold
            .cut_counts()
            .expect("coupled warp must preserve CONST and Y cuts");
        assert_eq!(cc, 1);
        assert_eq!(xc, 0);
        assert_eq!(yc, 1);

        let reference = jit_cache::compile(&parent.linked(), shape).expect("compile ref");
        let expected = eval_linked(&reference, shape);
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
        let parent = child.by_ref().at(u.kernel(), &y).add(&x);

        let manifold = Manifold::compile(&parent, extent);
        let (cc, xc, yc) = manifold
            .cut_counts()
            .expect("const warp must lift CONST and Y cuts");
        assert_eq!(cc, 1);
        assert_eq!(xc, 0);
        assert_eq!(yc, 1);

        let reference = jit_cache::compile(&parent.linked(), shape).expect("compile ref");
        let expected = eval_linked(&reference, shape);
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
        let shifted = nested.at(Kernel::x(), Kernel::y().add(&band_y.kernel()));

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

    #[test]
    fn the_address_must_hold_for_every_input_and_every_point() {
        use SpatialImage as S;
        let x = Kernel::x();
        let y = Kernel::y();
        let c = Kernel::constant;
        let image = |field: Kernel| {
            let linked = field.linked();
            JointKey::integer_images(linked.term(), LatticeShape::new([87, 63]))[linked.root()]
        };
        let bucket = |i: &Kernel, d: f32| i.div(&c(d)).floor();
        let centered = x.sub(&c(40.)).mul(&c(1.)).add(&c(40.));
        let a = bucket(&centered, 20.);
        let b = bucket(&y, 16.);
        assert_eq!(image(a.add(&b).sin()), S::Grid([20, 16]));
        assert_eq!(image(a.add(&bucket(&x, 10.))), S::Grid([10, 0]));
        assert_eq!(image(a.add(&bucket(&x, 16.))), S::Grid([1, 0]));
        assert_eq!(image(a.add(&b).add(&x)), S::Grid([1, 16]));
        assert_eq!(
            image(x.add(&y.mul(&c(2.))).exp()),
            S::Row { step: 2, keys: 211 }
        );
        let shift = Uniform::new(0.);
        assert_eq!(image(bucket(&x.add(&shift.kernel()), 20.)), S::Grid([1, 0]));
        assert_eq!(
            image(x.div(&Uniform::new(20.).kernel()).floor()),
            S::Grid([1, 0])
        );
        assert_eq!(image(x.mul(&c(1. / 25.)).floor()), S::Grid([1, 0]));
    }

    // Match the in-range approximation contract in transcendental_jit.
    const EXP_REL_TOL: f32 = 2e-4;

    #[test]
    fn overlapping_rows_share_the_exponential_and_rebind_its_other_input() {
        let x = Kernel::x();
        let y = Kernel::y();
        let u = Uniform::new(0.125);
        let h = x.add(&y).mul(&Kernel::constant(-1. / 256.));
        let kernel = h.add(&u.kernel()).exp();
        let extent = [480, 270];
        let plan = CutStages::try_compile(&kernel, extent)
            .unwrap()
            .expect("shared row");
        assert_eq!(plan.initial.1.words, 749);
        assert!(matches!(
            plan.initial.1.output,
            Output::Expand(SpatialImage::Row { step: 1, keys: 749 })
        ));
        let program = Manifold::compile(&kernel, extent);
        for value in [0.125, -0.25] {
            let mut block = program.block();
            block.set(u, value).unwrap();
            let bound = program.with_uniforms(&block);
            for [w, h] in [[480, 270], [17, 11], [1, 1]] {
                let grid = Lattice::frame(w, h);
                let actual = grid.collapse(&bound);
                for (i, &got) in actual.buffer().iter().enumerate() {
                    let want = (value - (i % w + i / w) as f32 / 256.).exp();
                    assert!(
                        (got - want).abs() <= EXP_REL_TOL * want,
                        "{w}x{h} at {i}: {got} != {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_table_reader_runs_once_per_cell_including_partial_edges() {
        let c = Kernel::constant;
        let x = Kernel::x();
        let y = Kernel::y();
        let label = |axis: &Kernel| axis.div(&c(20.)).floor();
        let index = label(&x).add(&label(&y).mul(&c(24.)));
        let values: Vec<f32> = (0..336).map(|i| (i % 17) as f32).collect();
        let table = crate::DiscreteManifold::new(values.clone(), 336, 1).kernel();
        let sample = table.at(&index, c(0.));
        let square = sample.mul(&sample);
        let field = square.mul(&square);
        let extent = [480, 270];
        let plan = CutStages::try_compile(&field, extent)
            .unwrap()
            .expect("cell image");
        assert_eq!(plan.initial.1.words, 24 * 14);
        assert!(matches!(
            plan.initial.1.output,
            Output::Expand(SpatialImage::Grid([20, 20]))
        ));
        let program = Manifold::compile(&field, extent);
        for [w, h] in [[480, 270], [83, 43], [7, 5]] {
            let result = Lattice::frame(w, h).collapse(&program);
            for (i, &got) in result.buffer().iter().enumerate() {
                let q = values[(i % w) / 20 + 24 * ((i / w) / 20)];
                let expected = q.powi(4);
                assert!(
                    (got - expected).abs() <= 1e-5 * expected.max(1.),
                    "at {i}: {got} != {expected}"
                );
            }
        }
    }

    #[test]
    fn an_independent_reader_keeps_the_full_domain_around_a_small_image() {
        let x = Kernel::x();
        let y = Kernel::y();
        let c = Kernel::constant;
        let sum = x.add(&y);
        let producer = sum.mul(&c(-1. / 256.)).exp();
        let field = producer.add(&x.mul(&y));
        let extent = [48, 35];
        let plan = CutStages::try_compile(&field, extent)
            .unwrap()
            .expect("interior row");
        assert!(matches!(plan.initial.1.output, Output::Evaluate(_)));
        assert!(
            plan.initial
                .1
                .stages
                .iter()
                .any(|s| matches!(s.image, SpatialImage::Row { step: 1, keys: 82 }))
        );
        let got = Lattice::frame(48, 35).bake(&field);
        for (i, &v) in got.buffer().iter().enumerate() {
            let (x, y) = ((i % 48) as f32, (i / 48) as f32);
            let e = (-(x + y) / 256.).exp();
            let expected = e + x * y;
            let tolerance = EXP_REL_TOL * e + f32::EPSILON * expected;
            assert!(
                (v - expected).abs() <= tolerance,
                "at {i}: {v} != {expected}"
            );
        }
        let bad = sum.add(&x.mul(&y)).exp();
        let images = JointKey::integer_images(bad.term(), LatticeShape::new(extent));
        assert_eq!(images[bad.root()], SpatialImage::FULL);
        assert!(
            CutStages::try_compile(&producer.dx(), extent)
                .unwrap()
                .is_none()
        );
    }
}
