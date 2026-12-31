//! From a term to a guarded loop nest at the target vector width.
mod product;
pub(crate) mod rows;
use crate::codegen::error::CompileError;
use crate::codegen::pass::Pass;
use crate::codegen::program::{
    Batches, Collapse, Domain, Factored, Layout, Lowered, Nest, Own, arena_to_schedule,
};
use crate::codegen::program::{Flow, ScopedSchedule};
use crate::ir::arena::{ExprArena, ExprId, UniformDecl, UniformId, UniformIdentity};
use crate::ir::kind::{OpKind, OpSet};
use crate::ir::{ExprData, Node, Term};
use crate::search::{egraph::decision::SearchModel, runtime::ProductFold};
use core::marker::PhantomData;
use product::AttachProduct;
pub(crate) use rows::Rows;

/// The two per-call scalars every collapse reads: where the lattice's sample
/// `(0, 0)` lies, `x0` then `y0`.
///
/// Declared as uniforms by `program::lattice::collapse`, so the arena names
/// them the way it names any per-call scalar and the emitter loads them the
/// way it loads any uniform — once per call, broadcast. What is particular
/// to them is *where*: not in the link's block, whose layout is the
/// caller's, but in a block of their own, the context entry after the
/// link's (see `KernelFn`). One identity
/// per axis for the whole process, minted once, so every arena declares the
/// same two instances and [`origin_slots`] can find them by identity
/// afterwards.
fn origin() -> [UniformDecl; 2] {
    static ORIGIN: std::sync::OnceLock<[UniformDecl; 2]> = std::sync::OnceLock::new();
    *ORIGIN.get_or_init(|| {
        [0.0, 0.0].map(|default| UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(default),
        })
    })
}

/// The uniform slots [`origin`]'s two instances hold in a legalized arena —
/// the two `program::lattice::collapse` declared, which is why they are always
/// present.
fn origin_slots(arena: &ExprArena) -> [UniformId; 2] {
    origin().map(|decl| {
        let slot = arena
            .uniforms()
            .iter()
            .position(|d| d.id == decl.id)
            .unwrap_or_else(|| panic!("a legalized arena declares the origin; this one does not"));
        UniformId(slot as u64)
    })
}

/// `passes::legalize_front`: names and derivatives, before the lattice.
///
/// The front of the chain and the one place a term enters the open phase:
/// `legalize_front` is an arena pass (`pixelflow-ir` owns it), so the term is
/// spliced into an arena of its own here, once, and every stage below
/// works on that.
struct Front<'a, 'm>(PhantomData<Term<'a>>, Batches<'m>);

impl<'a> Pass for Front<'a, '_> {
    type Input = Term<'a>;
    type Output = (ExprArena, ExprId);

    fn run(self, term: Self::Input) -> Result<Self::Output, CompileError> {
        let mut arena = ExprArena::new();
        let root = arena.splice_term(term);
        if matches!(self.1, Batches::Caller(_)) {
            assert!(
                !arena.at(root).descendants().any(|node| matches!(
                    node.get(),
                    ExprData::Apply(_) | ExprData::Op(OpKind::Dwrt)
                )),
                "open application in closed native caller"
            );
            return Ok((arena, root));
        }
        crate::ir::passes::legalize_front(&arena, root).map_err(CompileError::Legalize)
    }
}

/// `passes::legalize_back`: the optional word ops, reads, transcendentals and the
/// value-bound guard, after the lattice.
///
/// `native` is the target's: the optional ops (`Lookup`, `Popcount`,
/// `UAddSat`, `BitMatXor`, `BitMatOr`) it has an instruction for. A `Lookup`
/// keeps its instruction only where its row is the same in every lane, and a
/// nibble product only where its matrix is. Row products may vary by lane. Every
/// other is written in word arithmetic by `legalize_back`.
struct Back {
    native: Native,
}

#[derive(Clone, Copy)]
pub(crate) struct Native {
    pub ops: OpSet,
    pub xor: crate::codegen::program::XorLayout,
    pub lowering: crate::ir::passes::LoweringTarget,
}

impl Native {
    pub(crate) const fn cpu(ops: OpSet, xor: crate::codegen::program::XorLayout) -> Self {
        Self {
            ops,
            xor,
            lowering: crate::ir::passes::LoweringTarget::CPU,
        }
    }

    pub(crate) const fn with_lowering(
        mut self,
        lowering: crate::ir::passes::LoweringTarget,
    ) -> Self {
        self.lowering = lowering;
        self
    }

    /// The lowering, with a mixed byte dot product written through the
    /// signed one where the target has that and not the mixed one.
    fn mixed_dot(&self) -> crate::ir::passes::LoweringTarget {
        let through_signed = self.ops.contains(OpKind::IDot) && !self.ops.contains(OpKind::UIDot);
        if !through_signed {
            return self.lowering;
        }
        crate::ir::passes::LoweringTarget {
            mixed_dot: crate::ir::passes::MixedDot::ThroughSigned,
            ..self.lowering
        }
    }
}

impl From<OpSet> for Native {
    fn from(ops: OpSet) -> Self {
        Self::cpu(ops, crate::codegen::program::XorLayout::Rows)
    }
}

impl Pass for Back {
    type Input = Factored;
    type Output = Factored;

    fn run(self, factored: Self::Input) -> Result<Self::Output, CompileError> {
        let lane = factored.traversal.lane.var();
        let variance = crate::ir::variance::table(factored.arena.dag());
        let keep = |node: Node<'_, ExprData>| {
            let ExprData::Op(op) = *node else {
                return false;
            };
            let kids = node.kids();
            // What must be one table for the whole batch.
            let table = match op {
                OpKind::Lookup => &kids[1..2],
                OpKind::BitMatXor
                    if self.native.xor == crate::codegen::program::XorLayout::Nibbles =>
                {
                    &kids[..2]
                }
                OpKind::BitMatOr => &kids[..2],
                _ => &[],
            };
            self.native.ops.contains(op) && table.iter().all(|&n| variance[n].is_invariant_in(lane))
        };
        let (arena, root) =
            self.native
                .mixed_dot()
                .legalize_back(&factored.arena, factored.root, &keep);
        Ok(Factored {
            arena,
            root,
            ..factored
        })
    }
}

/// Post-`Collapse` variance-guided affine hoisting across the column loop:
/// reassociates `col`-invariant addends out of `inv + var` sums and distributes
/// `col`-invariant scales across single-use `inv + var` sums so the invariant
/// part hoists to the row or call prologue.
struct HoistAffine;

impl Pass for HoistAffine {
    type Input = Factored;
    type Output = Factored;

    fn run(self, mut factored: Self::Input) -> Result<Self::Output, CompileError> {
        let col = factored.traversal.col.var();
        let arena = &mut factored.arena;
        let (is_inv, has_inv_add_consumer, used_by_abs, nodes, root_idx) = {
            let dag = arena.dag();
            let variance = crate::ir::variance::table(dag);
            let mut live = dag.side_table(false);
            let mut readers = dag.side_table(0u32);
            let mut pos = dag.side_table(0usize);
            for (idx, n) in dag.iter().enumerate() {
                pos[n] = idx;
            }
            let root_node = arena.at(factored.root);
            live[root_node] = true;
            for n in dag.iter().rev() {
                if !live[n] {
                    continue;
                }
                for c in n.children() {
                    live[c] = true;
                    readers[c] += 1;
                }
            }
            let mut is_inv = Vec::with_capacity(dag.len());
            let mut has_inv_add_consumer = vec![false; dag.len()];
            let mut used_by_abs = vec![false; dag.len()];
            let mut nodes = Vec::with_capacity(dag.len());
            for n in dag.iter() {
                is_inv.push(variance[n].is_invariant_in(col));
                let kids: Vec<usize> = n.children().map(|c| pos[c]).collect();
                let kind = match *n.get() {
                    ExprData::Op(op) => NodeKind::Op(op),
                    ExprData::Fold(header) => NodeKind::Reduce(header),
                    _ => NodeKind::Opaque,
                };
                nodes.push((arena.id_of(n), live[n], readers[n], kind, kids));
            }
            for &(_, is_live, _, kind, ref kids) in &nodes {
                if !is_live {
                    continue;
                }
                if let (NodeKind::Op(OpKind::Abs), &[a]) = (kind, kids.as_slice()) {
                    used_by_abs[a] = true;
                } else if let (NodeKind::Op(OpKind::Add), &[a, b]) = (kind, kids.as_slice()) {
                    if is_inv[a] && !is_inv[b] {
                        has_inv_add_consumer[b] = true;
                    } else if is_inv[b] && !is_inv[a] {
                        has_inv_add_consumer[a] = true;
                    }
                } else if let (NodeKind::Op(OpKind::Sub), &[a, b]) = (kind, kids.as_slice())
                    && is_inv[b]
                    && !is_inv[a]
                {
                    has_inv_add_consumer[a] = true;
                }
            }
            (
                is_inv,
                has_inv_add_consumer,
                used_by_abs,
                nodes,
                pos[root_node],
            )
        };

        #[derive(Copy, Clone)]
        enum NodeKind {
            Op(OpKind),
            Reduce(crate::ir::fold::FoldHeader),
            Opaque,
        }

        let mut mapped: Vec<ExprId> = nodes.iter().map(|&(id, ..)| id).collect();
        let mut split: Vec<Option<(ExprId, ExprId)>> = vec![None; nodes.len()];
        let mut changed = false;

        for (idx, &(_, is_live, _r, kind, ref kids)) in nodes.iter().enumerate() {
            if !is_live {
                continue;
            }
            let kid_changed = kids.iter().any(|&k| mapped[k] != nodes[k].0);
            let op = match kind {
                NodeKind::Op(op) => op,
                NodeKind::Reduce(header) => {
                    if kid_changed {
                        let new_kids: Vec<ExprId> = kids.iter().map(|&k| mapped[k]).collect();
                        let mut value_kids = new_kids[2..].iter().copied();
                        let lo = header.lo().map(|()| value_kids.next().expect("lo bound"));
                        let hi = header.hi().map(|()| value_kids.next().expect("hi bound"));
                        mapped[idx] =
                            arena.push_fold(header.fold(), [lo, hi], [new_kids[0], new_kids[1]]);
                        changed = true;
                    }
                    continue;
                }
                NodeKind::Opaque => {
                    // Confine opacity to this subtree: `mapped` already holds
                    // the node itself, so unrelated siblings still hoist.
                    continue;
                }
            };
            match (op, kids.as_slice()) {
                (OpKind::Add, &[a, b]) => {
                    let (ma, mb) = (mapped[a], mapped[b]);
                    if is_inv[a] && !is_inv[b] {
                        if let Some((inv_b, var_b)) = split[b] {
                            let inv = arena.push_binary(OpKind::Add, ma, inv_b);
                            let res = arena.push_binary(OpKind::Add, inv, var_b);
                            mapped[idx] = res;
                            split[idx] = Some((inv, var_b));
                            changed = true;
                        } else {
                            if kid_changed {
                                mapped[idx] = arena.push_binary(OpKind::Add, ma, mb);
                            }
                            split[idx] = Some((ma, mb));
                        }
                    } else if is_inv[b] && !is_inv[a] {
                        if let Some((inv_a, var_a)) = split[a] {
                            let inv = arena.push_binary(OpKind::Add, inv_a, mb);
                            let res = arena.push_binary(OpKind::Add, inv, var_a);
                            mapped[idx] = res;
                            split[idx] = Some((inv, var_a));
                            changed = true;
                        } else {
                            if kid_changed {
                                mapped[idx] = arena.push_binary(OpKind::Add, ma, mb);
                            }
                            split[idx] = Some((mb, ma));
                        }
                    } else if kid_changed {
                        mapped[idx] = arena.push_binary(OpKind::Add, ma, mb);
                    }
                }
                (OpKind::Sub, &[a, b]) => {
                    let (ma, mb) = (mapped[a], mapped[b]);
                    // Preserve `Abs(Sub(...))` so backends can fuse it into a
                    // single `FABD` instead of `FADD + FABS`.
                    if is_inv[b] && !is_inv[a] && !used_by_abs[idx] {
                        if let Some((inv_a, var_a)) = split[a] {
                            let inv = arena.push_binary(OpKind::Sub, inv_a, mb);
                            let res = arena.push_binary(OpKind::Add, inv, var_a);
                            mapped[idx] = res;
                            split[idx] = Some((inv, var_a));
                            changed = true;
                        } else if kid_changed {
                            mapped[idx] = arena.push_binary(OpKind::Sub, ma, mb);
                        }
                    } else if kid_changed {
                        mapped[idx] = arena.push_binary(OpKind::Sub, ma, mb);
                    }
                }
                (OpKind::Mul, &[a, b]) => {
                    // Only distribute `inv_scale * (inv_base + var)` when BOTH
                    // the input sum AND this product itself have a single live
                    // reader and feed an outer `Add`/`Sub` that can absorb
                    // `inv_scale * inv_base`. A shared or bare
                    // `scale * (origin_x + col)` is left as written, so a clock
                    // two readers share is the same value however a run is cut
                    // into chunks.
                    //
                    // That is all this guard keeps. A sum regrouped above
                    // (`X + c` as `(x0 + c) + col`) and a product distributed
                    // here round in an order that depends on the origin, so
                    // such a value can differ in its last place between two
                    // chunkings: within the tolerance the language promises,
                    // not bit-stable.
                    let (ma, mb) = (mapped[a], mapped[b]);
                    if is_inv[a]
                        && !is_inv[b]
                        && nodes[b].2 == 1
                        && nodes[idx].2 == 1
                        && has_inv_add_consumer[idx]
                    {
                        if let Some((inv_b, var_b)) = split[b] {
                            let inv = arena.push_binary(OpKind::Mul, ma, inv_b);
                            let var = arena.push_binary(OpKind::Mul, ma, var_b);
                            let res = arena.push_binary(OpKind::Add, inv, var);
                            mapped[idx] = res;
                            split[idx] = Some((inv, var));
                            changed = true;
                        } else if kid_changed {
                            mapped[idx] = arena.push_binary(OpKind::Mul, ma, mb);
                        }
                    } else if is_inv[b]
                        && !is_inv[a]
                        && nodes[a].2 == 1
                        && nodes[idx].2 == 1
                        && has_inv_add_consumer[idx]
                    {
                        if let Some((inv_a, var_a)) = split[a] {
                            let inv = arena.push_binary(OpKind::Mul, inv_a, mb);
                            let var = arena.push_binary(OpKind::Mul, var_a, mb);
                            let res = arena.push_binary(OpKind::Add, inv, var);
                            mapped[idx] = res;
                            split[idx] = Some((inv, var));
                            changed = true;
                        } else if kid_changed {
                            mapped[idx] = arena.push_binary(OpKind::Mul, ma, mb);
                        }
                    } else if kid_changed {
                        mapped[idx] = arena.push_binary(OpKind::Mul, ma, mb);
                    }
                }
                _ if kid_changed => {
                    let new_kids: Vec<ExprId> = kids.iter().map(|&k| mapped[k]).collect();
                    let new_id = arena.push_nary(op, &new_kids);
                    mapped[idx] = new_id;
                }
                _ => {}
            }
        }

        if changed {
            factored.root = mapped[root_idx];
        }
        Ok(factored)
    }
}

pub(crate) fn legalization_for<'a, 'm>(
    grid: crate::codegen::program::half::Grid,
    lanes: u32,
    native: impl Into<Native>,
    batches: Batches<'m>,
) -> impl Pass<Input = Term<'a>, Output = Factored> {
    let domain = Domain {
        shape: grid.shape,
        origin: origin(),
        fixed_origin: grid.origin,
    };
    Front(PhantomData, batches)
        .then(Collapse {
            domain,
            lanes,
            batches,
        })
        .then(HoistAffine)
        .then(Back {
            native: native.into(),
        })
}

/// `arena_to_schedule`: a legalized arena to the flat schedule the later
/// stages read.
pub(crate) struct Lower(pub crate::codegen::program::XorLayout);

impl Pass for Lower {
    type Input = Factored;
    type Output = Lowered;

    fn run(self, factored: Self::Input) -> Result<Self::Output, CompileError> {
        let Factored {
            arena,
            root,
            traversal,
        } = factored;
        let (schedule, value) =
            arena_to_schedule(&arena, root, origin_slots(&arena), Some(&traversal), self.0);
        Ok(Lowered {
            schedule,
            value,
            traversal,
        })
    }
}

struct BindArguments<'m>(Batches<'m>);
impl Pass for BindArguments<'_> {
    type Input = Lowered;
    type Output = Lowered;
    fn run(self, mut program: Lowered) -> Result<Lowered, CompileError> {
        use crate::codegen::program::ScheduledOp;
        if matches!(self.0, Batches::Callee) {
            for def in &mut program.schedule {
                def.op = match def.op {
                    ScheduledOp::Lanes => ScheduledOp::Argument(0),
                    ScheduledOp::Var(b) if b == program.traversal.row => ScheduledOp::Argument(1),
                    _ => continue,
                };
            }
        }
        Ok(program)
    }
}

/// Instruction selection accepts only the result of the entire pass chain.
/// No mutable access to the finished schedule escapes this module.
pub(crate) struct Ready(ScopedSchedule<Flow>, u32);

impl Ready {
    pub(crate) fn lanes(&self) -> u32 {
        self.1
    }
}

impl core::ops::Deref for Ready {
    type Target = ScopedSchedule<Flow>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub(crate) fn schedule_for_batches(
    grid: impl Into<crate::codegen::program::half::Grid>,
    lanes: u32,
    native: impl Into<Native>,
    model: &SearchModel,
) -> Schedule<'_> {
    Schedule {
        grid: grid.into(),
        lanes,
        native: native.into(),
        model,
        product: None,
        batches: Batches::Independent(model),
    }
}

pub(crate) struct Schedule<'m> {
    grid: crate::codegen::program::half::Grid,
    lanes: u32,
    native: Native,
    model: &'m SearchModel,
    product: Option<ProductFold>,
    batches: Batches<'m>,
}

impl Schedule<'_> {
    pub(crate) fn product(mut self, product: Option<ProductFold>) -> Self {
        if product.is_some() {
            self.batches = Batches::Product;
        }
        self.product = product;
        self
    }
    fn definition(mut self) -> Self {
        self.batches = Batches::Callee;
        self
    }
    fn caller(mut self) -> Self {
        self.batches = Batches::Caller(self.model);
        self
    }
}

impl<'a> Pass for Schedule<'a> {
    type Input = Term<'a>;
    type Output = Ready;
    fn run(self, term: Self::Input) -> Result<Ready, CompileError> {
        let Self {
            grid,
            lanes,
            native,
            batches,
            product,
            model,
        } = self;
        let scoped = legalization_for(grid, lanes, native, batches)
            .then(Lower(native.xor))
            .then(BindArguments(batches))
            .then(Nest)
            .then(Own)
            .then(Layout)
            .then(AttachProduct(product))
            .then(crate::codegen::program::JoinGuards(model))
            .then(crate::codegen::program::PriceCounters(model))
            .run(term)?;
        Ok(Ready(scoped, lanes))
    }
}

#[cfg(test)]
mod hoist_affine_tests {
    use crate::ir::fold::Monoid;
    use crate::ir::{Kernel, LatticeShape};

    #[test]
    fn reduce_with_splittable_sum_and_affine_sibling_hoists_and_matches_oracle() {
        // Reduce containing a splittable sum over X + (Y + k), plus an independent
        // affine sibling (X + (Y + 10)). Neither cancels the other.
        let red = Kernel::over_values(
            Monoid::SUM,
            &Kernel::constant(0.0),
            &Kernel::constant(4.0),
            |k| Kernel::x().add(&Kernel::y().add(k)),
        );
        let sibling = Kernel::x().add(&Kernel::y().add(&Kernel::constant(10.0)));
        let combined = red.add(&sibling);

        let shape = LatticeShape::new([8, 4]);
        let compiled =
            crate::codegen::jit_cache::compile(&combined, shape).expect("compile combined kernel");
        let mut out = vec![0.0f32; 8 * 4];
        let origin = [0.0f32; 4];
        let ctx = crate::codegen::emit::CallContext {
            tables: core::ptr::null(),
            uniforms: core::ptr::null(),
            origin: origin.as_ptr(),
        };
        // SAFETY: `combined` has no tables or uniforms, and `out` has 8*4 elements with pitch 8.
        unsafe { compiled.kernel.call_tables(ctx, out.as_mut_ptr(), 8) };

        for y in 0..4 {
            for x in 0..8 {
                let xf = x as f32;
                let yf = y as f32;
                let expected_red: f32 = (0..4).map(|k| xf + (yf + k as f32)).sum();
                let expected = expected_red + (xf + (yf + 10.0));
                let got = out[y * 8 + x];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "at ({x}, {y}): got {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn shared_scaled_clock_remains_chunk_invariant_across_origins() {
        // `t = scale * (origin_x + col)` feeds BOTH `sin(t)` and `cos(t + phase)`.
        // Because `t` has 2 live readers, HoistAffine must not distribute `t`
        // into `(scale * origin_x) + (scale * col)`, preserving bit-exact
        // chunk-size invariance across different origins.
        let t = Kernel::x().mul(&Kernel::constant(0.013));
        let kernel = t.sin().add(&t.add(&Kernel::constant(0.7)).cos());

        let full_compiled = crate::codegen::jit_cache::compile(&kernel, LatticeShape::new([16, 1]))
            .expect("compile full");
        let chunk_compiled = crate::codegen::jit_cache::compile(&kernel, LatticeShape::new([8, 1]))
            .expect("compile chunk");

        let mut full = vec![0.0f32; 16];
        let origin_full = [0.0f32; 4];
        let ctx_full = crate::codegen::emit::CallContext {
            tables: core::ptr::null(),
            uniforms: core::ptr::null(),
            origin: origin_full.as_ptr(),
        };
        // SAFETY: `kernel` has no tables or uniforms, `full` has 16 elements with pitch 16.
        unsafe {
            full_compiled
                .kernel
                .call_tables(ctx_full, full.as_mut_ptr(), 16)
        };

        let mut chunk = vec![0.0f32; 8];
        let origin_chunk = [8.0f32, 0.0, 0.0, 0.0];
        let ctx_chunk = crate::codegen::emit::CallContext {
            tables: core::ptr::null(),
            uniforms: core::ptr::null(),
            origin: origin_chunk.as_ptr(),
        };
        // SAFETY: `kernel` has no tables or uniforms, `chunk` has 8 elements with pitch 8.
        unsafe {
            chunk_compiled
                .kernel
                .call_tables(ctx_chunk, chunk.as_mut_ptr(), 8)
        };

        for i in 0..8 {
            assert_eq!(
                chunk[i].to_bits(),
                full[8 + i].to_bits(),
                "shared clock drifted at sample {}: chunk={} full={}",
                8 + i,
                chunk[i],
                full[8 + i]
            );
        }
    }
}
