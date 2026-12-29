//! Schedule extraction for rectangular pixel-center domains. One frozen
//! problem supplies every inner lattice. Quotient identities hold only on
//! that lattice and are never unioned into the common graph.

mod applications;
pub mod cache_cost;
mod cofactor;
mod coordinates;
pub use cofactor::{Arm, Gate};
pub use coordinates::{BakedCells, CellSpans, CellUpdate, Persistent};
pub(crate) use coordinates::{BakedOffer, UpdateOffer};
mod frontier;
pub(crate) mod indices;
pub use indices::Domains;
pub mod invocation;
pub mod sweep;
pub mod traversal;
pub mod uniform_strip;
pub(crate) mod work;
use super::{Frozen, Job, Run, runtime_optimizer, saturated_for};
use crate::egraph::{
    CostModel,
    decision::{SearchModel, Site},
};
pub(super) use applications::frame;
pub use applications::{
    Application, ApplicationPlan, ApplicationSearch, Bake, applications, applications_with_search,
    repeated, repeated_sites, repeated_with_model, repeated_with_search,
};
pub use frontier::{
    BindingGuard, Candidate, Estimate, FrameInput, FramePlacement, FramePrices, Frontier,
    LinkedCall, Order, Quote,
};
use pixelflow_ir::{
    Dag, ExprArena, ExprData, ExprId, LatticeShape, Lit, Node, OpKind, SideTable, Term,
    arena::{UniformDecl, UniformIdentity},
    variance,
};
pub use work::{
    Frequencies, TileWork, operation_matrix, tabulation_cost, tabulation_cost_with_search,
};
pub(crate) use work::{JointWork, joint_price};

/// Count work with the same closed fold bounds as frame placement.
/// Only caller-supplied inputs remain symbolic in the saved price.
pub fn scheduled_operations(
    term: Term<'_>,
    varies: impl Fn(&UniformDecl) -> bool,
) -> pixelflow_ir::operations::OperationSummary {
    let mut a = ExprArena::new();
    let id = a.splice_term(term);
    let mut root = pixelflow_ir::passes::expand_refs(&mut a, id);
    indices::close_bounds(&mut a, core::slice::from_mut(&mut root), varies);
    pixelflow_ir::operations::OperationSummary::from_linked(&a, root)
}

/// A complete tiling. Invoke the inner program at each tile's global pixel
/// center origin, supplying the integer tile indices in block order.
pub struct TilePlan {
    /// Local program after substituting proved tile invariants.
    pub arena: ExprArena,
    /// Output expression.
    pub root: ExprId,
    /// Inner lattice.
    pub tile: [u32; 2],
    /// Source axis of each tile-index parameter. These slots precede caller uniforms.
    pub axes: Vec<usize>,
    /// Operation counts of the linked candidate and its price per scope.
    pub work: Box<TileWork>,
    /// Scheduled arithmetic cost over the entire requested frame.
    pub cost: u128,
}

// Tiled traversal still requires a pointwise expression.
fn pointwise(term: Term<'_>) -> bool {
    linked_all(term, |n| {
        !matches!(*n, ExprData::Reduce(_) | ExprData::Op(OpKind::Dwrt))
    })
}

// A table read has no derivative along its index, so no node a `Dwrt`
// reaches may become one, including through a second user outside it.
fn differentiated(dag: &Dag<ExprData>) -> SideTable<bool> {
    let mut under = dag.side_table(false);
    for n in dag.iter().rev() {
        if under[n] || matches!(*n, ExprData::Op(OpKind::Dwrt)) {
            for c in n.children() {
                under[c] = true;
            }
        }
    }
    under
}

fn linked_all(term: Term<'_>, predicate: impl Fn(Node<'_, ExprData>) -> bool) -> bool {
    linked_all_with_oracle(term, None, predicate)
}

pub(super) fn linked_all_with_oracle(
    term: Term<'_>,
    oracle: Option<&dyn invocation::LinkOracle>,
    predicate: impl Fn(Node<'_, ExprData>) -> bool,
) -> bool {
    let flat = |t: Term<'_>| t.node().descendants().all(&predicate);
    if !term.node().names_a_kernel() {
        return flat(term);
    }
    if let Some(oracle) = oracle {
        // Walk caller and inlineable callees without touching opaque units.
        let mut visited = std::collections::BTreeSet::new();
        let mut stack = vec![term];
        while let Some(t) = stack.pop() {
            for n in t.node().descendants() {
                if !predicate(n) {
                    return false;
                }
                if let ExprData::Ref(r) | ExprData::Apply(r) = n.get() {
                    let inlineable = oracle.contract(r.key()).is_none_or(|c| c.inlineable);
                    if inlineable && visited.insert(r.key()) {
                        stack.push(r.kernel().term());
                    }
                }
            }
        }
        return true;
    }
    // Linking builds, so it builds in an arena of its own.
    let mut linked = ExprArena::new();
    let root = linked.splice_term(term);
    let root = pixelflow_ir::passes::expand_refs(&mut linked, root);
    flat(linked.term(root))
}

/// Backend pricing for a complete pixel domain. The frame is always legal.
pub trait PixelCost {
    /// Price the ordinary full-frame traversal.
    fn frame_cost(&self, frame: &TilePlan) -> u128;
    /// Return no price for tilings this backend cannot execute.
    fn tile_cost(&self, tile: &TilePlan) -> Option<u128>;
}

/// Select a cheaper complete factorization of a pixel-center domain, read
/// from `term` where it is (docs/compiler/2026-12-14-one-term-two-phases.md
/// §2): the early exits — no `Floor`, not pointwise — copy nothing, and only
/// a term with a plan to search is built in an arena of the search's own.
/// No candidate is legal outside this domain. A tie keeps the row traversal.
///
/// # Errors
///
/// [`OptimizationError`](super::OptimizationError) when the e-graph declines
/// a term the search saturates.
pub fn pixel_tile(
    target: &impl PixelCost,
    term: Term<'_>,
    extent: [u32; 2],
) -> Result<Option<TilePlan>, super::OptimizationError> {
    pixel_tile_with_search(target, term, extent, SearchModel::production())
}

/// Select a traversal with explicit exploration, expression, call and
/// schedule prices. All alternatives use the same model, including
/// referenced kernels. The backend still determines executability.
///
/// # Errors
/// Propagates an optimization refusal for an admitted term.
pub fn pixel_tile_with_search(
    target: &impl PixelCost,
    term: Term<'_>,
    extent: [u32; 2],
    model: &SearchModel,
) -> Result<Option<TilePlan>, super::OptimizationError> {
    super::RowPricing {
        lanes: core::num::NonZeroU32::MIN,
        model,
    }
    .pixel_tile(target, term, extent)
}

impl super::RowPricing<'_> {
    /// Select pixel tilings on a target with a known row width.
    ///
    /// # Errors
    /// Propagates precision and ordinary extraction errors.
    pub fn pixel_tile(
        self,
        target: &impl PixelCost,
        term: Term<'_>,
        extent: [u32; 2],
    ) -> Result<Option<TilePlan>, super::OptimizationError> {
        let model = self.model;
        if !extent.iter().all(|n| (1..=1 << 23).contains(n))
            || !term
                .node()
                .descendants()
                .any(|n| matches!(*n.get(), ExprData::Op(OpKind::Floor)))
        {
            return Ok(None);
        }
        // Preserve the fast negative floor check. An admitted tile job must
        // never offer approximate branches as ordinary exact alternatives.
        let selected = term
            .has_precision()
            .then(|| self.optimize(term, LatticeShape::new(extent)))
            .transpose()?;
        let source = selected
            .as_deref()
            .map_or(Frame::Source(term), Frame::Selected);
        let term = source.term();
        if !pointwise(term) {
            return Ok(None);
        }
        let plans = if term.node().names_a_kernel() {
            let table = variance::table(term.node().dag());
            let candidate = term.node().descendants().any(|n| {
                let ExprData::Apply(_) = *n.get() else {
                    return false;
                };
                n.children()
                    .any(|arg| applications::partition(arg, table[arg], extent).is_some())
            });
            if !candidate {
                return Ok(None);
            }
            applications::search_with_model(term, extent, applications::partition, model)?
                .into_iter()
                .map(|c| c.plan)
                .collect()
        } else {
            flat(source, extent, model)?
        };
        if plans.len() == 1 {
            return Ok(None);
        }
        // The original frame is first and wins ties. Only supported plans enter
        // the matrix, so a learned traversal cannot select an illegal tile.
        let mut legal = Vec::new();
        let mut rows = Vec::new();
        for (i, plan) in plans.into_iter().enumerate() {
            let (site, backend, weights) = if i == 0 {
                (
                    Site::Frame(plan.tile),
                    target.frame_cost(&plan),
                    model.traversal.frame,
                )
            } else {
                if plan.axes.is_empty() {
                    continue;
                }
                let Some(price) = target.tile_cost(&plan) else {
                    continue;
                };
                (Site::Tile(plan.tile), price, model.traversal.tile)
            };
            let input = traversal::Inputs::new(&plan, extent, backend);
            let local = model.evaluator().local("traversal", &|path| {
                crate::egraph::decision::focus::token(plan.arena.term(plan.root), path)
            });
            rows.push((
                site,
                input.row(),
                local.row(site, traversal::COLUMNS, weights.row()),
            ));
            legal.push((i != 0).then_some(plan));
        }
        let ranks = model.evaluator().schedule(traversal::COLUMNS, &rows);
        let (_, winner) = ranks
            .into_iter()
            .zip(legal)
            .min_by_key(|(rank, _)| *rank)
            .expect("the original frame is always legal");
        Ok(winner)
    }
}

/// Recognize floor(axis * scale). Verify every coordinate instead of
/// assuming that a rounded reciprocal implements integer division.
fn quotient(n: Node<'_, ExprData>, extent: [u32; 2]) -> Option<(usize, u32)> {
    let ExprData::Op(OpKind::Floor) = *n else {
        return None;
    };
    let &[arg] = &*n.kids() else {
        return None;
    };
    let ExprData::Op(OpKind::Mul) = *arg else {
        return None;
    };
    let &[x, y] = &*arg.kids() else {
        return None;
    };
    let (ExprData::Var(axis), ExprData::Const(Lit::Real(scale))) = (match (x.get(), y.get()) {
        (v @ ExprData::Var(_), c) => (v, c),
        (c, v) => (v, c),
    }) else {
        return None;
    };
    let axis = *axis as usize;
    let n = *extent.get(axis)?;
    let step = scale.recip().round() as u32;
    if step < 2 || step >= n || !n.is_multiple_of(step) {
        return None;
    }
    (0..n)
        .all(|i| (((i as f32 + 0.5) * scale).floor()).to_bits() == ((i / step) as f32).to_bits())
        .then_some((axis, step))
}

/// A frame and the inner lattice it is cut into.
#[derive(Clone, Copy)]
struct Tiling {
    extent: [u32; 2],
    tile: [u32; 2],
}

impl Tiling {
    /// How many times the inner program runs.
    fn calls(self) -> u64 {
        u64::from(self.extent[0] / self.tile[0]) * u64::from(self.extent[1] / self.tile[1])
    }
}

/// A linked inner program, and the source axis of each of its index slots.
struct TileProgram {
    arena: ExprArena,
    root: ExprId,
    axes: Vec<usize>,
}

/// What every candidate tiling of one program shares.
struct Lowering<'a> {
    /// The caller's uniforms, which follow a tile's own index slots.
    inputs: &'a [UniformDecl],
    costs: &'a CostModel,
}

impl Lowering<'_> {
    fn plan(&self, a: &ExprArena, root: ExprId, tiling: Tiling) -> TilePlan {
        let mut arena = ExprArena::new();
        let mut axes = Vec::new();
        let mut bindings = [None; 2];
        let mut cuts = Vec::new();
        for n in a.dag().iter() {
            let Some((axis, step)) = quotient(n, tiling.extent) else {
                continue;
            };
            if step != tiling.tile[axis] {
                continue;
            }
            let index = *bindings[axis].get_or_insert_with(|| {
                axes.push(axis);
                let slot = arena.declare_uniform(UniformDecl {
                    id: UniformIdentity::mint(),
                    default: Some(0.),
                });
                arena.push_uniform(slot)
            });
            cuts.push((a.id_of(n), index));
        }
        for &decl in self.inputs {
            arena.declare_uniform(decl);
        }
        let root = arena.splice_replacing(a, root, &cuts);
        TileProgram { arena, root, axes }.score(tiling, self.costs)
    }
}

impl TileProgram {
    fn score(self, tiling: Tiling, costs: &CostModel) -> TilePlan {
        self.score_with_ref_ops(tiling, costs, |_| None)
    }

    fn score_with_ref_ops(
        self,
        tiling: Tiling,
        costs: &CostModel,
        ref_ops: impl Fn(pixelflow_ir::KernelKey) -> Option<pixelflow_ir::operations::OperationMatrix>,
    ) -> TilePlan {
        let Self { arena, root, axes } = self;
        let work = Box::new(work::Inventory::new(costs, ref_ops).tile_work(&arena, root));
        let cost = work
            .price(Frequencies::rows(LatticeShape::new(tiling.tile)))
            .checked_mul(u128::from(tiling.calls()))
            .expect("full tile traversal exceeds u128");
        TilePlan {
            work,
            arena,
            root,
            tile: tiling.tile,
            axes,
            cost,
        }
    }
}

/// Saturate one flat pointwise expression. Extract the
/// frame first, then each exact Cartesian factorization exposed by its
/// coordinate quotients. First plan is the original row traversal.
#[must_use]
pub fn discover(a: &ExprArena, root: ExprId, extent: [u32; 2]) -> Vec<TilePlan> {
    discover_with_search(a, root, extent, SearchModel::production())
}

/// Like [`discover`], with a single search model for all inner lattices.
///
/// # Panics
/// Requires exact pixel centers and a flat, admitted pointwise program.
#[must_use]
pub fn discover_with_search(
    a: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
    model: &SearchModel,
) -> Vec<TilePlan> {
    assert!(
        extent.iter().all(|n| (1..=1 << 23).contains(n)),
        "pixel centers must be exact"
    );
    assert!(
        a.dag().iter().all(|n| !matches!(
            *n,
            ExprData::Reduce(_) | ExprData::Ref(_) | ExprData::Apply(_)
        )),
        "requires a flat pointwise program"
    );
    let t = a.term(root);
    let selected = t.has_precision().then(|| {
        super::optimize_runtime_with_search(t, LatticeShape::new(extent), model)
            .expect("tile precision extraction")
    });
    let source = selected
        .as_deref()
        .map_or(Frame::Source(t), Frame::Selected);
    flat(source, extent, model).expect("flat tile search admission")
}

#[derive(Clone, Copy)]
enum Frame<'a> {
    Source(Term<'a>),
    Selected(&'a (ExprArena, ExprId)),
}

impl<'a> Frame<'a> {
    fn term(self) -> Term<'a> {
        match self {
            Self::Source(term) => term,
            Self::Selected((a, root)) => a.term(*root),
        }
    }
}

fn flat(
    frame: Frame<'_>,
    extent: [u32; 2],
    model: &SearchModel,
) -> Result<Vec<TilePlan>, super::OptimizationError> {
    // Use the same frozen graph and slot remapping as ordinary extraction.
    let term = frame.term();
    let job = Job {
        input: super::Prepared::new(term),
        leaves: &std::collections::BTreeMap::new(),
        alternatives: &[],
    };
    let extract = |tile| {
        job.optimize(
            Run::new(LatticeShape::new(tile), saturated_for).with_search(model),
            None,
        )
    };
    // Precision has already selected and extracted the complete consumer.
    // Keep it for the full frame. Other shapes still require repricing.
    let fresh;
    let (frame, output) = if let Frame::Selected(program) = frame {
        program
    } else {
        fresh = extract(extent)?;
        &fresh
    };
    let mut widths = [vec![extent[0]], vec![extent[1]]];
    for n in frame.dag().iter() {
        if let Some((axis, step)) = quotient(n, extent)
            && !widths[axis].contains(&step)
        {
            widths[axis].push(step);
        }
    }
    let lowering = Lowering {
        inputs: &term.env().uniforms,
        costs: &model.costs,
    };
    let mut plans = vec![lowering.plan(
        frame,
        *output,
        Tiling {
            extent,
            tile: extent,
        },
    )];
    for &w in &widths[0] {
        for &h in &widths[1] {
            let tile = [w, h];
            if tile == extent {
                continue;
            }
            let (body, result) = extract(tile)?;
            plans.push(lowering.plan(&body, result, Tiling { extent, tile }));
        }
    }
    Ok(plans)
}

/// Pick a resident tile step for one grid axis.
#[must_use]
pub fn resident_step(length: u32, limit: u32) -> u32 {
    assert!(length > 0 && limit > 0, "empty tile axis");
    if length <= limit {
        return length;
    }
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    for step in (limit.div_ceil(2).max(2)..=limit).rev() {
        if !length.is_multiple_of(step) {
            continue;
        }
        let scale = arena.push_const(step as f32);
        let q = arena.push_binary(OpKind::Div, x, scale);
        let bucket = arena.push_unary(OpKind::Floor, q);
        if let Some(part) =
            applications::partition(arena.at(bucket), variance::Variance::X, [length, 1])
        {
            return part.step;
        }
    }
    limit
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bucket(a: &mut ExprArena, axis: u8, scale: f32) -> ExprId {
        let coord = a.push_var(axis);
        let k = a.push_const(scale);
        let product = a.push_binary(OpKind::Mul, coord, k);
        a.push_unary(OpKind::Floor, product)
    }

    #[test]
    fn one_inventory_reprices_rows_and_vertical_runs_without_dead_work() {
        use pixelflow_ir::{Kernel, Variance};
        let x = Kernel::x().sin();
        let y = Kernel::y().cos();
        let field = x.add(&y).mul(&x);
        let mut a = ExprArena::new();
        let dead = Kernel::sum_over(64, |i| i.exp());
        a.splice_term(dead.term());
        let root = a.splice_term(field.term());
        let mut c = CostModel::latency_prior();
        c.set_cost(OpKind::Sin, 11);
        c.set_cost(OpKind::Cos, 13);
        c.set_cost(OpKind::Add, 3);
        c.set_cost(OpKind::Mul, 5);
        let p = TileProgram {
            arena: a,
            root,
            axes: vec![0, 1],
        }
        .score(
            Tiling {
                extent: [20, 8],
                tile: [5, 4],
            },
            &c,
        );
        assert_eq!(p.work.counts(), &operation_matrix(&field, &c));
        assert_eq!(p.work.counts().row(Variance::X)[OpKind::Sin], 1);
        assert_eq!(p.cost, 8 * (5 * 4 * (11 + 3 + 5) + 4 * 13));
        assert_eq!(
            p.work.price(Frequencies([1, 1, 4, 4])),
            11 + 4 * (13 + 3 + 5)
        );
        assert_eq!(p.work.price(Frequencies([4; 4])), 4 * (11 + 13 + 3 + 5));
        c.set_cost(OpKind::Sin, 20);
        assert_eq!(
            Frequencies([1, 1, 4, 4]).price(p.work.counts(), &c),
            20 + 4 * (13 + 3 + 5)
        );
    }

    #[test]
    fn tile_pricing_counts_only_reachable_binders_with_their_own_trips() {
        use pixelflow_ir::{Kernel, Variance};
        let live = Kernel::sum_over(3, |i| i.mul(&Kernel::x()));
        let dead = Kernel::sum_over(7, |i| i.mul(&Kernel::x()));
        let mut a = ExprArena::new();
        a.splice_term(dead.term());
        let root = a.splice_term(live.term());
        let c = CostModel::latency_prior();
        let p = TileProgram {
            arena: a,
            root,
            axes: vec![],
        }
        .score(
            Tiling {
                extent: [4, 2],
                tile: [4, 2],
            },
            &c,
        );
        assert_eq!(p.work.counts(), &operation_matrix(&live, &c));
        assert_eq!(p.work.counts().row(Variance::X)[OpKind::Mul], 3);
    }

    #[test]
    fn discovers_rectangles_from_arithmetic_alone() {
        let mut a = ExprArena::new();
        let x = bucket(&mut a, 0, 1. / 7.);
        let y = bucket(&mut a, 1, 1. / 3.);
        let root = a.push_binary(OpKind::Add, x, y);
        let plans = discover(&a, root, [35, 12]);
        assert_eq!(plans.len(), 4);
        let cell = plans.iter().find(|p| p.tile == [7, 3]).expect("7 by 3");
        assert_eq!(cell.axes.len(), 2);
        assert!(cell.arena.at(cell.root).variance().is_const());
        assert!(plans[0].axes.is_empty());
    }

    #[test]
    fn caller_uniforms_follow_tile_indices_and_never_prove_a_period() {
        use pixelflow_ir::{Kernel, Uniform};
        let scale = Uniform::new(0.25).kernel();
        let bias = Uniform::new(0.25).kernel();
        let dynamic = Kernel::x().mul(&scale).floor();
        let fixed = Kernel::y().mul(&Kernel::constant(0.5)).floor();
        let field = bias.add(&fixed).add(&dynamic);
        let mut a = ExprArena::new();
        let r = a.splice_term(field.term());
        let plans = applications(&a, r, [16, 8]);
        assert_eq!(plans.len(), 2);
        for p in plans {
            assert_eq!(p.calls, 0);
            assert_eq!(p.plan.tile[0], 16);
            assert_eq!(&p.plan.arena.uniforms()[p.plan.axes.len()..], a.uniforms());
        }
    }

    #[test]
    fn rejects_partial_tiles_and_drifting_reciprocals() {
        let mut a = ExprArena::new();
        let exact = bucket(&mut a, 0, 0.1);
        assert_eq!(quotient(a.at(exact), [99, 10]), None);
        let drifting = bucket(&mut a, 0, 0.101);
        assert_eq!(quotient(a.at(drifting), [100, 10]), None);
    }
}
