//! Schedule extraction for rectangular pixel-center domains. One frozen
//! problem supplies every inner lattice. Quotient identities hold only on
//! that lattice and are never unioned into the common graph.

mod applications;
pub mod cache_cost;
mod frontier;
pub mod uniform_strip;
mod work;
use super::{Frozen, Job, Run, runtime_optimizer, saturated_for};
use crate::egraph::CostModel;
pub(super) use applications::frame;
pub use applications::{
    Application, ApplicationPlan, Bake, applications, repeated, repeated_sites, repeated_with_model,
};
pub use frontier::{BindingGuard, Candidate, Estimate, Frontier, Order, Quote};
use pixelflow_ir::{
    ExprArena, ExprData, ExprId, LatticeShape, Lit, Node, OpKind, Term,
    arena::{UniformDecl, UniformIdentity},
    variance,
};
pub use work::{Frequencies, operation_matrix, tabulation_cost};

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
    /// Static latency prior summed over distinct scheduled operations.
    pub cost: u128,
}

// Tiled traversal still requires a pointwise expression.
fn pointwise(term: Term<'_>) -> bool {
    linked_all(term, |n| {
        !matches!(*n, ExprData::Reduce(_) | ExprData::Op(OpKind::Dwrt))
    })
}

fn linked_all(term: Term<'_>, predicate: impl Fn(Node<'_, ExprData>) -> bool) -> bool {
    let flat = |t: Term<'_>| t.node().descendants().all(&predicate);
    if !term.node().names_a_kernel() {
        return flat(term);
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
    if !extent.iter().all(|n| (1..=1 << 23).contains(n))
        || !term
            .node()
            .descendants()
            .any(|n| matches!(*n.get(), ExprData::Op(OpKind::Floor)))
    {
        return Ok(None);
    }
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
        applications::search(term, extent, applications::partition)?
            .into_iter()
            .map(|c| c.plan)
            .collect()
    } else {
        flat(term, extent)?
    };
    if plans.len() == 1 {
        return Ok(None);
    }
    let frame_cost = target.frame_cost(&plans[0]);
    Ok(plans
        .into_iter()
        .filter(|p| !p.axes.is_empty())
        .filter_map(|p| Some((target.tile_cost(&p)?, p)))
        .filter(|(cost, _)| *cost < frame_cost)
        .min_by_key(|(cost, _)| *cost)
        .map(|(_, plan)| plan))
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

fn lower(
    a: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
    tile: [u32; 2],
    inputs: &[UniformDecl],
) -> TilePlan {
    let mut arena = ExprArena::new();
    let mut axes = Vec::new();
    let mut bindings = [None; 2];
    let mut cuts = Vec::new();
    for n in a.dag().iter() {
        let Some((axis, step)) = quotient(n, extent) else {
            continue;
        };
        if step != tile[axis] {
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
    for &decl in inputs {
        arena.declare_uniform(decl);
    }
    let root = arena.splice_replacing(a, root, &cuts);
    score(arena, root, extent, tile, axes)
}

fn score(
    arena: ExprArena,
    root: ExprId,
    extent: [u32; 2],
    tile: [u32; 2],
    axes: Vec<usize>,
) -> TilePlan {
    let var = variance::table(arena.dag());
    let shape = LatticeShape::new(tile);
    let costs = CostModel::latency_prior();
    let calls = u64::from(extent[0] / tile[0]) * u64::from(extent[1] / tile[1]);
    let cost = arena
        .dag()
        .iter()
        .map(|n| u128::from(costs.cost(n.kind()) as u64) * u128::from(shape.evals(var[n])))
        .sum::<u128>()
        * u128::from(calls);
    TilePlan {
        arena,
        root,
        tile,
        axes,
        cost,
    }
}

/// Saturate one flat pointwise expression. Extract the
/// frame first, then each exact Cartesian factorization exposed by its
/// coordinate quotients. First plan is the original row traversal.
#[must_use]
pub fn discover(a: &ExprArena, root: ExprId, extent: [u32; 2]) -> Vec<TilePlan> {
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
    flat(a.term(root), extent).expect("flat tile search admission")
}

fn flat(term: Term<'_>, extent: [u32; 2]) -> Result<Vec<TilePlan>, super::OptimizationError> {
    // Use the same frozen graph and slot remapping as ordinary extraction.
    let job = Job {
        term,
        leaves: &std::collections::BTreeMap::new(),
        alternatives: &[],
    };
    let extract = |tile| job.optimize(Run::new(LatticeShape::new(tile), saturated_for), None);
    let (frame, output) = extract(extent)?;
    let mut widths = [vec![extent[0]], vec![extent[1]]];
    for n in frame.dag().iter() {
        if let Some((axis, step)) = quotient(n, extent)
            && !widths[axis].contains(&step)
        {
            widths[axis].push(step);
        }
    }
    let mut plans = vec![lower(&frame, output, extent, extent, &term.env().uniforms)];
    for &w in &widths[0] {
        for &h in &widths[1] {
            let tile = [w, h];
            if tile == extent {
                continue;
            }
            let (body, result) = extract(tile)?;
            plans.push(lower(&body, result, extent, tile, &term.env().uniforms));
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
        if let Some((_, size)) =
            applications::partition(arena.at(bucket), variance::Variance::X, [length, 1])
        {
            return size;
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
