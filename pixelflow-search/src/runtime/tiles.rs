//! Schedule extraction for rectangular pixel-center domains. One frozen
//! problem supplies every inner lattice. Quotient identities hold only on
//! that lattice and are never unioned into the common graph.

mod applications;
use super::{Frozen, Job, Run, runtime_optimizer, saturated_for};
use crate::egraph::CostModel;
pub(super) use applications::frame;
pub use applications::{ApplicationPlan, applications};
use pixelflow_ir::{
    ExprArena, ExprId, ExprNode, LatticeShape, Lit, OpKind,
    arena::{UniformDecl, UniformIdentity},
    variance::compute_arena_variance,
};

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

// Fold binders and differentiation require the unit walk before
// pointwise search can substitute any coordinates.
fn pointwise(a: &ExprArena, root: ExprId) -> bool {
    let (linked, r) = pixelflow_ir::passes::expand_refs_owned(a, root);
    let (linked, _) = linked.compact(r);
    linked.nodes().all(|(_, n)| {
        !matches!(
            n,
            ExprNode::Reduce { .. } | ExprNode::Binary(OpKind::Dwrt, ..)
        )
    })
}

/// Backend pricing for a complete pixel domain. The frame is always legal.
pub trait PixelCost {
    /// Price the ordinary full-frame traversal.
    fn frame_cost(&self, frame: &TilePlan) -> u128;
    /// Return no price for tilings this backend cannot execute.
    fn tile_cost(&self, tile: &TilePlan) -> Option<u128>;
}

/// [`pixel_tile`] of a term: the term spliced into an arena of its own, then
/// tiled (docs/compiler/2026-12-14-one-term-two-phases.md §2).
///
/// # Errors
///
/// As [`pixel_tile`].
pub fn pixel_tile_term(
    target: &impl PixelCost,
    term: pixelflow_ir::Term<'_>,
    extent: [u32; 2],
) -> Result<Option<TilePlan>, super::OptimizationError> {
    let mut arena = ExprArena::new();
    let root = arena.splice_term(term);
    pixel_tile(target, &arena, root, extent)
}

/// Select a cheaper complete factorization of a pixel-center domain.
/// No candidate is legal outside this domain. A tie keeps the row traversal.
pub fn pixel_tile(
    target: &impl PixelCost,
    a: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
) -> Result<Option<TilePlan>, super::OptimizationError> {
    if !extent.iter().all(|n| (1..=1 << 23).contains(n))
        || !a
            .nodes()
            .any(|(_, n)| matches!(n, ExprNode::Unary(OpKind::Floor, _)))
    {
        return Ok(None);
    }
    if !pointwise(a, root) {
        return Ok(None);
    }
    let plans = if a.names_a_kernel() {
        let variance = compute_arena_variance(a);
        let candidate = a.nodes().any(|(_, n)| {
            let ExprNode::Apply(_, x, y) = n else {
                return false;
            };
            [x, y]
                .into_iter()
                .any(|id| applications::partition(a, id, variance[id.0 as usize], extent).is_some())
        });
        if !candidate {
            return Ok(None);
        }
        applications::search(a, root, extent, applications::partition)?
            .into_iter()
            .map(|c| c.plan)
            .collect()
    } else {
        flat(a, root, extent)?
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
fn quotient(a: &ExprArena, id: ExprId, extent: [u32; 2]) -> Option<(usize, u32)> {
    let ExprNode::Unary(OpKind::Floor, arg) = a.node(id) else {
        return None;
    };
    let ExprNode::Binary(OpKind::Mul, x, y) = a.node(arg) else {
        return None;
    };
    let (ExprNode::Var(axis), ExprNode::Const(Lit::Real(scale))) = (match (a.node(x), a.node(y)) {
        (v @ ExprNode::Var(_), c) => (v, c),
        (c, v) => (v, c),
    }) else {
        return None;
    };
    let axis = axis as usize;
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
    for (id, _) in a.nodes() {
        let Some((axis, step)) = quotient(a, id, extent) else {
            continue;
        };
        if step != tile[axis] {
            continue;
        }
        let index = *bindings[axis].get_or_insert_with(|| {
            axes.push(axis);
            let slot = arena.declare_uniform(UniformDecl {
                id: UniformIdentity::mint(),
                default: 0.,
            });
            arena.push_uniform(slot)
        });
        cuts.push((id, index));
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
    let var = compute_arena_variance(&arena);
    let shape = LatticeShape::new(tile);
    let costs = CostModel::latency_prior();
    let calls = u64::from(extent[0] / tile[0]) * u64::from(extent[1] / tile[1]);
    let cost = arena
        .nodes()
        .map(|(id, _)| {
            u128::from(costs.cost(arena.kind(id)) as u64)
                * u128::from(shape.evals(var[id.0 as usize]))
        })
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
        a.nodes().all(|(_, n)| !matches!(
            n,
            ExprNode::Reduce { .. } | ExprNode::Ref { .. } | ExprNode::Apply(..)
        )),
        "requires a flat pointwise program"
    );
    flat(a, root, extent).expect("flat tile search admission")
}

fn flat(
    a: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
) -> Result<Vec<TilePlan>, super::OptimizationError> {
    // Use the same frozen graph and slot remapping as ordinary extraction.
    let job = Job {
        arena: a,
        root,
        leaves: &std::collections::BTreeMap::new(),
        alternatives: &[],
    };
    let extract = |tile| job.optimize(Run::new(LatticeShape::new(tile), saturated_for), None);
    let (frame, output) = extract(extent)?;
    let mut widths = [vec![extent[0]], vec![extent[1]]];
    for (id, _) in frame.nodes() {
        if let Some((axis, step)) = quotient(&frame, id, extent)
            && !widths[axis].contains(&step)
        {
            widths[axis].push(step);
        }
    }
    let mut plans = vec![lower(&frame, output, extent, extent, a.uniforms())];
    for &w in &widths[0] {
        for &h in &widths[1] {
            let tile = [w, h];
            if tile == extent {
                continue;
            }
            let (body, result) = extract(tile)?;
            plans.push(lower(&body, result, extent, tile, a.uniforms()));
        }
    }
    Ok(plans)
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
        assert!(compute_arena_variance(&cell.arena)[cell.root.0 as usize].is_const());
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
        let (a, r) = field.parts();
        let plans = applications(a, r, [16, 8]);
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
        assert_eq!(quotient(&a, exact, [99, 10]), None);
        let drifting = bucket(&mut a, 0, 0.101);
        assert_eq!(quotient(&a, drifting, [100, 10]), None);
    }
}
