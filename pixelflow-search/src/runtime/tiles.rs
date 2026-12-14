//! Experimental extraction for rectangular pixel-center domains. One frozen
//! problem supplies every inner lattice. Quotient identities hold only on
//! that lattice and are never unioned into the common graph.

mod applications;
use super::{Frozen, Vocabulary, insert, runtime_optimizer};
use crate::egraph::CostModel;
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
    /// Source axis of each tile-index parameter in uniform slot order.
    pub axes: Vec<usize>,
    /// Static latency prior summed over distinct scheduled operations.
    pub cost: u128,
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

fn lower(a: &ExprArena, root: ExprId, extent: [u32; 2], tile: [u32; 2]) -> TilePlan {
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

/// Saturate one closed, uniform-free, pointwise expression. Extract the
/// frame first, then each exact Cartesian factorization exposed by its
/// coordinate quotients. First plan is the original row traversal.
#[must_use]
pub fn discover(a: &ExprArena, root: ExprId, extent: [u32; 2]) -> Vec<TilePlan> {
    assert!(
        extent.iter().all(|n| (1..=1 << 23).contains(n)),
        "pixel centers must be exact"
    );
    assert!(
        a.uniforms().is_empty(),
        "tile search expects static geometry"
    );
    assert!(
        a.nodes().all(|(_, n)| !matches!(
            n,
            ExprNode::Reduce { .. } | ExprNode::Ref { .. } | ExprNode::Apply(..)
        )),
        "requires a flat pointwise program"
    );
    let mut optimizer = runtime_optimizer(LatticeShape::new(extent));
    let mut graph = optimizer.egraph();
    let class = insert(a, root, &mut graph, Vocabulary::Runtime).expect("tile search admission");
    let stats = optimizer.saturate_term(&mut graph);
    let frozen = Frozen::new(graph.into_graph().freeze(), class);
    let problem = frozen.problem();
    let extract = |tile| {
        runtime_optimizer(LatticeShape::new(tile))
            .extract_over(problem, stats.clone())
            .to_arena_over(problem.egraph(), problem.root())
    };
    let (frame, output) = extract(extent);
    let mut widths = [vec![extent[0]], vec![extent[1]]];
    for (id, _) in frame.nodes() {
        if let Some((axis, step)) = quotient(&frame, id, extent)
            && !widths[axis].contains(&step)
        {
            widths[axis].push(step);
        }
    }
    let mut plans = vec![lower(&frame, output, extent, extent)];
    for &w in &widths[0] {
        for &h in &widths[1] {
            let tile = [w, h];
            if tile == extent {
                continue;
            }
            let (body, result) = extract(tile);
            plans.push(lower(&body, result, extent, tile));
        }
    }
    plans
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
    fn rejects_partial_tiles_and_drifting_reciprocals() {
        let mut a = ExprArena::new();
        let exact = bucket(&mut a, 0, 0.1);
        assert_eq!(quotient(&a, exact, [99, 10]), None);
        let drifting = bucket(&mut a, 0, 0.101);
        assert_eq!(quotient(&a, drifting, [100, 10]), None);
    }
}
