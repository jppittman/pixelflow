//! One-level call search. Each call class contains a named composite and
//! its expansion. Only the extractor sees tile-local facts and prices.
use super::{Frozen, TilePlan, Vocabulary, insert, runtime_optimizer, score};
use crate::egraph::{
    CostFunction, CostModel, ENode,
    extract::{Pricing, extract_dag_over},
};
use pixelflow_ir::{
    ExprArena, ExprId, ExprNode, Kernel, KernelKey, KernelStore, LatticeShape, Lit, OpKind,
    Variance,
    arena::{UniformDecl, UniformIdentity},
    variance::compute_arena_variance,
};
use std::collections::BTreeMap;

/// A candidate and the decisions that survived parent extraction.
pub struct ApplicationPlan {
    /// Fully linked code ready for emission.
    pub plan: TilePlan,
    /// Distinct call sites before optimization.
    pub calls: usize,
    /// Named sites still reachable at link time.
    pub held: usize,
}

struct Prices {
    base: CostModel,
    calls: BTreeMap<KernelKey, usize>,
}
impl CostFunction for Prices {
    fn node_cost(&self, node: &ENode, parent: Option<OpKind>) -> usize {
        match node {
            ENode::Ref { key } => self.calls[key],
            _ => self.base.node_cost(node, parent),
        }
    }
}

// Check actual argument values, independent of the syntax extraction might
// later select. Unknown operations give no proof and remain in the expression.
fn sample(a: &ExprArena, id: ExprId, axis: u8, x: f32) -> Option<Lit> {
    let at = |id| sample(a, id, axis, x);
    match a.node(id) {
        ExprNode::Var(v) if v == axis => Some(Lit::Real(x)),
        ExprNode::Const(v) => Some(v),
        ExprNode::Unary(op @ OpKind::Floor, u) => op.eval_unary(at(u)?),
        ExprNode::Binary(op @ (OpKind::Mul | OpKind::Div | OpKind::Add | OpKind::Sub), u, v) => {
            op.eval_binary(at(u)?, at(v)?)
        }
        _ => None,
    }
}
fn partition(a: &ExprArena, id: ExprId, v: Variance, extent: [u32; 2]) -> Option<(usize, u32)> {
    let axis = if v == Variance::X {
        0
    } else if v == Variance::Y {
        1
    } else {
        return None;
    };
    let n = extent[axis];
    let at = |i: u32| {
        sample(a, id, axis as u8, i as f32 + 0.5)?
            .real()
            .map(f32::to_bits)
    };
    let step = (1..n).find(|&i| at(i) != Some(0f32.to_bits()))?;
    if step < 2 || !n.is_multiple_of(step) {
        return None;
    }
    (0..n)
        .all(|i| at(i) == Some(((i / step) as f32).to_bits()))
        .then_some((axis, step))
}

struct Call {
    callee: KernelKey,
    args: [ExprId; 2],
}
struct Body {
    arena: ExprArena,
    root: ExprId,
    work: u128,
    variance: Variance,
}

/// Compare early expansion with late linking in the same e-class.
/// Requires closed, uniform-free pointwise bodies and non-nested applications.
pub fn applications(a: &ExprArena, root: ExprId, extent: [u32; 2]) -> Vec<ApplicationPlan> {
    assert!(extent.iter().all(|n| (1..=1 << 23).contains(n)));
    assert!(a.uniforms().is_empty());
    let mut optimizer = runtime_optimizer(LatticeShape::new(extent));
    let mut graph = optimizer.egraph();
    let var = compute_arena_variance(a);
    let mut calls = BTreeMap::new();
    let mut partitions = BTreeMap::new();
    let mut widths = [vec![extent[0]], vec![extent[1]]];
    let mut caller = ExprArena::new();
    let mut cuts = vec![];
    for (id, node) in a.nodes() {
        assert!(
            !matches!(node, ExprNode::Reduce { .. } | ExprNode::Ref(_)),
            "expected flat caller with explicit applications"
        );
        let ExprNode::Apply(callee, x, y) = node else {
            continue;
        };
        for arg in [x, y] {
            let proof = partitions
                .entry(arg)
                .or_insert_with(|| partition(a, arg, var[arg.0 as usize], extent));
            if let Some((axis, d)) = *proof {
                if !widths[axis].contains(&d) {
                    widths[axis].push(d);
                }
            }
        }
        let mut unit = ExprArena::new();
        let entry = unit.splice(a, id);
        assert_eq!(
            unit.nodes()
                .filter(|(_, n)| matches!(n, ExprNode::Apply(..)))
                .count(),
            1,
            "nested application"
        );
        let key = KernelStore::intern(&Kernel::from_parts(unit, entry));
        graph.admit_unit(key, var[id.0 as usize]);
        let leaf = caller.push_ref(key);
        cuts.push((id, leaf));
        calls.insert(
            key,
            Call {
                callee,
                args: [x, y],
            },
        );
        let named = insert(&caller, leaf, &mut graph, Vocabulary::Runtime).expect("named call");
        let (expanded, r) = pixelflow_ir::passes::expand_refs_owned(a, id);
        let inline = insert(&expanded, r, &mut graph, Vocabulary::Runtime).expect("inline call");
        graph.union(named, inline);
    }
    assert!(!calls.is_empty(), "no applications to search");
    let outer = caller.splice_replacing(a, root, &cuts);
    let class = insert(&caller, outer, &mut graph, Vocabulary::Runtime).expect("caller");
    graph.rebuild();
    let _stats = optimizer.saturate_term(&mut graph);
    let graph = graph.into_graph().freeze();
    // Key the child selection by the surviving formal axes and the caller's
    // traversal. Equal extents alone cannot distinguish a transpose.
    let mut bodies = BTreeMap::new();
    let mut plans = vec![];
    for &w in &widths[0] {
        for &h in &widths[1] {
            let tile = [w, h];
            let shape = LatticeShape::new(tile);
            let mut prices = Prices {
                base: CostModel::latency_prior(),
                calls: BTreeMap::new(),
            };
            let mut facts = vec![];
            let mut blocks = BTreeMap::new();
            let mut links = BTreeMap::new();
            for (&key, call) in &calls {
                let mut body = ExprArena::new();
                let args = call.args.map(|arg| {
                    if let Some((axis, step)) = partitions[&arg] {
                        if tile[axis] == step {
                            let decl = *blocks.entry(axis).or_insert_with(|| UniformDecl {
                                id: UniformIdentity::mint(),
                                default: 0.,
                            });
                            let slot = body.declare_uniform(decl);
                            return body.push_uniform(slot);
                        }
                    }
                    body.splice(a, arg)
                });
                let deps = compute_arena_variance(&body);
                let actual = args.map(|arg| deps[arg.0 as usize]);
                let pullback = |formal: Variance| {
                    let mut v = Variance::CONST;
                    for (axis, arg) in actual.iter().enumerate() {
                        if formal.depends_on(axis as u8) {
                            v = v.union(*arg);
                        }
                    }
                    v
                };
                let child = bodies
                    .entry((call.callee, tile, actual.map(Variance::bits)))
                    .or_insert_with(|| {
                        let k = KernelStore::resolve(call.callee).expect("interned child");
                        let (src, r) = k.parts();
                        assert!(
                            src.uniforms().is_empty()
                                && !src.names_a_kernel()
                                && src
                                    .nodes()
                                    .all(|(_, n)| !matches!(n, ExprNode::Reduce { .. })),
                            "expected flat static child"
                        );
                        // The child DP has a rectangular domain. The price below
                        // uses the actual dependencies even for coupled arguments.
                        let domain = actual.map(|v| match v {
                            Variance::CONST => 1,
                            Variance::X => w,
                            Variance::Y => h,
                            _ => w.checked_mul(h).expect("argument domain overflow"),
                        });
                        let optimized =
                            super::super::optimize_runtime_arena(src, r, LatticeShape::new(domain))
                                .expect("child admission");
                        let (arena, root) = &*optimized;
                        let formal = compute_arena_variance(arena);
                        let work = arena
                            .nodes()
                            .map(|(id, _)| {
                                let scope = pullback(formal[id.0 as usize]);
                                prices.base.cost(arena.kind(id)) as u128
                                    * u128::from(shape.evals(scope))
                            })
                            .sum();
                        Body {
                            arena: arena.clone(),
                            root: *root,
                            work,
                            variance: pullback(formal[root.0 as usize]),
                        }
                    });
                facts.push((key, child.variance));
                let arguments: u128 = body
                    .nodes()
                    .map(|(id, _)| {
                        prices.base.cost(body.kind(id)) as u128
                            * u128::from(shape.evals(deps[id.0 as usize]))
                    })
                    .sum();
                // The DP multiplies a leaf's unit cost by its frequency.
                let price =
                    (child.work + arguments).div_ceil(u128::from(shape.evals(child.variance)));
                prices
                    .calls
                    .insert(key, usize::try_from(price).expect("call price overflow"));
                let r = body.splice(&child.arena, child.root);
                let result = body.warp(r, args);
                links.insert(key, (body, result));
            }
            let view = graph.projected(facts);
            let problem = Frozen::new(&view, class);
            let dag = extract_dag_over(
                problem.problem(),
                &Pricing {
                    costs: &prices,
                    shape,
                },
            );
            let (mut out, r) = dag.materialize(&view);
            let held = out
                .nodes()
                .filter(|(_, n)| matches!(n, ExprNode::Ref(_)))
                .count();
            let linked = pixelflow_ir::passes::link(&mut out, r, &links);
            let mut clean = ExprArena::new();
            let root = clean.splice(&out, linked);
            let axes = clean
                .uniforms()
                .iter()
                .map(|u| {
                    *blocks
                        .iter()
                        .find(|(_, d)| d.id == u.id)
                        .expect("tile slot")
                        .0
                })
                .collect();
            plans.push(ApplicationPlan {
                plan: score(clean, root, extent, tile, axes),
                calls: calls.len(),
                held,
            });
        }
    }
    plans
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};

    #[test]
    fn application_survives_only_where_its_coordinates_repeat() {
        let mut a = ExprArena::new();
        let slot = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 8,
        });
        let x = a.push_var(0);
        let y = a.push_var(1);
        let r = a.push_gather(slot, x, y);
        let lookup = Kernel::from_parts(a, r).by_ref();
        let bucket = |k: Kernel, n| k.div(&Kernel::constant(n)).floor();
        let call = lookup.at(bucket(Kernel::x(), 7.), bucket(Kernel::y(), 3.));
        let (arena, root) = call.parts();
        let plans = applications(arena, root, [112, 24]);
        let cell = plans
            .iter()
            .find(|p| p.plan.tile == [7, 3])
            .expect("coordinate partition");
        assert_eq!(cell.held, 1);
        assert_eq!(cell.plan.arena.buffers().len(), 1);
        assert_eq!(cell.plan.axes.len(), 2);
        assert!(cell.plan.cost < plans[0].plan.cost);
        assert!(!cell.plan.arena.names_a_kernel());
    }
}
