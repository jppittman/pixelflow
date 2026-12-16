//! Price a pointwise field over repeated invocations. A frame-invariant
//! subexpression is cheap only under the hypothesis that its inputs repeat.
//! Never add that hypothesis to the common saturation as an equality.
use super::{Job, OptimizationError, runtime_optimizer, saturated_for};
use crate::egraph::{
    CostFunction, CostModel, ENode, FrozenGraph,
    and_or::Problem,
    extract::{Pricing, extract_dag_over},
};
use pixelflow_ir::{ExprArena, ExprId, ExprNode, LatticeShape, OpKind, arena::UniformIdentity};

/// Bounded support lattice. One key may feed arbitrarily many operations.
/// A join of different keys no longer fits the single-binding cache.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Support {
    Fixed,
    One(UniformIdentity),
    Many,
}
impl Support {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Fixed, x) | (x, Self::Fixed) => x,
            (a, b) if a == b => a,
            _ => Self::Many,
        }
    }
}

/// This is a price estimate. The materializer checks the actual chosen DAG
/// independently before it is allowed to erase any input.
struct Repeated<'a> {
    graph: &'a FrozenGraph,
    support: Vec<Support>,
    costs: CostModel,
}

impl<'a> Repeated<'a> {
    fn new(problem: Problem<'a>) -> Self {
        let graph = problem.egraph();
        let live = problem.graph();
        let mut support = vec![Support::Fixed; graph.num_classes()];
        let mut work = Vec::new();
        for l in live.lives() {
            let class = live.class(l);
            for node in graph.nodes(class) {
                let seed = match node {
                    ENode::Uniform(u) => Support::One(u.id),
                    ENode::Buffer(_) | ENode::Param(_) | ENode::Ref { .. } => Support::Many,
                    _ => continue,
                };
                support[class.index()] = support[class.index()].join(seed);
            }
        }
        // Reach a fixed point even with cyclic classes. A class rises at most
        // twice. Unioning all alternatives can only overestimate dependency.
        work.extend(
            live.lives()
                .filter(|&l| support[live.class(l).index()] != Support::Fixed),
        );
        while let Some(child) = work.pop() {
            let fact = support[live.class(child).index()];
            for parent in live.parents(child) {
                let prev = &mut support[parent.class().index()];
                let next = prev.join(fact);
                if next != *prev {
                    *prev = next;
                    work.push(parent.live());
                }
            }
        }
        Self {
            graph,
            support,
            costs: CostModel::latency_prior(),
        }
    }
}

impl CostFunction for Repeated<'_> {
    fn node_cost(&self, node: &ENode, parent: Option<OpKind>) -> usize {
        // An extraction prior, independent of actual cache admission.
        const FRAMES: usize = 8;
        let dependencies = node.children_slice().iter().fold(Support::Fixed, |s, &c| {
            s.join(self.support[self.graph.find(c).index()])
        });
        let cost = self.costs.node_cost(node, parent);
        if dependencies == Support::Many {
            cost.saturating_mul(FRAMES)
        } else {
            cost
        }
    }
}

/// Extract an alternative from the ordinary runtime saturation. The caller
/// supplies a linked pointwise expression. Binding identities and defaults
/// are restored after extraction, including on a canonical cache hit.
///
/// # Errors
/// Reports a refusal to admit the expression to the runtime vocabulary.
pub fn extract(
    arena: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
) -> Result<(ExprArena, ExprId), OptimizationError> {
    let shape = LatticeShape::new(extent);
    let job = Job {
        term: arena.term(root),
        leaves: &std::collections::BTreeMap::new(),
        alternatives: &[],
    };
    let canon = job.term.canonical();
    let obtained = saturated_for(&job, &canon, &mut runtime_optimizer(shape))
        .map_err(|reason| OptimizationError::Admission { unit: None, reason })?;
    let problem = obtained.saturated.frozen.problem();
    let dag = extract_dag_over(
        problem,
        &Pricing {
            costs: &Repeated::new(problem),
            shape,
        },
    );
    let (a, r) = dag.materialize(problem.egraph());
    #[cfg(feature = "saturation-telemetry")]
    obtained.record(dag.report, &a, r);
    Ok(job.restore_names(&obtained.saturated, &canon, a, r))
}

/// Rank keys by the distinct spatial work they could make reusable. This
/// upper bound ignores consumers outside a cut. The final decision charges
/// the residual DAG and all required table reads.
#[must_use]
pub fn keys(arena: &ExprArena) -> Vec<UniformIdentity> {
    let spatial = pixelflow_ir::variance::table(arena.dag());
    let mut support = vec![Support::Fixed; arena.len()];
    let mut work = std::collections::BTreeMap::new();
    for (id, node) in arena.nodes() {
        let fact = match node {
            ExprNode::Uniform(slot) => Support::One(arena.uniform_decl(slot).id),
            ExprNode::Buffer(_) | ExprNode::Param(_) | ExprNode::Placeholder(_) => Support::Many,
            _ => arena
                .children(id)
                .fold(Support::Fixed, |s, c| s.join(support[c.0 as usize])),
        };
        let i = id.0 as usize;
        support[i] = fact;
        if let Support::One(key) = fact
            && spatial[arena.at(id)].depends_on_x()
            && spatial[arena.at(id)].depends_on_y()
        {
            *work.entry(key).or_insert(0usize) += arena.kind(id).default_cost();
        }
    }
    let mut keys: Vec<_> = work.into_iter().collect();
    keys.sort_by_key(|&(_, cost)| core::cmp::Reverse(cost));
    keys.into_iter().map(|(key, _)| key).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{Kernel, Uniform};

    fn groups_cosine_and_root(arena: &ExprArena) -> bool {
        arena.nodes().any(|(_,node)|matches!(node,ExprNode::Binary(OpKind::Add,l,r)
            if matches!((arena.kind(l),arena.kind(r)),(OpKind::Cos,OpKind::Sqrt)|(OpKind::Sqrt,OpKind::Cos))))
    }

    #[test]
    fn regroup_by_binding_on_one_frozen_graph() {
        // The ordinary tie-break groups sqrt(a) with sin(b). Over repeated
        // frames the cos(a) + sqrt(a) alternative has just one dependency.
        for default in [1.25, 3.] {
            let a = Uniform::new(default);
            let b = Uniform::new(2.);
            let xy = Kernel::x().mul(&Kernel::y());
            let left = xy.mul(&b.kernel()).sin();
            let middle = xy.mul(&a.kernel()).cos();
            let right = xy.add(&a.kernel()).sqrt();
            let field = left.add(&middle).add(&right);
            let mut src = ExprArena::new();
            let root = src.splice_term(field.linked().term());
            let normal =
                crate::runtime::optimize_runtime(src.term(root), LatticeShape::new([321, 201]))
                    .unwrap();
            assert!(!groups_cosine_and_root(&normal.0));
            let (arena, root) = extract(&src, root, [321, 201]).unwrap();
            let (arena, _) = arena.compact(root);
            assert!(groups_cosine_and_root(&arena));
            assert_eq!(keys(&arena)[0], a.identity());
            assert_eq!(arena.uniforms(), src.uniforms());
        }
    }
}
