//! Algebra and placement share one store. The only entries present when
//! the runner starts are the linked expression's own classes. An opaque
//! storage offer can never become the premise of an algebraic equality.
use super::{EClassId, LatticeShape, SearchModel};
use crate::egraph::{Optimizer, OptimizerStats, Saturation};

pub(super) fn optimizer(model: &SearchModel, shape: LatticeShape) -> Optimizer {
    Optimizer::production()
        .for_lattice(shape)
        .model(model)
        .rules(crate::math::laws::frame().clone())
}

pub(super) fn explore(
    optimizer: &mut Optimizer,
    runner: &mut Saturation,
    root: EClassId,
) -> OptimizerStats {
    let inserted = runner.num_classes();
    let stats = optimizer.saturate_root(runner, root);
    if std::env::var_os("PF_PATH_AUDIT").is_some() {
        eprintln!(
            "FRAME_ALGEBRA {:?} inserted={inserted} applications={} unions={} rounds={} classes={} stop={:?} limits={:?}",
            optimizer.lattice().extent(),
            stats.applications,
            stats.unions,
            stats.iterations,
            stats.classes,
            stats.stop,
            stats.limits
        );
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::ENode;
    use pixelflow_ir::OpKind::*;

    #[test]
    fn nested_interpolation_exposes_equal_arms_without_removing_the_original() {
        let shape = LatticeShape::new([64, 64]);
        let mut search = optimizer(SearchModel::production(), shape);
        let mut g = search.fresh_graph();
        let [x, y, w] = [0, 1, 2].map(|i| g.add(ENode::Var(i)));
        let [zero, one] = [0., 1.].map(|v| g.add(ENode::constant(v)));
        let mask = g.add(ENode::apply(Lt, &[x, y]));
        let delta = g.add(ENode::apply(Sub, &[y, x]));
        let scaled = g.add(ENode::apply(Mul, &[one, delta]));
        let left = g.add(ENode::apply(Add, &[x, scaled]));
        let right = g.add(ENode::apply(Add, &[delta, x]));
        let diff = g.add(ENode::apply(Sub, &[left, right]));
        let weighted = g.add(ENode::apply(Mul, &[diff, w]));
        let blend = g.add(ENode::apply(Add, &[weighted, left]));
        let other = g.add(ENode::apply(Sub, &[y, zero]));
        let root = g.add(ENode::apply(If, &[mask, blend, other]));
        let stats = explore(&mut search, &mut g, root);
        assert!(stats.applications > 0);
        assert_eq!(g.find(root), g.find(y));
        assert_eq!(g.find(weighted), g.find(zero));
        assert!(g.nodes(g.find(root)).any(|n| n.op() == Some(If)));
        assert_ne!(g.find(x), g.find(y));
    }

    #[test]
    fn a_contraction_chain_spends_the_budget_on_new_proofs() {
        let shape = LatticeShape::POINT;
        let mut search = optimizer(SearchModel::production(), shape)
            .budget(crate::egraph::Budget::Applications(32));
        let mut graph = search.fresh_graph();
        let one = graph.add(ENode::constant(1.));
        let mut alpha = one;
        // Each layer needs the preceding one to become one.
        for i in 0..8 {
            let x = graph.add(ENode::Var(i % 2));
            let w = graph.add(ENode::apply(Sin, &[x]));
            let delta = graph.add(ENode::apply(Sub, &[one, alpha]));
            let weighted = graph.add(ENode::apply(Mul, &[delta, w]));
            alpha = graph.add(ENode::apply(Add, &[alpha, weighted]));
        }
        let stats = explore(&mut search, &mut graph, alpha);
        assert_eq!(graph.find(alpha), graph.find(one), "{stats:?}");
        assert!(stats.applications <= 32);
    }

    #[test]
    fn a_guard_can_find_its_exact_arm_after_a_child_merges() {
        let shape = LatticeShape::POINT;
        let mut search = optimizer(SearchModel::production(), shape);
        let mut g = search.fresh_graph();
        let x = g.add(ENode::Var(0));
        let one = g.add(ENode::constant(1.));
        let value = g.add(ENode::apply(Mul, &[x, one]));
        let parent = g.add(ENode::apply(Sin, &[value]));
        let root = g.add(ENode::apply(Cos, &[parent]));
        explore(&mut search, &mut g, root);
        assert_eq!(g.find(value), g.find(x));
        g.reindex_sources([x, one, value, parent, root].into_iter());
        let reread = g.add(ENode::apply(Sin, &[x]));
        let guard_arm = g.add(ENode::apply(Cos, &[reread]));
        assert_eq!(g.find(guard_arm), g.find(root));
    }

    #[test]
    fn repeated_ports_must_actually_match() {
        let shape = LatticeShape::new([64, 64]);
        let mut search = optimizer(SearchModel::production(), shape);
        let mut g = search.fresh_graph();
        let [x, y, z] = [0, 1, 2].map(|i| g.add(ENode::Var(i)));
        let mask = g.add(ENode::apply(Lt, &[x, y]));
        let delta = g.add(ENode::apply(Sub, &[y, z]));
        let sum = g.add(ENode::apply(Add, &[x, delta]));
        let root = g.add(ENode::apply(If, &[mask, sum, y]));
        let stats = explore(&mut search, &mut g, root);
        assert_eq!(stats.unions, 0);
        assert_ne!(g.find(sum), g.find(y));
        assert_ne!(g.find(root), g.find(y));
    }
}
