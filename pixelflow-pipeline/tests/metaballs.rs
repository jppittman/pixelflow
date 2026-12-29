//! Both the threshold and the soft clamp consume the same field.
use pixelflow_ir::{LatticeShape, OpKind};
use pixelflow_pipeline::shader_bench::named_kernel;
use pixelflow_search::Saturate;
use pixelflow_search::egraph::{CostFunction, CostNode, ExtractionObjective};

struct One;

impl CostFunction for One {
    fn extraction(&self) -> &pixelflow_search::egraph::decision::Extraction {
        use pixelflow_search::egraph::decision::Extraction;
        static POLICY: std::sync::LazyLock<Extraction> = std::sync::LazyLock::new(|| {
            let mut policy = Extraction::DEFAULT;
            policy.guard.extra = 1;
            policy
        });
        &POLICY
    }

    fn node_cost(&self, _: CostNode<'_>) -> usize {
        1
    }
}

#[test]
fn unit_prices_keep_the_metaballs_field_shared() {
    let shader = named_kernel("metaballs").expect("benchmark fixture");
    let options = Saturate::runtime(LatticeShape::new([64, 64]))
        .explore(shader.term())
        .expect("the runtime supports this shader");
    let result = options.extract(&One, LatticeShape::POINT);
    let term = result.arena.term(result.root);
    assert_eq!(result.report.objective, ExtractionObjective::Shared);
    // Count the actual materialized nodes once, including leaves and both arms.
    let count = term.node().descendants().count();
    assert_eq!(count, term.node_count());
    assert_eq!(result.cost.dag, count as u64);
    assert!(
        count <= 44,
        "the common field fits in 44 nodes, got {count}"
    );
    let field = term
        .node()
        .descendants()
        .find(|node| node.op() == Some(OpKind::Ge))
        .expect("the hard threshold")
        .children()
        .next()
        .expect("field operand");
    let shared = term.node().descendants().any(|node| {
        node.op() == Some(OpKind::MulAdd)
            && node
                .children()
                .any(|child| result.arena.id_of(child) == result.arena.id_of(field))
    });
    assert!(shared, "the soft clamp must use the threshold's field");
}
