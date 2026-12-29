//! Diagnostic only. Compare three extraction entry points on fixed inputs.
#[path = "support/lattice_fixtures.rs"]
mod fixtures;
use pixelflow_codegen::platform_search_model;
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::global_refinement::ProductionBaseline;
use pixelflow_search::egraph::{Vocabulary, native::RuleSet};
use pixelflow_search::{
    Saturate,
    egraph::{CostFunction, CostNode},
    runtime::optimize_runtime_with_search,
};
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

fn artifact(src: &ExprArena, a: &ExprArena, r: ExprId, shape: LatticeShape) -> (u64, Vec<u8>) {
    let (a, r) = a.relink(r, &[], src.uniforms());
    let (a, r) = pixelflow_ir::passes::lower_dwrt_owned(&a, r).expect("lower derivatives");
    let program = pixelflow_codegen::jit_cache::FrameImages::new(None)
        .profile_extracted(a.term(r), shape)
        .expect("emit program");
    (a.term(r).key().bits(), program.code.as_bytes().to_vec())
}
fn main() {
    let shape = LatticeShape::new([64, 64]);
    let model = platform_search_model();
    println!(
        "shader,group,fixture,live,prod,facade,platform_nodes,unit_nodes,unit_arm,unit_claim,unit_key,platform_bytes,unit_bytes,changed"
    );
    let mut differences = 0;
    for (name, group, k) in fixtures::evaluation() {
        let mut src = ExprArena::new();
        let id = src.splice_term(k.term());
        assert!(src.buffers().is_empty());
        let term = src.term(id);
        let actual =
            optimize_runtime_with_search(term, shape, model).expect("live runtime fixture");
        let (live, live_bytes) = artifact(&src, &actual.0, actual.1, shape);
        let base = ProductionBaseline::measure(term, shape).expect("production fixture");
        let (prod, prod_bytes) = artifact(&src, &base.arena, base.root, shape);
        let graph = Saturate::runtime(shape)
            .with_search(model)
            .explore(term)
            .expect("facade fixture");
        let selected = graph.extract(&model.costs, shape);
        let (facade, facade_bytes) = artifact(&src, &selected.arena, selected.root, shape);
        let unit = graph.extract(&One, LatticeShape::POINT);
        let count = unit.arena.term(unit.root).node_count();
        let (uk, uk_bytes) = artifact(&src, &unit.arena, unit.root, shape);
        assert!(
            live_bytes == prod_bytes && live_bytes == facade_bytes,
            "different native programs for {name}"
        );
        // Independent saturation, same native optimizer, matrix-generated actions.
        // Reuse its frozen graph for both objectives.
        let (rules, audit) = RuleSet::checked_runtime_matrices();
        let engine = ProductionBaseline::optimizer(shape).rules(rules);
        let alternatives = Saturate::using(
            engine,
            pixelflow_search::saturate_pass::Domain {
                vocab: Vocabulary::Runtime,
                shape,
            },
            model.costs.clone(),
        )
        .explore(term)
        .expect("matrix exploration");
        let picked = alternatives.extract(&model.costs, shape);
        let flat = alternatives.extract(&One, LatticeShape::POINT);
        let (pk, pcode) = artifact(&src, &picked.arena, picked.root, shape);
        let (fk, fcode) = artifact(&src, &flat.arena, flat.root, shape);
        assert_eq!(picked.cost, selected.cost, "platform cost {name}");
        assert_eq!(flat.cost, unit.cost, "unit cost {name}");
        assert!(
            pk == live && pcode == live_bytes,
            "matrix changed platform program {name}"
        );
        assert!(
            fk == uk && fcode == uk_bytes,
            "matrix changed unit program {name}"
        );
        let mut projected = 0;
        for row in audit.counts() {
            projected += row.ordered + row.transposed;
            eprintln!(
                "MATRIX\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                row.rule,
                row.paired,
                row.ordered,
                row.transposed,
                row.unpaired,
                row.other_binding,
                row.other_edit
            );
        }
        assert!(projected > 0, "no matrix edit supplied for {name}");
        let delta = live_bytes != uk_bytes;
        let pbytes = live_bytes.len();
        let ubytes = uk_bytes.len();
        println!(
            "{name},{group},{:016x},{live:016x},{prod:016x},{facade:016x},{},{count},{:?},{},{uk:016x},{pbytes},{ubytes},{delta}",
            term.key().bits(),
            selected.arena.term(selected.root).node_count(),
            unit.report.objective,
            unit.cost.dag
        );
        if prod != live || prod != facade || count as u64 != unit.cost.dag {
            eprintln!(
                "Unmatched fixture {name} live={live:x}, prod={prod:x}, facade={facade:x}, count={count}, claim={}",
                unit.cost.dag
            );
            differences += 1;
        }
    }
    assert_eq!(differences, 0, "unmatched fixtures");
}
