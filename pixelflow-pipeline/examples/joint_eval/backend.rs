use pixelflow_codegen::emit::CompileResult;
use pixelflow_codegen::jit_cache::FrameImages;
use pixelflow_ir::{LatticeShape, Term};
use pixelflow_pipeline::{dag_attention::Policy, global_refinement::ProductionBaseline};
use pixelflow_search::egraph::decision::SearchModel;

pub(super) use pixelflow_codegen::dag_attention::parse_prices as prices;

pub const BASE: &str = "stock";

impl super::Attention for Policy {
    fn model(&self, source: Term<'_>) -> SearchModel {
        Policy::model(self, source)
    }

    fn choices(&self, source: Term<'_>) -> Vec<String> {
        Policy::choices(self, source)
    }
}

pub(super) fn attention(path: &std::path::Path) -> Box<dyn super::Attention> {
    Box::new(Policy::load(path))
}

pub fn select(source: Term<'_>, shape: LatticeShape, model: &SearchModel) -> ProductionBaseline {
    ProductionBaseline::measure_with_search(source, shape, model).expect("production selection")
}
pub fn emit(selected: Term<'_>, shape: LatticeShape, model: &SearchModel) -> CompileResult {
    FrameImages::new(Some(model))
        .profile_extracted(selected, shape)
        .expect("production emission")
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Kernel;
    use std::collections::BTreeSet;
    use std::sync::{Arc, Mutex};

    #[test]
    fn synthetic_probe_reaches_search_extraction_and_registers() {
        let x = Kernel::x();
        let y = Kernel::y();
        let source = x.add(&y).mul(&x.add(&Kernel::constant(0.25))).sqrt();
        let edits = [
            (("exploration.applications", "minted"), 39),
            (("costs.extraction.node", "xy"), 2),
            (("allocation.register", "reverse"), 2),
        ];
        let trial = pixelflow_codegen::platform_search_model()
            .reweighted(edits)
            .unwrap();
        let seen = Arc::new(Mutex::new(BTreeSet::new()));
        let log = seen.clone();
        let observed = trial.clone().observe(move |o| {
            for ((row, column), price) in edits {
                if row == o.site.row() {
                    let i = o.columns.iter().position(|&c| c == column).unwrap();
                    assert_eq!(o.weights[i], price, "wrong {row}.{column}");
                    if o.inputs[i] != 0 {
                        log.lock().unwrap().insert(row);
                    }
                }
            }
        });
        let shape = LatticeShape::new([64, 64]);
        let run = |m| {
            let p = select(source.term(), shape, m);
            let t = p.arena.term(p.root);
            (
                t.canonical().key,
                emit(t, shape, m).code.as_bytes().to_vec(),
            )
        };
        let quiet = run(&trial);
        assert_eq!(run(&observed), quiet);
        assert_eq!(
            *seen.lock().unwrap(),
            edits.map(|((row, _), _)| row).into_iter().collect(),
            "missing scored phase"
        );
        let plain = run(pixelflow_codegen::platform_search_model());
        assert_ne!(plain.1, quiet.1, "no native image reversal");
    }
}
