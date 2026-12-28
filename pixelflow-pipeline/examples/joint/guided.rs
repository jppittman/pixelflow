//! A fixed per-rule guide trained on strict-positive rates. Only the TRAIN
//! columns of the reminted report are read, keyed by stable rule identity.
//! The guide ranks applicable matches. The normal runner revalidates each
//! match and commits at most 24 applications before extracting the whole DAG.
use super::{
    Pair,
    flat::{self, SHAPE},
};
use pixelflow_ir::Kernel;
use pixelflow_pipeline::{
    jit_bench::BenchSession, training::guide_linear::per_rule_rate_guide_from_report,
};
use pixelflow_search::{
    egraph::{
        decision::{Exploration, SearchModel},
        native::{Budget, SaturationStop},
    },
    nnue::guide::{into_policy, linear::PerRuleRateGuide},
    runtime::{runtime_optimizer, seed_with_witness},
};
use std::path::Path;

const BUDGET: u64 = 24;

// Two dependent batches of samples. Each needs both the upper and
// lower envelopes, so its values stay live across the first reduction.
// The second batch can reuse the first one's expired spill intervals.
fn spread(base: &Kernel, count: usize) -> Kernel {
    let k = Kernel::constant;
    let y = Kernel::y();
    let samples: Vec<_> = (0..count)
        .map(|i| {
            let dy = y.sub(&k(((11 * i + 3) % 67) as f32));
            let dx = base.sub(&k(i as f32 + 0.75));
            dx.mul(&dx).add(&dy.mul(&dy)).add(&k(1.)).sqrt()
        })
        .collect();
    let lo = samples
        .iter()
        .cloned()
        .reduce(|a, b| a.min(&b))
        .expect("samples");
    let hi = samples
        .into_iter()
        .reduce(|a, b| a.max(&b))
        .expect("samples");
    hi.sub(&lo)
}

fn radial() -> Kernel {
    let k = Kernel::constant;
    let x = Kernel::x();
    let y = Kernel::y();
    (0..9).fold(k(0.0), |sum, i| {
        let d = x.sub(&k(i as f32 * 4.0));
        let scale = y.mul(&y).add(&d.mul(&d)).add(&k(1.)).sqrt().recip();
        sum.add(&scale.mul(&d))
    })
}

pub struct Suite {
    cases: Vec<(&'static str, Kernel)>,
    guide: PerRuleRateGuide,
    clock: BenchSession,
}

impl Suite {
    pub fn new() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../docs/results/2026-09-02-train-guide-additive-remint-report.json");
        let guide = per_rule_rate_guide_from_report(&path).expect("strict TRAIN guide report");
        let x = Kernel::x();
        let y = Kernel::y();
        let cases = vec![
            ("guided/spread", spread(&spread(&x, 40), 40)),
            ("guided/radial", radial()),
            ("guided/envelope", spread(&x.add(&y).sin(), 15)),
        ];
        Self {
            cases,
            guide,
            clock: super::calibrated(),
        }
    }

    pub fn len(&self) -> usize {
        self.cases.len()
    }
    pub(super) fn query(&self, i: usize) -> [u64; 8] {
        pixelflow_pipeline::dag_query::query(self.cases[i].1.term())
    }
    pub fn name(&self, i: usize) -> &str {
        self.cases[i].0
    }
    fn select<'m, const N: usize>(
        &self,
        i: usize,
        models: [&'m SearchModel; N],
    ) -> [(
        pixelflow_ir::ExprArena,
        pixelflow_ir::ExprId,
        &'m SearchModel,
    ); N] {
        let (name, case) = &self.cases[i];
        models.map(|model| {
            // GuidedEpisode replaces the deterministic sweep. Optimizer::saturate
            // explicitly excludes these four inactive rows in the guided arm.
            let mut policy = model.clone();
            policy.exploration.rule = Exploration::DEFAULT.rule;
            policy.exploration.class = Exploration::DEFAULT.class;
            policy.exploration.scan = Exploration::DEFAULT.scan;
            policy.exploration.rebuild = Exploration::DEFAULT.rebuild;
            let mut opt = runtime_optimizer(SHAPE)
                .model(&policy)
                .budget(Budget::Applications(BUDGET))
                .guide(Some(into_policy(Box::new(self.guide.clone()))));
            let (mut graph, witness) = seed_with_witness(case.term(), &opt)
                .unwrap_or_else(|e| panic!("guided seed {name}: {e:?}"));
            let result = opt.run(&mut graph, witness.root);
            let actions = graph.application_count();
            assert!(
                actions <= BUDGET,
                "guided cap exceeded on {name}: {actions} > {BUDGET}"
            );
            assert_ne!(
                result.stats.stop,
                SaturationStop::Timeout,
                "timed out on {name}"
            );
            if actions == 0 {
                // A sampled tier can exhaust its class cap on insertion,
                // before the first legal rewrite. Price that actual residual.
                assert_eq!(
                    result.stats.stop,
                    SaturationStop::MintedCap,
                    "unexpected zero guided actions on {name}: {:?}",
                    result.stats
                );
                eprintln!(
                    "guided {name} exhausted its class allowance before the first action: {:?}",
                    result.stats
                );
            }
            let (arena, root) = result.to_arena(&graph, witness.root);
            let (arena, root) = arena.relink(root, case.buffers(), case.uniforms());
            (arena, root, model)
        })
    }
    pub fn four(
        &mut self,
        i: usize,
        models: [&SearchModel; 4],
        seed: u64,
        rounds: usize,
    ) -> super::factorial::Table {
        let selected = self.select(i, models);
        let name = self.name(i).to_owned();
        flat::measure_four(&mut self.clock, &name, selected, seed, rounds)
    }
    pub fn pair(&mut self, i: usize, models: [&SearchModel; 2], seed: u64, rounds: usize) -> Pair {
        let selected = self.select(i, models);
        let name = self.name(i).to_owned();
        flat::measure(&mut self.clock, &name, selected, seed, rounds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    #[test]
    fn guided_priority_changes_the_selected_image() {
        let mut suite = Suite::new();
        let stock = pixelflow_codegen::platform_search_model();
        let unordered = stock
            .reweighted([(("exploration.guided", "ahead"), 0)])
            .expect("guided ranking");
        let mut changed = 0;
        for i in 0..suite.len() {
            let pair = suite.pair(i, [stock, &unordered], 213, 4);
            eprintln!(
                "{} same={} changed={}",
                suite.name(i),
                pair.identical,
                pair.changed_outputs
            );
            changed += usize::from(!pair.identical);
        }
        assert!(changed > 0, "the guide changed no measured image");
    }

    #[test]
    fn guided_training_reaches_real_ranks_and_expired_vector_slots() {
        let mut suite = Suite::new();
        let seen = Arc::new(Mutex::new((0, 0, 0)));
        let log = Arc::clone(&seen);
        let model = pixelflow_codegen::platform_search_model()
            .clone()
            .with_scheduler(|batch| batch.iter().map(|x| x.score).collect())
            .observe(move |obs| {
                let mut counters = log.lock().unwrap();
                match obs.site.row() {
                    "exploration.guided" => {
                        counters.0 += 1;
                        counters.1 += usize::from(obs.score > 0);
                    }
                    "allocation.vector_slot" => counters.2 += 1,
                    "exploration.rule"
                    | "exploration.class"
                    | "exploration.scan"
                    | "exploration.rebuild" => panic!("inactive sweep row"),
                    _ => {}
                }
            });
        for i in 0..suite.len() {
            let pair = suite.pair(i, [&model, &model], 311, 4);
            assert!(pair.identical);
            eprintln!("{} cumulative {:?}", suite.name(i), seen.lock().unwrap());
        }
        let (visits, ranked, reused) = *seen.lock().unwrap();
        assert!(visits > ranked && ranked > 0);
        assert!(reused > 0, "no expired vector slots");
    }
}
