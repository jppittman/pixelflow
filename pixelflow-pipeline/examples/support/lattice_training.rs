//! Shared measurement and training corpus for experiments 13 and 15 through 18.
//! The experiment supplies its original random seed. Only the extra randomized
//! proposals have custom prices. The production candidate uses the same
//! optimizer, lattice and materialization as the held-out baseline.

use std::time::Instant;

use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::factor_pgo::{
    Adam, CircuitMatrices, CircuitMatrixEvaluator, FactorDag, MiniBatchAdam, NodeTag, OpVocab, Rng,
};
use pixelflow_pipeline::global_refinement::ProductionBaseline;
use pixelflow_pipeline::jit_bench::BenchSession;
use pixelflow_pipeline::shader_bench::{NAMED_KERNEL_NAMES, named_kernel, named_shadertoy_kernel};
use pixelflow_pipeline::training::bezier_family::{self, Lcg};
use pixelflow_search::egraph::{Extraction, IncrementalExtractor, Reranker};

use super::lattice_fixtures::train_branching_cells;

const PASS_A_REPS: usize = 5;
pub(super) const TRAIN_EPOCHS: usize = 220;
const TRAIN_LR: f32 = 0.008;
const TRAIN_WEIGHT_DECAY: f32 = 1e-4;

/// Reuse the training-data screen. Passing these samples alone cannot prove equivalence.
pub(super) fn passes_screen(max_rel: f32, nonfinite_mismatches: usize) -> bool {
    nonfinite_mismatches == 0 && max_rel < 1e-2
}

struct RandomOpReranker<'a> {
    vocab: &'a OpVocab,
    op_weights: Vec<f32>,
    depth_weight: f32,
}

impl<'a> RandomOpReranker<'a> {
    fn new(vocab: &'a OpVocab, rng: &mut Rng) -> Self {
        let op_weights = (0..vocab.len())
            .map(|_| 1.0 + rng.next_f32(1.0).abs() * 19.0)
            .collect();
        let depth_weight = rng.next_f32(1.0).abs() * 15.0;
        Self {
            vocab,
            op_weights,
            depth_weight,
        }
    }
}

impl Reranker for RandomOpReranker<'_> {
    fn score(&self, _extraction: &Extraction<'_>, arena: &ExprArena) -> f64 {
        let root = arena.id_of(
            arena
                .dag()
                .iter()
                .next_back()
                .expect("empty reranker input"),
        );
        let dag = FactorDag::from_arena(arena, root);
        let mut total = 0.0f64;
        let mut dp = vec![0.0f64; dag.nodes.len()];
        for (i, n) in dag.nodes.iter().enumerate() {
            let w = match n.tag {
                NodeTag::Op(op) => f64::from(self.op_weights[self.vocab.index(op)]),
                _ => 0.0,
            };
            total += w;
            let mc = n.children.iter().map(|&j| dp[j]).fold(0.0f64, f64::max);
            dp[i] = mc + w;
        }
        total + f64::from(self.depth_weight) * *dp.last().expect("empty factor DAG")
    }
}

pub(super) fn build_training_programs() -> Vec<(String, ExprArena, ExprId)> {
    let mut train_progs = Vec::new();
    for &name in &NAMED_KERNEL_NAMES {
        let k = named_kernel(name).unwrap_or_else(|| panic!("missing training program {name}"));
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        train_progs.push((name.to_string(), a, r));
    }
    let mut lcg = Lcg::new(0xBEEF_1300);
    for (fi, &form) in bezier_family::FORMS.iter().enumerate() {
        let (a, r) = form.build(&mut lcg);
        train_progs.push((format!("{}_{fi}", form.label()), a, r));
    }
    // Keep training membership stable if the general benchmark catalog moves.
    for name in [
        "cosine_palette",
        "smooth_min_scene",
        "mandelbrot_distance",
        "star_sdf",
    ] {
        let k = named_shadertoy_kernel(name)
            .unwrap_or_else(|| panic!("missing training program {name}"));
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        train_progs.push((name.to_string(), a, r));
    }
    {
        let k = train_branching_cells();
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        train_progs.push(("train_branching_cells".to_string(), a, r));
    }
    assert_eq!(train_progs.len(), 15, "incomplete training split");
    train_progs
}

pub(super) fn train_disjoint_value_model(
    session: &mut BenchSession,
    seed: u64,
    train_progs: &[(String, ExprArena, ExprId)],
    vocab: &OpVocab,
    shape: LatticeShape,
) -> (CircuitMatrixEvaluator, usize, f64) {
    let t0 = Instant::now();
    let prior = pixelflow_codegen::platform_cost_model();
    let mut rng = Rng::new(seed);
    let mut pools: Vec<Vec<(CircuitMatrices, f64)>> = Vec::new();

    let mut rejected = 0;
    for (index, (name, orig_a, orig_r)) in train_progs.iter().enumerate() {
        let ProductionBaseline {
            graph: g,
            witness,
            arena: da,
            root: dr,
            ..
        } = ProductionBaseline::measure(orig_a.term(*orig_r), shape)
            .unwrap_or_else(|e| panic!("production declined training program {name}: {e:?}"));
        let rc = witness.root;
        let mut cands = vec![(orig_a.clone(), *orig_r)];
        let mut try_push = |a: ExprArena, r: ExprId| {
            if !cands.iter().any(|(ea, er)| ea.subtree_eq(*er, &a, r)) {
                cands.push((a, r));
            }
        };
        try_push(da, dr);
        for _ in 0..6 {
            let rr = RandomOpReranker::new(vocab, &mut rng);
            let ext = IncrementalExtractor::with_policy(&rr, &prior.extraction);
            let (_, ex) = ext.extract_choices_only(&g, rc);
            let (ca, cr) = ex.to_arena();
            try_push(ca, cr);
        }
        // Only measurements from the same randomized group form a pair.
        let run = session
            .interleave_lattice(
                cands.iter().map(|(a, r)| (a, *r)),
                shape,
                seed ^ index as u64,
                PASS_A_REPS,
            )
            .unwrap_or_else(|e| panic!("training benchmark failed for {name}: {e}"));
        assert_eq!(cands.len(), run.timings.len());
        let mut labels = Vec::new();
        for ((a, r), timing) in cands.into_iter().zip(run.timings) {
            let rel = timing.num.max_rel;
            let nf = timing.num.nonfinite_mismatches;
            if !passes_screen(rel, nf) {
                rejected += 1;
                eprintln!("[Train] rejected {name} candidate: nonfinite={nf}, max_rel={rel}");
                continue;
            }
            let cm = CircuitMatrices::from_dag(&FactorDag::from_arena(&a, r));
            labels.push((cm, timing.summarize(..).0));
        }
        pools.push(labels);
    }

    let mut pairs: Vec<(&CircuitMatrices, &CircuitMatrices, f32)> = Vec::new();
    for pool in &pools {
        let mut local = Vec::new();
        for i in 0..pool.len() {
            for j in (i + 1)..pool.len() {
                let target = (pool[j].1 / pool[i].1).ln() as f32;
                local.push((&pool[i].0, &pool[j].0, target));
            }
        }
        if local.len() > 30 {
            for i in (1..local.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                local.swap(i, j);
            }
            local.truncate(30);
        }
        pairs.extend(local);
    }

    assert!(!pairs.is_empty(), "no training pairs");
    println!(
        "[Train] {} programs, {rejected} numerical exclusions",
        pools.len()
    );
    let mut eval = CircuitMatrixEvaluator::new(vocab, 2026);
    eval.fit_pairs(
        &pairs,
        vocab,
        MiniBatchAdam {
            adam: Adam {
                epochs: TRAIN_EPOCHS,
                lr: TRAIN_LR,
                weight_decay: TRAIN_WEIGHT_DECAY,
            },
            seed: 2_026_099,
        },
    );
    (eval, pairs.len(), t0.elapsed().as_secs_f64())
}
