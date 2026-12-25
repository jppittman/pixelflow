//! Shared measurement and training corpus for experiments 13 and 15 through 18.
//! The experiment supplies its original random seed. Only the extra randomized
//! proposals have custom prices. The production candidate uses the same
//! optimizer, lattice and materialization as the held-out baseline.

use std::time::Instant;

use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::factor_pgo::{
    Adam, CircuitMatrices, CircuitMatrixEvaluator, FactorDag, MiniBatchAdam, OpVocab, Rng,
};
use pixelflow_pipeline::global_refinement::ProductionBaseline;
use pixelflow_pipeline::jit_bench::BenchSession;
use pixelflow_pipeline::shader_bench::{NAMED_KERNEL_NAMES, named_kernel, named_shadertoy_kernel};
use pixelflow_pipeline::training::bezier_family::{self, Lcg};

use super::lattice_fixtures::train_branching_cells;

const PASS_A_REPS: usize = 5;
pub(super) const TRAIN_EPOCHS: usize = 220;
const TRAIN_LR: f32 = 0.008;
const TRAIN_WEIGHT_DECAY: f32 = 1e-4;

/// Reuse the training-data screen. Passing these samples alone cannot prove equivalence.
pub(super) fn passes_screen(max_rel: f32, nonfinite_mismatches: usize) -> bool {
    nonfinite_mismatches == 0 && max_rel < 1e-2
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
            selected,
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
        // Sample six prices on exactly the same graph as the production term.
        // Fixed-point weights keep fractional operation and depth preferences.
        for _ in 0..6 {
            let mut prices = prior.clone();
            for op in pixelflow_ir::OpKind::all() {
                let weight = 1.0 + rng.next_f32(1.0).abs() * 19.0;
                prices.set_cost(op, (weight * 256.0).round() as usize);
            }
            prices.extraction.member.work = 256;
            prices.extraction.member.critical_path =
                (rng.next_f32(1.0).abs() * 15.0 * 256.0).round() as u32;
            let candidate = ProductionBaseline::optimizer(shape).cost(prices).extract(
                &g,
                rc,
                selected.stats.clone(),
            );
            let (a, r) = candidate.to_arena(&g, rc);
            let env = orig_a.term(*orig_r).env();
            let (a, r) = a.relink(r, &env.buffers, &env.uniforms);
            try_push(a, r);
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
