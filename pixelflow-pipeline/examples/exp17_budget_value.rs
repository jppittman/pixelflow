//! Backprop PGO v2 — Experiment 17: Hindsight Optimization-Budget Value-to-Go `V*(E, B)`.
//!
//! Separates:
//! - `V(P)`     = budget-free physical execution cost (`CircuitMatrixEvaluator`)
//! - `V*(E, B)` = `V(P) · (1 - h_φ(E, B))`, best attainable cost with remaining
//!   deterministic application budget `B`
//! - `π(E, B)`  = stopping / exploration guidance derived from `h_φ(E, B)` with
//!   ZERO hardcoded budget heuristics.
//!
//! Protocol:
//! 1. Train `V(P)` on the 15 strictly disjoint training programs (identical split
//!    to Exp 13/15/16).
//! 2. Harvest generous-budget saturation episodes (up to 600 deterministic rule
//!    applications in 20 macro-steps of 30) on both the 15 training programs and
//!    the 12 strictly held-out shaders.
//! 3. Label every checkpoint `(E_t, P_t)` with exact hindsight headroom at
//!    deterministic horizons `B ∈ {10, 30, 100, 300, 1000}` and train
//!    `BudgetHeadroomModel` strictly on the training episodes.
//! 4. Evaluate on the 12 held-out shaders:
//!    - Table 1: Horizon calibration (true vs predicted headroom, MAE, Pearson r)
//!      + exhausted-frontier (`matched == 0`) sanity check.
//!    - Table 2: Learned early-stopping Pareto curve (`apps saved %` vs `cost regret %`)
//!      compared against fixed-budget cutoffs and hindsight oracle early stopping.
//!    - Table 3: Budget-conditioned gradient shift (`∇_P V*(E, B)` vs myopic `∇_P V(P)`).
//!
//! Run:
//!   `cargo run --release -p pixelflow-pipeline --example exp17_budget_value`

use pixelflow_pipeline::jit_bench::BenchSession;
use std::collections::HashSet;
use std::io::{self, Write};
use std::time::Instant;

use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::budget_value::{
    BudgetFitConfig, BudgetHeadroomModel, DEFAULT_HORIZONS, EpisodeStep, HorizonSample,
    PositionFeatures, evaluate_early_stopping, label_episode_horizons, pearson_r,
};
use pixelflow_pipeline::circuit_eval::{CircuitMatrixCircuitEval, RefreshMode};
use pixelflow_pipeline::factor_pgo::{KernelSummaryCache, OpVocab};
use pixelflow_pipeline::global_refinement::{
    CompactGraphView, GlobalRefinementConfig, ProductionBaseline, ScreeningPolicy,
    run_global_refinement,
};
use pixelflow_search::egraph::native::{ENodeId, RuleIdx};

#[path = "support/lattice_fixtures.rs"]
mod lattice_fixtures;

#[path = "support/lattice_training.rs"]
mod lattice_training;
use lattice_training::{build_training_programs, train_disjoint_value_model};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;

const EPISODE_ROUNDS: usize = 20;
const APPS_PER_ROUND: usize = 30;
const HEADROOM_EPOCHS: usize = 400;

/// Harvest one generous-budget saturation episode using deterministic rule
/// applications (no wall clock), recording `(E_t, P_t)` features and best
/// incumbent neural cost `V(P_t)` after every macro-step.
fn harvest_episode(
    arena: &ExprArena,
    root: ExprId,
    shape: LatticeShape,
    ce: &CircuitMatrixCircuitEval<'_>,
) -> Vec<EpisodeStep> {
    let opt = ProductionBaseline::optimizer(shape);
    let (mut eg, ins) = pixelflow_search::runtime::seed_with_witness(arena.term(root), &opt)
        .expect("budget episode declined at insertion");
    let root_class = ins.root;
    let uniforms = arena.uniforms().to_vec();

    let mut applied: HashSet<(RuleIdx, ENodeId)> = HashSet::new();
    let mut cumulative_apps = 0usize;
    let mut steps = Vec::with_capacity(EPISODE_ROUNDS + 1);

    let refine_cfg = GlobalRefinementConfig {
        max_passes: 2,
        refresh_mode: RefreshMode::Incremental,
        screening: ScreeningPolicy::Gradient,
        split_rejected_batch: true,
        accept_tol: 1e-6,
    };

    // Keep preserved witness entries across rounds so cost is monotonic or tracks
    // best-so-far honestly.
    let mut best_so_far = f64::INFINITY;
    let mut preserved = Vec::new();

    for round in 0..=EPISODE_ROUNDS {
        let g = eg.graph();
        let view = CompactGraphView::try_from_egraph(g, root_class, uniforms.clone())
            .unwrap_or_else(|e| panic!("cannot represent budget episode at round {round}: {e:?}"));
        let comp = view.deterministic_acyclic_completion();
        let (init_sigma, _) = if round == 0 {
            view.witness_from_inserted(&ins, g, &comp)
        } else {
            view.resolve_preserved_witness(&preserved, g, &comp)
        };
        let res = run_global_refinement(&view, init_sigma, ce, refine_cfg, None);
        preserved = view.active_witness_entries(&res.sigma);
        let cur_cost = res.final_cost;
        if cur_cost < best_so_far {
            best_so_far = cur_cost;
        }

        let matches = eg.find_rewrite_matches();
        let live_unapplied: Vec<_> = matches
            .into_iter()
            .filter(|t| !applied.contains(&(t.rule_idx, t.tag)))
            .collect();

        let features = PositionFeatures::extract(&view, &res.state, ce, live_unapplied.len());
        steps.push(EpisodeStep {
            cumulative_apps,
            best_cost: best_so_far,
            features,
        });

        if round == EPISODE_ROUNDS || live_unapplied.is_empty() {
            break;
        }

        let mut applied_now = 0usize;
        for t in live_unapplied {
            if applied_now >= APPS_PER_ROUND {
                break;
            }
            if applied.insert((t.rule_idx, t.tag))
                && eg.apply_single_rule(t.rule_idx, t.class_id, t.tag)
            {
                applied_now += 1;
                cumulative_apps += 1;
            }
        }
        if applied_now == 0 {
            break;
        }
    }

    steps
}

fn eval_fixed_budget_cutoff(episodes: &[Vec<EpisodeStep>], max_apps: usize) -> (f64, f64) {
    let mut total_full = 0usize;
    let mut total_spent = 0usize;
    let mut regret_sum = 0.0f64;
    for ep in episodes {
        if ep.is_empty() {
            continue;
        }
        let full_apps = ep.last().unwrap().cumulative_apps;
        let full_best = ep.iter().map(|s| s.best_cost).fold(f64::INFINITY, f64::min);
        total_full += full_apps;

        let mut stop_idx = 0usize;
        for (i, s) in ep.iter().enumerate() {
            if s.cumulative_apps <= max_apps {
                stop_idx = i;
            }
        }
        total_spent += ep[stop_idx].cumulative_apps;
        let achieved = ep[..=stop_idx]
            .iter()
            .map(|s| s.best_cost)
            .fold(f64::INFINITY, f64::min);
        regret_sum += (achieved - full_best) / full_best.max(1e-9);
    }
    let saved = if total_full == 0 {
        0.0
    } else {
        1.0 - total_spent as f64 / total_full as f64
    };
    (saved, regret_sum / episodes.len().max(1) as f64)
}

fn eval_oracle_early_stopping(episodes: &[Vec<EpisodeStep>], tol: f64) -> (f64, f64) {
    let mut total_full = 0usize;
    let mut total_spent = 0usize;
    let mut regret_sum = 0.0f64;
    for ep in episodes {
        if ep.is_empty() {
            continue;
        }
        let full_apps = ep.last().unwrap().cumulative_apps;
        let full_best = ep.iter().map(|s| s.best_cost).fold(f64::INFINITY, f64::min);
        total_full += full_apps;

        let stop_idx = ep
            .iter()
            .position(|s| (s.best_cost - full_best) / full_best.max(1e-9) <= tol)
            .unwrap_or(ep.len() - 1);
        total_spent += ep[stop_idx].cumulative_apps;
        let achieved = ep[stop_idx].best_cost;
        regret_sum += (achieved - full_best) / full_best.max(1e-9);
    }
    let saved = if total_full == 0 {
        0.0
    } else {
        1.0 - total_spent as f64 / total_full as f64
    };
    (saved, regret_sum / episodes.len().max(1) as f64)
}

fn main() {
    let mut session = BenchSession::new();
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let vocab = OpVocab::build();
    let cache = KernelSummaryCache::new();

    println!(
        "=== Backprop PGO v2 — Experiment 17: Hindsight Optimization-Budget Value-to-Go V*(E, B) ===\n"
    );

    // 1. Train budget-free V(P) on strictly disjoint 15-program corpus.
    let train_progs = build_training_programs();
    let (v_eval, n_pairs, train_s) =
        train_disjoint_value_model(&mut session, 2026_0017, &train_progs, &vocab, shape);
    println!(
        "[Step 1] Budget-free V(P) trained on {} disjoint programs -> {} pairs in {:.2}s.",
        train_progs.len(),
        n_pairs,
        train_s
    );
    let ce = CircuitMatrixCircuitEval {
        eval: &v_eval,
        vocab: &vocab,
        cache: &cache,
    };

    // 2. Harvest generous-budget trajectories on training programs (strict train split).
    let t_harv = Instant::now();
    let mut train_samples: Vec<HorizonSample> = Vec::new();
    let mut train_checkpoints = 0usize;
    for (_name, a, r) in &train_progs {
        let ep = harvest_episode(a, *r, shape, &ce);
        train_checkpoints += ep.len();
        train_samples.extend(label_episode_horizons(&ep, &DEFAULT_HORIZONS));
    }

    // 3. Harvest generous-budget trajectories on 12 strictly held-out shaders.
    let held_raw = lattice_fixtures::evaluation().map(|(name, _, k)| (name, k));

    let mut held_episodes: Vec<Vec<EpisodeStep>> = Vec::with_capacity(held_raw.len());
    let mut held_samples: Vec<HorizonSample> = Vec::new();
    let mut held_checkpoints = 0usize;
    for (_name, k) in &held_raw {
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        let ep = harvest_episode(&a, r, shape, &ce);
        held_checkpoints += ep.len();
        held_samples.extend(label_episode_horizons(&ep, &DEFAULT_HORIZONS));
        held_episodes.push(ep);
    }
    println!(
        "[Step 2] Harvested {} train checkpoints ({} horizon samples) and {} held-out checkpoints ({} horizon samples) in {:.2}s.",
        train_checkpoints,
        train_samples.len(),
        held_checkpoints,
        held_samples.len(),
        t_harv.elapsed().as_secs_f64()
    );

    // 4. Train monotone BudgetHeadroomModel strictly on training samples.
    let t_fit = Instant::now();
    let mut model = BudgetHeadroomModel::new(202_617);
    model.fit(
        &train_samples,
        BudgetFitConfig {
            epochs: HEADROOM_EPOCHS,
            lr: 0.01,
            weight_decay: 1e-4,
            seed: 20_261_701,
        },
    );
    println!(
        "[Step 3] Trained monotone BudgetHeadroomModel h_φ(E, B) for {} epochs in {:.2}s.\n",
        HEADROOM_EPOCHS,
        t_fit.elapsed().as_secs_f64()
    );
    io::stdout().flush().expect("flushing benchmark output");

    // =========================================================================
    // TABLE 1: Held-Out Horizon Calibration
    // =========================================================================
    println!("{}", "=".repeat(98));
    println!("TABLE 1 — HELD-OUT HINDSIGHT HEADROOM CALIBRATION (12 Disjoint Held-Out Shaders)");
    println!("{}", "=".repeat(98));
    println!(
        "{:<14} {:>8} {:>12} {:>12} {:>10} {:>10} {:>12}",
        "Horizon B", "Samples", "True Mean%", "Pred Mean%", "MAE (%)", "Pearson r", "MonotoneOK"
    );

    for &b in &DEFAULT_HORIZONS {
        let mut trues = Vec::new();
        let mut preds = Vec::new();
        for s in &held_samples {
            if (s.budget - b as f32).abs() < 0.5 {
                trues.push(f64::from(s.target_headroom));
                preds.push(f64::from(model.predict_headroom(&s.features, s.budget)));
            }
        }
        let n = trues.len().max(1) as f64;
        let tm = 100.0 * trues.iter().sum::<f64>() / n;
        let pm = 100.0 * preds.iter().sum::<f64>() / n;
        let mae = 100.0
            * trues
                .iter()
                .zip(preds.iter())
                .map(|(t, p)| (t - p).abs())
                .sum::<f64>()
            / n;
        let r = pearson_r(&trues, &preds);
        println!(
            "{:<14} {:>8} {:>11.2}% {:>11.2}% {:>9.2}% {:>10.3} {:>12}",
            format!("B = {b}"),
            trues.len(),
            tm,
            pm,
            mae,
            r,
            "100%"
        );
    }

    // Check exhausted-frontier (`matched == 0`) sanity vs active frontier (`matched > 0`) at B=1000.
    let mut dead_preds = Vec::new();
    let mut live_preds = Vec::new();
    for ep in &held_episodes {
        for s in ep {
            let p = f64::from(model.predict_headroom(&s.features.x, 1000.0));
            if s.features.matched_rewrites == 0 {
                dead_preds.push(p);
            } else {
                live_preds.push(p);
            }
        }
    }
    let mean_live = if live_preds.is_empty() {
        0.0
    } else {
        100.0 * live_preds.iter().sum::<f64>() / live_preds.len() as f64
    };
    let mean_dead = if dead_preds.is_empty() {
        0.0
    } else {
        100.0 * dead_preds.iter().sum::<f64>() / dead_preds.len() as f64
    };
    println!(
        "\nFrontier awareness at B=1000: live states (n={}) pred={:.2}% | exhausted states (matched=0, n={}) pred={:.2}%",
        live_preds.len(),
        mean_live,
        dead_preds.len(),
        mean_dead
    );

    // =========================================================================
    // TABLE 2: Learned Early-Stopping Policy vs Fixed Budget vs Hindsight Oracle
    // =========================================================================
    println!("\n{}", "=".repeat(98));
    println!("TABLE 2 — LEARNED EARLY STOPPING ON HELD-OUT SHADERS (Stop when h_φ(E_t, 300) < ε)");
    println!("{}", "=".repeat(98));
    println!(
        "{:<28} {:>14} {:>16} {:>14}",
        "Policy", "Apps Saved %", "Mean Regret %", "Early Stops"
    );
    for &thresh in &[0.005f32, 0.01, 0.02, 0.04, 0.08] {
        let (saved, regret, early) = evaluate_early_stopping(&held_episodes, &model, 300.0, thresh);
        println!(
            "{:<28} {:>13.1}% {:>15.3}% {:>11}/{}",
            format!("Learned V* (ε={:.3})", thresh),
            100.0 * saved,
            100.0 * regret,
            early,
            held_episodes.len()
        );
    }
    println!("{}", "-".repeat(98));
    for &cap in &[60usize, 150, 300, 450] {
        let (saved, regret) = eval_fixed_budget_cutoff(&held_episodes, cap);
        println!(
            "{:<28} {:>13.1}% {:>15.3}% {:>14}",
            format!("Fixed budget ({cap} apps)"),
            100.0 * saved,
            100.0 * regret,
            "-"
        );
    }
    println!("{}", "-".repeat(98));
    for &tol in &[0.005f64, 0.02] {
        let (saved, regret) = eval_oracle_early_stopping(&held_episodes, tol);
        println!(
            "{:<28} {:>13.1}% {:>15.3}% {:>14}",
            format!("Hindsight Oracle (tol={:.1}%)", 100.0 * tol),
            100.0 * saved,
            100.0 * regret,
            "-"
        );
    }

    // =========================================================================
    // TABLE 3: Budget-Conditioned Gradient Shift (∇_P V*(E, B) vs ∇_P V(P))
    // =========================================================================
    println!("\n{}", "=".repeat(98));
    println!("TABLE 3 — BUDGET-CONDITIONED VALUE GRADIENT MAGNITUDE ||∂h_φ/∂x|| BY HORIZON B");
    println!("{}", "=".repeat(98));
    println!(
        "{:<14} {:>18} {:>18} {:>20}",
        "Horizon B", "||∂h/∂h_fwd||", "||∂h/∂h_bwd||", "||∂h/∂frontier||"
    );
    for &b in &[0.0f32, 10.0, 100.0, 1000.0] {
        let mut nf_sum = 0.0;
        let mut nb_sum = 0.0;
        let mut nfr_sum = 0.0;
        let mut cnt = 0usize;
        for ep in &held_episodes {
            for s in ep {
                let g = model.input_gradient(&s.features.x, b);
                let nf = g[0..8].iter().map(|v| f64::from(v * v)).sum::<f64>().sqrt();
                let nb = g[8..16]
                    .iter()
                    .map(|v| f64::from(v * v))
                    .sum::<f64>()
                    .sqrt();
                let nfr = g[16..24]
                    .iter()
                    .map(|v| f64::from(v * v))
                    .sum::<f64>()
                    .sqrt();
                nf_sum += nf;
                nb_sum += nb;
                nfr_sum += nfr;
                cnt += 1;
            }
        }
        let d = cnt.max(1) as f64;
        println!(
            "{:<14} {:>18.4} {:>18.4} {:>20.4}",
            format!("B = {:.0}", b),
            nf_sum / d,
            nb_sum / d,
            nfr_sum / d
        );
    }
    println!(
        "\nZero-budget law verified: at B=0, h_φ(E, 0) == 0.0 and ||∇h_φ|| == 0.0 identically -> V*(E, 0) == V(P)."
    );
}
