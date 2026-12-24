//! Backprop PGO v2 — Experiment 18: Budget-Conditioned Action-Value `Q(E, r, B)`
//! via Forked-Rollout Self-Play.
//!
//! The default control fits circuit-cost differences. Each fork starts from the
//! same state and runs independently for each remaining budget. All other
//! legal moves remain available. The initial evaluator and final execution use hardware timing.
//!
//! Caller supplies a hard deterministic application budget `B`. Termination is
//! strictly deterministic: stop ONLY on quiescence or `remaining_budget == 0`.
//!
//! What we learn is how remaining budget `B` shifts the relative value of
//! candidate rewrite applications `r`:
//! - At `B = 0` (final application): `Q_φ(E, r, 0) == imm_term(r)` identically
//!   (exact Greedy immediate-gain ranking).
//! - At large `B` (`B = 16, 48`): signed `enable_head_φ(x_r, B)` can flip
//!   preference toward enabling/bridge rewrites that unlock deeper downstream
//!   simplifications, using purely structural circuit & frontier signals (zero
//!   rule names, zero `RewriteAction` enum matching).
//!
//! Run the control with `cargo run --release -p pixelflow-pipeline --features training --example exp18_action_value_rollouts`.
//!
//! Add `-- --hardware 0` to train on timed, production-extracted continuations.
//! The number is a trial ID for timing order and the shuffle control.

#[path = "support/fork_bench.rs"]
mod fork_bench;

use std::io::{self, Write};
use std::time::Instant;

use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::action_value::{
    ActionValueFitConfig, ActionValueModel, BudgetStopReason, BudgetedPolicy, BudgetedRunConfig,
    DEFAULT_ROLLOUT_HORIZONS, ForkPair, PairLossConfig, ProgramSpec, RolloutConfig,
    SnapshotRollout, build_matched_pairs, collect_forked_rollouts,
    collect_forked_rollouts_with_policy, compute_fork_census, evaluate_pairs_at_horizon,
    run_budgeted_optimizer,
};
use pixelflow_pipeline::circuit_eval::CircuitMatrixCircuitEval;
use pixelflow_pipeline::factor_pgo::{KernelSummaryCache, OpVocab};
use pixelflow_pipeline::jit_bench::BenchSession;

#[path = "support/lattice_fixtures.rs"]
mod lattice_fixtures;

#[path = "support/lattice_training.rs"]
mod lattice_training;
use lattice_training::{build_training_programs, train_disjoint_value_model};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;
const INTERLEAVED_ROUNDS: usize = 9;

const EVAL_BUDGETS: [usize; 3] = [4, 16, 48];
const COMMIT_PER_ROUND: usize = 4;

fn build_held_out_shaders() -> Vec<(&'static str, ExprArena, ExprId)> {
    let held_raw = lattice_fixtures::evaluation().map(|(name, _, k)| (name, k));

    held_raw
        .into_iter()
        .map(|(name, k)| {
            let mut a = ExprArena::new();
            let r = a.splice_term(k.term());
            (name, a, r)
        })
        .collect()
}

fn greedy_pair_accuracy(pairs: &[ForkPair], budget: f32, tol: f32) -> (usize, f64) {
    let mut non_tied = 0usize;
    let mut correct = 0usize;
    for p in pairs {
        if (p.budget - budget).abs() > 0.5 || p.delta_y.abs() <= tol {
            continue;
        }
        non_tied += 1;
        let dg = p.move_a.imm_score - p.move_b.imm_score;
        if (dg > 0.0 && p.delta_y > 0.0) || (dg < 0.0 && p.delta_y < 0.0) {
            correct += 1;
        }
    }
    let acc = if non_tied > 0 {
        correct as f64 / non_tied as f64
    } else {
        0.0
    };
    (non_tied, acc)
}

fn print_fork_examples(label: &str, snaps: &[SnapshotRollout], tol: f64) {
    let mut examples = Vec::new();
    for snap in snaps {
        if snap.forks.len() < 2 || snap.horizons.len() < 4 {
            continue;
        }
        let g = &snap.forks[snap.greedy_fork_idx];
        let last = snap.horizons.len() - 1;
        let g0 = g.costs_by_horizon[0];
        let g_last = g.costs_by_horizon[last];
        for (fi, f) in snap.forks.iter().enumerate() {
            if fi == snap.greedy_fork_idx {
                continue;
            }
            let f0 = f.costs_by_horizon[0];
            let f_last = f.costs_by_horizon[last];
            if f_last < g_last - tol {
                let strict = f0 > g0 + tol;
                let adv_pct = 100.0 * (g_last - f_last) / snap.base_cost.max(1e-9);
                examples.push((
                    adv_pct,
                    strict,
                    snap.shader_name.as_str(),
                    snap.snapshot_step,
                    snap.base_cost,
                    g0,
                    f0,
                    g_last,
                    f_last,
                ));
            }
        }
    }
    examples.sort_by(|a, b| b.0.total_cmp(&a.0));
    if examples.is_empty() {
        println!("  [{label}] No non-greedy fork beat greedy at B=48.");
        return;
    }
    println!(
        "  [{label}] Top non-greedy fork wins at B=48 (showing up to 5 of {}):",
        examples.len()
    );
    for (adv, strict, name, step, base, g0, f0, g48, f48) in examples.into_iter().take(5) {
        let kind = if strict {
            "STRICT-FLIP"
        } else {
            "TIE@0->WIN@48"
        };
        println!(
            "    {:<22} step={:<2} [{:<13}] base={:>6.2} | B=0: G={:>6.2} F={:>6.2} | B=48: G={:>6.2} F={:>6.2} (adv=+{:.2}%)",
            name, step, kind, base, g0, f0, g48, f48, adv
        );
    }
}

fn geomean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    let sum_ln: f64 = vals.iter().map(|v| v.max(1e-12).ln()).sum();
    (sum_ln / vals.len() as f64).exp()
}

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let hardware = match args.as_slice() {
        [] => None,
        [flag, trial] if flag == "--hardware" => Some(
            trial
                .parse::<u32>()
                .expect("expected an unsigned trial number"),
        ),
        _ => panic!("usage: exp18_action_value_rollouts [--hardware TRIAL]"),
    };
    let mut session = BenchSession::new();
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let vocab = OpVocab::build();
    let cache = KernelSummaryCache::new();

    println!("=== Backprop PGO v2 — Experiment 18: Budget-Conditioned Action-Value Q(E, r, B) ===");
    if let Some(trial) = hardware {
        println!(
            "[Trial {trial}] Native fork labels on the production lattice. Independent nine-round windows."
        );
    } else {
        println!(
            "[Control] Circuit costs supervise forks. Only the initial V fit and final choices are timed."
        );
    }
    // -------------------------------------------------------------------------
    // Step 1: Train budget-free physical cost model V(P) on disjoint train set
    // -------------------------------------------------------------------------
    let train_progs = build_training_programs();

    let (v_eval, n_v_pairs, v_train_s) =
        train_disjoint_value_model(&mut session, 2026_0018, &train_progs, &vocab, shape);
    println!(
        "[Step 1] Budget-free V(P) trained on {} disjoint programs -> {} pairs in {:.2}s.",
        train_progs.len(),
        n_v_pairs,
        v_train_s
    );
    let ce = CircuitMatrixCircuitEval {
        eval: &v_eval,
        vocab: &vocab,
        cache: &cache,
    };

    // -------------------------------------------------------------------------
    if let Some(trial) = hardware {
        fork_bench::run(trial, &mut session, &ce, &train_progs, shape);
        return;
    }
    let held_shaders = build_held_out_shaders();

    // Step 2: Collect forked rollouts on Train (for fitting) & Held-Out (census)
    // -------------------------------------------------------------------------
    let t_roll = Instant::now();
    let train_roll_cfg = RolloutConfig {
        snapshot_steps: vec![0, 4, 12, 24, 36],
        forks_per_snapshot: 8,
        horizons: DEFAULT_ROLLOUT_HORIZONS.to_vec(),
        rollout_step_size: COMMIT_PER_ROUND,
        seed: 20_261_800,
    };
    let mut train_snaps = Vec::new();
    for (idx, (name, a, r)) in train_progs.iter().enumerate() {
        let mut cfg = train_roll_cfg.clone();
        cfg.seed = cfg.seed.wrapping_add(idx as u64 * 97);
        let spec = ProgramSpec {
            arena: a,
            root: *r,
            shape,
        };
        let snaps = collect_forked_rollouts(name, spec, &ce, &cfg)
            .unwrap_or_else(|e| panic!("failed rollout on {name}: {e:?}"));
        train_snaps.extend(snaps);
    }

    let held_roll_cfg = RolloutConfig {
        snapshot_steps: vec![0, 8, 20],
        forks_per_snapshot: 6,
        horizons: DEFAULT_ROLLOUT_HORIZONS.to_vec(),
        rollout_step_size: COMMIT_PER_ROUND,
        seed: 90_261_800,
    };
    let mut held_snaps = Vec::new();
    for (idx, (name, a, r)) in held_shaders.iter().enumerate() {
        let mut cfg = held_roll_cfg.clone();
        cfg.seed = cfg.seed.wrapping_add(idx as u64 * 131);
        let spec = ProgramSpec {
            arena: a,
            root: *r,
            shape,
        };
        let snaps = collect_forked_rollouts(name, spec, &ce, &cfg)
            .unwrap_or_else(|e| panic!("failed rollout on {name}: {e:?}"));
        held_snaps.extend(snaps);
    }

    let train_pairs = build_matched_pairs(&train_snaps);
    let held_pairs = build_matched_pairs(&held_snaps);
    println!(
        "[Step 2] Forked rollouts collected in {:.2}s: train={} snaps ({} pairs), held-out={} snaps ({} pairs).\n",
        t_roll.elapsed().as_secs_f64(),
        train_snaps.len(),
        train_pairs.len(),
        held_snaps.len(),
        held_pairs.len()
    );
    io::stdout().flush().expect("flushing benchmark output");

    // -------------------------------------------------------------------------
    // TABLE 1: Honest Fork Census (Does Rewrite B exist in PixelFlow's e-graph?)
    // -------------------------------------------------------------------------
    let census_tol = 1e-5;
    let train_census = compute_fork_census(&train_snaps, census_tol);
    let held_census = compute_fork_census(&held_snaps, census_tol);

    println!("{}", "=".repeat(104));
    println!("TABLE 1 — HONEST FORK CENSUS (Does Non-Greedy 'Rewrite B' Beat Greedy at Larger B?)");
    println!("{}", "=".repeat(104));
    println!(
        "{:<16} {:>7} {:>8} {:>18} {:>22} {:>16}",
        "Split", "Horizon", "Snaps", "Any NonGreedy Win", "Strict Flip (Worse@0)", "Mean Win Adv%"
    );
    for (label, census) in [
        ("Train (15)", &train_census),
        ("Held-Out (12)", &held_census),
    ] {
        for &(b, any_w, strict_w, mean_adv) in &census.by_horizon {
            let n = census.total_snapshots.max(1) as f64;
            println!(
                "{:<16} {:>7} {:>8} {:>7}/{:<4} ({:>5.1}%) {:>8}/{:<4} ({:>5.1}%) {:>15.2}%",
                label,
                b,
                census.total_snapshots,
                any_w,
                census.total_snapshots,
                100.0 * any_w as f64 / n,
                strict_w,
                census.total_snapshots,
                100.0 * strict_w as f64 / n,
                100.0 * mean_adv
            );
        }
    }
    print_fork_examples("Train", &train_snaps, census_tol);
    print_fork_examples("Held-Out", &held_snaps, census_tol);
    println!();

    // -------------------------------------------------------------------------
    // Step 3: Iterated Forked-Rollout Self-Play (DAgger / Fitted Q-Iteration)
    // -------------------------------------------------------------------------
    // Round 1: fit Q_1 on base rollouts; Round 2: collect on-policy Q_1 forked
    // rollouts on the SAME training programs so Q_2 learns the self-consistent
    // equilibrium (preventing 1-step off-policy starvation of greedy moves).
    let t_fit = Instant::now();
    let fit_cfg = ActionValueFitConfig {
        epochs: 300,
        lr: 0.015,
        weight_decay: 1e-4,
        batch_size: 32,
        seed: 20_261_809,
        loss: PairLossConfig::default(),
    };
    let mut q_round1 = ActionValueModel::new(202_618);
    let fit1 = q_round1.fit(&train_pairs, fit_cfg);

    let mut selfplay_snaps = Vec::new();
    for (idx, (name, a, r)) in train_progs.iter().enumerate() {
        let mut cfg = train_roll_cfg.clone();
        cfg.seed = cfg.seed.wrapping_add(10_000 + idx as u64 * 97);
        let spec = ProgramSpec {
            arena: a,
            root: *r,
            shape,
        };
        let snaps = collect_forked_rollouts_with_policy(
            name,
            spec,
            &ce,
            BudgetedPolicy::ActionValue(&q_round1),
            &cfg,
        )
        .unwrap_or_else(|e| panic!("failed self-play rollout on {name}: {e:?}"));
        selfplay_snaps.extend(snaps);
    }
    let selfplay_pairs = build_matched_pairs(&selfplay_snaps);
    let mut all_train_pairs = Vec::with_capacity(train_pairs.len() + selfplay_pairs.len());
    all_train_pairs.extend_from_slice(&train_pairs);
    all_train_pairs.extend_from_slice(&selfplay_pairs);

    let mut q_model = ActionValueModel::new(202_619);
    let fit_summary = q_model.fit(
        &all_train_pairs,
        ActionValueFitConfig {
            seed: 20_261_819,
            ..fit_cfg
        },
    );
    println!(
        "[Step 3] Self-play training (2 iters) in {:.2}s: iter1({} pairs) loss {:.6}->{:.6}; iter2(+{} on-policy pairs = {}) loss {:.6}->{:.6}, imm_scale={:.4}.\n",
        t_fit.elapsed().as_secs_f64(),
        fit1.train_pairs,
        fit1.initial_loss,
        fit1.final_loss,
        selfplay_pairs.len(),
        fit_summary.train_pairs,
        fit_summary.initial_loss,
        fit_summary.final_loss,
        q_model.imm_scale()
    );

    // -------------------------------------------------------------------------
    // TABLE 2: Pairwise Ranking & Advantage Calibration (Train vs Held-Out)
    // -------------------------------------------------------------------------
    println!("{}", "=".repeat(104));
    println!("TABLE 2 — MATCHED-PAIR RANKING ACCURACY & ADVANTAGE CALIBRATION (Q_φ vs Greedy)");
    println!("{}", "=".repeat(104));
    println!(
        "{:<12} {:>7} {:>8} {:>9} {:>12} {:>12} {:>12}",
        "Split", "Horizon", "Pairs", "Non-Tied", "Greedy Acc%", "Q_φ Acc%", "Q_φ MAE%"
    );
    let pair_tol = 1e-4f32;
    for (label, pairs) in [("Train", &train_pairs), ("Held-Out", &held_pairs)] {
        for &b in &DEFAULT_ROLLOUT_HORIZONS {
            let (total, non_tied, q_acc, mae) =
                evaluate_pairs_at_horizon(&q_model, pairs, b as f32, pair_tol);
            let (_, g_acc) = greedy_pair_accuracy(pairs, b as f32, pair_tol);
            println!(
                "{:<12} {:>7} {:>8} {:>9} {:>11.1}% {:>11.1}% {:>11.3}%",
                label,
                b,
                total,
                non_tied,
                100.0 * g_acc,
                100.0 * q_acc,
                100.0 * mae
            );
        }
    }
    println!();
    io::stdout().flush().expect("flushing benchmark output");

    // -------------------------------------------------------------------------
    // Step 4: Held-Out Fixed-Budget Evaluation + Live Apple Silicon JIT Bench
    // -------------------------------------------------------------------------
    #[derive(Clone, Debug)]
    struct PolicyShaderRow {
        shader: &'static str,
        budget: usize,
        source_cost: f64,
        source_ns: f64,
        greedy_cost: f64,
        greedy_ns: f64,
        fixed_cost: f64,
        fixed_ns: f64,
        q_cost: f64,
        q_ns: f64,
        greedy_commits: usize,
        fixed_commits: usize,
        q_commits: usize,
        q_stop: BudgetStopReason,
        q_decision_rounds: usize,
        q_top1_flips: usize,
        q_non_greedy_moves: usize,
        max_rel_err: f32,
        nonfinite: usize,
    }

    let mut all_rows: Vec<PolicyShaderRow> = Vec::new();
    let t_eval = Instant::now();

    for &budget in &EVAL_BUDGETS {
        for (sidx, (name, orig_a, orig_r)) in held_shaders.iter().enumerate() {
            let cfg = BudgetedRunConfig {
                total_budget: budget,
                commit_per_round: COMMIT_PER_ROUND,
                ..BudgetedRunConfig::with_budget(budget)
            };

            let spec = ProgramSpec {
                arena: orig_a,
                root: *orig_r,
                shape,
            };
            let mut r_greedy = run_budgeted_optimizer(spec, &ce, BudgetedPolicy::Greedy, cfg, None)
                .expect("greedy budgeted run failed");
            let mut r_fixed =
                run_budgeted_optimizer(spec, &ce, BudgetedPolicy::Fixed75_25, cfg, None)
                    .expect("fixed 75/25 budgeted run failed");
            let mut r_q =
                run_budgeted_optimizer(spec, &ce, BudgetedPolicy::ActionValue(&q_model), cfg, None)
                    .expect("action-value budgeted run failed");

            let (ga, gr) = r_greedy.try_materialize_once().unwrap();
            let (fa, fr) = r_fixed.try_materialize_once().unwrap();
            let (qa, qr) = r_q.try_materialize_once().unwrap();

            let variants = [(orig_a.clone(), *orig_r), (ga, gr), (fa, fr), (qa, qr)];
            let seed = 0x51A7_0000u64 ^ ((budget as u64) << 16) ^ (sidx as u64);
            let run = session
                .interleave_lattice(
                    variants.iter().map(|(a, r)| (a, *r)),
                    shape,
                    seed,
                    INTERLEAVED_ROUNDS,
                )
                .unwrap_or_else(|e| panic!("benchmark failed for {name}: {e}"));
            let medians = run
                .timings
                .iter()
                .map(|t| t.summarize(..).0)
                .collect::<Vec<_>>();
            let max_rel = run
                .timings
                .iter()
                .map(|t| t.num.max_rel)
                .fold(0.0f32, f32::max);
            let nf = run.timings.iter().map(|t| t.num.nonfinite_mismatches).sum();

            all_rows.push(PolicyShaderRow {
                shader: name,
                budget,
                source_cost: r_greedy.initial_cost,
                source_ns: medians[0],
                greedy_cost: r_greedy.final_cost,
                greedy_ns: medians[1],
                fixed_cost: r_fixed.final_cost,
                fixed_ns: medians[2],
                q_cost: r_q.final_cost,
                q_ns: medians[3],
                greedy_commits: r_greedy.total_commits,
                fixed_commits: r_fixed.total_commits,
                q_commits: r_q.total_commits,
                q_stop: r_q.stop_reason,
                q_decision_rounds: r_q.decision_rounds,
                q_top1_flips: r_q.top1_flips_from_greedy,
                q_non_greedy_moves: r_q.selected_non_greedy_moves,
                max_rel_err: max_rel,
                nonfinite: nf,
            });
        }
    }

    let total_nonfinite: usize = all_rows.iter().map(|r| r.nonfinite).sum();
    let worst_rel_err: f32 = all_rows
        .iter()
        .map(|r| r.max_rel_err)
        .fold(0.0f32, f32::max);
    println!(
        "[Step 4] Held-out fixed-budget JIT evaluation finished in {:.2}s (nonfinite={}, max_rel_err={:.2e}).\n",
        t_eval.elapsed().as_secs_f64(),
        total_nonfinite,
        worst_rel_err
    );

    // A single common test set across arms and budgets. Publish every
    // exclusion so a fast, numerically discrepant arm cannot claim a win.
    let mut excluded = std::collections::BTreeSet::new();
    assert_eq!(all_rows.len(), held_shaders.len() * EVAL_BUDGETS.len());
    for row in &all_rows {
        if !lattice_training::passes_screen(row.max_rel_err, row.nonfinite) {
            eprintln!(
                "[Screen] excluding {} across budgets: B={} max_rel={} nonfinite_mismatches={}",
                row.shader, row.budget, row.max_rel_err, row.nonfinite
            );
            excluded.insert(row.shader);
        }
    }
    all_rows.retain(|r| !excluded.contains(r.shader));
    let eligible = held_shaders.len() - excluded.len();
    assert!(
        eligible > 0,
        "no shaders passed the common numerical screen"
    );
    println!(
        "[Screen] {eligible}/{} shaders passed across all arms and budgets. Passing samples cannot prove equivalence.",
        held_shaders.len()
    );

    // -------------------------------------------------------------------------
    // TABLE 3: Held-Out Fixed-Budget Summary across B in {4, 16, 48}
    // -------------------------------------------------------------------------
    println!("{}", "=".repeat(124));
    println!(
        "TABLE 3 — HELD-OUT FIXED-BUDGET EVALUATION ({eligible} Eligible Shaders, Interleaved 64x64 Native JIT)"
    );
    println!("{}", "=".repeat(124));
    println!(
        "{:<7} {:<16} {:>9} {:>9} {:>10} {:>11} {:>11} {:>13} {:>13} {:>8}",
        "Budget",
        "Policy",
        "Mean V(P)",
        "ΔV vs Src",
        "Geo ns/px",
        "vs Src (x)",
        "vs Grdy (x)",
        "V W/T/L Grdy",
        "ns W/T/L Grdy",
        "Commits"
    );

    for &budget in &EVAL_BUDGETS {
        let rows: Vec<&PolicyShaderRow> = all_rows.iter().filter(|r| r.budget == budget).collect();
        assert_eq!(rows.len(), eligible);
        let n = rows.len() as f64;
        let src_v: f64 = rows.iter().map(|r| r.source_cost).sum::<f64>() / n;
        let src_ns_geo = geomean(&rows.iter().map(|r| r.source_ns).collect::<Vec<_>>());
        let greedy_ns_geo = geomean(&rows.iter().map(|r| r.greedy_ns).collect::<Vec<_>>());

        type RowGetter = fn(&PolicyShaderRow) -> (f64, f64, usize);
        let policies: [(&str, RowGetter); 3] = [
            ("Greedy(dot/m)", |r| {
                (r.greedy_cost, r.greedy_ns, r.greedy_commits)
            }),
            ("Fixed 75/25", |r| {
                (r.fixed_cost, r.fixed_ns, r.fixed_commits)
            }),
            ("ActionValue Q", |r| (r.q_cost, r.q_ns, r.q_commits)),
        ];

        for (pname, get) in &policies {
            let mut sum_v = 0.0;
            let mut ns_list = Vec::with_capacity(rows.len());
            let mut sum_c = 0usize;
            let (mut vw, mut vt, mut vl) = (0usize, 0usize, 0usize);
            let (mut nw, mut nt, mut nl) = (0usize, 0usize, 0usize);

            for r in &rows {
                let (v, ns, c) = get(r);
                sum_v += v;
                ns_list.push(ns);
                sum_c += c;

                let v_tol = 1e-4 * r.source_cost.max(1.0);
                if v < r.greedy_cost - v_tol {
                    vw += 1;
                } else if v > r.greedy_cost + v_tol {
                    vl += 1;
                } else {
                    vt += 1;
                }

                // 1% relative noise band for live JIT W/T/L accounting.
                let ns_tol = 0.01 * r.greedy_ns;
                if ns < r.greedy_ns - ns_tol {
                    nw += 1;
                } else if ns > r.greedy_ns + ns_tol {
                    nl += 1;
                } else {
                    nt += 1;
                }
            }
            let mean_v = sum_v / n;
            let dv_pct = 100.0 * (mean_v - src_v) / src_v.max(1e-9);
            let ns_geo = geomean(&ns_list);
            let sp_src = src_ns_geo / ns_geo;
            let sp_grdy = greedy_ns_geo / ns_geo;
            println!(
                "{:<7} {:<16} {:>9.2} {:>+8.2}% {:>10.3} {:>10.3}x {:>10.3}x {:>4}/{:<3}/{:<4} {:>4}/{:<3}/{:<4} {:>8.1}",
                budget,
                pname,
                mean_v,
                dv_pct,
                ns_geo,
                sp_src,
                sp_grdy,
                vw,
                vt,
                vl,
                nw,
                nt,
                nl,
                sum_c as f64 / n
            );
        }
        println!("{}", "-".repeat(124));
    }
    println!();

    // -------------------------------------------------------------------------
    // TABLE 4: Per-Shader Breakdown at B = 48
    // -------------------------------------------------------------------------
    println!("{}", "=".repeat(134));
    println!("TABLE 4 — PER-SHADER HELD-OUT BREAKDOWN AT HARD BUDGET B = 48");
    println!("{}", "=".repeat(134));
    println!(
        "{:<22} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>11} {:>7}",
        "Shader",
        "Src ns",
        "Grdy V",
        "Grdy ns",
        "75/25 V",
        "75/25ns",
        "Q V",
        "Q ns",
        "Q/G ΔV%",
        "Q/G Δns%",
        "Top1Flips",
        "Stop"
    );
    for r in all_rows.iter().filter(|r| r.budget == 48) {
        let dv_pct = 100.0 * (r.q_cost - r.greedy_cost) / r.greedy_cost.max(1e-9);
        let dns_pct = 100.0 * (r.q_ns - r.greedy_ns) / r.greedy_ns.max(1e-9);
        let stop_str = match r.q_stop {
            BudgetStopReason::BudgetExhausted => "BUDGET",
            BudgetStopReason::Quiescence => "QUIESC",
        };
        println!(
            "{:<22} {:>7.3} {:>8.2} {:>8.3} {:>8.2} {:>8.3} {:>8.2} {:>8.3} {:>+7.2}% {:>+7.2}% {:>4}/{:<4}   {:>6}",
            r.shader,
            r.source_ns,
            r.greedy_cost,
            r.greedy_ns,
            r.fixed_cost,
            r.fixed_ns,
            r.q_cost,
            r.q_ns,
            dv_pct,
            dns_pct,
            r.q_top1_flips,
            r.q_decision_rounds,
            stop_str
        );
    }
    println!();

    // -------------------------------------------------------------------------
    // TABLE 5: Preference-Flip Analysis across B in {4, 16, 48}
    // -------------------------------------------------------------------------
    println!("{}", "=".repeat(118));
    println!(
        "TABLE 5 — PREFERENCE-FLIP ANALYSIS (How Often Q Flips Away From Greedy & Flip Win Rate)"
    );
    println!("{}", "=".repeat(118));
    println!(
        "{:<8} {:>16} {:>14} {:>14} {:>14} {:>14} {:>12} {:>12}",
        "Budget",
        "Top1 Flips/Rnds",
        "NonGrdy Moves",
        "Flipped Shdrs",
        "Flip V W/T/L",
        "Flip ns W/T/L",
        "Flip ΔV%",
        "Flip Δns%"
    );
    for &budget in &EVAL_BUDGETS {
        let rows: Vec<&PolicyShaderRow> = all_rows.iter().filter(|r| r.budget == budget).collect();
        let flips: usize = rows.iter().map(|r| r.q_top1_flips).sum();
        let rounds: usize = rows.iter().map(|r| r.q_decision_rounds).sum();
        let non_greedy_moves: usize = rows.iter().map(|r| r.q_non_greedy_moves).sum();

        let flipped: Vec<&PolicyShaderRow> = rows
            .into_iter()
            .filter(|r| r.q_top1_flips > 0 || r.q_non_greedy_moves > 0)
            .collect();

        let (mut vw, mut vt, mut vl) = (0usize, 0usize, 0usize);
        let (mut nw, mut nt, mut nl) = (0usize, 0usize, 0usize);
        let mut dv_sum = 0.0f64;
        let mut dns_sum = 0.0f64;
        for r in &flipped {
            let v_tol = 1e-4 * r.source_cost.max(1.0);
            if r.q_cost < r.greedy_cost - v_tol {
                vw += 1;
            } else if r.q_cost > r.greedy_cost + v_tol {
                vl += 1;
            } else {
                vt += 1;
            }
            let ns_tol = 0.01 * r.greedy_ns;
            if r.q_ns < r.greedy_ns - ns_tol {
                nw += 1;
            } else if r.q_ns > r.greedy_ns + ns_tol {
                nl += 1;
            } else {
                nt += 1;
            }
            dv_sum += 100.0 * (r.q_cost - r.greedy_cost) / r.greedy_cost.max(1e-9);
            dns_sum += 100.0 * (r.q_ns - r.greedy_ns) / r.greedy_ns.max(1e-9);
        }
        let fn_cnt = flipped.len().max(1) as f64;
        println!(
            "{:<8} {:>5}/{:<4} ({:>4.1}%) {:>14} {:>14} {:>4}/{:<3}/{:<4} {:>4}/{:<3}/{:<4} {:>+11.2}% {:>+11.2}%",
            budget,
            flips,
            rounds,
            100.0 * flips as f64 / rounds.max(1) as f64,
            non_greedy_moves,
            flipped.len(),
            vw,
            vt,
            vl,
            nw,
            nt,
            nl,
            if flipped.is_empty() {
                0.0
            } else {
                dv_sum / fn_cnt
            },
            if flipped.is_empty() {
                0.0
            } else {
                dns_sum / fn_cnt
            },
        );
    }
}

#[test]
fn disjoint_corpus_uses_the_runtime_lattice_extraction() {
    use pixelflow_pipeline::global_refinement::ProductionBaseline;
    use std::collections::HashMap;

    let train = build_training_programs();
    let held = build_held_out_shaders();
    assert_eq!(train.len(), 15);
    assert_eq!(held.len(), 12);
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    assert_eq!(shape.extent(), [64, 64]);
    let mut seen = HashMap::new();
    for (name, arena, root) in train
        .iter()
        .map(|(name, a, r)| (name.as_str(), a, r))
        .chain(held.iter().map(|(name, a, r)| (*name, a, r)))
    {
        let source = arena.term(*root);
        if let Some(other) = seen.insert(source.canonical().key, name) {
            panic!("duplicate corpus expression in {name} and {other}");
        }
        let baseline = ProductionBaseline::measure(source, shape)
            .unwrap_or_else(|e| panic!("baseline refused {name}: {e:?}"));
        let runtime = pixelflow_search::runtime::optimize_runtime_with_search(
            source,
            shape,
            pixelflow_codegen::platform_search_model(),
        )
        .unwrap_or_else(|e| panic!("runtime refused {name}: {e:?}"));
        let selected = baseline.arena.term(baseline.root).canonical();
        assert!(
            selected == runtime.0.term(runtime.1).canonical(),
            "timed selection differs from runtime on {name}"
        );
    }
}
