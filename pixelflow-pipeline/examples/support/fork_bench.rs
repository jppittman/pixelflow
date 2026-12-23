//! Optional Exp 18 control. Give the proxy and hardware exactly the same
//! production extractions. Keep the second timing window out of fitting.
//! All outputs stay in the experiment, including numeric exclusions.

use super::{
    INTERLEAVED_ROUNDS, build_held_out_shaders, greedy_pair_accuracy,
    lattice_training::passes_screen,
};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::{
    action_value::{
        ActionValueFitConfig, ActionValueModel, BudgetStopReason, BudgetedPolicy,
        BudgetedRunConfig, BudgetedSearch, DEFAULT_ROLLOUT_HORIZONS, ForkPair, ProgramSpec,
        RolloutConfig, Siblings, evaluate_pairs_at_horizon,
    },
    circuit_eval::CircuitMatrixCircuitEval,
    factor_pgo::{CircuitMatrices, FactorDag, Rng},
    global_refinement::ProductionBaseline,
    jit_bench::{
        BenchSession,
        lattice::{LatticeRun, LatticeTiming},
    },
};
use serde_json::json;

type Term = (ExprArena, ExprId);

// Local indices are identities only within one interleaved comparison.
fn eligible(t: &LatticeTiming) -> bool {
    passes_screen(t.num.max_rel, t.num.nonfinite_mismatches)
}
fn record(group: &LatticeRun) -> serde_json::Value {
    let times = group
        .timings
        .iter()
        .map(|t| {
            let ns = t.samples.iter().map(|x| x.get()).collect::<Vec<_>>();
            json!({"code":t.identical_to,"session_ns":ns,"eligible":eligible(t),
            "rel":t.num.max_rel,"nf":t.num.nonfinite_mismatches,
            "changed":t.num.changed_outputs,"spills":t.spill_count,"bytes":t.bytes})
        })
        .collect::<Vec<_>>();
    json!({"extent":group.shape.extent(),"reps":group.reps,
        "local_sentinel_ns":group.sentinel.local_sentinel_ns,"calibration_ns":group.sentinel.calibration_ns,
        "source_nonfinite":group.source_nonfinite,"samples":times})
}
fn log(row: serde_json::Value) {
    println!("PF\t{row}");
}

#[derive(Default)]
struct Labels {
    proxy: Vec<ForkPair>,
    hardware: Vec<ForkPair>,
    holdout: Vec<ForkPair>,
    groups: Vec<(String, std::ops::Range<usize>)>,
    rejected: usize,
    identical: usize,
}

fn append_unique(
    terms: &mut Vec<Term>,
    keys: &mut Vec<pixelflow_ir::key::Canonical>,
    term: Term,
) -> usize {
    // Include uniforms as well as expression structure in this identity.
    let key = term.0.term(term.1).canonical();
    if let Some(i) = keys.iter().position(|v| v == &key) {
        return i;
    }
    keys.push(key);
    terms.push(term);
    terms.len() - 1
}

#[derive(Clone, Copy)]
enum Phase {
    Fixed,
    Proxy,
    Hardware,
    Test,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Proxy => "proxy",
            Self::Hardware => "hardware",
            Self::Test => "test",
        }
    }

    fn config(self, idx: usize) -> RolloutConfig {
        let offset = match self {
            Self::Fixed => 0,
            Self::Proxy | Self::Hardware => 10_000,
            Self::Test => {
                return RolloutConfig {
                    rollout_step_size: 1,
                    seed: 90_261_800 + idx as u64 * 131,
                    ..Default::default()
                };
            }
        };
        RolloutConfig {
            snapshot_steps: vec![0, 4, 12, 24, 36],
            forks_per_snapshot: 8,
            rollout_step_size: 1,
            seed: 20_261_800 + offset + idx as u64 * 97,
            ..Default::default()
        }
    }
}

struct Experiment<'a> {
    clock: &'a mut BenchSession,
    ce: &'a CircuitMatrixCircuitEval<'a>,
    shape: LatticeShape,
    trial: u32,
}
impl Experiment<'_> {
    fn measure(&mut self, terms: &[Term], seed: u64) -> LatticeRun {
        let run = self
            .clock
            .interleave_lattice(
                terms.iter().map(|(a, r)| (a, *r)),
                self.shape,
                seed + (u64::from(self.trial) << 32),
                2 * INTERLEAVED_ROUNDS,
            )
            .expect("interleaved hardware benchmark");
        assert_eq!(run.timings.len(), terms.len());
        run
    }

    fn collect(
        &mut self,
        programs: &[(&str, ProgramSpec<'_>)],
        stage: Phase,
        policy: BudgetedPolicy<'_>,
    ) -> Labels {
        let mut labels = Labels::default();
        for (idx, &(name, program)) in programs.iter().enumerate() {
            let cfg = stage.config(idx);
            let phase = stage.name();
            let start = labels.holdout.len();
            let search = BudgetedSearch {
                program,
                evaluator: self.ce,
                policy,
            };
            let shots = search
                .rollouts(name, &cfg, Siblings::Available, |p| p.production())
                .unwrap_or_else(|e| panic!("rollouts for {name} in {phase}: {e:?}"));
            if shots.is_empty() {
                eprintln!("[Fork] {phase}/{name} has no comparable siblings");
            }
            for shot in shots {
                let snap = shot.snapshot;
                let mut terms = vec![(program.arena.clone(), program.root)];
                let mut keys = vec![program.arena.term(program.root).canonical()];
                let base = append_unique(&mut terms, &mut keys, shot.base);
                let ids = shot
                    .samples
                    .into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|t| append_unique(&mut terms, &mut keys, t))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                // Read out the existing V on the settled expressions, before timing them.
                let proxy = terms
                    .iter()
                    .map(|(a, r)| {
                        let matrices = CircuitMatrices::from_dag(&FactorDag::from_arena(a, *r));
                        let v = self.ce.eval.forward(&matrices, self.ce.vocab).total_cost;
                        assert!(v.is_finite() && v > 0., "invalid proxy for {name}");
                        f64::from(v)
                    })
                    .collect::<Vec<_>>();
                let run = self.measure(&terms, cfg.seed + 2 * snap.snapshot_step as u64 + 1);
                let samples = &run.timings;
                let first = samples
                    .iter()
                    .map(|t| t.summarize(..INTERLEAVED_ROUNDS).0)
                    .collect::<Vec<_>>();
                let second = samples
                    .iter()
                    .map(|t| t.summarize(INTERLEAVED_ROUNDS..).0)
                    .collect::<Vec<_>>();
                let mut excluded = 0;
                for c in snap.comparisons() {
                    let a = ids[c.left][c.horizon];
                    let b = ids[c.right][c.horizon];
                    if ![a, b, base].iter().all(|&i| eligible(&samples[i])) {
                        excluded += 1;
                        continue;
                    }
                    let same = samples[a].identical_to == samples[b].identical_to;
                    labels.identical += usize::from(same);
                    let label = |costs: &[f64]| {
                        c.label(costs[a], costs[if same { a } else { b }], costs[base])
                    };
                    // The proxy must not learn which distinct terms emit the same bytes.
                    labels.proxy.push(c.label(proxy[a], proxy[b], proxy[base]));
                    labels.hardware.push(label(&first));
                    labels.holdout.push(label(&second));
                }
                labels.rejected += excluded;
                let commits = snap
                    .forks
                    .iter()
                    .map(|f| &f.commits_by_horizon)
                    .collect::<Vec<_>>();
                log(
                    json!({"kind":"fork","trial":self.trial,"name":name,"phase":phase,"step":snap.snapshot_step,
                    "horizons":snap.horizons,"arms":ids,"base":base,"greedy":snap.greedy_fork_idx,"commits":commits,
                    "rejected":excluded,"proxy":proxy,"run":record(&run)}),
                );
            }
            labels
                .groups
                .push((name.to_owned(), start..labels.holdout.len()));
        }
        let phase = stage.name();
        assert_eq!(labels.hardware.len(), labels.proxy.len());
        assert!(!labels.hardware.is_empty(), "{phase} has no usable pairs");
        log(
            json!({"kind":"pairs","phase":phase,"accepted":labels.hardware.len(),"identical":labels.identical,"rejected":labels.rejected}),
        );
        labels
    }
    fn evaluate(
        &mut self,
        programs: &[(&str, ProgramSpec<'_>)],
        policies: &[(&str, BudgetedPolicy<'_>)],
    ) {
        // A row is a single comparison. The complete matrix of decisions is
        // frozen before timing, and a fresh reference is compiled at 64x64.
        let mut names = vec!["source", "production", "replica"];
        names.extend(policies.iter().map(|x| x.0));
        for (idx, &(name, program)) in programs.iter().enumerate() {
            let source = program.arena.term(program.root);
            let full = ProductionBaseline::measure(source, self.shape)
                .unwrap_or_else(|e| panic!("production declined {name}: {e:?}"));
            // Horizons in a label count applications *after* the forced move.
            // Retain total budget 48 as a comparison with earlier studies.
            for budget in DEFAULT_ROLLOUT_HORIZONS
                .into_iter()
                .map(|b| b + 1)
                .chain([48])
            {
                let mut terms = vec![
                    (program.arena.clone(), program.root),
                    (full.arena.clone(), full.root),
                    (full.arena.clone(), full.root),
                ];
                let mut metadata = Vec::new();
                for &(label, policy) in policies {
                    let cfg = BudgetedRunConfig {
                        commit_per_round: 1,
                        ..BudgetedRunConfig::with_budget(budget)
                    };
                    let search = BudgetedSearch {
                        program,
                        evaluator: self.ce,
                        policy,
                    };
                    let (r, (nodes, term)) = search
                        .run(cfg, None, |p| (p.graph_nodes(), p.production()))
                        .unwrap_or_else(|e| panic!("{label} at {budget} for {name}: {e:?}"));
                    assert!(r.total_commits <= budget);
                    assert_eq!(
                        r.total_commits == budget,
                        r.stop_reason == BudgetStopReason::BudgetExhausted
                    );
                    if budget == 1
                        && let Some((arena, root)) = terms.get(3)
                    {
                        assert_eq!(
                            arena.term(*root).canonical(),
                            term.0.term(term.1).canonical(),
                            "last move must be greedy"
                        );
                    }
                    terms.push(term);
                    metadata.push(json!({"policy":label,"commits":r.total_commits,"frontier_quiescent":r.stop_reason==BudgetStopReason::Quiescence,
                        "nodes":nodes,"search_us":r.total_us,"flips":r.top1_flips_from_greedy}));
                }
                let run = self.measure(&terms, 0x51A7_0001 + idx as u64 + 0x1000 * budget as u64);
                assert_eq!(
                    run.timings[1].identical_to, run.timings[2].identical_to,
                    "production replica differs"
                );
                if budget == 1 {
                    assert!(
                        run.timings[3..]
                            .iter()
                            .all(|t| t.identical_to == run.timings[3].identical_to),
                        "different final emissions"
                    );
                }
                for (label, t) in names.iter().zip(&run.timings) {
                    if !eligible(t) {
                        eprintln!(
                            "[Screen] {name} at {budget} failed for {label}: {:?}",
                            t.num
                        );
                    }
                }
                log(
                    json!({"kind":"evaluation","trial":self.trial,"name":name,"budget":budget,
                    "first_horizon":budget - 1,"production_nodes":full.graph.node_count(),"labels":names,"policies":metadata,"run":record(&run)}),
                );
            }
        }
    }
}

fn fit(pairs: &[ForkPair], name: &str, round: u64) -> ActionValueModel {
    let mut model = ActionValueModel::new(202_618 + round);
    let report = model.fit(
        pairs,
        ActionValueFitConfig {
            lr: 0.015,
            seed: 20_261_809 + 10 * round,
            ..Default::default()
        },
    );
    assert!(
        report.initial_loss.is_finite() && report.final_loss.is_finite(),
        "invalid fit for {name}"
    );
    log(
        json!({"kind":"fit","policy":name,"round":round,"pairs":pairs.len(),"loss0":report.initial_loss,"loss1":report.final_loss,"immediate_scale":model.imm_scale()}),
    );
    model
}

/// Permute only the labels. Every budget retains the same margin distribution,
/// observations, feature vectors, initialization and optimizer settings.
fn shuffle(pairs: &mut [ForkPair], trial: u32) {
    assert!(
        pairs.iter().all(|p| DEFAULT_ROLLOUT_HORIZONS
            .iter()
            .any(|b| p.budget == *b as f32)),
        "unknown shuffle stratum"
    );
    let mut rng = Rng::new(350_001 + 89 * u64::from(trial));
    for b in DEFAULT_ROLLOUT_HORIZONS {
        let indices = pairs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.budget == b as f32).then_some(i))
            .collect::<Vec<_>>();
        assert!(indices.len() >= 2, "no shuffle control at {b}");
        for i in (1..indices.len()).rev() {
            let j = rng.next_u64() as usize % (i + 1);
            let left = indices[i];
            let right = indices[j];
            let y = pairs[left].delta_y;
            pairs[left].delta_y = pairs[right].delta_y;
            pairs[right].delta_y = y;
        }
    }
}

pub(super) fn run(
    trial: u32,
    clock: &mut BenchSession,
    ce: &CircuitMatrixCircuitEval<'_>,
    train: &[(String, ExprArena, ExprId)],
    shape: LatticeShape,
) {
    let programs = train
        .iter()
        .map(|(name, arena, r)| {
            (
                name.as_str(),
                ProgramSpec {
                    arena,
                    root: *r,
                    shape,
                },
            )
        })
        .collect::<Vec<_>>();
    let mut experiment = Experiment {
        trial,
        clock,
        ce,
        shape,
    };
    use BudgetedPolicy::{ActionValue, Greedy};
    // Every policy sees the same fixed snapshot trajectory. Use greedy
    // continuations for the opening collection and the held-out census.
    let mut fixed = experiment.collect(&programs, Phase::Fixed, Greedy);
    let p1 = fit(&fixed.proxy, "proxy", 0);
    let h1 = fit(&fixed.hardware, "hardware", 0);
    let proxy = experiment.collect(&programs, Phase::Proxy, ActionValue(&p1));
    let hardware = experiment.collect(&programs, Phase::Hardware, ActionValue(&h1));
    // Two second-round controls. The on-policy control follows its own Q.
    // The matched one reuses every position visited by the hardware learner
    // in the exact same order, changing only the supervised target.
    let mut matched = fixed.proxy.clone();
    matched.extend(hardware.proxy);
    fixed.proxy.extend(proxy.proxy);
    fixed.hardware.extend(hardware.hardware);
    let p2 = fit(&fixed.proxy, "proxy", 1);
    let h2 = fit(&fixed.hardware, "hardware", 1);
    assert_eq!(matched.len(), fixed.hardware.len());
    let matched = fit(&matched, "matched", 1);
    shuffle(&mut fixed.hardware, trial);
    let sham = fit(&fixed.hardware, "shuffled", 1);

    // Freeze every policy before binding any evaluation input.
    let held = build_held_out_shaders();
    let test = held
        .iter()
        .map(|(name, arena, r)| {
            (
                *name,
                ProgramSpec {
                    arena,
                    root: *r,
                    shape,
                },
            )
        })
        .collect::<Vec<_>>();
    for &(name, p) in &test {
        let key = p.arena.term(p.root).canonical().key;
        assert!(
            programs.iter().all(|(train_name, train)| {
                *train_name != name && train.arena.term(train.root).canonical().key != key
            }),
            "overlapping data for {name}"
        );
    }
    let labels = experiment.collect(&test, Phase::Test, Greedy);
    for b in DEFAULT_ROLLOUT_HORIZONS {
        let report = |name: Option<&str>, pairs: &[ForkPair]| {
            let (n, g) = greedy_pair_accuracy(pairs, b as f32, 0.01);
            if n == 0 {
                assert!(name.is_some(), "no distinguishable pairs at horizon {b}");
                log(json!({"kind":"pair_accuracy","name":name,"budget":b,"n":0}));
                return;
            }
            let accuracy = |q: &ActionValueModel| {
                let (_, count, acc, _) = evaluate_pairs_at_horizon(q, pairs, b as f32, 0.01);
                assert_eq!(n, count);
                if b == 0 {
                    assert_eq!(acc, g, "greedy limit changed");
                }
                acc
            };
            log(
                json!({"kind":"pair_accuracy","name":name,"budget":b,"n":n,"greedy":g,
                "hardware_first":accuracy(&h1),"proxy_first":accuracy(&p1),
                "hardware":accuracy(&h2),"proxy":accuracy(&p2),"matched":accuracy(&matched),
                "shuffled":accuracy(&sham)}),
            );
        };
        report(None, &labels.holdout);
        for (name, range) in &labels.groups {
            let group = &labels.holdout[range.clone()];
            report(Some(name), group);
            // Preserve the matched margins, including ties, so analyses can
            // change the noise threshold without rerunning the experiment.
            let margins = group
                .iter()
                .filter(|p| p.budget == b as f32)
                .map(|p| {
                    let diff = |q: &ActionValueModel| {
                        q.predict_q(&p.move_a, p.budget) - q.predict_q(&p.move_b, p.budget)
                    };
                    let values = [
                        p.delta_y,
                        p.move_a.imm_score - p.move_b.imm_score,
                        diff(&p1),
                        diff(&h1),
                        diff(&p2),
                        diff(&h2),
                        diff(&matched),
                        diff(&sham),
                    ];
                    assert!(
                        values.iter().all(|v| v.is_finite()),
                        "nonfinite margin on {name} at {b}"
                    );
                    values
                })
                .collect::<Vec<_>>();
            log(
                json!({"kind":"margins","name":name,"budget":b,"rows":margins,
                "labels":["measured","greedy","proxy_first","hardware_first","proxy","hardware","matched","shuffled"]}),
            );
        }
    }
    experiment.evaluate(
        &test,
        &[
            ("greedy", Greedy),
            ("proxy_first", ActionValue(&p1)),
            ("hardware_first", ActionValue(&h1)),
            ("proxy", ActionValue(&p2)),
            ("hardware", ActionValue(&h2)),
            ("matched", ActionValue(&matched)),
            ("shuffled", ActionValue(&sham)),
        ],
    );
    log(json!({"kind":"done","trial":trial,"programs":test.len()}));
}

#[test]
fn shuffle_keeps_inputs_and_each_horizons_labels() {
    use pixelflow_pipeline::action_value::{MOVE_FEAT_DIM, MoveFeatures};
    let features = |v| MoveFeatures {
        x: [v; MOVE_FEAT_DIM],
        imm_score: v,
        raw_dot: -v,
        raw_cost: 1.,
        minted_nodes: 1,
    };
    let mut samples = Vec::new();
    for b in DEFAULT_ROLLOUT_HORIZONS {
        for i in 0..19 {
            let v = (b * 100 + i) as f32;
            samples.push(ForkPair {
                move_a: features(v),
                move_b: features(-v),
                budget: b as f32,
                delta_y: v,
            });
        }
    }
    let original = samples.clone();
    shuffle(&mut samples, 3);
    assert!(
        original
            .iter()
            .zip(&samples)
            .any(|(a, b)| a.delta_y != b.delta_y)
    );
    for (a, b) in original.iter().zip(&samples) {
        assert_eq!(a.budget, b.budget);
        assert_eq!(a.move_a.x, b.move_a.x);
        assert_eq!(a.move_b.x, b.move_b.x);
    }
    for h in DEFAULT_ROLLOUT_HORIZONS {
        let labels = |ps: &[ForkPair]| {
            let mut values = ps
                .iter()
                .filter(|p| p.budget == h as f32)
                .map(|p| p.delta_y.to_bits())
                .collect::<Vec<_>>();
            values.sort_unstable();
            values
        };
        assert_eq!(labels(&samples), labels(&original));
    }
}
