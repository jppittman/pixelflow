//! One budgeted expansion driver for the trunk, independent sibling
//! continuations, and final optimization. Only successful applications spend
//! budget. A rejected extraction ends its single refinement pass.

use super::*;
use crate::global_refinement::PassRecord;

/// What can be inspected after a round without mutating the search.
pub struct SearchPoint<'a> {
    /// The selected circuit, including the bindings of the original program.
    pub incumbent: &'a Circuit,
    graph: &'a EGraph,
    root: EClassId,
    shape: LatticeShape,
}

impl SearchPoint<'_> {
    /// Reprice this same graph with the platform's production lattice DP.
    /// No rule applications, learned updates or code generation.
    #[must_use]
    pub fn production(&self) -> (ExprArena, ExprId) {
        let (arena, root) =
            ProductionBaseline::optimizer(self.shape).extract_prefix(self.graph, self.root);
        arena.relink(root, &[], &self.incumbent.uniforms)
    }

    /// All e-nodes in this graph, including alternative expressions.
    #[must_use]
    pub fn graph_nodes(&self) -> usize {
        self.graph.node_count()
    }
}

/// Which actions survive after the first move of a fork.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Siblings {
    /// Continue under the same rules as the actual budgeted search.
    Available,
    /// Experimental control which forbids every other sampled first move.
    Withhold,
}

/// Extra observations from an experiment. The proxy-only collector uses
/// the unit type so that it never copies a graph or lowers a result for
/// observation. Each program can be measured and released independently.
pub struct ObservedRollout<T> {
    pub snapshot: SnapshotRollout,
    pub base: T,
    /// Samples indexed by fork, then by the snapshot's remaining budgets.
    pub samples: Vec<Vec<T>>,
}

/// The two rankings for one set of proposals. Input indices stay stable
/// across skipped or declined proposals. A Q score changes only after a
/// successful application spends a unit of budget.
struct Proposals {
    moves: Vec<ProspectiveCandidate>,
    features: Vec<MoveFeatures>,
    greedy: Vec<usize>,
}

fn key(target: RewriteTarget) -> (RuleIdx, ENodeId) {
    (target.rule_idx, target.tag)
}

impl Proposals {
    fn new(moves: Vec<ProspectiveCandidate>, frontier: &FrontierSnapshot) -> Self {
        let features: Vec<_> = moves
            .iter()
            .map(|c| MoveFeatures::from_candidate(c, frontier))
            .collect();
        let mut greedy: Vec<_> = (0..moves.len()).collect();
        greedy.sort_by(|&a, &b| {
            features[b]
                .imm_score
                .total_cmp(&features[a].imm_score)
                .then_with(|| key(moves[a].target).cmp(&key(moves[b].target)))
        });
        Self {
            moves,
            features,
            greedy,
        }
    }

    fn fixed_order(&self, cap: usize) -> Vec<usize> {
        // This named experimental control uses the same 3:1 integer quota
        // in every role. A one-slot round is the sensitivity control.
        let exploit = cap - cap.div_ceil(4);
        let mut by_sensitivity = self.greedy.clone();
        by_sensitivity.sort_by(|&a, &b| {
            self.features[b].x[3]
                .total_cmp(&self.features[a].x[3])
                .then_with(|| key(self.moves[a].target).cmp(&key(self.moves[b].target)))
        });
        let mut picked = vec![false; self.moves.len()];
        let mut order = Vec::with_capacity(picked.len());
        for &i in self.greedy.iter().take(exploit) {
            order.push(i);
            picked[i] = true;
        }
        for i in by_sensitivity {
            if order.len() >= cap {
                break;
            }
            if !picked[i] {
                picked[i] = true;
                order.push(i);
            }
        }
        order.extend(self.greedy.iter().copied().filter(|&i| !picked[i]));
        order
    }

    /// Propose one move per available slot. Score replacement proposals for
    /// exactly the same slot if a prospective match cannot be applied.
    fn choose(
        &self,
        policy: BudgetedPolicy<'_>,
        remaining: usize,
        limit: usize,
        mut attempt: impl FnMut(usize) -> bool,
    ) -> usize {
        let cap = remaining.min(limit);
        assert!(
            cap > 0,
            "a decision round requires positive capacity and budget"
        );
        match policy {
            BudgetedPolicy::Greedy => self
                .greedy
                .iter()
                .copied()
                .filter(|&i| attempt(i))
                .take(cap)
                .count(),
            BudgetedPolicy::Fixed75_25 => self
                .fixed_order(cap)
                .into_iter()
                .filter(|&i| attempt(i))
                .take(cap)
                .count(),
            BudgetedPolicy::ActionValue(model) => self.choose_by_budget(
                remaining,
                cap,
                |i, after| model.predict_q(&self.features[i], after as f32),
                attempt,
            ),
        }
    }

    fn choose_by_budget(
        &self,
        remaining: usize,
        cap: usize,
        mut score: impl FnMut(usize, usize) -> f32,
        mut attempt: impl FnMut(usize) -> bool,
    ) -> usize {
        let mut choices = self.greedy.clone();
        let mut spent = 0;
        while spent < cap && !choices.is_empty() {
            let after = remaining - spent - 1;
            if after == 0 {
                // The enabling term vanishes. The order of the surviving
                // greedy proposals is still intact, including exact ties.
                spent += usize::from(choices.into_iter().any(attempt));
                break;
            }
            let (index, _, _) = choices
                .iter()
                .enumerate()
                .map(|(index, &i)| {
                    let q = score(i, after);
                    assert!(q.is_finite(), "nonfinite rewrite action value");
                    (index, q, key(self.moves[i].target))
                })
                .max_by(|(_, a, k), (_, b, j)| a.total_cmp(b).then_with(|| j.cmp(k)))
                .expect("nonempty proposal set");
            spent += usize::from(attempt(choices.remove(index)));
        }
        spent
    }
}

struct Episode {
    graph: Saturation,
    root: EClassId,
    // Interleaved positions own their graph views.
    position: IncumbentPosition<'static>,
    applied: HashSet<(RuleIdx, ENodeId)>,
    round: usize,
    passes: Vec<PassRecord>,
    spent: usize,
    decision_rounds: usize,
    flips: usize,
    outside_greedy: usize,
}

impl Episode {
    fn new(
        graph: Saturation,
        root: EClassId,
        position: IncumbentPosition<'static>,
        applied: HashSet<(RuleIdx, ENodeId)>,
    ) -> Self {
        Self {
            graph,
            root,
            position,
            applied,
            round: 0,
            passes: Vec::new(),
            spent: 0,
            decision_rounds: 0,
            flips: 0,
            outside_greedy: 0,
        }
    }

    fn start(
        program: ProgramSpec<'_>,
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> Result<Self, GlobalRefinementError> {
        let optimizer = ProductionBaseline::optimizer(program.shape);
        let (graph, witness) = pixelflow_search::runtime::seed_with_witness(
            program.arena.term(program.root),
            &optimizer,
        )?;
        let position = IncumbentPosition::new_interleaved(
            graph.graph(),
            &witness,
            program.arena.uniforms().to_vec(),
            ce,
        )?;
        Ok(Self::new(graph, witness.root, position, HashSet::new()))
    }

    fn point(&self, shape: LatticeShape) -> SearchPoint<'_> {
        SearchPoint {
            incumbent: self.position.circuit(),
            graph: self.graph.graph(),
            root: self.root,
            shape,
        }
    }

    fn fork(
        &self,
        program: ProgramSpec<'_>,
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> Result<Self, GlobalRefinementError> {
        let mut graph = Saturation::over(self.graph.rules().clone()).without_journal();
        *graph = self.graph.graph().clone();
        let position = IncumbentPosition::from_preserved_witness(
            graph.graph(),
            self.root,
            self.position.preserved_witness(),
            program.arena.uniforms().to_vec(),
            ce,
        )?;
        Ok(Self::new(graph, self.root, position, self.applied.clone()))
    }

    fn proposals(
        &mut self,
        ce: &CircuitMatrixCircuitEval<'_>,
        backend: &mut ScreeningBackend<'_>,
    ) -> Proposals {
        let (moves, frontier) = self.position.propose_candidates_with_frontier(
            &self.graph,
            ce,
            &self.applied,
            backend,
            self.round as u64,
        );
        Proposals::new(moves, &frontier)
    }

    fn apply(&mut self, t: RewriteTarget) -> bool {
        let counts = self.position.counters_mut();
        if self.applied.contains(&key(t)) {
            counts.rewrites_duplicate_quota += 1;
            return false;
        }
        // A failed match is local to the current graph. An intervening
        // commit may enable it again. A full round of failures terminates.
        if self.graph.apply_single_rule(t.rule_idx, t.class_id, t.tag) {
            assert!(self.applied.insert(key(t)), "committed a duplicate rewrite");
            counts.rewrites_committed += 1;
            true
        } else {
            counts.rewrites_failed_apply += 1;
            false
        }
    }

    fn reconcile(
        &mut self,
        ce: &CircuitMatrixCircuitEval<'_>,
        backend: &mut ScreeningBackend<'_>,
        cfg: &BudgetedRunConfig,
    ) -> Result<(), GlobalRefinementError> {
        self.position
            .reconcile_after_expansion(self.graph.graph(), self.root, ce)?;
        let pass = GlobalRefinementConfig {
            max_passes: 1,
            refresh_mode: cfg.refresh_mode,
            screening: ScreeningPolicy::Gradient,
            split_rejected_batch: cfg.split_rejected_batch,
            accept_tol: cfg.accept_tol,
        };
        let mut visited = HashSet::from([self.position.sigma().to_vec()]);
        let mut stop = StopReason::MaxPasses;
        let pass_idx = self.round;
        self.passes.clear();
        // Rejection is a recorded result of the bounded extraction step.
        // It never terminates exploration.
        let accepted = self.position.global_pass(
            ce,
            &pass,
            backend,
            &mut visited,
            pass_idx,
            &mut self.passes,
            &mut stop,
        );
        assert_eq!(accepted, stop == StopReason::MaxPasses);
        self.round += 1;
        Ok(())
    }

    fn advance(
        &mut self,
        ce: &CircuitMatrixCircuitEval<'_>,
        backend: &mut ScreeningBackend<'_>,
        policy: BudgetedPolicy<'_>,
        cfg: BudgetedRunConfig,
    ) -> Result<BudgetStopReason, GlobalRefinementError> {
        assert!(cfg.commit_per_round > 0, "a nonzero round size is required");
        assert!(cfg.total_budget >= self.spent, "cannot rewind a search");
        while self.spent < cfg.total_budget {
            let remaining = cfg.total_budget - self.spent;
            let proposals = self.proposals(ce, backend);
            if proposals.moves.is_empty() {
                return Ok(BudgetStopReason::Quiescence);
            }
            let top: HashSet<_> = proposals
                .greedy
                .iter()
                .take(cfg.commit_per_round.min(remaining))
                .map(|&i| key(proposals.moves[i].target))
                .collect();
            let mut first = proposals.moves.len() > 1;
            let spent = proposals.choose(policy, remaining, cfg.commit_per_round, |i| {
                let target = proposals.moves[i].target;
                if first {
                    first = false;
                    self.decision_rounds += 1;
                    self.flips += usize::from(
                        key(target) != key(proposals.moves[proposals.greedy[0]].target),
                    );
                }
                if !self.apply(target) {
                    return false;
                }
                self.outside_greedy += usize::from(!top.contains(&key(target)));
                true
            });
            if spent == 0 {
                return Ok(BudgetStopReason::Quiescence);
            }
            self.spent += spent;
            self.reconcile(ce, backend, &cfg)?;
        }
        Ok(BudgetStopReason::BudgetExhausted)
    }
}

/// A fixed input and its two prices. The circuit evaluator scores final
/// terms. The policy orders applications given a remaining budget.
#[derive(Clone, Copy)]
pub struct BudgetedSearch<'a> {
    pub program: ProgramSpec<'a>,
    pub evaluator: &'a CircuitMatrixCircuitEval<'a>,
    pub policy: BudgetedPolicy<'a>,
}

impl BudgetedSearch<'_> {
    /// Replay each horizon from the exact same decision point. In particular
    /// a choice made with 48 applications available need not be the one a
    /// four-application search makes. The first move precedes the budget B.
    pub fn rollouts<T>(
        self,
        shader_name: &str,
        cfg: &RolloutConfig,
        siblings: Siblings,
        mut observe: impl FnMut(SearchPoint<'_>) -> T,
    ) -> Result<Vec<ObservedRollout<T>>, GlobalRefinementError> {
        let Self {
            program,
            evaluator: ce,
            policy: continuation,
        } = self;
        assert!(
            cfg.rollout_step_size > 0,
            "rollout step size must be positive"
        );
        assert!(cfg.forks_per_snapshot >= 2, "a comparison needs two forks");
        assert!(!cfg.snapshot_steps.is_empty(), "no snapshots requested");
        assert!(
            cfg.horizons.contains(&0),
            "include zero so the immediate effect is observed"
        );
        let mut horizons = cfg.horizons.clone();
        horizons.sort_unstable();
        horizons.dedup();
        let mut steps = cfg.snapshot_steps.clone();
        steps.sort_unstable();
        steps.dedup();
        let config = |total_budget| BudgetedRunConfig {
            commit_per_round: cfg.rollout_step_size,
            ..BudgetedRunConfig::with_budget(total_budget)
        };
        let mut trunk = Episode::start(program, ce)?;
        let mut backend = ScreeningBackend::Scalar;
        let mut rng = Rng::new(cfg.seed);
        let mut out = Vec::new();

        for step in steps {
            // The trunk is one fixed reference trajectory for every continuation.
            if trunk.advance(ce, &mut backend, BudgetedPolicy::Fixed75_25, config(step))?
                == BudgetStopReason::Quiescence
            {
                break;
            }
            let proposals = trunk.proposals(ce, &mut backend);
            let indices = select_diverse_fork_indices(
                &proposals.moves,
                &proposals.features,
                &proposals.greedy,
                cfg.forks_per_snapshot,
                &mut rng,
            );
            // A single forced move can still unlock a later decision.
            if indices.len() < 2 {
                continue;
            }
            let mut samples = Vec::with_capacity(indices.len());
            let mut forks = Vec::with_capacity(indices.len());
            let mut eligible = Vec::with_capacity(indices.len());
            for &i in &indices {
                let mut costs_by_horizon = Vec::with_capacity(horizons.len());
                let mut spent = Vec::with_capacity(horizons.len());
                let mut row = Vec::with_capacity(horizons.len());
                for &remaining in &horizons {
                    let mut arm = trunk.fork(program, ce)?;
                    if siblings == Siblings::Withhold {
                        for &j in &indices {
                            if j != i {
                                assert!(
                                    arm.applied.insert(key(proposals.moves[j].target)),
                                    "duplicate sibling"
                                );
                            }
                        }
                    }
                    let target = proposals.moves[i].target;
                    if !arm.apply(target) {
                        assert!(
                            spent.is_empty(),
                            "first-move legality changed with the horizon"
                        );
                        eprintln!(
                            "rollout {shader_name} at step {step} declined first move {:?}",
                            key(target)
                        );
                        break;
                    }
                    let budget = config(remaining);
                    arm.reconcile(ce, &mut backend, &budget)?;
                    let reason = arm.advance(ce, &mut backend, continuation, budget)?;
                    assert!(arm.spent <= remaining);
                    assert_eq!(
                        arm.spent == remaining,
                        reason == BudgetStopReason::BudgetExhausted
                    );
                    spent.push(arm.spent);
                    costs_by_horizon.push(arm.position.current_cost());
                    row.push(observe(arm.point(program.shape)));
                }
                if let Some(&continuation_commits) = spent.last() {
                    assert_eq!(spent.len(), horizons.len());
                    forks.push(ForkOutcome {
                        features: proposals.features[i],
                        costs_by_horizon,
                        continuation_commits,
                        commits_by_horizon: spent,
                    });
                    samples.push(row);
                    eligible.push(i);
                }
            }
            if forks.len() < 2 {
                continue;
            }
            let greedy_fork_idx = proposals
                .greedy
                .iter()
                .find_map(|g| eligible.iter().position(|i| i == g))
                .expect("a legal sibling");
            out.push(ObservedRollout {
                snapshot: SnapshotRollout {
                    shader_name: shader_name.to_owned(),
                    snapshot_step: trunk.spent,
                    base_cost: trunk.position.current_cost(),
                    horizons: horizons.clone(),
                    greedy_fork_idx,
                    forks,
                },
                base: observe(trunk.point(program.shape)),
                samples,
            });
        }
        Ok(out)
    }

    /// Run the usual search and observe its final graph before releasing it.
    /// The observation is outside the optimization timer.
    pub fn run<T>(
        self,
        cfg: BudgetedRunConfig,
        screener: Option<&mut SelfHostedMoveScreener>,
        observe: impl FnOnce(SearchPoint<'_>) -> T,
    ) -> Result<(BudgetedRunResult, T), GlobalRefinementError> {
        let Self {
            program,
            evaluator: ce,
            policy,
        } = self;
        let start = Instant::now();
        let mut episode = Episode::start(program, ce)?;
        let stop_reason =
            episode.advance(ce, &mut ScreeningBackend::from(screener), policy, cfg)?;
        let total_us = start.elapsed().as_secs_f64() * 1e6;
        let value = observe(episode.point(program.shape));
        let position = episode.position;
        let result = BudgetedRunResult {
            initial_cost: position.initial_cost(),
            final_cost: position.current_cost(),
            counters: position.counters(),
            final_classes: episode.graph.graph().num_classes(),
            final_circuit: position.into_circuit(),
            total_commits: episode.spent,
            stop_reason,
            decision_rounds: episode.decision_rounds,
            top1_flips_from_greedy: episode.flips,
            selected_non_greedy_moves: episode.outside_greedy,
            total_us,
        };
        Ok((result, value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factor_pgo::{CircuitMatrixEvaluator, KernelSummaryCache, OpVocab};
    use crate::shader_bench::named_shadertoy_kernel;

    fn fixture(test: impl FnOnce(ProgramSpec<'_>, &CircuitMatrixCircuitEval<'_>)) {
        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 2026);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };
        let k = named_shadertoy_kernel("torus_slice").expect("fixture");
        let mut arena = ExprArena::new();
        let root = arena.splice_term(k.term());
        test(
            ProgramSpec {
                arena: &arena,
                root,
                shape: LatticeShape::new([64, 64]),
            },
            &ce,
        )
    }

    #[test]
    fn failed_rules_do_not_discount_remaining_budget() {
        fixture(|program, ce| {
            let mut episode = Episode::start(program, ce).expect("initial position");
            let p = episode.proposals(ce, &mut ScreeningBackend::Scalar);
            assert!(p.moves.len() >= 3, "need three different moves");
            let mut after = Vec::new();
            let mut seen = Vec::new();
            let spent = p.choose_by_budget(
                5,
                2,
                |i, b| {
                    after.push(b);
                    i as f32
                },
                |i| {
                    seen.push(i);
                    seen.len() > 1
                },
            );
            let n = p.moves.len();
            assert_eq!(spent, 2);
            assert_eq!(seen, [n - 1, n - 2, n - 3]);
            assert_eq!(after[..2 * n - 1], vec![4; 2 * n - 1]);
            assert_eq!(after[2 * n - 1..], vec![3; n - 2]);
            let mut last = Vec::new();
            assert_eq!(
                p.choose_by_budget(
                    1,
                    1,
                    |_, _| panic!("zero horizon is greedy"),
                    |i| {
                        last.push(i);
                        last.len() > 1
                    }
                ),
                1
            );
            assert_eq!(last, p.greedy[..2]);
        })
    }

    #[test]
    fn longer_horizons_cannot_change_a_shorter_search() {
        fixture(|program, ce| {
            let q = ActionValueModel::new(404);
            let cfg = RolloutConfig {
                snapshot_steps: vec![0, 3],
                forks_per_snapshot: 3,
                horizons: vec![0, 2],
                rollout_step_size: 1,
                seed: 81,
            };
            let collect = |config: &RolloutConfig| {
                BudgetedSearch {
                    program,
                    evaluator: ce,
                    policy: BudgetedPolicy::ActionValue(&q),
                }
                .rollouts("torus", config, Siblings::Available, |point| {
                    let (a, id) = point.production();
                    (point.graph_nodes(), a.term(id).canonical().key)
                })
                .expect("legal rollouts")
            };
            let short = collect(&cfg);
            let extended = collect(&RolloutConfig {
                horizons: vec![0, 2, 7],
                ..cfg
            });
            assert!(!short.is_empty());
            assert_eq!(short.len(), extended.len());
            for (x, y) in short.iter().zip(&extended) {
                assert_eq!(x.base, y.base);
                assert_eq!(x.samples.len(), x.snapshot.forks.len());
                assert_eq!(x.samples.len(), y.samples.len());
                for (i, arm) in x.samples.iter().enumerate() {
                    let a = &x.snapshot.forks[i];
                    let b = &y.snapshot.forks[i];
                    assert_eq!(&arm[..], &y.samples[i][..2]);
                    assert_eq!(a.costs_by_horizon, b.costs_by_horizon[..2]);
                    assert_eq!(a.commits_by_horizon, b.commits_by_horizon[..2]);
                    assert_eq!(a.commits_by_horizon, [0, a.continuation_commits]);
                    assert!(a.continuation_commits <= 2);
                    assert!(b.continuation_commits <= 7);
                }
            }
        })
    }

    #[test]
    fn forced_greedy_then_greedy_replays_the_real_trajectory() {
        fixture(|program, ce| {
            let search = BudgetedSearch {
                program,
                evaluator: ce,
                policy: BudgetedPolicy::Greedy,
            };
            let config = RolloutConfig {
                snapshot_steps: vec![0],
                forks_per_snapshot: 6,
                horizons: vec![0, 1, 4, 16],
                rollout_step_size: 1,
                seed: 11,
            };
            let observe = |point: SearchPoint<'_>| {
                let (a, r) = point.production();
                let (b, s) = point.incumbent.try_to_arena().expect("valid incumbent");
                (
                    point.graph_nodes(),
                    a.term(r).canonical(),
                    b.term(s).canonical(),
                )
            };
            let [shot]: [_; 1] = search
                .rollouts("torus", &config, Siblings::Available, observe)
                .expect("greedy continuations")
                .try_into()
                .unwrap_or_else(|_| panic!("expected one fork set"));
            let i = shot.snapshot.greedy_fork_idx;
            for (h, &remaining) in shot.snapshot.horizons.iter().enumerate() {
                let (run, output) = search
                    .run(
                        BudgetedRunConfig {
                            commit_per_round: 1,
                            ..BudgetedRunConfig::with_budget(remaining + 1)
                        },
                        None,
                        observe,
                    )
                    .expect("greedy run");
                assert_eq!(
                    run.total_commits,
                    1 + shot.snapshot.forks[i].commits_by_horizon[h]
                );
                assert_eq!(output, shot.samples[i][h]);
            }
        });
    }

    #[test]
    fn budget_zero_observes_only_the_inserted_source() {
        fixture(|program, ce| {
            let (r, (before, after)) = BudgetedSearch {
                program,
                evaluator: ce,
                policy: BudgetedPolicy::Greedy,
            }
            .run(BudgetedRunConfig::with_budget(0), None, |p| {
                let before = p.graph_nodes();
                let (a, id) = p.production();
                assert!(!a.is_empty());
                let _root = a.at(id);
                (before, p.graph_nodes())
            })
            .expect("zero-budget search");
            assert_eq!(before, after);
            assert_eq!(r.stop_reason, BudgetStopReason::BudgetExhausted);
            assert_eq!(r.total_commits, 0);
            assert_eq!(r.counters.rewrites_committed, 0);
            assert_eq!(r.counters.rewrites_failed_apply, 0);
            assert_eq!(r.decision_rounds, 0);
            assert_eq!(r.initial_cost, r.final_cost);
        })
    }
}
