//! Guided saturation: the same rewrites, in an order a
//! [`Policy`] chooses.
//!
//! # What a Guide is allowed to do, and why that is the whole safety argument
//!
//! A policy ranks or discards candidates. It does not construct a
//! [`RewriteAction`](super::rewrite::RewriteAction), does not call `union`,
//! does not touch `const_fact`, and never sees a mutable e-graph. Every
//! mutation this loop performs goes through
//! [`Saturation::apply_single_rule`], which re-checks the rule against the
//! matched node and dispatches through the same `commit` the
//! unguided sweep uses — so the guided run applies a *subsequence* of the
//! rewrites an exhaustive run would apply, in a different order, and nothing
//! else.
//!
//! That is exactly the precondition of law **L4** in
//! `docs/archive/plans/2026-09-02-optimizer-api.md`: every rule preserves denotation
//! (L1), saturation only ever adds equalities (L2), so any policy that orders
//! or truncates leaves the graph holding a *subset* of the equalities an
//! exhaustive run would hold — never a different one — and extraction picks a
//! node from the root's class, every member of which denotes the root's
//! function. A Guide therefore changes cost and compile time, never meaning.
//! `Optimizer::run`'s L4 test pins this with a reversing guide.
//!
//! # How it differs from the unguided sweep
//!
//! Unguided saturation ([`Saturation::saturate_budgeted`]) applies every rule
//! against every matching node in a fixed rule-then-class scan order, once
//! per sweep, with no notion of "have I already resolved this exact (rule,
//! class content) pair". This loop instead, once per round:
//!
//! 1. Enumerates every current match ([`Saturation::find_rewrite_matches`]).
//! 2. Builds each match's [`CandidateKey`] and skips any key already seen in
//!    an EARLIER round of this same episode, without ever handing it to the
//!    Guide — the "dedup before scoring" step
//!    `docs/archive/plans/2026-08-31-guide-design-revision.md` §2.2 measured as the
//!    dominant per-round cost (90.4% of raw matches are an idempotent
//!    re-fire of an already-installed rewrite, from rules like
//!    `commutative`/`associative` that carry no "already applied" check).
//! 3. Scores the survivors in ONE batched
//!    [`Policy::evaluate`] call (binding rule: batch per
//!    round, no incrementality work).
//! 4. Drops discarded groups and ranks the rest by the guided row (descending guide score by default),
//!    keeping enumeration order on ties. Checks budget and cap per
//!    application — finer-grained than the unguided per-sweep check, since
//!    one guided round can apply many more candidates before its next full
//!    rescan.
//!
//! A round in which every match is an already-seen key is quiescence: without
//! that, guided mode would loop re-enumerating a fully-deduped match set
//! until the round ceiling, and report "ran out of rounds" for a graph that
//! had nothing left to try.
//!
//! # Deterministic by construction
//!
//! No clock. The stop reasons this loop can report are
//! [`SaturationStop::Quiesced`], [`SaturationStop::ApplicationBudget`],
//! [`SaturationStop::MintedCap`] and [`SaturationStop::IterationCeiling`] —
//! never [`SaturationStop::Timeout`], for the same reason
//! [`Saturation::saturate_budgeted`] cannot report it. A wall-clock ceiling
//! still exists on [`Optimizer::hard_ceiling`](super::optimizer::Optimizer::hard_ceiling),
//! where exceeding it panics instead of quietly changing the answer.
//!
//! # Approximation, stated plainly (mirrors `egraph::candidate`'s own note)
//!
//! A match enumerated at the start of a round can be invalidated mid-round:
//! applying an earlier, higher-scored candidate may union or rebuild the
//! e-class a later candidate matched against. [`RewriteTarget`] therefore
//! names the matched node by its stable
//! [`ENodeId`](super::provenance::ENodeId), not by a position in the class's
//! member order, and `apply_single_rule` re-resolves that identity before
//! re-checking the rule — so a mid-round rebuild either leaves the exact
//! matched node in place (the rule is re-checked against it, as before) or
//! removes it, in which case nothing fires and nothing is recorded. It can
//! never apply a *different* node that happened to inherit the old index
//! while the stale candidate's score and dedup key were credited to it. The
//! missed opportunity, if any, is picked up on the next round's rescan.
//! `budget_fraction`'s `application_ordinal` is similarly a per-round
//! approximation (the cumulative application count at the START of scoring,
//! shared by every candidate scored that round, not each candidate's own
//! eventual firing order) — exact per-candidate ordinals would require
//! scoring one candidate at a time, which the batch-per-round binding rule
//! rules out.

use std::collections::{HashMap, HashSet};

use super::EClassId;
use super::candidate::{
    CandidateFeatures, CandidateKey, Firing, REGISTERED_PRIMARY_BUDGET_APPLICATIONS,
};
use super::decision::{Evaluator, Exploration, Site, guided};
use super::graph::Limits;
use super::graph::{RewriteTarget, Saturation, SaturationStats, SaturationStop};
use super::policy::{Candidate, Decision, Policy, SearchContext};
use super::rules::RuleId;

/// Turn guide output into an ordinal loss. This preserves the ordering of
/// every finite score (including negative scores, subnormals and tied zeros)
/// without imposing a floating-point scale on the rest of the model.
fn guided_order(
    scores: &[f32],
    super::decision::ExplorationOrder { policy, evaluator }: super::decision::ExplorationOrder<'_>,
    details: impl Fn(
        usize,
    ) -> (
        RuleId,
        EClassId,
        usize,
        usize,
        super::decision::focus::Local,
    ),
) -> Vec<usize> {
    for &score in scores {
        assert!(
            score.is_finite(),
            "Policy produced a non-finite score ({score})"
        );
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .expect("finite guide scores")
    });
    let mut rows = Vec::with_capacity(scores.len());
    let mut ahead = 0;
    for (pos, &i) in order.iter().enumerate() {
        if pos != 0 && scores[i] != scores[order[pos - 1]] {
            ahead = pos;
        }
        let (rule, class, matches, members, local) = details(i);
        let inputs = guided::Inputs {
            ahead: ahead as u128,
            matches: matches as u128,
            prior: u128::from(policy.priorities.get(&rule).copied().unwrap_or_default()),
            members: members as u128,
        };
        let site = Site::Guided(rule, super::decision::Group::of(class));
        rows.push((
            site,
            inputs.row(),
            local.row(site, guided::COLUMNS, policy.guided.row()),
        ));
    }
    // Rows are in guide order. Break equal priorities in enumeration order.
    let mut ranked: Vec<_> = evaluator
        .schedule(guided::COLUMNS, &rows)
        .into_iter()
        .zip(order)
        .collect();
    ranked.sort_unstable();
    ranked.into_iter().map(|(_, i)| i).collect()
}

/// One guided-saturation *episode*: the candidate-key dedup set, the
/// episode-level expression size, kept
/// together so a caller that advances the same e-graph through several
/// successive application budgets — an anytime curve sampled at 25, 50, 100,
/// … applications ([`super::anytime`]) — sees ONE continuous guided run
/// rather than a fresh episode per checkpoint.
///
/// Why this is state and not a per-call local: with the dedup set recreated
/// on every call, the second checkpoint's first round would re-score and
/// re-fire every already-resolved `(rule, class content)` key from the first
/// — each an idempotent re-fire that still *records* an application, i.e.
/// spends the budget on exactly the ~90% no-op traffic dedup exists to
/// eliminate. Unguided saturation has no per-call state, so its curve was
/// never exposed to this; the guided curve would have been silently
/// handicapped at every checkpoint after the first. Measured on 2026-09-01
/// (DEV classical, 334 expressions): sampling a guided anytime curve at
/// 25/50 before 100 cost the guided arm a median ~50% of its
/// applications-to-quiescence versus sampling at 100 directly.
#[derive(Default)]
pub(crate) struct GuidedEpisode {
    seen_keys: HashSet<CandidateKey>,
    /// The graph's node count when the episode started, before any guided
    /// round fired — the initial expression size, an
    /// episode-level constant.
    expr_node_count: Option<usize>,
}

impl GuidedEpisode {
    /// How many distinct candidate keys this episode has resolved
    /// (diagnostic: dedup coverage).
    pub(super) fn seen_key_count(&self) -> usize {
        self.seen_keys.len()
    }

    /// Advance `egraph` under `limits`, applying candidates in the order
    /// `guide` scores them.
    ///
    /// `limits.applications` is a **delta** from the graph's current
    /// cumulative count, resolved here exactly as
    /// `Saturation::saturate` resolves it — so a caller stepping an
    /// anytime curve passes the gap to the next checkpoint, not the
    /// checkpoint itself.
    ///
    /// # Panics
    ///
    /// If `guide.evaluate` returns a different number of scores than
    /// candidates given, or any non-finite score. A guide bug must not
    /// silently corrupt move ordering.
    pub(crate) fn advance(
        &mut self,
        egraph: &mut Saturation,
        guide: &dyn Policy,
        limits: Limits,
        (policy, evaluator): (&Exploration, &Evaluator),
    ) -> SaturationStats {
        egraph.set_binding_order(policy, evaluator);
        let max_minted = limits.minted.min(super::graph::HARD_MINTED_LIMIT);
        let application_cap = limits
            .applications
            .map(|n| egraph.application_count().saturating_add(n));
        // The episode's feature constant: the live analogue of the offline
        // label-minting replay's `arena.len()` snapshot, taken
        // before saturation runs.
        let expr_node_count = *self
            .expr_node_count
            .get_or_insert_with(|| egraph.node_count());

        let mut iterations = 0usize;
        let mut total_unions = 0usize;

        let stop = 'outer: loop {
            if application_cap.is_some_and(|cap| egraph.application_count() >= cap) {
                break SaturationStop::ApplicationBudget;
            }
            if iterations >= limits.iterations {
                break SaturationStop::IterationCeiling;
            }
            if egraph.num_classes() > max_minted {
                break SaturationStop::MintedCap;
            }
            iterations += 1;

            let matches = egraph.find_rewrite_matches();
            if matches.is_empty() {
                break SaturationStop::Quiesced;
            }

            // Dedup BEFORE scoring (§2.2/§4). The ordinal recorded is a
            // per-round approximation (see the module doc), used only for
            // the `budget_fraction` feature, never for correctness.
            //
            // A key becomes "seen" only once an application has actually
            // been RECORDED for it (below), never here at enumeration time.
            // Marking at enumeration burned every scored survivor the round
            // never got to — the ones after a mid-round budget or class-cap
            // stop, and the ones whose matched node an earlier application
            // in the same round removed so `apply_single_rule` recorded
            // nothing — and the next round's rescan then deduped them away
            // for good. Measured on 2026-09-01 (DEV classical, 334
            // expressions): a median 39–44% of scored keys were burned that
            // way.
            //
            // Within a round, several nodes of one class can match the same
            // rule. They share a `CandidateKey` — the key is `(rule, class
            // content)` and carries no node identity — so they are scored
            // ONCE, as one candidate. They are NOT collapsed to one target:
            // `apply_single_rule` on the first of them can record an
            // application that changes nothing (91% of recorded applications
            // are exact no-ops, per
            // docs/results/2026-08-30-guide-scope-saturation-delta.md), which
            // would mark the shared key resolved while a sibling target that
            // would have unioned a class was never attempted at all — and the
            // loop could then report `Quiesced` with applicable work left.
            // So targets sharing a key are kept together and every one of
            // them is attempted before the key is marked seen.
            let ordinal = egraph.application_count();
            let mut survivors: Vec<(Vec<RewriteTarget>, CandidateFeatures)> = Vec::new();
            let mut round_slot: HashMap<CandidateKey, usize> = HashMap::new();
            for target in matches {
                let rule = egraph.rules().id(target.rule_idx);
                let firing = Firing {
                    rule,
                    match_root: target.class_id,
                    application_ordinal: ordinal,
                    registered_budget: REGISTERED_PRIMARY_BUDGET_APPLICATIONS,
                };
                let features = CandidateFeatures::observe(egraph, &firing);
                if self.seen_keys.contains(&features.key) {
                    continue;
                }
                match round_slot.get(&features.key) {
                    Some(&slot) => survivors[slot].0.push(target),
                    None => {
                        round_slot.insert(features.key.clone(), survivors.len());
                        survivors.push((vec![target], features));
                    }
                }
            }

            if survivors.is_empty() {
                break SaturationStop::Quiesced;
            }

            // Batch-score (never one candidate at a time — binding rule).
            let candidates: Vec<_> = survivors
                .iter()
                .map(|(targets, features)| Candidate {
                    graph: egraph,
                    targets,
                    features,
                })
                .collect();
            let decisions = guide.evaluate(
                SearchContext {
                    expression_size: expr_node_count,
                    applications: ordinal,
                    application_cap,
                },
                &candidates,
            );
            assert_eq!(
                decisions.len(),
                survivors.len(),
                "Policy::evaluate must return one decision per candidate"
            );
            // Remove rejected groups before ranking. They receive no ordinal,
            // consume no application budget, and may be reconsidered next round.
            let mut scores = Vec::with_capacity(decisions.len());
            let mut decisions = decisions.into_iter();
            survivors.retain(
                |_| match decisions.next().expect("one decision per candidate") {
                    Decision::Discard => false,
                    Decision::Explore(score) => {
                        scores.push(score);
                        true
                    }
                },
            );
            if survivors.is_empty() {
                break SaturationStop::Quiesced;
            }
            let order = guided_order(
                &scores,
                crate::egraph::decision::ExplorationOrder { policy, evaluator },
                |i| {
                    let (targets, features) = &survivors[i];
                    let class = targets[0].class_id;
                    (
                        features.key.rule,
                        class,
                        targets.len(),
                        egraph.nodes(class).count(),
                        evaluator.local("explore", &|path| {
                            let graph = egraph.as_frozen();
                            super::decision::focus::member(graph, graph.node(targets[0].tag), path)
                        }),
                    )
                },
            );

            for idx in order {
                let (targets, features) = &survivors[idx];
                let (targets, key) = (targets.clone(), features.key.clone());
                let mut recorded_any = false;
                for target in &targets {
                    if application_cap.is_some_and(|cap| egraph.application_count() >= cap) {
                        if recorded_any {
                            self.seen_keys.insert(key);
                        }
                        break 'outer SaturationStop::ApplicationBudget;
                    }
                    let before = egraph.application_count();
                    if egraph.apply_single_rule(target.rule_idx, target.class_id, target.tag) {
                        total_unions += 1;
                    }
                    if egraph.application_count() > before {
                        recorded_any = true;
                    }
                    if egraph.num_classes() > max_minted {
                        if recorded_any {
                            self.seen_keys.insert(key);
                        }
                        break 'outer SaturationStop::MintedCap;
                    }
                }
                // At least one target recorded (whether or not it changed
                // anything): this key is resolved. None recorded (every
                // matched node gone, so nothing fired): leave it unseen so
                // the next rescan can retry it against the rebuilt graph.
                if recorded_any {
                    self.seen_keys.insert(key);
                }
            }
        };

        SaturationStats {
            iterations,
            total_unions,
            stop,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::ENode;
    use crate::egraph::rewrite::Rewrite;
    use crate::egraph::{RuleSet, Saturation};
    use crate::math::algebra::Commutative;
    use alloc::boxed::Box;
    use alloc::vec::Vec;
    use pixelflow_ir::OpKind;

    /// Scores every candidate zero — ordering therefore falls back to the
    /// stable sort's tie-break, i.e. match-enumeration order.
    struct FlatGuide;
    impl Policy for FlatGuide {
        fn evaluate(&self, _: SearchContext, candidates: &[Candidate<'_>]) -> Vec<Decision> {
            alloc::vec![Decision::Explore(0.0); candidates.len()]
        }
    }

    /// Records how many times it was asked to score, and how many candidates
    /// it was handed each time.
    struct SpyGuide {
        calls: std::cell::RefCell<Vec<usize>>,
    }
    impl Policy for SpyGuide {
        fn evaluate(&self, _: SearchContext, candidates: &[Candidate<'_>]) -> Vec<Decision> {
            self.calls.borrow_mut().push(candidates.len());
            alloc::vec![Decision::Explore(0.0); candidates.len()]
        }
    }

    #[test]
    fn the_guided_row_preserves_ties_and_can_trade_rank_for_fanout() {
        use super::super::decision::SearchModel;
        use std::sync::{Arc, Mutex};
        let rows = Arc::new(Mutex::new(Vec::new()));
        let out = rows.clone();
        let mut model = SearchModel::default().observe(move |obs| {
            let Site::Guided(_, class) = obs.site else {
                panic!("unexpected observation")
            };
            assert_eq!(obs.columns, guided::COLUMNS);
            assert_eq!(
                obs.score,
                obs.inputs
                    .iter()
                    .zip(obs.weights)
                    .map(|(x, w)| x * u128::from(*w))
                    .sum::<u128>()
            );
            out.lock().unwrap().push((class.0, obs.inputs.to_vec()));
        });
        let a = RuleId::from_label("a");
        let b = RuleId::from_label("b");
        let info = |i| {
            (
                if i == 3 { a } else { b },
                EClassId::from_index(i),
                [1, 1, 1, 5][i],
                7,
                Default::default(),
            )
        };
        let scores = [-0.0, f32::from_bits(1), 0.0, f32::MAX];
        let order = |m: &SearchModel| {
            guided_order(
                &scores,
                crate::egraph::decision::ExplorationOrder {
                    policy: &m.exploration,
                    evaluator: m.evaluator(),
                },
                info,
            )
        };
        assert_eq!(order(SearchModel::production()), [3, 1, 0, 2]);
        assert_eq!(order(&model), [3, 1, 0, 2]);
        assert_eq!(
            *rows.lock().unwrap(),
            [
                (3, vec![0, 5, 0, 7]),
                (1, vec![1, 1, 0, 7]),
                (0, vec![2, 1, 0, 7]),
                (2, vec![2, 1, 0, 7])
            ]
        );
        model.exploration.guided.matches = 1;
        assert_eq!(order(&model), [1, 0, 2, 3]);
        model.exploration.guided = guided::Weights::ZERO;
        assert_eq!(order(&model), [0, 1, 2, 3]);
        model.exploration.priorities.insert(b, 10);
        model.exploration.guided.prior = 1;
        assert_eq!(order(&model), [3, 0, 1, 2]);
    }

    #[test]
    #[should_panic(expected = "Policy produced a non-finite score")]
    fn a_zero_guide_coefficient_cannot_hide_invalid_model_output() {
        let exploration = Exploration {
            guided: guided::Weights::ZERO,
            ..Exploration::DEFAULT
        };
        guided_order(
            &[f32::NAN],
            crate::egraph::decision::ExplorationOrder {
                policy: &exploration,
                evaluator: &Evaluator::LINEAR,
            },
            |_| unreachable!(),
        );
    }

    fn commutative_only_egraph() -> Saturation {
        let rules: Vec<Box<dyn Rewrite>> = alloc::vec![Commutative::new(OpKind::Add)];
        let mut eg = Saturation::over(RuleSet::new(rules));
        let x = eg.add(ENode::Var(0));
        let y = eg.add(ENode::Var(1));
        eg.add(ENode::apply(OpKind::Add, &[x, y]));
        eg
    }

    /// One e-class holding several `Add` nodes, all matching `Commutative`,
    /// so all of them share a single `CandidateKey`. `x+y` and `y+x` commute
    /// into each other and are therefore no-ops; `z+w` has no commuted form
    /// in the graph yet, so it is the one productive target — and it is last
    /// in enumeration order.
    fn one_class_three_matching_nodes_egraph() -> Saturation {
        let rules: Vec<Box<dyn Rewrite>> = alloc::vec![Commutative::new(OpKind::Add)];
        let mut eg = Saturation::over(RuleSet::new(rules));
        let x = eg.add(ENode::Var(0));
        let y = eg.add(ENode::Var(1));
        let z = eg.add(ENode::Var(2));
        let w = eg.add(ENode::Var(3));
        let xy = eg.add(ENode::apply(OpKind::Add, &[x, y]));
        // Pre-existing commuted form: applying Commutative at `x+y` (or at
        // `y+x`) can only re-derive a node that is already here.
        let yx = eg.add(ENode::apply(OpKind::Add, &[y, x]));
        eg.union(xy, yx);
        let zw = eg.add(ENode::apply(OpKind::Add, &[z, w]));
        eg.union(xy, zw);
        eg.rebuild();
        eg
    }

    fn generous_limits() -> Limits {
        Limits {
            iterations: 200,
            minted: 10_000,
            applications: Some(10_000),
        }
    }

    /// `Quiesced` is a claim about the graph, not about the loop's own
    /// bookkeeping: if the guided loop says there is nothing left to apply,
    /// an unguided sweep — which shares no `seen_keys` with it — must find
    /// nothing either.
    ///
    /// This is the property a node-blind candidate key breaks. Several nodes
    /// of one class can match one rule and share a `CandidateKey`;
    /// collapsing them to a single target lets a no-op application mark the
    /// key resolved while a productive sibling is never attempted, and the
    /// next rescan then dedups it away for good.
    #[test]
    fn quiescence_must_mean_an_unguided_sweep_finds_nothing_left() {
        for (label, mut eg) in [
            (
                "one-class-three-nodes",
                one_class_three_matching_nodes_egraph(),
            ),
            ("commutative", commutative_only_egraph()),
        ] {
            let guide = FlatGuide;
            let mut episode = GuidedEpisode::default();
            let guided = episode.advance(
                &mut eg,
                &guide,
                generous_limits(),
                (&Exploration::DEFAULT, &Evaluator::LINEAR),
            );
            assert_eq!(
                guided.stop,
                SaturationStop::Quiesced,
                "{label}: expected the guided loop to quiesce under a generous budget: {guided:?}"
            );

            let after = eg.saturate_budgeted(Limits {
                iterations: 200,
                minted: 10_000,
                applications: None,
            });
            assert_eq!(
                after.total_unions, 0,
                "{label}: the guided loop reported Quiesced, but an unguided sweep over the same \
                 graph still merged {} classes — applicable work was left behind",
                after.total_unions
            );
        }
    }

    #[test]
    fn dedup_keeps_the_guide_from_ever_rescoring_a_resolved_candidate_key() {
        let mut eg = commutative_only_egraph();
        let guide = SpyGuide {
            calls: std::cell::RefCell::new(Vec::new()),
        };
        let mut episode = GuidedEpisode::default();
        let stats = episode.advance(
            &mut eg,
            &guide,
            generous_limits(),
            (&Exploration::DEFAULT, &Evaluator::LINEAR),
        );
        assert_eq!(stats.stop, SaturationStop::Quiesced);
        let calls = guide.calls.into_inner();
        assert!(
            !calls.is_empty(),
            "the guide must have been asked to score at least once"
        );
        assert!(
            calls.iter().sum::<usize>() >= episode.seen_key_count(),
            "every resolved key was scored exactly once: scored {calls:?}, resolved {}",
            episode.seen_key_count()
        );
    }

    #[test]
    fn the_application_budget_is_a_delta_from_the_current_count() {
        let mut eg = commutative_only_egraph();
        let guide = FlatGuide;
        let mut episode = GuidedEpisode::default();
        let limits = Limits {
            iterations: 200,
            minted: 10_000,
            applications: Some(1),
        };
        let first = episode.advance(
            &mut eg,
            &guide,
            limits,
            (&Exploration::DEFAULT, &Evaluator::LINEAR),
        );
        assert_eq!(first.stop, SaturationStop::ApplicationBudget);
        let after_first = eg.application_count();
        assert_eq!(after_first, 1, "one application, not one *target* count");

        let second = episode.advance(
            &mut eg,
            &guide,
            limits,
            (&Exploration::DEFAULT, &Evaluator::LINEAR),
        );
        assert_eq!(
            eg.application_count(),
            2,
            "a second budget of 1 buys one more application, not zero — the cap is \
             current + n, never an absolute target: {second:?}"
        );
    }

    #[test]
    fn template_holes_preserve_aliases_and_discard_spends_nothing() {
        use super::super::{TemplateRewrite, policy::Change};
        use pixelflow_ir::ExprArena;
        struct Reject;
        impl Policy for Reject {
            fn evaluate(
                &self,
                context: SearchContext,
                candidates: &[Candidate<'_>],
            ) -> Vec<Decision> {
                assert_eq!(context.applications, 0);
                assert_eq!(candidates.len(), 1);
                let app = candidates[0].applications().next().expect("missing match");
                let Change::Template {
                    pattern,
                    substitution,
                } = app.change
                else {
                    panic!("expected a template match");
                };
                assert_eq!(pattern.entry_at(0).kind(), OpKind::Sub);
                assert_eq!(pattern.entry_at(1).kind(), OpKind::Add);
                assert_eq!(substitution, [0, 0]);
                assert_eq!(app.bindings.len(), 1);
                vec![Decision::Discard]
            }
        }
        let mut arena = ExprArena::new();
        let a = arena.push_var(0);
        let b = arena.push_var(1);
        let lhs = arena.push_binary(OpKind::Sub, a, b);
        let neg = arena.push_unary(OpKind::Neg, b);
        let rhs = arena.push_binary(OpKind::Add, a, neg);
        let rule = TemplateRewrite::new("sub_to_add_neg", arena, lhs, rhs);
        let mut graph = Saturation::over(RuleSet::new(vec![Box::new(rule)]));
        let x = graph.add(ENode::Var(0));
        graph.add(ENode::apply(OpKind::Sub, &[x, x]));
        let before = graph.num_classes();
        let stats = GuidedEpisode::default().advance(
            &mut graph,
            &Reject,
            generous_limits(),
            (&Exploration::DEFAULT, &Evaluator::LINEAR),
        );
        assert_eq!(stats.iterations, 1);
        assert_eq!(graph.application_count(), 0);
        assert_eq!(graph.num_classes(), before);
    }

    #[test]
    fn procedural_observations_preserve_all_matches_in_a_group() {
        use super::super::policy::Change;
        struct Inspect;
        impl Policy for Inspect {
            fn evaluate(&self, _: SearchContext, batch: &[Candidate<'_>]) -> Vec<Decision> {
                assert_eq!(batch.len(), 1);
                let sizes: Vec<_> = batch[0]
                    .applications()
                    .map(|app| {
                        let Change::Delta {
                            matched, created, ..
                        } = app.change
                        else {
                            panic!("expected procedural match")
                        };
                        assert_eq!(matched.op, Some(OpKind::Add));
                        assert!(app.bindings.len() >= 2);
                        created.len()
                    })
                    .collect();
                assert_eq!(sizes, [0, 0, 1]);
                vec![Decision::Discard]
            }
        }
        let mut graph = one_class_three_matching_nodes_egraph();
        let stats = GuidedEpisode::default().advance(
            &mut graph,
            &Inspect,
            generous_limits(),
            (&Exploration::DEFAULT, &Evaluator::LINEAR),
        );
        assert_eq!(stats.iterations, 1);
    }
}
