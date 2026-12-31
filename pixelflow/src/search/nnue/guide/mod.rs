//! Neural and linear scorers for [search policies](crate::search::egraph::policy).
//! The adapter encodes a batch of observations and returns priorities in
//! the same order. Rule embeddings belong to the scorer.

pub mod bilinear;
pub mod diversity;
pub mod linear;
mod scoring;

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use scoring::SaturationHead;

use crate::ir::OpKind;
use crate::search::egraph::candidate::CandidateFeatures;
use crate::search::egraph::rules::RuleId;
use crate::search::nnue::factored::{EMBED_DIM, K, OpEmbeddings};

/// Cyclic rotation by `amount % K` positions (generalised VSA permutation).
///
/// Used by [`bilinear`]'s depth-bound template pooling. `shift_by(emb, 0)` is
/// the identity; higher amounts encode hierarchical depth so that
/// `Add(Add(X,Y),Z)` and `Add(X,Add(Y,Z))` bind to different vectors.
#[inline]
fn shift_by(emb: &[f32; K], amount: usize) -> [f32; K] {
    let amount = amount % K;
    let mut out = [0.0f32; K];
    for i in 0..K {
        out[i] = emb[(i + amount) % K];
    }
    out
}

/// Model input for one rule at one class, shared by training and inference.
pub struct CandidateSummary {
    /// The rule's embedding in the space the saturation head scores in.
    pub rule_embed: [f32; EMBED_DIM],
    /// One-hop child ops of the matched class (see
    /// [`CandidateFeatures::neighborhood_ops`](crate::search::egraph::candidate::CandidateFeatures::neighborhood_ops)).
    pub neighborhood_ops: Vec<OpKind>,
    /// The application's ordinal over the registered budget; past `1.0` once
    /// an episode samples beyond it.
    pub budget_fraction: f32,
    /// Which rule this candidate is, by stable identity
    /// ([`CandidateKey::rule`](crate::search::egraph::candidate::CandidateKey::rule))
    /// — consumed by the per-rule linear guides, not by
    /// `scoring::SaturationHead`'s tower (which reads only `rule_embed`).
    ///
    /// A [`RuleId`] rather than a position: a per-rule weight vector keyed
    /// by index is repointed wholesale by a same-length reorder of the rule
    /// table, and nothing anywhere is the wrong length. See
    /// [`crate::search::egraph::rules`].
    pub rule: RuleId,
    /// Node count of the matched e-class's canonical content
    /// (`ClassContentKey::node_count`) — `train_guide`'s
    /// `log_match_class` feature, before the `log1p` the linear model
    /// applies.
    pub match_class_node_count: usize,
    /// Node count of the episode's original root expression —
    /// `train_guide`'s `log_expr_size` feature, before `log1p`. Constant
    /// across every candidate scored in one episode; see the struct doc for
    /// why it is a caller-supplied parameter rather than a
    /// [`CandidateFeatures`] field.
    pub expr_node_count: usize,
}

impl CandidateSummary {
    /// Encode a recorded observation for training or replay.
    #[must_use]
    pub fn new(
        features: &CandidateFeatures,
        rule_embed: [f32; EMBED_DIM],
        expr_node_count: usize,
    ) -> Self {
        Self {
            rule_embed,
            neighborhood_ops: features.neighborhood_ops.clone(),
            budget_fraction: features.budget_fraction(),
            rule: features.key.rule,
            match_class_node_count: features.key.content.node_count(),
            expr_node_count,
        }
    }
}

/// Batched scorer for NNUE features. Higher scores run earlier.
pub trait SaturationGuide {
    /// Score `candidates`, one score per candidate, in order.
    fn score_candidates(&self, candidates: &[CandidateSummary]) -> Vec<f32>;

    /// This guide's own encoding of the rule named by `rule`, for the
    /// [`CandidateSummary::rule_embed`] field the model adapter fills in.
    ///
    /// Defaults to all-zero, which is the honest answer for every guide that
    /// does not encode rules as vectors at all — the per-rule linear models
    /// key on [`CandidateSummary::rule`] directly and would otherwise carry
    /// a field of boilerplate zeros they had to write themselves.
    ///
    /// Encodings are shared across a batch by stable rule identity.
    fn rule_embed(&self, rule: crate::search::egraph::rules::RuleId) -> [f32; EMBED_DIM] {
        let _ = rule;
        [0.0; EMBED_DIM]
    }
}

/// Convert a dynamically selected NNUE scorer at the model boundary.
#[must_use]
pub fn into_policy(
    guide: Box<dyn SaturationGuide>,
) -> Box<dyn crate::search::egraph::policy::Policy> {
    Box::new(guide)
}

impl SaturationGuide for Box<dyn SaturationGuide> {
    fn score_candidates(&self, candidates: &[CandidateSummary]) -> Vec<f32> {
        (**self).score_candidates(candidates)
    }
    fn rule_embed(&self, rule: RuleId) -> [f32; EMBED_DIM] {
        (**self).rule_embed(rule)
    }
}

impl<G: SaturationGuide> crate::search::egraph::policy::Policy for G {
    fn evaluate(
        &self,
        context: crate::search::egraph::policy::SearchContext,
        candidates: &[crate::search::egraph::policy::Candidate<'_>],
    ) -> Vec<crate::search::egraph::policy::Decision> {
        let mut embeddings = BTreeMap::new();
        let summaries: Vec<_> = candidates
            .iter()
            .map(|c| CandidateSummary {
                rule: c.rule(),
                rule_embed: *embeddings
                    .entry(c.rule())
                    .or_insert_with(|| self.rule_embed(c.rule())),
                budget_fraction: c.budget_fraction(),
                neighborhood_ops: c.neighborhood().to_vec(),
                match_class_node_count: c.alternatives(),
                expr_node_count: context.expression_size,
            })
            .collect();
        self.score_candidates(&summaries)
            .into_iter()
            .map(crate::search::egraph::policy::Decision::Explore)
            .collect()
    }
}

/// The (untrained, Phase-3-gated) saturation guide: the op embeddings a
/// candidate's neighborhood is pooled in, plus this head's own trunk and
/// mask/candidate/rule-projection weights.
///
/// Owns its embeddings by value because nothing today keeps a `Guide` alive
/// across embedding updates — Phase 3 training will need to decide how the
/// two stay in sync (the domain model doc's `EmbeddingsEpoch` seam is the
/// shape that answer will likely take; out of scope for this round).
pub struct Guide {
    embeddings: OpEmbeddings,
    head: SaturationHead,
    /// Per-rule encodings, keyed by stable identity, or empty.
    ///
    /// Built by whoever has an expression encoder to hand — the rule-pair
    /// encoder `SaturationHead::encode_rule` needs each side's *embedded*
    /// template, which lives in the training crate, not here. Empty means
    /// [`SaturationGuide::rule_embed`]'s all-zero default, which is what an
    /// untrained guide should say.
    rule_embeds: BTreeMap<RuleId, [f32; EMBED_DIM]>,
}

impl Guide {
    /// Build a guide with a randomly-initialized saturation head over the
    /// given (already-trained-or-not) op embeddings.
    #[must_use]
    pub fn new_random(embeddings: OpEmbeddings, seed: u64) -> Self {
        let mut head = SaturationHead::new();
        head.randomize(seed);
        Self {
            embeddings,
            head,
            rule_embeds: BTreeMap::new(),
        }
    }

    /// Attach per-rule encodings, keyed by stable identity.
    ///
    /// A `BTreeMap` rather than a vector: a positional table is repointed
    /// wholesale by a same-length reorder of the rule vocabulary and nothing
    /// anywhere is the wrong length. A rule absent from the table scores
    /// against the all-zero default rather than against some other rule's
    /// vector.
    #[must_use]
    pub fn with_rule_embeds(mut self, embeds: BTreeMap<RuleId, [f32; EMBED_DIM]>) -> Self {
        self.rule_embeds = embeds;
        self
    }

    /// The op embeddings every candidate scored by this guide is pooled in.
    #[must_use]
    pub fn embeddings(&self) -> &OpEmbeddings {
        &self.embeddings
    }
}

impl SaturationGuide for Guide {
    fn score_candidates(&self, candidates: &[CandidateSummary]) -> Vec<f32> {
        candidates
            .iter()
            .map(|c| self.head.score_candidate(&self.embeddings, c))
            .collect()
    }

    fn rule_embed(&self, rule: RuleId) -> [f32; EMBED_DIM] {
        self.rule_embeds
            .get(&rule)
            .copied()
            .unwrap_or([0.0; EMBED_DIM])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The trait's default `rule_embed` is all-zero, so a guide that does
    /// not encode rules (every per-rule linear model) needs no boilerplate.
    /// An NNUE `Guide` with no attached table says the same thing — an
    /// untrained guide has no encoding — and one with a table says what the
    /// table says, keyed by identity, never by position.
    #[test]
    fn rule_embed_defaults_to_zero_and_is_keyed_by_rule_identity() {
        let rule = RuleId::from_label("commutative(Add)");
        let other = RuleId::from_label("fma-fusion");

        let untrained = Guide::new_random(OpEmbeddings::new_random(3), 5);
        assert_eq!(
            untrained.rule_embed(rule),
            [0.0; EMBED_DIM],
            "an NNUE guide with no rule table has no encoding to offer"
        );

        let mut table = alloc::collections::BTreeMap::new();
        table.insert(rule, [0.5f32; EMBED_DIM]);
        let trained = Guide::new_random(OpEmbeddings::new_random(3), 5).with_rule_embeds(table);
        assert_eq!(trained.rule_embed(rule), [0.5; EMBED_DIM]);
        assert_eq!(
            trained.rule_embed(other),
            [0.0; EMBED_DIM],
            "a rule absent from the table falls back to the default, never to \
             another rule's vector"
        );
    }

    use crate::search::egraph::{RuleSet, Saturation};

    // ========================================================================
    // shift_by
    // ========================================================================

    /// A K-element ramp `[0.0, 1.0, ..., K-1 as f32]` — every element
    /// distinct, so a rotation, a constant fill, or a mis-indexed lookup all
    /// produce visibly different arrays from the correct answer.
    fn ramp() -> [f32; K] {
        let mut a = [0.0f32; K];
        for (i, v) in a.iter_mut().enumerate() {
            *v = i as f32;
        }
        a
    }

    /// Left-rotation computed independently of [`shift_by`] (slice-style,
    /// not the `(i + amount) % K` formula under test), used as the expected
    /// value in the tests below.
    fn rotate_left(a: &[f32; K], amount: usize) -> [f32; K] {
        let amount = amount % K;
        let mut out = [0.0f32; K];
        out[..K - amount].copy_from_slice(&a[amount..]);
        out[K - amount..].copy_from_slice(&a[..amount]);
        out
    }

    #[test]
    fn shift_by_should_return_the_identity_for_a_zero_amount() {
        let arr = ramp();
        assert_eq!(shift_by(&arr, 0), arr);
    }

    #[test]
    fn shift_by_should_rotate_every_element_left_by_one_for_an_amount_of_one() {
        let arr = ramp();
        assert_eq!(shift_by(&arr, 1), rotate_left(&arr, 1));
    }

    #[test]
    fn shift_by_should_rotate_almost_all_the_way_around_for_k_minus_one() {
        let arr = ramp();
        assert_eq!(shift_by(&arr, K - 1), rotate_left(&arr, K - 1));
    }

    #[test]
    fn shift_by_should_wrap_back_to_the_identity_at_k() {
        let arr = ramp();
        assert_eq!(shift_by(&arr, K), arr);
    }

    #[test]
    fn shift_by_should_match_shift_by_one_at_k_plus_one() {
        let arr = ramp();
        assert_eq!(shift_by(&arr, K + 1), shift_by(&arr, 1));
    }

    #[test]
    fn shift_by_should_not_overflow_near_usize_max_and_should_match_its_residue_mod_k() {
        // `amount % K` never overflows, but a `%` -> `+` mutation of the
        // internal `amount = amount % K` line is arithmetically equivalent
        // to the correct code for every amount that doesn't overflow
        // `amount + K` (both feed into an outer `% K` that discards any
        // added multiple of K). usize::MAX is chosen specifically to make
        // that mutated addition overflow (and panic, under this workspace's
        // debug overflow-checks) where the correct code would not.
        let arr = ramp();
        let want = rotate_left(&arr, usize::MAX % K);
        assert_eq!(shift_by(&arr, usize::MAX), want);
    }

    // ========================================================================
    // Guide::score_candidates (candidate-local contract, v2)
    // ========================================================================

    fn sample_candidate(rule_embed_fill: f32, neighborhood: Vec<OpKind>) -> CandidateSummary {
        CandidateSummary {
            rule_embed: [rule_embed_fill; EMBED_DIM],
            neighborhood_ops: neighborhood,
            budget_fraction: 0.25,
            rule: RuleId::from_label("stub"),
            match_class_node_count: 1,
            expr_node_count: 1,
        }
    }

    #[test]
    fn guide_score_candidates_should_return_one_finite_score_per_candidate() {
        let guide = Guide::new_random(OpEmbeddings::new_random(1), 2);

        let candidates = alloc::vec![
            sample_candidate(0.1, alloc::vec![OpKind::Add, OpKind::Mul]),
            sample_candidate(0.9, alloc::vec![OpKind::Sqrt]),
        ];

        let scores = guide.score_candidates(&candidates);
        assert_eq!(scores.len(), candidates.len(), "one score per candidate");
        assert!(scores.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn guide_score_candidates_should_return_empty_for_empty_candidates() {
        let guide = Guide::new_random(OpEmbeddings::new_random(1), 2);
        assert!(guide.score_candidates(&[]).is_empty());
    }

    #[test]
    fn guide_score_candidates_should_distinguish_different_neighborhoods() {
        // Same rule embedding, different local neighborhoods: a Guide that
        // collapsed candidate-local structure into a constant (e.g. reading
        // only `rule_embed`) would score these identically.
        let guide = Guide::new_random(OpEmbeddings::new_random(5), 9);

        let candidates = alloc::vec![
            sample_candidate(0.5, alloc::vec![OpKind::Add]),
            sample_candidate(0.5, alloc::vec![OpKind::Sqrt, OpKind::Sqrt, OpKind::Sqrt]),
        ];
        let scores = guide.score_candidates(&candidates);
        assert!(
            (scores[0] - scores[1]).abs() > 1e-6,
            "distinct neighborhoods should score differently: {scores:?}"
        );
    }

    // ========================================================================
    // CandidateSummary::new — contract round-trip with egraph::candidate
    // ========================================================================

    #[test]
    fn candidate_summary_new_should_round_trip_features_and_rule_embed() {
        use crate::search::egraph::candidate::Firing;
        use crate::search::egraph::{ENode, Rewrite};
        use crate::search::math::algebra::Commutative;

        let rules: Vec<Box<dyn Rewrite>> = vec![Commutative::new(OpKind::Add)];
        let mut eg = Saturation::over(RuleSet::new(rules));
        let x = eg.add(ENode::Var(0));
        let y = eg.add(ENode::Var(1));
        let sum = eg.add(ENode::apply(OpKind::Add, &[x, y]));

        let firing = Firing {
            rule: eg
                .rules()
                .id(eg.rules().indices().next().expect("the graph's only rule")),
            match_root: eg.find(sum),
            application_ordinal: 5,
            registered_budget: 20,
        };
        let features = CandidateFeatures::observe(&eg, &firing);
        let rule_embed = [0.42f32; EMBED_DIM];

        let summary = CandidateSummary::new(&features, rule_embed, 42);

        assert_eq!(summary.rule_embed, rule_embed);
        assert_eq!(summary.neighborhood_ops, features.neighborhood_ops);
        assert!((summary.budget_fraction - features.budget_fraction()).abs() < 1e-9);
        assert_eq!(summary.rule, features.key.rule);
        assert_eq!(
            summary.match_class_node_count,
            features.key.content.node_count()
        );
        assert_eq!(summary.expr_node_count, 42);

        // And the round-tripped summary scores identically to scoring the
        // same fields directly through the head — i.e. `new` doesn't silently
        // drop or reorder a field before it reaches the scorer. `rule` is the
        // one field varied here, because it is the only one the tower does
        // not read: it keys the per-rule linear guides
        // (`linear::LinearCandidateGuide`), while this head sees a rule only
        // through `rule_embed`. Every other field is held equal, since the
        // candidate tower now reads all four scalars (see
        // `scoring::CANDIDATE_SCALAR_COUNT` for why).
        let guide = Guide::new_random(OpEmbeddings::new_random(3), 4);
        let via_summary = guide.score_candidates(&[summary])[0];
        let direct = guide.score_candidates(&[CandidateSummary {
            rule_embed,
            neighborhood_ops: features.neighborhood_ops.clone(),
            budget_fraction: features.budget_fraction(),
            rule: RuleId::from_label("a-different-rule"),
            match_class_node_count: features.key.content.node_count(),
            expr_node_count: 42,
        }])[0];
        assert!((via_summary - direct).abs() < 1e-6);
    }
}
