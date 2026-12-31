//! Saturation-head scoring: the mask MLP + bilinear (mask, rule) scorer,
//! and the candidate-local tower that feeds it.
//!
//! Private implementation detail of the [`super::SaturationGuide`] contract.
//! See the module doc on [`super`] for why this is inert today.

use libm::{logf, sqrtf};

use super::CandidateSummary;

/// The representational contrast between this head's bilinear scorer and
/// [`super::linear::LinearCandidateGuide`]'s additively separable one,
/// stated and pinned. Lives in a child module so it can reach this head's
/// private weights (a hand-set matrix is what makes the claim readable) —
/// and in its own file so this module does not grow another test section.
#[cfg(test)]
mod representation;

pub(crate) mod backward;
use crate::search::nnue::factored::{EMBED_DIM, HIDDEN_DIM, K, MLP_HIDDEN, OpEmbeddings};

/// Mask MLP input dimension: candidate_embed directly (`EMBED_DIM`).
/// `value_pred` was removed — it is a deterministic function of the embedding
/// and adds zero information.
pub(crate) const MASK_INPUT_DIM: usize = EMBED_DIM;

/// Candidate-local tower input (design doc §4): a bag-of-embeddings pooling
/// of the match's one-hop neighborhood ops (`K` dims) plus
/// [`CANDIDATE_SCALAR_COUNT`] scalars (starting with `budget_fraction`, see
/// [`crate::search::egraph::candidate::CandidateFeatures::budget_fraction`]). The
/// candidate tower scores one match's own local structure (§4's locality
/// argument).
pub(crate) const CANDIDATE_INPUT_DIM: usize = K + CANDIDATE_SCALAR_COUNT;

/// The candidate tower's scalar rows, past the `K` pooled-op-embedding rows.
///
/// These are exactly [`super::linear::LinearWeights::logit`]'s four
/// non-rule, non-op terms — `budget_fraction`, `ln(1 + match_class_node_count)`,
/// `ln(1 + |neighborhood_ops|)`, `ln(1 + expr_node_count)` — spelled the same
/// way (`(x as f32 + 1.0).ln()`, not a different log base or a raw count).
///
/// # Why the tower reads all four rather than just the budget
///
/// The registered comparison
/// (`docs/archive/plans/2026-09-02-bilinear-guide-registration.md` §4) licenses
/// *exactly one* difference between the additive and bilinear arms: the
/// functional form. A tower that saw only `budget_fraction` would differ from
/// the additive model in the feature set as well, and a loss could then be
/// blamed on the two missing scalars instead of on the interaction. Both arms
/// now read the same five context quantities off the same
/// [`super::CandidateSummary`] — the multiset of neighborhood ops (pooled here,
/// counted there) plus these four scalars — so model class is the only thing
/// varying.
pub(crate) const CANDIDATE_SCALAR_COUNT: usize = 4;

/// Row index of `budget_fraction` within [`CANDIDATE_INPUT_DIM`].
pub(crate) const ROW_BUDGET_FRACTION: usize = K;
/// Row index of `ln(1 + match_class_node_count)`.
pub(crate) const ROW_LOG_MATCH_CLASS: usize = K + 1;
/// Row index of `ln(1 + |neighborhood_ops|)`.
pub(crate) const ROW_LOG_NEIGHBORHOOD: usize = K + 2;
/// Row index of `ln(1 + expr_node_count)`.
pub(crate) const ROW_LOG_EXPR_SIZE: usize = K + 3;

/// The candidate tower's input vector: the match's one-hop neighborhood ops
/// bag-of-embeddings pooled into the first `K` rows (`1/sqrt(n)` scaled to
/// prevent variance explosion from summing `n` embeddings), followed by
/// [`CANDIDATE_SCALAR_COUNT`] scalar rows.
///
/// One definition, called by both [`SaturationHead::forward_candidate`] and
/// the backward pass (`scoring::backward`): a second copy is a second thing
/// to forget to update, and a forward/backward feature mismatch is exactly
/// the bug a finite-difference check would then fail to catch, because it
/// would be checking the gradient of a different function.
#[inline]
pub(crate) fn candidate_input(
    embeddings: &OpEmbeddings,
    candidate: &CandidateSummary,
) -> [f32; CANDIDATE_INPUT_DIM] {
    let ops = &candidate.neighborhood_ops;
    let mut input = [0.0f32; CANDIDATE_INPUT_DIM];

    // An empty neighborhood must not divide by `sqrtf(0)` (= inf, then NaN).
    let scale = if ops.is_empty() {
        1.0
    } else {
        1.0 / sqrtf(ops.len() as f32)
    };
    for &op in ops {
        let emb = embeddings.get(op);
        for i in 0..K {
            input[i] += emb[i] * scale;
        }
    }

    input[ROW_BUDGET_FRACTION] = candidate.budget_fraction;
    input[ROW_LOG_MATCH_CLASS] = ln_1p_count(candidate.match_class_node_count);
    input[ROW_LOG_NEIGHBORHOOD] = ln_1p_count(ops.len());
    input[ROW_LOG_EXPR_SIZE] = ln_1p_count(candidate.expr_node_count);
    input
}

/// The rule encoder's 4-way concatenation
/// `[z_LHS | z_RHS | z_LHS − z_RHS | z_LHS ⊙ z_RHS]`: what the rule MATCHES,
/// what it PRODUCES, what CHANGED, what is SHARED
/// (`docs/archive/plans/2026-09-02-bilinear-guide-registration.md` §4).
#[must_use]
pub(crate) fn rule_concat(
    z_lhs: &[f32; EMBED_DIM],
    z_rhs: &[f32; EMBED_DIM],
) -> [f32; RULE_CONCAT_DIM] {
    let mut concat = [0.0f32; RULE_CONCAT_DIM];
    for i in 0..EMBED_DIM {
        concat[i] = z_lhs[i];
        concat[EMBED_DIM + i] = z_rhs[i];
        concat[2 * EMBED_DIM + i] = z_lhs[i] - z_rhs[i];
        concat[3 * EMBED_DIM + i] = z_lhs[i] * z_rhs[i];
    }
    concat
}

/// `ln(1 + n)` — the same formula
/// [`super::linear::LinearWeights::logit`] applies to the same three counts,
/// so the two arms' shared scalar features are the same quantities and not
/// merely the same idea. (`libm::logf` rather than `f32::ln` because this
/// module computes every transcendental through `libm`; the two agree to
/// well inside the tolerance any comparison here is stated at, and nothing
/// cross-crate compares these two spellings against each other — the skew
/// test compares this crate's forward pass against itself through a
/// checkpoint.)
#[inline]
fn ln_1p_count(n: usize) -> f32 {
    logf(n as f32 + 1.0)
}

/// Concatenated rule features: `[z_LHS | z_RHS | z_LHS-z_RHS | z_LHS*z_RHS]` (4 × `EMBED_DIM`).
pub(crate) const RULE_CONCAT_DIM: usize = 4 * EMBED_DIM;

/// The saturation head's own weights: mask MLP, bilinear interaction, rule
/// projection, the candidate-local tower that feeds them, and the trunk the
/// tower routes through.
///
/// These weights are untrained noise until Phase 3 gives them a training
/// loop. The trunk used to be shared with the extraction head's expression
/// tower; that head's shape is gone (deleted 2026-09-01; its denotation is
/// kept, see docs/compiler/2026-09-01-schedule-cost-model-denotation.md), so
/// the trunk is this head's own. The only thing still shared across the
/// crate is [`crate::search::nnue::factored::OpEmbeddings`].
#[derive(Clone)]
pub(crate) struct SaturationHead {
    /// Mask MLP layer 1 weights: embed (32) → hidden (16).
    mask_mlp_w1: [[f32; MLP_HIDDEN]; MASK_INPUT_DIM],
    /// Mask MLP layer 1 bias.
    mask_mlp_b1: [f32; MLP_HIDDEN],
    /// Mask MLP layer 2 weights: hidden (16) → mask_features (32).
    mask_mlp_w2: [[f32; EMBED_DIM]; MLP_HIDDEN],
    /// Mask MLP layer 2 bias.
    mask_mlp_b2: [f32; EMBED_DIM],

    /// Rule projection weights: [`RULE_CONCAT_DIM`] x `EMBED_DIM`. Projects the
    /// 4-way LHS/RHS concatenation to a rule embedding.
    rule_proj_w: [[f32; EMBED_DIM]; RULE_CONCAT_DIM],
    /// Rule projection bias.
    rule_proj_b: [f32; EMBED_DIM],

    /// Bilinear interaction matrix: `mask_features @ interaction @ rule_embed`.
    interaction: [[f32; EMBED_DIM]; EMBED_DIM],
    /// Learned bias projection: per-rule bias via `dot(mask_bias_proj, rule_embed)`.
    mask_bias_proj: [f32; EMBED_DIM],

    /// Candidate-local tower weights (design doc §4, the v2 contract's actual
    /// scoring path): [`CANDIDATE_INPUT_DIM`] x `HIDDEN_DIM`.
    candidate_w1: [[f32; HIDDEN_DIM]; CANDIDATE_INPUT_DIM],
    /// Candidate tower biases.
    candidate_b1: [f32; HIDDEN_DIM],
    /// Candidate → embed projection weights: `HIDDEN_DIM` x `EMBED_DIM`.
    candidate_proj_w: [[f32; EMBED_DIM]; HIDDEN_DIM],
    /// Candidate → embed projection bias.
    candidate_proj_b: [f32; EMBED_DIM],

    /// Trunk weights: `HIDDEN_DIM` x `HIDDEN_DIM`, applied (with ReLU) to the
    /// candidate tower's hidden state before projection. Initialized
    /// near-identity so it preserves tower signal until training pulls it
    /// away.
    trunk_w: [[f32; HIDDEN_DIM]; HIDDEN_DIM],
    /// Trunk biases.
    trunk_b: [f32; HIDDEN_DIM],
}

impl Default for SaturationHead {
    fn default() -> Self {
        Self::new()
    }
}

impl SaturationHead {
    /// Zero-initialized saturation head.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            mask_mlp_w1: [[0.0; MLP_HIDDEN]; MASK_INPUT_DIM],
            mask_mlp_b1: [0.0; MLP_HIDDEN],
            mask_mlp_w2: [[0.0; EMBED_DIM]; MLP_HIDDEN],
            mask_mlp_b2: [0.0; EMBED_DIM],
            rule_proj_w: [[0.0; EMBED_DIM]; RULE_CONCAT_DIM],
            rule_proj_b: [0.0; EMBED_DIM],
            interaction: [[0.0; EMBED_DIM]; EMBED_DIM],
            mask_bias_proj: [0.0; EMBED_DIM],
            candidate_w1: [[0.0; HIDDEN_DIM]; CANDIDATE_INPUT_DIM],
            candidate_b1: [0.0; HIDDEN_DIM],
            candidate_proj_w: [[0.0; EMBED_DIM]; HIDDEN_DIM],
            candidate_proj_b: [0.0; EMBED_DIM],
            trunk_w: [[0.0; HIDDEN_DIM]; HIDDEN_DIM],
            trunk_b: [0.0; HIDDEN_DIM],
        }
    }

    /// Randomize all saturation-head weights (mask MLP, rule proj,
    /// interaction, candidate tower, trunk). Does not touch the op
    /// embeddings — those live on
    /// [`OpEmbeddings`] and have their
    /// own `randomize`.
    pub(crate) fn randomize(&mut self, seed: u64) {
        let mut rng_state = seed.wrapping_add(54321);

        let mut next_f32 = || {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng_state >> 33) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
        };

        // He initialization scales
        let scale_mask_input = sqrtf(2.0 / MASK_INPUT_DIM as f32);
        let scale_hidden = sqrtf(2.0 / MLP_HIDDEN as f32);
        let scale_concat = sqrtf(2.0 / RULE_CONCAT_DIM as f32);
        let scale_candidate = sqrtf(2.0 / CANDIDATE_INPUT_DIM as f32);
        let scale_proj = sqrtf(2.0 / HIDDEN_DIM as f32);

        // Mask MLP: MASK_INPUT_DIM → MLP_HIDDEN → EMBED_DIM
        for w in self.mask_mlp_w1.as_flattened_mut() {
            *w = next_f32() * scale_mask_input;
        }
        for b in &mut self.mask_mlp_b1 {
            *b = next_f32().abs() * 0.1;
        }
        for w in self.mask_mlp_w2.as_flattened_mut() {
            *w = next_f32() * scale_hidden;
        }
        self.mask_mlp_b2.fill(0.0);

        // Rule Projection: RULE_CONCAT_DIM → EMBED_DIM
        for w in self.rule_proj_w.as_flattened_mut() {
            *w = next_f32() * scale_concat;
        }
        self.rule_proj_b.fill(0.0);

        // Interaction matrix: start near identity
        for (i, row) in self.interaction.iter_mut().enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                *w = if i == j { 1.0 } else { next_f32() * 0.1 };
            }
        }

        // Bias projection: neutral
        self.mask_bias_proj.fill(0.0);

        // Candidate tower: CANDIDATE_INPUT_DIM → HIDDEN_DIM
        for w in self.candidate_w1.as_flattened_mut() {
            *w = next_f32() * scale_candidate;
        }
        for b in &mut self.candidate_b1 {
            *b = next_f32().abs() * 0.1;
        }

        // Candidate projection: HIDDEN_DIM → EMBED_DIM
        for w in self.candidate_proj_w.as_flattened_mut() {
            *w = next_f32() * scale_proj;
        }
        for b in &mut self.candidate_proj_b {
            *b = next_f32().abs() * 0.1;
        }

        // Trunk: identity + small noise (near-identity preserves tower signal).
        for (i, row) in self.trunk_w.iter_mut().enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                *w = if i == j { 1.0 } else { 0.0 } + next_f32() * 0.01;
            }
        }
        self.trunk_b.fill(0.0);
    }

    /// Apply the trunk: `HIDDEN_DIM -> HIDDEN_DIM` with ReLU.
    #[inline]
    fn apply_trunk(&self, tower_output: &[f32; HIDDEN_DIM]) -> [f32; HIDDEN_DIM] {
        let mut out = self.trunk_b;
        for (&t, row) in tower_output.iter().zip(&self.trunk_w) {
            for (o, &w) in out.iter_mut().zip(row) {
                *o += t * w;
            }
        }
        for h in &mut out {
            *h = h.max(0.0);
        }
        out
    }

    /// Compute mask features from a candidate embedding for bilinear scoring.
    ///
    /// MLP: `MASK_INPUT_DIM` → `MLP_HIDDEN` (ReLU) → `EMBED_DIM`.
    #[inline]
    pub(crate) fn compute_mask_features(&self, embed: &[f32; EMBED_DIM]) -> [f32; EMBED_DIM] {
        let mut h = self.mask_mlp_b1;
        for (&e, row) in embed.iter().zip(&self.mask_mlp_w1) {
            for (h, &w) in h.iter_mut().zip(row) {
                *h += e * w;
            }
        }
        for h in &mut h {
            *h = h.max(0.0);
        }

        let mut out = self.mask_mlp_b2;
        for (&h, row) in h.iter().zip(&self.mask_mlp_w2) {
            for (o, &w) in out.iter_mut().zip(row) {
                *o += h * w;
            }
        }
        out
    }

    /// Candidate-local forward pass (design doc §4 — this is the v2
    /// [`super::SaturationGuide`] contract's actual scoring path): the match's
    /// one-hop neighborhood ops, bag-of-embeddings pooled (`1/sqrt(n)` scaled
    /// to prevent variance explosion from summing `n` embeddings), plus the
    /// candidate scalar features, then routed through the trunk.
    ///
    /// `embeddings` are the op embeddings the neighborhood is pooled in.
    #[inline]
    pub(crate) fn forward_candidate(
        &self,
        embeddings: &OpEmbeddings,
        candidate: &CandidateSummary,
    ) -> [f32; HIDDEN_DIM] {
        let input = candidate_input(embeddings, candidate);
        let mut hidden = self.candidate_b1;
        for (i, &v) in input.iter().enumerate() {
            for (j, h) in hidden.iter_mut().enumerate() {
                *h += v * self.candidate_w1[i][j];
            }
        }
        for h in &mut hidden {
            *h = h.max(0.0);
        }
        self.apply_trunk(&hidden)
    }

    /// Project candidate hidden to candidate embedding (`EMBED_DIM`) via
    /// `candidate_proj_w`/`candidate_proj_b`.
    #[inline]
    pub(crate) fn compute_candidate_embed(&self, hidden: &[f32; HIDDEN_DIM]) -> [f32; EMBED_DIM] {
        let mut embed = self.candidate_proj_b;
        for (&h, row) in hidden.iter().zip(&self.candidate_proj_w) {
            for (e, &w) in embed.iter_mut().zip(row) {
                *e += h * w;
            }
        }
        embed
    }

    /// Score one candidate (design doc §4's actual v2 scoring path):
    /// `forward_candidate -> compute_candidate_embed -> compute_mask_features
    /// -> bilinear_score`. [`super::SaturationGuide::score_candidates`] calls this once
    /// per candidate in its batch — see that impl for the batching contract.
    #[must_use]
    pub(crate) fn score_candidate(
        &self,
        embeddings: &OpEmbeddings,
        candidate: &CandidateSummary,
    ) -> f32 {
        let hidden = self.forward_candidate(embeddings, candidate);
        let embed = self.compute_candidate_embed(&hidden);
        let mask_features = self.compute_mask_features(&embed);
        self.bilinear_score(&mask_features, &candidate.rule_embed)
    }

    /// Encode a rule from the embeddings of its two sides.
    ///
    /// 4-way concatenation `[z_LHS | z_RHS | z_LHS-z_RHS | z_LHS*z_RHS]`
    /// projected to `EMBED_DIM`: what the rule MATCHES, what it PRODUCES,
    /// what CHANGED, what is SHARED. The tower that used to produce `z_lhs`
    /// / `z_rhs` from arena templates was the extraction head's expression
    /// tower and left with it; the candidate-context design supplies side
    /// embeddings from its own tower.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn encode_rule(
        &self,
        z_lhs: &[f32; EMBED_DIM],
        z_rhs: &[f32; EMBED_DIM],
    ) -> [f32; EMBED_DIM] {
        self.project_rule(&rule_concat(z_lhs, z_rhs))
    }

    /// Project an already-built rule concatenation (see [`rule_concat`]) to
    /// an `EMBED_DIM` rule embedding.
    ///
    /// Split out of `encode_rule` because training needs the
    /// concatenation itself — it is the input the `rule_proj` gradient is
    /// taken against — and recomputing it in the backward pass from the two
    /// side embeddings would be a second definition of the layout, i.e. a
    /// place for the forward's lane order and the backward's to drift apart.
    #[must_use]
    pub(crate) fn project_rule(&self, concat: &[f32; RULE_CONCAT_DIM]) -> [f32; EMBED_DIM] {
        let mut out = self.rule_proj_b;
        for (&c, row) in concat.iter().zip(&self.rule_proj_w) {
            for (o, &w) in out.iter_mut().zip(row) {
                *o += c * w;
            }
        }
        out
    }

    /// Bilinear score: `mask_features @ interaction @ rule_embed + bias`.
    #[inline]
    #[must_use]
    pub(crate) fn bilinear_score(
        &self,
        mask_features: &[f32; EMBED_DIM],
        rule_embed: &[f32; EMBED_DIM],
    ) -> f32 {
        let mut transformed = [0.0f32; EMBED_DIM];
        for (&m, row) in mask_features.iter().zip(&self.interaction) {
            for (t, &w) in transformed.iter_mut().zip(row) {
                *t += m * w;
            }
        }

        let mut score = 0.0f32;
        for k in 0..EMBED_DIM {
            score += (transformed[k] + self.mask_bias_proj[k]) * rule_embed[k];
        }
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::rules::RuleId;
    use crate::search::nnue::factored::{OpEmbeddings, OpKind};

    /// A [`CandidateSummary`] for the tower tests: the three fields the
    /// candidate tower reads past the neighborhood/budget pair are pinned to
    /// zero here so a test that means to vary one varies exactly one.
    fn summary(
        neighborhood_ops: &[OpKind],
        budget_fraction: f32,
        rule_embed: [f32; EMBED_DIM],
    ) -> CandidateSummary {
        CandidateSummary {
            rule_embed,
            neighborhood_ops: neighborhood_ops.to_vec(),
            budget_fraction,
            rule: RuleId::from_label("tower-test"),
            match_class_node_count: 0,
            expr_node_count: 0,
        }
    }

    #[test]
    fn bilinear_score_should_match_manual_computation_for_all_ones_vectors() {
        let head = SaturationHead::new();
        let mut randomized = head.clone();
        randomized.randomize(42);

        let mask_features = [1.0f32; EMBED_DIM];
        let rule_embed = [1.0f32; EMBED_DIM];

        let score = randomized.bilinear_score(&mask_features, &rule_embed);
        assert!(score.is_finite(), "Bilinear score should be finite");

        // Manual verification: score = dot(mask @ interaction + bias_proj, rule)
        // With all-ones vectors: sum of interaction matrix + sum of bias_proj
        let mut expected = 0.0f32;
        for w in randomized.interaction.as_flattened() {
            expected += w;
        }
        for b in &randomized.mask_bias_proj {
            expected += b;
        }
        assert!(
            (score - expected).abs() < 1e-4,
            "Bilinear computation mismatch: got {}, expected {}",
            score,
            expected
        );
    }

    #[test]
    fn randomize_should_be_deterministic_and_finite_with_a_near_identity_diagonal() {
        let mut a = SaturationHead::new();
        a.randomize(42);
        let mut b = SaturationHead::new();
        b.randomize(42);

        for i in 0..EMBED_DIM {
            for j in 0..EMBED_DIM {
                assert!(
                    (a.interaction[i][j] - b.interaction[i][j]).abs() < 1e-9,
                    "randomize(seed) must be deterministic"
                );
                assert!(a.interaction[i][j].is_finite());
            }
        }
        // Interaction matrix should be near identity diagonal.
        for (i, row) in a.interaction.iter().enumerate() {
            assert!(
                (row[i] - 1.0).abs() < 0.5,
                "Diagonal of interaction should be near 1.0"
            );
        }
    }

    #[test]
    fn encode_rule_should_be_deterministic_and_order_sensitive() {
        let mut head = SaturationHead::new();
        head.randomize(3);
        let (z_lhs, z_rhs) = sample_rule_embeddings();

        let e1 = head.encode_rule(&z_lhs, &z_rhs);
        let e2 = head.encode_rule(&z_lhs, &z_rhs);
        let swapped = head.encode_rule(&z_rhs, &z_lhs);
        for i in 0..EMBED_DIM {
            assert!((e1[i] - e2[i]).abs() < 1e-6, "must be deterministic");
            assert!(e1[i].is_finite());
        }
        // The difference block flips sign under a swap, so a rule and its
        // reverse must not encode identically.
        assert!(
            e1.iter()
                .zip(swapped.iter())
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "swapping LHS/RHS must change the encoding"
        );
    }

    #[test]
    fn randomize_should_leave_the_trunk_near_identity() {
        let mut head = SaturationHead::new();
        head.randomize(42);
        for i in 0..HIDDEN_DIM {
            assert!(
                (head.trunk_w[i][i] - 1.0).abs() < 0.05,
                "trunk diagonal near 1.0"
            );
            for (j, w) in head.trunk_w[i].iter().enumerate() {
                if i != j {
                    assert!(w.abs() < 0.05, "trunk off-diagonal near 0.0");
                }
            }
            assert_eq!(head.trunk_b[i], 0.0);
        }
    }

    /// A zero head whose trunk is the identity (zero bias, identity weight
    /// matrix). `apply_trunk` then returns its input unchanged for any
    /// non-negative vector, letting `forward_candidate` tests assert an exact
    /// pre-trunk hidden value without also having to hand-verify the trunk.
    fn identity_trunk_head() -> SaturationHead {
        let mut head = SaturationHead::new();
        for (i, row) in head.trunk_w.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        head
    }

    #[test]
    fn compute_mask_features_should_match_a_hand_computed_value_for_constant_inputs() {
        let mut head = SaturationHead::new();
        head.mask_mlp_b1 = [1.0; MLP_HIDDEN];
        head.mask_mlp_w1 = [[4.0; MLP_HIDDEN]; MASK_INPUT_DIM];
        head.mask_mlp_b2 = [5.0; EMBED_DIM];
        head.mask_mlp_w2 = [[3.0; EMBED_DIM]; MLP_HIDDEN];
        let embed = [2.0f32; EMBED_DIM];

        let out = head.compute_mask_features(&embed);

        // h[j] = 1.0 + 32 * (2.0 * 4.0) = 257.0 (positive, ReLU is a no-op)
        let hidden_val = 1.0 + MASK_INPUT_DIM as f32 * (2.0 * 4.0);
        assert!(
            hidden_val > 0.0,
            "fixture must stay in the ReLU's positive branch"
        );
        // out[k] = 5.0 + 16 * (257.0 * 3.0)
        let expected = 5.0 + MLP_HIDDEN as f32 * (hidden_val * 3.0);
        for (k, &o) in out.iter().enumerate() {
            assert!(
                (o - expected).abs() < 1e-1,
                "out[{k}]: got {o}, expected {expected}"
            );
        }
    }

    #[test]
    fn bilinear_score_should_respond_to_bias_addition_and_rule_embed_scaling() {
        let mut head = SaturationHead::new();
        head.interaction = [[1.0; EMBED_DIM]; EMBED_DIM];
        head.mask_bias_proj = [3.0; EMBED_DIM];
        let mask_features = [1.0f32; EMBED_DIM];
        let rule_embed = [2.0f32; EMBED_DIM];

        let score = head.bilinear_score(&mask_features, &rule_embed);

        // transformed[k] = sum_i mask_features[i] * interaction[i][k] = 32.0
        // score = sum_k (transformed[k] + bias[k]) * rule_embed[k]
        //       = 32 * ((32.0 + 3.0) * 2.0)
        let transformed = EMBED_DIM as f32;
        let expected = EMBED_DIM as f32 * ((transformed + 3.0) * 2.0);
        assert!(
            (score - expected).abs() < 1e-2,
            "got {score}, expected {expected}"
        );
    }

    /// Two distinct, non-degenerate side embeddings: ramps of opposite slope
    /// so every concat block (sum-like, difference, product) is nonzero and
    /// distinguishable lane by lane.
    fn sample_rule_embeddings() -> ([f32; EMBED_DIM], [f32; EMBED_DIM]) {
        let mut z_lhs = [0.0f32; EMBED_DIM];
        let mut z_rhs = [0.0f32; EMBED_DIM];
        for k in 0..EMBED_DIM {
            z_lhs[k] = 0.1 * (k as f32 + 1.0);
            z_rhs[k] = 0.5 - 0.03 * k as f32;
        }
        (z_lhs, z_rhs)
    }

    /// A `SaturationHead` whose `rule_proj_w` is a "selector": projecting
    /// picks out `concat[block_start + k]` (scaled by `weight`) as output `k`,
    /// with every other row zeroed. Lets a concat-block test read that block
    /// straight out of `encode_rule`'s output without disturbing
    /// the other three blocks (a real `RULE_CONCAT_DIM x EMBED_DIM` matrix
    /// would mix them all together).
    fn concat_block_selector(block_start: usize, weight: f32) -> SaturationHead {
        let mut head = SaturationHead::new();
        for k in 0..EMBED_DIM {
            head.rule_proj_w[block_start + k][k] = weight;
        }
        head
    }

    #[test]
    fn encode_rule_should_place_the_lhs_embedding_at_the_first_concat_block() {
        let (z_lhs, z_rhs) = sample_rule_embeddings();

        let head = concat_block_selector(0, 2.0);
        let out = head.encode_rule(&z_lhs, &z_rhs);

        for k in 0..EMBED_DIM {
            let expected = 2.0 * z_lhs[k];
            assert!(
                (out[k] - expected).abs() < 1e-3,
                "block1[{k}]: got {}, expected {expected}",
                out[k]
            );
        }
    }

    #[test]
    fn encode_rule_should_place_the_rhs_embedding_at_the_second_concat_block() {
        let (z_lhs, z_rhs) = sample_rule_embeddings();

        let head = concat_block_selector(EMBED_DIM, 2.0);
        let out = head.encode_rule(&z_lhs, &z_rhs);

        for k in 0..EMBED_DIM {
            let expected = 2.0 * z_rhs[k];
            assert!(
                (out[k] - expected).abs() < 1e-3,
                "block2[{k}]: got {}, expected {expected}",
                out[k]
            );
        }
    }

    #[test]
    fn encode_rule_should_place_the_elementwise_difference_at_the_third_concat_block() {
        let (z_lhs, z_rhs) = sample_rule_embeddings();

        let head = concat_block_selector(2 * EMBED_DIM, 2.0);
        let out = head.encode_rule(&z_lhs, &z_rhs);

        for k in 0..EMBED_DIM {
            let expected = 2.0 * (z_lhs[k] - z_rhs[k]);
            assert!(
                (out[k] - expected).abs() < 1e-3,
                "block3[{k}]: got {}, expected {expected}",
                out[k]
            );
        }
    }

    #[test]
    fn encode_rule_should_place_the_elementwise_product_at_the_fourth_concat_block() {
        let (z_lhs, z_rhs) = sample_rule_embeddings();

        let head = concat_block_selector(3 * EMBED_DIM, 2.0);
        let out = head.encode_rule(&z_lhs, &z_rhs);

        for k in 0..EMBED_DIM {
            let expected = 2.0 * (z_lhs[k] * z_rhs[k]);
            assert!(
                (out[k] - expected).abs() < 1e-3,
                "block4[{k}]: got {}, expected {expected}",
                out[k]
            );
        }
    }

    #[test]
    fn randomize_should_match_a_hand_recomputed_he_initialization_reference() {
        let seed = 99u64;
        let mut head = SaturationHead::new();
        head.randomize(seed);

        // Independent reference re-implementation of the same LCG stepping and
        // He-init formulas, kept out of `SaturationHead::randomize` on
        // purpose: an operator mutation there (RNG update, a scale formula, or
        // a `next_f32() * scale` use site) shows up here as a numeric
        // mismatch instead of hiding behind an `is_finite()`/determinism-only
        // check.
        let mut rng_state = seed.wrapping_add(54321);
        let mut next_f32 = || {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng_state >> 33) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
        };

        let scale_mask_input = sqrtf(2.0 / MASK_INPUT_DIM as f32);
        let scale_hidden = sqrtf(2.0 / MLP_HIDDEN as f32);
        let scale_concat = sqrtf(2.0 / RULE_CONCAT_DIM as f32);
        let scale_candidate = sqrtf(2.0 / CANDIDATE_INPUT_DIM as f32);
        let scale_proj = sqrtf(2.0 / HIDDEN_DIM as f32);

        let mut exp_mask_mlp_w1 = [[0.0f32; MLP_HIDDEN]; MASK_INPUT_DIM];
        for w in exp_mask_mlp_w1.iter_mut().flatten() {
            *w = next_f32() * scale_mask_input;
        }
        let mut exp_mask_mlp_b1 = [0.0f32; MLP_HIDDEN];
        for b in &mut exp_mask_mlp_b1 {
            *b = next_f32().abs() * 0.1;
        }
        let mut exp_mask_mlp_w2 = [[0.0f32; EMBED_DIM]; MLP_HIDDEN];
        for w in exp_mask_mlp_w2.iter_mut().flatten() {
            *w = next_f32() * scale_hidden;
        }
        // mask_mlp_b2 is set to a literal 0.0 in `randomize` — no RNG consumed.

        let mut exp_rule_proj_w = [[0.0f32; EMBED_DIM]; RULE_CONCAT_DIM];
        for w in exp_rule_proj_w.iter_mut().flatten() {
            *w = next_f32() * scale_concat;
        }
        // rule_proj_b: literal 0.0, no RNG consumed.

        let mut exp_interaction = [[0.0f32; EMBED_DIM]; EMBED_DIM];
        for (i, row) in exp_interaction.iter_mut().enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                *w = if i == j { 1.0 } else { next_f32() * 0.1 };
            }
        }
        // mask_bias_proj: literal 0.0, no RNG consumed.

        let mut exp_candidate_w1 = [[0.0f32; HIDDEN_DIM]; CANDIDATE_INPUT_DIM];
        for w in exp_candidate_w1.iter_mut().flatten() {
            *w = next_f32() * scale_candidate;
        }
        let mut exp_candidate_b1 = [0.0f32; HIDDEN_DIM];
        for b in &mut exp_candidate_b1 {
            *b = next_f32().abs() * 0.1;
        }
        let mut exp_candidate_proj_w = [[0.0f32; EMBED_DIM]; HIDDEN_DIM];
        for w in exp_candidate_proj_w.iter_mut().flatten() {
            *w = next_f32() * scale_proj;
        }
        let mut exp_candidate_proj_b = [0.0f32; EMBED_DIM];
        for b in &mut exp_candidate_proj_b {
            *b = next_f32().abs() * 0.1;
        }

        assert_matrix_close("mask_mlp_w1", &head.mask_mlp_w1, &exp_mask_mlp_w1);
        assert_vector_close("mask_mlp_b1", &head.mask_mlp_b1, &exp_mask_mlp_b1);
        assert_matrix_close("mask_mlp_w2", &head.mask_mlp_w2, &exp_mask_mlp_w2);
        // The three arrays `randomize` leaves at a literal 0.0. Asserted rather
        // than merely noted above: without these, `randomize` could start
        // writing a nonzero literal into any of them, or consume RNG while
        // populating them, and every other assertion here would still pass —
        // the reference stream would simply shift in lockstep.
        assert_vector_close("mask_mlp_b2", &head.mask_mlp_b2, &[0.0; EMBED_DIM]);

        assert_matrix_close("rule_proj_w", &head.rule_proj_w, &exp_rule_proj_w);
        assert_vector_close("rule_proj_b", &head.rule_proj_b, &[0.0; EMBED_DIM]);
        assert_matrix_close("interaction", &head.interaction, &exp_interaction);
        assert_vector_close("mask_bias_proj", &head.mask_bias_proj, &[0.0; EMBED_DIM]);
        assert_matrix_close("candidate_w1", &head.candidate_w1, &exp_candidate_w1);
        assert_vector_close("candidate_b1", &head.candidate_b1, &exp_candidate_b1);
        assert_matrix_close(
            "candidate_proj_w",
            &head.candidate_proj_w,
            &exp_candidate_proj_w,
        );
        assert_vector_close(
            "candidate_proj_b",
            &head.candidate_proj_b,
            &exp_candidate_proj_b,
        );
    }

    /// Every entry of `got` within the fixture tolerance of `want`.
    fn assert_matrix_close<const R: usize, const C: usize>(
        name: &str,
        got: &[[f32; C]; R],
        want: &[[f32; C]; R],
    ) {
        for (i, (got_row, want_row)) in got.iter().zip(want).enumerate() {
            for (j, (&g, &w)) in got_row.iter().zip(want_row).enumerate() {
                assert!(
                    (g - w).abs() < 1e-6,
                    "{name}[{i}][{j}]: got {g}, expected {w}"
                );
            }
        }
    }

    /// Every entry of `got` within the fixture tolerance of `want`.
    fn assert_vector_close<const N: usize>(name: &str, got: &[f32; N], want: &[f32; N]) {
        for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1e-6, "{name}[{k}]: got {g}, expected {w}");
        }
    }

    // ── Index and orientation pinning ────────────────────────────────────
    //
    // The exact-value tests above use uniform fixtures, which pin arithmetic
    // but not indexing: when every input and weight is the same number,
    // reading row 0, column 0, or the transpose gives the same answer. Each
    // test below makes exactly one (index, index) pair live, with no index
    // equal to zero, so a substituted index reads a zero and collapses the
    // result.

    #[test]
    fn compute_mask_features_should_index_both_mlp_layers_by_lane_and_column() {
        const IN: usize = 2;
        const MID: usize = 4;
        const OUT: usize = 7;

        let mut head = SaturationHead::new();
        head.mask_mlp_w1[IN][MID] = 3.0;
        head.mask_mlp_w2[MID][OUT] = 5.0;

        let mut embed = [0.0f32; EMBED_DIM];
        embed[IN] = 2.0;

        // Layer 1: h[MID] = 2*3 = 6, every other hidden lane 0 (and the ReLU
        // leaves both alone). Layer 2: out[OUT] = 6*5 = 30.
        let out = head.compute_mask_features(&embed);

        for (k, &v) in out.iter().enumerate() {
            let want = if k == OUT { 30.0 } else { 0.0 };
            assert!(
                (v - want).abs() < 1e-6,
                "out[{k}]: got {v}, expected {want}"
            );
        }
    }

    #[test]
    fn bilinear_score_should_respect_the_interaction_orientation_and_the_bias_lane() {
        // `transformed[j] += mask_features[i] * interaction[i][j]`, so with a
        // single off-diagonal entry live the transpose sends the mass to a
        // different lane than the rule embedding reads.
        const ROW: usize = 2;
        const COL: usize = 5;

        let mut head = SaturationHead::new();
        head.interaction[ROW][COL] = 1.0;
        head.mask_bias_proj[COL] = 7.0;

        let mut mask_features = [0.0f32; EMBED_DIM];
        mask_features[ROW] = 1.0;
        let mut rule_embed = [0.0f32; EMBED_DIM];
        rule_embed[COL] = 1.0;

        // transformed[COL] = 1, plus the bias lane 7, times rule_embed[COL].
        // Transposing the interaction puts the 1 on lane ROW instead, which
        // rule_embed does not read, leaving 7. Reading `mask_bias_proj[0]`
        // instead of `[k]` drops the 7, leaving 1.
        let score = head.bilinear_score(&mask_features, &rule_embed);
        assert!(
            (score - 8.0).abs() < 1e-6,
            "score: got {score}, expected 8.0"
        );
    }

    #[test]
    fn encode_rule_should_start_the_projection_from_the_rule_bias() {
        // Every selector fixture above leaves `rule_proj_b` at zero, and
        // `randomize` deliberately zeroes it too, so replacing
        // `let mut out = self.rule_proj_b` with an all-zero array is
        // invisible everywhere else. Zero the projection weights and give the
        // bias distinct lanes: the output is then exactly the bias.
        let (z_lhs, z_rhs) = sample_rule_embeddings();

        let mut head = SaturationHead::new();
        for (k, b) in head.rule_proj_b.iter_mut().enumerate() {
            *b = k as f32 + 1.0;
        }

        let out = head.encode_rule(&z_lhs, &z_rhs);

        for (k, &v) in out.iter().enumerate() {
            let want = k as f32 + 1.0;
            assert!(
                (v - want).abs() < 1e-4,
                "out[{k}]: got {v}, expected {want}"
            );
        }
    }

    // ========================================================================
    // Candidate-local tower (design doc §4, v2 SaturationGuide contract)
    // ========================================================================

    #[test]
    fn forward_candidate_should_be_finite_for_an_empty_neighborhood() {
        let emb = OpEmbeddings::new_random(42);
        let mut head = SaturationHead::new();
        head.randomize(1);

        let hidden = head.forward_candidate(&emb, &summary(&[], 0.0, [0.0; EMBED_DIM]));
        assert!(hidden.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn forward_candidate_should_use_a_scale_of_one_when_the_neighborhood_is_empty() {
        // An empty neighborhood must not divide by `sqrtf(0)` (= inf/NaN). With
        // no ops to sum, only the budget_fraction row and bias contribute.
        let emb = OpEmbeddings::new();
        let mut head = identity_trunk_head();
        head.candidate_b1 = [5.0; HIDDEN_DIM];
        head.candidate_w1[ROW_BUDGET_FRACTION] = [2.0; HIDDEN_DIM];

        let hidden = head.forward_candidate(&emb, &summary(&[], 3.0, [0.0; EMBED_DIM]));

        let expected = 5.0 + 3.0 * 2.0;
        for (j, &h) in hidden.iter().enumerate() {
            assert!(
                (h - expected).abs() < 1e-6,
                "hidden[{j}]: got {h}, expected {expected}"
            );
        }
    }

    #[test]
    fn forward_candidate_should_index_the_op_weight_matrix_by_both_lane_and_column() {
        // Sparse fixture: exactly one (K-lane, hidden-column) pair is live, with
        // neither index zero, so a `candidate_w1[0][j]`/`candidate_w1[i][0]`
        // substitution collapses to zero instead of coincidentally matching.
        const LANE: usize = 5;
        const COLUMN: usize = 7;

        let mut emb = OpEmbeddings::new();
        let mut head = identity_trunk_head();
        head.candidate_w1[LANE][COLUMN] = 3.0;

        // A neighborhood of exactly one op whose embedding is all-zero except
        // lane LANE keeps only `candidate_w1[LANE]` live; scale = 1/sqrt(1) = 1.
        const LANE_VAL: f32 = 2.0;
        let mut op_embed = [0.0f32; K];
        op_embed[LANE] = LANE_VAL;
        emb.e[OpKind::Add] = op_embed;

        let hidden = head.forward_candidate(&emb, &summary(&[OpKind::Add], 0.0, [0.0; EMBED_DIM]));

        for (j, &h) in hidden.iter().enumerate() {
            let want = if j == COLUMN { LANE_VAL * 3.0 } else { 0.0 };
            assert!(
                (h - want).abs() < 1e-6,
                "hidden[{j}]: got {h}, expected {want}"
            );
        }
    }

    #[test]
    fn forward_candidate_should_scale_by_one_over_sqrt_of_neighborhood_size() {
        // Identity trunk (so the returned hidden is directly comparable to a
        // hand-computed pre-trunk value) with each op's embedding manually
        // pinned to a known constant vector — `OpEmbeddings::new()`'s
        // embeddings are all-zero (would make every
        // candidate op contribute nothing), and real random embeddings could
        // sum to either sign depending on the seed, which would make the
        // "stay positive" assumption below a coin flip instead of a fact
        // about the code under test.
        let mut emb = OpEmbeddings::new();
        let ops = [OpKind::Add, OpKind::Mul, OpKind::Sub, OpKind::Div];
        for &op in &ops {
            emb.e[op] = [1.0; K];
        }
        let mut head = identity_trunk_head();
        head.candidate_w1[..K].fill([1.0; HIDDEN_DIM]);

        let hidden = head.forward_candidate(&emb, &summary(&ops, 0.0, [0.0; EMBED_DIM]));

        let scale = 1.0 / sqrtf(ops.len() as f32);
        // Each op's embedding sums to K (all-ones, K dims); candidate_w1 rows
        // are all-ones too, so each hidden column accumulates `K * scale`
        // once per op in the neighborhood.
        let expected = ops.len() as f32 * (K as f32) * scale;
        assert!(
            expected > 0.0,
            "fixture must stay in the ReLU's positive branch"
        );
        for (j, &h) in hidden.iter().enumerate() {
            assert!(
                (h - expected).abs() < 1e-2,
                "hidden[{j}]: got {h}, expected {expected}"
            );
        }
    }

    #[test]
    fn compute_candidate_embed_should_index_the_projection_by_both_hidden_lane_and_column() {
        const LANE: usize = 2;
        const COLUMN: usize = 6;

        let mut head = SaturationHead::new();
        head.candidate_proj_w[LANE][COLUMN] = 4.0;
        let mut hidden = [0.0f32; HIDDEN_DIM];
        hidden[LANE] = 3.0;

        let embed = head.compute_candidate_embed(&hidden);

        for (k, &v) in embed.iter().enumerate() {
            let want = if k == COLUMN { 12.0 } else { 0.0 };
            assert!(
                (v - want).abs() < 1e-6,
                "embed[{k}]: got {v}, expected {want}"
            );
        }
    }

    #[test]
    fn score_candidate_should_compose_forward_candidate_embed_and_bilinear_score() {
        let emb = OpEmbeddings::new_random(42);
        let mut head = SaturationHead::new();
        head.randomize(13);

        let neighborhood = [OpKind::Sqrt, OpKind::Neg];
        let rule_embed = [0.3f32; EMBED_DIM];

        let candidate = summary(&neighborhood, 0.4, rule_embed);
        let got = head.score_candidate(&emb, &candidate);

        let hidden = head.forward_candidate(&emb, &candidate);
        let embed = head.compute_candidate_embed(&hidden);
        let mask_features = head.compute_mask_features(&embed);
        let want = head.bilinear_score(&mask_features, &rule_embed);

        assert!(
            (got - want).abs() < 1e-6,
            "score_candidate must be forward_candidate -> compute_candidate_embed \
             -> compute_mask_features -> bilinear_score; got {got}, want {want}"
        );
    }

    #[test]
    fn score_candidate_should_distinguish_different_budget_fractions() {
        let emb = OpEmbeddings::new_random(42);
        let mut head = SaturationHead::new();
        head.randomize(21);
        let neighborhood = [OpKind::Add];
        let rule_embed = [0.5f32; EMBED_DIM];

        let low = head.score_candidate(&emb, &summary(&neighborhood, 0.0, rule_embed));
        let high = head.score_candidate(&emb, &summary(&neighborhood, 1.0, rule_embed));
        assert!(
            (low - high).abs() > 1e-6,
            "distinct budget fractions should score differently: low={low}, high={high}"
        );
    }
}
