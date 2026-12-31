//! # Op embeddings and shared feature constants
//!
//! Operation embeddings ([`OpEmbeddings`]), arena-backed rewrite rule
//! templates ([`RuleTemplates`], [`ArenaRuleTemplates`]), and shared
//! embedding-space constants reused by the saturation Guide
//! (`crate::search::nnue::guide`):
//!
//! - [`OpEmbeddings`]: one dense K-vector per [`OpKind`]. Dimension 0 can be
//!   seeded from the static latency table
//!   ([`OpEmbeddings::init_with_latency_prior`]), so an untrained op already
//!   carries a sane cost prior and the embedding shares a scale with the
//!   table the extractor actually uses.
//!
extern crate alloc;

use alloc::vec::Vec;
use libm::{logf, sqrtf};

use crate::ir::ExprData;
pub use crate::ir::OpKind;
use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::kind::OpMap;
use crate::search::egraph::Rewrite;
use crate::search::egraph::cost::latency_prior_cycles;

// ============================================================================
// Constants
// ============================================================================

/// Embedding dimension per operation.
pub const K: usize = 32;

/// Number of log2-compressed search-resource scalars `nnue::guide`'s graph
/// tower appends to its accumulator (edge count, node count, node budget,
/// epoch budget).
pub const SCALAR_FEATURE_COUNT: usize = 4;

/// Hidden layer size of `nnue::guide`'s graph tower and trunk.
pub const HIDDEN_DIM: usize = 64;

// ============================================================================
// Shared Embedding Constants
// ============================================================================

/// Embedding dimension of the rule/graph embedding space `nnue::guide`'s
/// saturation head scores in (mask MLP output, rule projection).
pub const EMBED_DIM: usize = 32;

/// Hidden dimension for private per-head MLPs.
pub const MLP_HIDDEN: usize = 16;

// ============================================================================
// Rule Templates (LHS/RHS Expression Templates)
// ============================================================================

/// Rule templates: LHS and RHS expressions for each rule.
///
/// Each rule has:
/// - LHS pattern (what it matches), e.g., `A * (B + C)`
/// - RHS pattern (what it produces), e.g., `A*B + A*C`
///
/// The 4-way concatenation captures:
/// - `z_LHS`: what the rule MATCHES (pattern recognition)
/// - `z_RHS`: what it PRODUCES (production prediction)
/// - `z_LHS - z_RHS`: what CHANGED (the delta)
/// - `z_LHS * z_RHS`: what's SHARED (preserved structure)
///
/// Arena-backed rule templates: one [`ArenaRuleTemplate`] per rule index.
///
/// `None` slots are rules that define no structural template (or only one
/// side). Built from the [`Rewrite`] trait via [`RuleTemplates::build`], which
/// reads each rule's LHS/RHS directly into a per-rule [`ExprArena`].
#[derive(Clone, Default)]
pub struct RuleTemplates {
    /// One optional arena-backed template per rule, indexed by rule_idx.
    pub rules: Vec<Option<ArenaRuleTemplate>>,
}

impl RuleTemplates {
    /// Create empty templates.
    #[must_use]
    pub fn new() -> Self {
        Self { rules: Vec::new() }
    }

    /// Create templates for a given number of rules (all `None` initially).
    #[must_use]
    pub fn with_capacity(num_rules: usize) -> Self {
        Self {
            rules: (0..num_rules).map(|_| None).collect(),
        }
    }

    /// Build and store the LHS/RHS template for `rule` at `rule_idx`, reading
    /// them directly from the [`Rewrite`] trait into a per-rule arena.
    ///
    /// Only stored when the rule defines BOTH sides (legacy semantics).
    pub fn build(&mut self, rule_idx: usize, rule: &dyn Rewrite) {
        if rule_idx >= self.rules.len() {
            self.rules.resize_with(rule_idx + 1, || None);
        }
        let tmpl = ArenaRuleTemplate::from_rule(rule);
        if tmpl.lhs.is_some() && tmpl.rhs.is_some() {
            self.rules[rule_idx] = Some(tmpl);
        }
    }

    /// Get the arena-backed template for a rule, if defined.
    #[must_use]
    pub fn get(&self, rule_idx: usize) -> Option<&ArenaRuleTemplate> {
        self.rules.get(rule_idx).and_then(|o| o.as_ref())
    }

    /// Number of rule slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Check if empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Check if a rule has a template defined.
    #[must_use]
    pub fn has_templates(&self, rule_idx: usize) -> bool {
        self.get(rule_idx).is_some()
    }

    /// Returns `true` if any template (LHS or RHS) has `op` as its root op.
    #[must_use]
    pub fn has_root_op(&self, op: OpKind) -> bool {
        self.rules
            .iter()
            .flatten()
            .any(|t| t.lhs_op == Some(op) || t.rhs_op == Some(op))
    }

    /// Build a precomputed O(1) set of root ops appearing in any template.
    #[must_use]
    pub fn root_op_set(&self) -> OpMap<bool> {
        let mut set = OpMap::splat(false);
        for t in self.rules.iter().flatten() {
            if let Some(op) = t.lhs_op {
                set[op] = true;
            }
            if let Some(op) = t.rhs_op {
                set[op] = true;
            }
        }
        set
    }
}

// ============================================================================
// Arena Rule Templates
// ============================================================================

/// A single rule stored as two subtrees inside one shared [`ExprArena`].
///
/// `lhs` and `rhs` are roots inside `arena`. Either may be `None` when the
/// corresponding side was not provided by the rule.
#[derive(Clone)]
pub struct ArenaRuleTemplate {
    /// Shared arena holding both the LHS and RHS subtrees.
    pub arena: ExprArena,
    /// Root of the LHS pattern, or `None`.
    pub lhs: Option<ExprId>,
    /// Root of the RHS pattern, or `None`.
    pub rhs: Option<ExprId>,
    /// Precomputed: LHS root op kind (if LHS is not a bare Var).
    pub lhs_op: Option<OpKind>,
    /// Precomputed: RHS root op kind (if RHS is not a bare Var).
    pub rhs_op: Option<OpKind>,
}

impl ArenaRuleTemplate {
    /// Build the LHS/RHS templates of `rule` directly into a fresh arena.
    #[must_use]
    pub fn from_rule(rule: &dyn Rewrite) -> Self {
        let mut arena = ExprArena::with_capacity(16);
        let lhs = rule.lhs_template(&mut arena);
        let rhs = rule.rhs_template(&mut arena);

        let lhs_op = lhs.and_then(|id| {
            if matches!(*arena.at(id), ExprData::Var(_)) {
                None
            } else {
                Some(arena.at(id).kind())
            }
        });
        let rhs_op = rhs.and_then(|id| {
            if matches!(*arena.at(id), ExprData::Var(_)) {
                None
            } else {
                Some(arena.at(id).kind())
            }
        });

        Self {
            arena,
            lhs,
            rhs,
            lhs_op,
            rhs_op,
        }
    }
}

/// Arena-backed rule template storage for the mask head.
pub struct ArenaRuleTemplates {
    /// One arena-backed template per rule, indexed by rule_idx.
    pub arenas: Vec<ArenaRuleTemplate>,
    /// Precomputed O(1) op-membership set (same semantics as `root_op_set()`).
    pub root_op_set: OpMap<bool>,
}

impl ArenaRuleTemplates {
    /// Convert [`RuleTemplates`] into dense arena form (one entry per rule).
    #[must_use]
    pub fn from_rule_templates(templates: &RuleTemplates) -> Self {
        let mut arenas = Vec::with_capacity(templates.len());
        let mut root_op_set = OpMap::splat(false);

        for slot in &templates.rules {
            let tmpl = match slot {
                Some(t) => t.clone(),
                None => ArenaRuleTemplate {
                    arena: ExprArena::new(),
                    lhs: None,
                    rhs: None,
                    lhs_op: None,
                    rhs_op: None,
                },
            };
            if let Some(op) = tmpl.lhs_op {
                root_op_set[op] = true;
            }
            if let Some(op) = tmpl.rhs_op {
                root_op_set[op] = true;
            }
            arenas.push(tmpl);
        }

        Self {
            arenas,
            root_op_set,
        }
    }

    /// Number of rules.
    #[must_use]
    pub fn len(&self) -> usize {
        self.arenas.len()
    }

    /// `true` if there are no rules.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.arenas.is_empty()
    }
}

// ============================================================================
// Operation Embeddings
// ============================================================================

/// Learned dense embeddings for each operation type.
///
/// Each of the [`OpMap::LEN`] operations gets a K-dimensional embedding
/// vector.
/// These are the primary learned parameters that capture semantic
/// similarity between operations.
#[derive(Clone)]
pub struct OpEmbeddings {
    /// `E[op][i]` = i-th dimension of op's embedding.
    /// Stored as one K-vector per op: `OpMap::LEN * K` = 50 × 32 = 1,600 floats.
    pub e: OpMap<[f32; K]>,
}

impl Default for OpEmbeddings {
    fn default() -> Self {
        Self::new()
    }
}

impl OpEmbeddings {
    /// Create zero-initialized embeddings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            e: OpMap::splat([0.0; K]),
        }
    }

    /// Initialize embeddings with random values using He initialization.
    ///
    /// Scale: sqrt(2/K) for ReLU networks.
    #[must_use]
    pub fn new_random(seed: u64) -> Self {
        let mut embeddings = Self::new();
        embeddings.randomize(seed);
        embeddings
    }

    /// Initialize with latency priors.
    ///
    /// This encodes known operation latencies into dimension 0 of each embedding,
    /// giving the model a strong starting point. Remaining dimensions are small
    /// random values that can learn subtle interactions.
    ///
    /// Scales to any number of ops - just provide latencies for new ops.
    #[must_use]
    pub fn new_with_latency_prior(seed: u64) -> Self {
        let mut embeddings = Self::new();
        embeddings.init_with_latency_prior(seed);
        embeddings
    }

    /// Initialize with latency priors in place.
    ///
    /// Dimension 0 = latency, squashed to `[0, 1]` from the shared
    /// `latency_prior_cycles` cycle table (source of truth, also used by
    /// `egraph::cost::CostModel::latency_prior`) via
    /// `ln(1+cycles) / ln(1+1000)`.
    ///
    /// The squash is logarithmic, not linear: the 2026-08-10 re-measurement
    /// of the cycle table spread real ops across 3..=196 cycles (Pow's
    /// lowered form is 196, not the old 12), so the previous linear `/20`
    /// clamp would pin every op from Rsqrt (21) to Pow (196) at 1.0 —
    /// indistinguishable from each other *and* from Dwrt's prohibitive 1000.
    /// The log curve keeps both ends discriminable: Add 0.23, Sqrt 0.40,
    /// Sin 0.62, Pow 0.77, Dwrt 1.0. Affects fresh initializations only;
    /// trained weight files are untouched.
    pub fn init_with_latency_prior(&mut self, seed: u64) {
        // Dwrt's deliberately-prohibitive 1000-cycle entry maps to exactly
        // 1.0; everything real lands strictly below it.
        const LATENCY_CEILING_CYCLES: f32 = 1000.0;

        let mut rng_state = seed.wrapping_add(1);
        let small_scale = 0.1; // Small noise for other dimensions

        let cycles_of = latency_prior_cycles();
        for op in OpKind::all() {
            // Dimension 0: latency prior, log-squashed from the shared cycle
            // table.
            let cycles = cycles_of[op] as f32;
            let squashed = logf(1.0 + cycles) / logf(1.0 + LATENCY_CEILING_CYCLES);
            self.e[op][0] = squashed.min(1.0);

            // Dimensions 1..K: small random for learning interactions
            for e in &mut self.e[op][1..] {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let uniform = (rng_state >> 33) as f32 / (1u64 << 31) as f32;
                *e = (uniform * 2.0 - 1.0) * small_scale;
            }
        }
    }

    /// Randomize embeddings in place (fully random, no priors).
    pub fn randomize(&mut self, seed: u64) {
        let scale = sqrtf(2.0 / K as f32);
        let mut rng_state = seed.wrapping_add(1);

        for op in OpKind::all() {
            for e in &mut self.e[op] {
                // LCG for no_std compatibility
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);

                // Convert to [-1, 1] and scale
                let uniform = (rng_state >> 33) as f32 / (1u64 << 31) as f32;
                let centered = uniform * 2.0 - 1.0;
                *e = centered * scale;
            }
        }
    }

    /// Get embedding for an operation.
    #[inline]
    #[must_use]
    pub fn get(&self, op: OpKind) -> &[f32; K] {
        &self.e[op]
    }

    /// Total parameter count.
    #[must_use]
    pub const fn param_count() -> usize {
        OpMap::<[f32; K]>::LEN * K
    }
}

// ============================================================================
/// Fraction of materialized nodes in each variance bucket.
#[cfg(test)]
pub(crate) fn variance_histogram(arena: &ExprArena) -> [f32; SCALAR_FEATURE_COUNT] {
    let table = crate::ir::variance::table(arena.dag());
    let total = arena.len() as f32;
    if total == 0.0 {
        return [0.0; SCALAR_FEATURE_COUNT];
    }

    let (mut n_const, mut n_frame, mut n_scanline, mut n_pixel) = (0u32, 0u32, 0u32, 0u32);
    for v in arena.dag().iter().map(|n| table[n]) {
        if v.is_const() {
            n_const += 1;
        } else if v.is_x_invariant() && !v.depends_on_y() {
            n_frame += 1;
        } else if v.is_x_invariant() {
            n_scanline += 1;
        } else {
            n_pixel += 1;
        }
    }
    [
        n_const as f32 / total,
        n_frame as f32 / total,
        n_scanline as f32 / total,
        n_pixel as f32 / total,
    ]
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_prior_init_seeds_dimension_zero_from_the_static_table() {
        let emb = OpEmbeddings::new_with_latency_prior(3);
        let table = latency_prior_cycles();
        let add = emb.get(OpKind::Add)[0];
        let sqrt = emb.get(OpKind::Sqrt)[0];
        assert!(add.is_finite() && sqrt.is_finite());
        assert!(
            (table[OpKind::Sqrt] > table[OpKind::Add]) == (sqrt > add),
            "dimension 0 must order ops the way the latency table does: \
             add={add} (table {}), sqrt={sqrt} (table {})",
            table[OpKind::Add],
            table[OpKind::Sqrt]
        );
    }

    // ========================================================================
    #[test]
    fn variance_histogram_classifies_a_pure_constant_arena_as_all_const() {
        let mut arena = ExprArena::new();
        let root = arena.push_const(2.0);
        let hist = variance_histogram(&arena);
        assert_eq!(hist, [1.0, 0.0, 0.0, 0.0]);
        let _ = root; // arena root; histogram is over every node in `arena`.
    }

    #[test]
    fn variance_histogram_splits_pixel_and_scanline_nodes_correctly() {
        // Add(X, Y): X (var 0) is pixel-varying, Y (var 1) is scanline-
        // uniform, and Add inherits X's dependency so it is pixel-varying
        // too. 2 of 3 nodes pixel, 1 of 3 scanline.
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let _root = arena.push_binary(OpKind::Add, x, y);

        let hist = variance_histogram(&arena);
        assert_eq!(hist[0], 0.0, "no const nodes");
        assert_eq!(hist[1], 0.0, "no frame-uniform nodes (no Z/W)");
        assert!(
            (hist[2] - 1.0 / 3.0).abs() < 1e-6,
            "Y alone is scanline: {hist:?}"
        );
        assert!(
            (hist[3] - 2.0 / 3.0).abs() < 1e-6,
            "X and Add are pixel: {hist:?}"
        );
    }
}
