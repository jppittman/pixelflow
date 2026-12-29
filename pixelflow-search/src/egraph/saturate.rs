//! Budget-limited saturation with instrumentation.
//!
//! This module provides depth-limited saturation for training data generation.
//! The key insight from Stockfish-style training: we want NNUE to predict
//! "what's achievable within budget", not the theoretical optimum.

#[cfg(feature = "native-api")]
use rustc_hash::FxHashMap as HashMap;

use super::decision::{Evaluator, Exploration, Site, Tier, allowance, size};
#[cfg(feature = "native-api")]
use super::graph::{Limits, Saturation, SaturationStop};
#[cfg(feature = "native-api")]
use super::rules::RuleId;

/// Result of a budget-limited saturation run.
///
/// This captures everything needed for training data generation:
/// - How much work was done (iterations, unions)
/// - Whether saturation completed or was cut off
/// - E-graph size before and after
#[derive(Clone, Debug)]
#[cfg(feature = "native-api")]
pub struct SaturationResult {
    /// Number of iterations completed.
    pub iterations: usize,

    /// Total unions performed across all iterations.
    pub total_unions: usize,

    /// Whether saturation completed (no more changes) before budget
    /// exhausted. Exactly `stop == SaturationStop::Quiesced` — the same
    /// decision the loop made, never a second opinion derived from the
    /// counters (`iterations < max_iterations` is true of a class-cap and a
    /// timeout break too).
    pub saturated: bool,

    /// Number of e-classes before saturation.
    pub classes_before: usize,

    /// Number of e-classes after saturation.
    pub classes_after: usize,

    /// Rule match counts by rule name.
    /// Rule match counts, keyed by stable rule identity.
    ///
    /// Was keyed by `Rewrite::name()`, which is a *family* name: all four
    /// `Commutative` instances answered to `"commutative"` and landed in one
    /// bucket, so every per-rule number derived from this map was wrong by
    /// aggregation. [`RuleId`] is per instance.
    pub rule_matches: HashMap<RuleId, usize>,

    /// The rewrite budget that was used.
    pub budget: usize,

    /// The rest of the budget triple this run was given (`budget` is its
    /// `max_iterations`) — recorded on the result so an observer of the run
    /// (the `saturation-telemetry` feature) reads the limits that actually
    /// applied instead of re-deriving them from `node_count`.
    pub max_minted: usize,
    pub hard_timeout: std::time::Duration,

    /// Which condition ended the run — read off `Saturation::saturate_with_limits`'s
    /// own stopping decision, not inferred from the counts above (those can
    /// tie: a class-cap or timeout break can leave `iterations <
    /// max_iterations` exactly like a quiesced run).
    pub stop: SaturationStop,
}

#[cfg(feature = "native-api")]
impl SaturationResult {
    /// Calculate the improvement ratio (how much the e-graph grew).
    #[must_use]
    pub fn growth_ratio(&self) -> f64 {
        if self.classes_before == 0 {
            1.0
        } else {
            self.classes_after as f64 / self.classes_before as f64
        }
    }

    /// Whether the budget was exhausted (saturation was cut off).
    #[must_use]
    pub fn budget_exhausted(&self) -> bool {
        !self.saturated && self.iterations >= self.budget
    }
}

/// Run saturation with a budget limit, returning detailed statistics.
///
/// This is the teacher for Stockfish-style training: it runs full saturation
/// (up to the budget) and records what cost was achievable.
///
/// # Arguments
///
/// * `egraph` - The e-graph to saturate (mutated in place)
/// * `max_iterations` - Maximum number of saturation iterations (rewrite budget)
///
/// # Returns
///
/// A `SaturationResult` containing statistics about the saturation run.
///
/// # Example
///
/// ```
/// use pixelflow_search::egraph::native::{ENode, Optimizer, SaturationStop, saturate_with_budget};
/// use pixelflow_ir::OpKind;
///
/// let mut eg = Optimizer::production().egraph(); // carries the rule set
/// let x = eg.add(ENode::Var(0));
/// let sum = eg.add(ENode::apply(OpKind::Add, &[x, x]));
/// let result = saturate_with_budget(&mut eg, 100);
/// assert_eq!(result.saturated, result.stop == SaturationStop::Quiesced);
/// ```
#[cfg(feature = "native-api")]
pub fn saturate_with_budget(egraph: &mut Saturation, max_iterations: usize) -> SaturationResult {
    saturate_with_full_budget(
        egraph,
        max_iterations,
        10_000,
        std::time::Duration::from_secs(5),
    )
}

/// Run saturation with budget, class, and time limits.
///
/// Unlike `saturate_with_budget`, this gives full control over safety limits.
/// The e-graph stops growing when ANY limit is reached.
#[cfg(feature = "native-api")]
pub fn saturate_with_full_budget(
    egraph: &mut Saturation,
    max_iterations: usize,
    max_minted: usize,
    timeout: std::time::Duration,
) -> SaturationResult {
    let classes_before = egraph.num_classes();
    // The result reports this call's matches, so start from none.
    drop(egraph.take_match_counts());

    // One call drives the entire multi-round run — the loop that decides
    // when to stop (timeout, class limit, or convergence) lives exactly
    // once, in `Saturation::saturate_with_limits`
    // (docs/archive/plans/2026-08-17-cost-model-domain.md, J11). This module
    // previously re-decided the same stopping conditions in a second,
    // hand-rolled outer loop that drove the e-graph one round at a time —
    // the duplicate-loop drift the domain model doc calls out by name.
    let stats = egraph.saturate_with_limits(max_iterations, max_minted, timeout);

    let saturated = stats.stop == SaturationStop::Quiesced;
    let classes_after = egraph.num_classes();
    let rule_matches = egraph.take_match_counts();

    SaturationResult {
        iterations: stats.iterations,
        total_unions: stats.total_unions,
        saturated,
        classes_before,
        classes_after,
        rule_matches,
        budget: max_iterations,
        max_minted,
        hard_timeout: timeout,
        stop: stats.stop,
    }
}

// ============================================================================
// Saturation budget presets — the compile-time policy shared by every caller
// ============================================================================

/// Safety limits for one saturation run, chess-clock style: several
/// independent limits, any one tripping ends the run. This is the policy
/// knob; [`saturate_with_full_budget`] is the mechanism both the AOT macro
/// tier (`pixelflow-compiler`) and the runtime tier
/// ([`crate::runtime::optimize_runtime`]) drive with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaturationConfig {
    /// Rewrite-round budget (each round applies every rule once).
    pub max_iterations: usize,
    /// The most e-class ids the graph may mint (ids are never reclaimed, so
    /// this counts every id ever minted, not the live classes): caps
    /// pathological e-graph blowup.
    pub max_minted: usize,
    /// Rule-application budget — deterministic replacement for wall clock
    /// as a *stopping condition*. See
    /// `docs/archive/plans/2026-09-01-production-budget-determinism.md` for the
    /// calibration (40 applications per e-class of the tier's own class
    /// cap, 1.9x the highest applications-per-class ratio ever observed).
    pub max_applications: u64,
    /// Wall-clock **assertion**, not a budget dimension: exceeding it is a
    /// bug in the budget (or the ceiling), so [`Optimizer::hard_ceiling`]
    /// panics rather than silently truncating and reporting success — which
    /// is what the old `hard_timeout` did when passed into
    /// [`Saturation::saturate_with_limits`]. Named `safety_ceiling` rather than
    /// `hard_timeout` to make that distinction unmissable at every call
    /// site.
    ///
    /// [`Optimizer::hard_ceiling`]: super::optimizer::Optimizer::hard_ceiling
    pub safety_ceiling: std::time::Duration,
}

/// The application budget per e-class of a tier's class cap — 1.9× the
/// highest applications-per-class ratio ever observed at a tier's own cap
/// (docs/archive/plans/2026-09-01-production-budget-determinism.md, "Decision: the
/// application budgets").
pub const APPLICATIONS_PER_CLASS: u64 = 40;

/// The safety ceiling per application of a tier's budget: a floor
/// throughput of 1 application/ms, rounded up by half — 14× below the
/// slowest rate ever measured — so the ceiling is "this budget could not
/// take this long on any machine we would build on" (the same plan,
/// "Decision: the wall-clock safety ceiling"; 20,000 / 80,000 / 200,000
/// applications give the 30 s / 120 s / 300 s it tabulates).
const SAFETY_CEILING_PER_APPLICATION: std::time::Duration = std::time::Duration::from_micros(1_500);

/// Minimum wall-clock safety ceiling for tiny application budgets, so a single
/// OS scheduling preemption or debug-mode call overhead cannot trip the
/// assertion. Matches [`SaturationConfig::compatibility`]; all production
/// presets (30 s / 120 s / 300 s) stay well above it.
const SAFETY_CEILING_FLOOR: std::time::Duration = std::time::Duration::from_millis(500);

/// How many e-classes the classical cap grants per e-class the input
/// **inserts** to — the hash-consed size the e-graph actually holds, which
/// is what the first round of rewrites multiplies. Calibrated on the
/// 2026-09-08 class-cap sweep (`docs/results/2026-09-08-class-cap-sweep.md`):
/// the production rule set's first sweep grows every DejaVu glyph to
/// between 6 and 7 times its inserted size — at 6 per inserted class the
/// same 44 of 95 glyphs stop on the cap inside round 1 as at the flat
/// 5,000, at 7 none do, and 7 and 8 extract identical terms (Σ `dag_cost`
/// −16.7% against the flat cap on both). 8 rather than the measured
/// threshold's 7 buys a held-out font one seventh of headroom over the cliff
/// for a third more compile time on the raised glyphs.
pub const CLASSICAL_CLASSES_PER_INSERTED_CLASS: usize = 8;

/// The classical cap's floor — the flat cap every classical kernel had
/// before 2026-09-08, kept for every kernel whose input does not ask for
/// more (the shaders, the cell grid, the scene kernels).
pub const CLASSICAL_CLASS_FLOOR: usize = 5_000;

/// The classical cap's ceiling: where the input-sized cap stops growing, at
/// 6,250 inserted classes. The application budget there is 2,000,000 and the
/// safety ceiling 3,000 s.
///
/// The value is the one the rule was calibrated under
/// (`docs/results/2026-09-08-class-cap-sweep.md`, whose proportional arms
/// ran with this ceiling; the largest cap they reached was 31,952). From
/// #1229 until 2026-09-29 it was pinned at the floor, which switched the
/// rule off, because raising `'8'` flipped its discriminant at the waist's
/// tangency. Neither that kernel nor the integrals that followed it exist
/// now: a glyph's coverage is written in closed form and has no
/// discriminant. Today a glyph inserts 154 classes and keeps the floor, as
/// does every kernel core-term builds; what the rule raises is a `text` run
/// of more than a few dozen characters, or a `kernel!` family of more than
/// a few copies.
pub const CLASSICAL_CLASS_CEILING: usize = 50_000;

// The saturation loop clamps every cap to `HARD_MINTED_LIMIT`; a ceiling above
// it would be a cap that silently never applies.
const _: () = assert!(CLASSICAL_CLASS_CEILING <= super::graph::HARD_MINTED_LIMIT);
const _: () = assert!(CLASSICAL_CLASS_FLOOR <= CLASSICAL_CLASS_CEILING);

#[cfg(feature = "native-api")]
impl SaturationConfig {
    /// Trivial expressions (≤10 nodes): minimal budget.
    #[must_use]
    pub fn blitz() -> Self {
        Exploration::DEFAULT.config("blitz", Exploration::DEFAULT.blitz, 0, &Evaluator::LINEAR)
    }

    /// Normal complexity (11-50 nodes): balanced.
    #[must_use]
    pub fn rapid() -> Self {
        Exploration::DEFAULT.config("rapid", Exploration::DEFAULT.rapid, 0, &Evaluator::LINEAR)
    }

    /// Complex expressions (51+ nodes) at the classical **floor**: the flat
    /// 5,000-class cap. Production sizes classical from the input through
    /// [`Self::classical_for`]; this is what that resolves to for any input
    /// of at most 625 inserted classes, and what every offline caller that
    /// names "the classical budget" without an input gets.
    #[must_use]
    pub fn classical() -> Self {
        Self::classical_for(0)
    }

    /// Complex expressions, with the class cap sized by what the input
    /// inserts to: [`CLASSICAL_CLASSES_PER_INSERTED_CLASS`] per inserted
    /// class, never below [`Self::classical`]'s floor nor above
    /// [`CLASSICAL_CLASS_CEILING`]. The application budget and the safety
    /// ceiling scale with it.
    ///
    /// Why the inserted class count and not the size of the tree written
    /// out in full: the chrome scene is a 390,815-node tree that hash-conses
    /// to 465 classes. Sizing by the tree would hand it the ceiling, and at
    /// the ceiling its extraction is 42% dearer (the sweep's chrome rows); by
    /// inserted classes it keeps the floor it had. (An `ExprArena` interns,
    /// so its reachable count is already the hash-consed one.)
    #[must_use]
    pub fn classical_for(inserted_classes: usize) -> Self {
        Exploration::DEFAULT.config(
            "classical",
            Exploration::DEFAULT.classical,
            inserted_classes,
            &Evaluator::LINEAR,
        )
    }

    /// The pre-2026-09 fixed budget — 10,000 e-classes and 500 ms, no
    /// application cap — with the caller's own round count.
    ///
    /// **Not a production preset.** Production sizes its budget from the
    /// expression via [`config_for_node_count`], reached through
    /// [`Optimizer::run`](super::optimizer::Optimizer::run).
    /// This one exists for the non-production call sites that must reproduce
    /// results from before that policy landed — unit tests, the hindsight
    /// labeler, and offline measurement harnesses — so the budget is named
    /// once here instead of the same two magic numbers being re-spelled at
    /// every such site, where they would drift apart the moment one of them
    /// was revised. `max_applications` is `u64::MAX`: an application budget
    /// was never one of the three dimensions this regime bounded, and giving
    /// it a finite value here would silently change what these sites
    /// reproduce.
    ///
    /// The round count stays a parameter because it always was one: the
    /// budget these sites inherited fixed the class cap and the deadline but
    /// let each caller choose how many rewrite rounds it wanted. A site that
    /// needs to vary one of the other two should say so at the call site,
    /// with a reason:
    ///
    /// ```
    /// use pixelflow_search::egraph::native::SaturationConfig;
    /// use std::time::Duration;
    ///
    /// let config = SaturationConfig {
    ///     safety_ceiling: Duration::from_secs(60), // offline: measuring caps, not the machine
    ///     ..SaturationConfig::compatibility(100)
    /// };
    /// assert_eq!(config.max_iterations, 100);
    /// ```
    #[must_use]
    pub fn compatibility(max_iterations: usize) -> Self {
        Self {
            max_iterations,
            max_minted: 10_000,
            max_applications: u64::MAX,
            safety_ceiling: std::time::Duration::from_millis(500),
        }
    }

    /// Run one saturation of `egraph` under this budget's rounds and id cap.
    ///
    /// Reads no clock: the callers are tests and offline harnesses, where a
    /// deadline would make the stop reason a function of machine load.
    /// `safety_ceiling` is not spent here (a harness that wants to assert on
    /// elapsed time does so around the call), and neither is
    /// `max_applications`, which no caller of this method wants. A run that
    /// is to be cut by a wall clock says so by calling
    /// [`Saturation::saturate_with_limits`] itself.
    pub fn run(&self, egraph: &mut Saturation) -> super::graph::SaturationStats {
        egraph.saturate_budgeted(Limits {
            iterations: self.max_iterations,
            minted: self.max_minted,
            applications: None,
        })
    }
}

/// The size production's budget is keyed on: the e-classes the input inserted
/// to before any rewrite.
///
/// The hash-consed size, read off the graph, rather than a size a caller
/// supplies alongside it: the tier and the classical cap come from one number
/// the graph itself reports, so no caller can hand the budget a size the
/// input does not have, and the saturation cache (keyed on the term, not on
/// who built it) cannot see two budgets for one term.
/// An `ExprArena` interns, so its reachable count was already this number:
/// on every shipped kernel (808 telemetry records, 143 macro-tier and 665
/// runtime-tier) the two were equal, and so chose the same tier; see
/// `docs/results/2026-10-14-the-tier-is-the-class-count.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputSize {
    /// E-classes the input inserted to ([`EGraph::num_classes`](super::EGraph::num_classes)
    /// right after insertion). Picks the tier, and sizes the classical class
    /// cap ([`SaturationConfig::classical_for`]).
    pub classes: usize,
}

impl Exploration {
    fn band(&self, classes: usize, evaluator: &Evaluator) -> (&'static str, Tier) {
        let input = size::Inputs {
            fixed: 1,
            classes: classes as u128,
        };
        let tiers = [
            ("blitz", self.blitz),
            ("rapid", self.rapid),
            ("classical", self.classical),
        ];
        let scores = evaluator.priorities(
            tiers.map(|(name, _)| Site::Band(name)),
            input.row(),
            crate::egraph::decision::Columns(size::COLUMNS, tiers.map(|(_, tier)| tier.loss.row())),
        );
        tiers
            .into_iter()
            .zip(scores)
            .min_by_key(|&(_, score)| score)
            .expect("three exploration alternatives")
            .0
    }

    fn config(
        &self,
        name: &'static str,
        tier: Tier,
        classes: usize,
        evaluator: &Evaluator,
    ) -> SaturationConfig {
        let input = size::Inputs {
            fixed: 1,
            classes: classes as u128,
        };
        let [growth, floor, iterations] = evaluator.project(
            [
                Site::Growth(name),
                Site::Floor(name),
                Site::Iterations(name),
            ],
            input.row(),
            crate::egraph::decision::Columns(
                size::COLUMNS,
                [tier.growth.row(), tier.floor.row(), tier.iterations.row()],
            ),
        );
        assert!(
            (1..=CLASSICAL_CLASS_CEILING as u128).contains(&floor),
            "invalid class floor {floor} for {name}"
        );
        let minted = growth.clamp(floor, CLASSICAL_CLASS_CEILING as u128);
        let input = allowance::Inputs {
            fixed: 1,
            classes: classes as u128,
            minted,
        };
        let applications = evaluator.price(
            Site::Applications(name),
            allowance::COLUMNS,
            input.row(),
            self.applications.row(),
        );
        let count = u32::try_from(applications)
            .expect("saturation ceiling supports at most u32::MAX applications");
        assert!(count > 0, "preset needs a positive application allowance");
        SaturationConfig {
            max_iterations: usize::try_from(iterations).expect("sweep allowance exceeds usize"),
            max_minted: usize::try_from(minted)
                .expect("class count is bounded by the hard ceiling"),
            max_applications: u64::from(count),
            safety_ceiling: SAFETY_CEILING_PER_APPLICATION
                .checked_mul(count)
                .expect("a safety ceiling fits a Duration")
                .max(SAFETY_CEILING_FLOOR),
        }
    }

    pub(crate) fn preset(
        &self,
        input: InputSize,
        evaluator: &Evaluator,
    ) -> (&'static str, SaturationConfig) {
        let (name, tier) = self.band(input.classes, evaluator);
        (name, self.config(name, tier, input.classes, evaluator))
    }
}

/// Pick a [`SaturationConfig`] from the input's size.
///
/// | Classes | Config | Rationale |
/// |---------|--------|-----------|
/// | 0-10 | blitz | Trivial expressions need minimal optimization |
/// | 11-50 | rapid | Normal complexity, balanced approach |
/// | 51+ | classical, sized by the same count | Complex expressions need thorough search, and a cap the input itself does not fill |
#[must_use]
pub fn config_for_input(input: InputSize) -> SaturationConfig {
    Exploration::DEFAULT.preset(input, &Evaluator::LINEAR).1
}

/// The tier's **floor** preset for a rough size — classical at its flat
/// 5,000-class floor. Production goes through [`config_for_input`], which
/// sizes classical from the inserted class count; this is what an offline
/// caller that has only an arena's node count gets, and what every tier
/// resolves to for an input of at most 625 inserted classes.
#[must_use]
#[cfg(feature = "native-api")]
pub fn config_for_node_count(node_count: usize) -> SaturationConfig {
    let policy = &Exploration::DEFAULT;
    let (name, tier) = policy.band(node_count, &Evaluator::LINEAR);
    policy.config(name, tier, 0, &Evaluator::LINEAR)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::{ENode, Rewrite, RuleSet};
    use crate::math::algebra::{
        AddNeg, Annihilator, Cancellation, Canonicalize, Commutative, Identity,
        InverseAnnihilation, Involution, MulRecip,
    };
    use pixelflow_ir::OpKind;

    /// Create an e-graph with standard algebraic rules for testing.
    fn egraph_with_rules() -> Saturation {
        let rules: Vec<Box<dyn Rewrite>> = vec![
            Canonicalize::<AddNeg>::new(),
            Involution::<AddNeg>::new(),
            Cancellation::<AddNeg>::new(),
            InverseAnnihilation::<AddNeg>::new(),
            Canonicalize::<MulRecip>::new(),
            Involution::<MulRecip>::new(),
            Cancellation::<MulRecip>::new(),
            InverseAnnihilation::<MulRecip>::new(),
            Commutative::new(OpKind::Add),
            Commutative::new(OpKind::Mul),
            Identity::new(OpKind::Add),
            Identity::new(OpKind::Mul),
            Annihilator::new(OpKind::Mul),
        ];
        Saturation::over(RuleSet::new(rules))
    }

    #[test]
    fn saturate_with_budget_simple() {
        let mut eg = egraph_with_rules();
        let x = eg.add(ENode::Var(0));
        let zero = eg.add(ENode::constant(0.0));
        let _sum = eg.add(ENode::apply(OpKind::Add, &[x, zero]));

        let result = saturate_with_budget(&mut eg, 10);

        // Should saturate quickly for simple expression
        assert!(result.iterations <= 10);
        assert!(result.classes_after >= result.classes_before);
    }

    #[test]
    fn saturate_with_budget_exhausted() {
        let mut eg = egraph_with_rules();
        // Create a moderately complex expression
        let x = eg.add(ENode::Var(0));
        let y = eg.add(ENode::Var(1));
        let mul = eg.add(ENode::apply(OpKind::Mul, &[x, y]));
        let add = eg.add(ENode::apply(OpKind::Add, &[mul, x]));
        let _sub = eg.add(ENode::apply(OpKind::Sub, &[add, y]));

        // Very small budget - may not saturate
        let result = saturate_with_budget(&mut eg, 1);

        assert_eq!(result.budget, 1);
        assert!(result.iterations <= 1);
    }

    #[test]
    fn saturation_result_growth_ratio() {
        let result = SaturationResult {
            iterations: 5,
            total_unions: 10,
            saturated: true,
            classes_before: 10,
            classes_after: 15,
            rule_matches: HashMap::default(),
            budget: 100,
            max_minted: 10_000,
            hard_timeout: std::time::Duration::from_millis(500),
            stop: SaturationStop::Quiesced,
        };

        assert!((result.growth_ratio() - 1.5).abs() < 0.01);
    }

    #[test]
    fn tiny_application_budget_uses_safety_ceiling_floor() {
        let exploration = Exploration {
            applications: allowance::Weights {
                fixed: 1,
                ..allowance::Weights::ZERO
            },
            ..Exploration::default()
        };
        let eval = Evaluator::default();
        let (_name, cfg) = exploration.preset(InputSize { classes: 1 }, &eval);
        assert_eq!(cfg.max_applications, 1);
        assert_eq!(cfg.safety_ceiling, SAFETY_CEILING_FLOOR);
    }
}
