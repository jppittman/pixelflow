//! Native saturation configuration and diagnostics.
//!
//! Compiler clients use [`crate::Saturate`]. Each native rewrite must
//! prove an equality. A policy can change the set of equalities reached
//! under a budget, but every member of the root class must still denote
//! the input. Extraction compares settled choices under the same prices.
//! Tree and sharing-aware estimates are both heuristic.

use alloc::boxed::Box;
use alloc::vec::Vec;

use pixelflow_ir::{ExprArena, ExprId, LatticeShape};

use super::and_or::{Frozen, Problem};
use super::cost::CostModel;
use super::decision::{Exploration, SearchModel};
use super::extract::{ChoiceCost, ExtractionReport, Pricing, Selection};
use super::graph::{
    ApplicationMask, EGraph, FrozenGraph, Limits, Saturation, SaturationStats, SaturationStop,
};
use super::guided::GuidedEpisode;
use super::node::EClassId;
use super::policy::Policy;
#[cfg(feature = "provenance-journal")]
use super::provenance::ApplicationRecord;
use super::rules::{Fingerprint, RuleSet};
use super::saturate::InputSize;

/// A sink for what saturation did.
///
/// Optional: production passes nothing and the graph records nothing, which
/// is the point — provenance recording was unconditional and had no
/// production consumer, and a production compile builds and discards a log of
/// a median 8 446 applications per kernel.
///
/// Every *credit definition* — strict, tight, output-class, return-to-go,
/// leave-one-out counterfactual — is a function of these records and belongs
/// to the crate that consumes them. A library that shipped a menu of credit
/// bounds would have to review each one; this one ships the records.
///
/// Records arrive in firing order once the run ends, not as each application
/// commits. The log is append-only and an application's record is complete
/// only after its action has run, so the two deliveries carry identical
/// content; delivering at the end keeps the observer out of the rewrite
/// dispatch path entirely.
#[cfg(feature = "provenance-journal")]
pub trait Observer {
    /// One rewrite application: which rule fired, in which round, what it
    /// minted, and whether anything actually changed.
    fn on_application(&mut self, record: &ApplicationRecord);
}

/// The observer for a caller that wants the journal **kept on the graph**
/// rather than streamed: it consumes nothing, and its presence is what turns
/// recording on.
///
/// The hindsight-label harnesses (`EpisodeLabels::compute_strict`,
/// `derivation_ancestors`, the return-to-go minter) read the whole journal
/// off [`EGraph::provenance`] after the run — as a graph, in an order the
/// stream cannot give them. Each writing its own do-nothing `Observer` would
/// be several copies of the same four lines, and the thing they actually
/// mean — "record; I will read it later" — deserves a name.
///
/// Note that [`Optimizer::run`] replays the journal to its observer at the
/// end of **every** call, so a resumed sequence of budgeted runs delivers
/// earlier records again. That is harmless here (this observer consumes
/// nothing) and is exactly why a harness reading the journal wants this
/// rather than a counting observer.
#[cfg(feature = "provenance-journal")]
#[derive(Debug, Default, Clone, Copy)]
pub struct KeepJournal;

#[cfg(feature = "provenance-journal")]
impl Observer for KeepJournal {
    fn on_application(&mut self, _record: &ApplicationRecord) {}
}

/// A saturation cache key covers the exploration policy, the rule set's
/// [`Fingerprint`] and the [`Budget`], and nothing else — see
/// [`Optimizer::saturation_key`] for what is in and why.
///
/// A second type beside [`Fingerprint`], not a wider one: a `Fingerprint`
/// names a rule vocabulary and is written into checkpoints, where a guide
/// records which vocabulary it was trained against, so it must keep meaning
/// that. Built only by [`Optimizer::saturation_key`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SaturationKey {
    rules: Fingerprint,
    budget: Budget,
    exploration: Exploration,
}

impl SaturationKey {
    fn of(rules: Fingerprint, budget: Budget, exploration: &Exploration) -> Self {
        Self {
            rules,
            budget,
            exploration: exploration.clone(),
        }
    }

    /// Heap payload of configured rule priorities. As with frozen graph
    /// maps, the soft byte limit excludes allocator and map overhead.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.exploration.priorities.len()
            * (core::mem::size_of::<super::RuleId>() + core::mem::size_of::<u32>())
    }
}

/// What stops saturation.
///
/// Every variant is deterministic: the same arena under the same budget
/// produces the same graph on any machine, at any load. Wall clock is
/// deliberately **not** a variant — see [`Optimizer::hard_ceiling`].
///
/// That is a change from what the production path used to do. The
/// [`SaturationConfig`](super::saturate::SaturationConfig) presets carry a
/// 10/50/200 ms `hard_timeout` that `saturate_with_limits` breaks on, and
/// `saturate_with_full_budget` then reports the truncated run as
/// `saturated: true`. Compiler output was therefore a function of machine
/// load, and "the same kernel compiles to the same code" was not a claim
/// anyone could make. Under [`Budget`] it is.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Budget {
    /// What production does: iteration and class caps chosen from the
    /// input's sizes, exactly as
    /// [`config_for_input`](super::saturate::config_for_input) picks them
    /// (≤10 classes → 20 rounds / 500 ids; 11–50 → 50 / 2 000; 51+ →
    /// 100 rounds and a class cap of
    /// [`CLASSICAL_CLASSES_PER_INSERTED_CLASS`](super::saturate::CLASSICAL_CLASSES_PER_INSERTED_CLASS)
    /// per inserted class, clamped to 5 000..=50 000).
    Production,
    /// A fixed number of rule applications, with production's round and
    /// class caps as backstops. The budget the research arms compare under,
    /// because an application count is the one currency that means the same
    /// thing to every ordering policy.
    Applications(u64),
    /// Every limit named outright.
    Explicit {
        /// Rewrite rounds.
        iterations: usize,
        /// The most e-class ids the graph may mint.
        minted: usize,
        /// Rule applications, if capped.
        applications: Option<u64>,
    },
}

impl Budget {
    /// Resolve to concrete limits.
    ///
    /// `input` is the class count the term inserted to, which picks the tier
    /// and sizes the classical cap; [`Budget::Explicit`] ignores it.
    #[must_use]
    pub fn limits(self, input: InputSize) -> Limits {
        self.with_preset(super::saturate::config_for_input(input))
    }

    fn with_preset(self, preset: super::saturate::SaturationConfig) -> Limits {
        match self {
            Self::Production => Limits {
                iterations: preset.max_iterations,
                minted: preset.max_minted,
                // Deterministic replacement for the wall clock this used to
                // carry (docs/archive/plans/2026-09-01-production-budget-determinism.md):
                // calibrated per tier so it binds strictly after the class
                // cap or quiescence on every kernel measured 2026-09-01.
                applications: Some(preset.max_applications),
            },
            Self::Applications(n) => Limits {
                iterations: preset.max_iterations,
                minted: preset.max_minted,
                applications: Some(n),
            },
            Self::Explicit {
                iterations,
                minted,
                applications,
            } => Limits {
                iterations,
                minted,
                applications,
            },
        }
    }
}

/// The chosen schedule fixes both the allowances and their safety assertion.
#[derive(Clone, Copy)]
pub(super) struct RunBudget {
    pub limits: Limits,
    input: InputSize,
    tier: &'static str,
    ceiling: std::time::Duration,
}

/// What one [`Optimizer::run`] did.
#[derive(Clone, Debug)]
pub struct OptimizerStats {
    /// Why saturation stopped — typed, so "ran out of rounds" and "converged"
    /// are not the same answer wearing the same clothes.
    pub stop: SaturationStop,
    /// Rewrite rounds completed.
    pub iterations: usize,
    /// Rule applications that fired.
    pub applications: u64,
    /// Class merges saturation performed.
    pub unions: usize,
    /// E-classes when the run ended.
    pub classes: usize,
    /// The limits this run was held to.
    pub limits: Limits,
}

/// The result of [`Optimizer::run`]: the term the extraction selected, and
/// what the run did to get it.
///
/// The term rather than an arena because the saturated graph is what a tier
/// materializes it against ([`Optimized::to_arena`]), and the macro tier and
/// the runtime tier link what comes out differently.
#[derive(Clone, Debug)]
pub struct Optimized {
    /// Members selected by the winning pass, including settled classes outside the term.
    pub(crate) choices: Vec<Option<usize>>,
    /// The term: the classes the root reaches through [`Self::choices`],
    /// well-founded and in the order it materializes in.
    pub(super) selection: Selection,
    /// The price of the selected term, including shared work and critical path.
    pub cost: ChoiceCost,
    /// Which pass chose the term and what it cost to run.
    pub extraction: ExtractionReport,
    /// What the run did.
    pub stats: OptimizerStats,
}

impl Optimized {
    /// Read-only settlement evidence for provenance and witness analysis.
    #[must_use]
    pub fn choices(&self) -> &[Option<usize>] {
        &self.choices
    }

    /// Stable node ids of the selected expression, children before parents.
    ///
    /// Only classes reachable from this result are included. The settlement
    /// in [`Self::choices`] can also contain classes outside this expression.
    /// The ids belong to the graph used for extraction.
    pub fn selected_nodes(&self) -> impl Iterator<Item = (EClassId, super::ENodeId)> + '_ {
        self.selection.picks()
    }

    /// Materialise the extracted DAG as an arena.
    ///
    /// `egraph` and `root` must be the ones [`Optimizer::run`] was given: the
    /// term indexes that graph's classes and nodes.
    ///
    /// # Panics
    ///
    /// If `root` is not the class the term was extracted from, or `egraph`
    /// no longer holds the nodes it chose.
    #[must_use]
    pub fn to_arena(&self, egraph: &EGraph, root: EClassId) -> (ExprArena, ExprId) {
        self.to_arena_over(egraph.as_frozen(), root)
    }

    /// [`Self::to_arena`] over a frozen graph: the runtime tier's cache, which
    /// holds a [`FrozenGraph`] and no `EGraph`.
    #[must_use]
    pub(crate) fn to_arena_over(
        &self,
        egraph: &FrozenGraph,
        root: EClassId,
    ) -> (ExprArena, ExprId) {
        assert_eq!(
            egraph.find(root),
            self.selection.root(),
            "Optimized::to_arena: the term was extracted from another class than `root`"
        );
        self.selection.to_arena(egraph)
    }

    /// [`Self::to_arena_over`], resolving admitted `ENode::Ref` leaves through `resolve_ref`.
    #[must_use]
    pub(crate) fn to_arena_over_with_refs(
        &self,
        egraph: &FrozenGraph,
        root: EClassId,
        resolve_ref: impl FnMut(pixelflow_ir::KernelKey) -> pixelflow_ir::KernelRef,
    ) -> (ExprArena, ExprId) {
        assert_eq!(
            egraph.find(root),
            self.selection.root(),
            "Optimized::to_arena: the term was extracted from another class than `root`"
        );
        self.selection.to_arena_with_refs(egraph, resolve_ref)
    }
}

/// One entry point from a saturated-and-extracted term to its optimized form,
/// with every research lever an optional field that defaults to production.
///
/// The two-step — build the graph, then run — is not ceremony: the three
/// tiers insert their terms differently (an AST through `EGraphContext`, an
/// arena through `add_arena`), and that boundary is genuinely theirs. What
/// they must not each decide for themselves is the rule set, the budget, the
/// cost model, and the extractor, which is exactly what this type owns.
pub struct Optimizer {
    rules: RuleSet,
    budget: Budget,
    exploration: Exploration,
    cost: CostModel,
    shape: LatticeShape,
    guide: Option<Box<dyn Policy>>,
    mask: Option<ApplicationMask>,
    /// The guided episode's carried state — dedup set and feature constant — created on the first guided [`Self::run`] and
    /// reused by later ones, so a caller stepping an anytime curve through
    /// several application budgets on ONE e-graph sees one continuous guided
    /// run. `None` whenever `guide` is `None`.
    episode: Option<GuidedEpisode>,
    #[cfg(feature = "provenance-journal")]
    observer: Option<Box<dyn Observer>>,
    hard_ceiling: HardCeiling,
}

/// [`Optimizer::hard_ceiling`]'s resolved policy.
///
/// A fixed [`core::time::Duration`] isn't enough on its own:
/// [`Optimizer::production`]'s default ceiling must scale with the tier
/// [`Budget::Production`] resolves to (blitz/rapid/classical carry different
/// `safety_ceiling`s), which is only known once the input has been inserted and
/// [`Optimizer::run`] sizes it — not at construction time, when
/// `.hard_ceiling(d)`'s fixed override *is* already known. `None` stays a
/// third state (rather than `Fixed` with a sentinel) for non-production
/// configurations that want no assertion at all.
#[derive(Clone, Copy, Debug)]
enum HardCeiling {
    /// No wall-clock assertion.
    None,
    /// A caller-chosen duration, regardless of tier. Set by
    /// [`Optimizer::hard_ceiling`]; exempt from
    /// `PIXELFLOW_SATURATION_CEILING_MS` — a measurement harness that asks
    /// for a specific ceiling gets exactly that ceiling.
    Fixed(core::time::Duration),
    /// [`SaturationConfig::safety_ceiling`](super::saturate::SaturationConfig::safety_ceiling)
    /// for the tier the input's size resolves to, subject to
    /// `PIXELFLOW_SATURATION_CEILING_MS`. [`Optimizer::production`]'s
    /// default.
    Tiered,
}

/// The three things `PIXELFLOW_SATURATION_CEILING_MS` can ask for. See
/// [`tiered_ceiling_override`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CeilingOverride {
    /// The variable is unset: use the tier's own `safety_ceiling`.
    UseTierDefault,
    /// A positive millisecond count: this ceiling, at every tier.
    Fixed(core::time::Duration),
    /// `0` or `off`: no ceiling at all.
    Disabled,
}

/// `PIXELFLOW_SATURATION_CEILING_MS`, read fresh on every call (cheap — one
/// env lookup) rather than cached once: a diagnostic override a test can
/// flip between runs in-process would otherwise need the process restarted
/// to take effect. Read at the same two places `PIXELFLOW_NNUE_WEIGHTS` is:
/// proc-macro expansion time for the macro tier, process start (in practice,
/// per-call — this crate has no init hook) for the runtime tier.
///
/// | value | effect |
/// |---|---|
/// | unset | the tier default |
/// | a positive integer | that many milliseconds, at every tier |
/// | `0` or `off` (case-insensitive) | ceiling disabled |
/// | anything else | panic, quoting the offending value — no silent failures |
///
/// This variable can only change *whether [`Optimizer::run`] panics*, never
/// what it computes: it is read after saturation and extraction have already
/// produced their result, purely to decide whether to assert on the elapsed
/// time. That is the property that makes it safe to leave permanently
/// available rather than a debug-only cfg.
fn tiered_ceiling_override() -> CeilingOverride {
    const VAR: &str = "PIXELFLOW_SATURATION_CEILING_MS";
    let Ok(raw) = std::env::var(VAR) else {
        return CeilingOverride::UseTierDefault;
    };
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("off") {
        return CeilingOverride::Disabled;
    }
    match trimmed.parse::<u64>() {
        Ok(0) => CeilingOverride::Disabled,
        Ok(ms) => CeilingOverride::Fixed(core::time::Duration::from_millis(ms)),
        Err(_) => panic!(
            "{VAR}={raw:?} is not unset, a positive integer, `0`, or `off`. This variable can \
             only change whether a saturation run's safety ceiling panics, never which kernel \
             it produces — so an unparsable value fails loudly rather than picking a default."
        ),
    }
}

impl Optimizer {
    /// The production configuration: the production rule set,
    /// [`Budget::Production`], [`CostModel::latency_prior`], no lattice
    /// (everything weighted by one), no observer.
    #[must_use]
    pub fn production() -> Self {
        Self::production_with_rules(RuleSet::production())
    }

    pub(crate) fn production_with_rules(rules: RuleSet) -> Self {
        let model = SearchModel::production();
        Self {
            rules,
            budget: Budget::Production,
            exploration: model.exploration.clone(),
            cost: model.costs.clone(),
            shape: LatticeShape::POINT,
            guide: None,
            mask: None,
            episode: None,
            #[cfg(feature = "provenance-journal")]
            observer: None,
            // The tier's own `SaturationConfig::safety_ceiling`, resolved
            // from the inserted size at `run()` time — every production call site
            // gets a fail-loud ceiling without having to remember to ask for
            // one. See `HardCeiling::Tiered`.
            hard_ceiling: HardCeiling::Tiered,
        }
    }

    /// Price extraction against the lattice this kernel will run over: a
    /// node's cost is multiplied by how many times that lattice evaluates it,
    /// so extraction chooses the factorization rather than leaving it to a
    /// later hoisting pass.
    ///
    /// The default, [`LatticeShape::POINT`], weights everything by one — what
    /// a caller with no lattice (the `kernel!` macros, expanding before any
    /// bake) should use.
    #[must_use]
    pub fn for_lattice(mut self, shape: LatticeShape) -> Self {
        self.shape = shape;
        self
    }

    /// Use the same expression policies as a runtime job. Call-boundary
    /// decisions are made while assembling that job, before saturation.
    #[must_use]
    pub fn model(mut self, model: &SearchModel) -> Self {
        self.exploration = model.exploration.clone();
        self.cost = model.costs.clone();
        self
    }

    /// Hold saturation to a different budget.
    #[must_use]
    pub fn budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Use a different rule set. Research harnesses that compare orderings;
    /// production names only [`RuleSet::production`].
    #[must_use]
    pub fn rules(mut self, rules: RuleSet) -> Self {
        self.rules = rules;
        self
    }

    /// A [`Policy`] ranks or discards matched rewrites. The runner alone
    /// validates and commits each match, preserving equivalence under any policy.
    ///
    /// [`Self::production`] leaves this `None` and takes the unguided sweep,
    /// byte for byte. `Budget::Applications` is the budget a guided arm
    /// should be compared under: an application count is the one currency
    /// that means the same thing to every ordering policy.
    ///
    /// Setting a guide resets the carried episode state, so one optimizer
    /// can be re-pointed at a fresh guide without inheriting the previous
    /// one's dedup set.
    #[must_use]
    pub fn guide(mut self, guide: Option<Box<dyn Policy>>) -> Self {
        self.guide = guide;
        self.episode = None;
        self
    }

    /// Withhold one named rewrite application (and, under
    /// [`MaskScope::AllMatchingCandidate`](super::graph::MaskScope::AllMatchingCandidate),
    /// every later application that would re-derive the same thing), so a
    /// harness can measure what that application was worth:
    /// `Δ_a = R(τ\a,B) − R(τ,B)`
    /// (docs/archive/plans/2026-09-01-guide-return-to-go.md §4.1).
    ///
    /// A field, not a second saturation entry point, for the same reason
    /// [`Self::guide`] is a field: withholding an
    /// application is a *policy* over the same one loop, and #1085/#1108
    /// exist to keep there being one loop. Like every other lever it is
    /// covered by L4 — a withheld application can only leave the graph
    /// holding fewer equalities, never different ones.
    ///
    /// Read [`Saturation::last_replay_mask_skips`] afterwards rather than
    /// assuming the mask fired: under the confluence-aware scope it can fire
    /// many times, and if its ordinal was never reached it fires not at all.
    #[must_use]
    pub fn mask(mut self, mask: Option<ApplicationMask>) -> Self {
        self.mask = mask;
        self
    }

    /// Record what saturation did, and hand it to `observer` when the run
    /// ends. Production passes `None` and nothing is recorded.
    #[cfg(feature = "provenance-journal")]
    #[must_use]
    pub fn observe(mut self, observer: Option<Box<dyn Observer>>) -> Self {
        self.observer = observer;
        self
    }

    /// A fail-loud wall-clock ceiling, fixed regardless of tier. **Not** a
    /// budget dimension: exceeding it is a bug in the budget, so it panics
    /// rather than silently truncating and reporting success, which is what
    /// the old `hard_timeout` did.
    ///
    /// [`Optimizer::production`]'s default is *not* "none" — it is
    /// [`config_for_input`](super::saturate::config_for_input)'s
    /// tier-appropriate `safety_ceiling`, resolved once the input's size is
    /// known. Call this only to override that with a fixed value regardless
    /// of tier (measurement harnesses that vary the budget independently of
    /// input size); the override is exempt from
    /// `PIXELFLOW_SATURATION_CEILING_MS`, which affects only the tiered
    /// default.
    #[must_use]
    pub fn hard_ceiling(mut self, d: core::time::Duration) -> Self {
        self.hard_ceiling = HardCeiling::Fixed(d);
        self
    }

    /// Disable the wall-clock ceiling assertion entirely. Exists for
    /// configurations (research budgets sweeping deliberately extreme
    /// inputs) that want no ceiling at all rather than a very generous one.
    #[must_use]
    pub fn no_ceiling(mut self) -> Self {
        self.hard_ceiling = HardCeiling::None;
        self
    }

    /// The cost model extraction aims at.
    ///
    /// Extraction compares a tree objective and a budgeted sharing-aware
    /// objective by the resulting DAG cost. Both fold dependency components
    /// bottom-up, refining finite witnesses within cycles until no single
    /// improvement leaves every reader at least as cheap. Joint choices
    /// across parents remain heuristic.
    #[must_use]
    pub fn cost(mut self, cost: CostModel) -> Self {
        self.cost = cost;
        self
    }

    /// Everything about this configuration that decides the graph a
    /// saturation leaves behind, or `None` when the configuration cannot be
    /// named.
    ///
    /// A cache that keys on the input expression alone would serve one
    /// configuration's graph to another the moment two configurations coexist
    /// in a process — a warm-up at one budget and steady state at another.
    /// The key covers the exploration coefficients, rule set (the sweep is
    /// order-sensitive under a budget) and the [`Budget`]; the budget's
    /// limits then follow from the class count the input inserts to. That
    /// count is a function of the term as inserted, which the cache's
    /// canonical key fixes only up to commutative spelling: the key is
    /// order-free and the e-graph memo is not, so `(X + Y) * (Y + X)` keys
    /// one subterm and inserts two classes. It leaves out what only the extraction reads — the cost model,
    /// the lattice — and what changes no result: the observer
    /// and the wall-clock ceiling.
    ///
    /// It does not cover the [`Vocabulary`](super::Vocabulary): which terms
    /// `insert` declines is a property of the call site's tier, not of the
    /// optimizer, and the one cache keyed on this (the runtime tier's) always
    /// inserts under `Vocabulary::Runtime`. A second tier sharing a cache
    /// would have to add it.
    ///
    /// `None` for a scheduled, guided or masked run. A [`Policy`] has no
    /// identity to key on and reorders the sweep, and a replay mask withholds
    /// an application: neither run is a function of the input and the rules,
    /// so no graph it leaves may be served to another caller.
    #[must_use]
    pub fn saturation_key(&self) -> Option<SaturationKey> {
        (self.guide.is_none()
            && self.mask.is_none()
            && !self.cost.extraction.evaluator.has_scheduler())
        .then(|| SaturationKey::of(self.rules.fingerprint(), self.budget, &self.exploration))
    }

    /// The limits this optimizer's budget resolves to for an input of these
    /// sizes — the *environment* an [`anytime`](super::anytime) curve holds
    /// fixed while it varies only the application dimension.
    #[must_use]
    pub fn limits_for(&self, input: InputSize) -> Limits {
        self.run_budget(input).limits
    }

    pub(super) fn run_budget(&self, input: InputSize) -> RunBudget {
        let (tier, config) = self
            .exploration
            .preset(input, &self.cost.extraction.evaluator);
        RunBudget {
            input,
            tier,
            limits: self.budget.with_preset(config),
            ceiling: config.safety_ceiling,
        }
    }

    /// How many distinct candidate keys the carried guided episode has
    /// resolved so far, or `None` when no guide is set.
    ///
    /// The guided loop's own unit of work: a key is scored once per episode
    /// and never again, so this is "candidates this Guide was actually asked
    /// to rank" — the denominator a Guide-overhead measurement needs, and
    /// not derivable from the application count (a key can be scored and
    /// then fail to fire).
    #[must_use]
    pub fn guided_keys_seen(&self) -> Option<usize> {
        self.episode.as_ref().map(GuidedEpisode::seen_key_count)
    }

    /// The rule set, for a caller that has to name a rule this run applied.
    #[must_use]
    pub fn rule_set(&self) -> &RuleSet {
        &self.rules
    }

    /// An empty e-graph under this optimizer's rule set. Insert your term
    /// into it and hand it to [`Optimizer::run`].
    ///
    /// The graph keeps a mutation journal exactly when an
    /// `Observer` is attached: the journal is chosen here, when the graph
    /// is built, because a log cannot be turned on halfway through a run
    /// without misattributing what happened before it. Production attaches
    /// none, so a production graph records nothing.
    #[must_use]
    pub fn egraph(&self) -> Saturation {
        let mut saturation = Saturation::over(self.rules.clone());
        saturation.set_binding_order(&self.exploration, &self.cost.extraction.evaluator);
        if self.has_observer() {
            return saturation;
        }
        saturation.without_journal()
    }

    /// Candidate deduplication belongs to one graph. A new input cannot
    /// resume the episode of a previous call to the same compiler pass.
    pub(crate) fn fresh_graph(&mut self) -> Saturation {
        self.episode = None;
        self.egraph()
    }

    /// Whether anything is attached to hear what saturation did.
    fn has_observer(&self) -> bool {
        #[cfg(feature = "provenance-journal")]
        return self.observer.is_some();
        #[cfg(not(feature = "provenance-journal"))]
        return false;
    }

    /// Saturate `egraph` from `root` under this configuration, and extract.
    ///
    /// [`Budget::Production`] picks its tier, and sizes the classical cap,
    /// from `egraph`'s class count on entry: the input has been inserted and
    /// nothing rewritten yet, so that count is the hash-consed input
    /// ([`InputSize::classes`]). To resume a graph already rewritten, name the
    /// limits outright with [`Budget::Explicit`].
    ///
    /// # Panics
    ///
    /// Panics if a budget keyed on the input's size meets a graph that has
    /// already been rewritten (its class count is then the grown graph's, not
    /// the input's), or if a [`hard_ceiling`](Optimizer::hard_ceiling) was set
    /// and the run exceeded it. That is the intended behavior: a ceiling is an
    /// assertion about the budget, and a silently truncated optimization that
    /// reports success is the failure mode this API exists to remove.
    pub fn run(&mut self, egraph: &mut Saturation, root: EClassId) -> Optimized {
        let input = self.inserted_size(egraph);
        self.run_bounded(egraph, root, self.run_budget(input))
    }

    /// A checkpoint spends a portion of the original schedule.
    pub(super) fn run_bounded(
        &mut self,
        egraph: &mut Saturation,
        root: EClassId,
        budget: RunBudget,
    ) -> Optimized {
        self.observe_budget(egraph, root);
        let stats = self.saturate_bounded(egraph, budget);
        self.extract(egraph, root, stats)
    }

    /// Saturate `egraph` under this configuration and stop there: the half of
    /// [`Self::run`] that does not depend on the lattice. The rules, the
    /// budget (a function of the input's size) and the graph they produce are
    /// the same at every extent, so what this leaves in `egraph` is a graph
    /// every extent can be extracted from ([`Self::extract`]) — which is what
    /// a cache holding one saturation per structure keeps.
    ///
    /// # Panics
    ///
    /// As [`Self::run`]: if the graph was already rewritten under a budget
    /// keyed on the input's size, or a [`hard_ceiling`](Optimizer::hard_ceiling)
    /// was set and the saturation exceeded it.
    pub fn saturate_term(&mut self, egraph: &mut Saturation) -> OptimizerStats {
        let input = self.inserted_size(egraph);
        self.saturate_bounded(egraph, self.run_budget(input))
    }

    /// Budget rows describe constraints. Let the policy inspect the actual
    /// inserted root for training, but keep limits fixed for all candidates.
    fn observe_budget(&self, graph: &Saturation, root: EClassId) {
        self.cost.extraction.evaluator.local("budget", &|path| {
            crate::egraph::decision::focus::class(graph.as_frozen(), root, path)
        });
    }

    /// Build a child optimizer inheriting this optimizer's rule set,
    /// exploration policy, cost model, lattice shape, and safety ceiling,
    /// bounded by `budget`.
    pub(crate) fn sub_optimizer(&self, budget: Budget) -> Self {
        Self {
            rules: self.rules.clone(),
            budget,
            exploration: self.exploration.clone(),
            cost: self.cost.clone(),
            shape: self.shape,
            guide: None,
            mask: None,
            episode: None,
            #[cfg(feature = "provenance-journal")]
            observer: None,
            hard_ceiling: self.hard_ceiling,
        }
    }

    fn allows_factored_seeding(&self) -> bool {
        self.guide.is_none() && self.mask.is_none() && !self.has_observer()
    }

    /// Saturate a runtime root, optionally seeding a strictly cheaper
    /// variance-cut factored candidate into `graph` before the main sweep,
    /// under one shared rule set, exploration policy, and application budget.
    ///
    /// Shared by [`super::Backend::explore`] and
    /// [`crate::runtime::Job::execute_with_definitions`] so cached runtime jobs
    /// and direct backend exploration explore the same candidate space.
    pub(crate) fn saturate_runtime_root(
        &mut self,
        term: pixelflow_ir::Term<'_>,
        graph: &mut Saturation,
        root: EClassId,
    ) -> OptimizerStats {
        let input = self.inserted_size(graph);
        let run_budget = self.run_budget(input);
        let mut factored_apps = 0u64;
        let mut factored_unions = 0usize;

        if self.allows_factored_seeding()
            && run_budget.limits.iterations > 0
            && run_budget.limits.applications != Some(0)
        {
            let mut copy = ExprArena::new();
            let copy_root = copy.splice_term(term);
            let factor_limits = Limits {
                iterations: run_budget.limits.iterations,
                minted: run_budget.limits.minted,
                // Keep at least half the application cap for the main sweep.
                applications: run_budget.limits.applications.map(|cap| cap / 2),
            };
            if factor_limits.applications != Some(0)
                && super::factor::has_invariant_cuts(&copy, copy_root, pixelflow_ir::Variance::X)
                && let Ok(factored) = super::factor::factor_and_saturate_under(
                    super::factor::FactorTarget {
                        arena: &copy,
                        root: copy_root,
                        inner: pixelflow_ir::Variance::X,
                    },
                    self,
                    factor_limits,
                )
            {
                factored_apps = factored.applications;
                factored_unions = factored.unions;
                // Gate acceptance with schedule-parametric CostVector against a
                // canonical 2D row-major schedule (shape-independent so the
                // frozen saturated graph stays valid across cached shapes).
                let trips =
                    super::cost_vector::TripVector::row_major(LatticeShape::new([64, 64]), 4);
                let op_cost = |op: pixelflow_ir::OpKind| op.default_cost() as u64;
                let orig_cost = super::cost_vector::CostVector::of_arena(&copy, copy_root, op_cost);
                let fact_cost = super::cost_vector::CostVector::of_arena(
                    &factored.arena,
                    factored.root,
                    op_cost,
                );
                let mut matrix = super::cost_vector::CostMatrix::new();
                matrix.push(false, orig_cost);
                matrix.push(true, fact_cost);
                if matches!(matrix.select(trips), Some((&true, _)))
                    && let Ok(factored_root) = super::insert::insert(
                        factored.arena.term(factored.root),
                        graph,
                        super::Vocabulary::Runtime,
                    )
                {
                    graph.union(root, factored_root);
                    graph.rebuild();
                    factored_unions += 1;
                }
            }
        }

        let mut remaining_budget = run_budget;
        if let Some(cap) = remaining_budget.limits.applications {
            remaining_budget.limits.applications = Some(cap.saturating_sub(factored_apps));
        }

        self.observe_budget(graph, root);
        let mut stats = self.saturate_bounded(graph, remaining_budget);
        stats.applications = stats.applications.saturating_add(factored_apps);
        stats.unions = stats.unions.saturating_add(factored_unions);
        stats.limits = run_budget.limits;
        stats
    }

    pub(crate) fn saturate_root(
        &mut self,
        graph: &mut Saturation,
        root: EClassId,
    ) -> OptimizerStats {
        self.observe_budget(graph, root);
        self.saturate_term(graph)
    }

    /// Extract from a saturated `egraph` under this configuration's cost model
    /// and lattice: the half of [`Self::run`] that depends on the shape.
    /// [`Self::for_lattice`] prices a node by how many times the loop nest
    /// evaluates it, so the term that is cheapest at one extent need not be
    /// at another — which is why this runs once per shape over a graph that
    /// was saturated once. `stats` is what that saturation reported, carried
    /// through so an [`Optimized`] reads the same whichever way it was made.
    #[must_use]
    pub fn extract(&self, egraph: &EGraph, root: EClassId, stats: OptimizerStats) -> Optimized {
        let frozen = Frozen::new(egraph.as_frozen(), root);
        self.extract_over(frozen.problem(), stats)
    }

    /// Price a reusable, immutable search space for this lattice.
    pub(crate) fn extract_over(&self, problem: Problem<'_>, stats: OptimizerStats) -> Optimized {
        self.extract_over_with_oracle(problem, stats, None)
    }

    /// Price a reusable, immutable search space for this lattice, consulting
    /// `oracle` for any admitted [`ENode::Ref`](super::ENode::Ref) contracts.
    pub(crate) fn extract_over_with_oracle(
        &self,
        problem: Problem<'_>,
        stats: OptimizerStats,
        oracle: Option<&dyn crate::runtime::tiles::invocation::LinkOracle>,
    ) -> Optimized {
        let dag = self.settle_over_with_oracle(problem, oracle);
        let cost = dag.cost();
        Optimized {
            choices: dag.choices,
            selection: dag.selection,
            cost,
            extraction: dag.report,
            stats,
        }
    }

    /// Settle the current graph at this optimizer's configured lattice.
    /// Budgeted search may stop after any successful rewrite. There is no
    /// saturation report to attach and no additional rule should run.
    ///
    #[must_use]
    pub fn extract_prefix(&self, graph: &EGraph, root: EClassId) -> (ExprArena, ExprId) {
        let frozen = graph.as_frozen();
        self.settle_over_with_oracle(Frozen::new(frozen, root).problem(), None)
            .to_arena(frozen)
    }

    fn settle_over_with_oracle(
        &self,
        problem: Problem<'_>,
        oracle: Option<&dyn crate::runtime::tiles::invocation::LinkOracle>,
    ) -> super::extract::ExtractedDAG {
        let costs = self.cost.focused_demand(&|path| {
            crate::egraph::decision::focus::class(problem.egraph(), problem.root(), path)
        });
        match oracle {
            Some(oracle) => {
                let priced = costs.with_oracle(oracle);
                super::extract::extract_dag_over(
                    problem,
                    &Pricing {
                        costs: &priced,
                        shape: self.shape,
                    },
                )
            }
            None => super::extract::extract_dag_over(
                problem,
                &Pricing {
                    costs: costs.as_ref(),
                    shape: self.shape,
                },
            ),
        }
    }

    pub(crate) fn exploration_policy(&self) -> super::decision::ExplorationOrder<'_> {
        super::decision::ExplorationOrder {
            policy: &self.exploration,
            evaluator: &self.cost.extraction.evaluator,
        }
    }

    pub(super) fn lattice(&self) -> LatticeShape {
        self.shape
    }
    pub(super) fn extraction(&self) -> &super::decision::Extraction {
        &self.cost.extraction
    }

    pub(super) fn product_price(
        &self,
        problem: Problem<'_>,
        selected: &Optimized,
        lanes: u32,
        block: u32,
    ) -> usize {
        selected
            .selection
            .price_evaluations(problem, &self.cost, |deps| {
                let count = self.shape.evals(deps);
                if deps.depends_on_x() {
                    return count / u64::from(lanes);
                }
                if deps.depends_on_binder() {
                    return count / (u64::from(lanes) * u64::from(block));
                }
                count
            })
            .dag
    }

    /// The size of the input `egraph` was handed, read off its class count.
    ///
    /// Only the first call on a graph can read it: once rules have fired the
    /// count includes what they minted. A budget that keys on the size
    /// therefore refuses a graph already rewritten, rather than drift to a
    /// larger tier on each call.
    fn inserted_size(&self, egraph: &Saturation) -> InputSize {
        let keyed_on_size = matches!(self.budget, Budget::Production | Budget::Applications(_));
        assert!(
            !(keyed_on_size && egraph.application_count() > 0),
            "this budget is keyed on the inserted class count, and this graph has already been \
             rewritten ({} applications): resume it under `Budget::Explicit`",
            egraph.application_count(),
        );
        InputSize {
            classes: egraph.num_classes(),
        }
    }

    fn saturate_bounded(&mut self, egraph: &mut Saturation, budget: RunBudget) -> OptimizerStats {
        let RunBudget {
            input,
            tier,
            limits,
            ceiling: safety_ceiling,
        } = budget;
        // Before the run, so a long research run does not discover at its end
        // that its graph never kept the journal the observer was to hear.
        #[cfg(feature = "provenance-journal")]
        assert!(
            self.observer.is_none() || egraph.provenance().is_some(),
            "an observer needs a graph that keeps a journal: build it with \
             `Optimizer::egraph` on the optimizer that observes",
        );
        let started = std::time::Instant::now();

        // A fresh clone per run: the confluence-aware scope mutates its
        // captured key as the run goes, and one optimizer replaying two
        // expressions must not carry the first one's capture into the
        // second.
        egraph.set_replay_mask(self.mask.clone());
        let saturation = self.saturate(egraph, limits);

        let ceiling = match self.hard_ceiling {
            HardCeiling::None => None,
            HardCeiling::Fixed(d) => Some(d),
            HardCeiling::Tiered => match tiered_ceiling_override() {
                CeilingOverride::UseTierDefault => Some(safety_ceiling),
                CeilingOverride::Fixed(d) => Some(d),
                CeilingOverride::Disabled => None,
            },
        };
        if let Some(ceiling) = ceiling {
            let elapsed = started.elapsed();
            let applications = egraph.application_count();
            assert!(
                elapsed <= ceiling,
                "Optimizer::run exceeded its safety ceiling: {elapsed:?} > {ceiling:?} \
                 (tier {tier}, {classes} inserted classes, {applications} \
                 applications reached, \
                 stop: {stop:?}). A ceiling is an assertion about the budget, not a budget \
                 dimension — either the budget is wrong for this input or the machine is \
                 unusually slow. Override with PIXELFLOW_SATURATION_CEILING_MS (milliseconds; \
                 `0` or `off` disables it) only for diagnosis — it can change whether this \
                 panics, never which kernel is emitted.",
                stop = saturation.stop,
                classes = input.classes,
            );
        }

        #[cfg(feature = "provenance-journal")]
        if let Some(observer) = self.observer.as_mut() {
            let journal = egraph
                .provenance()
                .expect("checked on entry: the graph keeps a journal");
            for (_id, record) in journal.applications() {
                observer.on_application(record);
            }
        }

        OptimizerStats {
            stop: saturation.stop,
            iterations: saturation.iterations,
            applications: egraph.application_count(),
            unions: saturation.total_unions,
            classes: egraph.num_classes(),
            limits,
        }
    }
}

impl Optimizer {
    /// The one place this type decides *how* saturation runs: the unguided
    /// sweep, or the guided ordering when a
    /// [`Policy`] is set.
    ///
    /// Both arms are held to the same [`Limits`] and report the same
    /// [`SaturationStats`], and neither can report
    /// [`SaturationStop::Timeout`] — the guided loop takes no clock either.
    /// Every mutation the guided arm makes goes through
    /// `Saturation::apply_single_rule`, i.e. through the same
    /// `commit` the sweep uses, which is what keeps the
    /// application counter (the budget's denominator) meaning one thing.
    fn saturate(&mut self, egraph: &mut Saturation, limits: Limits) -> SaturationStats {
        let Some(guide) = self.guide.as_ref() else {
            return egraph.saturate_ordered(
                limits,
                &self.exploration,
                &self.cost.extraction.evaluator,
            );
        };
        assert!(
            self.exploration.rule == Exploration::DEFAULT.rule
                && self.exploration.class == Exploration::DEFAULT.class
                && self.exploration.scan == Exploration::DEFAULT.scan
                && self.exploration.rebuild == Exploration::DEFAULT.rebuild
                && self.exploration.refresh == Exploration::DEFAULT.refresh,
            "a guide replaces the deterministic sweep. Configure exploration.guided for guided ordering"
        );
        self.episode
            .get_or_insert_with(GuidedEpisode::default)
            .advance(
                egraph,
                guide.as_ref(),
                limits,
                (&self.exploration, &self.cost.extraction.evaluator),
            )
    }
}

impl Default for Optimizer {
    fn default() -> Self {
        Self::production()
    }
}

#[cfg(test)]
mod tests {
    use super::super::policy::{Candidate, Decision, SearchContext};
    use super::*;

    struct Flat;

    impl Policy for Flat {
        fn evaluate(&self, _: SearchContext, candidates: &[Candidate<'_>]) -> Vec<Decision> {
            vec![Decision::Explore(0.0); candidates.len()]
        }
    }

    fn key_of(optimizer: &Optimizer) -> SaturationKey {
        optimizer
            .saturation_key()
            .expect("an unguided, unmasked optimizer is cacheable")
    }

    /// The key distinguishes exactly what decides the saturated graph, and
    /// nothing that only the extraction reads.
    #[test]
    fn the_saturation_key_covers_the_rules_and_the_budget() {
        let production = key_of(&Optimizer::production());
        assert_eq!(production, key_of(&Optimizer::production()));

        let reordered = {
            let mut rules = crate::egraph::all_rules();
            rules.reverse();
            Optimizer::production().rules(RuleSet::new(rules))
        };
        assert_ne!(production, key_of(&reordered), "rule order is part of it");

        let budgets = [
            Budget::Production,
            Budget::Applications(100),
            Budget::Applications(101),
            Budget::Explicit {
                iterations: 5,
                minted: 500,
                applications: None,
            },
            Budget::Explicit {
                iterations: 5,
                minted: 500,
                applications: Some(100),
            },
            Budget::Explicit {
                iterations: 5,
                minted: 501,
                applications: Some(100),
            },
        ];
        let keys: Vec<_> = budgets
            .iter()
            .map(|&budget| key_of(&Optimizer::production().budget(budget)))
            .collect();
        for (i, a) in keys.iter().enumerate() {
            for b in &keys[i + 1..] {
                assert_ne!(a, b, "two budgets must not share a key");
            }
        }

        let priced_elsewhere = Optimizer::production()
            .for_lattice(LatticeShape::new([16, 16]))
            .cost(CostModel::default())
            .no_ceiling();
        assert_eq!(
            production,
            key_of(&priced_elsewhere),
            "extraction's pricing is not saturation's"
        );
    }

    /// A guided run reorders the sweep and a masked one withholds an
    /// application: neither is a function of the input and the rules, so
    /// neither has a key.
    #[test]
    fn a_guided_or_masked_run_has_no_key() {
        let guided = Optimizer::production().guide(Some(Box::new(Flat)));
        assert!(guided.saturation_key().is_none());
        let masked = Optimizer::production().mask(Some(ApplicationMask::leave_one_out(0)));
        assert!(masked.saturation_key().is_none());
    }

    /// The journal is chosen when the graph is built, so an observer cannot be
    /// attached to a graph built without one — and is refused before the run,
    /// not after it.
    #[cfg(feature = "provenance-journal")]
    #[test]
    #[should_panic(expected = "needs a graph that keeps a journal")]
    fn an_observer_needs_a_graph_that_keeps_a_journal() {
        let mut egraph = Optimizer::production().egraph();
        let root = egraph.add(crate::egraph::ENode::Var(0));
        let mut observed = Optimizer::production()
            .observe(Some(Box::new(KeepJournal)))
            .no_ceiling();
        let _optimized = observed.run(&mut egraph, root);
    }
}
