//! Policy rows for legal e-graph alternatives.
//!
//! The same dot product prices calls, schedules, search effort and
//! extraction. For a fixed input and rule set, [Exploration] and the scheduler change
//! the saturated graph. Call and traversal policies can change the input
//! or select a different rule set before entering the optimizer.
//! Types, proven equality, dirty tracking, demand, acyclicity and hard
//! limits constrain the alternatives a model can compare.

mod action_key;
pub mod allocation;
mod coefficients;
pub mod focus;
pub mod image;
pub mod interleave;
pub mod peel;
pub mod runs;
pub mod visit;
pub use coefficients::{CoefficientError, Coefficients, DecisionSchema, budget};

use super::{CostModel, EClassId, ENode, RuleId};
use crate::ir::{OpKind, Variance};
use crate::search::runtime::tiles::cache_cost::DecisionMatrix;
use std::{collections::BTreeMap, fmt, sync::Arc};

/// The prices passed through optimization, including named child programs.
#[derive(Clone, Debug, Default)]
pub struct SearchModel {
    /// Saturation policy. Changing this changes the graph cache key.
    pub exploration: Exploration,
    /// Hardware op prices, fold priors and extraction policy.
    pub costs: CostModel,
    /// Calls, inlining and storage at a program boundary.
    pub calls: DecisionMatrix,
    /// Exact worker coverage, separate from the admission of cached images.
    pub bands: image::Bands,
    /// Price closed calls and repeated implementations.
    pub boundary: crate::search::runtime::tiles::invocation::Matrix,
    /// Whether to search column products or reuse an ordinary row program.
    pub columns: columns::Matrix,
    /// Independent full vectors per native column trip.
    pub interleave: interleave::Matrix,
    /// Vertical samples per thread in a partitioned tile.
    pub runs: runs::Matrix,
    /// Placement of equivalent tests in the native schedule.
    pub guards: guards::Matrix,
    /// Which spatial sweep should issue the inner stores.
    pub sweep: crate::search::runtime::tiles::sweep::Matrix,
    /// Representation of a surviving exact reduction counter.
    pub induction: induction::Matrix,
    /// Full frame versus proven traversal alternatives.
    pub traversal: crate::search::runtime::tiles::traversal::Matrix,
    /// Repricing of work across a sequence of frames.
    pub temporal: crate::search::runtime::temporal::Matrix,
    /// The target's register allocator: loop carries and evictions.
    pub allocation: allocation::Matrix,
}

impl SearchModel {
    /// Immutable production defaults for callers without overrides.
    #[must_use]
    pub fn production() -> &'static Self {
        static MODEL: std::sync::LazyLock<SearchModel> =
            std::sync::LazyLock::new(SearchModel::default);
        &MODEL
    }

    /// Initialize expression costs, call prices and allocator weights from
    /// the same platform [`CostModel`]. A later reweight overrides the prior.
    #[must_use]
    pub fn from_cost_model(costs: CostModel) -> Self {
        let calls = DecisionMatrix::from_cost_model(&costs);
        let allocation = allocation::Matrix::from_platform(costs.platform_vector());
        Self {
            allocation,
            costs,
            calls,
            ..Self::default()
        }
    }

    pub(crate) fn evaluator(&self) -> &Evaluator {
        &self.costs.extraction.evaluator
    }

    /// The same coefficients used by the DP and final term pricing.
    pub fn extraction_mut(&mut self) -> &mut Extraction {
        &mut self.costs.extraction
    }

    /// Supply priorities for a batch of legal scheduling alternatives.
    /// Each row contains one input vector and its stock linear score.
    /// Return one priority per row in input order. Lower priorities run
    /// first except for temporal bindings and cuts, which maximize benefit.
    /// Each site retains its normal tie rule. Return the row scores unchanged
    /// for schedules that the model does not specialize. Each nonempty batch
    /// has a single column layout. A mismatched output length panics at the site.
    /// On the single Refresh row the result is the number of admissions
    /// before reconsidering the frontier. Zero retains the ordinary cadence.
    /// This cannot change the total application, time or growth allowances.
    /// The scheduler never replaces the extraction cost function.
    ///
    /// A scheduler may be called concurrently. It has no graph access or
    /// cache identity, so runtime saturation bypasses the graph cache.
    ///
    /// ```text
    /// use pixelflow::search::{Saturate, egraph::decision::{SearchModel, Site}};
    ///
    /// let model = SearchModel::default().with_scheduler(|rows| {
    ///     if matches!(rows[0].site, Site::Rule(_)) {
    ///         return (0..rows.len() as u128).rev().collect();
    ///     }
    ///     rows.iter().map(|row| row.score).collect()
    /// });
    /// let pass = Saturate::macro_tier().with_search(&model);
    /// ```
    #[must_use]
    pub fn with_scheduler(
        mut self,
        f: impl Fn(&[Observation<'_>]) -> Vec<u128> + Send + Sync + 'static,
    ) -> Self {
        self.extraction_mut().evaluator.scheduler = Some(Arc::new(f));
        self
    }

    /// Price bound rewrites inside the same legal proposal loop as the host ranker.
    /// A training policy may reorder candidates but cannot withhold them.
    #[cfg(feature = "provenance-journal")]
    #[must_use]
    pub fn with_edit_priority(
        mut self,
        rank: impl Fn(super::BoundEdit<'_>) -> u8 + Send + Sync + 'static,
    ) -> Self {
        let trace = &mut self.extraction_mut().evaluator;
        assert!(
            trace.rewrite_ranks.is_none() && trace.edits.is_none(),
            "duplicate edit ranker"
        );
        trace.edits = Some(Arc::new(rank));
        self
    }

    /// Bound admissions from one immutable ranked frontier. A refresh is an
    /// ordinary rebuild and sweep, charged against the same run limits.
    /// A constant row fixes the cadence across the ranked and neutral
    /// arms of a comparison. With no ranking, ties use scan order.
    #[must_use]
    pub fn with_refresh_interval(mut self, interval: core::num::NonZeroU64) -> Self {
        self.exploration.refresh = refresh::Weights {
            fixed: u32::try_from(interval.get()).expect("refresh interval exceeds u32"),
            ..refresh::Weights::ZERO
        };
        self
    }

    /// Observe actual applications after replay masks and admission. The
    /// target names the proposal on the pre-commit frontier. Ordinals are
    /// one-based within this saturation and include no-op applications.
    #[cfg(feature = "provenance-journal")]
    #[must_use]
    pub fn observe_edit_commits(
        mut self,
        observe: impl Fn(super::RewriteTarget, u64) + Send + Sync + 'static,
    ) -> Self {
        let trace = &mut self.extraction_mut().evaluator;
        assert!(
            trace.commits.replace(Arc::new(observe)).is_none(),
            "duplicate commit observer"
        );
        self
    }

    /// Rank legal proposals across the dirty rules of one sweep, using a
    /// table prepared once by the host. Requires an application budget.
    /// Ties use the existing rule, class and member order. Bindings still
    /// come from the matched rule. Like a callback, bypasses saturation caching.
    #[must_use]
    pub fn with_rewrite_ranks(mut self, table: Arc<super::RankTable>) -> Self {
        self.extraction_mut().evaluator.rewrite_ranks = Some(table);
        self
    }

    /// Override priorities among the legal bindings of one matched rule.
    /// The callback cannot insert alternatives or change their implementation.
    /// Like a traversal callback, this has no persistent cache identity.
    #[must_use]
    pub fn with_binding_rank(
        mut self,
        f: impl Fn(Observation<'_>, u64) -> u128 + Send + Sync + 'static,
    ) -> Self {
        self.extraction_mut().evaluator.binding_rank = Some(Arc::new(f));
        self
    }

    /// Observe e-graph scores, including on worker threads.
    /// The slices are borrowed for the duration of each call only.
    #[must_use]
    pub fn observe(mut self, f: impl Fn(Observation<'_>) + Send + Sync + 'static) -> Self {
        self.extraction_mut().evaluator.observer = Some(Arc::new(f));
        self
    }

    /// Collect local pricing evidence without intercepting the caller's trace.
    #[must_use]
    pub(crate) fn also_observe(
        mut self,
        f: impl Fn(Observation<'_>) + Send + Sync + 'static,
    ) -> Self {
        let prior = self.extraction_mut().evaluator.observer.take();
        self.observe(move |row| {
            if let Some(trace) = &prior {
                trace(row);
            }
            f(row);
        })
    }
}

/// Correlates alternatives within one search trace. Only equality and
/// hashing are meaningful. The token cannot be used to query a graph.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct Group(pub(super) usize);

impl Group {
    pub(super) fn of(class: EClassId) -> Self {
        Self(class.index())
    }
}

/// Identifies an alternative in a decision. The column names and values
/// travel with it in [Observation].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Site {
    /// Append a later block to its earlier sibling on the same edge.
    JoinGuards,
    /// Retain a repeated test and keep the shorter live ranges.
    SeparateGuards,
    /// Offer the exact combined guard for a chain of selections.
    FactorGuard(Group),
    /// Keep only the original chain.
    KeepChain(Group),
    /// Offer a back peel of a known range that also admits halving.
    OfferPeel(Group),
    /// Leave a splittable range to other rules.
    SkipPeel(Group),
    /// A budget band. Minimum loss wins, ties in preset order.
    Band(&'static str),
    /// Proposed allowance before floor and hard ceiling.
    Growth(&'static str),
    /// Minimum proposed class allowance for the chosen tier.
    Floor(&'static str),
    /// Rewrite sweep allowance for the chosen tier.
    Iterations(&'static str),
    /// Applications available under the preset.
    Applications(&'static str),
    /// Worklist allowance immediately after a productive rule scan.
    PartialRebuild(RuleId),
    /// Maximum admissions before rescanning the ranked frontier.
    Refresh,
    /// Rule scan order within a round.
    Rule(RuleId),
    /// One deduplicated candidate from the learned guide.
    Guided(RuleId, Group),
    /// Class order within one rule scan.
    Class(RuleId, Group),
    /// Position of a matching class member within a rule's scan.
    Match(RuleId, Group, usize),
    /// A legal operand binding at one matched node. The tag identifies
    /// the node within the class, the ordinal the binding within this scan.
    RewriteBinding(RuleId, Group, u64, usize),
    /// Rank of a member within a tree DP class.
    TreeMember(Group, usize),
    /// Rank of a member within a DAG DP class.
    SharedMember(Group, usize),
    /// Secondary score for a tree candidate at equal primary rank.
    TreeMemberTie(Group, usize),
    /// Secondary score for a sharing-aware candidate at equal primary rank.
    SharedMemberTie(Group, usize),
    /// A class in component refinement, before testing its late members.
    ComponentVisit(Group),
    /// A class in the shared root projection.
    RootVisit(Group),
    /// A member in component refinement.
    ComponentAlternative(Group, usize),
    /// A member offered for repricing in root context.
    RootAlternative(Group, usize),
    /// Schedule a ready class in the current component.
    Ready(Group),
    /// Optional extraction credits per settled problem.
    ExtractionAllowance,
    /// Work charged before optional refinement.
    ExtractionWork,
    /// Revisit a class within a component.
    Component(Group),
    /// Revisit a reachable class under the shared root.
    Revisit(Group),
    /// A member's work excluding its operands, by op and dependency.
    Own(Option<OpKind>, Variance),
    /// A fold with at least one value bound. Exact ranges need no estimate.
    Trips,
    /// Unknown demand in an If. Known demand is a proof.
    Arms,
    /// Cost of doing a second extraction pass.
    RunShared,
    /// Cost of staying with tree extraction.
    KeepTree,
    /// Routing work of a mixed-width implementation, indexed by the same trial.
    Routing(usize),
    /// One complete implementation of a constrained consumer, in trial order.
    Precision {
        /// Zero-based trial in this extraction.
        trial: usize,
        /// Elements per vector issued by the backend.
        lanes: u32,
    },
    /// The settled tree candidate.
    Tree,
    /// The settled sharing-aware candidate.
    Shared,
    /// One cache or call boundary row.
    Call(&'static str),
    /// Guarded demand estimate.
    Activity,
    /// Search for a materialized plane.
    OfferPlane,
    /// Continue without a plane.
    SkipPlane,
    /// A temporal extraction operation or child reference.
    Temporal(Option<OpKind>),
    /// One uniform binding.
    Binding(crate::ir::arena::UniformIdentity),
    /// Budget for acquiring binding evidence.
    BindingBudget,
    /// Candidate cut in the materialization frontier.
    Cut(OpKind, Variance),
    /// Ordinary traversal over the full frame.
    Frame([u32; 2]),
    /// Row-major schedule for this rectangle and SIMD width.
    SweepRows([u32; 2], u32),
    /// Batch-major schedule for this rectangle and SIMD width.
    SweepColumns([u32; 2], u32),
    /// Advance the sample and reduce a lane comparison to branch.
    SampleCounter,
    /// Advance an exact index and project it where samples are demanded.
    IndexCounter,
    /// A legal tiling.
    Tile([u32; 2]),
    /// One optional expression expansion, by its source position.
    Expansion(usize),
    /// Search the rule vocabulary supporting adjacent SIMD batches.
    SearchColumns,
    /// Use the usual row program, reusing it within this compilation.
    OrdinaryRows,
    /// A legal product width in vectors.
    Product(u32),
    /// A legal grouping of independent column vectors.
    Interleave(u32),
    /// A legal number of samples per thread on a tile.
    RunHeight(u32),
    /// Holding a value in a register across a loop: the value, then the loop.
    Carry(u64, usize),
    /// Vector registers a loop's body keeps.
    VectorReserve,
    /// General registers a loop's body keeps.
    GeneralReserve,
    /// Opmask registers a loop's body keeps.
    OpmaskReserve,
    /// Giving up the register of one value.
    Evict(u64),
    /// Secondary score for an eviction at equal primary cost.
    EvictTie(u64),
    /// Order of equally beneficial loop carries.
    CarryTie(u64),
    /// Overlapping loops competing for the same carry.
    CarryScope(u64),
    /// Final eviction order after cost and distance.
    EvictOrder(u64),
    /// Order of making pinned reads resident.
    ReadOrder(u64),
    /// Order of spilling uncarried residents at a loop head.
    FlushOrder(u64),
    /// Order of ready parallel moves at a latch.
    MoveOrder(u64),
    /// Order of binding incoming loop arguments.
    ParameterOrder(u64),
    /// Order of narrow values whose intervals begin together.
    NarrowOrder(u64),
    /// Order of dominating spill points, starting at the outermost completed loop exit.
    StoreOrder(u64),
    /// Order of carried parameters competing for the same update.
    HomeOrder(u64),
    /// Cost of taking a free register, a dying read or a loop home.
    Reuse(u64, u8),
    /// Physical register order at equal reuse cost.
    Register(u64, u8),
    /// Choice among equivalent destructive encodings.
    Retie(u64, usize),
    /// Reuse of a free narrow frame slot.
    NarrowSlot(u64, u64),
    /// Reuse of a disjoint vector slot.
    VectorSlot(u64, u64),
    /// Place a repeatable definition on demand.
    Rematerialize(u64),
    /// Place a repeatable definition once and allow spilling.
    Materialize(u64),
}

/// Comparison key after applying a learned operand price. Preserve the
/// independently replayable unsigned dot product in [Observation::score].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireRank {
    /// Sum of signed prices in quarter units of the base score.
    pub adjustment: i128,
    /// Actual unsigned key, including the signed-order bias or saturation.
    pub key: u128,
}

/// A borrowed row and the exact integer score before consumer bounds.
#[derive(Clone, Copy, Debug)]
pub struct Observation<'a> {
    /// Which comparison this observation belongs to.
    pub site: Site,
    /// Stable column order.
    pub columns: &'static [&'static str],
    /// Raw measurements in column order.
    pub inputs: &'a [u128],
    /// Coefficients in column order.
    pub weights: &'a [u32],
    /// Checked dot product.
    pub score: u128,
    /// Final priority for a scheduled row, available to the observer.
    /// Absent for arithmetic prices and while requesting priorities.
    pub priority: Option<u128>,
    /// Present on the primary member and whole-root comparisons when a
    /// checkpoint is active. Tie scores retain the ordinary linear units.
    pub wire: Option<WireRank>,
}

/// A coefficient vector or matrix with the names of its columns.
/// Both the observer and the scheduling policy use this order.
pub(crate) struct Columns<T>(pub(crate) &'static [&'static str], pub(crate) T);

impl<'a> Observation<'a> {
    fn linear<const N: usize>(
        site: Site,
        inputs: &'a [u128; N],
        Columns(columns, weights): Columns<&'a [u32; N]>,
    ) -> Self {
        assert_eq!(
            columns.len(),
            N,
            "wrong decision vector width at {}",
            site.row()
        );
        Self {
            site,
            columns,
            inputs,
            weights,
            score: crate::search::decision::dot(*inputs, *weights),
            priority: None,
            wire: None,
        }
    }
}

/// The same exploration prices and scheduling callbacks govern all
/// proposals made during one saturation.
#[derive(Clone, Copy)]
pub(crate) struct ExplorationOrder<'a> {
    pub(crate) policy: &'a Exploration,
    pub(crate) evaluator: &'a Evaluator,
}

type Observer = dyn Fn(Observation<'_>) + Send + Sync;
type BindingRank = dyn Fn(Observation<'_>, u64) -> u128 + Send + Sync;
type Scheduler = dyn Fn(&[Observation<'_>]) -> Vec<u128> + Send + Sync;

#[cfg(feature = "provenance-journal")]
type EditPriority = dyn Fn(super::BoundEdit<'_>) -> u8 + Send + Sync;

#[derive(Clone, Default)]
pub(crate) struct Evaluator {
    focus: Option<Arc<focus::Focus>>,
    #[cfg(feature = "provenance-journal")]
    read_probe: Option<Arc<focus::ReadProbe>>,
    stable_focus: bool,
    members: Option<Arc<focus::Members>>,
    observer: Option<Arc<Observer>>,
    scheduler: Option<Arc<Scheduler>>,
    binding_rank: Option<Arc<BindingRank>>,
    #[cfg(feature = "provenance-journal")]
    pub(crate) edits: Option<Arc<EditPriority>>,
    #[cfg(feature = "provenance-journal")]
    pub(crate) commits: Option<Arc<dyn Fn(super::RewriteTarget, u64) + Send + Sync>>,
    pub(crate) rewrite_ranks: Option<Arc<super::RankTable>>,
}

impl fmt::Debug for Evaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Evaluator")
            .field("observer", &self.observer.is_some())
            .field("scheduler", &self.has_scheduler())
            .finish()
    }
}

impl Evaluator {
    pub(crate) const LINEAR: Self = Self {
        #[cfg(feature = "provenance-journal")]
        read_probe: None,
        focus: None,
        stable_focus: false,
        members: None,
        observer: None,
        scheduler: None,
        binding_rank: None,
        #[cfg(feature = "provenance-journal")]
        edits: None,
        #[cfg(feature = "provenance-journal")]
        commits: None,
        rewrite_ranks: None,
    };

    pub(crate) fn enabled(&self) -> bool {
        self.observer.is_some() || self.has_scheduler()
    }

    /// An observer cannot change a comparison. Its replay of a proved
    /// rejection spends no more logical credits than the unobserved run.
    pub(super) fn fixed_comparisons(&self) -> bool {
        self.scheduler.is_none() && (self.focus.is_none() || self.stable_focus)
    }

    /// Only skip the actual calls when nobody needs their observations.
    pub(crate) fn reusable(&self) -> bool {
        self.observer.is_none() && self.fixed_comparisons()
    }

    pub(crate) fn has_binding_rank(&self) -> bool {
        self.binding_rank.is_some()
    }

    pub(crate) fn has_scheduler(&self) -> bool {
        #[cfg(feature = "provenance-journal")]
        if self.edits.is_some() || self.commits.is_some() {
            return true;
        }
        self.focus.is_some()
            || self.scheduler.is_some()
            || self.binding_rank.is_some()
            || self.rewrite_ranks.is_some()
    }

    /// Each row of the design matrix stays paired with its own weights.
    /// An external scheduler sees the same batch as the linear model.
    pub(crate) fn schedule<const N: usize>(
        &self,
        columns: &'static [&'static str],
        rows: &[(Site, [u128; N], [u32; N])],
    ) -> Vec<u128> {
        if rows.is_empty() {
            return Vec::new();
        }
        let projected = rows.iter().map(|(site, inputs, weights)| {
            Observation::linear(*site, inputs, Columns(columns, weights))
        });
        if !self.enabled() {
            return projected.map(|row| row.score).collect();
        }
        let batch: Vec<_> = projected.collect();
        let scores = match &self.scheduler {
            Some(schedule) => schedule(&batch),
            None => batch.iter().map(|row| row.score).collect(),
        };
        assert_eq!(
            scores.len(),
            batch.len(),
            "scheduler must return one priority per row at {}",
            batch[0].site.row()
        );
        if let Some(observer) = &self.observer {
            for (row, &priority) in batch.into_iter().zip(&scores) {
                observer(Observation {
                    priority: Some(priority),
                    ..row
                });
            }
        }
        scores
    }

    /// Stable argsort over a batch with one common coefficient vector.
    pub(crate) fn ordered<T, const N: usize>(
        &self,
        items: impl IntoIterator<Item = T>,
        Columns(columns, weights): Columns<[u32; N]>,
        mut measure: impl FnMut(&T) -> (Site, [u128; N], focus::Local),
    ) -> Vec<T> {
        let items: Vec<_> = items.into_iter().collect();
        let rows: Vec<_> = items
            .iter()
            .map(|item| {
                let (site, input, local) = measure(item);
                (site, input, local.row(site, columns, weights))
            })
            .collect();
        let mut ranked: Vec<_> = self
            .schedule(columns, &rows)
            .into_iter()
            .zip(items)
            .collect();
        ranked.sort_by_key(|(priority, _)| *priority);
        ranked.into_iter().map(|(_, item)| item).collect()
    }

    /// A zero row ties the entire scan. With neither callback installed,
    /// stable ordering lets a bounded scan consume only the prefix it needs.
    pub(crate) fn scan<T, const N: usize>(
        &self,
        items: impl Iterator<Item = T>,
        Columns(columns, weights): Columns<[u32; N]>,
        measure: impl FnMut(&T) -> (Site, [u128; N], focus::Local),
    ) -> impl Iterator<Item = T> {
        let (source, ranked) = if weights == [0; N] && !self.enabled() {
            (Some(items), None)
        } else {
            (
                None,
                Some(self.ordered(items, Columns(columns, weights), measure)),
            )
        };
        source
            .into_iter()
            .flatten()
            .chain(ranked.into_iter().flatten())
    }

    /// Compare alternatives with the same input and distinct weights.
    pub(crate) fn priorities<const R: usize, const N: usize>(
        &self,
        sites: [Site; R],
        input: [u128; N],
        Columns(columns, weights): Columns<[[u32; N]; R]>,
    ) -> [u128; R] {
        let rows: [_; R] = std::array::from_fn(|i| (sites[i], input, weights[i]));
        self.schedule(columns, &rows)
            .try_into()
            .expect("validated priority count")
    }

    /// Arithmetic measurements, such as budgets and member prices, stay
    /// in their original units. Only scheduling uses external priorities.
    pub(crate) fn project<const R: usize, const N: usize>(
        &self,
        sites: [Site; R],
        input: [u128; N],
        Columns(columns, weights): Columns<[[u32; N]; R]>,
    ) -> [u128; R] {
        std::array::from_fn(|i| self.price(sites[i], columns, input, weights[i]))
    }

    #[inline]
    fn comparison(
        &self,
        mut row: Observation<'_>,
        adjust: impl FnOnce(u128) -> Option<WireRank>,
    ) -> u128 {
        row.wire = adjust(row.score);
        if let Some(observer) = &self.observer {
            observer(row);
        }
        row.wire.map_or(row.score, |r| r.key)
    }

    #[inline]
    pub(crate) fn price<const N: usize>(
        &self,
        site: Site,
        columns: &'static [&'static str],
        inputs: [u128; N],
        weights: [u32; N],
    ) -> u128 {
        let row = Observation::linear(site, &inputs, Columns(columns, &weights));
        if let Some(observer) = &self.observer {
            observer(row);
        }
        row.score
    }
}

/// Input size for a tier loss or a class allowance.
pub mod size {
    crate::search::decision::features! {
        /// Intercept.
        fixed,
        /// Hash-consed input classes.
        classes,
    }
}

/// Application budget after the class allowance is known.
pub mod allowance {
    crate::search::decision::features! {
        /// Intercept.
        fixed,
        /// Hash-consed input classes.
        classes,
        /// Bounded class allowance.
        minted,
    }
}

/// How much of the current frontier to consume before rescanning.
/// This bounds a sweep within the original application and iteration limits.
pub mod refresh {
    crate::search::decision::features! {
        /// Intercept.
        fixed,
        /// Classes minted so far.
        classes,
        /// Applications left in this run, or zero without a fixed allowance.
        remaining,
    }
}

/// Partial congruence maintenance between deterministic rule scans.
pub mod rebuild {
    crate::search::decision::features! {
        /// One productive scan.
        fixed,
        /// Unions made by the rule.
        changes,
        /// Worklist length before this partial rebuild.
        pending,
        /// Classes allocated so far.
        classes,
    }
}

/// One search alternative. Iterations are a stop limit, never a clock.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Tier {
    /// Loss of choosing this tier at the input size.
    pub loss: size::Weights,
    /// Unclamped class budget.
    pub growth: size::Weights,
    /// Minimum class allowance.
    pub floor: size::Weights,
    /// Maximum complete sweeps.
    pub iterations: size::Weights,
}

/// Opportunity to guard work shared by different arms of a conditional.
pub mod chain {
    crate::search::decision::features! {
        /// One candidate.
        fixed,
        /// Conditionals in the maximal chain.
        arms,
        /// Distinct classes needed by later masks.
        later_masks,
        /// Shared computations absent from all masks and the fallback.
        shared,
    }
}

/// Priority of offering a reachable alternative before the class cap.
pub mod expansion {
    crate::search::decision::features! {
        /// Advisory pressure to keep a named boundary.
        deferred,
        /// Distinct candidate body nodes.
        nodes,
        /// References in this body.
        calls,
        /// Fold scopes in this body.
        folds,
        /// Operand edges in this body.
        operands,
    }
}

/// Rule ordering. Ties retain registration order.
pub mod rule {
    crate::search::decision::features! {
        /// Vocabulary-specific priority (lower scans first).
        prior,
        /// Ordinal within the registered rule set.
        position,
        /// A rule with no root-shape restriction.
        unrestricted,
        /// Number of indexed root shapes.
        kinds,
        /// Graph mutations since this rule's last complete scan began.
        mutations,
        /// Classes already allocated at the start of this sweep.
        classes,
        /// Additional classes allowed by the current cap.
        room,
        /// Rule applications committed since the graph was built.
        applications,
    }
}

impl rule::Weights {
    pub(super) const BY_PRIOR: Self = Self {
        prior: 1,
        ..Self::ZERO
    };
}

/// Class ordering among the possible matches of one rule.
pub mod class {
    crate::search::decision::features! {
        /// Canonical class index.
        index,
        /// Number of members already available.
        members,
        /// Total operand edges in this class, including repeats.
        operands,
        /// Zero when a literal is already available.
        without_literal,
    }
}

/// Order of matching members in a dirty class.
pub mod scan {
    crate::search::decision::features! {
        /// Position in the class.
        position,
        /// Number of direct operands.
        operands,
        /// Number of distinct direct operands.
        distinct,
        /// Zero on a literal.
        nonliteral,
    }
}

impl scan::Inputs {
    pub(crate) fn observe(position: usize, node: &ENode) -> Self {
        let operands = node.children_slice();
        let distinct = operands
            .iter()
            .enumerate()
            .filter(|(i, c)| !operands[..*i].contains(c))
            .count();
        Self {
            position: position as u128,
            operands: operands.len() as u128,
            distinct: distinct as u128,
            nonliteral: u128::from(node.literal().is_none()),
        }
    }
}

/// Rank bindings of the same rule at the same root. For factoring,
/// the four port indicators are the one-hot coordinates in L Rᵀ.
pub mod binding {
    use super::{Evaluator, Group, RuleId, Site};
    use crate::ir::OpKind;
    use crate::search::egraph::{EClassId, EGraph, RewriteAction};

    crate::search::decision::features! {
        /// Member positions of the two operands before matching.
        left_member,
        /// Right operand's member position.
        right_member,
        /// Declared port order. For factoring this is port zero on both sides.
        ordered,
        /// Common producer in port one on the right.
        swap_right,
        /// Common producer in port one on the left.
        swap_left,
        /// Common producer in port one on both sides.
        swap_both,
        /// The entire left and right operands were interchanged.
        swap_root,
        /// Fresh producers after hash-consing against the current graph.
        minted,
        /// Legal bindings remaining after this choice.
        from_end,
    }

    /// The full choice at the scanned snapshot, retained only with
    /// explicit training capture and attached only by the commit point.
    #[cfg(feature = "provenance-journal")]
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Selection {
        pub tag: u64,
        pub alternatives: Vec<Inputs>,
        pub weights: Weights,
        pub chosen: usize,
    }

    /// A unary operand occupies port zero. In a commuted match, keep
    /// positions relative to the original root.
    #[derive(Clone, Copy)]
    pub(crate) enum Operand {
        Left(EClassId),
        Right(EClassId),
        Swapped(EClassId),
    }

    impl Operand {
        /// Lazily project all binary members satisfying this operator.
        pub(crate) fn binary(
            self,
            graph: &EGraph,
            op: OpKind,
        ) -> impl Iterator<Item = (Inputs, EClassId, EClassId)> + '_ {
            let class = match self {
                Self::Left(id) | Self::Right(id) | Self::Swapped(id) => id,
            };
            graph
                .nodes(class)
                .enumerate()
                .filter_map(move |(position, node)| {
                    if node.op() != Some(op) {
                        return None;
                    }
                    let (a, b) = node.binary_operands()?;
                    let mut row = Inputs::default();
                    match self {
                        Self::Left(_) => row.left_member = position as u128,
                        Self::Right(_) | Self::Swapped(_) => row.right_member = position as u128,
                    }
                    if matches!(self, Self::Swapped(_)) {
                        row.swap_root = 1;
                    } else {
                        row.ordered = 1;
                    }
                    Some((row, a, b))
                })
        }
    }

    /// A candidate root in its owning equivalence class, before any rewrite.
    #[derive(Clone, Copy)]
    pub struct Member<'a> {
        /// Class admitting this member.
        pub class: EClassId,
        /// Actual member selected for matching.
        pub node: &'a super::ENode,
    }

    /// A rule supplies a lazy stream of legal edits. Only the runner
    /// constructs the ordering context, and only the winner consumes budget.
    #[derive(Clone, Copy)]
    pub struct Order<'a> {
        pub(crate) peel: super::peel::Admission<'a>,
        pub(crate) weights: Weights,
        pub(crate) trace: &'a Evaluator,
        pub(crate) site: Option<(RuleId, Group, u64)>,
        #[cfg(feature = "provenance-journal")]
        pub(crate) capture: Option<&'a std::cell::Cell<Option<Box<Selection>>>>,
    }

    impl Order<'_> {
        pub(crate) const FIRST: Self = Self {
            peel: super::peel::Admission::DEFAULT,
            weights: Weights::ZERO,
            trace: &Evaluator::LINEAR,
            site: None,
            #[cfg(feature = "provenance-journal")]
            capture: None,
        };

        /// Minimize the named row with stable ties. With no observer, a
        /// zero score proves that no later nonnegative row can improve it.
        pub fn select(
            self,
            graph: &EGraph,
            choices: impl Iterator<Item = (Inputs, RewriteAction)>,
        ) -> Option<RewriteAction> {
            self.select_row(graph, choices).map(|(_, action)| action)
        }

        /// Keep the selected row for optional routing counters. A measured
        /// selection must not run the matcher a second time.
        pub(crate) fn select_row(
            self,
            graph: &EGraph,
            mut choices: impl Iterator<Item = (Inputs, RewriteAction)>,
        ) -> Option<(Inputs, RewriteAction)> {
            #[cfg(feature = "provenance-journal")]
            let record = self.capture.is_some();
            #[cfg(not(feature = "provenance-journal"))]
            let record = false;
            let observe = self.trace.enabled() || record;
            if self.weights == Weights::ZERO && !observe {
                return choices.next();
            }
            let (rule, group, tag) = self.site.expect("ranked bindings need a matched site");
            let mut best = None;
            let mut pending = Default::default();
            // A reverse ordinal requires the stream length. Retain the
            // support only for that row or for complete offline observations.
            let buffer = (observe || self.weights.from_end != 0)
                .then(|| choices.by_ref().collect::<Vec<_>>());
            let count = buffer.as_ref().map(Vec::len);
            let remaining = if buffer.is_some() {
                None
            } else {
                Some(choices)
            };
            #[cfg(feature = "provenance-journal")]
            let mut inputs = Vec::new();
            for (ordinal, (mut input, action)) in buffer
                .into_iter()
                .flatten()
                .chain(remaining.into_iter().flatten())
                .enumerate()
            {
                if let Some(n) = count {
                    input.from_end = (n - 1 - ordinal) as u128;
                }
                if self.weights.minted != 0 || observe {
                    input.minted = graph.predicted_growth(&action, &mut pending) as u128;
                }
                let site = Site::RewriteBinding(rule, group, tag, ordinal);
                let local = self.trace.local("explore", &|path| {
                    let g = graph.as_frozen();
                    let class = EClassId::from_index(group.0);
                    let node = g
                        .node_for_tag(class, crate::search::egraph::provenance::ENodeId(tag))
                        .expect("missing matched member");
                    if let [port @ (0 | 1), tail @ ..] = path {
                        let child = *node.children_slice().get(usize::from(*port))?;
                        if tail.first() == Some(&u16::MAX) {
                            return super::focus::class(g, child, tail);
                        }
                        let idx = [input.left_member, input.right_member][usize::from(*port)];
                        let actual = g
                            .nodes(child)
                            .nth(usize::try_from(idx).expect("binding index overflow"))?;
                        return super::focus::member(g, actual, tail);
                    }
                    super::focus::member(g, node, path)
                });
                let weights = local.row(site, COLUMNS, self.weights.row());
                let score = if let Some(rank) = &self.trace.binding_rank {
                    let inputs = input.row();
                    let mut row = super::Observation::linear(
                        site,
                        &inputs,
                        super::Columns(COLUMNS, &weights),
                    );
                    let key = rank(row, input.action_key(rule, graph, &action));
                    if let Some(observer) = &self.trace.observer {
                        row.priority = Some(key);
                        observer(row);
                    }
                    key
                } else {
                    self.trace.price(site, COLUMNS, input.row(), weights)
                };
                #[cfg(feature = "provenance-journal")]
                if record {
                    inputs.push(input);
                }
                if best
                    .as_ref()
                    .is_none_or(|&(previous, _, _, _)| score < previous)
                {
                    best = Some((score, ordinal, (input, action), weights));
                }
                if score == 0 && !observe {
                    break;
                }
            }
            let (_, _chosen, action, _weights) = best?;
            #[cfg(feature = "provenance-journal")]
            if let Some(capture) = self.capture {
                let mut weights = self.weights;
                for ((_, slot), value) in weights.named_mut().into_iter().zip(_weights) {
                    *slot = value;
                }
                let selection = Selection {
                    tag,
                    alternatives: inputs,
                    weights,
                    chosen: _chosen,
                };
                assert!(
                    capture.replace(Some(Box::new(selection))).is_none(),
                    "more than one binding decision at one rewrite"
                );
            }
            Some(action)
        }
    }
}

/// Order after scoring and deduplication by an explicit external guide.
pub mod guided {
    crate::search::decision::features! {
        /// Number of candidates preferred by the guide.
        ahead,
        /// Matching members in this candidate.
        matches,
        /// Supplied vocabulary-specific priority.
        prior,
        /// Members already available in this class.
        members,
    }
}

impl guided::Weights {
    /// Exactly the supplied guide's preference, including ties.
    pub(super) const BY_SCORE: Self = Self {
        ahead: 1,
        ..Self::ZERO
    };
}

/// All expression-dependent settings that can change the saturation result.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Exploration {
    /// First alternative in a tie.
    pub blitz: Tier,
    /// Second alternative in a tie.
    pub rapid: Tier,
    /// Last alternative in a tie.
    pub classical: Tier,
    /// Preset application budget. Explicit budgets retain precedence.
    pub applications: allowance::Weights,
    /// Items to process between productive rule scans. A sweep still ends with full closure.
    pub rebuild: rebuild::Weights,
    /// Zero preserves the ordinary scan schedule. Otherwise compare all
    /// dirty rules together and admit at most the scored number of edits.
    pub refresh: refresh::Weights,
    /// Cost of proposing a combined guard, after checking speculation safety.
    pub factor_guard: chain::Weights,
    /// Cost of keeping the original conditional chain alone. Wins ties.
    pub keep_chain: chain::Weights,
    /// Whether to explore peeling where halving can also shrink the range.
    pub peel: peel::Matrix,
    /// Ordering of optional expansions under the insertion budget.
    pub expansion: expansion::Weights,
    /// Rule scan order for the deterministic sweep.
    pub rule: rule::Weights,
    /// Per-rule observations. Unlisted rules have neutral priority zero.
    pub priorities: BTreeMap<RuleId, u32>,
    /// Class scan order within each rule.
    pub class: class::Weights,
    /// Member order within a class.
    pub scan: scan::Weights,
    /// Legal bindings within a single rule and matching node.
    pub binding: binding::Weights,
    /// Learned-guide ordering, used instead of the deterministic sweep.
    pub guided: guided::Weights,
}

impl Exploration {
    /// The original 10/50 breakpoints are intersections of three losses.
    /// Earlier tiers win exactly at the intersections.
    pub const DEFAULT: Self = Self {
        blitz: Tier {
            loss: size::Weights {
                fixed: 0,
                classes: 2,
            },
            growth: size::Weights {
                fixed: 500,
                classes: 0,
            },
            floor: size::Weights {
                fixed: 1,
                classes: 0,
            },
            iterations: size::Weights {
                fixed: 20,
                classes: 0,
            },
        },
        rapid: Tier {
            loss: size::Weights {
                fixed: 10,
                classes: 1,
            },
            growth: size::Weights {
                fixed: 2_000,
                classes: 0,
            },
            floor: size::Weights {
                fixed: 1,
                classes: 0,
            },
            iterations: size::Weights {
                fixed: 50,
                classes: 0,
            },
        },
        classical: Tier {
            loss: size::Weights {
                fixed: 60,
                classes: 0,
            },
            growth: size::Weights {
                fixed: 0,
                classes: super::saturate::CLASSICAL_CLASSES_PER_INSERTED_CLASS as u32,
            },
            floor: size::Weights {
                fixed: super::saturate::CLASSICAL_CLASS_FLOOR as u32,
                classes: 0,
            },
            iterations: size::Weights {
                fixed: 100,
                classes: 0,
            },
        },
        applications: allowance::Weights {
            minted: super::saturate::APPLICATIONS_PER_CLASS as u32,
            ..allowance::Weights::ZERO
        },
        refresh: refresh::Weights::ZERO,
        rebuild: rebuild::Weights {
            fixed: 256,
            ..rebuild::Weights::ZERO
        },
        factor_guard: chain::Weights::ZERO,
        keep_chain: chain::Weights {
            shared: 1,
            ..chain::Weights::ZERO
        },
        peel: peel::Matrix::DEFAULT,
        expansion: expansion::Weights {
            deferred: 1,
            nodes: 1,
            ..expansion::Weights::ZERO
        },
        rule: rule::Weights::BY_PRIOR,
        priorities: BTreeMap::new(),
        class: class::Weights::ZERO,
        scan: scan::Weights::ZERO,
        binding: binding::Weights::ZERO,
        guided: guided::Weights::BY_SCORE,
    };
}

impl Default for Exploration {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Local work after op pricing and actual evaluation frequency.
pub mod node {
    crate::search::decision::features! {
        /// Invariant work.
        constant,
        /// Work varying along X alone.
        x,
        /// Work varying along Y alone.
        y,
        /// Work varying along X and Y together.
        xy,
        /// Work on other axes or inside a binder.
        other,
        /// Operand uses, a proxy for data movement.
        operands,
        /// Invocations crossing an unexpanded reference.
        calls,
    }
}

/// The primary and secondary rows see the same physical measurements.
/// Only their ordered scores choose a witness. Its parents inherit the
/// physical work and critical path independently of either score.
pub mod member {
    crate::search::decision::features! {
        /// Total estimated work under this pass's sharing semantics.
        work,
        /// Work introduced locally, including closed scopes.
        local,
        /// Distinct direct dependencies.
        dependencies,
        /// Evaluation count at this candidate's variance.
        evaluations,
        /// Longest dependency chain in unweighted op-cost units.
        critical_path,
    }

    /// Compare primary score first, then secondary, both minimized.
    pub type Key = [u128; 2];
}

impl node::Weights {
    /// Recombining the five disjoint buckets returns the original work.
    const IDENTITY: Self = Self {
        constant: 1,
        x: 1,
        y: 1,
        xy: 1,
        other: 1,
        operands: 0,
        calls: 0,
    };
}

impl member::Weights {
    /// The stock rows project total work and latency out of the measurements.
    const BY_WORK: Self = Self {
        work: 1,
        ..Self::ZERO
    };
    const BY_PATH: Self = Self {
        critical_path: 1,
        ..Self::ZERO
    };
}

/// Worklist scheduling. Lower scores run first. Position is measured in
/// the input order of this queue, before scoring and stable tie-breaking.
pub mod schedule {
    crate::search::decision::features! {
        /// Index in the current queue.
        position,
        /// Number of entries after this one.
        remaining,
        /// Members of this equivalence class.
        alternatives,
        /// Distinct inputs of its current representative.
        dependencies,
        /// Current estimated work.
        work,
        /// Current longest dependency path.
        critical_path,
    }
}

impl schedule::Weights {
    pub(super) const FORWARD: Self = Self {
        position: 1,
        ..Self::ZERO
    };
    pub(super) const BACKWARD: Self = Self {
        remaining: 1,
        ..Self::ZERO
    };
}

/// Estimate a dynamic fold length. The supplied prior stays a u64
/// observation so the complete range of user-provided horizons survives.
pub mod trips {
    crate::search::decision::features! {
        /// Configured fallback trip count.
        prior,
        /// The lower bound alone is known.
        known_start,
        /// The upper bound alone is known.
        known_end,
        /// Both bounds depend on values.
        both_dynamic,
        /// Literal upper endpoint, or zero when it varies.
        end,
    }
}

/// Arm demand after removing work already paid by the mask or both arms.
pub mod guard {
    crate::search::decision::features! {
        /// One arm on average, rounded half up.
        one,
        /// Extra work if both arms execute.
        extra,
    }
}

/// Work credits for one frozen problem. The application allowance is
/// the runner's actual ceiling, even if saturation finished early.
pub mod extraction_limit {
    crate::search::decision::features! {
        /// Initial credits.
        fixed,
        /// Reachable classes in the frozen graph.
        classes,
        /// Additional members beyond one per class.
        alternatives,
        /// Rule-application ceiling. Zero when no cap was supplied.
        applications,
    }
}

/// Deterministic costs of optional compiler work, shared by both DP arms.
pub mod effort {
    crate::search::decision::features! {
        /// Optional sweeps started.
        sweeps,
        /// Members visited for refinement.
        trials,
        /// Classes projected or queued.
        classes,
        /// Readers of an edit, including the edited class.
        readers,
    }
}

impl effort::Inputs {
    pub(crate) fn block(classes: usize) -> Self {
        Self {
            sweeps: 1,
            classes: classes as u128,
            ..Self::default()
        }
    }
}

/// Cost of running or skipping the sharing-aware extraction.
pub mod pass {
    crate::search::decision::features! {
        /// Per-pass overhead.
        fixed,
        /// Live e-classes in this problem.
        classes,
        /// Nodes in the settled tree choice after sharing.
        nodes,
        /// Tree work avoidable through sharing.
        repeated,
    }
}

/// Native routing work at the frequencies of the proposed schedule.
pub mod routing {
    crate::search::decision::features! {
        /// Merge adjacent groups keeping each contiguous.
        gather,
        /// Merge adjacent groups by alternating samples.
        transpose,
        /// Restore the output lanes by zero extension.
        extend,
        /// Restore a group using a mask or shift.
        split,
        /// Restore lanes while inserting a second source.
        interleave,
        /// Broadcast a constant in the selected representation.
        broadcast,
    }
}

/// Compare settled programs, including mixed-width schedules.
pub mod choice {
    crate::search::decision::features! {
        /// Work with shared dependencies paid once.
        dag,
        /// Work if every use materializes its dependency.
        tree,
        /// Distinct selected nodes.
        nodes,
    }
}

/// Two placements of the same already-guarded work. The caller has
/// established that no effect or unavailable input prevents the move.
pub mod guards {
    crate::search::decision::features! {
        /// Repeated edge tests removed by joining.
        tests,
        /// Intervening scheduled definitions.
        gap,
        /// Definitions in the later block, including nested blocks.
        definitions,
        /// Upper bound on additional value lifetimes, in definition slots.
        pressure,
    }

    /// Paired loss rows. Equal prices keep the existing order.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Matrix {
        /// Re-test the predicate at the second site.
        pub separate: Weights,
        /// Extend the first arm through the work that shares its predicate.
        pub together: Weights,
    }
}

impl SearchModel {
    /// Equal rows always keep the original layout. An observer still needs
    /// each legal pair, even when the current coefficients preclude a win.
    #[must_use]
    pub fn consider_guard_joins(&self) -> bool {
        self.guards.together != self.guards.separate || self.evaluator().enabled()
    }

    /// Prefer the earlier placement only on a strict reduction in cost.
    #[must_use]
    pub fn join_guards(&self, input: guards::Inputs) -> bool {
        let price = |site, row: guards::Weights| {
            self.evaluator()
                .price(site, guards::COLUMNS, input.row(), row.row())
        };
        price(Site::JoinGuards, self.guards.together)
            < price(Site::SeparateGuards, self.guards.separate)
    }
}

/// Requesting column search can cost more than it saves. The runtime
/// compares only a backend-supported fold with a known static domain.
pub mod columns {
    crate::search::decision::features! {
        /// One search request.
        fixed,
        /// Horizontal extent.
        width,
        /// Vertical extent.
        height,
        /// SIMD lanes requested by the target.
        lanes,
        /// Known trips of the only reduction.
        trips,
        /// Ordinary extraction already available within the job.
        ready,
    }

    /// The rule set identifies the selected path in the saturation cache.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct Matrix {
        /// Estimate for looking for products.
        pub search: Weights,
        /// Estimate for going straight to an ordinary row. Wins ties.
        pub ordinary: Weights,
    }

    impl Default for Matrix {
        fn default() -> Self {
            Self {
                search: Weights::ZERO,
                ordinary: Weights {
                    fixed: 1,
                    ..Weights::ZERO
                },
            }
        }
    }
}

impl SearchModel {
    pub(crate) fn search_columns(&self, inputs: columns::Inputs) -> bool {
        let [search, ordinary] = self.evaluator().priorities(
            [Site::SearchColumns, Site::OrdinaryRows],
            inputs.row(),
            Columns(
                columns::COLUMNS,
                [self.columns.search.row(), self.columns.ordinary.row()],
            ),
        );
        search < ordinary
    }
}

/// Counter representation for one legal, nonempty reduction.
pub mod induction {
    crate::search::decision::features! {
        /// Entry and seed costs once per reduction.
        setup,
        /// Back-edge increments and tests.
        trips,
        /// Scheduled sample definitions across all trips.
        samples,
        /// Direct scalar memory indices across all trips.
        addresses,
    }

    /// Each target can supply its instruction prices. Ties preserve the
    /// original lane counter, including on unmeasured targets.
    #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
    pub struct Matrix {
        /// Carry one lane and branch on its mask.
        pub sample: Weights,
        /// Carry one integer and branch on equality.
        pub index: Weights,
    }
}

impl SearchModel {
    /// Compare representations after the selector has established exact
    /// endpoints, a positive count, unit stride and target support.
    ///
    /// # Panics
    /// Unrepresentable prices indicate an invalid observation or model.
    #[must_use]
    pub fn index_counter(&self, inputs: induction::Inputs) -> bool {
        let price = |site, row: induction::Weights| {
            self.evaluator()
                .price(site, induction::COLUMNS, inputs.row(), row.row())
        };
        let sample = price(Site::SampleCounter, self.induction.sample);
        let index = price(Site::IndexCounter, self.induction.index);
        index < sample
    }
}

/// Cost of a legal product fold, including the single-vector alternative.
pub mod product {
    crate::search::decision::features! {
        /// Repriced work times row extent.
        work,
        /// Repriced work times group width.
        startup,
        /// Groups visited per row.
        groups,
        /// Simultaneously live vectors.
        vectors,
    }
}

/// Extraction-only preferences. These may vary on a cached graph.
#[derive(Clone, Debug)]
pub struct Extraction {
    /// Allowance for optional work in one extraction.
    pub allowance: extraction_limit::Weights,
    /// Work debits in the same units.
    pub effort: effort::Weights,
    /// Applied identically in tree DP, shared DP and settled pricing.
    pub node: node::Weights,
    /// Rank alternatives within a class, including late SCC improvements.
    pub member: member::Weights,
    /// Secondary member score, compared only at equal primary scores.
    pub member_tie: member::Weights,
    /// Class priority within a cyclic component.
    pub component_visit: visit::Weights,
    /// Class priority in the shared pass's active projection.
    pub root_visit: visit::Weights,
    /// Priority of trying members in component refinement.
    pub component_alternative: visit::alternative::Weights,
    /// Priority of trying members against the shared root.
    pub root_alternative: visit::alternative::Weights,
    /// Ready classes, with the member score as the secondary order.
    pub ready: schedule::Weights,
    /// Order of retries within a cyclic component.
    pub component: schedule::Weights,
    /// Order of retries across the selected DAG.
    pub revisit: schedule::Weights,
    /// Trip-count estimate for dynamic bounds only.
    pub trips: trips::Weights,
    /// Demand model for an unknown guard.
    pub guard: guard::Weights,
    /// Second-pass cost. Ties run both passes.
    pub run_shared: pass::Weights,
    /// Predicted cost of stopping at the tree pass.
    pub keep_tree: pass::Weights,
    /// Register routing instructions in a proposed mixed-width schedule.
    /// The source operations retain their ordinary hardware prices.
    pub routing: routing::Weights,
    /// Final choice between settled terms. Ties keep tree.
    pub choice: choice::Weights,
    /// Legal column product selection. Ties keep smaller widths.
    pub product: product::Weights,
    /// Compiler work only. Does not alter the cost of the emitted expression.
    pub demand: crate::search::contraction::rows::demand::Schedule,
    pub(crate) evaluator: Evaluator,
    pub(crate) interactions: Option<crate::search::runtime::interactions::WirePrices>,
}

/// The extraction prices at a particular member or complete witness. Primary
/// and tie-break rows both use the same probe result.
pub(crate) struct LocalPricing<'a> {
    policy: &'a Extraction,
    local: focus::Local,
}

impl Extraction {
    pub(super) fn at(&self, local: focus::Local) -> LocalPricing<'_> {
        LocalPricing {
            policy: self,
            local,
        }
    }

    /// The complete consumer supplies one ordered query shared by its
    /// arithmetic, routing and final comparison.
    pub(crate) fn at_term(&self, term: crate::ir::Term<'_>) -> LocalPricing<'_> {
        self.at(self
            .evaluator
            .local("extract", &|path| focus::token(term, path)))
    }

    /// The stock member matrix projects two columns unchanged.
    #[inline]
    fn projects_work_path(&self) -> bool {
        self.member == member::Weights::BY_WORK && self.member_tie == member::Weights::BY_PATH
    }
}

impl LocalPricing<'_> {
    #[inline]
    pub(super) fn member_key(
        self,
        sites: [Site; 2],
        input: member::Inputs,
        adjust: impl FnOnce(u128) -> Option<WireRank>,
    ) -> member::Key {
        let Self { policy, local } = self;
        if !policy.evaluator.enabled() && policy.projects_work_path() {
            return [
                adjust(input.work).map_or(input.work, |r| r.key),
                input.critical_path,
            ];
        }
        [
            policy.evaluator.comparison(
                Observation::linear(
                    sites[0],
                    &input.row(),
                    Columns(
                        member::COLUMNS,
                        &local.row(sites[0], member::COLUMNS, policy.member.row()),
                    ),
                ),
                adjust,
            ),
            policy.evaluator.price(
                sites[1],
                member::COLUMNS,
                input.row(),
                local.row(sites[1], member::COLUMNS, policy.member_tie.row()),
            ),
        ]
    }
}

impl Extraction {
    /// Only the work and longest path of an undiscounted child are lower
    /// bounds on its parent. Use the same coefficients as a real quote.
    pub(super) fn member_floor(&self, work: u64, critical_path: u64) -> member::Key {
        // A different member can have a zero weight on any column,
        // even if the incumbent has strictly positive weights.
        if self.evaluator.has_local_focus() {
            return [0, 0];
        }
        if self.projects_work_path() {
            return [work as u128, critical_path as u128];
        }
        let input = member::Inputs {
            work: work as u128,
            critical_path: critical_path as u128,
            ..member::Inputs::default()
        };
        input.project([self.member, self.member_tie])
    }
}

impl Default for Extraction {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Extraction {
    /// Stock op times evaluation frequency, one demanded arm on average,
    /// both extraction passes and final comparison by true DAG cost.
    pub const DEFAULT: Self = Self {
        allowance: extraction_limit::Weights {
            fixed: 0,
            classes: 16,
            alternatives: 16,
            applications: 64,
        },
        effort: effort::Weights {
            sweeps: 1,
            trials: 1,
            classes: 1,
            readers: 1,
        },
        node: node::Weights::IDENTITY,
        member: member::Weights::BY_WORK,
        member_tie: member::Weights::BY_PATH,
        component_visit: visit::Weights::ZERO,
        root_visit: visit::Weights::ZERO,
        component_alternative: visit::alternative::Weights::ZERO,
        root_alternative: visit::alternative::Weights::ZERO,
        ready: schedule::Weights::ZERO,
        component: schedule::Weights::FORWARD,
        revisit: schedule::Weights::BACKWARD,
        trips: trips::Weights {
            prior: 1,
            ..trips::Weights::ZERO
        },
        guard: guard::Weights { one: 1, extra: 0 },
        run_shared: pass::Weights::ZERO,
        keep_tree: pass::Weights {
            fixed: 1,
            ..pass::Weights::ZERO
        },
        routing: routing::Weights {
            gather: 1,
            transpose: 1,
            extend: 1,
            split: 1,
            interleave: 1,
            broadcast: 1,
        },
        choice: choice::Weights {
            dag: 1,
            ..choice::Weights::ZERO
        },
        demand: crate::search::contraction::rows::demand::Schedule::DEFAULT,
        product: product::Weights {
            work: 1,
            startup: 1,
            ..product::Weights::ZERO
        },
        evaluator: Evaluator::LINEAR,
        interactions: None,
    };

    /// Costs within the DP saturate. A shared subexpression's tree price
    /// can grow exponentially, and the DP uses u64::MAX as infinity.
    #[inline]
    pub(crate) fn own(
        &self,
        (local, node): (focus::Local, &ENode),
        variance: Variance,
        (cost, evaluations): (u64, u64),
    ) -> u64 {
        let work = cost.saturating_mul(evaluations);
        let mut inputs = node::Inputs {
            operands: node.children_slice().len() as u128 * u128::from(evaluations),
            calls: u128::from(matches!(node, ENode::Ref { .. })) * u128::from(evaluations),
            ..node::Inputs::default()
        };
        let slot = if variance.is_const() {
            &mut inputs.constant
        } else if variance == Variance::X {
            &mut inputs.x
        } else if variance == Variance::Y {
            &mut inputs.y
        } else if variance == Variance::COORDS {
            &mut inputs.xy
        } else {
            &mut inputs.other
        };
        *slot = u128::from(work);
        let site = Site::Own(node.shape(), variance);
        let score = self.evaluator.price(
            site,
            node::COLUMNS,
            inputs.row(),
            local.row(site, node::COLUMNS, self.node.row()),
        );
        u64::try_from(score).unwrap_or(u64::MAX)
    }

    pub(crate) fn trips(&self, header: crate::ir::FoldHeader, prior: u64) -> u64 {
        if let Some(range) = header.known_range() {
            return range.len();
        }
        let (lo, hi) = (header.lo().lit(), header.hi().lit());
        let inputs = trips::Inputs {
            prior: u128::from(prior),
            known_start: u128::from(lo.is_some()),
            known_end: u128::from(hi.is_some()),
            both_dynamic: u128::from(lo.is_none() && hi.is_none()),
            end: u128::from(hi.unwrap_or_default()),
        };
        let score =
            self.evaluator
                .price(Site::Trips, trips::COLUMNS, inputs.row(), self.trips.row());
        u64::try_from(score).expect("estimated fold trip count exceeds u64")
    }

    pub(crate) fn arms(&self, yes: u64, no: u64) -> u64 {
        let both = yes.saturating_add(no);
        let one = both.saturating_add(1) / 2;
        let inputs = guard::Inputs {
            one: one as u128,
            extra: (both - one) as u128,
        };
        let score =
            self.evaluator
                .price(Site::Arms, guard::COLUMNS, inputs.row(), self.guard.row());
        u64::try_from(score).unwrap_or(u64::MAX)
    }
}

impl LocalPricing<'_> {
    pub(super) fn try_shared(self, inputs: pass::Inputs) -> bool {
        let Self { policy, local } = self;
        let [run, keep] = policy.evaluator.priorities(
            [Site::RunShared, Site::KeepTree],
            inputs.row(),
            Columns(
                pass::COLUMNS,
                [
                    local.row(Site::RunShared, pass::COLUMNS, policy.run_shared.row()),
                    local.row(Site::KeepTree, pass::COLUMNS, policy.keep_tree.row()),
                ],
            ),
        );
        run <= keep
    }

    /// Layout deltas combine the operations of a whole group. There is
    /// no single opcode for this projection of the node row.
    pub(crate) fn node(&self) -> node::Weights {
        node::Weights::from_row(self.local.row(
            Site::Own(None, Variance::COORDS),
            node::COLUMNS,
            self.policy.node.row(),
        ))
    }

    pub(crate) fn routing(&self, trial: usize, inputs: routing::Inputs) -> u128 {
        let site = Site::Routing(trial);
        self.policy.evaluator.price(
            site,
            routing::COLUMNS,
            inputs.row(),
            self.local
                .row(site, routing::COLUMNS, self.policy.routing.row()),
        )
    }

    pub(crate) fn settled(
        &self,
        site: Site,
        inputs: choice::Inputs,
        adjust: impl FnOnce(u128) -> Option<WireRank>,
    ) -> u128 {
        let Self { policy, local } = self;
        policy.evaluator.comparison(
            Observation::linear(
                site,
                &inputs.row(),
                Columns(
                    choice::COLUMNS,
                    &local.row(site, choice::COLUMNS, policy.choice.row()),
                ),
            ),
            adjust,
        )
    }
}

impl ExplorationOrder<'_> {
    pub(crate) fn refresh_interval(
        &self,
        inputs: refresh::Inputs,
    ) -> Option<core::num::NonZeroU64> {
        let weights = self.policy.refresh.row();
        let row = inputs.row();
        // The policy may vary batch size as its allowance is consumed.
        // The runner enforces the original hard limits for every batch.
        let count = if self.evaluator.scheduler.is_some() {
            self.evaluator
                .priorities([Site::Refresh], row, Columns(refresh::COLUMNS, [weights]))[0]
        } else {
            self.evaluator
                .price(Site::Refresh, refresh::COLUMNS, row, weights)
        };
        // No frontier can consume more than the representable application count.
        core::num::NonZeroU64::new(count.min(u128::from(u64::MAX)) as u64)
    }

    pub(crate) fn rebuild_items(
        self,
        rule: RuleId,
        inputs: rebuild::Inputs,
        local: focus::Local,
    ) -> usize {
        let items = self.evaluator.price(
            Site::PartialRebuild(rule),
            rebuild::COLUMNS,
            inputs.row(),
            local.row(
                Site::PartialRebuild(rule),
                rebuild::COLUMNS,
                self.policy.rebuild.row(),
            ),
        );
        usize::try_from(items).expect("partial rebuild allowance exceeds usize")
    }

    pub(crate) fn offer_guard(
        self,
        root: EClassId,
        inputs: chain::Inputs,
        local: focus::Local,
    ) -> bool {
        let group = Group::of(root);
        let [factor, keep] = self.evaluator.priorities(
            [Site::FactorGuard(group), Site::KeepChain(group)],
            inputs.row(),
            Columns(
                chain::COLUMNS,
                [
                    local.row(
                        Site::FactorGuard(group),
                        chain::COLUMNS,
                        self.policy.factor_guard.row(),
                    ),
                    local.row(
                        Site::KeepChain(group),
                        chain::COLUMNS,
                        self.policy.keep_chain.row(),
                    ),
                ],
            ),
        );
        factor < keep
    }
}

impl Exploration {
    pub(crate) fn class_input<'a>(
        id: EClassId,
        nodes: impl Iterator<Item = &'a ENode>,
    ) -> class::Inputs {
        let mut input = class::Inputs {
            index: id.index() as u128,
            without_literal: 1,
            ..class::Inputs::default()
        };
        for node in nodes {
            input.members += 1;
            input.operands += node.children_slice().len() as u128;
            if node.literal().is_some() {
                input.without_literal = 0;
            }
        }
        input
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod a_scheduler_plugs_into_the_macro_tier {
    #[test]
    fn a_scheduler_plugs_into_the_macro_tier() {
        use crate::search::{
            Saturate,
            egraph::decision::{SearchModel, Site},
        };

        let model = SearchModel::default().with_scheduler(|rows| {
            if matches!(rows[0].site, Site::Rule(_)) {
                return (0..rows.len() as u128).rev().collect();
            }
            rows.iter().map(|row| row.score).collect()
        });
        let _pass = Saturate::macro_tier().with_search(&model);
    }
}
