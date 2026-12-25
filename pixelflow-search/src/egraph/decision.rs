//! Policy rows for legal e-graph alternatives.
//!
//! The same dot product prices calls, schedules, search effort and
//! extraction. For a fixed input and rule set, only [Exploration] changes
//! the saturated graph. Call and traversal policies can change the input
//! or select a different rule set before entering the optimizer.
//! Types, proven equality, dirty tracking, demand, acyclicity and hard
//! limits constrain the alternatives a model can compare.

pub mod allocation;
mod coefficients;
pub use coefficients::{CoefficientError, Coefficients};

use super::{CostModel, EClassId, ENode, RuleId};
use crate::runtime::tiles::cache_cost::DecisionMatrix;
use pixelflow_ir::{OpKind, Variance};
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
    /// Whether to search column products or reuse an ordinary row program.
    pub columns: columns::Matrix,
    /// Placement of equivalent tests in the native schedule.
    pub guards: guards::Matrix,
    /// Which spatial sweep should issue the inner stores.
    pub sweep: crate::runtime::tiles::sweep::Matrix,
    /// Representation of a surviving exact reduction counter.
    pub induction: induction::Matrix,
    /// Full frame versus proven traversal alternatives.
    pub traversal: crate::runtime::tiles::traversal::Matrix,
    /// Repricing of work across a sequence of frames.
    pub temporal: crate::runtime::temporal::Matrix,
    /// The target's register allocator: loop carries and evictions.
    pub allocation: allocation::Matrix,
}

/// The exploration a run follows and the observer its prices are shown to.
#[derive(Clone, Copy)]
pub(crate) struct Policy<'a> {
    pub(crate) exploration: &'a Exploration,
    pub(crate) trace: &'a Trace,
}

impl Policy<'static> {
    /// Production exploration, observed by nobody.
    pub(crate) const DEFAULT: Self = Self {
        exploration: &Exploration::DEFAULT,
        trace: &Trace::OFF,
    };
}

/// A rule at the class it would match in: what a member scan ranks within.
#[derive(Clone, Copy)]
pub(crate) struct MatchSite {
    pub(crate) rule: RuleId,
    pub(crate) class: EClassId,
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

    #[cfg(test)]
    pub(crate) fn policy(&self) -> Policy<'_> {
        Policy {
            exploration: &self.exploration,
            trace: self.trace(),
        }
    }

    pub(crate) fn trace(&self) -> &Trace {
        &self.costs.extraction.trace
    }

    /// The same coefficients used by the DP and final term pricing.
    pub fn extraction_mut(&mut self) -> &mut Extraction {
        &mut self.costs.extraction
    }

    /// Observe e-graph scores, including on worker threads.
    /// The slices are borrowed for the duration of each call only.
    #[must_use]
    pub fn observe(mut self, f: impl Fn(Observation<'_>) + Send + Sync + 'static) -> Self {
        self.extraction_mut().trace = Trace(Some(Arc::new(f)));
        self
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
    FactorGuard(EClassId),
    /// Keep only the original chain.
    KeepChain(EClassId),
    /// A budget band. Minimum loss wins, ties in preset order.
    Band(&'static str),
    /// Proposed allowance before floor and hard ceiling.
    Growth(&'static str),
    /// Applications available under the preset.
    Applications(&'static str),
    /// Rule scan order within a round.
    Rule(RuleId),
    /// One deduplicated candidate from the learned guide.
    Guided(RuleId, EClassId),
    /// Class order within one rule scan.
    Class(RuleId, EClassId),
    /// Position of a matching class member within a rule's scan.
    Match(RuleId, EClassId, usize),
    /// Rank of a member within a tree DP class.
    TreeMember(EClassId, usize),
    /// Rank of a member within a DAG DP class.
    SharedMember(EClassId, usize),
    /// Secondary score for a tree candidate at equal primary rank.
    TreeMemberTie(EClassId, usize),
    /// Secondary score for a sharing-aware candidate at equal primary rank.
    SharedMemberTie(EClassId, usize),
    /// A member's work excluding its operands, by op and dependency.
    Own(Option<OpKind>, Variance),
    /// A fold with at least one value bound. Exact ranges need no estimate.
    Trips,
    /// Unknown demand in an If. Known demand is a proof.
    Arms,
    /// Inspect another round of swaps with the external reranker.
    RefineRound,
    /// Retain the current externally scored witness.
    KeepWitness,
    /// Alternatives to inspect under an explicit external reranker.
    RefineLimit(EClassId),
    /// Priority among those alternatives, before cycle checks.
    Refine(EClassId, usize),
    /// Cost of doing a second extraction pass.
    RunShared,
    /// Cost of staying with tree extraction.
    KeepTree,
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
    Binding(pixelflow_ir::arena::UniformIdentity),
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
    /// Holding a value in a register across a loop: the value, then the loop.
    Carry(u64, usize),
    /// Vector registers a loop's body keeps.
    VectorReserve,
    /// General registers a loop's body keeps.
    GeneralReserve,
    /// Giving up the register of one value.
    Evict(u64),
    /// Secondary score for an eviction at equal primary cost.
    EvictTie(u64),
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
}

type Observer = dyn Fn(Observation<'_>) + Send + Sync;
#[derive(Clone, Default)]
pub(crate) struct Trace(Option<Arc<Observer>>);

impl fmt::Debug for Trace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Trace").field(&self.enabled()).finish()
    }
}

impl Trace {
    pub(crate) const OFF: Self = Self(None);

    #[inline]
    pub(crate) fn enabled(&self) -> bool {
        self.0.is_some()
    }

    #[inline]
    pub(crate) fn price<const N: usize>(
        &self,
        site: Site,
        columns: &'static [&'static str],
        inputs: [u128; N],
        weights: [u32; N],
    ) -> u128 {
        let score = crate::decision::dot(inputs, weights);
        if let Some(observer) = &self.0 {
            assert_eq!(columns.len(), N, "decision observation has the wrong width");
            observer(Observation {
                site,
                columns,
                inputs: &inputs,
                weights: &weights,
                score,
            });
        }
        score
    }
}

/// Input size for a tier loss or a class allowance.
pub mod size {
    crate::decision::features! {
        /// Intercept.
        fixed,
        /// Hash-consed input classes.
        classes,
    }
}

/// Application budget after the class allowance is known.
pub mod allowance {
    crate::decision::features! {
        /// Intercept.
        fixed,
        /// Hash-consed input classes.
        classes,
        /// Bounded class allowance.
        minted,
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
    pub floor: u32,
    /// Maximum complete sweeps.
    pub iterations: u32,
}

/// Opportunity to guard work shared by different arms of a conditional.
pub mod chain {
    crate::decision::features! {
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
    crate::decision::features! {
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
    crate::decision::features! {
        /// Vocabulary-specific priority (lower scans first).
        prior,
        /// Ordinal within the registered rule set.
        position,
        /// A rule with no root-shape restriction.
        unrestricted,
        /// Number of indexed root shapes.
        kinds,
    }
}

/// Class ordering among the possible matches of one rule.
pub mod class {
    crate::decision::features! {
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
    crate::decision::features! {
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

/// Inspection allowance for a class in the external reranking search.
pub mod refine {
    crate::decision::features! {
        /// Fixed inspection allowance.
        fixed,
        /// Number of members already available.
        members,
        /// Total operand edges in this class.
        operands,
    }
}

/// Work and recent progress under an external swap objective.
pub mod round {
    crate::decision::features! {
        /// Per-round setup.
        fixed,
        /// Reachable classes in the current witness.
        active,
        /// Completed refinement rounds after bootstrap.
        completed,
        /// Strict improvements in the last round, zero at bootstrap.
        accepted,
    }
}

/// Order after scoring and deduplication by an explicit external guide.
pub mod guided {
    crate::decision::features! {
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
    /// Cost of proposing a combined guard, after checking speculation safety.
    pub factor_guard: chain::Weights,
    /// Cost of keeping the original conditional chain alone. Wins ties.
    pub keep_chain: chain::Weights,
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
            floor: 1,
            iterations: 20,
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
            floor: 1,
            iterations: 50,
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
            floor: super::saturate::CLASSICAL_CLASS_FLOOR as u32,
            iterations: 100,
        },
        applications: allowance::Weights {
            minted: super::saturate::APPLICATIONS_PER_CLASS as u32,
            ..allowance::Weights::ZERO
        },
        factor_guard: chain::Weights::ZERO,
        keep_chain: chain::Weights {
            shared: 1,
            ..chain::Weights::ZERO
        },
        expansion: expansion::Weights {
            nodes: 1,
            ..expansion::Weights::ZERO
        },
        rule: rule::Weights {
            prior: 1,
            ..rule::Weights::ZERO
        },
        priorities: BTreeMap::new(),
        class: class::Weights::ZERO,
        scan: scan::Weights::ZERO,
        guided: guided::Weights::BY_SCORE,
    };

    /// All rules tied is the streaming, registration-order sweep.
    pub(crate) fn ranks_rules(&self) -> bool {
        self.rule.position != 0
            || self.rule.unrestricted != 0
            || self.rule.kinds != 0
            || (self.rule.prior != 0 && !self.priorities.is_empty())
    }
}

impl Default for Exploration {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Local work after op pricing and actual evaluation frequency.
pub mod node {
    crate::decision::features! {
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
    crate::decision::features! {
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

/// Estimate a dynamic fold length. The supplied prior stays a u64
/// observation so the complete range of user-provided horizons survives.
pub mod trips {
    crate::decision::features! {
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
    crate::decision::features! {
        /// One arm on average, rounded half up.
        one,
        /// Extra work if both arms execute.
        extra,
    }
}

/// Cost of running or skipping the sharing-aware extraction.
pub mod pass {
    crate::decision::features! {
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

/// Compare complete choices in identical units after both DP passes.
pub mod choice {
    crate::decision::features! {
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
    crate::decision::features! {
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
        self.guards.together != self.guards.separate || self.trace().enabled()
    }

    /// Prefer the earlier placement only on a strict reduction in cost.
    #[must_use]
    pub fn join_guards(&self, input: guards::Inputs) -> bool {
        let price = |site, row: guards::Weights| {
            self.trace()
                .price(site, guards::COLUMNS, input.row(), row.row())
        };
        price(Site::JoinGuards, self.guards.together)
            < price(Site::SeparateGuards, self.guards.separate)
    }
}

/// Requesting column search can cost more than it saves. The runtime
/// compares only a backend-supported fold with a known static domain.
pub mod columns {
    crate::decision::features! {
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
        let price = |site, row: columns::Weights| {
            self.trace()
                .price(site, columns::COLUMNS, inputs.row(), row.row())
        };
        price(Site::SearchColumns, self.columns.search)
            < price(Site::OrdinaryRows, self.columns.ordinary)
    }
}

/// Counter representation for one legal, nonempty reduction.
pub mod induction {
    crate::decision::features! {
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
            self.trace()
                .price(site, induction::COLUMNS, inputs.row(), row.row())
        };
        let sample = price(Site::SampleCounter, self.induction.sample);
        let index = price(Site::IndexCounter, self.induction.index);
        index < sample
    }
}

/// Cost of a legal product fold, including the single-vector alternative.
pub mod product {
    crate::decision::features! {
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
    /// Applied identically in tree DP, shared DP and settled pricing.
    pub node: node::Weights,
    /// Rank alternatives within a class, including late SCC improvements.
    pub member: member::Weights,
    /// Secondary member score, compared only at equal primary scores.
    pub member_tie: member::Weights,
    /// Trip-count estimate for dynamic bounds only.
    pub trips: trips::Weights,
    /// Demand model for an unknown guard.
    pub guard: guard::Weights,
    /// Second-pass cost. Ties run both passes.
    pub run_shared: pass::Weights,
    /// Predicted cost of stopping at the tree pass.
    pub keep_tree: pass::Weights,
    /// Final choice between settled terms. Ties keep tree.
    pub choice: choice::Weights,
    /// Cost of another external refinement round. Ties continue.
    pub refine_round: round::Weights,
    /// Cost of stopping with the current externally scored witness.
    pub keep_witness: round::Weights,
    /// Member budget for explicit swap reranking.
    pub refine_limit: refine::Weights,
    /// Inspection priority within that budget.
    pub refine: scan::Weights,
    /// Legal column product selection. Ties keep smaller widths.
    pub product: product::Weights,
    pub(crate) trace: Trace,
}

/// A projection and a general matrix share the same lexicographic key.
#[derive(Copy, Clone)]
pub(super) enum MemberOrder<'a> {
    WorkThenPath,
    Rows(&'a Extraction),
}

impl MemberOrder<'_> {
    #[inline]
    pub(super) fn key(self, [first, second]: [Site; 2], inputs: member::Inputs) -> member::Key {
        let Self::Rows(policy) = self else {
            return [inputs.work, inputs.critical_path];
        };
        let price = |site, row: member::Weights| {
            policy
                .trace
                .price(site, member::COLUMNS, inputs.row(), row.row())
        };
        [
            price(first, policy.member),
            price(second, policy.member_tie),
        ]
    }

    /// An undiscounted parent pays at least its child's work and path.
    /// All other inputs are nonnegative. Cost both lower bounds with the
    /// same rows, without reporting the bound as a real candidate.
    #[inline]
    pub(super) fn floor(self, work: usize, critical_path: usize) -> member::Key {
        let Self::Rows(policy) = self else {
            return [work as u128, critical_path as u128];
        };
        let inputs = member::Inputs {
            work: work as u128,
            critical_path: critical_path as u128,
            ..member::Inputs::default()
        };
        [policy.member.dot(inputs), policy.member_tie.dot(inputs)]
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
        node: node::Weights::IDENTITY,
        member: member::Weights::BY_WORK,
        member_tie: member::Weights::BY_PATH,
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
        choice: choice::Weights {
            dag: 1,
            ..choice::Weights::ZERO
        },
        refine_round: round::Weights::ZERO,
        keep_witness: round::Weights {
            fixed: 1,
            ..round::Weights::ZERO
        },
        refine_limit: refine::Weights {
            fixed: 4,
            ..refine::Weights::ZERO
        },
        refine: scan::Weights::ZERO,
        product: product::Weights {
            work: 1,
            startup: 1,
            ..product::Weights::ZERO
        },
        trace: Trace::OFF,
    };

    /// Costs within the DP saturate. A shared subexpression's tree price
    /// can grow exponentially, and the DP uses usize::MAX as infinity.
    #[inline]
    pub(crate) fn own(
        &self,
        node: &ENode,
        variance: Variance,
        cost: usize,
        evaluations: u64,
    ) -> usize {
        let work = (cost as u64).saturating_mul(evaluations);
        // The identity row partitions the same work into disjoint buckets
        // with coefficient one. Constant-fold it when unobserved.
        if self.node == node::Weights::IDENTITY && !self.trace.enabled() {
            return usize::try_from(work).unwrap_or(usize::MAX);
        }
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
        let score = self.trace.price(
            Site::Own(node.shape(), variance),
            node::COLUMNS,
            inputs.row(),
            self.node.row(),
        );
        usize::try_from(score).unwrap_or(usize::MAX)
    }

    /// Resolve the projection once per pass. Observers always request
    /// all five measurements and both row scores, including zero weights.
    pub(super) fn member_order(&self) -> MemberOrder<'_> {
        if self.member == member::Weights::BY_WORK
            && self.member_tie == member::Weights::BY_PATH
            && !self.trace.enabled()
        {
            return MemberOrder::WorkThenPath;
        }
        MemberOrder::Rows(self)
    }

    pub(crate) fn trips(&self, header: pixelflow_ir::FoldHeader, prior: u64) -> u64 {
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
        let score = self
            .trace
            .price(Site::Trips, trips::COLUMNS, inputs.row(), self.trips.row());
        u64::try_from(score).expect("estimated fold trip count exceeds u64")
    }

    pub(crate) fn arms(&self, yes: usize, no: usize) -> usize {
        let both = yes.saturating_add(no);
        let one = both.saturating_add(1) / 2;
        let inputs = guard::Inputs {
            one: one as u128,
            extra: (both - one) as u128,
        };
        let score = self
            .trace
            .price(Site::Arms, guard::COLUMNS, inputs.row(), self.guard.row());
        usize::try_from(score).unwrap_or(usize::MAX)
    }

    pub(crate) fn try_shared(&self, inputs: pass::Inputs) -> bool {
        let score = |site, weights: pass::Weights| {
            self.trace
                .price(site, pass::COLUMNS, inputs.row(), weights.row())
        };
        score(Site::RunShared, self.run_shared) <= score(Site::KeepTree, self.keep_tree)
    }

    pub(crate) fn try_refining(&self, inputs: round::Inputs) -> bool {
        let score = |site, weights: round::Weights| {
            self.trace
                .price(site, round::COLUMNS, inputs.row(), weights.row())
        };
        score(Site::RefineRound, self.refine_round) <= score(Site::KeepWitness, self.keep_witness)
    }

    pub(crate) fn settled(&self, site: Site, inputs: choice::Inputs) -> u128 {
        self.trace
            .price(site, choice::COLUMNS, inputs.row(), self.choice.row())
    }

    pub(crate) fn product(&self, price: usize, extent: u32, width: u32, block: u32) -> u128 {
        let inputs = product::Inputs {
            work: price as u128 * u128::from(extent),
            startup: price as u128 * u128::from(width),
            groups: u128::from(extent / width),
            vectors: u128::from(block),
        };
        self.trace.price(
            Site::Product(block),
            product::COLUMNS,
            inputs.row(),
            self.product.row(),
        )
    }
}

impl Policy<'_> {
    pub(crate) fn offer_guard(self, root: EClassId, inputs: chain::Inputs) -> bool {
        let price = |site, row: chain::Weights| {
            self.trace
                .price(site, chain::COLUMNS, inputs.row(), row.row())
        };
        price(Site::FactorGuard(root), self.exploration.factor_guard)
            < price(Site::KeepChain(root), self.exploration.keep_chain)
    }

    pub(crate) fn rule_rank(self, rules: &super::RuleSet, idx: super::RuleIdx) -> u128 {
        use super::RootShapes;
        let id = rules.id(idx);
        let (unrestricted, kinds) = match rules.rule(idx).root_shapes() {
            RootShapes::Any => (1, 0),
            RootShapes::Kinds(kinds) => (0, kinds.iter().count() as u128),
        };
        let input = rule::Inputs {
            prior: u128::from(
                self.exploration
                    .priorities
                    .get(&id)
                    .copied()
                    .unwrap_or_default(),
            ),
            position: idx.get() as u128,
            unrestricted,
            kinds,
        };
        self.trace.price(
            Site::Rule(id),
            rule::COLUMNS,
            input.row(),
            self.exploration.rule.row(),
        )
    }

    pub(crate) fn class_rank<'a>(
        self,
        site: MatchSite,
        nodes: impl Iterator<Item = &'a ENode>,
    ) -> u128 {
        let mut input = class::Inputs {
            index: site.class.index() as u128,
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
        self.trace.price(
            Site::Class(site.rule, site.class),
            class::COLUMNS,
            input.row(),
            self.exploration.class.row(),
        )
    }

    pub(crate) fn scan_rank(self, site: MatchSite, index: usize, node: &ENode) -> u128 {
        let input = scan::Inputs::observe(index, node);
        self.trace.price(
            Site::Match(site.rule, site.class, index),
            scan::COLUMNS,
            input.row(),
            self.exploration.scan.row(),
        )
    }
}

#[cfg(test)]
mod tests;
