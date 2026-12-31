//! Hindsight labeler: turn a finished saturation + extraction episode into
//! supervised training labels for the future Guide (match scorer).
//!
//! This is Phase 1's final piece (see
//! `docs/compiler/2026-07-07-guided-saturation-redesign.md`): the e-graph is an
//! audit log, and after an episode the winning extraction's derivation DAG
//! gives every fired rewrite an exact, observed label — *load-bearing* (it
//! contributed to the chosen extraction) or *wasted* (it fired but the
//! extraction never used what it produced). No estimator, no critic: the
//! label is a fact recorded by [`super::provenance::derivation_ancestors`].
//!
//! # Building blocks
//!
//! - [`EpisodeLabels::compute`]: label every recorded [`ApplicationId`] given
//!   an e-graph and a chosen extraction (the `(EClassId) -> node_idx` choice
//!   map the extractor produces — see [`super::extract::ExtractedDAG`] /
//!   [`super::extract::extract_dag`]).
//! - [`run_episode`]: convenience entry point running the whole pipeline
//!   (saturate → extract with the latency-prior cost model → label) on a
//!   single expression. This is the seed of the future episode collector.
//! - [`EpisodeLabels::format_rule_report`]: a sorted, human-readable
//!   "which rules earn their keep" table.
//!
//! # Over-approximation, inherited
//!
//! `load_bearing` is exactly `derivation_ancestors` of the chosen nodes, so
//! it inherits that function's conservative over-approximation (see its doc
//! comment): an application can be marked load-bearing even if, on
//! reflection, its specific contribution wasn't strictly necessary — e.g. it
//! shares a class with the node that was actually chosen. The property that
//! must hold (and does, transitively) is the safety direction: an
//! application that measurably contributed to the extracted expression is
//! never marked wasted. Over-crediting a handful of applications is an
//! acceptable, documented cost of a conservative label; under-crediting
//! would silently corrupt the Guide's training signal, which is not
//! acceptable.
//!
//! # Tightened variant
//!
//! [`EpisodeLabels::compute_tight`] is the same pipeline built on
//! [`super::provenance::derivation_ancestors_tight`] instead of
//! `derivation_ancestors` — a narrower, still-safe over-approximation (see
//! that function's doc comment for exactly which axes are narrowed). It
//! exists **alongside** `compute`, not in place of it
//! (`docs/archive/plans/2026-08-31-guide-design-revision.md` §3, option 3): both can
//! be run on the same episode so the tightened labels can be compared
//! directly against the original ones, and `compute`'s existing behavior and
//! tests are untouched.
//!
//! # Strict variant (no over-approximation at all)
//!
//! [`EpisodeLabels::compute_strict`] is the third point on the same
//! over-approximation spectrum (loose `compute` > tight `compute_tight` >
//! `compute_strict`): an application counts only if its output e-node is
//! *literally* one of the chosen nodes — no ancestry walk, no
//! child-class/union-event credit at all. This is `guide_headroom`'s
//! pre-existing "strict lower bound" measurement
//! (`docs/results/2026-08-30-guide-headroom.md` §2.1), lifted here so the
//! label-minting pipeline and `guide_headroom` share one computation instead
//! of the harness re-deriving it against the public API.
//! Sound-by-construction (never over-credits), but blind to enabling credit
//! — see the design doc §3 for why that is an accepted, documented cost of a
//! cold-start label source, not a bug.

use std::collections::{BTreeMap, BTreeSet};

use super::cost::CostModel;
use super::extract::{self, ExtractedDAG, Selection};
use super::graph::{EGraph, Saturation};
use super::node::EClassId;
use super::provenance::{ApplicationId, ENodeId, Origin};
use super::rewrite::Rewrite;
use super::rules::{RuleIdx, RuleSet};
use super::saturate::SaturationConfig;

/// Binary hindsight label for one recorded rewrite application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    /// The application is a (conservative) ancestor of the chosen
    /// extraction — see the module-level over-approximation note.
    LoadBearing,
    /// The application fired but nothing it produced was reachable from the
    /// chosen extraction.
    Wasted,
}

/// Per-rule aggregate counts: how many times a rule fired during this
/// episode vs. how many of those firings turned out load-bearing.
///
/// This is the Guide's first training signal: `load_bearing_ratio()` per
/// rule is a crude but honest "does this rule earn its keep" prior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuleStats {
    /// Number of times this rule fired (recorded an `ApplicationRecord`).
    pub fired: usize,
    /// Number of those firings labeled load-bearing.
    pub load_bearing: usize,
}

impl RuleStats {
    /// Firings that were not load-bearing. Always `fired - load_bearing`;
    /// exposed so callers don't have to re-derive the subtraction.
    #[must_use]
    pub fn wasted(&self) -> usize {
        self.fired - self.load_bearing
    }

    /// Fraction of firings that were load-bearing, in `[0.0, 1.0]`.
    /// `0.0` for a rule that never fired (rather than `NaN`) — a rule with
    /// zero firings has no evidence either way, and the Guide should treat
    /// "no evidence" and "never paid off" differently upstream, not collapse
    /// them into a propagating `NaN`.
    #[must_use]
    pub fn load_bearing_ratio(&self) -> f64 {
        if self.fired == 0 {
            0.0
        } else {
            self.load_bearing as f64 / self.fired as f64
        }
    }
}

/// Supervised training labels derived from a finished saturation +
/// extraction episode.
///
/// Conservative, data-shaped by design (no callbacks): a future trainer
/// consumes `labels` and `rule_stats` directly.
#[derive(Clone, Debug)]
pub struct EpisodeLabels {
    /// The load-bearing `ApplicationId`s: `derivation_ancestors` of the
    /// chosen extraction's nodes. See the module doc's over-approximation
    /// note.
    pub load_bearing: BTreeSet<ApplicationId>,
    /// Binary label for every application recorded in the episode's
    /// provenance log (`labels.len() == provenance.recorded_count()`).
    pub labels: BTreeMap<ApplicationId, Label>,
    /// Per-rule aggregates, keyed by `rule_idx` (index into the e-graph's
    /// rule list at episode time).
    pub rule_stats: BTreeMap<RuleIdx, RuleStats>,
}

impl EpisodeLabels {
    /// Label every recorded rewrite application in `egraph`, given a chosen
    /// extraction: `root` and `choices` (a `(canonical EClassId) -> node_idx`
    /// map, indexed by class id — the representation produced by
    /// [`super::extract::extract_dag`] / [`super::extract::ExtractedDAG::choices`]).
    ///
    /// # Panics
    ///
    /// Panics if `choices` is missing an entry (or has an out-of-range node
    /// index) for a class actually reachable from `root` via the chosen
    /// nodes, or is cyclic — the invariant `Selection::of_map` enforces, and for the
    /// same reason: silently defaulting to node 0 here would fabricate a
    /// label for a node that was never really "chosen," corrupting the
    /// training signal instead of surfacing the extractor bug that produced
    /// an inconsistent `choices` map.
    #[must_use]
    pub fn compute(egraph: &EGraph, root: EClassId, choices: &[Option<usize>]) -> Self {
        let chosen_nodes = chosen_tagged_nodes(egraph, root, choices);
        let load_bearing = egraph.derivation_ancestors(&chosen_nodes);
        Self::from_load_bearing(egraph, load_bearing)
    }

    /// The tightened counterpart to [`Self::compute`] — identical pipeline,
    /// built on [`EGraph::derivation_ancestors_tight`] instead of
    /// [`EGraph::derivation_ancestors`]. See the module doc's "Tightened
    /// variant" section: this exists alongside `compute` so both can be
    /// computed on the same episode for direct comparison, and does not
    /// change what `compute` returns.
    ///
    /// # Panics
    ///
    /// Same contract as [`Self::compute`] — a missing/out-of-range `choices`
    /// entry for a class reachable via the chosen extraction is an extractor
    /// bug, surfaced loudly rather than papered over.
    #[must_use]
    pub fn compute_tight(egraph: &EGraph, root: EClassId, choices: &[Option<usize>]) -> Self {
        let chosen_nodes = chosen_tagged_nodes(egraph, root, choices);
        let load_bearing = egraph.derivation_ancestors_tight(&chosen_nodes);
        Self::from_load_bearing(egraph, load_bearing)
    }

    /// The strict lower bound — see the module doc's "Strict variant"
    /// section. No ancestry walk: an application is credited iff its own
    /// output e-node is one of `chosen_nodes`.
    ///
    /// # Panics
    ///
    /// Same contract as [`Self::compute`].
    #[must_use]
    pub fn compute_strict(egraph: &EGraph, root: EClassId, choices: &[Option<usize>]) -> Self {
        let chosen_nodes = chosen_tagged_nodes(egraph, root, choices);
        let load_bearing = strict_load_bearing(egraph, &chosen_nodes);
        Self::from_load_bearing(egraph, load_bearing)
    }

    /// Shared tail of `compute`/`compute_tight`/`compute_strict`: given the
    /// already-computed load-bearing set (from whichever bound the caller
    /// chose), build the flat per-application label map and the per-rule
    /// aggregates. One tail, so the three bounds cannot disagree about
    /// anything except which applications they credit.
    fn from_load_bearing(egraph: &EGraph, load_bearing: BTreeSet<ApplicationId>) -> Self {
        let mut labels = BTreeMap::new();
        let mut rule_stats: BTreeMap<RuleIdx, RuleStats> = BTreeMap::new();

        for (app_id, record) in egraph.journal().applications() {
            let label = if load_bearing.contains(&app_id) {
                Label::LoadBearing
            } else {
                Label::Wasted
            };
            labels.insert(app_id, label);

            let stats = rule_stats.entry(record.rule_idx).or_default();
            stats.fired += 1;
            if label == Label::LoadBearing {
                stats.load_bearing += 1;
            }
        }

        Self {
            load_bearing,
            labels,
            rule_stats,
        }
    }

    /// Render a sorted, human-readable "which rules earn their keep" table:
    /// one row per rule that fired at least once, ordered by descending
    /// `load_bearing_ratio` (ties broken by `rule_idx` for determinism).
    ///
    /// Rule names are resolved through the rule set the episode ran under.
    #[must_use]
    pub fn format_rule_report(&self, rules: &RuleSet) -> String {
        use std::fmt::Write;

        let mut rows: Vec<(RuleIdx, String, RuleStats)> = self
            .rule_stats
            .iter()
            .map(|(&rule_idx, &stats)| (rule_idx, rules.rule(rule_idx).name().to_string(), stats))
            .collect();

        rows.sort_by(|a, b| {
            b.2.load_bearing_ratio()
                .partial_cmp(&a.2.load_bearing_ratio())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });

        let mut out = String::new();
        writeln!(
            &mut out,
            "{:<28} {:>6} {:>13} {:>7}",
            "rule", "fired", "load-bearing", "ratio"
        )
        .expect("format_rule_report: writing to String cannot fail");
        for (_, name, stats) in rows {
            writeln!(
                &mut out,
                "{:<28} {:>6} {:>13} {:>6.1}%",
                name,
                stats.fired,
                stats.load_bearing,
                stats.load_bearing_ratio() * 100.0,
            )
            .expect("format_rule_report: writing to String cannot fail");
        }
        out
    }
}

/// The strict bound itself: an application is credited iff its output
/// e-node is literally one of `chosen_nodes` — the direct creating
/// application of each node the winning extraction actually selected, and
/// nothing else. No traversal beyond `chosen_nodes`, unlike
/// `derivation_ancestors`/`derivation_ancestors_tight`.
///
/// `ApplicationRecord::minted` (#1118) names the same relation from the
/// other side — which nodes an application created — but reading it would
/// mean scanning every application against every chosen node, where the
/// origin map answers each chosen node in one lookup. The record's
/// `changed()`/`unions` do not enter into it either: the strict bound asks
/// what an application PRODUCED, not whether it merged anything.
fn strict_load_bearing(
    egraph: &EGraph,
    chosen_nodes: &[(EClassId, ENodeId)],
) -> BTreeSet<ApplicationId> {
    let mut result = BTreeSet::new();
    for &(_, tag) in chosen_nodes {
        if let Some(Origin::Rule(app_id)) = egraph.journal().origin(tag) {
            result.insert(app_id);
        }
    }
    result
}

/// The `(EClassId, ENodeId)` pairs [`EGraph::derivation_ancestors`] expects:
/// the node chosen for each class the extraction's term reaches from `root`.
///
/// Reading every `Some` entry out of `choices` would be wrong — the DP that
/// fills it computes costs for every class reachable via *any* candidate
/// while scoring alternatives, so most `choices` vectors have many `Some`
/// entries for classes the winning extraction never uses. The term's own
/// reach is the [`Selection`]. The ancestry walks consume the pairs as a set,
/// so the selection's order is immaterial.
fn chosen_tagged_nodes(
    egraph: &EGraph,
    root: EClassId,
    choices: &[Option<usize>],
) -> Vec<(EClassId, ENodeId)> {
    let term = Selection::of_map(egraph.as_frozen(), root, choices).unwrap_or_else(|refused| {
        panic!(
            "chosen_tagged_nodes: `choices` names no term from root {}: {refused}",
            root.index()
        )
    });
    term.picks().collect()
}

/// Result of running the full episode pipeline once: the extraction the
/// e-graph produced, the hindsight labels derived from it, and the e-graph
/// itself (kept around so callers can further inspect provenance — e.g.
/// `format_derivation_trace` on specific nodes of interest — after the fact).
///
/// No `Debug` derive: [`Saturation`] does not implement `Debug` (its [`RuleSet`] holds
/// `dyn Rewrite` trait objects), so this type can't either without a manual
/// impl that skips `egraph` — not worth it for a struct callers can already
/// inspect field-by-field.
pub struct EpisodeResult {
    /// The saturated, provenance-tracked e-graph.
    pub egraph: Saturation,
    /// The extraction chosen from it (latency-prior cost model).
    pub extraction: ExtractedDAG,
    /// Hindsight labels derived from `extraction` over `egraph`.
    pub labels: EpisodeLabels,
}

/// Run the whole episode pipeline on one expression: saturate → extract
/// (latency-prior [`CostModel`]) → label.
///
/// Kept deliberately simple and synchronous — this is the seed of the
/// future episode collector, not the collector itself. Callers supply the
/// rule set explicitly (mirroring [`RuleSet::new`] everywhere else in
/// this crate); use [`super::all_rules`] for the full library.
#[must_use]
pub fn run_episode(
    arena: &crate::ir::ExprArena,
    root: crate::ir::ExprId,
    rules: Vec<Box<dyn Rewrite>>,
) -> EpisodeResult {
    let mut egraph = Saturation::over(RuleSet::new(rules));
    let root_class = crate::search::egraph::insert(
        arena.term(root),
        &mut egraph,
        crate::search::egraph::Vocabulary::Templates,
    )
    .expect("insert into e-graph");
    SaturationConfig::compatibility(100).run(&mut egraph);

    let costs = CostModel::latency_prior();
    let extraction = extract::extract_dag(&egraph, root_class, &costs);
    let labels = EpisodeLabels::compute(&egraph, extraction.root, &extraction.choices);

    EpisodeResult {
        egraph,
        extraction,
        labels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::OpKind;
    use crate::search::egraph::native::graph::Limits;
    use crate::search::egraph::native::node::ENode;
    use crate::search::egraph::provenance::Origin;
    use crate::search::math::algebra::Commutative;

    /// Minimal rule set for hand-derivable tests: just commutativity of Add,
    /// so every application in these tests is unambiguous.
    fn egraph_with_commutative() -> Saturation {
        let rules: Vec<Box<dyn Rewrite>> = vec![Commutative::new(OpKind::Add)];
        Saturation::over(RuleSet::new(rules))
    }

    /// Find the tag (within `class`) whose origin is `Origin::Rule(app_id)`.
    fn tag_created_by(egraph: &EGraph, class: EClassId, app_id: ApplicationId) -> ENodeId {
        egraph
            .tags(class)
            .find(|&t| egraph.journal().origin(t) == Some(Origin::Rule(app_id)))
            .unwrap_or_else(|| panic!("no node in class {class:?} was created by {app_id:?}"))
    }

    /// (a) Hand-derivable case: one rule application is provably
    /// load-bearing (its product is the chosen extraction), a second
    /// application of the *same* rule, fired against a wholly disjoint
    /// expression never reachable from the chosen root, is provably wasted.
    #[test]
    fn hand_derivable_load_bearing_vs_wasted() {
        let mut eg = egraph_with_commutative();

        // Chosen side: x + y, then commute to y + x — this IS the extraction.
        let x = eg.add(ENode::Var(0));
        let y = eg.add(ENode::Var(1));
        let sum = eg.add(ENode::apply(OpKind::Add, &[x, y]));
        let target = eg
            .find_rewrite_matches()
            .into_iter()
            .find(|t| t.class_id == eg.find(sum))
            .expect("commutative should match x + y");
        assert!(eg.apply_single_rule(target.rule_idx, target.class_id, target.tag));
        let app_load_bearing = ApplicationId(0);

        // Disjoint side: z + w, commuted too, but never referenced by the
        // chosen root (`sum`) or any of its (transitive) children.
        let z = eg.add(ENode::Var(2));
        let w = eg.add(ENode::Var(3));
        let other_sum = eg.add(ENode::apply(OpKind::Add, &[z, w]));
        let other_target = eg
            .find_rewrite_matches()
            .into_iter()
            .find(|t| t.class_id == eg.find(other_sum))
            .expect("commutative should match z + w");
        assert!(eg.apply_single_rule(
            other_target.rule_idx,
            other_target.class_id,
            other_target.tag
        ));
        let app_wasted = ApplicationId(1);
        assert_eq!(eg.journal().recorded_count(), 2);

        // Build the chosen extraction by hand: root = sum's class, choosing
        // the rule-created (commuted) node for `sum`, and node 0 (the only
        // node) for the leaves. `other_sum`/z/w are left as `None` — they
        // are unreachable from `sum`, so `chosen_tagged_nodes` must never
        // need them.
        let sum_class = eg.find(sum);
        let commuted_tag = tag_created_by(&eg, sum_class, app_load_bearing);
        let commuted_idx = eg.tags(sum_class).position(|t| t == commuted_tag).unwrap();

        let mut choices: Vec<Option<usize>> = vec![None; eg.num_classes()];
        choices[eg.find(x).index()] = Some(0);
        choices[eg.find(y).index()] = Some(0);
        choices[sum_class.index()] = Some(commuted_idx);

        let labels = EpisodeLabels::compute(&eg, sum_class, &choices);

        assert_eq!(labels.load_bearing, BTreeSet::from([app_load_bearing]));
        assert_eq!(labels.labels[&app_load_bearing], Label::LoadBearing);
        assert_eq!(labels.labels[&app_wasted], Label::Wasted);

        let stats = labels.rule_stats[&target.rule_idx];
        assert_eq!(stats.fired, 2);
        assert_eq!(stats.load_bearing, 1);
        assert_eq!(stats.wasted(), 1);

        let report = labels.format_rule_report(eg.rules());
        assert!(report.contains("commutative"));
    }

    /// (b) Chain case: rule A's product is consumed by rule B's match, and
    /// B's product is the chosen node. Both applications must be labeled
    /// load-bearing.
    #[test]
    fn chain_both_applications_load_bearing() {
        let mut eg = egraph_with_commutative();

        let x = eg.add(ENode::Var(0));
        let y = eg.add(ENode::Var(1));
        let z = eg.add(ENode::Var(2));
        let inner = eg.add(ENode::apply(OpKind::Add, &[x, y])); // x + y
        let outer = eg.add(ENode::apply(OpKind::Add, &[inner, z])); // (x + y) + z

        // Rule A: commute the inner sum.
        let target_a = eg
            .find_rewrite_matches()
            .into_iter()
            .find(|t| t.class_id == eg.find(inner))
            .expect("commutative should match x + y");
        assert!(eg.apply_single_rule(target_a.rule_idx, target_a.class_id, target_a.tag));
        let app_a = ApplicationId(0);

        // Rule B: commute the outer sum. `inner`'s class now holds two
        // nodes (both "commutative" matches), so target specifically by
        // outer's class.
        let target_b = eg
            .find_rewrite_matches()
            .into_iter()
            .find(|t| t.class_id == eg.find(outer))
            .expect("commutative should match (x + y) + z");
        assert!(eg.apply_single_rule(target_b.rule_idx, target_b.class_id, target_b.tag));
        let app_b = ApplicationId(1);
        assert_eq!(eg.journal().recorded_count(), 2);

        let outer_class = eg.find(outer);
        let inner_class = eg.find(inner);
        let b_product_tag = tag_created_by(&eg, outer_class, app_b);
        let b_product_idx = eg
            .tags(outer_class)
            .position(|t| t == b_product_tag)
            .unwrap();

        // B's product is `z + (x + y)`: its children are z and inner's
        // class. Pick node 0 for z; for inner's class, pick the node A
        // created (so A's application is unambiguously exercised by the
        // chosen path too, not just pulled in via over-approximation).
        let a_product_tag = tag_created_by(&eg, inner_class, app_a);
        let a_product_idx = eg
            .tags(inner_class)
            .position(|t| t == a_product_tag)
            .unwrap();

        let mut choices: Vec<Option<usize>> = vec![None; eg.num_classes()];
        choices[eg.find(x).index()] = Some(0);
        choices[eg.find(y).index()] = Some(0);
        choices[eg.find(z).index()] = Some(0);
        choices[inner_class.index()] = Some(a_product_idx);
        choices[outer_class.index()] = Some(b_product_idx);

        let labels = EpisodeLabels::compute(&eg, outer_class, &choices);

        assert_eq!(labels.labels[&app_a], Label::LoadBearing);
        assert_eq!(labels.labels[&app_b], Label::LoadBearing);
        assert!(labels.load_bearing.contains(&app_a));
        assert!(labels.load_bearing.contains(&app_b));

        let stats = labels.rule_stats[&target_b.rule_idx];
        assert_eq!(stats.fired, 2);
        assert_eq!(stats.load_bearing, 2);
        assert_eq!(stats.wasted(), 0);
    }

    /// (c) Aggregate counts sum correctly on a real saturation episode:
    /// fired == load_bearing + wasted per rule, and the per-rule totals
    /// reconcile against the flat label map / provenance log.
    #[test]
    fn aggregate_counts_reconcile() {
        use crate::ir::ExprArena;

        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let sum = arena.push_binary(crate::ir::OpKind::Add, x, y);
        let doubled = arena.push_binary(crate::ir::OpKind::Mul, sum, sum);
        let root = arena.push_binary(crate::ir::OpKind::Sub, doubled, doubled);

        let result = run_episode(&arena, root, crate::search::egraph::all_rules());

        let total_fired: usize = result.labels.rule_stats.values().map(|s| s.fired).sum();
        let total_load_bearing: usize = result
            .labels
            .rule_stats
            .values()
            .map(|s| s.load_bearing)
            .sum();

        assert_eq!(total_fired, result.egraph.journal().recorded_count());
        assert_eq!(total_fired, result.labels.labels.len());
        assert_eq!(
            total_load_bearing,
            result
                .labels
                .labels
                .values()
                .filter(|&&l| l == Label::LoadBearing)
                .count()
        );
        assert_eq!(
            total_load_bearing,
            result.labels.load_bearing.len().min(total_load_bearing)
        );

        for stats in result.labels.rule_stats.values() {
            assert_eq!(stats.fired, stats.load_bearing + stats.wasted());
        }

        // Report renders without panicking and lists every rule that fired.
        let report = result.labels.format_rule_report(result.egraph.rules());
        assert_eq!(report.lines().count(), 1 + result.labels.rule_stats.len());
    }

    /// The strict bound agrees with the loose bound on a single-hop case
    /// (the one application directly produces the chosen node — no
    /// congruence-closure or child-class over-approximation for the two to
    /// diverge on), and is never a superset of it.
    #[test]
    fn strict_bound_agrees_on_single_hop_and_is_never_a_superset() {
        let mut eg = egraph_with_commutative();

        let x = eg.add(ENode::Var(0));
        let y = eg.add(ENode::Var(1));
        let sum = eg.add(ENode::apply(OpKind::Add, &[x, y]));
        let target = eg
            .find_rewrite_matches()
            .into_iter()
            .find(|t| t.class_id == eg.find(sum))
            .expect("commutative should match x + y");
        assert!(eg.apply_single_rule(target.rule_idx, target.class_id, target.tag));
        let app0 = ApplicationId(0);

        let sum_class = eg.find(sum);
        let commuted_tag = tag_created_by(&eg, sum_class, app0);
        let commuted_idx = eg
            .tags(sum_class)
            .position(|t| t == commuted_tag)
            .expect("the commuted node is in the class it was created in");

        let mut choices: Vec<Option<usize>> = vec![None; eg.num_classes()];
        choices[eg.find(x).index()] = Some(0);
        choices[eg.find(y).index()] = Some(0);
        choices[sum_class.index()] = Some(commuted_idx);

        let loose = EpisodeLabels::compute(&eg, sum_class, &choices);
        let strict = EpisodeLabels::compute_strict(&eg, sum_class, &choices);

        assert_eq!(strict.load_bearing, BTreeSet::from([app0]));
        assert!(strict.load_bearing.is_subset(&loose.load_bearing));
    }

    /// The three bounds are ordered — strict ⊆ tight ⊆ loose — on a real
    /// saturation episode, and all three produce the same well-formed
    /// aggregates. The ordering is the whole reason the spectrum exists: a
    /// measurement that reported the tight bound while silently computing
    /// the loose one would look exactly like a tighter bound.
    #[test]
    fn the_three_bounds_are_ordered_and_all_well_formed() {
        use crate::ir::ExprArena;

        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let sum = arena.push_binary(crate::ir::OpKind::Add, x, y);
        let doubled = arena.push_binary(crate::ir::OpKind::Mul, sum, sum);
        let root = arena.push_binary(crate::ir::OpKind::Sub, doubled, doubled);

        let mut egraph = Saturation::over(RuleSet::new(crate::search::egraph::all_rules()));
        let root_class = crate::search::egraph::insert(
            arena.term(root),
            &mut egraph,
            crate::search::egraph::Vocabulary::Templates,
        )
        .expect("insert into e-graph");
        egraph.saturate_budgeted(Limits {
            iterations: 30,
            minted: 2_000,
            applications: None,
        });

        let costs = CostModel::latency_prior();
        let extraction = extract::extract_dag(&egraph, root_class, &costs);
        let loose = EpisodeLabels::compute(&egraph, extraction.root, &extraction.choices);
        let tight = EpisodeLabels::compute_tight(&egraph, extraction.root, &extraction.choices);
        let strict = EpisodeLabels::compute_strict(&egraph, extraction.root, &extraction.choices);

        for (name, labels) in [("loose", &loose), ("tight", &tight), ("strict", &strict)] {
            let total_fired: usize = labels.rule_stats.values().map(|s| s.fired).sum();
            let total_lb: usize = labels.rule_stats.values().map(|s| s.load_bearing).sum();
            assert_eq!(total_fired, egraph.journal().recorded_count(), "{name}");
            assert_eq!(total_fired, labels.labels.len(), "{name}");
            assert_eq!(
                total_lb,
                labels
                    .labels
                    .values()
                    .filter(|&&l| l == Label::LoadBearing)
                    .count(),
                "{name}"
            );
            for stats in labels.rule_stats.values() {
                assert_eq!(stats.fired, stats.load_bearing + stats.wasted(), "{name}");
            }
        }

        assert!(
            strict.load_bearing.is_subset(&tight.load_bearing),
            "strict ({}) must be a subset of tight ({})",
            strict.load_bearing.len(),
            tight.load_bearing.len()
        );
        assert!(
            tight.load_bearing.is_subset(&loose.load_bearing),
            "tight ({}) must be a subset of loose ({})",
            tight.load_bearing.len(),
            loose.load_bearing.len()
        );
    }
}
