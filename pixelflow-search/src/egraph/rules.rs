//! Rule identity: what names a rewrite rule when its position moves.
//!
//! A `Vec<Box<dyn Rewrite>>` gives every rule an index, and an index is the
//! obvious thing to key a per-rule table on — a trained policy's weights, a
//! label table, a JSON report. It is also not an identity. `all_rules()`
//! returns a vector; inserting a rule renumbers everything after it and
//! reordering renumbers everything, and neither change touches the tables
//! that were keyed by the old numbering. The reorder is the dangerous one:
//! a same-length permutation repoints every weight in a checkpoint and
//! nothing anywhere is the wrong length, so nothing complains.
//!
//! [`RuleId`] is the fix, and it is the same fix the NNUE checkpoint format
//! already applies to operators (`op_names` → `op_index`, with a loud
//! disagreement check): key by a name, not by a slot. Rules are the one axis
//! that never got that treatment.
//!
//! The name has to *discriminate*, which family names do not —
//! [`Rewrite::name`] answers `"commutative"` for all four `Commutative`
//! instances. [`rule_label`] pairs [`Rewrite::instance_name`] with
//! [`Rewrite::specialization`]. Compositions retain both operands’ labels,
//! including each operator. [`RuleId`] hashes this same label.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use std::sync::OnceLock;

use pixelflow_ir::key::fnv1a64;

use super::rewrite::Rewrite;

/// The canonical, stable name of one rule *instance*.
///
/// `"commutative(Mul)"` for the `Mul` instance of the `Commutative` family;
/// the bare family name (`"fma-fusion"`) for a family with one instance.
/// This is the string a report should print and the string [`RuleId`]
/// hashes — the two must not drift, so nothing else may render a rule.
#[must_use]
pub fn rule_label(rule: &dyn Rewrite) -> String {
    let name = rule.instance_name();
    match rule.specialization() {
        Some(op) => format!("{name}({op:?})"),
        None => String::from(name),
    }
}

/// A stable identity for a rewrite rule, independent of its position in any
/// rule vector.
///
/// Derived from [`rule_label`], so it survives both reordering and
/// insertion. Two builds of the same rule agree; a rule that is renamed does
/// not, which is the correct answer — a renamed rule is a different rule as
/// far as a checkpoint trained against the old one is concerned, and the
/// mismatch should be loud.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RuleId(u64);

impl RuleId {
    /// The id of `rule`, from its [`rule_label`].
    #[must_use]
    pub fn of(rule: &dyn Rewrite) -> Self {
        Self::from_label(&rule_label(rule))
    }

    /// The id a given canonical label hashes to — the entry point for a
    /// loader reading rule keys back out of a checkpoint or a JSON report.
    #[must_use]
    pub fn from_label(label: &str) -> Self {
        Self(fnv1a64(label.as_bytes()))
    }

    /// The raw digest, for serialization.
    #[must_use]
    pub fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Debug for RuleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RuleId({:016x})", self.0)
    }
}

impl fmt::Display for RuleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// A position in one [`RuleSet`]: [`RuleSet::indices`] hands them out, and
/// nothing else mints one.
///
/// [`RuleId`] is the identity that survives a reordering; this is the dense
/// handle the sweep indexes its per-rule tables with, and it is only
/// meaningful against the set that minted it (nothing checks that: a handle
/// from another set of equal length silently names a different rule). Holding it as its own type
/// keeps a rule's position from being confused with any other `usize` an
/// application record carries (a class, a step, a count).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RuleIdx(usize);

impl RuleIdx {
    /// The position, for a consumer that keeps its own table parallel to the
    /// set (a checkpoint's weights, a report's rows).
    #[must_use]
    pub fn get(self) -> usize {
        self.0
    }
}

impl fmt::Display for RuleIdx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A digest over a rule vocabulary — over a [`RuleSet`]'s ordered ids.
///
/// Order is part of it, not just content: saturation under a budget is
/// order-sensitive, so the same rules in a different sequence can extract a
/// different (equally valid, differently priced) term.
///
/// This names the *vocabulary* and nothing wider: a guide checkpoint records
/// the fingerprint of the set it was trained against and refuses to load
/// against another, so the digest is written to disk and must keep meaning
/// that. What a saturation *cache* must key on — the budget as well — is
/// [`SaturationKey`](super::optimizer::SaturationKey).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Fingerprint(u64);

impl Fingerprint {
    /// The raw digest.
    #[must_use]
    pub fn get(self) -> u64 {
        self.0
    }

    /// Reconstruct a fingerprint from a digest read back off disk.
    ///
    /// The inverse of [`Self::get`], and the only way a checkpoint loader
    /// living outside this crate (JSON parsing belongs in
    /// `pixelflow-pipeline`) can say "these weights were trained against
    /// vocabulary X" without inventing a second identity type. It asserts
    /// nothing: a digest that names no rule set this build has is exactly
    /// what [`LinearCandidateGuide::new`](crate::nnue::guide::linear::LinearCandidateGuide::new)
    /// refuses, and refusing it there is what keeps the check in one place.
    #[must_use]
    pub fn from_raw(digest: u64) -> Self {
        Self(digest)
    }

    /// Little-endian bytes, for mixing into a cache key.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }
}

impl fmt::Debug for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fingerprint({:016x})", self.0)
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// An ordered rule vocabulary, plus the ids that name its members.
///
/// Frozen at construction and shared behind `Arc`s: cloning a set is cheap,
/// so an [`Optimizer`](super::optimizer::Optimizer) hands the same vocabulary
/// to as many [`Saturation`](super::Saturation)s as it likes without
/// rebuilding it, and the ids it computed once are provably the ids of the
/// rules those runs apply. The sweep visits rules in this order, so the order
/// is part of what a set means.
#[derive(Clone)]
pub struct RuleSet {
    rules: Arc<Vec<Box<dyn Rewrite>>>,
    ids: Arc<Vec<RuleId>>,
    fingerprint: Fingerprint,
    pub(super) contractions_only: bool,
}

impl RuleSet {
    /// The production vocabulary: [`super::all_rules`], in declaration
    /// order.
    #[must_use]
    pub fn production() -> Self {
        static CACHE: OnceLock<RuleSet> = OnceLock::new();
        CACHE.get_or_init(|| Self::new(super::all_rules())).clone()
    }

    /// [`RuleSet::production`] plus the absolute fusions and the bounded-fold
    /// decompositions.
    ///
    /// An absolute fusion is a choice between an instruction one target has
    /// and its steps everywhere else, so it waits for the tier that prices
    /// against a target (`crate::math::fusion::absolute_fusion_rules`).
    ///
    /// The runtime tier's set, and only its: the macro tier's set holds no
    /// fold rule, so a `kernel!` fold reaches the runtime tier as the one
    /// `Reduce` it lowered to, and is unrolled or factored there, at bake
    /// time. Adding them to [`super::all_rules`] instead would perturb the
    /// pinned rule-set grids that `crate::math::inflate`'s inflation study
    /// measures against — a changed baseline for no measurement's sake. Which rules a tier holds is
    /// already a place the tiers differ (so is the vocabulary, and so is
    /// whether extraction is priced against a lattice).
    #[must_use]
    pub fn runtime() -> Self {
        static CACHE: OnceLock<RuleSet> = OnceLock::new();
        CACHE
            .get_or_init(|| Self::new(Self::runtime_rules()))
            .clone()
    }

    fn runtime_rules() -> Vec<Box<dyn Rewrite>> {
        let mut rules = super::all_rules();
        rules.extend(Self::compiled_runtime_fusions());
        rules.extend(super::fold_rules::fold_rules());
        rules
    }

    pub(crate) fn product_rule(&self) -> Option<RuleIdx> {
        let product = RuleId::of(&super::traversal::PairFolds);
        self.ids.iter().position(|&id| id == product).map(RuleIdx)
    }

    pub(crate) fn products() -> Self {
        static CACHE: OnceLock<RuleSet> = OnceLock::new();
        CACHE
            .get_or_init(|| {
                let mut rules = Self::runtime_rules();
                rules.push(Box::new(super::traversal::PairFolds));
                Self::new(rules)
            })
            .clone()
    }

    /// A rule set over an explicit vector — the research harnesses that
    /// compare orderings, and the tests.
    #[must_use]
    pub fn new(rules: Vec<Box<dyn Rewrite>>) -> Self {
        let ids: Vec<RuleId> = rules.iter().map(|r| RuleId::of(r.as_ref())).collect();
        let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.0.to_le_bytes()).collect();
        Self {
            contractions_only: rules
                .iter()
                .all(|r| crate::math::laws::pointwise_contraction(r.as_ref())),
            rules: Arc::new(rules),
            ids: Arc::new(ids),
            fingerprint: Fingerprint(fnv1a64(&id_bytes)),
        }
    }

    /// Every position in the set, in sweep order.
    pub fn indices(&self) -> impl Iterator<Item = RuleIdx> + use<> {
        (0..self.ids.len()).map(RuleIdx)
    }

    /// The rule a handle names.
    ///
    /// # Panics
    ///
    /// If `idx` was minted by a longer set.
    #[must_use]
    pub fn rule(&self, idx: RuleIdx) -> &dyn Rewrite {
        self.rules[idx.0].as_ref()
    }

    /// The id of the rule a handle names.
    ///
    /// # Panics
    ///
    /// If `idx` was minted by a longer set.
    #[must_use]
    pub fn id(&self, idx: RuleIdx) -> RuleId {
        self.ids[idx.0]
    }

    /// Digest over the ordered sequence of [`RuleId`]s — content *and*
    /// order.
    #[must_use]
    pub fn fingerprint(&self) -> Fingerprint {
        self.fingerprint
    }

    /// How many rules.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The id at a position — the translation a caller holding a positional
    /// `rule_idx` (a journal `ApplicationRecord` in [`super::provenance`],
    /// a candidate) needs to name what it is holding.
    #[must_use]
    pub fn id_of(&self, idx: usize) -> Option<RuleId> {
        self.ids.get(idx).copied()
    }

    /// The position of an id, for a consumer that has to index back into a
    /// positional structure.
    #[must_use]
    pub fn index_of(&self, id: RuleId) -> Option<usize> {
        self.ids.iter().position(|&i| i == id)
    }

    /// The ordered ids.
    #[must_use]
    pub fn ids(&self) -> &[RuleId] {
        &self.ids
    }

    /// The canonical label at a position.
    #[must_use]
    pub fn label_of(&self, idx: usize) -> Option<String> {
        self.rules.get(idx).map(|r| rule_label(r.as_ref()))
    }
}

impl Default for RuleSet {
    fn default() -> Self {
        Self::production()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;

    /// G5, and the guard that keeps the queued 33-rule batch honest: every
    /// rule in the production vocabulary must have its own id.
    ///
    /// This is the property `Rewrite::name` alone does not have — 30 of the
    /// 62 instances answer to 11 shared family names — and the reason
    /// `specialization` exists.
    #[test]
    fn every_production_rule_has_a_distinct_id() {
        let set = RuleSet::production();
        let mut by_id: BTreeMap<RuleId, Vec<String>> = BTreeMap::new();
        for idx in 0..set.len() {
            let id = set.id_of(idx).expect("id_of within len");
            by_id
                .entry(id)
                .or_default()
                .push(set.label_of(idx).expect("label_of within len"));
        }
        let collisions: Vec<_> = by_id.values().filter(|labels| labels.len() > 1).collect();
        assert!(
            collisions.is_empty(),
            "rule ids must be distinct; collided: {collisions:?}"
        );
        assert_eq!(
            by_id.len(),
            set.len(),
            "one id per rule instance in the production set"
        );
    }

    /// The bug this module exists to prevent: family names alias, so a table
    /// keyed by `name()` silently aggregates four rules into one bucket.
    /// Pinned as a *fact about `name()`*, so that if someone later makes
    /// names discriminating this test fails and points here.
    #[test]
    fn family_names_alias_but_labels_do_not() {
        let rules = super::super::all_rules();
        let mut names: BTreeMap<&str, usize> = BTreeMap::new();
        let mut labels: BTreeMap<String, usize> = BTreeMap::new();
        for r in &rules {
            *names.entry(r.name()).or_insert(0) += 1;
            *labels.entry(rule_label(r.as_ref())).or_insert(0) += 1;
        }
        assert!(
            names.len() < rules.len(),
            "precondition: family names are known to alias"
        );
        assert_eq!(
            labels.len(),
            rules.len(),
            "labels must not alias: {:?}",
            labels.iter().filter(|&(_, &n)| n > 1).collect::<Vec<_>>()
        );
    }

    /// The fingerprint covers order, not just content — the whole reason it
    /// is not simply a hash of the rule names as a set.
    #[test]
    fn fingerprint_covers_order() {
        let a = RuleSet::production();
        let mut reversed = super::super::all_rules();
        reversed.reverse();
        let b = RuleSet::new(reversed);
        assert_eq!(a.len(), b.len());
        assert_ne!(
            a.fingerprint(),
            b.fingerprint(),
            "a reordering must change the fingerprint"
        );
    }

    /// Two constructions of the production set agree — the property a
    /// checkpoint written by one build and read by another depends on.
    #[test]
    fn fingerprint_is_reproducible() {
        assert_eq!(
            RuleSet::production().fingerprint(),
            RuleSet::production().fingerprint()
        );
    }

    /// A label round-trips to the same id, which is what lets a loader read
    /// rule keys back out of JSON.
    #[test]
    fn label_round_trips_to_id() {
        let set = RuleSet::production();
        for idx in 0..set.len() {
            let label = set.label_of(idx).expect("label");
            assert_eq!(RuleId::from_label(&label), set.id_of(idx).expect("id"));
        }
    }

    /// Repeated calls to `RuleSet::runtime()` and `RuleSet::production()` reuse
    /// the same cached backing `Arc`s instead of rebuilding and rehashing rules.
    #[test]
    fn runtime_and_production_share_backing_arc() {
        let rt_a = RuleSet::runtime();
        let rt_b = RuleSet::runtime();
        assert!(Arc::ptr_eq(&rt_a.rules, &rt_b.rules));
        assert!(Arc::ptr_eq(&rt_a.ids, &rt_b.ids));

        let prod_a = RuleSet::production();
        let prod_b = RuleSet::production();
        assert!(Arc::ptr_eq(&prod_a.rules, &prod_b.rules));
        assert!(Arc::ptr_eq(&prod_a.ids, &prod_b.ids));
    }
}
