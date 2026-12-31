//! Binary hard attention. Each row has two competing legal implementations.
//! A key picks a column of A. Project the authored query once and reuse it
//! through selection and emission. Rule and binding columns also project
//! onto candidate keys in the live graph. No table keyed by source identity.
pub mod batch;
pub mod local;
use crate::codegen::{dag_query::query, packed::projection::Vector};
use crate::codegen::{platform_frame_model, platform_search_model};
use crate::ir::Term;
use crate::search::contraction::rows::updates::Prices;
use crate::search::egraph::decision::{
    Coefficients, DecisionSchema, Observation, SearchModel, Site,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

pub type Query = [u64; 8];
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Column {
    pub bias: bool,
    pub bits: Query,
}

impl Column {
    #[must_use]
    pub fn score(&self, q: Query) -> bool {
        self.bias ^ Vector::new(q, 1, Prices::default()).parity(&self.bits)
    }
    pub fn flip(&mut self, d: usize) {
        if d == batch::BIAS {
            self.bias ^= true
        } else {
            self.bits[d / 64] ^= 1 << (d % 64)
        }
    }
}

/// The constant column is available during fitting just like a structural bit.
#[must_use]
pub fn support(q: Query, d: usize) -> bool {
    d == batch::BIAS || (q[d / 64] >> (d % 64)) & 1 != 0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    version: u32,
    pub columns: BTreeMap<String, Column>,
    values: Vec<(String, String, u32, u32)>,
    pub fixed_caps: bool,
    pub live_keys: bool,
    /// Historical scalar checkpoints omit frame context. A frame-aware
    /// checkpoint always uses the same packed ranker and named-row prior
    /// during training and CPU scene compilation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frame: Option<FramePrior>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FramePrior {
    revision: u32,
    interactions: usize,
}

/// The two earlier frozen fits provide the starting point for the original rows.
/// The application budget and match legality stay in the normal runner.
#[must_use]
pub fn learned_frame_prior() -> &'static SearchModel {
    static PRIOR: std::sync::LazyLock<SearchModel> = std::sync::LazyLock::new(|| {
        platform_frame_model()
            .clone()
            .with_rewrite_ranks(crate::codegen::packed::rewrite_ranks())
    });
    &PRIOR
}

fn frame_prior() -> FramePrior {
    FramePrior {
        revision: 1,
        interactions: learned_frame_prior().interaction_count(),
    }
}

pub use crate::search::egraph::decision::budget;

/// Parse a dense checkpoint against the registered schemas. Sparse updates
/// belong to SearchModel::reweighted and are never complete checkpoints.
#[must_use]
pub fn parse_prices(text: &str) -> Coefficients {
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some("matrix_row\tcolumn\tweight"),
        "invalid price header"
    );
    let mut edits = BTreeMap::new();
    for line in lines {
        let fields: Vec<_> = line.split('\t').collect();
        let [row, col, v] = fields[..] else {
            panic!("invalid price {line}")
        };
        let weight = v.parse::<u32>().expect("invalid weight");
        assert!(
            edits.insert((row, col), weight).is_none(),
            "duplicate price {row}.{col}"
        );
    }
    let mut table = platform_search_model().coefficients();
    table.retain(|key, value| {
        if let Some(price) = edits.remove(key) {
            *value = price;
            true
        } else {
            false
        }
    });
    assert!(edits.is_empty(), "unknown prices {edits:?}");
    DecisionSchema::identify(&table).expect("incomplete price table");
    table
}

impl Policy {
    #[must_use]
    pub fn new(stock: &Coefficients, alt: &Coefficients) -> Self {
        // validate checks every ordered label and stock value against the selected schema.
        assert!(stock.keys().eq(alt.keys()));
        let columns: BTreeMap<_, _> = stock
            .keys()
            .map(|k| (k.0.to_string(), Column::default()))
            .collect();
        let values = stock
            .iter()
            .map(|(&k, &v)| (k.0.to_string(), k.1.to_string(), v, alt[&k]))
            .collect();
        let fixed_caps = alt.iter().all(|(k, v)| !budget(k.0) || stock[k] == *v);
        let p = Self {
            version: DecisionSchema::identify(stock)
                .expect("incomplete policy table")
                .version(),
            columns,
            values,
            fixed_caps,
            live_keys: true,
            frame: None,
        };
        p.validate();
        p
    }
    fn schema(&self, prior: &SearchModel) -> Coefficients {
        DecisionSchema::from_version(self.version)
            .expect("unknown attention checkpoint")
            .project(prior.coefficients())
    }
    pub(crate) fn validate(&self) {
        let schema = self.schema(platform_search_model());
        let rows: std::collections::BTreeSet<_> = schema.keys().map(|key| key.0).collect();
        assert_eq!(self.columns.len(), rows.len(), "attention row count");
        assert_eq!(self.values.len(), schema.len(), "attention column count");
        for (((row, col), v), (r, c, w, _)) in schema.iter().zip(&self.values) {
            assert_eq!(
                (*row, *col, v),
                (r.as_str(), c.as_str(), w),
                "incompatible coefficient schema"
            );
            assert!(self.columns.contains_key(*row));
        }
        for r in self.columns.keys() {
            assert!(
                (self.fixed_caps && budget(r))
                    || self.values.iter().any(|(s, _, a, b)| s == r && a != b),
                "empty intervention {r}"
            );
        }
    }
    #[must_use]
    pub fn load(path: &Path) -> Self {
        let p: Self = serde_json::from_slice(&std::fs::read(path).expect("read GF(2) policy"))
            .expect("parse GF(2) policy");
        p.validate();
        p
    }
    pub fn save(&self, path: &Path) {
        self.validate();
        let f = std::fs::File::create_new(path).expect("new attention output");
        serde_json::to_writer(&f, self).expect("write policy");
        f.sync_all().unwrap();
    }
    fn project(&self, q: Query) -> BTreeMap<&str, bool> {
        let vector = Vector::new(q, self.columns.len(), Prices::default());
        self.columns
            .iter()
            .map(|(r, c)| {
                (
                    r.as_str(),
                    (!self.fixed_caps || !budget(r)) && (c.bias ^ vector.parity(&c.bits)),
                )
            })
            .collect()
    }
    #[must_use]
    pub fn choices(&self, term: Term<'_>) -> Vec<String> {
        self.project(query(term))
            .into_iter()
            .filter(|x| x.1)
            .map(|(r, _)| r.to_string())
            .collect()
    }
    #[must_use]
    pub fn model(&self, term: Term<'_>) -> SearchModel {
        self.bind(query(term))
    }
    #[must_use]
    pub fn bind(&self, q: Query) -> SearchModel {
        self.bind_on(q, platform_search_model())
    }

    /// Condition placement and all downstream entries on the packed root.
    /// Keep target wire costs, including learned named-row interactions.
    #[must_use]
    pub fn frame_model(&self, term: Term<'_>) -> SearchModel {
        let prior = match self.frame {
            Some(expected) => {
                assert_eq!(
                    expected,
                    frame_prior(),
                    "incompatible frame prior, check the PF_PRICING build setting"
                );
                learned_frame_prior()
            }
            None => platform_frame_model(),
        };
        self.bind_on(query(term), prior)
    }

    /// Record which frozen prior was present during frame interventions.
    #[must_use]
    pub fn with_frame_prior(mut self) -> Self {
        self.frame = Some(frame_prior());
        self
    }

    #[must_use]
    pub fn bind_on(&self, q: Query, prior: &SearchModel) -> SearchModel {
        self.install(q, prior, self.project(q))
    }

    fn install(&self, q: Query, prior: &SearchModel, p: BTreeMap<&str, bool>) -> SearchModel {
        if self.frame.is_some() && std::env::var_os("PF_PATH_AUDIT").is_some() {
            let active: Vec<_> = p.iter().filter_map(|(&r, &on)| on.then_some(r)).collect();
            eprintln!("DAG_POLICY {q:016x?} {active:?}");
        }
        let m = prior
            .reweighted(self.values.iter().map(|(r, c, a, b)| {
                (
                    (r.as_str(), c.as_str()),
                    if p[r.as_str()] { *b } else { *a },
                )
            }))
            .expect("install attention");
        if self.live_keys {
            live(m, |row| p[row])
        } else {
            m
        }
    }
}

// One fixed, reproducible key direction per row in the pilot. Its query
// factor is learned. With k in packed form the extra priority bit is
// q^T (column times direction^T) k. Linear prices settle ties.
fn score(old: u128, key: u64) -> u128 {
    assert!(old < (1u128 << 127), "priority overflow");
    old | (u128::from(key.count_ones() & 1) << 127)
}
/// Bind the two sparse action factors. The matcher owns feasibility.
#[must_use]
pub fn live(mut m: SearchModel, enabled: impl Fn(&str) -> bool) -> SearchModel {
    if enabled("exploration.rule") {
        m = m.with_scheduler(|batch| {
            batch
                .iter()
                .map(|o| match o.site {
                    Site::Rule(id) => score(o.score, id.get()),
                    _ => o.score,
                })
                .collect()
        });
    }
    if enabled("exploration.binding") {
        m = m.with_binding_rank(|o: Observation<'_>, key| score(o.score, key));
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Kernel;
    #[test]
    fn same_head_swapped_ports_change_the_actual_compiler_row() {
        let base = platform_search_model().coefficients();
        let mut alt = base.clone();
        for w in alt.values_mut() {
            *w ^= 1;
        }
        let mut bank = Policy::new(&base, &alt);
        let x = Kernel::x();
        let y = Kernel::y();
        let a = x.sub(&y);
        let b = y.sub(&x);
        let qa = query(a.term());
        let qb = query(b.term());
        let bit = (0..512)
            .find(|&d| support(qa, d) != support(qb, d))
            .expect("ordered witness");
        let r = "exploration.binding";
        let head = bank.columns.get_mut(r).unwrap();
        head.flip(bit);
        head.bias = support(qa, bit);
        assert!(bank.choices(a.term()).is_empty());
        assert_eq!(bank.choices(b.term()), [r]);
        let key = (r, "swap_right");
        assert_eq!(bank.model(a.term()).coefficients()[&key], base[&key]);
        assert_eq!(bank.model(b.term()).coefficients()[&key], alt[&key]);
    }
    #[test]
    fn constrained_head_never_installs_a_budget_change() {
        let base = platform_search_model().coefficients();
        let mut alt = base.clone();
        for (k, w) in &mut alt {
            if !budget(k.0) {
                *w ^= 1;
            }
        }
        let mut bank = Policy::new(&base, &alt);
        assert!(bank.fixed_caps);
        for c in bank.columns.values_mut() {
            c.flip(512);
        }
        let free: std::collections::BTreeSet<_> =
            base.keys().map(|k| k.0).filter(|r| !budget(r)).collect();
        assert!(!free.contains("exploration.applications"));
        assert!(free.contains("bands.cover"));
        assert!(
            bank.choices(Kernel::x().term())
                .iter()
                .map(String::as_str)
                .eq(free)
        );
        assert_eq!(bank.bind([0; 8]).coefficients(), alt);
    }

    #[test]
    #[should_panic(expected = "empty intervention")]
    fn fixed_caps_do_not_excuse_an_empty_free_direction() {
        let base = platform_search_model().coefficients();
        let _policy = Policy::new(&base, &base);
    }

    fn frame_policy() -> Policy {
        let base = platform_search_model().coefficients();
        let mut alt = base.clone();
        for (k, v) in &mut alt {
            if !budget(k.0) {
                *v ^= 1;
            }
        }
        Policy::new(&base, &alt).with_frame_prior()
    }

    #[test]
    fn band_checkpoint_keeps_legacy_labels_and_applies_targeted_price() {
        use super::local::{Gate, Local};
        let mut template = frame_policy();
        let current = template.clone();
        assert_eq!(template.version, DecisionSchema::current().version());
        let legacy = DecisionSchema::from_version(1).unwrap();
        template.version = legacy.version();
        template.values.retain(|v| legacy.includes(&v.0));
        template.columns.retain(|r, _| legacy.includes(r));
        assert!(!template.columns.contains_key("bands.cover"));
        template.validate();
        let mut old = Local {
            local_revision: 1,
            applications: 768.try_into().unwrap(),
            template,
            gates: vec![],
        };
        let base = old.model();
        assert_eq!(base.bands.cover.calls, 1);
        assert_eq!(base.bands.cover.bytes, 0);
        old.template = current;
        old.gates.push(Gate {
            scope: "band".into(),
            row: "bands.cover".into(),
            bias: true,
            keys: vec![],
        });
        let selected = old.model();
        let x = Kernel::x();
        assert_eq!(
            base.coefficients(),
            selected.focused("row", x.term()).coefficients()
        );
        assert_eq!(selected.focused("band", x.term()).bands.cover.bytes, 1);
    }

    #[test]
    fn routing_gates_leave_older_checkpoints_on_the_supplied_prior() {
        use super::local::{Gate, Local};
        let key = ("costs.extraction.routing", "split");
        let prior = platform_search_model().reweighted([(key, 17)]).unwrap();
        let template = frame_policy();
        for version in [1, 2] {
            let schema = DecisionSchema::from_version(version).unwrap();
            let mut old = template.clone();
            old.version = version;
            old.values.retain(|v| schema.includes(&v.0));
            old.columns.retain(|r, _| schema.includes(r));
            let restored: Policy =
                serde_json::from_slice(&serde_json::to_vec(&old).unwrap()).unwrap();
            restored.validate();
            assert!(!restored.columns.contains_key(key.0));
            assert_eq!(restored.bind_on([0; 8], &prior).coefficients()[&key], 17);
        }
        assert_eq!(Local::scopes(key.0), &["extract"]);
        let model = Local {
            local_revision: 1,
            applications: 768.try_into().unwrap(),
            template,
            gates: vec![Gate {
                scope: "extract".into(),
                row: key.0.into(),
                bias: true,
                keys: vec![],
            }],
        }
        .model();
        let x = Kernel::x();
        let stock = model.coefficients()[&key];
        assert_eq!(
            model.focused("extract", x.term()).coefficients()[&key],
            stock ^ 1
        );
        assert_eq!(
            model.focused("allocation", x.term()).coefficients()[&key],
            stock
        );
        assert_eq!(model.exploration.applications.fixed, 768);
    }

    #[test]
    fn siblings_can_choose_different_local_index_prices_without_changing_the_frame() {
        use super::local::{Gate, Key, Local};
        let x = Kernel::x();
        let y = Kernel::y();
        let left = x.add(&y);
        let right = y.add(&x);
        let mut policy = Local {
            local_revision: 1,
            applications: 768.try_into().unwrap(),
            template: frame_policy(),
            gates: vec![Gate {
                scope: "index".into(),
                row: "calls.materialize".into(),
                bias: false,
                keys: vec![Key {
                    path: vec![0],
                    token: 0x300,
                }],
            }],
        };
        let model = policy.model();
        let frame = left.sub(&right);
        let outer = model.focused("frame", frame.term());
        let price = model.calls.materialize.read;
        assert_eq!(outer.calls.materialize.read, price);
        assert_eq!(
            outer.focused("index", left.term()).calls.materialize.read,
            price ^ 1
        );
        assert_eq!(
            outer.focused("index", right.term()).calls.materialize.read,
            price
        );
        assert_eq!(
            outer.focused("plane", left.term()).calls.materialize.read,
            price
        );
        assert_eq!(outer.exploration.applications.fixed, 768);
        for (scope, other) in [
            ("cell", "cell.producer"),
            ("cell.producer", "cell.bake"),
            ("cell.bake", "cell.producer"),
            ("cell.update", "cell.bake"),
        ] {
            policy.gates[0].scope = scope.into();
            let model = policy.model();
            assert_eq!(
                model.focused(scope, left.term()).calls.materialize.read,
                price ^ 1
            );
            assert_eq!(
                model.focused(scope, right.term()).calls.materialize.read,
                price
            );
            assert_eq!(
                model.focused(other, left.term()).calls.materialize.read,
                price
            );
        }
        policy.gates[0].scope = "index".into();
        policy.gates[0].keys.push(Key {
            path: vec![1],
            token: 0x301,
        });
        let parity = policy.model();
        assert_eq!(
            parity.focused("index", left.term()).calls.materialize.read,
            price
        );
    }

    #[test]
    fn frame_context_survives_round_trip_and_keeps_the_platform_wire_overlay() {
        let mut p = frame_policy();
        p.columns.get_mut("calls.materialize").unwrap().flip(512);
        let json = serde_json::to_vec(&p).unwrap();
        let loaded: Policy = serde_json::from_slice(&json).unwrap();
        loaded.validate();
        let m = loaded.frame_model(Kernel::x().term());
        assert_eq!(loaded.frame, Some(frame_prior()));
        assert_eq!(
            m.interaction_count(),
            platform_frame_model().interaction_count()
        );
        assert_eq!(
            m.calls.materialize.read,
            platform_frame_model().calls.materialize.read ^ 1
        );
    }

    #[test]
    #[should_panic(expected = "incompatible frame prior")]
    fn a_mismatched_frame_prior_cannot_silently_reprice_a_checkpoint() {
        let mut p = frame_policy();
        p.frame.as_mut().unwrap().interactions += 1;
        let _model = p.frame_model(Kernel::x().term());
    }

    #[test]
    fn parity_matches_dense_contraction() {
        let q = std::array::from_fn(|i| 0xabcde34389abcdefu64.rotate_left(i as u32));
        let column = Column {
            bits: std::array::from_fn(|i| 0x105571945u64.rotate_right(i as u32)),
            bias: true,
        };
        let mut y = true;
        for bit in 0..512 {
            y ^= support(column.bits, bit) & support(q, bit);
        }
        assert_eq!(y, column.score(q));
    }
}
