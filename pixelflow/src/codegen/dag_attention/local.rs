//! Hard attention at the decision site. A query is the variable-length
//! incidence vector (operand path, opcode) of a rooted subgraph. Probe only
//! positions in the sparse fitted column. No global buckets or DAG expansion.
use super::{Policy, budget, frame_prior, learned_frame_prior};
mod members;
pub mod platform;
use crate::search::egraph::decision::{
    SearchModel,
    focus::{Edits, Probe},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU32,
};

/// Exact equality on one ordered path. The empty path denotes the root.
/// A call body follows port u16::MAX. Other ports use source order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Ord, PartialOrd)]
#[serde(deny_unknown_fields)]
pub struct Key {
    pub path: Vec<u16>,
    pub token: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gate {
    pub scope: String,
    pub row: String,
    pub bias: bool,
    pub keys: Vec<Key>,
}

impl Gate {
    #[must_use]
    pub fn selects(&self, probe: &Probe<'_>) -> bool {
        self.keys
            .iter()
            .fold(self.bias, |a, k| a ^ (probe(&k.path) == Some(k.token)))
    }
}

/// Sparse columns select between the original two legal coefficient rows.
/// The application allowance is supplied separately and cannot be learned.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Local {
    pub local_revision: u32,
    pub applications: NonZeroU32,
    pub template: Policy,
    pub gates: Vec<Gate>,
}

impl Local {
    /// Ordered scopes for fitting a decision. The first scope is the most
    /// local available view. Fixed ceilings deliberately have no gates.
    ///
    /// # Panics
    /// An unknown or unrouted decision requires an explicit registration.
    #[must_use]
    pub fn scopes(row: &str) -> &'static [&'static str] {
        if budget(row) {
            return &[];
        }
        match row {
            "exploration.peel.offer" | "exploration.peel.skip" => &["peel"],
            "allocation.evict" | "allocation.evict_tie" | "allocation.evict_order" => &["eviction"],
            "allocation.retie" => &["retie"],
            "allocation.vector_reserve"
            | "allocation.general_reserve"
            | "allocation.opmask_reserve" => &["emit", "definition", "caller"],
            "bands.cover" => &["band"],
            "runs.height" => &["runs"],
            "calls.materialize" => &[
                "placement",
                "index",
                "plane",
                "filtered",
                "cell",
                "cell.producer",
                "cell.bake",
                "cell.update",
                "resident",
                "producer",
                "row",
                "tile",
            ],
            "calls.reuse" => &[
                "placement",
                "cell.producer",
                "resident",
                "producer",
                "row",
                "tile",
            ],
            _ => match row.split_once('.').expect("missing decision family").0 {
                "allocation" => &["allocation"],
                "guards" => &["guard"],
                "induction" => &["counter"],
                "interleave" => &["emit", "caller", "definition"],
                "columns" => &["row"],
                "sweep" | "traversal" => &["traversal"],
                "exploration" => &["explore"],
                "costs" => &["extract"],
                "calls" | "boundary" | "temporal" => &["placement"],
                _ => panic!("missing attention scope for {row}"),
            },
        }
    }

    /// Install the immutable query program. Codegen, training and the
    /// configured scene entry all use this exact evaluator.
    ///
    /// # Panics
    /// Reject mismatched priors, duplicate or unavailable columns and
    /// attempts to learn a fixed search ceiling.
    #[must_use]
    pub fn model(&self) -> SearchModel {
        let base = match self.template.frame {
            Some(version) => {
                assert_eq!(version, frame_prior(), "wrong frame prior");
                learned_frame_prior()
            }
            None => crate::codegen::platform_search_model(),
        };
        self.bind(base.clone())
    }

    fn bind(&self, mut prior: SearchModel) -> SearchModel {
        assert_eq!(self.local_revision, 1, "unsupported local policy");
        self.template.validate();
        assert!(
            self.template.fixed_caps,
            "local policy requires fixed limits"
        );
        assert!(
            self.template
                .columns
                .values()
                .all(|c| !c.bias && c.bits == [0; 8]),
            "legacy global gates in local template"
        );
        prior.exploration.applications = crate::search::egraph::decision::allowance::Weights {
            fixed: self.applications.get(),
            classes: 0,
            minted: 0,
        };
        let schema = self.template.schema(&prior);
        let mut grouped: BTreeMap<String, Vec<(Gate, Edits)>> = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for g in &self.gates {
            let row = g.row.as_str();
            assert!(
                !budget(row) && seen.insert((&g.scope, &g.row)),
                "duplicate or constrained local gate {g:?}"
            );
            assert_eq!(
                g.keys.iter().collect::<BTreeSet<_>>().len(),
                g.keys.len(),
                "repeated local coordinate"
            );
            assert!(
                g.keys.iter().all(|k| k.path.len() <= 64),
                "probe exceeds depth limit"
            );
            // Retain root scopes in earlier checkpoints. New fitting uses
            // only the decision-specific views in scopes().
            let legal = Self::scopes(row).contains(&g.scope.as_str())
                || match g.scope.as_str() {
                    "emit" | "definition" | "caller" => [
                        "allocation.",
                        "guards.",
                        "sweep.",
                        "induction.",
                        "interleave.",
                    ]
                    .iter()
                    .any(|p| row.starts_with(p)),
                    "row" | "tile" | "producer" | "frame" => true,
                    _ => false,
                };
            assert!(legal, "unregistered local decision {g:?}");
            let edits: Edits = schema
                .keys()
                .zip(&self.template.values)
                .filter(|(_, (r, _, a, b))| r == row && a != b)
                .map(|(&k, (_, _, _, v))| (k, *v))
                .collect();
            assert!(!edits.is_empty(), "empty local decision {row}");
            grouped
                .entry(g.scope.clone())
                .or_default()
                .push((g.clone(), edits));
        }
        let audit = std::env::var_os("PF_PATH_AUDIT").is_some();
        if audit {
            eprintln!("LOCAL_POLICY {} {}", self.applications, self.gates.len());
        }
        let members = grouped
            .get("extract")
            .map(|rows| members::Program::new(rows.clone()));
        let scalar = prior.with_fixed_focus(move |scope, probe| {
            let mut updates = Edits::new();
            if let Some(rows) = grouped.get(scope) {
                for (gate, edits) in rows {
                    let on = gate.selects(probe);
                    if audit
                        && matches!(
                            scope,
                            "index"
                                | "cell"
                                | "cell.producer"
                                | "cell.bake"
                                | "cell.update"
                                | "caller"
                                | "tile"
                                | "peel"
                        )
                    {
                        eprintln!(
                            "LOCAL_GATE {scope} {} {} {:?}",
                            gate.row,
                            u8::from(on),
                            probe(&[])
                        );
                    }
                    if on {
                        updates.extend_from_slice(edits);
                    }
                }
            }
            updates
        });
        match members {
            Some(program) => scalar.with_member_program(move |n, probe| program.project(n, probe)),
            None => scalar,
        }
    }
}

#[test]
fn platform_prior_binds_every_free_local_row_and_leaves_caps_fixed() {
    let stock = crate::codegen::platform_search_model().coefficients();
    let mut alt = stock.clone();
    for ((row, _), w) in &mut alt {
        if !budget(row) {
            *w ^= 1;
        }
    }
    let template = Policy::new(&stock, &alt);
    let mut gates = Vec::new();
    for row in template.columns.keys() {
        let scopes = Local::scopes(row);
        assert_eq!(scopes.is_empty(), budget(row));
        for scope in scopes {
            gates.push(Gate {
                row: row.clone(),
                scope: (*scope).into(),
                bias: false,
                keys: vec![Key {
                    path: vec![1, 0],
                    token: 77,
                }],
            });
        }
    }
    let local = Local {
        local_revision: 1,
        applications: 768.try_into().unwrap(),
        template,
        gates,
    };
    let model = local.model();
    assert_eq!(model.exploration.applications.fixed, 768);
    let baseline = model.coefficients();
    let scopes = local
        .template
        .columns
        .keys()
        .flat_map(|row| Local::scopes(row).iter().copied())
        .collect::<BTreeSet<_>>();
    for scope in scopes {
        let a = model.focused_query(scope, &|p| (p == [1, 0]).then_some(77));
        let b = model.focused_query(scope, &|p| (p == [0, 1]).then_some(77));
        assert_eq!(b.coefficients(), baseline);
        for (k, w) in a.coefficients() {
            let expected = if Local::scopes(k.0).contains(&scope) {
                alt[&k]
            } else {
                baseline[&k]
            };
            assert_eq!(w, expected, "{scope} {k:?}");
        }
    }
}
