//! Hard attention at the decision site. A query is the variable-length
//! incidence vector (operand path, opcode) of a rooted subgraph. Probe only
//! positions in the sparse fitted column. No global buckets or DAG expansion.
use super::{Policy, budget, frame_prior, learned_frame_prior};
use pixelflow_search::egraph::decision::{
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
    /// Install the immutable query program. Codegen, training and the
    /// configured scene entry all use this exact evaluator.
    ///
    /// # Panics
    /// Reject mismatched priors, duplicate or unavailable columns and
    /// attempts to learn a fixed search ceiling.
    #[must_use]
    pub fn model(&self) -> SearchModel {
        assert_eq!(self.local_revision, 1, "unsupported local policy");
        self.template.validate();
        assert_eq!(
            self.template.frame,
            Some(frame_prior()),
            "wrong frame prior"
        );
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
        let mut prior = learned_frame_prior().clone();
        prior.exploration.applications = pixelflow_search::egraph::decision::allowance::Weights {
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
            let legal = match g.scope.as_str() {
                "index" | "plane" | "filtered" | "cell" | "cell.producer" => {
                    row == "calls.materialize"
                }
                "eviction" => matches!(
                    row,
                    "allocation.evict" | "allocation.evict_tie" | "allocation.evict_order"
                ),
                "retie" => row == "allocation.retie",
                "peel" => matches!(row, "exploration.peel.offer" | "exploration.peel.skip"),
                "emit" | "definition" | "caller" => [
                    "allocation.",
                    "guards.",
                    "sweep.",
                    "induction.",
                    "interleave.",
                ]
                .iter()
                .any(|p| row.starts_with(p)),
                "band" => row == "bands.cover",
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
        prior.with_fixed_focus(move |scope, probe| {
            let mut updates = Edits::new();
            if let Some(rows) = grouped.get(scope) {
                for (gate, edits) in rows {
                    let on = gate.selects(probe);
                    if audit
                        && matches!(
                            scope,
                            "index" | "cell" | "cell.producer" | "caller" | "tile" | "peel"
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
        })
    }
}
