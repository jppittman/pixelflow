//! A sparse GF(2) product of target price bits and ordered member probes.
//! Resolve the price operand once, then share the ordinary packed evaluator.
use super::{Gate, Key, Local, SearchModel, budget};
use crate::ir::{OpKind, PlatformCostVector};
use crate::search::egraph::CostModel;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// One coefficient of the interaction between a target and a member.
/// For price bit b and path indicators x0, x1, the output is
/// x0 XOR (b AND (x0 XOR x1)). Both paths use the same decision scope.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Switch {
    pub row: String,
    pub scope: String,
    pub column: String,
    pub bit: u32,
    pub probes: [Key; 2],
}

/// The named platform vector and attention coefficients can be varied
/// independently. The target vector supplies both the prices paid by the
/// optimizer and the bits used to choose each ordered graph projection.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub prices: Vec<(String, usize)>,
    pub local: Local,
    pub interactions: Vec<Switch>,
}

impl Joint {
    /// Start at the target calibration and retain the supplied local terms.
    #[must_use]
    pub fn new(local: Local) -> Self {
        let prices = PlatformCostVector::column_names()
            .into_iter()
            .zip(crate::codegen::platform_cost_vector().to_array())
            .map(|(name, value)| (name.to_owned(), value))
            .collect();
        Self {
            prices,
            local,
            interactions: Vec::new(),
        }
    }

    /// Require a complete, ordered price vector with the target's semantics.
    fn vector(&self) -> PlatformCostVector {
        let names = PlatformCostVector::column_names();
        assert_eq!(self.prices.len(), names.len(), "incomplete platform vector");
        let stock = crate::codegen::platform_cost_vector().to_array();
        let values = std::array::from_fn(|i| {
            let (name, value) = &self.prices[i];
            assert_eq!(name, names[i], "wrong platform column");
            assert!(
                u32::try_from(*value).is_ok(),
                "price outside decision range"
            );
            if let Some(op) = OpKind::from_name(name) {
                if !PlatformCostVector::is_priced_real_op(op) || op == OpKind::Dwrt {
                    assert_eq!(*value, stock[i], "structural or legalization price changed");
                } else if stock[i] > 0 {
                    assert!(*value > 0, "zero operation price");
                }
            }
            *value
        });
        PlatformCostVector::from_array(values)
    }

    fn project(&self) -> Local {
        let mut local = self.local.clone();
        assert!(local.template.frame.is_none(), "incompatible frame prior");
        let mut seen = BTreeSet::new();
        for term in &self.interactions {
            assert!(seen.insert(term), "duplicate platform interaction");
            assert!(
                !budget(&term.row) && local.template.columns.contains_key(&term.row),
                "constrained or unknown platform gate"
            );
            assert!(
                Local::scopes(&term.row).contains(&term.scope.as_str()),
                "invalid platform scope"
            );
            assert!(
                term.bit < u32::BITS
                    && term.probes[0] != term.probes[1]
                    && term.probes.iter().all(|k| k.path.len() <= 64),
                "invalid platform interaction"
            );
            let (_, price) = self
                .prices
                .iter()
                .find(|(name, _)| *name == term.column)
                .expect("unknown platform column");
            let key = &term.probes[(price >> term.bit) & 1];
            let gates = &mut local.gates;
            let idx = gates
                .iter()
                .position(|g| g.scope == term.scope && g.row == term.row)
                .unwrap_or_else(|| {
                    gates.push(Gate {
                        row: term.row.clone(),
                        scope: term.scope.clone(),
                        bias: false,
                        keys: Vec::new(),
                    });
                    gates.len() - 1
                });
            let g = &mut gates[idx];
            if let Some(at) = g.keys.iter().position(|k| k == key) {
                g.keys.remove(at);
                if !g.bias && g.keys.is_empty() {
                    gates.remove(idx);
                }
            } else {
                g.keys.push(key.clone());
            }
        }
        local
    }

    /// Bind constant decision rows over a calibrated or fitted price vector.
    /// No expression probe or price-conditioned attention term is permitted.
    ///
    /// # Panics
    /// Rejects invalid checkpoints or any expression-dependent decision.
    #[must_use]
    pub fn static_model(&self) -> SearchModel {
        assert!(
            self.interactions.is_empty()
                && self.local.gates.iter().all(|g| g.bias && g.keys.is_empty()),
            "conditional gate in static model"
        );
        self.model()
    }

    /// Install the same prices into extraction, calls and register traffic.
    /// Host scheduling defaults and the fixed search limits survive binding.
    ///
    /// # Panics
    /// Rejects unknown labels, invalid prices, illegal gates or an incompatible policy.
    #[must_use]
    pub fn model(&self) -> SearchModel {
        let vector = self.vector();
        let mut prior = crate::codegen::platform_search_model().clone();
        let derived = SearchModel::from_cost_model(CostModel::from_platform_vector(vector));
        prior.costs = derived.costs;
        prior.calls = derived.calls;
        prior.allocation = derived.allocation;
        let projected = self.project();
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            let before = crate::codegen::platform_cost_vector().to_array();
            let changed = vector
                .to_array()
                .into_iter()
                .zip(before)
                .filter(|(x, y)| x != y)
                .count();
            eprintln!(
                "PLATFORM_ATTENTION {} {} {} {}",
                changed,
                self.interactions.len(),
                projected.gates.len(),
                serde_json::to_string(&projected.gates).expect("serialize gate trace")
            );
        }
        projected.bind(prior)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::dag_attention::Policy;

    fn empty() -> Joint {
        let stock = crate::codegen::platform_search_model().coefficients();
        let mut alt = stock.clone();
        for ((row, _), value) in &mut alt {
            if !budget(row) {
                *value ^= 1;
            }
        }
        Joint::new(Local {
            local_revision: 1,
            applications: 768.try_into().unwrap(),
            template: Policy::new(&stock, &alt),
            gates: vec![],
        })
    }

    #[test]
    fn static_row_and_platform_price_survive_together() {
        let mut p = empty();
        let initial = p.static_model();
        let price = p
            .prices
            .iter_mut()
            .find(|(name, _)| name == OpKind::Mul.name())
            .unwrap();
        price.1 += 1;
        let fitted = price.1;
        let prices = p.static_model();
        assert_ne!(initial.costs.cost(OpKind::Mul), fitted);
        p.local.gates.push(Gate {
            scope: "extract".into(),
            row: "costs.extraction.choice".into(),
            bias: true,
            keys: vec![],
        });
        let model = p.static_model();
        let focused = model.focused_query("extract", &|_| panic!("static policy probed a graph"));
        assert_eq!(focused.costs.cost(OpKind::Mul), fitted);
        assert_ne!(focused.coefficients(), prices.coefficients());
    }

    #[test]
    #[should_panic(expected = "conditional gate in static model")]
    fn static_refuses_local_attention() {
        let mut p = empty();
        p.local.gates.push(Gate {
            scope: "extract".into(),
            row: "costs.extraction.choice".into(),
            bias: true,
            keys: vec![Key {
                path: vec![],
                token: 0,
            }],
        });
        drop(p.static_model());
    }

    #[test]
    fn target_bit_changes_the_port_and_its_price_independently() {
        let mut p = empty();
        let base = p.local.model();
        let initial = p.model();
        assert_eq!(base.coefficients(), initial.coefficients());
        assert_eq!(
            base.costs.platform_vector(),
            initial.costs.platform_vector()
        );
        let i = p
            .prices
            .iter()
            .position(|(name, _)| name == OpKind::Gather.name())
            .unwrap();
        let a = p.prices[i].1;
        let other = a.checked_mul(2).unwrap();
        assert!(other > a);
        let bit = (a ^ other).trailing_zeros();
        let sw = Switch {
            scope: "extract".into(),
            row: "costs.extraction.choice".into(),
            column: p.prices[i].0.clone(),
            bit,
            probes: [
                Key {
                    path: vec![0],
                    token: 47,
                },
                Key {
                    path: vec![1],
                    token: 47,
                },
            ],
        };
        let site = |path: &[u16]| (path == [0]).then_some(47);
        p.interactions.push(sw.clone());
        let old = p.project().gates[0].selects(&site);
        let before = p.model();
        assert_eq!(before.costs.cost(OpKind::Gather), a);
        p.prices[i].1 = other;
        let rebound = p.model();
        assert_eq!(rebound.costs.cost(OpKind::Gather), other);
        assert_ne!(old, p.project().gates[0].selects(&site));
        assert_eq!(p.interactions, [sw]);
        let choice = |model: &SearchModel| {
            model
                .focused_query("extract", &site)
                .costs
                .extraction
                .choice
        };
        assert_ne!(choice(&before), choice(&rebound));
        p.interactions.clear();
        assert_eq!(
            p.model().costs.platform_vector(),
            rebound.costs.platform_vector()
        );
        assert!(p.project().gates.is_empty());
    }

    #[test]
    #[should_panic(expected = "wrong platform column")]
    fn reordered_prices_fail_before_installation() {
        let mut p = empty();
        p.prices.swap(0, 1);
        drop(p.model());
    }
}
