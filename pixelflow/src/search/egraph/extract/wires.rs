//! A work estimate can carry one signed correction beside the physical
//! prior. The stock instantiation stores only u64. Both use identical
//! dependency, sharing, scope and fixed-point logic.
#[cfg(test)]
use crate::ir::Traversal as _;
use super::*;
use crate::search::runtime::interactions::encode;

/// Local operation as written and with resolved literal operands.
/// It carries the physical price before any operand adjustment.
pub(crate) struct Charge<'a> {
    pub prior: u64,
    pub node: &'a ENode,
    pub form: &'a ENode,
    pub visits: u64,
}

pub(crate) trait Work: Copy + Default {
    const SIGNED: bool;
    fn prior(self) -> u64;
    fn adjustment(self) -> i128 {
        0
    }
    fn add(self, rhs: Self) -> Self;
    /// Remove a known subset of an unsaturated sum.
    fn remove(self, subset: Self) -> Self;
    fn with_retained(self, held: (u64, i128)) -> Self;
    fn repeat(self, trips: u64) -> Self;
    fn arms(prices: &decision::Extraction, a: Self, b: Self) -> Self;
    fn charge(
        charge: Charge<'_>,
        inputs: impl Iterator<Item = Option<OpKind>>,
        costs: &impl CostFunction,
    ) -> Self;
    fn wire_rank(self, base: u128) -> Option<decision::WireRank> {
        Self::SIGNED.then(|| decision::WireRank {
            adjustment: self.adjustment(),
            key: self.rank(base),
        })
    }
    fn rank(self, base: u128) -> u128 {
        base
    }
}

impl Work for u64 {
    fn with_retained(self, held: (u64, i128)) -> Self {
        assert_eq!(held.1, 0, "unsigned retained price");
        self.saturating_add(held.0)
    }
    const SIGNED: bool = false;
    fn remove(self, subset: Self) -> Self {
        self.checked_sub(subset)
            .expect("removed work must be present")
    }
    fn prior(self) -> u64 {
        self
    }
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }
    fn repeat(self, trips: u64) -> Self {
        fold_work(self, trips)
    }
    fn arms(prices: &decision::Extraction, a: Self, b: Self) -> Self {
        prices.arms(a, b)
    }
    fn charge(
        Charge { prior, .. }: Charge<'_>,
        _: impl Iterator<Item = Option<OpKind>>,
        _: &impl CostFunction,
    ) -> Self {
        prior
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Signed {
    pub prior: u64,
    pub adjustment: i128,
}

impl Signed {
    fn new(prior: u64, adjustment: i128) -> Self {
        Self {
            prior,
            adjustment: if prior == u64::MAX { 0 } else { adjustment },
        }
    }
}

impl Work for Signed {
    fn with_retained(self, held: (u64, i128)) -> Self {
        self.add(Self::new(held.0, held.1))
    }
    const SIGNED: bool = true;
    fn remove(self, subset: Self) -> Self {
        Self::new(
            self.prior.remove(subset.prior),
            self.adjustment
                .checked_sub(subset.adjustment)
                .expect("wire difference overflow"),
        )
    }
    fn prior(self) -> u64 {
        self.prior
    }
    fn adjustment(self) -> i128 {
        self.adjustment
    }
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.prior.saturating_add(rhs.prior),
            self.adjustment.saturating_add(rhs.adjustment),
        )
    }
    fn repeat(self, trips: u64) -> Self {
        Self::new(
            fold_work(self.prior, trips),
            self.adjustment
                .checked_mul(trips.into())
                .expect("wire trip overflow"),
        )
    }
    fn arms(prices: &decision::Extraction, a: Self, b: Self) -> Self {
        let sum = a
            .adjustment
            .checked_add(b.adjustment)
            .expect("guard wire overflow");
        Self::new(
            prices.arms(a.prior, b.prior),
            sum.div_euclid(2) + sum.rem_euclid(2),
        )
    }
    fn rank(self, base: u128) -> u128 {
        if self.prior == u64::MAX {
            return u128::MAX;
        }
        let signed = i128::try_from(base)
            .expect("wire prior exceeds i128")
            .checked_mul(crate::search::runtime::interactions::SCALE)
            .and_then(|x| x.checked_add(self.adjustment))
            .expect("wire rank overflow");
        // Flipping the sign bit preserves signed order in an unsigned key.
        (signed as u128) ^ (1u128 << 127)
    }
    fn charge(
        Charge {
            prior,
            node,
            form,
            visits,
        }: Charge<'_>,
        inputs: impl Iterator<Item = Option<OpKind>>,
        costs: &impl CostFunction,
    ) -> Self {
        if let Some((_, adjustment)) = costs.integrated(CostNode(node)) {
            return Self::new(prior, adjustment);
        }
        let Some(weights) = costs.extraction().interactions.as_ref() else {
            return Self::new(prior, 0);
        };
        let table = &weights.0;
        // Opaque calls are priced by the native boundary, with no opcode.
        let Some(consumer) = node.shape() else {
            return Self::new(prior, 0);
        };
        // A shift's count and a derivative's axis are not classes, and the
        // arena spells each as a `Const` on port 1: charge that wire as it
        // is emitted.
        let shift = matches!(node, ENode::Shift { .. } | ENode::Derivative { .. })
            .then_some(Some(OpKind::Const));
        let mut adjustment = 0i128;
        for (port, input) in inputs.chain(shift).enumerate() {
            let Some(producer) = input else { continue };
            let Some(&weight) = table.get(&encode((
                producer,
                consumer,
                u32::try_from(port).expect("wire port exceeds u32"),
            ))) else {
                continue;
            };
            let uses = match (port, form) {
                (1, ENode::Fold { header, .. }) => costs.trips(*header),
                _ => 1,
            };
            adjustment = adjustment
                .checked_add(i128::from(weight) * i128::from(uses))
                .expect("wire sum overflow");
        }
        Self::new(
            prior,
            adjustment
                .checked_mul(visits.into())
                .expect("wire visit overflow"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::decision::SearchModel;
    use std::collections::BTreeMap;

    #[test]
    fn frame_work_crosses_the_wasm_word_boundary_and_saturates() {
        let limit = u64::from(u32::MAX);
        assert_eq!(Work::add(limit, 1), 1 << 32);
        assert_eq!(Work::add(u64::MAX - 1, 2), u64::MAX);
        let total = Signed::new(limit, 6).with_retained((limit, -4));
        assert_eq!((total.prior, total.adjustment), (2 * limit, 2));
        let saturated = total.add(Signed::new(u64::MAX - 1, -3));
        assert_eq!(saturated.prior, u64::MAX);
        assert_eq!(saturated.rank(0), u128::MAX);
        assert_eq!(total.repeat(u64::MAX).prior, u64::MAX);
    }

    #[test]
    fn directed_prices_change_both_passes_on_one_frozen_graph() {
        let mut graph = EGraph::new();
        let x = graph.add(ENode::Var(0));
        let two = graph.add(ENode::constant(2.));
        let add = graph.add(ENode::apply(OpKind::Add, &[x, x]));
        let mul = graph.add(ENode::apply(OpKind::Mul, &[x, two]));
        graph.union(add, mul);
        let root = graph.add(ENode::apply(OpKind::Abs, &[add]));
        graph.rebuild();
        let frozen = Frozen::new(graph.as_frozen(), root);
        let mut base = SearchModel::default();
        base.costs.set_cost(OpKind::Add, 1);
        base.costs.set_cost(OpKind::Mul, 3);
        let run = |model: &SearchModel, expected: OpKind| {
            let mut passes = 0;
            let picked = extract_recorded(
                frozen.problem(),
                &Pricing {
                    costs: &model.costs,
                    shape: bounds::POINT,
                },
                Insertion,
                || (),
                |_, choices, _| {
                    passes += 1;
                    let id = graph.find(add);
                    let index = choices[id.index()].expect("chosen input");
                    assert_eq!(
                        graph.nodes(id).nth(index).expect("chosen node").shape(),
                        Some(expected)
                    );
                },
            );
            assert_eq!(passes, 2);
            picked.dag_cost
        };
        let stock = run(&base, OpKind::Add);
        let price = |port| {
            base.clone().with_interactions(BTreeMap::from([(
                encode((OpKind::Const, OpKind::Mul, port)),
                -48,
            )]))
        };
        assert_eq!(run(&price(0), OpKind::Add), stock);
        let seen = std::sync::Arc::new(std::sync::Mutex::new([false; 4]));
        let write = seen.clone();
        let tracked = price(1).observe(move |row| {
            let index = match row.site {
                Site::TreeMember(..) => 0,
                Site::SharedMember(..) => 1,
                Site::Tree => 2,
                Site::Shared => 3,
                _ => {
                    assert!(row.wire.is_none());
                    return;
                }
            };
            let r = row.wire.expect("missing learned comparison key");
            let signed = 4 * i128::try_from(row.score).unwrap() + r.adjustment;
            assert_eq!(r.key, (signed as u128) ^ (1u128 << 127));
            if r.adjustment == -48 {
                write.lock().unwrap()[index] = true;
            }
        });
        assert!(run(&tracked, OpKind::Mul) > stock);
        assert_eq!(*seen.lock().unwrap(), [true; 4]);
        assert_eq!(base.interaction_count(), 0);
        assert_eq!(price(1).interaction_count(), 1);
        assert_eq!(run(&base, OpKind::Add), stock);
    }

    #[test]
    fn two_ports_share_the_producer_only_in_the_dag() {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let m = g.add(ENode::apply(OpKind::Abs, &[x]));
        let root = g.add(ENode::apply(OpKind::Add, &[m, m]));
        let frozen = Frozen::new(g.as_frozen(), root);
        let p = frozen.problem();
        let model = SearchModel::default().with_interactions(BTreeMap::from([
            (encode((OpKind::Var, OpKind::Abs, 0)), -7),
            (encode((OpKind::Abs, OpKind::Add, 0)), 2),
            (encode((OpKind::Abs, OpKind::Add, 1)), 3),
        ]));
        let shape = bounds::fixed([32, 8]);
        let selected = extract_dag_over(
            p,
            &Pricing {
                costs: &model.costs,
                shape,
            },
        );
        let (_, tree, dag) = selected
            .selection
            .price_work::<Signed, _>(p, &model.costs, |v| shape.evals(v));
        assert_eq!(tree.adjustment, (-14 + 5) * 32 * 8);
        assert_eq!(dag.adjustment, (-7 + 5) * 32 * 8);
        assert!(Signed::new(2, -20).rank(2) < Signed::new(1, 0).rank(1));
        assert_eq!(Signed::new(u64::MAX, -20).rank(0), u128::MAX);
    }

    #[test]
    #[should_panic(expected = "invalid port")]
    fn malformed_wire_is_rejected_at_installation() {
        let _invalid = SearchModel::default().with_interactions(BTreeMap::from([(1 << 24, 1)]));
    }
}
