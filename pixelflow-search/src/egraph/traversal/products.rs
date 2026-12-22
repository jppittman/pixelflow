//! Schedule a finite column as ordered products. The only evidence needed
//! here is that the producer permits this product (and possibly padding).
//! No predicate, operator or backend is part of either factorization law.
use super::{EGraph, Id, N, Rewrite, RewriteAction, RootShapes, Saturation, ordered};
use crate::egraph::{
    CostFunction, HARD_MINTED_LIMIT, Limits, RuleSet, SaturationStop,
    extract::extract_dag,
    fold_rules::{HeadNode, HeadRef, Plan},
};
use pixelflow_ir::OpKind;

fn primes(mut n: u32) -> impl Iterator<Item = (u32, usize)> {
    let mut p = 2;
    std::iter::from_fn(move || {
        while p <= n / p && !n.is_multiple_of(p) {
            p += 1;
        }
        if n < 2 {
            return None;
        }
        let divisor = if p > n / p { n } else { p };
        let mut power = 0;
        while n.is_multiple_of(divisor) {
            n /= divisor;
            power += 1;
        }
        Some((divisor, power))
    })
}

/// Every domain head is identified by a remaining width w dividing n,
/// and a divisor r of w (1 names the unsplit head). For p^e in n the
/// exponent choices satisfy 0 <= j <= i <= e. Count the possible heads
/// before offering the search, even when the body is close to the cap.
fn heads(n: u32) -> usize {
    primes(n).map(|(_, e)| (e + 1) * (e + 2) / 2).product()
}

/// The mixed-radix isomorphism [0,n) ≅ [0,n/p) × [0,p).
/// Prime generators suffice. Each choice introduces a strictly smaller
/// quotient, shared through hash-consing across all paths to that shape.
struct Split;
impl Rewrite for Split {
    fn name(&self) -> &str {
        "domain-factor"
    }
    fn root_shapes(&self) -> RootShapes {
        RootShapes::Any
    }
    fn apply(&self, g: &EGraph, id: Id, node: &N) -> Option<RewriteAction> {
        let N::Partition {
            width,
            demand,
            radix: 0,
            inner: None,
        } = *node
        else {
            return None;
        };
        let (radix, _) = primes(width).find(|(p, _)| {
            !g.nodes(id)
                .any(|n| matches!(n,N::Partition{radix,..} if radix==p))
        })?;
        let mut nodes = vec![];
        let inner = (width > radix).then(|| {
            nodes.push(HeadNode::Partition {
                width: width / radix,
                demand: demand.div_ceil(radix),
                radix: 0,
                inner: None,
            });
            HeadRef::Plan(0)
        });
        let root = HeadRef::Plan(nodes.len() as u32);
        nodes.push(HeadNode::Partition {
            width,
            demand,
            radix,
            inner,
        });
        Some(RewriteAction::Plan(Plan { nodes, root }))
    }
}

/// (Q × B) × A ≅ Q × (B × A). The residual demand is unchanged
/// because ceil(ceil(d/a)/b) = ceil(d/(ab)).
struct Associate;
impl Rewrite for Associate {
    fn name(&self) -> &str {
        "domain-reassociate"
    }
    fn root_shapes(&self) -> RootShapes {
        RootShapes::Any
    }
    fn apply(&self, g: &EGraph, id: Id, node: &N) -> Option<RewriteAction> {
        let N::Partition {
            width,
            demand,
            radix: a,
            inner: Some(child),
        } = *node
        else {
            return None;
        };
        for n in g.nodes(child) {
            let N::Partition {
                width: w,
                demand: d,
                radix: b,
                inner,
            } = *n
            else {
                panic!("non-domain quotient")
            };
            if b == 0 {
                continue;
            }
            assert_eq!((w, d), (width / a, demand.div_ceil(a)));
            let radix = a.checked_mul(b).expect("domain product overflow");
            let candidate = N::Partition {
                width,
                demand,
                radix,
                inner,
            };
            if !g.holds(id, candidate) {
                return Some(RewriteAction::Create(candidate));
            }
        }
        None
    }
}

/// Incremental cost of a product level. A policy sees only the finite shape.
/// All alternatives refer to one body. Its cost is included by the policy.
/// Use consistent, small units. If even the cheapest choice exceeds the
/// extractor's host-word range, prices are rounded down at a common scale.
pub trait ProductCost {
    /// Whole direct evaluation, or None when a prepared product is required.
    fn direct(&self) -> Option<u64>;
    /// Cost of one factor including any intermediate planes it introduces.
    fn factor(&self, width: u32, demand: u32, radix: u32) -> u64;
}

const LIMIT: usize = usize::MAX / 2;
struct Price<'a, P: ?Sized> {
    policy: &'a P,
    shift: u32,
}
impl<P: ProductCost + ?Sized> CostFunction for Price<'_, P> {
    fn node_cost(&self, node: &N, _: Option<OpKind>) -> usize {
        let cost = match *node {
            N::Extent(0) => self.policy.direct(),
            N::Partition { radix: 0, .. } => None,
            N::Partition {
                width,
                demand,
                radix,
                ..
            } => Some(self.policy.factor(width, demand, radix)),
            // The scalar term and the collection spine are shared. Charge
            // only the differences in traversal, never a second copy.
            _ => Some(0),
        };
        cost.map_or(LIMIT, |v| (v >> self.shift).min(LIMIT as u64) as usize)
    }
}

/// Only the producer knows whether it can supply identity extension.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Padding {
    Exact,
    Identity,
}

/// The actual scalar body, its ordered collection and all equivalent
/// product traversals live in this one graph, scoped to a finite demand.
pub(crate) struct Products {
    graph: EGraph,
    column: Id,
    demand: u32,
}
impl Products {
    pub(crate) fn graph() -> Saturation {
        Saturation::over(RuleSet::new(vec![Box::new(Split), Box::new(Associate)]))
    }

    /// An alternative padded domain is lawful only with an identity
    /// witness. Padding once, before decomposition, keeps all inner products
    /// exact and prevents repeated ceiling division from exploding the graph.
    pub(crate) fn bind(
        mut sat: Saturation,
        body: Id,
        width: u32,
        demand: u32,
        padding: Padding,
    ) -> Option<Self> {
        assert!(
            (2..=width).contains(&demand) && u64::from(width) <= pixelflow_ir::Fold::EXACT_BOUND
        );
        // Four symbolic traversal nodes and a Collect per alternative.
        let padded = (padding == Padding::Identity).then(|| width.next_power_of_two());
        let required = 4 + 1 + heads(width) + padded.map_or(0, |n| 1 + heads(n));
        if sat.num_classes() + required >= HARD_MINTED_LIMIT {
            return None;
        }
        let column = ordered(&mut sat, body).col;
        let mut offer = |width| {
            let extent = sat.add(N::Partition {
                width,
                demand,
                radix: 0,
                inner: None,
            });
            let alternative = sat.add(N::Collect {
                axis: 0,
                block: 1,
                children: [body, extent],
            });
            sat.union(column, alternative);
        };
        offer(width);
        if let Some(n) = padded {
            offer(n);
        }
        sat.rebuild();
        let stats = sat.saturate_budgeted(Limits {
            iterations: HARD_MINTED_LIMIT,
            minted: HARD_MINTED_LIMIT,
            applications: None,
        });
        assert_eq!(
            stats.stop,
            SaturationStop::Quiesced,
            "incomplete product search: {stats:?}"
        );
        Some(Self {
            graph: sat.into_graph(),
            column,
            demand,
        })
    }

    pub(crate) fn choose<P: ProductCost + ?Sized>(&self, cost: &P) -> Vec<u32> {
        let g = &self.graph;
        // Clamping each large price independently could leave a whole
        // quadratic traversal tied with a much cheaper chain on wasm32.
        // Rescale only if no choice fits. One level always exists, so even
        // a u64::MAX price fits after fewer than 64 shifts.
        let mut prices = Price {
            policy: cost,
            shift: 0,
        };
        let dag = loop {
            let candidate = extract_dag(g, self.column, &prices);
            if candidate.total_cost < LIMIT {
                break candidate;
            }
            prices.shift += 8;
            assert!(prices.shift < 64, "no affordable product");
        };
        let chosen = |id| {
            let c = g.find(id);
            let idx = dag.choices[c.index()].expect("unpriced collection");
            *g.nodes(c).nth(idx).expect("missing choice")
        };
        let N::Collect {
            children: [_, extent],
            axis: 0,
            block: 1,
        } = chosen(self.column)
        else {
            panic!("expected a column")
        };
        let mut path = vec![];
        let mut next = Some(extent);
        while let Some(id) = next {
            match chosen(id) {
                N::Extent(0) if path.is_empty() && cost.direct().is_some() => return vec![],
                N::Partition { radix, inner, .. } if radix > 1 => {
                    path.push(radix);
                    next = inner;
                }
                _ => panic!("invalid product traversal"),
            }
        }
        path
    }
    pub(crate) fn demand(&self) -> u32 {
        self.demand
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    #[test]
    fn only_composition_discovers_composites() {
        for n in [2u32, 3, 17, 60, 256, 257, 65537, 1 << 24] {
            for reverse in [true, false] {
                let mut rules: Vec<Box<dyn Rewrite>> = vec![Box::new(Split), Box::new(Associate)];
                if reverse {
                    rules.reverse();
                }
                let mut g = Saturation::over(RuleSet::new(rules));
                let body = g.add(N::Var(0));
                let p = Products::bind(g, body, n, n, Padding::Exact).expect("within budget");
                let graph = &p.graph;
                let mut count = 0;
                for class in graph.class_ids() {
                    let mut factors = BTreeSet::new();
                    let mut shape = None;
                    for node in graph.nodes(class) {
                        let &N::Partition {
                            width,
                            demand,
                            radix,
                            inner,
                        } = node
                        else {
                            continue;
                        };
                        shape = Some(width);
                        assert_eq!(width, demand);
                        if radix == 0 {
                            continue;
                        }
                        assert_eq!(inner.is_some(), width > radix);
                        assert!(factors.insert(radix));
                        if let Some(i) = inner {
                            assert!(
                                graph.nodes(i).all(
                                    |n| matches!(n,N::Partition{width:w,..} if *w==width/radix)
                                )
                            );
                        }
                    }
                    if let Some(w) = shape {
                        count += 1;
                        let expected: BTreeSet<u32> = (1..)
                            .take_while(|i| i <= &(w / i))
                            .filter(|i| w.is_multiple_of(*i))
                            .flat_map(|i| [i, w / i])
                            .filter(|i| *i > 1)
                            .collect();
                        assert_eq!(factors, expected);
                    }
                }
                if n == 60 {
                    assert_eq!(count, 11);
                }
                if n.is_power_of_two() {
                    assert_eq!(count, n.ilog2());
                }
            }
        }
        let mut g = Saturation::over(RuleSet::new(vec![Box::new(Split)]));
        let body = g.add(N::Var(0));
        let p = Products::bind(g, body, 60, 60, Padding::Exact).expect("within budget");
        let factors: BTreeSet<u32> = p
            .graph
            .class_ids()
            .flat_map(|c| p.graph.nodes(c))
            .filter_map(|n| match *n {
                N::Partition {
                    width: 60, radix, ..
                } if radix > 0 => Some(radix),
                _ => None,
            })
            .collect();
        assert_eq!(factors, BTreeSet::from([2, 3, 5]));
    }
}
