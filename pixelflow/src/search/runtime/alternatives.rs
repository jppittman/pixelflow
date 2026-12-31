//! Seed equalities once under the exploration policy. The same frozen
//! problem serves all extraction prices, tiles and targets.
mod fixed;
mod indices;
use super::Job;
use crate::ir::OpKind;
use crate::search::egraph::decision::{ExplorationOrder, chain};
use crate::search::egraph::{Declined, EClassId, EGraph, ENode, insert::with_expansions};
use std::collections::BTreeSet;

pub(super) fn seed(
    job: &Job<'_>,
    graph: &mut EGraph,
    policy: ExplorationOrder<'_>,
) -> Result<EClassId, Declined> {
    admit_leaves(job, graph);
    let root = with_expansions(job.input.term(), job.alternatives, graph)?;
    let root = seed_consumers(graph, root, policy);
    if !job.alternatives.is_empty() {
        graph.rebuild();
    }
    Ok(graph.find(root))
}

#[cfg(feature = "native-api")]
pub(super) fn seed_witness(
    job: &Job<'_>,
    graph: &mut EGraph,
    policy: ExplorationOrder<'_>,
) -> Result<crate::search::egraph::InsertedWitness, Declined> {
    admit_leaves(job, graph);
    let mut witness = crate::search::egraph::insert::with_expansions_witness(
        job.input.term(),
        job.alternatives,
        graph,
    )?;
    let root = seed_consumers(graph, witness.root, policy);
    if !job.alternatives.is_empty() {
        graph.rebuild();
    }
    witness.root = graph.find(root);
    Ok(witness)
}

fn admit_leaves(job: &Job<'_>, graph: &mut EGraph) {
    for (&key, &(_, variance)) in job.leaves {
        graph.admit_unit(key, variance);
    }
}

pub(super) fn seed_consumers(
    graph: &mut EGraph,
    root: EClassId,
    policy: ExplorationOrder<'_>,
) -> EClassId {
    // Snapshot chain heads before adding any synthetic selects. A suffix
    // used only as the next miss belongs to its enclosing chain.
    let (heads, conversions) = chain_heads(graph, root);
    let mut changed = crate::search::egraph::quotient::keys::seed(graph, root);
    changed |= indices::seed(graph);
    changed |= fixed::seed(graph, &conversions);
    for head in heads {
        if let Some(other) = factor_demand(graph, head, policy) {
            graph.union(head, other);
            changed = true;
        }
    }
    if changed {
        graph.rebuild();
    }
    graph.find(root)
}

fn chain_heads(graph: &EGraph, root: EClassId) -> (Vec<EClassId>, Vec<EClassId>) {
    let mut conversions = Vec::new();
    let mut heads = vec![false; graph.num_classes()];
    heads[graph.find(root).index()] = true;
    for id in graph.class_ids() {
        for node in graph.nodes(id) {
            if node.op() == Some(OpKind::TruncToInt) {
                conversions.push(id);
            }
            let inputs = node.children_slice();
            let visible = match node.op() {
                Some(OpKind::If) if factored_body(graph, inputs[0], inputs[1]) => &inputs[..1],
                Some(OpKind::If) => &inputs[..2],
                _ => inputs,
            };
            for &child in visible {
                heads[graph.find(child).index()] = true;
            }
        }
    }
    let chains = graph
        .class_ids()
        .filter(|&id| heads[id.index()] && conditional(graph, id).is_some())
        .collect();
    (chains, conversions)
}

const MAX_ARMS: usize = 32;

// A second extraction can receive the first one's answer. In
// (A | (B | C)) ? (A ? p : B ? q : r) : bg, the hit is the body
// of the existing guard. Factoring it again builds A | B inside
// A | (B | C). Skip only this edge. Another reader can still name
// the body as a chain head. Match the whole chain in priority order.
fn factored_body(graph: &EGraph, mut guard: EClassId, mut body: EClassId) -> bool {
    for matched in 0..MAX_ARMS {
        let Some([test, _, next]) = conditional(graph, graph.find(body)) else {
            return matched > 0;
        };
        let test = graph.find(test);
        let tail = graph.nodes(graph.find(guard)).find_map(|node| {
            if node.op() != Some(OpKind::BitOr) {
                return None;
            }
            let args = node.children_slice();
            match (graph.find(args[0]), graph.find(args[1])) {
                (a, b) if a == test => Some(b),
                (a, b) if b == test => Some(a),
                _ => None,
            }
        });
        let Some(tail) = tail else { return false };
        guard = tail;
        body = next;
    }
    false
}

fn conditional(graph: &EGraph, id: EClassId) -> Option<[EClassId; 3]> {
    let node = graph.nodes(id).find(|node| node.op() == Some(OpKind::If))?;
    Some(node.children_slice().try_into().expect("If arity"))
}

// Only work shared across the first split can move inside the guard.
// Follow alternative spellings too. This is a discovery filter, not a
// price or a claim that a particular spelling will survive extraction.
fn reachable(graph: &EGraph, roots: impl IntoIterator<Item = EClassId>) -> BTreeSet<EClassId> {
    let mut pending: Vec<_> = roots.into_iter().collect();
    let mut seen = BTreeSet::new();
    while let Some(id) = pending.pop() {
        let id = graph.find(id);
        if seen.insert(id) {
            for node in graph.nodes(id) {
                pending.extend_from_slice(node.children_slice());
            }
        }
    }
    seen
}

fn opportunity(
    graph: &EGraph,
    arms: &[(EClassId, EClassId)],
    fallback: EClassId,
) -> Option<chain::Inputs> {
    let later = &arms[1..];
    let mut outside = reachable(graph, later.iter().map(|&(mask, _)| mask));
    // A union speculates later masks. An opaque call could hide a loop.
    // For a retained application its expansion is already in this class
    // and the walk above visited its inputs. Gather is the bounded sampler.
    for &id in &outside {
        if graph
            .nodes(id)
            .all(|node| matches!(node, ENode::Ref { .. }))
            || graph.nodes(id).any(|node| {
                matches!(node, ENode::Reduce { .. })
                    || matches!(node.op(), Some(OpKind::RawGather | OpKind::Dwrt))
            })
        {
            return None;
        }
    }
    let later_masks = outside.len() as u128;
    let (mask, first) = arms[0];
    outside.extend(reachable(graph, [mask, fallback]));
    let left = reachable(graph, [first]);
    let right = reachable(graph, later.iter().map(|&(_, hit)| hit));
    let shared = left
        .intersection(&right)
        .filter(|&&id| {
            !outside.contains(&id)
                && graph
                    .nodes(id)
                    .any(|n| n.op().is_some() || matches!(n, ENode::Reduce { .. }))
        })
        .count();
    Some(chain::Inputs {
        fixed: 1,
        arms: arms.len() as u128,
        later_masks,
        shared: shared as u128,
    })
}

/// A ? p : (B ? q : r) = (A | B) ? (A ? p : q) : r.
/// Offer just the maximal chain once. Reapplying the equality to its
/// own output produces redundant unions of masks. Keep growth bounded.
fn factor_demand(
    graph: &mut EGraph,
    root: EClassId,
    policy: ExplorationOrder<'_>,
) -> Option<EClassId> {
    let mut arms = Vec::new();
    let mut fallback = root;
    while let Some([mask, hit, miss]) = conditional(graph, fallback) {
        if arms.len() == MAX_ARMS {
            return None;
        }
        arms.push((mask, hit));
        fallback = miss;
    }
    if arms.len() < 2 {
        return None;
    }
    let inputs = opportunity(graph, &arms, fallback)?;
    let local = policy.evaluator.local("explore", &|path| {
        crate::search::egraph::decision::focus::class(graph.as_frozen(), root, path)
    });
    if !policy.offer_guard(root, inputs, local) {
        return None;
    }
    let (mut guard, mut body) = arms.pop().expect("at least two arms");
    for (mask, hit) in arms.into_iter().rev() {
        guard = graph.add(ENode::apply(OpKind::BitOr, &[guard, mask]));
        body = graph.add(ENode::apply(OpKind::If, &[mask, hit, body]));
    }
    Some(graph.add(ENode::apply(OpKind::If, &[guard, body, fallback])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExprData, Kernel, LatticeShape};
    use crate::search::egraph::{
        CostModel,
        extract::{Pricing, extract_dag_over},
    };
    use crate::search::egraph::{Vocabulary, insert};
    use crate::search::runtime::{runtime_optimizer, saturated_for};
    use std::collections::BTreeMap;

    #[test]
    fn one_saturation_two_prices() {
        check_prices(0);
    }

    #[test]
    fn guard_choice_survives_enclosing_expressions() {
        check_prices(3);
    }

    fn check_prices(depth: usize) {
        let x = Kernel::x();
        let y = Kernel::y();
        let shared = x.mul(&y).sqrt();
        let a = x.lt(&Kernel::constant(2.));
        let b = x.lt(&Kernel::constant(4.));
        let field = a.select(shared.neg(), b.select(shared.abs(), 0.));
        let field = (0..depth).fold(field, |f, _| f.sin());
        let term = field.term();
        let job = Job {
            input: crate::search::runtime::Prepared::new(term),
            leaves: &BTreeMap::new(),
            alternatives: &[],
        };
        let shape = LatticeShape::new([1920, 1080]);
        let obtained = saturated_for(&job, &mut runtime_optimizer(shape)).unwrap();
        let problem = obtained.saturated.frozen.problem();
        let choose = |price| {
            let mut costs = CostModel::latency_prior();
            costs.set_cost(OpKind::BitOr, price);
            costs.set_cost(OpKind::Sqrt, 100);
            let dag = extract_dag_over(
                problem,
                &Pricing {
                    costs: &costs,
                    shape,
                },
            );
            let (a, r) = dag.to_arena(problem.egraph());
            let model = crate::search::egraph::decision::SearchModel::from_cost_model(costs);
            let mut opt = runtime_optimizer(shape).model(&model);
            let (mut graph, witness) =
                crate::search::runtime::seed_with_witness(term, &opt).unwrap();
            let selected = opt.run(&mut graph, witness.root);
            let (probe, root) = selected.to_arena(&graph, witness.root);
            assert_eq!(a.term(r).canonical(), probe.term(root).canonical());
            guard(&a, r, depth)
        };
        assert_eq!(choose(1), OpKind::BitOr);
        assert_eq!(choose(1000), OpKind::Lt);
    }

    fn guard(arena: &crate::ir::ExprArena, r: crate::ir::ExprId, depth: usize) -> OpKind {
        let mut n = arena.at(r);
        for _ in 0..depth {
            let (ExprData::Op(OpKind::Sin), &[arg]) = (n.get(), &*n.kids()) else {
                panic!("expected enclosing sine")
            };
            n = arg;
        }
        let (ExprData::Op(OpKind::If), &[m, _, _]) = (n.get(), &*n.kids()) else {
            panic!("expected select")
        };
        m.kind()
    }

    fn offered(field: &Kernel) -> bool {
        let term = field.term();
        let mut graph = EGraph::new();
        let root = insert(term, &mut graph, Vocabulary::Runtime).unwrap();
        factor_demand(
            &mut graph,
            root,
            ExplorationOrder {
                policy: &crate::search::egraph::decision::Exploration::DEFAULT,
                evaluator: &crate::search::egraph::decision::Evaluator::LINEAR,
            },
        )
        .is_some()
    }

    #[test]
    fn repeated_extraction_respects_a_guard_per_use() {
        let x = Kernel::x();
        let a = x.lt(&Kernel::constant(2.));
        let b = x.lt(&Kernel::constant(4.));
        let c = x.lt(&Kernel::constant(6.));
        let shared = x.sin();
        let body = a.select(shared.neg(), b.select(shared.abs(), 0.));
        assert!(offered(&body));
        let guarded = b.or(&c).or(&a).select(&body, 1.);
        let offered_again = |field: &Kernel| {
            let mut graph = EGraph::new();
            let root = insert(field.term(), &mut graph, Vocabulary::Runtime).unwrap();
            let hit = insert(body.term(), &mut graph, Vocabulary::Runtime).unwrap();
            chain_heads(&graph, root).0.contains(&graph.find(hit))
        };
        assert!(!offered_again(&guarded));
        assert!(!offered_again(&a.or(&b.or(&c)).select(&body, 1.)));
        assert!(offered_again(&guarded.add(&body)));
        assert!(offered_again(&a.or(&c).select(&body, 1.)));
    }

    #[test]
    fn skips_unshared_unavoidable_and_speculative_work() {
        let x = Kernel::x();
        let heavy = x.sin();
        let a = x.lt(&Kernel::constant(2.));
        let b = x.lt(&Kernel::constant(4.));
        let p = heavy.neg();
        let q = heavy.abs();
        let costly_mask = Kernel::sum_over(5, |i| x.add(i)).lt(&Kernel::constant(30.));
        assert!(offered(&a.select(&p, b.select(&q, 0.))));
        for field in [
            a.select(&p, b.select(x.cos(), 0.)),
            a.select(&p, b.select(&q, &heavy)),
            a.select(&p, heavy.lt(&x).select(&q, 0.)),
            a.select(&p, costly_mask.select(&q, 0.)),
        ] {
            assert!(!offered(&field));
        }
    }

    #[test]
    fn offering_a_combined_guard_is_priced_before_caching_and_after_safety() {
        use crate::search::egraph::decision::{SearchModel, Site};
        use std::sync::{Arc, Mutex};
        let x = Kernel::x();
        let shared = x.sin().cos();
        let a = x.lt(&Kernel::constant(37.125));
        let b = x.lt(&Kernel::constant(52.75));
        let field = a.select(shared.neg(), b.select(shared.abs(), 0.));
        let term = field.term();
        let job = Job {
            input: crate::search::runtime::Prepared::new(term),
            leaves: &BTreeMap::new(),
            alternatives: &[],
        };
        let build = |model: &SearchModel| {
            let mut opt = runtime_optimizer(LatticeShape::POINT).model(model);
            saturated_for(&job, &mut opt).unwrap().saturated
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let mut model = SearchModel::default().observe(move |obs| {
            if matches!(obs.site, Site::FactorGuard(_) | Site::KeepChain(_)) {
                assert_eq!(obs.columns, chain::COLUMNS);
                assert_eq!(obs.inputs[1], 2);
                assert_eq!(obs.inputs[3], 2);
                log.lock().unwrap().push(obs.score);
            }
        });
        model.exploration.keep_chain.shared = 5;
        let offered = build(&model);
        model.extraction_mut().guard.extra = 35;
        assert!(Arc::ptr_eq(&offered, &build(&model)));
        model.exploration.factor_guard.arms = 5;
        let tied = build(&model);
        assert!(!Arc::ptr_eq(&offered, &tied));
        let classes = |sat: &super::super::Saturated| sat.frozen.problem().egraph().num_classes();
        assert!(classes(&offered) > classes(&tied));
        assert_eq!(*seen.lock().unwrap(), [0, 10, 10, 10]);

        // Speculating a reduction inside a late mask remains forbidden.
        let mask = Kernel::sum_over(5, |i| x.add(i)).lt(&Kernel::constant(30.));
        let unsafe_chain = a.select(shared.neg(), mask.select(shared.abs(), 0.));
        let mut graph = EGraph::new();
        let root = insert(unsafe_chain.term(), &mut graph, Vocabulary::Runtime).unwrap();
        model.exploration.keep_chain.fixed = u32::MAX;
        assert!(
            factor_demand(
                &mut graph,
                root,
                ExplorationOrder {
                    policy: &model.exploration,
                    evaluator: model.evaluator()
                }
            )
            .is_none()
        );
        assert_eq!(
            seen.lock().unwrap().len(),
            4,
            "unsafe alternative was priced"
        );
    }

    #[test]
    fn same_frozen_problem_changes_guard_with_lattice_shape() {
        check_shape(0);
        check_shape(3);
    }

    fn check_shape(depth: usize) {
        let x = Kernel::x();
        let y = Kernel::y();
        let shared = x.mul(&y).sin();
        let a = x.lt(&Kernel::constant(2.));
        let b = y.sin().cos().sin().cos().lt(&Kernel::constant(0.5));
        let field = a.select(shared.neg(), b.select(shared.abs(), 0.));
        let field = (0..depth).fold(field, |f, _| f.sin());
        let term = field.term();
        let job = Job {
            input: crate::search::runtime::Prepared::new(term),
            leaves: &BTreeMap::new(),
            alternatives: &[],
        };
        let obtained =
            saturated_for(&job, &mut runtime_optimizer(LatticeShape::new([1, 64]))).unwrap();
        let problem = obtained.saturated.frozen.problem();
        let choose = |w| {
            let dag = extract_dag_over(
                problem,
                &Pricing {
                    costs: &CostModel::latency_prior(),
                    shape: LatticeShape::new([w, 64]),
                },
            );
            let (a, r) = dag.to_arena(problem.egraph());
            guard(&a, r, depth)
        };
        assert_eq!(choose(1), OpKind::Lt);
        assert_eq!(choose(1920), OpKind::BitOr);
    }
}
