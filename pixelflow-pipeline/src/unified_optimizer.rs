//! Unified Circuit-Edit Optimizer: **Saturation and Extraction share ONE
//! pure e-graph-free [`CircuitEvaluator`]!**
//!
//! Zero `RewriteAction` matching. Zero `CostModel::latency_prior()` DP.
//! Persistent incremental `(Circuit, CircuitEvalState)` starting directly from
//! the programmer's original factorization:
//!
//! ```text
//! Programmer's factorization -> Current Circuit -> Incremental Evaluator -> Gradient
//!                                                                              │
//! E-graph ─┬─ Existing alternatives ──┐                                        ▼
//!          └─ Prospective rewrites  ──┴─► Generic CircuitEdits ──► Rank edits (screen_edit)
//!                                                                              │
//!                                                                              ▼
//!                                                         Exact incremental delta()
//!                                                          ├─► Expand search space (commit to EGraph)
//!                                                          └─► Adopt better circuit (apply to State)
//! ```

use std::collections::{HashMap, HashSet};

use crate::global_refinement::ProductionBaseline;
use pixelflow_ir::{ExprArena, ExprId, LatticeShape, OpKind};
use pixelflow_search::egraph::{
    EClassId, EGraph, ENode, PredictedRewrite, RewriteTarget, Saturation, Vocabulary, insert,
};

use crate::circuit_eval::{
    Circuit, CircuitEdit, CircuitEvaluator, CircuitMatrixCircuitEval, CircuitNodeId, EditNode,
    EditNodeRef,
};
use crate::factor_pgo::NodeTag;

fn enode_to_tag(node: &ENode) -> NodeTag {
    match node {
        ENode::Var(v) => NodeTag::Var(*v),
        ENode::Param(p) => NodeTag::Param(*p),
        ENode::Uniform(decl) => NodeTag::Uniform(*decl),
        ENode::Const(pixelflow_ir::Lit::Real(v)) => NodeTag::Const(*v),
        ENode::Const(pixelflow_ir::Lit::Int(v)) => NodeTag::Int(*v),
        ENode::Const(pixelflow_ir::Lit::Mask(b)) => NodeTag::Mask(*b),
        ENode::Op { op, .. } => NodeTag::Op(*op),
        ENode::Ref { key } => NodeTag::Kernel(*key),
        _ => NodeTag::Op(OpKind::Var),
    }
}

/// Statistics from one unified saturation + extraction run.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnifiedOptStats {
    pub rounds: usize,
    pub prospective_edits_screened: usize,
    pub extraction_edits_screened: usize,
    pub exact_deltas_evaluated: usize,
    pub rewrites_committed: usize,
    pub circuit_adoptions: usize,
    pub final_egraph_classes: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
}

/// Configuration for [`run_unified_circuit_optimizer`].
#[derive(Clone, Copy, Debug)]
pub struct UnifiedOptConfig {
    /// Maximum unified rounds.
    pub max_rounds: usize,
    /// Maximum total rewrite applications committed to the e-graph.
    pub max_rewrite_commits: usize,
    /// Top-`k` shortlisted prospective rewrites verified per round with exact `delta`.
    pub verify_prospective_k: usize,
    /// Maximum prospective rewrites committed to the e-graph per round.
    pub commit_per_round: usize,
    /// Top-`k` shortlisted extraction alternatives verified per round with exact `delta`.
    pub verify_extraction_k: usize,
}

impl Default for UnifiedOptConfig {
    fn default() -> Self {
        Self {
            max_rounds: 8,
            max_rewrite_commits: 200,
            verify_prospective_k: 24,
            commit_per_round: 24,
            verify_extraction_k: 16,
        }
    }
}

/// Resolve an `EClassId` from the e-graph into a [`EditNodeRef`] inside
/// `circuit`, recursively materializing a concrete acyclic realization of any
/// currently-unmapped e-class into `new_nodes` (so every edit specifies a
/// concrete implementation and its dependencies — never an opaque e-class!).
#[allow(clippy::too_many_arguments)]
fn materialize_class_ref(
    egraph: &EGraph,
    class: EClassId,
    class_to_circuit: &HashMap<EClassId, CircuitNodeId>,
    new_nodes: &mut Vec<EditNode>,
    local_memo: &mut HashMap<EClassId, EditNodeRef>,
    visiting: &mut HashSet<EClassId>,
) -> Option<EditNodeRef> {
    let canon = egraph.find(class);
    if let Some(&cid) = class_to_circuit.get(&canon) {
        return Some(EditNodeRef::Existing(cid));
    }
    if let Some(&r) = local_memo.get(&canon) {
        return Some(r);
    }
    if !visiting.insert(canon) {
        return None;
    }
    // Pick the first acyclic e-node in this unmapped e-class.
    for node in egraph.nodes(canon) {
        let mut kids = Vec::new();
        let mut ok = true;
        for ch in node.children() {
            if let Some(r) = materialize_class_ref(
                egraph,
                ch,
                class_to_circuit,
                new_nodes,
                local_memo,
                visiting,
            ) {
                kids.push(r);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let idx = new_nodes.len();
            new_nodes.push(EditNode {
                tag: enode_to_tag(node),
                children: kids,
            });
            let r = EditNodeRef::New(idx);
            local_memo.insert(canon, r);
            visiting.remove(&canon);
            return Some(r);
        }
    }
    visiting.remove(&canon);
    None
}

/// Lower a generic [`PredictedRewrite`] (from `EGraph::predict_rewrite` — zero
/// `RewriteAction` knowledge!) into a pure e-graph-free [`CircuitEdit`].
fn edit_from_predicted(
    egraph: &EGraph,
    target_circuit_id: CircuitNodeId,
    pred: &PredictedRewrite,
    class_to_circuit: &HashMap<EClassId, CircuitNodeId>,
) -> Option<CircuitEdit> {
    let root_id = pred.root?;
    let mut new_nodes = Vec::with_capacity(pred.minted.len());
    let mut local_memo = HashMap::new();
    let mut visiting = HashSet::new();

    // Map each synthetic minted id `base_classes + i` -> `EditNodeRef::New(idx)`.
    let mut synth_refs: Vec<EditNodeRef> = Vec::with_capacity(pred.minted.len());
    for mnode in &pred.minted {
        let mut kids = Vec::new();
        for ch in mnode.children() {
            let r = if ch.index() >= pred.base_classes {
                let s_idx = ch.index() - pred.base_classes;
                *synth_refs.get(s_idx)?
            } else {
                materialize_class_ref(
                    egraph,
                    ch,
                    class_to_circuit,
                    &mut new_nodes,
                    &mut local_memo,
                    &mut visiting,
                )?
            };
            kids.push(r);
        }
        let idx = new_nodes.len();
        new_nodes.push(EditNode {
            tag: enode_to_tag(mnode),
            children: kids,
        });
        synth_refs.push(EditNodeRef::New(idx));
    }

    let replacement = if root_id.index() >= pred.base_classes {
        *synth_refs.get(root_id.index() - pred.base_classes)?
    } else {
        materialize_class_ref(
            egraph,
            root_id,
            class_to_circuit,
            &mut new_nodes,
            &mut local_memo,
            &mut visiting,
        )?
    };

    Some(CircuitEdit {
        target: target_circuit_id,
        new_nodes,
        replacement,
    })
}

/// Lower an existing alternative `ENode` inside an e-class into a pure
/// [`CircuitEdit`] specifying its concrete implementation and dependencies.
fn edit_from_existing_enode(
    egraph: &EGraph,
    target_circuit_id: CircuitNodeId,
    alt_node: &ENode,
    class_to_circuit: &HashMap<EClassId, CircuitNodeId>,
) -> Option<CircuitEdit> {
    let mut new_nodes = Vec::new();
    let mut local_memo = HashMap::new();
    let mut visiting = HashSet::new();
    let mut kids = Vec::new();
    for ch in alt_node.children() {
        let r = materialize_class_ref(
            egraph,
            ch,
            class_to_circuit,
            &mut new_nodes,
            &mut local_memo,
            &mut visiting,
        )?;
        kids.push(r);
    }
    let idx = new_nodes.len();
    new_nodes.push(EditNode {
        tag: enode_to_tag(alt_node),
        children: kids,
    });
    Some(CircuitEdit {
        target: target_circuit_id,
        new_nodes,
        replacement: EditNodeRef::New(idx),
    })
}

/// Build the initial `(Circuit, class_to_circuit, circuit_to_class)` directly
#[allow(clippy::type_complexity)]
/// from the **programmer's original `(arena, root)`** inserted into `eg` —
/// zero `LatencyPrior` DP!
fn bootstrap_circuit_from_arena(
    arena: &ExprArena,
    root: ExprId,
    eg: &mut Saturation,
) -> Option<(
    Circuit,
    EClassId,
    HashMap<EClassId, CircuitNodeId>,
    Vec<Option<EClassId>>,
)> {
    let root_class = insert(arena.term(root), eg, Vocabulary::Runtime).ok()?;
    let circuit = Circuit::from_arena(arena, root);

    // Map each `CircuitNodeId` to its canonical `EClassId` by re-inserting in post-order
    // (hash-consing hits the exact already-inserted e-classes!).
    let mut c2e: Vec<Option<EClassId>> = vec![None; circuit.nodes.len()];
    let mut e2c: HashMap<EClassId, CircuitNodeId> = HashMap::new();
    let egraph = eg.graph();

    // Walk `circuit` in post-order matching each node against the e-graph's existing classes.
    // Since `insert` just inserted the exact arena, we can map via a small post-order walk
    // over `egraph` starting from `root_class` aligned with `circuit`!
    #[allow(clippy::too_many_arguments)]
    fn align(
        egraph: &EGraph,
        circuit: &Circuit,
        cid: CircuitNodeId,
        eclass: EClassId,
        c2e: &mut [Option<EClassId>],
        e2c: &mut HashMap<EClassId, CircuitNodeId>,
    ) {
        let canon = egraph.find(eclass);
        c2e[cid.0] = Some(canon);
        e2c.entry(canon).or_insert(cid);
        let cnode = &circuit.nodes[cid.0];
        if let Some(enode) = egraph.nodes(canon).next() {
            let ekids: Vec<EClassId> = enode.children().into_iter().collect();
            if ekids.len() == cnode.children.len() {
                for (&c_ch, &e_ch) in cnode.children.iter().zip(ekids.iter()) {
                    if c2e[c_ch.0].is_none() {
                        align(egraph, circuit, c_ch, e_ch, c2e, e2c);
                    }
                }
            }
        }
    }
    align(
        egraph,
        &circuit,
        circuit.root,
        root_class,
        &mut c2e,
        &mut e2c,
    );
    Some((circuit, root_class, e2c, c2e))
}

/// Run the **Unified Circuit-Edit Optimizer** (starting from the programmer's
/// original factorization, with ZERO `LatencyPrior` DP and ZERO `RewriteAction`
/// knowledge in the evaluator!).
///
/// Decouples:
/// - **Expand search space:** commits top-verified prospective rewrites into `Saturation`
///   while preserving the incumbent `Circuit` and cached `CircuitEvalState`.
/// - **Adopt better circuit:** applies the best verified improving `CircuitEdit`
///   to the incumbent `Circuit` and `CircuitEvalState` incrementally!
#[must_use]
pub fn run_unified_circuit_optimizer(
    arena: &ExprArena,
    root: ExprId,
    shape: LatticeShape,
    evaluator: &CircuitMatrixCircuitEval<'_>,
    cfg: UnifiedOptConfig,
) -> Option<(ExprArena, ExprId, UnifiedOptStats)> {
    let opt = ProductionBaseline::optimizer(shape);
    let mut eg = opt.egraph();
    let (circuit, _root_class, mut e2c, mut c2e) =
        bootstrap_circuit_from_arena(arena, root, &mut eg)?;

    let mut state = evaluator.init(&circuit);
    let mut stats = UnifiedOptStats {
        initial_cost: evaluator.cost(&state),
        ..UnifiedOptStats::default()
    };

    let mut applied_targets = HashSet::new();

    for _round in 0..cfg.max_rounds {
        stats.rounds += 1;

        // Reconcile `e2c` keys after any unions from the previous round (without
        // touching or rebuilding `state`!).
        {
            let egraph = eg.graph();
            let mut updated_e2c = HashMap::with_capacity(e2c.len());
            for &id in &state.active {
                if let Some(ec) = c2e.get(id.0).and_then(|&x| x) {
                    let canon = egraph.find(ec);
                    updated_e2c.insert(canon, id);
                }
            }
            e2c = updated_e2c;
        }

        // ONE backward pass on the incumbent concrete `Circuit`!
        let grad = evaluator.gradient(&state);

        // --------------------------------------------------------------------
        // Source A: Prospective rewrites -> generic `CircuitEdit`s!
        // --------------------------------------------------------------------
        if stats.rewrites_committed < cfg.max_rewrite_commits {
            let matches = eg.find_rewrite_matches();
            let mut scored_rewrites: Vec<(f32, RewriteTarget, CircuitEdit)> = Vec::new();
            let egraph = eg.graph();

            for target in matches {
                let canon = egraph.find(target.class_id);
                let Some(&target_cid) = e2c.get(&canon) else {
                    continue;
                };
                if state.active_slot[target_cid.0] == usize::MAX {
                    continue;
                }
                let dedup_key = (target.rule_idx, target.tag);
                if applied_targets.contains(&dedup_key) {
                    continue;
                }
                let Some(pred) = eg.preview_predicted_rewrite(&target) else {
                    continue;
                };
                let Some(edit) = edit_from_predicted(egraph, target_cid, &pred, &e2c) else {
                    continue;
                };
                let s = evaluator.screen_edit(&state, &grad, &edit);
                stats.prospective_edits_screened += 1;
                // Prioritize expected improvement per minted node!
                let minted = pred.minted.len().max(1) as f32;
                let priority = s / minted;
                scored_rewrites.push((priority, target, edit));
            }

            scored_rewrites.sort_by(|a, b| a.0.total_cmp(&b.0));

            // Exact incremental `delta` verification on top-`verify_prospective_k`!
            let mut verified_rewrites: Vec<(f64, RewriteTarget)> = Vec::new();
            for &(_, target, ref edit) in scored_rewrites.iter().take(cfg.verify_prospective_k) {
                stats.exact_deltas_evaluated += 1;
                if let Some(d) = evaluator.delta(&state, edit) {
                    verified_rewrites.push((d, target));
                }
            }
            verified_rewrites.sort_by(|a, b| a.0.total_cmp(&b.0));

            // Decision 1: Expand search space (commit top verified rewrites to `EGraph`,
            // keeping incumbent `Circuit` & `state` untouched!).
            let mut committed_this_round = 0usize;
            for (_d, target) in verified_rewrites.into_iter().take(cfg.commit_per_round) {
                if stats.rewrites_committed >= cfg.max_rewrite_commits {
                    break;
                }
                let dedup_key = (target.rule_idx, target.tag);
                applied_targets.insert(dedup_key);
                if eg.apply_single_rule(target.rule_idx, target.class_id, target.tag) {
                    stats.rewrites_committed += 1;
                    committed_this_round += 1;
                }
            }
            let _ = committed_this_round;
        }

        // --------------------------------------------------------------------
        // Source B: Existing e-graph alternatives -> generic `CircuitEdit`s!
        // --------------------------------------------------------------------
        let mut scored_ext: Vec<(f32, EClassId, CircuitEdit)> = Vec::new();
        {
            let egraph = eg.graph();
            for &cid in &state.active {
                let Some(ec) = c2e.get(cid.0).and_then(|&x| x) else {
                    continue;
                };
                let canon = egraph.find(ec);
                let cur_tag = state.circuit.nodes[cid.0].tag;
                for alt_node in egraph.nodes(canon) {
                    // Skip trivial self-identity with identical tag and children count if single-node.
                    if enode_to_tag(alt_node) == cur_tag
                        && alt_node.children().len() == state.circuit.nodes[cid.0].children.len()
                        && egraph.nodes(canon).count() <= 1
                    {
                        continue;
                    }
                    let Some(edit) = edit_from_existing_enode(egraph, cid, alt_node, &e2c) else {
                        continue;
                    };
                    let s = evaluator.screen_edit(&state, &grad, &edit);
                    stats.extraction_edits_screened += 1;
                    scored_ext.push((s, canon, edit));
                }
            }
        }
        scored_ext.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Decision 2: Exact incremental `delta` on top-`verify_extraction_k` and
        // adopt the best strictly-improving `CircuitEdit` into `state`!
        let mut best_delta = -1e-6f64;
        let mut best_adopt: Option<(EClassId, CircuitEdit)> = None;
        for (_, canon, edit) in scored_ext.into_iter().take(cfg.verify_extraction_k) {
            stats.exact_deltas_evaluated += 1;
            if let Some(d) = evaluator.delta(&state, &edit)
                && d < best_delta
            {
                best_delta = d;
                best_adopt = Some((canon, edit));
            }
        }

        if let Some((canon, edit)) = best_adopt {
            if let Some(new_cid) = evaluator.apply(&mut state, &edit) {
                if c2e.len() <= new_cid.0 {
                    c2e.resize(new_cid.0 + 1, None);
                }
                c2e[new_cid.0] = Some(canon);
                e2c.insert(canon, new_cid);
                stats.circuit_adoptions += 1;
            }
        } else if stats.rewrites_committed >= cfg.max_rewrite_commits {
            break;
        }
    }

    stats.final_egraph_classes = eg.graph().num_classes();
    stats.final_cost = evaluator.cost(&state);
    let (out_arena, out_root) = state.circuit.to_arena();
    Some((out_arena, out_root, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factor_pgo::{CircuitMatrixEvaluator, KernelSummaryCache, OpVocab};

    #[test]
    fn unified_circuit_optimizer_runs_end_to_end_with_zero_dp_and_zero_rule_knowledge() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c1 = a.push_const(0.5);
        let c2 = a.push_const(0.25);
        let s = a.push_binary(OpKind::Add, x, y);
        let t1 = a.push_binary(OpKind::Mul, s, c1);
        let t2 = a.push_binary(OpKind::Mul, s, c2);
        let sum = a.push_binary(OpKind::Add, t1, t2);
        let xx = a.push_binary(OpKind::Mul, x, x);
        let root = a.push_binary(OpKind::Add, sum, xx);

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 2026);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let (out_a, _out_r, stats) = run_unified_circuit_optimizer(
            &a,
            root,
            LatticeShape::new([64, 64]),
            &ce,
            UnifiedOptConfig::default(),
        )
        .expect("unified optimizer succeeded");

        assert!(!out_a.is_empty());
        assert!(stats.prospective_edits_screened > 0);
        assert!(stats.rewrites_committed > 0);
        assert!(stats.final_cost <= stats.initial_cost + 1e-6);
    }
}
