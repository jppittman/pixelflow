//! Experiment 16 — Multi-Objective Supported Pareto Family via Self-Hosted
//! Tropical Lagrangian `μ`-Sweeps (Min-Sum + Min-Max-Plus Critical Path).
//!
//! Keeps **execution resource prices (`μ`)** strictly separate from
//! **optimization budget (`B`)**:
//! - Each e-node carries two resource prices: execution-speed cost `T(n)` (from
//!   the learned [`CircuitMatrixCircuitEval`] or analytical prior) and code-size
//!   / expansion footprint `S(n)`.
//! - Broadcasting 8 Lagrangian multipliers `μ_0..μ_7` across the SIMD lanes of
//!   [`SelfHostedTropicalSlackEngine`] solves `w_μ(n) = T(n) + μ · S(n)` across
//!   both:
//!   1. **Min-Sum** (`UMin` + `UAddSat`, throughput / total work vs. code size),
//!   2. **Min-Max-Plus** (`UMin` + `~UMin(~a,~b)` + `UAddSat`, critical-path
//!      latency vs. code size — never overflows `u32::MAX` even on deep shared
//!      DAGs with `> 2^32` tree paths such as `pbr_3sphere_3light`).
//! - Deduplicated candidates are compiled once to native machine code and
//!   filtered to the **true measured nondominated Pareto frontier** over
//!   `(ns/px, code_bytes)` and `(ns/px, code_bytes, spill_count)`.

use std::collections::HashSet;
use std::time::Instant;

use crate::ir::OpKind;

use crate::pipeline::bitsliced_extract::BitSlicedEGraph;
use crate::pipeline::circuit_eval::{CircuitEvaluator, CircuitMatrixCircuitEval};
use crate::pipeline::factor_pgo::{EMBED_DIM, NodeTag};
use crate::pipeline::finite_compiler_passes::{
    SelfHostedTropicalSlackEngine, extract_argmin_sigma, extract_argmin_sigma_critical_path,
};
use crate::pipeline::global_refinement::CompactGraphView;

/// Tropical semiring used by a Lagrangian `μ`-sweep pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TropicalSemiring {
    /// Additive tree-work DP (`w(n) +_sat Σ fwd[ch]`), amortized by `1/use_count`.
    MinSum,
    /// Critical-path latency DP (`w(n) +_sat max_{ch} fwd[ch]`), immune to
    /// exponential tree-path blowup on deeply shared DAGs.
    MinMaxPlus,
}

/// Default 8-lane Lagrangian code-size multipliers `μ` broadcast across one
/// self-hosted tropical JIT call: from pure speed (`μ = 0`) to strong size
/// preference (`μ = 50`).
pub const DEFAULT_PARETO_MUS: [f32; 8] = [0.0, 0.02, 0.1, 0.3, 1.0, 3.0, 10.0, 50.0];

/// One unique, provably acyclic extraction discovered by the `μ`-sweep.
#[derive(Clone, Debug)]
pub struct ParetoCandidate {
    /// Canonical selection `sigma[0..C]`.
    pub sigma: Vec<usize>,
    /// Which semiring first produced this unique active DAG.
    pub semiring: TropicalSemiring,
    /// Lagrangian multiplier `μ` that produced this candidate.
    pub mu_size: f32,
    /// Number of active e-classes reachable from root in this extraction.
    pub active_nodes: usize,
}

/// Complete candidate family produced by one Min-Sum + one Min-Max-Plus
/// self-hosted `μ`-sweep (zero recompilation).
#[derive(Clone, Debug)]
pub struct ParetoSweepResult {
    pub candidates: Vec<ParetoCandidate>,
    pub min_sum_valid_lanes: usize,
    pub min_max_valid_lanes: usize,
    pub min_sum_iters: usize,
    pub min_max_iters: usize,
    pub cycles_detected: usize,
    pub reprice_us: f64,
    pub jit_us: f64,
}

/// Measured hardware metrics for one compiled implementation in the AOT family.
#[derive(Clone, Debug)]
pub struct MeasuredImpl {
    pub label: String,
    pub semiring: Option<TropicalSemiring>,
    pub mu_size: Option<f32>,
    pub median_ns: f64,
    pub iqr_ns: f64,
    pub code_bytes: usize,
    pub spill_count: u64,
    pub frame_bytes: u64,
    pub hoisted_values: u64,
    pub active_nodes: usize,
    pub max_rel_err: f32,
}

/// Analytical static code-size / instruction-expansion proxy `S(n)` for an e-node.
///
/// Reflects emitted native instruction footprint: leaves/constants emit 0–1
/// instructions, simple SIMD ALU ops emit 1 instruction, divisions/sqrts/selects
/// emit 2–3, and transcendental expansions (`sin`/`cos`/`exp`/`atan2`/etc.) emit
/// multi-instruction polynomial sequences (6–12 instructions).
#[must_use]
pub fn node_code_size_proxy(tag: NodeTag) -> f32 {
    match tag {
        NodeTag::Var(_) | NodeTag::Param(_) => 0.2,
        NodeTag::Const(_) | NodeTag::Int(_) | NodeTag::Mask(_) | NodeTag::Uniform(_) => 0.5,
        NodeTag::Op(op) => match op {
            OpKind::Add
            | OpKind::Sub
            | OpKind::Mul
            | OpKind::Neg
            | OpKind::Abs
            | OpKind::Min
            | OpKind::Max
            | OpKind::MulAdd
            | OpKind::NegMulAdd
            | OpKind::Floor
            | OpKind::Ceil
            | OpKind::Round
            | OpKind::BitAnd
            | OpKind::BitOr
            | OpKind::BitXor
            | OpKind::Lt
            | OpKind::Le
            | OpKind::Gt
            | OpKind::Ge
            | OpKind::Eq
            | OpKind::Ne => 1.0,
            OpKind::Div | OpKind::Sqrt | OpKind::Recip | OpKind::Rsqrt => 2.5,
            OpKind::Sin
            | OpKind::Cos
            | OpKind::Tan
            | OpKind::Exp
            | OpKind::Exp2
            | OpKind::Ln
            | OpKind::Log2
            | OpKind::Pow
            | OpKind::Asin
            | OpKind::Acos
            | OpKind::Atan
            | OpKind::Atan2 => 8.0,
            _ => 2.0,
        },
        NodeTag::Kernel(_) => 10.0,
    }
}

#[inline]
fn quantize_positive(raw: f32, median: f32, scale: f32) -> u32 {
    let m = median.max(1e-4);
    let eps = 0.5 * m;
    let smooth = if !raw.is_finite() {
        m
    } else if raw >= eps {
        raw
    } else {
        let exponent = ((raw - eps) / eps).max(-20.0);
        eps * exponent.exp()
    };
    (smooth * (scale / m)).round().clamp(1.0, 100_000.0) as u32
}

/// Canonical reachable signature of `sigma` (sorted `(cid, chosen)` pairs for
/// all reachable classes) + cycle check.
fn reachable_signature(view: &CompactGraphView, sigma: &[usize]) -> (Vec<(usize, usize)>, bool) {
    let c_len = view.num_classes();
    let mut color = vec![0u8; c_len];
    let mut stack = vec![(view.root_cid, false)];
    let mut active = Vec::new();
    let mut has_cycle = false;

    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            color[u] = 2;
            continue;
        }
        match color[u] {
            1 => {
                has_cycle = true;
                continue;
            }
            2 => continue,
            _ => {}
        }
        color[u] = 1;
        stack.push((u, true));
        let chosen = sigma[u];
        active.push((u, chosen));
        let (_, ref kids) = view.class_nodes[u][chosen];
        for &ch in kids {
            if color[ch] == 1 {
                has_cycle = true;
            } else if color[ch] == 0 {
                stack.push((ch, false));
            }
        }
    }
    active.sort_unstable_by_key(|&(cid, _)| cid);
    (active, has_cycle)
}

/// Borrowed target graph + incumbent for [`generate_neural_pareto_family`].
pub struct ParetoProblem<'a> {
    pub view: &'a CompactGraphView,
    pub bs: &'a BitSlicedEGraph,
    pub incumbent_sigma: &'a [usize],
}

/// Generate a multi-objective supported Pareto candidate family on a frozen
/// e-graph using **one 8-lane Min-Sum** and **one 8-lane Min-Max-Plus
/// critical-path** self-hosted tropical pass (zero recompilation).
///
/// Speed prices `T(n)` come from the learned neural evaluator's contextual
/// repricing (`s_base + g_cons · Δh`), while size prices `S(n)` come from
/// [`node_code_size_proxy`]. Both are combined via `T(n) + μ · S(n)` across
/// `mus`.
#[must_use]
pub fn generate_neural_pareto_family(
    problem: ParetoProblem<'_>,
    ce: &CircuitMatrixCircuitEval<'_>,
    engine: &mut SelfHostedTropicalSlackEngine,
    mus: &[f32],
) -> ParetoSweepResult {
    let ParetoProblem {
        view,
        bs,
        incumbent_sigma,
    } = problem;
    let num_lanes = mus.len();
    assert!(num_lanes > 0 && num_lanes <= engine.capacity().cost_lanes);
    let c_len = view.num_classes();
    let n_len = bs.num_nodes();

    engine.load_egraph(bs);

    let reprice_t0 = Instant::now();
    let init_circuit = view.circuit_for_sigma(incumbent_sigma);
    let state = ce.init(&init_circuit);
    let grad_cons = ce.gradient_raw_sum_consumer_only(&state);
    let h_all = view.all_class_fwd_embeddings(ce, &state, incumbent_sigma);

    // Active DAG use-count per class for Min-Sum sharing amortization.
    let mut use_count = vec![1usize; c_len];
    for &id in &state.active {
        let mut cnt = 0usize;
        for &p in &state.parents[id.0] {
            for &ch in &state.circuit.nodes[p.0].children {
                if ch == id {
                    cnt += 1;
                }
            }
        }
        use_count[id.0] = cnt.max(1);
    }

    let zero_hb = [0.0f32; EMBED_DIM];
    let mut child_buf: Vec<[f32; EMBED_DIM]> = Vec::with_capacity(4);
    let mut speed_price = vec![1.0f32; n_len];
    let mut size_price = vec![1.0f32; n_len];
    let mut node_is_active = vec![false; n_len];
    let mut active_speeds: Vec<f32> = Vec::with_capacity(state.active.len());

    for cid in 0..c_len {
        let is_active = state.active_slot[cid] != usize::MAX;
        let hb = if is_active {
            &state.h_bwd[cid]
        } else {
            &zero_hb
        };
        let g_c = &grad_cons.d_h_fwd[cid];
        let h_cur = &h_all[cid];
        let inc_nidx = incumbent_sigma[cid];
        let base_n = bs.class_nodes[cid].start;

        for (nidx, (tag, kids)) in view.class_nodes[cid].iter().enumerate() {
            let n = base_n + nidx;
            node_is_active[n] = is_active;
            size_price[n] = node_code_size_proxy(*tag);

            if nidx == inc_nidx {
                let sb = ce.eval_node_local_cost(h_cur, hb);
                speed_price[n] = sb;
                if is_active {
                    active_speeds.push(sb);
                }
            } else {
                child_buf.clear();
                for &ch in kids {
                    child_buf.push(h_all[ch]);
                }
                let h_alt = ce.eval_node_fwd_embedding(*tag, &child_buf);
                let sb = ce.eval_node_local_cost(&h_alt, hb);
                let delta = if is_active {
                    let mut d_acc = 0.0f32;
                    for d in 0..EMBED_DIM {
                        d_acc += g_c[d] * (h_alt[d] - h_cur[d]);
                    }
                    d_acc
                } else {
                    0.0
                };
                speed_price[n] = sb + delta;
            }
        }
    }

    active_speeds.sort_by(|a, b| a.total_cmp(b));
    let median_speed = if active_speeds.is_empty() {
        1.0
    } else {
        active_speeds[active_speeds.len() / 2].max(1e-4)
    };

    // Build 8-lane Min-Sum (sharing-amortized) and 8-lane Min-Max-Plus cost tables.
    let mut sum_lanes: Vec<Vec<u32>> = vec![vec![1u32; n_len]; num_lanes];
    let mut cp_lanes: Vec<Vec<u32>> = vec![vec![1u32; n_len]; num_lanes];

    for (l, &mu) in mus.iter().enumerate() {
        for n in 0..n_len {
            let s_norm = size_price[n] * median_speed;
            let raw_cp = speed_price[n] + mu * s_norm;
            cp_lanes[l][n] = quantize_positive(raw_cp, median_speed, 256.0);

            let mut raw_sum = raw_cp;
            if node_is_active[n] {
                raw_sum /= use_count[bs.node_class[n]] as f32;
            }
            sum_lanes[l][n] = quantize_positive(raw_sum, median_speed, 128.0);
        }
    }
    let reprice_us = reprice_t0.elapsed().as_secs_f64() * 1e6;

    // Run ONE 8-lane Min-Sum JIT solve + ONE 8-lane Min-Max-Plus critical-path JIT solve!
    let jit_t0 = Instant::now();
    let sum_slices: Vec<&[u32]> = sum_lanes.iter().map(Vec::as_slice).collect();
    let sum_res = engine.solve_fwd_multi_lane(&sum_slices);

    let cp_slices: Vec<&[u32]> = cp_lanes.iter().map(Vec::as_slice).collect();
    let cp_res = engine.solve_fwd_critical_path_multi_lane(&cp_slices);
    let jit_us = jit_t0.elapsed().as_secs_f64() * 1e6;

    let mut seen: HashSet<Vec<(usize, usize)>> = HashSet::new();
    let mut candidates = Vec::new();
    let mut min_sum_valid_lanes = 0usize;
    let mut min_max_valid_lanes = 0usize;
    let mut cycles_detected = 0usize;

    for l in 0..num_lanes {
        if let Some(sigma) =
            extract_argmin_sigma(bs, &sum_res.fwd_costs[l], &sum_lanes[l], incumbent_sigma)
        {
            min_sum_valid_lanes += 1;
            let (sig, has_cycle) = reachable_signature(view, &sigma);
            if has_cycle {
                cycles_detected += 1;
            } else if seen.insert(sig.clone()) {
                candidates.push(ParetoCandidate {
                    sigma,
                    semiring: TropicalSemiring::MinSum,
                    mu_size: mus[l],
                    active_nodes: sig.len(),
                });
            }
        }
    }

    for l in 0..num_lanes {
        if let Some(sigma) = extract_argmin_sigma_critical_path(
            bs,
            &cp_res.fwd_costs[l],
            &cp_lanes[l],
            incumbent_sigma,
        ) {
            min_max_valid_lanes += 1;
            let (sig, has_cycle) = reachable_signature(view, &sigma);
            if has_cycle {
                cycles_detected += 1;
            } else if seen.insert(sig.clone()) {
                candidates.push(ParetoCandidate {
                    sigma,
                    semiring: TropicalSemiring::MinMaxPlus,
                    mu_size: mus[l],
                    active_nodes: sig.len(),
                });
            }
        }
    }

    ParetoSweepResult {
        candidates,
        min_sum_valid_lanes,
        min_max_valid_lanes,
        min_sum_iters: sum_res.fwd_iters,
        min_max_iters: cp_res.fwd_iters,
        cycles_detected,
        reprice_us,
        jit_us,
    }
}

/// Exact nondominated indices on 2D `(median_ns, code_bytes)` (smaller is better).
///
/// Implementation `j` dominates `i` iff `ns[j] <= ns[i] && bytes[j] <= bytes[i]`
/// with at least one strict inequality (ties in both are deduplicated by keeping
/// the first occurrence).
#[must_use]
pub fn nondominated_2d_speed_size(impls: &[MeasuredImpl]) -> Vec<usize> {
    let mut out = Vec::new();
    for i in 0..impls.len() {
        let a = &impls[i];
        let mut dominated = false;
        for (j, b) in impls.iter().enumerate() {
            if i == j {
                continue;
            }
            let le_both = b.median_ns <= a.median_ns && b.code_bytes <= a.code_bytes;
            let strict = b.median_ns < a.median_ns || b.code_bytes < a.code_bytes;
            let exact_tie_earlier =
                b.median_ns == a.median_ns && b.code_bytes == a.code_bytes && j < i;
            if (le_both && strict) || exact_tie_earlier {
                dominated = true;
                break;
            }
        }
        if !dominated {
            out.push(i);
        }
    }
    out.sort_by(|&a, &b| impls[a].median_ns.total_cmp(&impls[b].median_ns));
    out
}

/// Exact nondominated indices on 3D `(median_ns, code_bytes, spill_count)`
/// (smaller is better on all three objectives).
#[must_use]
pub fn nondominated_3d_speed_size_spills(impls: &[MeasuredImpl]) -> Vec<usize> {
    let mut out = Vec::new();
    for i in 0..impls.len() {
        let a = &impls[i];
        let mut dominated = false;
        for (j, b) in impls.iter().enumerate() {
            if i == j {
                continue;
            }
            let le_all = b.median_ns <= a.median_ns
                && b.code_bytes <= a.code_bytes
                && b.spill_count <= a.spill_count;
            let strict = b.median_ns < a.median_ns
                || b.code_bytes < a.code_bytes
                || b.spill_count < a.spill_count;
            let exact_tie_earlier = b.median_ns == a.median_ns
                && b.code_bytes == a.code_bytes
                && b.spill_count == a.spill_count
                && j < i;
            if (le_all && strict) || exact_tie_earlier {
                dominated = true;
                break;
            }
        }
        if !dominated {
            out.push(i);
        }
    }
    out.sort_by(|&a, &b| impls[a].median_ns.total_cmp(&impls[b].median_ns));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExprArena, LatticeShape};
    use crate::search::egraph::native::{Optimizer, Vocabulary, insert_with_witness};

    use crate::pipeline::factor_pgo::{CircuitMatrixEvaluator, KernelSummaryCache, OpVocab};
    use crate::pipeline::finite_compiler_passes::SlackCapacity;

    #[test]
    fn gate1_pareto_nondominated_filter_exact() {
        let mk = |label: &str, ns: f64, bytes: usize, spills: u64| MeasuredImpl {
            label: label.to_string(),
            semiring: None,
            mu_size: None,
            median_ns: ns,
            iqr_ns: 0.0,
            code_bytes: bytes,
            spill_count: spills,
            frame_bytes: 0,
            hoisted_values: 0,
            active_nodes: 10,
            max_rel_err: 0.0,
        };
        let impls = vec![
            mk("fast_big", 1.0, 500, 4),
            mk("mid", 1.5, 300, 2),
            mk("dominated", 2.0, 400, 3), // dominated by mid in 2D and 3D
            mk("slow_tiny", 2.5, 150, 1),
            mk("zero_spill", 2.2, 320, 0), // dominated by mid in 2D, nondominated in 3D!
        ];
        let p2 = nondominated_2d_speed_size(&impls);
        assert_eq!(p2, vec![0, 1, 3]);
        let p3 = nondominated_3d_speed_size_spills(&impls);
        assert_eq!(p3, vec![0, 1, 4, 3]);
    }

    #[test]
    fn gate2_mu_sweep_extracts_acyclic_family_with_zero_recompile() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let s = a.push_unary(OpKind::Sin, x);
        let t = a.push_binary(OpKind::Mul, s, y);
        let c = a.push_const(2.0);
        let root = a.push_binary(OpKind::Add, t, c);

        let shape = LatticeShape::new([64, 64]);
        let mut opt = Optimizer::production().for_lattice(shape);
        let mut eg = opt.egraph();
        let w = insert_with_witness(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, w.root);
        let g = eg.into_graph();

        let view = CompactGraphView::from_egraph(&g, w.root, a.uniforms().to_vec());
        let bs = view.to_bitsliced_topology();
        let comp = view.deterministic_acyclic_completion();
        let (inc, _) = view.witness_from_inserted(&w, &g, &comp);

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 42);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let cap = SlackCapacity::for_egraphs(&[&bs], DEFAULT_PARETO_MUS.len());
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);
        let addrs_before = engine.resident_entry_addrs();

        let res = generate_neural_pareto_family(
            ParetoProblem {
                view: &view,
                bs: &bs,
                incumbent_sigma: &inc,
            },
            &ce,
            &mut engine,
            &DEFAULT_PARETO_MUS,
        );
        assert_eq!(res.cycles_detected, 0);
        assert_eq!(res.min_sum_valid_lanes, DEFAULT_PARETO_MUS.len());
        assert_eq!(res.min_max_valid_lanes, DEFAULT_PARETO_MUS.len());
        assert!(!res.candidates.is_empty());
        assert_eq!(addrs_before, engine.resident_entry_addrs());
    }

    #[test]
    fn gate3_deep_shared_dag_solved_by_critical_path_mu_sweep() {
        let mut a = ExprArena::new();
        let mut cur = a.push_var(0);
        for _ in 0..36 {
            cur = a.push_binary(OpKind::Add, cur, cur);
        }
        let shape = LatticeShape::new([64, 64]);
        let opt = Optimizer::production().for_lattice(shape);
        let mut eg = opt.egraph();
        let w = insert_with_witness(a.term(cur), &mut eg, Vocabulary::Runtime).unwrap();
        let g = eg.into_graph();

        let view = CompactGraphView::from_egraph(&g, w.root, a.uniforms().to_vec());
        let bs = view.to_bitsliced_topology();
        let comp = view.deterministic_acyclic_completion();
        let (inc, _) = view.witness_from_inserted(&w, &g, &comp);

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 17);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let cap = SlackCapacity::for_egraphs(&[&bs], DEFAULT_PARETO_MUS.len());
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);
        let res = generate_neural_pareto_family(
            ParetoProblem {
                view: &view,
                bs: &bs,
                incumbent_sigma: &inc,
            },
            &ce,
            &mut engine,
            &DEFAULT_PARETO_MUS,
        );
        // Min-Sum saturates u32::MAX on 2^36 tree paths, while Min-Max-Plus succeeds on ALL 8 lanes!
        assert_eq!(res.min_sum_valid_lanes, 0);
        assert_eq!(res.min_max_valid_lanes, DEFAULT_PARETO_MUS.len());
        assert_eq!(res.cycles_detected, 0);
        assert!(!res.candidates.is_empty());
    }
}
