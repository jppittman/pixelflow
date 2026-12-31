//! Experiment 15 — Neural-Priced Self-Hosted Tropical Global Refinement.
//!
//! Closes the loop between Experiment 13 (contextual neural circuit evaluation
//! and incremental verification) and Experiment 14 (self-hosted PR #1622
//! tropical `Cost` = `UMin` + `UAddSat` solver):
//!
//! 1. **Evaluate incumbent context once**: the learned [`CircuitMatrixCircuitEval`]
//!    computes forward embeddings `h_f` for every e-node, backward consumer
//!    context `h_b` for active classes, and the exact downstream consumer
//!    gradient `g_cons = ∂(S - s_c) / ∂h_f[c]` (subtracting node `c`'s own
//!    readout derivative so pairing with exact local `softplus` never
//!    double-counts).
//! 2. **Generate an 8-lane tropical `Cost` matrix**: all `L <= 8` parallel SIMD
//!    lanes of [`SelfHostedTropicalSlackEngine`] run a structured trust-region /
//!    proximal / sharing-amortization portfolio simultaneously:
//!    ```text
//!    raw(n) = s_base(n) + α_l · g_cons[c] · (h_n^f - h_{σ_t(c)}^f)
//!    w_l(n) = quantize_positive(raw_amort(n) + λ_l · median_base · 1[n ≠ σ_t(c)]) >= 1
//!    ```
//!    Strict positivity (`w_l(n) >= 1`) makes the tropical fixed point `fwd[c]`
//!    a strict topological Lyapunov potential, so every extracted argmin DAG is
//!    **provably acyclic** without cycle-repair heuristics, and newly reachable
//!    multi-level subgraphs are optimized coherently bottom-up in one pass.
//! 3. **Solve in PixelFlow itself**: one `solve_fwd_multi_lane` call executes
//!    tropical `UMin` + `UAddSat` DP across all 8 trust-region radii in parallel
//!    with zero JIT recompilation.
//! 4. **Verify against exact shared-DAG neural cost**: deduplicate the up-to-8
//!    extracted candidate DAGs, score each sparse diff with zero-rebuild
//!    incremental [`CircuitMatrixCircuitEval::eval_compound_overlay`], commit
//!    the best verified improvement, and repeat.

use std::collections::HashSet;
use std::time::Instant;

use crate::ir::{ExprArena, ExprId};

use crate::pipeline::bitsliced_extract::BitSlicedEGraph;
use crate::pipeline::circuit_eval::{
    CircuitEvalState, CircuitEvaluator, CircuitMatrixCircuitEval, CircuitNodeId,
    CompoundRefreshMetrics, OverlayScratch, RefreshMode, SparseNodeOverride,
};
use crate::pipeline::factor_pgo::EMBED_DIM;
use crate::pipeline::finite_compiler_passes::{
    SelfHostedTropicalSlackEngine, extract_argmin_sigma,
};
use crate::pipeline::global_refinement::{CompactGraphView, GlobalRefinementError, StopReason};

// ============================================================================
// Trust-Region Portfolio & Configuration
// ============================================================================

/// Parameterization of one parallel lane in the self-hosted tropical inner solver.
#[derive(Clone, Copy, Debug)]
pub struct TropicalLaneSpec {
    /// Human-readable lane name for telemetry tables.
    pub label: &'static str,
    /// Weight `α` on the downstream consumer gradient `g_cons · (h_alt - h_cur)`.
    pub alpha: f32,
    /// Proximal switching penalty `λ_rel` (multiplied by median active local cost)
    /// added to any alternative `n != σ_t(c)` to define a trust-region radius.
    pub lambda_rel: f32,
    /// When `true`, divide active class `c`'s node price by its incumbent DAG
    /// consumer count `use_count[c]` so tree-cost DP does not over-penalize
    /// heavily shared subexpressions.
    pub amortize_sharing: bool,
}

/// Default 8-lane trust-region portfolio solved in **one** 8-lane PR #1622
/// tropical (`UMin` + `UAddSat`) pass:
///
/// - Lanes 0–2: unamortized tree baselines (`local_dp`, `grad_free`, `prox_0.20`).
/// - Lanes 3–7: sharing-amortized (`1 / use_count`) proximal trust-region sweep
///   (`λ_rel ∈ {0.00, 0.05, 0.15, 0.50, 1.50}`) bridging tree DP to shared-DAG cost.
pub const DEFAULT_TRUST_REGION_LANES: [TropicalLaneSpec; 8] = [
    TropicalLaneSpec {
        label: "local_dp",
        alpha: 0.0,
        lambda_rel: 0.0,
        amortize_sharing: false,
    },
    TropicalLaneSpec {
        label: "grad_free",
        alpha: 1.0,
        lambda_rel: 0.0,
        amortize_sharing: false,
    },
    TropicalLaneSpec {
        label: "prox_0.20",
        alpha: 1.0,
        lambda_rel: 0.20,
        amortize_sharing: false,
    },
    TropicalLaneSpec {
        label: "share_free",
        alpha: 1.0,
        lambda_rel: 0.0,
        amortize_sharing: true,
    },
    TropicalLaneSpec {
        label: "share_0.05",
        alpha: 1.0,
        lambda_rel: 0.05,
        amortize_sharing: true,
    },
    TropicalLaneSpec {
        label: "share_0.15",
        alpha: 1.0,
        lambda_rel: 0.15,
        amortize_sharing: true,
    },
    TropicalLaneSpec {
        label: "share_0.50",
        alpha: 1.0,
        lambda_rel: 0.50,
        amortize_sharing: true,
    },
    TropicalLaneSpec {
        label: "share_1.50",
        alpha: 1.0,
        lambda_rel: 1.50,
        amortize_sharing: true,
    },
];

/// Configuration for [`run_tropical_global_refinement`].
#[derive(Clone, Debug)]
pub struct TropicalRefinementConfig {
    /// Maximum outer neural-reprice + tropical-solve rounds (default: 3).
    pub max_passes: usize,
    /// Parallel trust-region lane specifications (1..=engine.capacity().cost_lanes).
    pub lanes: Vec<TropicalLaneSpec>,
    /// Quantized integer weight corresponding to the median active node cost
    /// (default: `512.0`, preserving high resolution while keeping tree sums well
    /// below `u32::MAX` saturation).
    pub cost_scale: f32,
    /// Strict minimum raw summed-cost improvement required to commit a pass.
    pub accept_tol: f64,
    /// Verification mode (`Incremental` zero-rebuild overlay vs `Full` control).
    pub refresh_mode: RefreshMode,
    /// When `true`, runs full forward+backward slack on pass 0 (lane 1 / lane 0)
    /// to record the fraction of e-nodes with zero tropical slack under the
    /// neural prices.
    pub compute_slack_census: bool,
}

impl Default for TropicalRefinementConfig {
    fn default() -> Self {
        Self {
            max_passes: 3,
            lanes: DEFAULT_TRUST_REGION_LANES.to_vec(),
            cost_scale: 512.0,
            accept_tol: 1e-6,
            refresh_mode: RefreshMode::Incremental,
            compute_slack_census: false,
        }
    }
}

/// Per-pass diagnostic record for neural-priced tropical global refinement.
#[derive(Clone, Copy, Debug)]
pub struct TropicalPassRecord {
    pub pass_idx: usize,
    pub cost_before: f64,
    pub cost_after: f64,
    pub accepted: bool,
    pub winning_lane: Option<usize>,
    pub winning_label: &'static str,
    /// Whether the unconstrained `grad_free` lane (lane 1, if present) worsened
    /// exact DAG cost while another trust-region or amortized lane rescued it.
    pub unconstrained_overshot: bool,
    pub valid_lanes: usize,
    pub distinct_candidates: usize,
    pub simultaneous_changes: usize,
    pub fwd_iters: usize,
    /// Always `0` by construction (strictly positive weights forbid cycles);
    /// explicitly checked and reported for honesty.
    pub cycles_detected: usize,
    pub entrants: usize,
    pub departures: usize,
    pub dirty_union: usize,
    pub active_count: usize,
    pub reprice_us: f64,
    pub tropical_jit_us: f64,
    pub verify_us: f64,
    pub pass_us: f64,
}

/// Output of [`run_tropical_global_refinement`].
#[derive(Clone, Debug)]
pub struct TropicalRefinementResult {
    pub sigma: Vec<usize>,
    pub state: CircuitEvalState,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub passes: Vec<TropicalPassRecord>,
    pub stop_reason: StopReason,
    /// Histogram of how many passes each lane won.
    pub lane_win_counts: Vec<usize>,
    /// Optional pass-0 zero-slack e-node fraction under the unconstrained neural
    /// price lane (`compute_slack_census = true`).
    pub pass0_zero_slack_frac: Option<f64>,
    pub materializations: usize,
    pub total_us: f64,
}

impl TropicalRefinementResult {
    /// Materialize the winning program ONCE at the outer output boundary.
    pub fn try_materialize_once(&mut self) -> Result<(ExprArena, ExprId), GlobalRefinementError> {
        let out = self.state.circuit.try_to_arena()?;
        self.materializations += 1;
        Ok(out)
    }

    /// Convenience wrapper over [`Self::try_materialize_once`].
    pub fn materialize_once(&mut self) -> (ExprArena, ExprId) {
        self.try_materialize_once()
            .expect("TropicalRefinementResult::materialize_once encountered unsupported node")
    }
}

// ============================================================================
// Smooth Strictly-Positive Quantization (`raw -> u32 in [1, 100_000]`)
// ============================================================================

/// Smooth $C^1$ strictly positive mapping preserving linearity above
/// `eps = 0.5 * median_base` and exponential strict monotonicity below `eps`,
/// quantized so `median_base -> cost_scale` and clamped to `[1, 100_000]`.
///
/// Guarantees:
/// 1. Every e-node receives weight `>= 1` -> tropical `fwd[c]` is a strict
///    topological potential -> **provably acyclic** argmin extractions.
/// 2. Strongly improving negative gradient deltas (`raw < 0`) remain strictly
///    ordered instead of collapsing to a tie at `1`.
/// 3. Upper bound `100_000` reserves `u32::MAX` exclusively for impossible/cyclic
///    paths.
#[inline]
fn quantize_positive_cost(raw: f32, median_base: f32, cost_scale: f32) -> u32 {
    let m = median_base.max(1e-4);
    let eps = 0.5 * m;
    let smooth = if !raw.is_finite() {
        m
    } else if raw >= eps {
        raw
    } else {
        let exponent = ((raw - eps) / eps).max(-20.0);
        eps * exponent.exp()
    };
    let scaled = (smooth * (cost_scale / m)).round();
    scaled.clamp(1.0, 100_000.0) as u32
}

#[inline]
fn dot_embed(a: &[f32; EMBED_DIM], b: &[f32; EMBED_DIM]) -> f32 {
    let mut acc = 0.0f32;
    for d in 0..EMBED_DIM {
        acc += a[d] * b[d];
    }
    acc
}

/// Collect every class `cid` reachable from `root_cid` under `cand_sigma` where
/// `cand_sigma[cid] != incumbent_sigma[cid]`, sorted by `cid` for canonical
/// deduplication across lanes. Also returns whether any cycle was encountered
/// (always `false` for strictly positive tropical argmin extractions).
fn reachable_sparse_diff(
    view: &CompactGraphView,
    incumbent_sigma: &[usize],
    cand_sigma: &[usize],
) -> (Vec<(usize, usize)>, bool) {
    let c_len = view.num_classes();
    let mut color = vec![0u8; c_len];
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(64);
    let mut changes = Vec::new();
    let mut has_cycle = false;

    stack.push((view.root_cid, false));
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
        let chosen = cand_sigma[u];
        if chosen != incumbent_sigma[u] {
            changes.push((u, chosen));
        }
        let (_, ref kids) = view.class_nodes[u][chosen];
        for &ch in kids {
            if color[ch] == 1 {
                has_cycle = true;
            } else if color[ch] == 0 {
                stack.push((ch, false));
            }
        }
    }

    changes.sort_unstable_by_key(|&(cid, _)| cid);
    (changes, has_cycle)
}

/// Reusable workspace for zero-rebuild incremental overlay evaluation and commit.
struct OverlayWorkspace {
    override_kids: Vec<CircuitNodeId>,
    overlay: OverlayScratch,
}

impl OverlayWorkspace {
    fn with_capacity(c_len: usize) -> Self {
        Self {
            override_kids: Vec::with_capacity(128),
            overlay: OverlayScratch::with_capacity(c_len),
        }
    }

    /// Evaluate a sparse set of `(cid, alt_idx)` overrides into `self.overlay`.
    fn eval_changes(
        &mut self,
        view: &CompactGraphView,
        state: &CircuitEvalState,
        changes: &[(usize, usize)],
        ce: &CircuitMatrixCircuitEval<'_>,
    ) -> (f64, CompoundRefreshMetrics) {
        self.override_kids.clear();
        let mut ranges: Vec<(
            CircuitNodeId,
            crate::pipeline::factor_pgo::NodeTag,
            usize,
            usize,
        )> = Vec::with_capacity(changes.len());
        for &(cid, alt_idx) in changes {
            let (tag, ref kids) = view.class_nodes[cid][alt_idx];
            let start = self.override_kids.len();
            self.override_kids
                .extend(kids.iter().map(|&k| CircuitNodeId(k)));
            let end = self.override_kids.len();
            ranges.push((CircuitNodeId(cid), tag, start, end));
        }
        let overrides: Vec<SparseNodeOverride<'_>> = ranges
            .iter()
            .map(|&(id, tag, start, end)| SparseNodeOverride {
                id,
                tag,
                children: &self.override_kids[start..end],
            })
            .collect();
        ce.eval_compound_overlay(state, &overrides, &mut self.overlay)
    }

    /// Commit a winning sparse change set directly into `(sigma, state)` from
    /// `self.overlay` without rebuilding untouched circuit nodes.
    fn commit_changes(
        &mut self,
        view: &CompactGraphView,
        sigma: &mut [usize],
        state: &mut CircuitEvalState,
        changes: &[(usize, usize)],
    ) {
        self.override_kids.clear();
        let mut ranges: Vec<(
            CircuitNodeId,
            crate::pipeline::factor_pgo::NodeTag,
            usize,
            usize,
        )> = Vec::with_capacity(changes.len());
        for &(cid, alt_idx) in changes {
            sigma[cid] = alt_idx;
            let (tag, ref kids) = view.class_nodes[cid][alt_idx];
            let start = self.override_kids.len();
            self.override_kids
                .extend(kids.iter().map(|&k| CircuitNodeId(k)));
            let end = self.override_kids.len();
            ranges.push((CircuitNodeId(cid), tag, start, end));
        }
        let overrides: Vec<SparseNodeOverride<'_>> = ranges
            .iter()
            .map(|&(id, tag, start, end)| SparseNodeOverride {
                id,
                tag,
                children: &self.override_kids[start..end],
            })
            .collect();
        CircuitMatrixCircuitEval::commit_overlay_from_scratch(state, &overrides, &self.overlay);
    }
}

/// Borrowed target graph + starting selection for [`run_tropical_global_refinement`].
pub struct TropicalProblem<'a> {
    pub view: &'a CompactGraphView,
    pub bs: &'a BitSlicedEGraph,
    pub initial_sigma: Vec<usize>,
}

// ============================================================================
// Main Schedule: Neural-Priced Self-Hosted Tropical Global Refinement
// ============================================================================

/// Execute up to `cfg.max_passes` rounds of **Neural-Priced Self-Hosted Tropical
/// Global Refinement** on a frozen e-graph:
///
/// 1. Context evaluation & neural repricing across `cfg.lanes` trust-region radii.
/// 2. Self-hosted PR #1622 tropical (`UMin` + `UAddSat`) multi-lane solve via
///    `engine` (zero recompilation; automatic scale backoff if a deep shared
///    DAG's tree sum saturates `u32::MAX`).
/// 3. Deduplicated exact shared-DAG verification via zero-rebuild incremental
///    `eval_compound_overlay`, committing the best verified improvement.
#[must_use]
pub fn run_tropical_global_refinement(
    problem: TropicalProblem<'_>,
    ce: &CircuitMatrixCircuitEval<'_>,
    engine: &mut SelfHostedTropicalSlackEngine,
    cfg: &TropicalRefinementConfig,
) -> TropicalRefinementResult {
    let run_t0 = Instant::now();
    let TropicalProblem {
        view,
        bs,
        initial_sigma: mut sigma,
    } = problem;
    let num_lanes = cfg.lanes.len();
    assert!(
        num_lanes > 0 && num_lanes <= engine.capacity().cost_lanes,
        "requested {num_lanes} tropical lanes, engine capacity is {}",
        engine.capacity().cost_lanes
    );
    let c_len = view.num_classes();
    let n_len = bs.num_nodes();
    debug_assert_eq!(c_len, bs.num_classes());

    // Load topology once per frozen e-graph (zero JIT recompilation).
    engine.load_egraph(bs);

    let init_circuit = view.circuit_for_sigma(&sigma);
    let mut state = ce.init(&init_circuit);
    let initial_cost = CircuitMatrixCircuitEval::raw_sum_cost(&state);

    let mut ws = OverlayWorkspace::with_capacity(c_len);
    let mut child_buf: Vec<[f32; EMBED_DIM]> = Vec::with_capacity(4);
    let mut lane_win_counts = vec![0usize; num_lanes];
    let mut passes = Vec::with_capacity(cfg.max_passes);
    let mut stop_reason = StopReason::MaxPasses;
    let mut pass0_zero_slack_frac = None;
    let mut active_cost_scale = cfg.cost_scale.max(1.0);

    // Reusable per-pass buffers (zero per-pass allocations across rounds).
    let mut s_base = vec![0.0f32; n_len];
    let mut delta_cons = vec![0.0f32; n_len];
    let mut node_is_active = vec![false; n_len];
    let mut node_is_incumbent = vec![false; n_len];
    let mut use_count = vec![1usize; c_len];
    let mut lane_costs: Vec<Vec<u32>> = vec![vec![1u32; n_len]; num_lanes];

    for pass_idx in 0..cfg.max_passes {
        let pass_t0 = Instant::now();
        let cost_before = CircuitMatrixCircuitEval::raw_sum_cost(&state);

        // ── 1. Prepare neural context & base per-node prices ─────────────────
        let reprice_t0 = Instant::now();
        let grad_cons = ce.gradient_raw_sum_consumer_only(&state);
        let h_all = view.all_class_fwd_embeddings(ce, &state, &sigma);

        // Compute active DAG consumer multiplicity per class for sharing amortization.
        use_count.fill(1);
        for &id in &state.active {
            let mut count = 0usize;
            for &p in &state.parents[id.0] {
                for &ch in &state.circuit.nodes[p.0].children {
                    if ch == id {
                        count += 1;
                    }
                }
            }
            use_count[id.0] = count.max(1);
        }

        // Compute exact local readout `s_base[n]` and consumer sensitivity `delta_cons[n]`.
        let zero_hb = [0.0f32; EMBED_DIM];
        let mut active_inc_costs: Vec<f32> = Vec::with_capacity(state.active.len());

        for cid in 0..c_len {
            let is_active = state.active_slot[cid] != usize::MAX;
            let hb = if is_active {
                &state.h_bwd[cid]
            } else {
                &zero_hb
            };
            let g_c = &grad_cons.d_h_fwd[cid];
            let h_cur = &h_all[cid];
            let inc_nidx = sigma[cid];
            let base_n = bs.class_nodes[cid].start;

            for (nidx, (tag, kids)) in view.class_nodes[cid].iter().enumerate() {
                let n = base_n + nidx;
                let is_inc = nidx == inc_nidx;
                node_is_active[n] = is_active;
                node_is_incumbent[n] = is_inc;

                if is_inc {
                    let sb = ce.eval_node_local_cost(h_cur, hb);
                    s_base[n] = sb;
                    delta_cons[n] = 0.0;
                    if is_active {
                        active_inc_costs.push(sb);
                    }
                } else {
                    child_buf.clear();
                    for &ch in kids {
                        child_buf.push(h_all[ch]);
                    }
                    let h_alt = ce.eval_node_fwd_embedding(*tag, &child_buf);
                    s_base[n] = ce.eval_node_local_cost(&h_alt, hb);
                    if is_active {
                        let mut diff = [0.0f32; EMBED_DIM];
                        for d in 0..EMBED_DIM {
                            diff[d] = h_alt[d] - h_cur[d];
                        }
                        delta_cons[n] = dot_embed(g_c, &diff);
                    } else {
                        delta_cons[n] = 0.0;
                    }
                }
            }
        }

        active_inc_costs.sort_by(|a, b| a.total_cmp(b));
        let median_base = if active_inc_costs.is_empty() {
            1.0
        } else {
            active_inc_costs[active_inc_costs.len() / 2].max(1e-4)
        };

        let fill_lanes = |scale: f32, out_lanes: &mut [Vec<u32>]| {
            for (l, spec) in cfg.lanes.iter().enumerate() {
                let dst = &mut out_lanes[l];
                let prox_add = spec.lambda_rel * median_base;
                for n in 0..n_len {
                    let mut raw = s_base[n] + spec.alpha * delta_cons[n];
                    if spec.amortize_sharing && node_is_active[n] {
                        let cid = bs.node_class[n];
                        raw /= use_count[cid] as f32;
                    }
                    if !node_is_incumbent[n] {
                        raw += prox_add;
                    }
                    dst[n] = quantize_positive_cost(raw, median_base, scale);
                }
            }
        };

        fill_lanes(active_cost_scale, &mut lane_costs);
        let reprice_us = reprice_t0.elapsed().as_secs_f64() * 1e6;

        // ── 2. Self-hosted PR #1622 tropical (UMin + UAddSat) multi-lane solve ──
        // If a deeply shared DAG's tree unrolling saturates `u32::MAX` across all
        // lanes at `active_cost_scale`, automatically back off `active_cost_scale`
        // (÷16, down to `1.0`) so saturation never silently stalls a shader.
        let jit_t0 = Instant::now();
        let (fwd_costs, fwd_iters) = loop {
            let lane_slices: Vec<&[u32]> = lane_costs.iter().map(Vec::as_slice).collect();
            let (fwds, iters, slack_frac) = if pass_idx == 0 && cfg.compute_slack_census {
                let slack = engine.solve_slack_multi_lane(&lane_slices);
                let probe_lane = usize::from(num_lanes > 1);
                let zero_cnt = slack.lanes[probe_lane]
                    .node_slack
                    .iter()
                    .filter(|&&s| s == 0)
                    .count();
                let frac = zero_cnt as f64 / n_len.max(1) as f64;
                let f = slack.lanes.into_iter().map(|l| l.fwd_cost).collect();
                (f, slack.fwd_iters, Some(frac))
            } else {
                let fwd = engine.solve_fwd_multi_lane(&lane_slices);
                (fwd.fwd_costs, fwd.fwd_iters, None)
            };
            let any_finite = fwds.iter().any(|f| f[bs.root_cid] < u32::MAX);
            if any_finite || active_cost_scale <= 1.0 {
                if let Some(frac) = slack_frac {
                    pass0_zero_slack_frac = Some(frac);
                }
                break (fwds, iters);
            }
            active_cost_scale = (active_cost_scale / 16.0).max(1.0);
            fill_lanes(active_cost_scale, &mut lane_costs);
        };
        let tropical_jit_us = jit_t0.elapsed().as_secs_f64() * 1e6;

        // ── 3. Extract acyclic argmin per lane & deduplicate sparse diffs ────
        let verify_t0 = Instant::now();
        let mut valid_lanes = 0usize;
        let mut cycles_detected = 0usize;
        let mut seen_diffs: HashSet<Vec<(usize, usize)>> = HashSet::with_capacity(num_lanes);
        let mut candidates: Vec<(usize, Vec<(usize, usize)>)> = Vec::with_capacity(num_lanes);
        // Track whether unconstrained `grad_free` (lane 1 if alpha>0, lambda=0, !amort) proposed a move.
        let grad_free_lane = cfg
            .lanes
            .iter()
            .position(|s| s.alpha > 0.0 && s.lambda_rel == 0.0 && !s.amortize_sharing);
        let mut grad_free_cand_idx: Option<usize> = None;

        for l in 0..num_lanes {
            let Some(cand_sigma) = extract_argmin_sigma(bs, &fwd_costs[l], &lane_costs[l], &sigma)
            else {
                continue;
            };
            valid_lanes += 1;
            let (changes, has_cycle) = reachable_sparse_diff(view, &sigma, &cand_sigma);
            if has_cycle {
                cycles_detected += 1;
                continue;
            }
            if changes.is_empty() {
                continue;
            }
            if seen_diffs.insert(changes.clone()) {
                let cidx = candidates.len();
                if grad_free_lane == Some(l) {
                    grad_free_cand_idx = Some(cidx);
                }
                candidates.push((l, changes));
            } else if grad_free_lane == Some(l) {
                // Already inserted by an earlier lane (e.g. lane 0).
                if let Some(pos) = candidates.iter().position(|(_, c)| *c == changes) {
                    grad_free_cand_idx = Some(pos);
                }
            }
        }

        let distinct_candidates = candidates.len();
        if candidates.is_empty() {
            let verify_us = verify_t0.elapsed().as_secs_f64() * 1e6;
            passes.push(TropicalPassRecord {
                pass_idx,
                cost_before,
                cost_after: cost_before,
                accepted: false,
                winning_lane: None,
                winning_label: "-",
                unconstrained_overshot: false,
                valid_lanes,
                distinct_candidates: 0,
                simultaneous_changes: 0,
                fwd_iters,
                cycles_detected,
                entrants: 0,
                departures: 0,
                dirty_union: 0,
                active_count: state.active.len(),
                reprice_us,
                tropical_jit_us,
                verify_us,
                pass_us: pass_t0.elapsed().as_secs_f64() * 1e6,
            });
            stop_reason = StopReason::NoChange;
            break;
        }

        // ── 4. Exact shared-DAG verification against unchanged incumbent ─────
        let mut best_idx: Option<usize> = None;
        let mut best_cost = cost_before - cfg.accept_tol;
        let mut best_metrics = CompoundRefreshMetrics::default();
        let mut best_full_state: Option<CircuitEvalState> = None;
        let mut last_overlay_idx: Option<usize> = None;
        let mut grad_free_cost: Option<f64> = None;

        for (cidx, (_lane, changes)) in candidates.iter().enumerate() {
            let (cand_cost, metrics, full_st) = match cfg.refresh_mode {
                RefreshMode::Incremental => {
                    let (cost, m) = ws.eval_changes(view, &state, changes, ce);
                    last_overlay_idx = Some(cidx);
                    (cost, m, None)
                }
                RefreshMode::Full => {
                    let mut prop_sigma = sigma.clone();
                    for &(cid, alt_idx) in changes {
                        prop_sigma[cid] = alt_idx;
                    }
                    let new_circuit = view.circuit_for_sigma(&prop_sigma);
                    let next_state = ce.init(&new_circuit);
                    let active_count = next_state.active.len();
                    let entrants = next_state
                        .active
                        .iter()
                        .filter(|id| state.active_slot[id.0] == usize::MAX)
                        .count();
                    let departures = state
                        .active
                        .iter()
                        .filter(|id| next_state.active_slot[id.0] == usize::MAX)
                        .count();
                    let m = CompoundRefreshMetrics {
                        active_count,
                        entrants,
                        departures,
                        fwd_dirty_count: active_count,
                        bwd_dirty_count: active_count,
                        total_dirty_union: active_count,
                    };
                    let cost = CircuitMatrixCircuitEval::raw_sum_cost(&next_state);
                    (cost, m, Some(next_state))
                }
            };

            if grad_free_cand_idx == Some(cidx) {
                grad_free_cost = Some(cand_cost);
            }

            if cand_cost < best_cost {
                best_cost = cand_cost;
                best_idx = Some(cidx);
                best_metrics = metrics;
                best_full_state = full_st;
            }
        }

        let unconstrained_overshot =
            grad_free_cost.is_some_and(|c| c >= cost_before - cfg.accept_tol);

        if let Some(win_cidx) = best_idx {
            let (win_lane, ref win_changes) = candidates[win_cidx];
            match cfg.refresh_mode {
                RefreshMode::Incremental => {
                    if last_overlay_idx != Some(win_cidx) {
                        let _ = ws.eval_changes(view, &state, win_changes, ce);
                    }
                    ws.commit_changes(view, &mut sigma, &mut state, win_changes);
                }
                RefreshMode::Full => {
                    for &(cid, alt_idx) in win_changes {
                        sigma[cid] = alt_idx;
                    }
                    state = best_full_state.expect("full refresh state populated");
                }
            }
            lane_win_counts[win_lane] += 1;
            let verify_us = verify_t0.elapsed().as_secs_f64() * 1e6;
            passes.push(TropicalPassRecord {
                pass_idx,
                cost_before,
                cost_after: CircuitMatrixCircuitEval::raw_sum_cost(&state),
                accepted: true,
                winning_lane: Some(win_lane),
                winning_label: cfg.lanes[win_lane].label,
                unconstrained_overshot,
                valid_lanes,
                distinct_candidates,
                simultaneous_changes: win_changes.len(),
                fwd_iters,
                cycles_detected,
                entrants: best_metrics.entrants,
                departures: best_metrics.departures,
                dirty_union: best_metrics.total_dirty_union,
                active_count: best_metrics.active_count,
                reprice_us,
                tropical_jit_us,
                verify_us,
                pass_us: pass_t0.elapsed().as_secs_f64() * 1e6,
            });
        } else {
            let verify_us = verify_t0.elapsed().as_secs_f64() * 1e6;
            passes.push(TropicalPassRecord {
                pass_idx,
                cost_before,
                cost_after: cost_before,
                accepted: false,
                winning_lane: None,
                winning_label: "-",
                unconstrained_overshot,
                valid_lanes,
                distinct_candidates,
                simultaneous_changes: 0,
                fwd_iters,
                cycles_detected,
                entrants: 0,
                departures: 0,
                dirty_union: 0,
                active_count: state.active.len(),
                reprice_us,
                tropical_jit_us,
                verify_us,
                pass_us: pass_t0.elapsed().as_secs_f64() * 1e6,
            });
            stop_reason = StopReason::RejectedBatch;
            break;
        }
    }

    let final_cost = CircuitMatrixCircuitEval::raw_sum_cost(&state);
    TropicalRefinementResult {
        sigma,
        state,
        initial_cost,
        final_cost,
        passes,
        stop_reason,
        lane_win_counts,
        pass0_zero_slack_frac,
        materializations: 0,
        total_us: run_t0.elapsed().as_secs_f64() * 1e6,
    }
}

// ============================================================================
// Unit Gates
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExprArena, LatticeShape, OpKind};
    use crate::search::egraph::native::{
        EClassId, ENode, Optimizer, Vocabulary, insert_with_witness,
    };

    use crate::pipeline::circuit_eval::CircuitMatrixCircuitEval;
    use crate::pipeline::factor_pgo::{
        CircuitMatrixEvaluator, KernelSummaryCache, NodeTag, OpVocab,
    };
    use crate::pipeline::finite_compiler_passes::SlackCapacity;
    use crate::pipeline::global_refinement::{GlobalRefinementConfig, run_global_refinement};

    fn make_synthetic_view(
        root_cid: usize,
        class_nodes: Vec<Vec<(NodeTag, Vec<usize>)>>,
    ) -> CompactGraphView {
        let c_len = class_nodes.len();
        let mut dummy = crate::search::egraph::native::EGraph::new();
        let orig_class: Vec<EClassId> = (0..c_len)
            .map(|i| dummy.add(ENode::Const(crate::ir::Lit::Int(i as i32))))
            .collect();
        let class_remap: Vec<usize> = (0..c_len).collect();
        let class_tags = vec![Vec::new(); c_len];
        let class_enodes: Vec<Vec<ENode>> = vec![Vec::new(); c_len];
        CompactGraphView {
            orig_class,
            class_remap,
            root_cid,
            class_nodes,
            class_tags,
            class_enodes,
            uniforms: Vec::new(),
        }
    }

    #[test]
    fn gate1_strictly_positive_weights_guarantee_acyclic_extraction_on_cyclic_egraph() {
        // Heavily cyclic saturated e-graph: `(x + y) * (x + y) + 0.0` with algebraic identities.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let s = a.push_binary(OpKind::Add, x, y);
        let sq = a.push_binary(OpKind::Mul, s, s);
        let z = a.push_lit(crate::ir::Lit::Real(0.0));
        let root = a.push_binary(OpKind::Add, sq, z);

        let shape = LatticeShape::new([64, 64]);
        let mut opt = Optimizer::production().for_lattice(shape);
        let mut eg = opt.egraph();
        let witness = insert_with_witness(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, witness.root);
        let g = eg.into_graph();

        let view = CompactGraphView::from_egraph(&g, witness.root, a.uniforms().to_vec());
        let bs = view.to_bitsliced_topology();
        let comp = view.deterministic_acyclic_completion();
        let (init_sigma, _) = view.witness_from_inserted(&witness, &g, &comp);

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 42);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let cap = SlackCapacity::for_egraphs(&[&bs], 8);
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);
        let cfg = TropicalRefinementConfig {
            max_passes: 3,
            compute_slack_census: true,
            ..TropicalRefinementConfig::default()
        };

        let mut res = run_tropical_global_refinement(
            TropicalProblem {
                view: &view,
                bs: &bs,
                initial_sigma: init_sigma,
            },
            &ce,
            &mut engine,
            &cfg,
        );
        for p in &res.passes {
            assert_eq!(
                p.cycles_detected, 0,
                "pass {} produced a cycle despite strictly positive tropical weights",
                p.pass_idx
            );
            assert!(
                p.cost_after <= p.cost_before + 1e-6,
                "pass {} increased cost: {} -> {}",
                p.pass_idx,
                p.cost_before,
                p.cost_after
            );
        }
        assert!(res.pass0_zero_slack_frac.is_some());
        let (_arena, _rid) = res
            .try_materialize_once()
            .expect("extracted DAG must materialize cleanly without cycles");
    }

    #[test]
    fn gate2_multi_level_subgraph_coordination_beats_per_class_greedy() {
        // Synthetic 2-level coordination test:
        //   c0 (leaf Var 0)
        //   c1 (leaf Var 1)
        //   c2 (root):
        //      alt 0 (incumbent): Add(c0, c1)             [cost ~ 2 leaves + 1 add]
        //      alt 1:             Mul(c3, c0)             [enters inactive c3!]
        //   c3 (inactive under incumbent):
        //      alt 0 (completion): Exp(Sin(Cos(c1))) -> modeled via deep chain c4 -> c5 -> c6 -> c1 (EXPENSIVE!)
        //      alt 1:              Neg(c1)                (CHEAP!)
        //
        // Under a positive-cost evaluator where every node adds ~positive cost:
        // - Exp 13 per-class global only scores c2's alt 1 with c3 fixed to its
        //   expensive witness/completion (c4->c5->c6->c1), so c2 switching alone looks worse.
        // - Tropical global prices c3's alt 1 (cheap Neg(c1)) bottom-up AND switches
        //   BOTH c2 -> alt 1 and c3 -> alt 1 simultaneously in pass 0!
        let vocab = OpVocab::build();
        let mut eval = CircuitMatrixEvaluator::new(&vocab, 7);
        // Make every node have a clean positive base cost (`b_r2 = 2.0`, small weights)
        // and make `Exp` expensive while `Neg` and `Mul` are cheap so the true DAG
        // cost of `Mul(Neg(c1), c0)` is strictly cheaper than BOTH `Add(c0, c1)`
        // (via a slightly higher Add bias) AND `Mul(Exp(Exp(Exp(c1))), c0)`!
        for r in &mut eval.w_a {
            r.fill(0.0);
        }
        for r in &mut eval.w_bc {
            r.fill(0.0);
        }
        for r in &mut eval.w_prod {
            r.fill(0.0);
        }
        for r in &mut eval.w_at {
            r.fill(0.0);
        }
        for r in &mut eval.w_bct {
            r.fill(0.0);
        }
        eval.w_lin_fwd.fill(0.0);
        eval.w_lin_bwd.fill(0.0);
        eval.w_lin_fwd[0] = 4.0;
        eval.b_r2 = 0.0;
        for e in &mut eval.e_op {
            e.fill(0.0);
        }
        eval.e_op[vocab.index(OpKind::Add)][0] = 3.0; // expensive incumbent root
        eval.e_op[vocab.index(OpKind::Mul)][0] = -2.0; // cheap alt root
        eval.e_op[vocab.index(OpKind::Neg)][0] = -2.0; // cheap alt child
        eval.e_op[vocab.index(OpKind::Exp)][0] = 4.0; // very expensive completion child

        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        // Classes:
        // 0: Var(0)
        // 1: Var(1)
        // 2: Exp(1)
        // 3: Exp(2)
        // 4: [alt 0: Exp(3) (expensive witness!), alt 1: Neg(1) (cheap!)]
        // 5 (root): [alt 0: Add(0, 1) (incumbent), alt 1: Mul(4, 0)]
        let view = make_synthetic_view(
            5,
            vec![
                vec![(NodeTag::Var(0), vec![])],
                vec![(NodeTag::Var(1), vec![])],
                vec![(NodeTag::Op(OpKind::Exp), vec![1])],
                vec![(NodeTag::Op(OpKind::Exp), vec![2])],
                vec![
                    (NodeTag::Op(OpKind::Exp), vec![3]),
                    (NodeTag::Op(OpKind::Neg), vec![1]),
                ],
                vec![
                    (NodeTag::Op(OpKind::Add), vec![0, 1]),
                    (NodeTag::Op(OpKind::Mul), vec![4, 0]),
                ],
            ],
        );
        let bs = view.to_bitsliced_topology();
        // Incumbent chooses alt 0 everywhere: root=Add(0,1), inactive class 4 has expensive Exp(3).
        let init_sigma = vec![0, 0, 0, 0, 0, 0];

        // 1. Exp 13 frozen global (per-class reselection):
        let exp13_cfg = GlobalRefinementConfig {
            max_passes: 3,
            split_rejected_batch: true,
            ..GlobalRefinementConfig::default()
        };
        let exp13_res = run_global_refinement(&view, init_sigma.clone(), &ce, exp13_cfg, None);

        // 2. Exp 15 neural-priced self-hosted tropical global:
        let cap = SlackCapacity::for_egraphs(&[&bs], 8);
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);
        let trop_cfg = TropicalRefinementConfig {
            max_passes: 3,
            ..TropicalRefinementConfig::default()
        };
        let trop_res = run_tropical_global_refinement(
            TropicalProblem {
                view: &view,
                bs: &bs,
                initial_sigma: init_sigma,
            },
            &ce,
            &mut engine,
            &trop_cfg,
        );

        // Tropical global MUST coordinate class 5 -> alt 1 AND class 4 -> alt 1 in pass 0!
        assert_eq!(
            trop_res.sigma[5], 1,
            "tropical must switch root to Mul(4, 0)"
        );
        assert_eq!(
            trop_res.sigma[4], 1,
            "tropical must simultaneously switch newly-active child class 4 to Neg(1)"
        );
        assert!(
            trop_res.final_cost < trop_res.initial_cost - 0.5,
            "tropical cost should drop sharply: {} -> {}",
            trop_res.initial_cost,
            trop_res.final_cost
        );
        // Verify Exp 13 stayed stuck because single-class switch into Mul(Exp(Exp(Exp(y))), x)
        // is strictly worse than Add(x, y) without jointly switching inactive class 4!
        assert!(
            trop_res.final_cost < exp13_res.final_cost - 0.5,
            "tropical ({}) should strictly beat per-class Exp 13 ({}) on 2-level coordination",
            trop_res.final_cost,
            exp13_res.final_cost
        );
    }

    #[test]
    fn gate3_incremental_overlay_exact_parity_with_full_refresh() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let x2 = a.push_binary(OpKind::Mul, x, x);
        let y2 = a.push_binary(OpKind::Mul, y, y);
        let sum = a.push_binary(OpKind::Add, x2, y2);
        let r = a.push_unary(OpKind::Sqrt, sum);
        let half = a.push_lit(crate::ir::Lit::Real(0.5));
        let root = a.push_binary(OpKind::Mul, r, half);

        let shape = LatticeShape::new([64, 64]);
        let mut opt = Optimizer::production().for_lattice(shape);
        let mut eg = opt.egraph();
        let witness = insert_with_witness(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, witness.root);
        let g = eg.into_graph();

        let view = CompactGraphView::from_egraph(&g, witness.root, a.uniforms().to_vec());
        let bs = view.to_bitsliced_topology();
        let comp = view.deterministic_acyclic_completion();
        let (init_sigma, _) = view.witness_from_inserted(&witness, &g, &comp);

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 99);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        let cap = SlackCapacity::for_egraphs(&[&bs], 8);
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);

        let inc_res = run_tropical_global_refinement(
            TropicalProblem {
                view: &view,
                bs: &bs,
                initial_sigma: init_sigma.clone(),
            },
            &ce,
            &mut engine,
            &TropicalRefinementConfig {
                refresh_mode: RefreshMode::Incremental,
                ..TropicalRefinementConfig::default()
            },
        );
        let full_res = run_tropical_global_refinement(
            TropicalProblem {
                view: &view,
                bs: &bs,
                initial_sigma: init_sigma,
            },
            &ce,
            &mut engine,
            &TropicalRefinementConfig {
                refresh_mode: RefreshMode::Full,
                ..TropicalRefinementConfig::default()
            },
        );

        assert_eq!(inc_res.sigma, full_res.sigma);
        assert!(
            (inc_res.final_cost - full_res.final_cost).abs() < 1e-5,
            "incremental ({}) vs full ({}) drifted beyond 1e-5",
            inc_res.final_cost,
            full_res.final_cost
        );
        // Also compare final incremental state directly against a fresh `ce.init`.
        let fresh = ce.init(&view.circuit_for_sigma(&inc_res.sigma));
        let fresh_cost = CircuitMatrixCircuitEval::raw_sum_cost(&fresh);
        assert!(
            (inc_res.final_cost - fresh_cost).abs() < 1e-5,
            "committed overlay state ({}) vs fresh init ({}) drifted",
            inc_res.final_cost,
            fresh_cost
        );
    }

    #[test]
    fn gate4_zero_recompilation_and_pr1622_ir_trace() {
        let shape = LatticeShape::new([64, 64]);

        let build_graph = |use_div: bool| {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let k = a.push_lit(crate::ir::Lit::Real(2.0));
            let t1 = a.push_binary(OpKind::Mul, x, k);
            let root = if use_div {
                a.push_binary(OpKind::Div, t1, y)
            } else {
                a.push_binary(OpKind::Add, t1, y)
            };
            let mut opt = Optimizer::production().for_lattice(shape);
            let mut eg = opt.egraph();
            let w = insert_with_witness(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
            let _ = opt.run(&mut eg, w.root);
            let g = eg.into_graph();
            let view = CompactGraphView::from_egraph(&g, w.root, a.uniforms().to_vec());
            let bs = view.to_bitsliced_topology();
            let comp = view.deterministic_acyclic_completion();
            let (sigma, _) = view.witness_from_inserted(&w, &g, &comp);
            (view, bs, sigma)
        };

        let (v1, bs1, s1) = build_graph(false);
        let (v2, bs2, s2) = build_graph(true);
        let cap = SlackCapacity::for_egraphs(&[&bs1, &bs2], 8);
        let mut engine = SelfHostedTropicalSlackEngine::compile(cap);

        let trace = engine.ir_trace();
        assert!(trace.u_add_sat > 0 && trace.u_min > 0 && trace.fold_umin > 0);
        let addrs_before = engine.resident_entry_addrs();

        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 123);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };
        let cfg = TropicalRefinementConfig::default();

        for (view, bs, initial_sigma) in [(&v1, &bs1, s1), (&v2, &bs2, s2)] {
            let problem = TropicalProblem {
                view,
                bs,
                initial_sigma,
            };
            let result = run_tropical_global_refinement(problem, &ce, &mut engine, &cfg);
            assert!(result.final_cost <= result.initial_cost + 1e-6);
        }

        assert_eq!(
            addrs_before,
            engine.resident_entry_addrs(),
            "resident JIT kernel pointers changed — unexpected recompilation!"
        );
    }
}
