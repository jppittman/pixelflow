//! Higher-Order Interaction Census, Walsh–Hadamard & Möbius Transforms, and
//! Conservative Structural Dependency Clustering for Bit-Sliced E-Graph Extraction.
//!
//! Answers the core scientific question of Backprop PGO v2:
//! **Is the discrete optimization landscape $T: \{0,1\}^n \to \mathbb{R}$ over
//! legal e-graph rewrites actually low-degree, and how much real curvature
//! exists beyond first-order greedy hill climbing?**
//!
//! Provides:
//! 1. **Conservative structural dependency clustering** (`conservative_interaction_clusters`):
//!    partitions candidate moves into connected components of overlapping
//!    downward-reachable sub-e-graphs (including both old and new nodes of each
//!    move). Provably captures higher-order shared-consumer interactions like
//!    $T(x) = c - w x_1 x_2 x_3$ where single-move deltas are disjoint.
//! 2. **512-lane packed table evaluator** (`eval_table_subsets_512` and
//!    `eval_packed_clusters_table_512`): evaluates exact DAG-sharing-aware
//!    `LatencyPrior` costs across all 512 subsets directly inside the bit-sliced
//!    lanes, and packs multiple independent clusters into ONE 512-lane pass!
//! 3. **Fast Walsh–Hadamard Transform (FWHT)** & **Fast Möbius Transform (FMT)**
//!    on fully feasible $2^n$ neighborhoods:
//!    - Variance explained by each interaction degree $d \in 1..=n$ (Parseval's identity).
//!    - Degree-$d$ truncation prediction MAE and **optimization regret** $T(x^*_d) - T(x^*)$.
//! 4. **Exhaustive vs. greedy-to-convergence** comparison within the exact same
//!    neighborhood, tracking escapes from local minima and wins requiring
//!    individually unfavorable moves ($a_i > 0$).

use crate::pipeline::bitsliced_extract::{
    BitMask, BitSlicedEGraph, BitSlicedScratch, CompactMove, CompoundBatch, SubsetLanes,
    truth_table_masks,
};

// ============================================================================
// 1. Conservative Structural Dependency Clustering
// ============================================================================

/// Compute the downward-reachable compact e-class set starting from `start_cid`
/// under `choice`, unioned with the downward-reachable set of `alt_node`'s
/// children (so both old and new sub-DAGs are conservatively covered).
fn conservative_cone(bs: &BitSlicedEGraph, choice: &[usize], mv: CompactMove) -> Vec<usize> {
    let c_len = bs.num_classes();
    let mut visited = vec![false; c_len];
    let mut stack = Vec::with_capacity(16);
    let mut out = Vec::with_capacity(16);

    let push = |cid: usize, visited: &mut [bool], stack: &mut Vec<usize>| {
        if !visited[cid] {
            visited[cid] = true;
            stack.push(cid);
        }
    };

    push(mv.class_idx, &mut visited, &mut stack);
    // Include both old node's children and new node's children!
    for &ch in &bs.children_buf[bs.node_children[choice[mv.class_idx]].clone()] {
        push(ch, &mut visited, &mut stack);
    }
    for &ch in &bs.children_buf[bs.node_children[mv.alt_node].clone()] {
        push(ch, &mut visited, &mut stack);
    }

    while let Some(cid) = stack.pop() {
        let gn = choice[cid];
        let kids = &bs.children_buf[bs.node_children[gn].clone()];
        // Exclude pure zero-cost leaf classes (`Var` / `Const` like `X`, `Y`, `0.0`):
        // they have no outgoing edges (cannot close cycles) and zero op cost, so
        // sharing `X` or `Y` never creates a structural or cost interaction!
        if kids.is_empty() && bs.node_op_cost[gn] == 0 && cid != mv.class_idx {
            continue;
        }
        out.push(cid);
        for &ch in kids {
            push(ch, &mut visited, &mut stack);
        }
    }
    out
}

/// Partition `moves` (distinct e-classes) into conservative structural
/// interaction clusters: two moves are placed in the same cluster if their
/// conservative downward-reachable cones (covering both old and new nodes)
/// share ANY e-class (including a shared descendant whose elimination would
/// create a cubic or higher-order interaction $T(x) = c - w x_1 x_2 x_3$).
///
/// Returns `(clusters, cluster_cones)` sorted by descending cluster size.
#[must_use]
pub fn conservative_interaction_clusters(
    bs: &BitSlicedEGraph,
    choice: &[usize],
    moves: &[CompactMove],
) -> (Vec<Vec<CompactMove>>, Vec<Vec<usize>>) {
    let m = moves.len();
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    let cones: Vec<Vec<usize>> = moves
        .iter()
        .map(|&mv| conservative_cone(bs, choice, mv))
        .collect();

    // Union-Find over move indices `0..m`, joining any two moves whose cones share a class.
    let mut parent: Vec<usize> = (0..m).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut class_owner = vec![usize::MAX; bs.num_classes()];
    for (i, cone) in cones.iter().enumerate() {
        for &cid in cone {
            let prev = class_owner[cid];
            if prev == usize::MAX {
                class_owner[cid] = i;
            } else {
                let ra = find(&mut parent, prev);
                let rb = find(&mut parent, i);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        }
    }

    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        let r = find(&mut parent, i);
        groups[r].push(i);
    }

    let mut result: Vec<(Vec<CompactMove>, Vec<usize>)> = Vec::new();
    let mut seen_class = vec![false; bs.num_classes()];
    for idxs in groups {
        if idxs.is_empty() {
            continue;
        }
        let mut cmvs = Vec::with_capacity(idxs.len());
        let mut union_cone = Vec::new();
        for i in idxs {
            cmvs.push(moves[i]);
            for &cid in &cones[i] {
                if !seen_class[cid] {
                    seen_class[cid] = true;
                    union_cone.push(cid);
                }
            }
        }
        for &cid in &union_cone {
            seen_class[cid] = false;
        }
        result.push((cmvs, union_cone));
    }

    result.sort_by_key(|(cluster, _)| std::cmp::Reverse(cluster.len()));
    let (clusters, cluster_cones): (Vec<_>, Vec<_>) = result.into_iter().unzip();
    (clusters, cluster_cones)
}

// ============================================================================
// 2. 512-Lane Packed Table Evaluator (Single Cluster & Multi-Cluster Packed!)
// ============================================================================

/// Evaluate exact DAG-sharing-aware `LatencyPrior` cost deltas for all
/// subsets in `batch` directly inside the bit-sliced
/// lanes! Returns `(valid_mask, deltas)` where `deltas[lane]` is `cost(lane) - cost(0)`.
#[must_use]
pub fn eval_table_subsets_512(
    bs: &BitSlicedEGraph,
    batch: &CompoundBatch<'_>,
    scratch: &mut BitSlicedScratch,
) -> (BitMask, Vec<i32>) {
    let valid_mask = bs.eval_compound_batch_512(batch, scratch);
    let CompoundBatch {
        choice,
        moves,
        lanes,
    } = *batch;
    let num_lanes = lanes.count;
    let all_mask = BitMask::all_lanes(num_lanes);

    // Reconstruct per-node active masks `u = class_active[c] & sel[n]` directly
    // from `moves` + `lanes` without allocating an extra `sel` table.
    let mut deltas = vec![0i32; num_lanes];

    // Map each compact class -> optional index into `moves`.
    let mut move_for_class = vec![usize::MAX; bs.num_classes()];
    for (i, mv) in moves.iter().enumerate() {
        move_for_class[mv.class_idx] = i;
    }

    for &cid in &scratch.active_cids {
        let a = scratch.class_active[cid];
        let base_a = a.broadcast_lane0(all_mask);
        let m_idx = move_for_class[cid];

        if m_idx == usize::MAX {
            // Unswapped class: only `choice[cid]` can ever be selected!
            let gn = choice[cid];
            let cost = bs.node_op_cost[gn];
            if cost != 0 {
                let ent = a.and_not(base_a).and(valid_mask);
                if !ent.is_zero() {
                    ent.for_each_set_bit(|lane| deltas[lane] += cost);
                }
                let lv = base_a.and_not(a).and(valid_mask);
                if !lv.is_zero() {
                    lv.for_each_set_bit(|lane| deltas[lane] -= cost);
                }
            }
        } else {
            let mv = moves[m_idx];
            let lmask = lanes.masks[m_idx];
            // Old node `choice[cid]` is selected in `all_mask & !lmask`.
            let old_gn = choice[cid];
            let old_cost = bs.node_op_cost[old_gn];
            if old_cost != 0 {
                let u_old = a.and_not(lmask);
                let base_old = u_old.broadcast_lane0(all_mask);
                let ent = u_old.and_not(base_old).and(valid_mask);
                if !ent.is_zero() {
                    ent.for_each_set_bit(|lane| deltas[lane] += old_cost);
                }
                let lv = base_old.and_not(u_old).and(valid_mask);
                if !lv.is_zero() {
                    lv.for_each_set_bit(|lane| deltas[lane] -= old_cost);
                }
            }
            // Alt node `mv.alt_node` is selected in `lmask` (never in lane 0!).
            let alt_cost = bs.node_op_cost[mv.alt_node];
            if alt_cost != 0 {
                let ent = a.and(lmask).and(valid_mask);
                if !ent.is_zero() {
                    ent.for_each_set_bit(|lane| deltas[lane] += alt_cost);
                }
            }
        }
    }

    scratch.clear_compound(choice, moves);
    (valid_mask, deltas)
}

/// **Pack multiple independent clusters simultaneously into ONE 512-lane pass!**
///
/// Given independent clusters `clusters[0..r]` (each of size `k_c <= 9`) with
/// disjoint conservative cones `cluster_cones[0..r]`, every cluster reuses the
/// **exact same 512 truth-table lane indices** in a SINGLE `eval_compound_batch_512`
/// call, while separate per-cluster accumulators solve all `r` clusters at once!
///
/// Returns for each cluster `(best_lane_bits, best_delta)` — effectively solving
/// $\prod_c 2^{k_c}$ combinations in ONE 512-lane pass!
#[must_use]
pub fn eval_packed_clusters_table_512(
    bs: &BitSlicedEGraph,
    choice: &[usize],
    clusters: &[Vec<CompactMove>],
    cluster_cones: &[Vec<usize>],
    scratch: &mut BitSlicedScratch,
) -> Vec<(usize, i32)> {
    let r = clusters.len();
    if r == 0 {
        return Vec::new();
    }
    let max_k = clusters.iter().map(Vec::len).max().unwrap_or(0).min(9);
    let truth_table = truth_table_masks(max_k);

    let mut all_moves = Vec::new();
    let mut all_lanes = SubsetLanes {
        count: truth_table.count,
        masks: Vec::new(),
    };
    let mut move_cluster = vec![usize::MAX; bs.num_classes()];
    let mut move_idx_for_class = vec![usize::MAX; bs.num_classes()];

    for (c_idx, cl) in clusters.iter().enumerate() {
        for (bit_i, &mv) in cl.iter().take(9).enumerate() {
            let global_m = all_moves.len();
            all_moves.push(mv);
            all_lanes.masks.push(truth_table.masks[bit_i]);
            move_cluster[mv.class_idx] = c_idx;
            move_idx_for_class[mv.class_idx] = global_m;
        }
    }

    // Tag every class in each cluster's disjoint conservative cone with its cluster index.
    let mut class_cluster = vec![usize::MAX; bs.num_classes()];
    for (c_idx, cone) in cluster_cones.iter().enumerate() {
        for &cid in cone {
            class_cluster[cid] = c_idx;
        }
    }

    let num_lanes = all_lanes.count;
    let batch = CompoundBatch {
        choice,
        moves: &all_moves,
        lanes: &all_lanes,
    };
    let valid_mask = bs.eval_compound_batch_512(&batch, scratch);
    let all_mask = BitMask::all_lanes(num_lanes);

    let mut cluster_deltas = vec![vec![0i32; num_lanes]; r];
    for &cid in &scratch.active_cids {
        let c_idx = class_cluster[cid];
        if c_idx == usize::MAX {
            continue;
        }
        let deltas = &mut cluster_deltas[c_idx];
        let a = scratch.class_active[cid];
        let base_a = a.broadcast_lane0(all_mask);
        let m_idx = move_idx_for_class[cid];

        if m_idx == usize::MAX {
            let cost = bs.node_op_cost[choice[cid]];
            if cost != 0 {
                let ent = a.and_not(base_a).and(valid_mask);
                if !ent.is_zero() {
                    ent.for_each_set_bit(|lane| deltas[lane] += cost);
                }
                let lv = base_a.and_not(a).and(valid_mask);
                if !lv.is_zero() {
                    lv.for_each_set_bit(|lane| deltas[lane] -= cost);
                }
            }
        } else {
            let mv = all_moves[m_idx];
            let lmask = all_lanes.masks[m_idx];
            let old_cost = bs.node_op_cost[choice[cid]];
            if old_cost != 0 {
                let u_old = a.and_not(lmask);
                let base_old = u_old.broadcast_lane0(all_mask);
                let ent = u_old.and_not(base_old).and(valid_mask);
                if !ent.is_zero() {
                    ent.for_each_set_bit(|lane| deltas[lane] += old_cost);
                }
                let lv = base_old.and_not(u_old).and(valid_mask);
                if !lv.is_zero() {
                    lv.for_each_set_bit(|lane| deltas[lane] -= old_cost);
                }
            }
            let alt_cost = bs.node_op_cost[mv.alt_node];
            if alt_cost != 0 {
                let ent = a.and(lmask).and(valid_mask);
                if !ent.is_zero() {
                    ent.for_each_set_bit(|lane| deltas[lane] += alt_cost);
                }
            }
        }
    }
    scratch.clear_compound(choice, &all_moves);

    // Pick best valid lane within each cluster's own `0..(1 << k_c)` range.
    let mut winners = Vec::with_capacity(r);
    for (c_idx, cl) in clusters.iter().enumerate() {
        let kc = cl.len().min(9);
        let limit = 1usize << kc;
        let mut best_lane = 0usize;
        let mut best_d = 0i32;
        for (lane, &d) in cluster_deltas[c_idx].iter().enumerate().take(limit).skip(1) {
            if valid_mask.bit(lane) && d < best_d {
                best_d = d;
                best_lane = lane;
            }
        }
        winners.push((best_lane, best_d));
    }
    winners
}

// ============================================================================
// 3. Fast Walsh–Hadamard Transform (FWHT) & Fast Möbius Transform (FMT)
// ============================================================================

/// Exact normalized Fast Walsh–Hadamard Transform on `f` of length `N = 2^n`.
///
/// Satisfies Parseval's identity:
/// `sum_{S != 0} fwht[S]^2 == Var(f)` (variance over uniform `{0, 1}^n`).
#[must_use]
pub fn fast_walsh_hadamard_transform(f: &[f64]) -> Vec<f64> {
    let n_len = f.len();
    debug_assert!(n_len.is_power_of_two());
    let mut a = f.to_vec();
    let mut h = 1usize;
    while h < n_len {
        let mut i = 0;
        while i < n_len {
            for j in i..(i + h) {
                let x = a[j];
                let y = a[j + h];
                a[j] = x + y;
                a[j + h] = x - y;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let inv = 1.0 / (n_len as f64);
    for v in &mut a {
        *v *= inv;
    }
    a
}

/// Exact Fast Möbius Transform on the Boolean lattice `{0, 1}^n`:
/// recovers multilinear polynomial coefficients `c_S = Σ_{U ⊆ S} (-1)^{|S|-|U|} f(U)`.
#[must_use]
pub fn fast_mobius_transform(f: &[f64]) -> Vec<f64> {
    let n_len = f.len();
    debug_assert!(n_len.is_power_of_two());
    let n_bits = n_len.trailing_zeros() as usize;
    let mut c = f.to_vec();
    for bit in 0..n_bits {
        let mask = 1usize << bit;
        for s in 0..n_len {
            if (s & mask) != 0 {
                c[s] -= c[s ^ mask];
            }
        }
    }
    c
}

/// Inverse Möbius (Fast Zeta) Transform: evaluates `f(x) = Σ_{S ⊆ x} c_S`
/// for all `x ∈ {0, 1}^n` in `O(n · 2^n)`.
#[must_use]
pub fn fast_zeta_transform(c: &[f64]) -> Vec<f64> {
    let n_len = c.len();
    debug_assert!(n_len.is_power_of_two());
    let n_bits = n_len.trailing_zeros() as usize;
    let mut f = c.to_vec();
    for bit in 0..n_bits {
        let mask = 1usize << bit;
        for s in 0..n_len {
            if (s & mask) != 0 {
                f[s] += f[s ^ mask];
            }
        }
    }
    f
}

/// Complete spectral + polynomial + optimization census of one $2^n$ neighborhood!
#[derive(Clone, Debug)]
pub struct NeighborhoodCensus {
    pub n: usize,
    pub fully_feasible: bool,
    pub valid_count: usize,
    pub total_count: usize,
    /// Exact exhaustive minimum cost delta in this neighborhood (`<= 0.0`).
    pub exhaustive_min: f64,
    pub exhaustive_argmin: usize,
    /// Greedy hill climbing to convergence within the SAME neighborhood.
    pub greedy_min: f64,
    /// `greedy_min - exhaustive_min` (`> 0` means exhaustive strictly beat greedy!).
    pub exhaustive_beats_greedy_by: f64,
    /// True iff the exhaustive optimum contains at least one move with `a_i > 0`.
    pub optimum_uses_unfavorable_move: bool,
    /// True iff `exhaustive_min < -1e-6` while NO singleton improves (`min_i a_i >= -1e-6`).
    pub escaped_local_minimum: bool,
    /// Only populated when `fully_feasible == true`:
    /// Fraction of total non-constant variance explained by each degree `d = 0..=9`
    /// (`var_by_degree[0]` is always 0; `sum_{d=1..=n} var_by_degree[d] == 1.0`).
    pub var_by_degree: [f64; 10],
    /// Degree-`d` truncated Möbius polynomial prediction MAE (`d = 1..=4`).
    pub trunc_mae: [f64; 5],
    /// Degree-`d` truncated Möbius optimization regret `f(argmin f_{<=d}) - f(argmin f)` (`d = 1..=4`).
    pub trunc_regret: [f64; 5],
    /// Whether degree-`d` truncation recovered the exact optimum (`regret <= 1e-6`).
    pub trunc_exact_opt: [bool; 5],
}

/// Run the full FWHT + Möbius + Greedy-to-Convergence census on a `2^n` neighborhood!
#[must_use]
pub fn analyze_neighborhood(n: usize, f: &[f64], valid: BitMask) -> NeighborhoodCensus {
    let total_count = 1usize << n;
    debug_assert_eq!(f.len(), total_count);

    let mut valid_count = 0usize;
    let mut exhaustive_min = 0.0f64;
    let mut exhaustive_argmin = 0usize;
    for (lane, &val) in f.iter().enumerate().take(total_count) {
        if valid.bit(lane) {
            valid_count += 1;
            if val < exhaustive_min - 1e-9 {
                exhaustive_min = val;
                exhaustive_argmin = lane;
            }
        }
    }
    let fully_feasible = valid_count == total_count;

    // Greedy hill climbing to convergence within the exact same `2^n` neighborhood!
    let mut cur = 0usize;
    loop {
        let mut best_next = cur;
        let mut best_val = f[cur];
        for i in 0..n {
            let nxt = cur ^ (1usize << i);
            if valid.bit(nxt) && f[nxt] < best_val - 1e-9 {
                best_val = f[nxt];
                best_next = nxt;
            }
        }
        if best_next == cur {
            break;
        }
        cur = best_next;
    }
    let greedy_min = f[cur];
    let exhaustive_beats_greedy_by = (greedy_min - exhaustive_min).max(0.0);

    // Check singleton signs.
    let mut best_singleton = f64::INFINITY;
    let mut optimum_uses_unfavorable_move = false;
    for i in 0..n {
        let s_lane = 1usize << i;
        if valid.bit(s_lane) {
            best_singleton = best_singleton.min(f[s_lane]);
            if (exhaustive_argmin & s_lane) != 0 && f[s_lane] > 1e-6 {
                optimum_uses_unfavorable_move = true;
            }
        }
    }
    let escaped_local_minimum = exhaustive_min < -1e-6 && best_singleton >= -1e-6;

    let mut var_by_degree = [0.0f64; 10];
    let mut trunc_mae = [0.0f64; 5];
    let mut trunc_regret = [0.0f64; 5];
    let mut trunc_exact_opt = [false; 5];

    if fully_feasible {
        // 1. Walsh–Hadamard variance decomposition by degree (Parseval's identity!).
        let w = fast_walsh_hadamard_transform(f);
        let mut energy_by_deg = [0.0f64; 10];
        let mut total_var = 0.0f64;
        for (s, &ws) in w.iter().enumerate().skip(1) {
            let deg = (s.count_ones() as usize).min(9);
            let e = ws * ws;
            energy_by_deg[deg] += e;
            total_var += e;
        }
        if total_var > 1e-18 {
            for d in 1..=9 {
                var_by_degree[d] = energy_by_deg[d] / total_var;
            }
        }

        // 2. Möbius transform & degree-`d` truncation error + optimization regret!
        let mobius = fast_mobius_transform(f);
        for d in 1..=4 {
            let mut c_trunc = vec![0.0f64; total_count];
            for (s, &cs) in mobius.iter().enumerate() {
                if s.count_ones() as usize <= d {
                    c_trunc[s] = cs;
                }
            }
            let f_trunc = fast_zeta_transform(&c_trunc);
            let mut abs_err = 0.0f64;
            let mut argmin_d = 0usize;
            let mut min_d = f_trunc[0];
            for lane in 0..total_count {
                abs_err += (f_trunc[lane] - f[lane]).abs();
                if f_trunc[lane] < min_d - 1e-9 {
                    min_d = f_trunc[lane];
                    argmin_d = lane;
                }
            }
            trunc_mae[d] = abs_err / (total_count as f64);
            trunc_regret[d] = (f[argmin_d] - exhaustive_min).max(0.0);
            trunc_exact_opt[d] = trunc_regret[d] <= 1e-6;
        }
    }

    NeighborhoodCensus {
        n,
        fully_feasible,
        valid_count,
        total_count,
        exhaustive_min,
        exhaustive_argmin,
        greedy_min,
        exhaustive_beats_greedy_by,
        optimum_uses_unfavorable_move,
        escaped_local_minimum,
        var_by_degree,
        trunc_mae,
        trunc_regret,
        trunc_exact_opt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExprArena, LatticeShape, OpKind};
    use crate::search::egraph::native::{CostModel, Extraction, Optimizer, Vocabulary, insert};

    #[test]
    fn fwht_parseval_and_mobius_exact_cubic_recovery() {
        // Pure cubic shared-consumer interaction: `T(x) = 10 - 5 * x0 * x1 * x2` on `n = 4`.
        let n = 4;
        let len = 1usize << n;
        let mut f = vec![0.0f64; len];
        for (x, value) in f.iter_mut().enumerate() {
            let x0 = (x & 1) as f64;
            let x1 = ((x >> 1) & 1) as f64;
            let x2 = ((x >> 2) & 1) as f64;
            let x3 = ((x >> 3) & 1) as f64;
            *value = 10.0 - 5.0 * x0 * x1 * x2 + 2.0 * x3;
        }

        // Verify Möbius inversion recovers exact coefficients `c_0 = 10, c_{3} = 2, c_{0,1,2} = -5`!
        let mob = fast_mobius_transform(&f);
        assert!((mob[0] - 10.0).abs() < 1e-12);
        assert!((mob[1 << 3] - 2.0).abs() < 1e-12);
        assert!((mob[0b0111] - (-5.0)).abs() < 1e-12);
        for (s, &c) in mob.iter().enumerate() {
            if s != 0 && s != (1 << 3) && s != 0b0111 {
                assert!(c.abs() < 1e-12, "unexpected coeff at {s:#b}: {c}");
            }
        }

        // Verify Zeta transform inverts Möbius exactly!
        let f_back = fast_zeta_transform(&mob);
        for (a, b) in f.iter().zip(f_back.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // Verify FWHT Parseval's identity!
        let w = fast_walsh_hadamard_transform(&f);
        let mean: f64 = f.iter().sum::<f64>() / (len as f64);
        let var: f64 = f.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (len as f64);
        let fwht_var: f64 = w.iter().skip(1).map(|&v| v * v).sum();
        assert!(
            (var - fwht_var).abs() < 1e-12,
            "Parseval mismatch: {var} vs {fwht_var}"
        );

        // Verify census detects local-minimum escape and degree-3 recovery!
        let f_delta: Vec<f64> = f.iter().map(|&v| v - f[0]).collect();
        let census = analyze_neighborhood(n, &f_delta, BitMask::all_lanes(len));
        assert!(census.fully_feasible);
        assert!(census.escaped_local_minimum);
        assert!((census.exhaustive_beats_greedy_by - 5.0).abs() < 1e-9);
        assert!(
            !census.trunc_exact_opt[2],
            "degree-2 cannot see pure cubic term"
        );
        assert!(census.trunc_exact_opt[3], "degree-3 recovers exact optimum");
    }

    #[test]
    fn conservative_clustering_and_packed_512_table_match_exact() {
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

        let mut opt = Optimizer::production().for_lattice(LatticeShape::new([64, 64]));
        let mut eg = opt.egraph();
        let rc = insert(a.term(root), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, rc);
        let egraph = eg.into_graph();

        let prior = CostModel::latency_prior();
        let ex = Extraction::bootstrap(&egraph, rc);
        let bs = BitSlicedEGraph::from_egraph(&egraph, rc, &prior);
        let choice = bs.selection_from_extraction(&ex);
        let (_, all_moves) = bs.active_and_legal_moves(&choice);

        let mut distinct = Vec::new();
        for mv in all_moves {
            if !distinct
                .iter()
                .any(|d: &CompactMove| d.class_idx == mv.class_idx)
            {
                distinct.push(mv);
                if distinct.len() == 6 {
                    break;
                }
            }
        }
        let (clusters, cones) = conservative_interaction_clusters(&bs, &choice, &distinct);
        assert!(!clusters.is_empty());

        let mut scratch = BitSlicedScratch::new(bs.num_classes(), bs.num_nodes());
        let packed = eval_packed_clusters_table_512(&bs, &choice, &clusters, &cones, &mut scratch);
        assert_eq!(packed.len(), clusters.len());

        // Verify `eval_table_subsets_512` matches `BitSlicedEGraph::latency_prior_cost` on every valid lane!
        let lanes = truth_table_masks(distinct.len());
        let batch = CompoundBatch {
            choice: &choice,
            moves: &distinct,
            lanes: &lanes,
        };
        let (valid, deltas) = eval_table_subsets_512(&bs, &batch, &mut scratch);
        assert_eq!(deltas.len(), lanes.count);
        let base_cost = bs.latency_prior_cost(&choice);
        for (lane, &delta) in deltas.iter().enumerate() {
            if valid.bit(lane) {
                let mut ch = choice.clone();
                for (i, mv) in distinct.iter().enumerate() {
                    if (lane & (1 << i)) != 0 {
                        ch[mv.class_idx] = mv.alt_node;
                    }
                }
                let expected = bs.latency_prior_cost(&ch) - base_cost;
                assert_eq!(delta, expected, "table delta mismatch on lane {lane}");
            }
        }
    }
}
