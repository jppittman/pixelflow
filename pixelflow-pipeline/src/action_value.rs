//! Experiment 18 — Budget-Conditioned Action-Value `Q(E, r, B)` via
//! Forked-Rollout Self-Play.
//!
//! Instead of learning an early-stopping threshold (Exp 17), the caller supplies
//! a **hard deterministic application budget `B`** and termination is strictly
//! deterministic (stop ONLY on quiescence or `remaining_budget == 0`).
//!
//! What we learn is how the remaining budget `B` shifts the relative value of
//! candidate rewrite applications `r`:
//!
//! ```text
//! Q_φ(E, r, B) = imm_term(r) + enable_head_φ(x_r, B)
//! ```
//!
//! **Sign convention (everywhere in this module):**
//! - Higher `Q_φ(E, r, B)` means a **better** rewrite (higher expected
//!   fractional cost reduction `(base_cost - final_cost) / base_cost` relative
//!   to sibling candidates from the same snapshot `E`).
//! - `imm_term(r) = imm_scale * imm_score(r)` with `imm_scale > 0` and
//!   `imm_score(r) = -dot / (raw_cost * minted.max(1))` (positive = predicted
//!   immediate cost drop).
//! - **Exact zero-budget boundary law:** `enable_head_φ(x_r, 0) == 0.0`
//!   identically via a Hill log-budget basis `phi_k(B) = u^{p_k} / (tau_k + u^{p_k})`
//!   with `u = ln(1 + B) / B_LOG_REF`, so `B == 0 => u == 0 => Q_φ(E, r, 0) == imm_term(r)`
//!   identically (exact Greedy ordering at the final application).
//! - `enable_head_φ(x_r, B)` is **signed** (unconstrained linear readout) so an
//!   enabling bridge rewrite can be preferred at large `B` (`> 0`) while a
//!   dead-end rewrite can be penalized (`< 0`).
//! - **Zero rule names / zero `RewriteAction` inspection**: [`MoveFeatures`]
//!   consumes strictly structural circuit embeddings, backward gradients, and
//!   e-graph frontier statistics.

use std::collections::HashSet;
use std::time::Instant;

use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_search::egraph::{
    EClassId, EGraph, ENode, ENodeId, Optimizer, RewriteTarget, RuleIdx, Saturation, Vocabulary,
    insert_with_witness,
};

use crate::circuit_eval::{Circuit, CircuitMatrixCircuitEval, RefreshMode};
use crate::factor_pgo::{EMBED_DIM, Rng};
use crate::global_refinement::{
    FrontierSnapshot, GlobalRefinementConfig, GlobalRefinementError, IncumbentPosition,
    InterleavedConfig, ProspectiveCandidate, RunCounters, ScreeningBackend, ScreeningPolicy,
    StopReason,
};
use crate::self_hosted_engine::SelfHostedMoveScreener;

/// Number of embedding dimensions sliced into [`MoveFeatures`] for each of
/// `h_alt`, `delta_h`, and `g_class` (matching Exp 17's compact circuit summary).
pub const MOVE_EMBED_SLICE: usize = 8;

/// Compact fixed input dimension of [`MoveFeatures`]:
/// `5` scalar move signals + `8` (`h_alt`) + `8` (`delta_h`) + `8` (`g_class`)
/// + `4` frontier context scalars = `33`.
pub const MOVE_FEAT_DIM: usize = 5 + 3 * MOVE_EMBED_SLICE + 4;

/// Hidden MLP width inside [`ActionValueModel`].
const HIDDEN_DIM: usize = 12;

/// Number of Hill log-budget basis components in `enable_head_φ`.
const BASIS_COUNT: usize = 6;

/// Hill exponents spanning fast (`p = 1`) through delayed-breakthrough (`p = 3`)
/// budget curves while enforcing `phi_k(0) == 0.0` identically.
const BASIS_EXPONENTS: [i32; BASIS_COUNT] = [1, 1, 1, 2, 2, 3];

/// Reference log-budget `ln(1 + 48)` normalizing `u = ln(1 + B) / B_LOG_REF` to
/// `1.0` at the top training horizon `B = 48`.
const B_LOG_REF: f32 = 3.891_820_4;

/// Normalization clamp bound preventing out-of-distribution shader sizes from
/// exploding `enable_head_φ` linear combinations.
const NORM_CLAMP: f32 = 3.0;

/// Default remaining-budget horizons recorded during forked rollouts.
pub const DEFAULT_ROLLOUT_HORIZONS: [usize; 4] = [0, 4, 16, 48];

// ============================================================================
// 1. Pure Structural Move Representation (Zero Rule Names)
// ============================================================================

/// Pure structural feature vector for a prospective rewrite candidate `r` at
/// e-graph position `E` — strictly circuit embeddings, backward gradients, and
/// frontier counts (NO rule names, NO `RewriteAction` enum matching).
#[derive(Clone, Copy, Debug)]
pub struct MoveFeatures {
    /// Compact 33-dimensional feature vector consumed by `enable_head_φ`.
    pub x: [f32; MOVE_FEAT_DIM],
    /// Normalized immediate predicted cost reduction per minted node:
    /// `-dot / (raw_cost * minted.max(1))` (positive = immediate improvement).
    pub imm_score: f32,
    /// Raw gradient dot product `g · (h_alt - h_cur)` (negative = cost drop).
    pub raw_dot: f32,
    /// Snapshot raw summed neural cost `S` (used to keep `enable_head_φ` in
    /// scale-invariant raw-cost units before converting to fractional reduction).
    pub raw_cost: f32,
    /// Number of new e-nodes minted by this candidate rewrite.
    pub minted_nodes: usize,
}

/// Structural inputs for [`MoveFeatures::from_signals`] — zero rule names.
#[derive(Clone, Copy, Debug)]
pub struct MoveSignalInput<'a> {
    pub g: &'a [f32; EMBED_DIM],
    pub h_alt: &'a [f32; EMBED_DIM],
    pub h_cur: &'a [f32; EMBED_DIM],
    pub dot: f32,
    pub minted_nodes: usize,
    pub active_classes: usize,
    pub total_nodes: usize,
    pub matched_rewrites: usize,
    pub raw_cost: f32,
}

/// Target program specification for rollout collection and budgeted optimization.
#[derive(Clone, Copy)]
pub struct ProgramSpec<'a> {
    pub arena: &'a ExprArena,
    pub root: ExprId,
    pub shape: LatticeShape,
}

impl MoveFeatures {
    /// Extract pure structural [`MoveFeatures`] from a prospective candidate's
    /// forward/backward circuit vectors and frontier statistics.
    #[must_use]
    pub fn from_signals(input: MoveSignalInput<'_>) -> Self {
        let MoveSignalInput {
            g,
            h_alt,
            h_cur,
            dot,
            minted_nodes,
            active_classes,
            total_nodes,
            matched_rewrites,
            raw_cost,
        } = input;
        let safe_cost = raw_cost.max(1e-3);
        let safe_dot = if dot.is_finite() { dot } else { 0.0 };

        let mut delta_h = [0.0f32; EMBED_DIM];
        let mut dh_sq = 0.0f32;
        let mut g_sq = 0.0f32;
        for d in 0..EMBED_DIM {
            let dh = h_alt[d] - h_cur[d];
            delta_h[d] = if dh.is_finite() { dh } else { 0.0 };
            dh_sq += delta_h[d] * delta_h[d];
            let gd = if g[d].is_finite() { g[d] } else { 0.0 };
            g_sq += gd * gd;
        }
        let dh_norm = dh_sq.sqrt();
        let g_norm = g_sq.sqrt();
        let cos_align = (safe_dot / (g_norm * dh_norm + 1e-6)).clamp(-1.0, 1.0);

        let imm_gain_norm = -safe_dot / safe_cost;
        let imm_score = imm_gain_norm / minted_nodes.max(1) as f32;

        let mut x = [0.0f32; MOVE_FEAT_DIM];
        x[0] = imm_gain_norm;
        x[1] = (1.0 + minted_nodes as f32).ln();
        x[2] = (1.0 + dh_norm).ln();
        x[3] = (1.0 + g_norm).ln();
        x[4] = cos_align;
        let off_alt = 5;
        let off_dh = off_alt + MOVE_EMBED_SLICE;
        let off_g = off_dh + MOVE_EMBED_SLICE;
        let off_ctx = off_g + MOVE_EMBED_SLICE;
        for d in 0..MOVE_EMBED_SLICE {
            x[off_alt + d] = if h_alt[d].is_finite() { h_alt[d] } else { 0.0 };
            x[off_dh + d] = delta_h[d];
            x[off_g + d] = if g[d].is_finite() {
                g[d] / (g_norm + 1e-6)
            } else {
                0.0
            };
        }
        x[off_ctx] = (1.0 + active_classes as f32).ln();
        x[off_ctx + 1] = (1.0 + total_nodes as f32).ln();
        x[off_ctx + 2] = (1.0 + matched_rewrites as f32).ln();
        x[off_ctx + 3] = (1.0 + safe_cost).ln();

        Self {
            x,
            imm_score,
            raw_dot: safe_dot,
            raw_cost: safe_cost,
            minted_nodes,
        }
    }

    pub(crate) fn from_candidate(cand: &ProspectiveCandidate, frontier: &FrontierSnapshot) -> Self {
        Self::from_signals(MoveSignalInput {
            g: &cand.g,
            h_alt: &cand.h_alt,
            h_cur: &cand.h_cur,
            dot: cand.dot,
            minted_nodes: cand.minted_nodes,
            active_classes: frontier.active_classes,
            total_nodes: frontier.total_nodes,
            matched_rewrites: frontier.matched_rewrites,
            raw_cost: frontier.raw_cost,
        })
    }
}

// ============================================================================
// 2. Budget-Conditioned Action-Value Model Q_φ(E, r, B)
// ============================================================================

#[inline]
fn softplus(z: f32) -> f32 {
    if z > 20.0 {
        z
    } else if z < -20.0 {
        z.exp()
    } else {
        (1.0 + z.exp()).ln()
    }
}

#[inline]
fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        let e = (-z).exp();
        1.0 / (1.0 + e)
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Smooth Hill log-budget basis `phi_k(B) = u^{p_k} / (tau_k + u^{p_k})` with
/// `u = ln(1 + B) / B_LOG_REF`, enforcing `phi_k(0) == 0.0` identically.
#[inline]
fn hill_phi(u: f32, tau: f32, p: i32) -> f32 {
    if u <= 0.0 {
        return 0.0;
    }
    let up = u.powi(p);
    up / (tau + up)
}

/// Exact derivative `∂phi_k(B) / ∂tau_k`.
#[inline]
fn hill_phi_dtau(u: f32, tau: f32, p: i32) -> f32 {
    if u <= 0.0 {
        return 0.0;
    }
    let up = u.powi(p);
    let den = tau + up;
    -up / (den * den)
}

struct ForwardCache {
    q: f32,
    enable_term: f32,
    inv_raw_cost: f32,
    x: [f32; MOVE_FEAT_DIM],
    u_hid: [f32; HIDDEN_DIM],
    amp: [f32; BASIS_COUNT],
    tau: [f32; BASIS_COUNT],
    phi: [f32; BASIS_COUNT],
    u_budget: f32,
}

/// Matched-pair supervision sample comparing two sibling forks `(move_a, move_b)`
/// from the SAME e-graph snapshot at the SAME remaining-budget horizon `B`.
#[derive(Clone, Copy, Debug)]
pub struct ForkPair {
    pub move_a: MoveFeatures,
    pub move_b: MoveFeatures,
    /// Remaining application budget `B >= 0` after the first fork move.
    pub budget: f32,
    /// Relative advantage `(cost(b, B) - cost(a, B)) / base_cost`.
    /// Positive means `move_a` achieved strictly lower verified cost than `move_b`.
    pub delta_y: f32,
}

/// Loss hyperparameters for matched-pair training of [`ActionValueModel`].
#[derive(Clone, Copy, Debug)]
pub struct PairLossConfig {
    /// Weight on relative-advantage MSE `0.5 * (ΔQ - Δy)^2`.
    pub reg_weight: f32,
    /// Weight on `|Δy|`-weighted pairwise logistic ranking loss.
    pub rank_weight: f32,
    /// Logistic margin scale `β` converting fractional cost delta into logits.
    pub rank_beta: f32,
}

impl Default for PairLossConfig {
    fn default() -> Self {
        Self {
            reg_weight: 1.0,
            rank_weight: 0.25,
            rank_beta: 20.0,
        }
    }
}

/// Training hyperparameters for [`ActionValueModel::fit`].
#[derive(Clone, Copy, Debug)]
pub struct ActionValueFitConfig {
    pub epochs: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub batch_size: usize,
    pub seed: u64,
    pub loss: PairLossConfig,
}

impl Default for ActionValueFitConfig {
    fn default() -> Self {
        Self {
            epochs: 300,
            lr: 0.008,
            weight_decay: 1e-4,
            batch_size: 32,
            seed: 20_261_801,
            loss: PairLossConfig::default(),
        }
    }
}

/// Summary metrics emitted by [`ActionValueModel::fit`].
#[derive(Clone, Copy, Debug)]
pub struct FitSummary {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub train_pairs: usize,
}

/// Analytical parameter gradient accumulator matching [`ActionValueModel`]'s
/// flat parameter layout.
#[derive(Clone, Debug)]
pub struct ActionValueGrads {
    pub w1: [[f32; MOVE_FEAT_DIM]; HIDDEN_DIM],
    pub b1: [f32; HIDDEN_DIM],
    pub w2: [[f32; HIDDEN_DIM]; BASIS_COUNT],
    pub b2: [f32; BASIS_COUNT],
    pub tau_raw: [f32; BASIS_COUNT],
    pub imm_scale_raw: f32,
}

impl ActionValueGrads {
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            w1: [[0.0; MOVE_FEAT_DIM]; HIDDEN_DIM],
            b1: [0.0; HIDDEN_DIM],
            w2: [[0.0; HIDDEN_DIM]; BASIS_COUNT],
            b2: [0.0; BASIS_COUNT],
            tau_raw: [0.0; BASIS_COUNT],
            imm_scale_raw: 0.0,
        }
    }

    pub fn flat_iter(&self) -> impl Iterator<Item = f32> + '_ {
        self.w1
            .iter()
            .flatten()
            .copied()
            .chain(self.b1.iter().copied())
            .chain(self.w2.iter().flatten().copied())
            .chain(self.b2.iter().copied())
            .chain(self.tau_raw.iter().copied())
            .chain(std::iter::once(self.imm_scale_raw))
    }
}

/// Budget-conditioned action-value model `Q_φ(E, r, B)`:
///
/// ```text
/// Q_φ(E, r, B) = imm_scale * imm_score(r) + Σ_k amp_k(x_r) * phi_k(B)
/// ```
///
/// Guarantees:
/// - `imm_scale = softplus(imm_scale_raw) + 1e-3 > 0` strictly.
/// - `phi_k(0) == 0.0` identically, so `Q_φ(E, r, 0) == imm_term(r)` identically.
/// - `amp_k(x_r)` is unconstrained (signed) to represent both enabling bridge
///   moves (`> 0`) and harmful/dead-end moves (`< 0`).
#[derive(Clone, Debug)]
pub struct ActionValueModel {
    pub w1: [[f32; MOVE_FEAT_DIM]; HIDDEN_DIM],
    pub b1: [f32; HIDDEN_DIM],
    pub w2: [[f32; HIDDEN_DIM]; BASIS_COUNT],
    pub b2: [f32; BASIS_COUNT],
    /// Unconstrained parameters mapped to `tau_k = softplus(tau_raw[k]) + 1e-3`.
    pub tau_raw: [f32; BASIS_COUNT],
    /// Unconstrained parameter mapped to `imm_scale = softplus(imm_scale_raw) + 1e-3 > 0`.
    pub imm_scale_raw: f32,
    /// Feature normalization statistics fitted strictly on training data.
    pub feat_mean: [f32; MOVE_FEAT_DIM],
    pub feat_inv_std: [f32; MOVE_FEAT_DIM],
}

impl ActionValueModel {
    /// Initialize with small deterministic random weights and logarithmically
    /// spaced initial Hill scales spanning `B ∈ [1, 64]`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s1 = (1.0 / MOVE_FEAT_DIM as f32).sqrt();
        let s2 = (0.25 / HIDDEN_DIM as f32).sqrt();
        let mut w1 = [[0.0f32; MOVE_FEAT_DIM]; HIDDEN_DIM];
        for row in &mut w1 {
            for v in row {
                *v = rng.next_f32(s1);
            }
        }
        let mut w2 = [[0.0f32; HIDDEN_DIM]; BASIS_COUNT];
        for row in &mut w2 {
            for v in row {
                *v = rng.next_f32(s2);
            }
        }
        // Initial tau values spanning ~0.15 to ~1.5 on normalized u = ln(1+B)/ln(49).
        let tau_raw = [-1.8, -0.8, 0.2, -1.1, -0.2, 0.6];
        Self {
            w1,
            b1: [0.0; HIDDEN_DIM],
            w2,
            b2: [0.0; BASIS_COUNT],
            tau_raw,
            // softplus(0.5413) ≈ 1.0 so initial imm_scale ≈ 1.0.
            imm_scale_raw: 0.5413,
            feat_mean: [0.0; MOVE_FEAT_DIM],
            feat_inv_std: [1.0; MOVE_FEAT_DIM],
        }
    }

    /// Strictly positive immediate-gain calibration weight `w_imm > 0`.
    #[inline]
    #[must_use]
    pub fn imm_scale(&self) -> f32 {
        softplus(self.imm_scale_raw) + 1e-3
    }

    /// Pure immediate action-value term `imm_term(r) = imm_scale * imm_score(r)`.
    #[inline]
    #[must_use]
    pub fn imm_term(&self, mf: &MoveFeatures) -> f32 {
        self.imm_scale() * mf.imm_score
    }

    #[inline]
    fn normalize(&self, raw: &[f32; MOVE_FEAT_DIM]) -> [f32; MOVE_FEAT_DIM] {
        let mut out = [0.0f32; MOVE_FEAT_DIM];
        for i in 0..MOVE_FEAT_DIM {
            out[i] = ((raw[i] - self.feat_mean[i]) * self.feat_inv_std[i])
                .clamp(-NORM_CLAMP, NORM_CLAMP);
        }
        out
    }

    fn forward_cache(&self, mf: &MoveFeatures, budget: f32) -> ForwardCache {
        let imm_term = self.imm_term(mf);
        let inv_raw_cost = 1.0 / mf.raw_cost.max(1e-3);
        let x = self.normalize(&mf.x);
        let mut u_hid = [0.0f32; HIDDEN_DIM];
        for h in 0..HIDDEN_DIM {
            let mut acc = self.b1[h];
            for i in 0..MOVE_FEAT_DIM {
                acc += self.w1[h][i] * x[i];
            }
            u_hid[h] = acc.tanh();
        }

        let u_budget = if budget <= 0.0 {
            0.0
        } else {
            (1.0 + budget).ln() / B_LOG_REF
        };

        let inv_k = 1.0 / BASIS_COUNT as f32;
        let mut amp = [0.0f32; BASIS_COUNT];
        let mut tau = [0.0f32; BASIS_COUNT];
        let mut phi = [0.0f32; BASIS_COUNT];
        let mut enable_raw = 0.0f32;

        for k in 0..BASIS_COUNT {
            let mut acc = self.b2[k];
            for h in 0..HIDDEN_DIM {
                acc += self.w2[k][h] * u_hid[h];
            }
            amp[k] = acc * inv_k;
            tau[k] = softplus(self.tau_raw[k]) + 1e-3;
            phi[k] = hill_phi(u_budget, tau[k], BASIS_EXPONENTS[k]);
            enable_raw += amp[k] * phi[k];
        }

        // Exact boundary guarantee: when budget <= 0.0, enable_term is identically 0.0.
        // Scale by `1 / raw_cost` so `enable_raw` lives in shader-size-invariant
        // raw cost units matching `dot` before converting to fractional cost reduction.
        let enable_term = if budget <= 0.0 {
            0.0
        } else {
            enable_raw * inv_raw_cost
        };
        ForwardCache {
            q: imm_term + enable_term,
            enable_term,
            inv_raw_cost,
            x,
            u_hid,
            amp,
            tau,
            phi,
            u_budget,
        }
    }

    /// Signed budget-conditioned enabling head `enable_head_φ(x_r, B)`.
    /// Returns exact `0.0` for `budget <= 0.0`.
    #[must_use]
    pub fn enable_head(&self, mf: &MoveFeatures, budget: f32) -> f32 {
        self.forward_cache(mf, budget).enable_term
    }

    /// Predict action-value `Q_φ(E, r, B)` (higher = better rewrite).
    /// Returns exact `imm_term(r)` for `budget <= 0.0`.
    #[must_use]
    pub fn predict_q(&self, mf: &MoveFeatures, budget: f32) -> f32 {
        self.forward_cache(mf, budget).q
    }

    fn backprop_single(
        &self,
        mf: &MoveFeatures,
        c: &ForwardCache,
        d_q: f32,
        g: &mut ActionValueGrads,
    ) {
        g.imm_scale_raw += d_q * mf.imm_score * sigmoid(self.imm_scale_raw);

        if c.u_budget <= 0.0 {
            return;
        }
        let d_enable_raw = d_q * c.inv_raw_cost;
        let inv_k = 1.0 / BASIS_COUNT as f32;
        let mut du = [0.0f32; HIDDEN_DIM];
        for k in 0..BASIS_COUNT {
            let d_z2 = d_enable_raw * c.phi[k] * inv_k;
            g.b2[k] += d_z2;
            for h in 0..HIDDEN_DIM {
                g.w2[k][h] += d_z2 * c.u_hid[h];
                du[h] += d_z2 * self.w2[k][h];
            }
            let d_phi = hill_phi_dtau(c.u_budget, c.tau[k], BASIS_EXPONENTS[k]);
            let d_tau = sigmoid(self.tau_raw[k]);
            g.tau_raw[k] += d_enable_raw * c.amp[k] * d_phi * d_tau;
        }
        for h in 0..HIDDEN_DIM {
            let dpre = du[h] * (1.0 - c.u_hid[h] * c.u_hid[h]);
            g.b1[h] += dpre;
            for i in 0..MOVE_FEAT_DIM {
                g.w1[h][i] += dpre * c.x[i];
            }
        }
    }

    /// Compute combined matched-pair loss (advantage MSE + `|Δy|`-weighted
    /// pairwise logistic ranking loss) and accumulate exact analytical gradients
    /// scaled by `scale`.
    pub fn pair_loss_and_grads(
        &self,
        pair: &ForkPair,
        cfg: &PairLossConfig,
        scale: f32,
        grads: &mut ActionValueGrads,
    ) -> f32 {
        let ca = self.forward_cache(&pair.move_a, pair.budget);
        let cb = self.forward_cache(&pair.move_b, pair.budget);
        let dq = ca.q - cb.q;
        let dy = pair.delta_y;

        // 1. Relative-advantage regression: 0.5 * (ΔQ - Δy)^2
        let diff = dq - dy;
        let l_reg = 0.5 * diff * diff;
        let d_reg = diff;

        // 2. |Δy|-weighted pairwise logistic ranking loss (ties get weight 0)
        let w_rank = dy.abs();
        let (l_rank, d_rank) = if w_rank > 1e-9 {
            let s = dy.signum();
            let z = s * cfg.rank_beta * dq;
            let l = w_rank * softplus(-z);
            let d = -w_rank * s * cfg.rank_beta * sigmoid(-z);
            (l, d)
        } else {
            (0.0, 0.0)
        };

        let loss = cfg.reg_weight * l_reg + cfg.rank_weight * l_rank;
        let d_dq = (cfg.reg_weight * d_reg + cfg.rank_weight * d_rank) * scale;

        self.backprop_single(&pair.move_a, &ca, d_dq, grads);
        self.backprop_single(&pair.move_b, &cb, -d_dq, grads);
        loss
    }

    /// Evaluate mean matched-pair loss over `pairs` without mutating weights.
    #[must_use]
    pub fn mean_pair_loss(&self, pairs: &[ForkPair], cfg: &PairLossConfig) -> f32 {
        if pairs.is_empty() {
            return 0.0;
        }
        let mut dummy = ActionValueGrads::zeros();
        let sum: f32 = pairs
            .iter()
            .map(|p| self.pair_loss_and_grads(p, cfg, 0.0, &mut dummy))
            .sum();
        sum / pairs.len() as f32
    }

    pub fn as_flat_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.w1
            .iter_mut()
            .flatten()
            .chain(self.b1.iter_mut())
            .chain(self.w2.iter_mut().flatten())
            .chain(self.b2.iter_mut())
            .chain(self.tau_raw.iter_mut())
            .chain(std::iter::once(&mut self.imm_scale_raw))
    }

    /// Fit feature normalizers strictly on training pairs and optimize `Q_φ`
    /// with Adam over the combined matched-pair ranking + regression loss.
    pub fn fit(&mut self, pairs: &[ForkPair], cfg: ActionValueFitConfig) -> FitSummary {
        if pairs.is_empty() {
            return FitSummary {
                initial_loss: 0.0,
                final_loss: 0.0,
                train_pairs: 0,
            };
        }

        // Fit feature normalizers strictly on training move features.
        let n_moves = (pairs.len() * 2) as f32;
        let mut mean = [0.0f32; MOVE_FEAT_DIM];
        for p in pairs {
            for i in 0..MOVE_FEAT_DIM {
                mean[i] += p.move_a.x[i] + p.move_b.x[i];
            }
        }
        for v in &mut mean {
            *v /= n_moves;
        }
        let mut var = [0.0f32; MOVE_FEAT_DIM];
        for p in pairs {
            for i in 0..MOVE_FEAT_DIM {
                let da = p.move_a.x[i] - mean[i];
                let db = p.move_b.x[i] - mean[i];
                var[i] += da * da + db * db;
            }
        }
        let mut inv_std = [1.0f32; MOVE_FEAT_DIM];
        for i in 0..MOVE_FEAT_DIM {
            let std = (var[i] / n_moves).sqrt();
            inv_std[i] = if std > 1e-4 { 1.0 / std } else { 1.0 };
        }
        self.feat_mean = mean;
        self.feat_inv_std = inv_std;

        let initial_loss = self.mean_pair_loss(pairs, &cfg.loss);

        let p_len = self.as_flat_mut().count();
        let mut m_vec = vec![0.0f32; p_len];
        let mut v_vec = vec![0.0f32; p_len];
        let mut order: Vec<usize> = (0..pairs.len()).collect();
        let mut rng = Rng::new(cfg.seed);

        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let batch_size = cfg.batch_size.max(1);
        // Apply weight decay strictly to weight matrices (`w1`, `w2`), not biases/scales.
        let w1_end = HIDDEN_DIM * MOVE_FEAT_DIM;
        let b1_end = w1_end + HIDDEN_DIM;
        let w2_end = b1_end + BASIS_COUNT * HIDDEN_DIM;

        let mut step = 0i32;
        for _epoch in 0..cfg.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for chunk in order.chunks(batch_size) {
                step += 1;
                let mut grads = ActionValueGrads::zeros();
                let inv_bs = 1.0 / chunk.len() as f32;
                for &idx in chunk {
                    let _ = self.pair_loss_and_grads(&pairs[idx], &cfg.loss, inv_bs, &mut grads);
                }

                let b1_corr = 1.0 - beta1.powi(step);
                let b2_corr = 1.0 - beta2.powi(step);
                for (idx, (p, g_raw)) in self.as_flat_mut().zip(grads.flat_iter()).enumerate() {
                    let is_weight = idx < w1_end || (idx >= b1_end && idx < w2_end);
                    let wd = if is_weight { cfg.weight_decay } else { 0.0 };
                    let g = g_raw + wd * *p;
                    m_vec[idx] = beta1 * m_vec[idx] + (1.0 - beta1) * g;
                    v_vec[idx] = beta2 * v_vec[idx] + (1.0 - beta2) * g * g;
                    let m_hat = m_vec[idx] / b1_corr;
                    let v_hat = v_vec[idx] / b2_corr;
                    *p -= cfg.lr * m_hat / (v_hat.sqrt() + eps);
                }
            }
        }

        let final_loss = self.mean_pair_loss(pairs, &cfg.loss);
        FitSummary {
            initial_loss,
            final_loss,
            train_pairs: pairs.len(),
        }
    }
}

// ============================================================================
// 3. Forked-Rollout Self-Play Data Generator & Honest Fork Census
// ============================================================================

/// Configuration for [`collect_forked_rollouts`].
#[derive(Clone, Debug)]
pub struct RolloutConfig {
    /// Cumulative applications at which to capture e-graph snapshots for forking.
    pub snapshot_steps: Vec<usize>,
    /// Number of diverse candidate forks rolled out per snapshot.
    pub forks_per_snapshot: usize,
    /// Sorted remaining-budget horizons `B` to evaluate per fork (must include `0`).
    pub horizons: Vec<usize>,
    /// Applications committed per continuation round between horizons.
    pub rollout_step_size: usize,
    /// Deterministic RNG seed for selecting exploratory random forks.
    pub seed: u64,
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            snapshot_steps: vec![0, 8, 20],
            forks_per_snapshot: 6,
            horizons: DEFAULT_ROLLOUT_HORIZONS.to_vec(),
            rollout_step_size: 4,
            seed: 20_261_800,
        }
    }
}

/// Verified outcome of taking one candidate fork as move #1 and continuing
/// saturation up to `B_max` remaining applications.
#[derive(Clone, Debug)]
pub struct ForkOutcome {
    pub features: MoveFeatures,
    /// Verified neural circuit cost at each horizon `B` in `SnapshotRollout::horizons`.
    pub costs_by_horizon: Vec<f64>,
    /// Total continuation applications actually committed (up to `B_max`).
    pub continuation_commits: usize,
}

/// One e-graph snapshot and its `K` matched sibling fork rollouts.
#[derive(Clone, Debug)]
pub struct SnapshotRollout {
    pub shader_name: String,
    pub snapshot_step: usize,
    pub base_cost: f64,
    pub horizons: Vec<usize>,
    /// Index into `forks` of the fork with highest immediate `imm_score`
    /// (identical to Greedy `dot/mint`'s choice at this snapshot).
    pub greedy_fork_idx: usize,
    pub forks: Vec<ForkOutcome>,
}

/// Honest empirical census measuring whether non-greedy enabling moves
/// ("Rewrite B") actually exist in PixelFlow's e-graph.
#[derive(Clone, Debug)]
pub struct ForkCensus {
    pub total_snapshots: usize,
    pub total_forks: usize,
    /// Per horizon `(B, snapshots_with_any_non_greedy_win, snapshots_with_strict_flip, mean_win_adv_frac)`.
    /// - `any_non_greedy_win`: a non-greedy fork beats the greedy fork at `B` by `> tol`.
    /// - `strict_flip`: a fork that is strictly WORSE than greedy at `B = 0` (`cost(j,0) > cost(g,0) + tol`)
    ///   strictly BEATS greedy at `B` (`cost(j,B) < cost(g,B) - tol`).
    pub by_horizon: Vec<(usize, usize, usize, f64)>,
}

/// Compute an honest [`ForkCensus`] over collected [`SnapshotRollout`]s.
#[must_use]
pub fn compute_fork_census(snapshots: &[SnapshotRollout], tol: f64) -> ForkCensus {
    let total_snapshots = snapshots.len();
    let total_forks: usize = snapshots.iter().map(|s| s.forks.len()).sum();
    let Some(first) = snapshots.first() else {
        return ForkCensus {
            total_snapshots: 0,
            total_forks: 0,
            by_horizon: Vec::new(),
        };
    };

    let mut by_horizon = Vec::with_capacity(first.horizons.len());
    for (hi, &b) in first.horizons.iter().enumerate() {
        let mut any_wins = 0usize;
        let mut strict_flips = 0usize;
        let mut adv_sum = 0.0f64;

        for snap in snapshots {
            if snap.forks.len() < 2 || hi >= snap.horizons.len() {
                continue;
            }
            let g = &snap.forks[snap.greedy_fork_idx];
            let g_cost_0 = g.costs_by_horizon[0];
            let g_cost_b = g.costs_by_horizon[hi];
            let base = snap.base_cost.max(1e-9);

            let mut best_adv = 0.0f64;
            let mut has_any = false;
            let mut has_strict = false;
            for (fi, fork) in snap.forks.iter().enumerate() {
                if fi == snap.greedy_fork_idx {
                    continue;
                }
                let f_cost_0 = fork.costs_by_horizon[0];
                let f_cost_b = fork.costs_by_horizon[hi];
                if f_cost_b < g_cost_b - tol {
                    has_any = true;
                    let adv = (g_cost_b - f_cost_b) / base;
                    if adv > best_adv {
                        best_adv = adv;
                    }
                    if f_cost_0 > g_cost_0 + tol {
                        has_strict = true;
                    }
                }
            }
            if has_any {
                any_wins += 1;
                adv_sum += best_adv;
            }
            if has_strict {
                strict_flips += 1;
            }
        }
        let mean_adv = if any_wins > 0 {
            adv_sum / any_wins as f64
        } else {
            0.0
        };
        by_horizon.push((b, any_wins, strict_flips, mean_adv));
    }

    ForkCensus {
        total_snapshots,
        total_forks,
        by_horizon,
    }
}

/// Select `K` diverse candidate indices from a snapshot's proposed candidates:
/// - Top immediate-gain moves (`imm_score`)
/// - Top enabling/bridge probes (high sensitivity × structural delta, orthogonal
///   or non-positive immediate gain)
/// - Random remaining legal moves
fn select_diverse_fork_indices(
    cands: &[ProspectiveCandidate],
    feats: &[MoveFeatures],
    k: usize,
    rng: &mut Rng,
) -> Vec<usize> {
    let n = cands.len();
    if n <= k {
        return (0..n).collect();
    }

    let mut chosen = Vec::with_capacity(k);
    let mut used = vec![false; n];
    let mut used_targets: HashSet<(RuleIdx, ENodeId)> = HashSet::with_capacity(k);

    let try_add = |idx: usize,
                   chosen: &mut Vec<usize>,
                   used: &mut [bool],
                   used_targets: &mut HashSet<(RuleIdx, ENodeId)>|
     -> bool {
        if used[idx] {
            return false;
        }
        let key = (cands[idx].target.rule_idx, cands[idx].target.tag);
        if !used_targets.insert(key) {
            return false;
        }
        used[idx] = true;
        chosen.push(idx);
        true
    };

    // 1. Top immediate-gain candidates (highest imm_score).
    let mut by_imm: Vec<usize> = (0..n).collect();
    by_imm.sort_by(|&a, &b| {
        feats[b]
            .imm_score
            .total_cmp(&feats[a].imm_score)
            .then_with(|| cands[a].target.rule_idx.cmp(&cands[b].target.rule_idx))
            .then_with(|| cands[a].target.tag.cmp(&cands[b].target.tag))
    });
    let greedy_quota = (k / 3).max(1);
    for &idx in &by_imm {
        if chosen.len() >= greedy_quota {
            break;
        }
        try_add(idx, &mut chosen, &mut used, &mut used_targets);
    }

    // 2. Enabling / bridge candidates: large structural delta in high-sensitivity
    //    classes that are orthogonal or mildly negative immediately.
    let mut by_bridge: Vec<(f32, usize)> = (0..n)
        .map(|i| {
            let dh = feats[i].x[2]; // ln(1 + ||Δh||)
            let gn = feats[i].x[3]; // ln(1 + ||g||)
            let cos = feats[i].x[4]; // dot / (||g|| ||Δh||)
            let orth = 1.0 - cos.abs();
            // Favor high sensitivity × structural movement that is NOT already a pure greedy move.
            let non_greedy_bonus = if feats[i].imm_score <= 0.0 { 1.5 } else { 0.8 };
            let score = dh * gn * (0.3 + orth) * non_greedy_bonus;
            (score, i)
        })
        .collect();
    by_bridge.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let bridge_target = (chosen.len() + (k / 3).max(1)).min(k);
    for &(_, idx) in &by_bridge {
        if chosen.len() >= bridge_target {
            break;
        }
        try_add(idx, &mut chosen, &mut used, &mut used_targets);
    }

    // 3. Deterministic random legal moves for remaining slots.
    let mut rem: Vec<usize> = (0..n).filter(|&i| !used[i]).collect();
    for i in (1..rem.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        rem.swap(i, j);
    }
    for idx in rem {
        if chosen.len() >= k {
            break;
        }
        try_add(idx, &mut chosen, &mut used, &mut used_targets);
    }

    chosen
}

/// Clone an e-graph snapshot into a fresh [`Saturation`] runner sharing the
/// exact production rule set (zero shared mutable state across sibling forks).
fn clone_saturation(egraph: &EGraph, shape: LatticeShape) -> Saturation {
    let opt = Optimizer::production().for_lattice(shape);
    let mut sat = Saturation::over(opt.rule_set().clone()).without_journal();
    *sat = egraph.clone();
    sat
}

/// Execute one single-fork rollout starting from a cloned snapshot:
/// apply `first_target` as move #1, then continue with `continuation_policy`
/// (`Fixed75_25` for initial rollouts, or `ActionValue(&model)` for on-policy
/// self-play!) up to `B_max`, recording the verified cost at every horizon in
/// `horizons`.
#[allow(clippy::too_many_arguments)]
fn run_single_fork(
    snapshot_egraph: &EGraph,
    root_class: EClassId,
    preserved_witness: &[(EClassId, ENodeId, ENode)],
    uniforms: &[pixelflow_ir::arena::UniformDecl],
    applied_targets: &HashSet<(RuleIdx, ENodeId)>,
    first_target: RewriteTarget,
    first_features: MoveFeatures,
    shape: LatticeShape,
    ce: &CircuitMatrixCircuitEval<'_>,
    horizons: &[usize],
    rollout_step_size: usize,
    continuation_policy: BudgetedPolicy<'_>,
) -> Result<Option<ForkOutcome>, GlobalRefinementError> {
    let mut fork_eg = clone_saturation(snapshot_egraph, shape);
    let mut fork_applied = applied_targets.clone();
    let mut fork_pos = IncumbentPosition::from_preserved_witness(
        fork_eg.graph(),
        root_class,
        preserved_witness,
        uniforms.to_vec(),
        ce,
    )?;

    // Move #1: apply the fork candidate itself.
    let first_key = (first_target.rule_idx, first_target.tag);
    if !fork_applied.insert(first_key) {
        return Ok(None);
    }
    if !fork_eg.apply_single_rule(
        first_target.rule_idx,
        first_target.class_id,
        first_target.tag,
    ) {
        return Ok(None);
    }
    fork_pos.reconcile_after_expansion(fork_eg.graph(), root_class, ce)?;

    let global_cfg = GlobalRefinementConfig {
        max_passes: 1,
        refresh_mode: RefreshMode::Incremental,
        screening: ScreeningPolicy::Gradient,
        split_rejected_batch: true,
        accept_tol: 1e-6,
    };
    let mut backend = ScreeningBackend::Scalar;
    let mut passes = Vec::new();
    let mut round_idx = 0usize;

    let run_extract = |pos: &mut IncumbentPosition<'_>,
                       backend: &mut ScreeningBackend<'_>,
                       passes: &mut Vec<_>,
                       round: usize| {
        let mut visited = HashSet::new();
        visited.insert(pos.sigma().to_vec());
        let mut stop = StopReason::MaxPasses;
        let _ = pos.global_pass(
            ce,
            &global_cfg,
            backend,
            &mut visited,
            round,
            passes,
            &mut stop,
        );
    };

    run_extract(&mut fork_pos, &mut backend, &mut passes, round_idx);
    round_idx += 1;

    let mut costs_by_horizon = vec![0.0f64; horizons.len()];
    let mut commits = 0usize;
    let mut quiescent = false;
    let step_size = rollout_step_size.max(1);
    let b_max = horizons.last().copied().unwrap_or(0);

    for (hi, &target_b) in horizons.iter().enumerate() {
        while commits < target_b && !quiescent {
            let need = target_b - commits;
            let chunk = step_size.min(need);
            let expanded = match continuation_policy {
                BudgetedPolicy::Fixed75_25 => {
                    let cfg = InterleavedConfig {
                        max_rounds: 1,
                        commit_per_round: chunk,
                        max_commits: target_b,
                        refresh_mode: RefreshMode::Incremental,
                        screening: ScreeningPolicy::Gradient,
                        split_rejected_batch: true,
                        accept_tol: 1e-6,
                    };
                    fork_pos.expand_with_budget(
                        &mut fork_eg,
                        ce,
                        &cfg,
                        &mut backend,
                        &mut fork_applied,
                        round_idx,
                        &mut commits,
                    )
                }
                BudgetedPolicy::Greedy | BudgetedPolicy::ActionValue(_) => {
                    let (cands, frontier) = fork_pos.propose_candidates_with_frontier(
                        &fork_eg,
                        ce,
                        &fork_applied,
                        &mut backend,
                        round_idx as u64,
                    );
                    if cands.is_empty() {
                        false
                    } else {
                        let feats: Vec<MoveFeatures> = cands
                            .iter()
                            .map(|c| MoveFeatures::from_candidate(c, &frontier))
                            .collect();
                        let rem_for_q = b_max.saturating_sub(commits);
                        let order = select_round_order(
                            &cands,
                            &feats,
                            continuation_policy,
                            chunk,
                            rem_for_q,
                        );
                        let mut committed_now = 0usize;
                        for idx in order {
                            if committed_now >= chunk || commits >= target_b {
                                break;
                            }
                            let t = cands[idx].target;
                            let key = (t.rule_idx, t.tag);
                            if fork_applied.insert(key)
                                && fork_eg.apply_single_rule(t.rule_idx, t.class_id, t.tag)
                            {
                                commits += 1;
                                committed_now += 1;
                            }
                        }
                        committed_now > 0
                    }
                }
            };
            if expanded {
                fork_pos.reconcile_after_expansion(fork_eg.graph(), root_class, ce)?;
                run_extract(&mut fork_pos, &mut backend, &mut passes, round_idx);
            } else {
                quiescent = true;
            }
            round_idx += 1;
        }
        costs_by_horizon[hi] = fork_pos.current_cost();
    }

    Ok(Some(ForkOutcome {
        features: first_features,
        costs_by_horizon,
        continuation_commits: commits,
    }))
}

/// Collect forked-rollout self-play snapshots on a single shader kernel using
/// the base `expand_with_budget` (`Fixed75_25`) continuation policy.
pub fn collect_forked_rollouts(
    shader_name: &str,
    program: ProgramSpec<'_>,
    ce: &CircuitMatrixCircuitEval<'_>,
    cfg: &RolloutConfig,
) -> Result<Vec<SnapshotRollout>, GlobalRefinementError> {
    collect_forked_rollouts_with_policy(shader_name, program, ce, BudgetedPolicy::Fixed75_25, cfg)
}

/// Collect forked-rollout self-play snapshots under an explicit continuation
/// [`BudgetedPolicy`] (e.g. `Fixed75_25`, `Greedy`, or `ActionValue(&model)`
/// for on-policy self-play iteration).
pub fn collect_forked_rollouts_with_policy(
    shader_name: &str,
    program: ProgramSpec<'_>,
    ce: &CircuitMatrixCircuitEval<'_>,
    continuation_policy: BudgetedPolicy<'_>,
    cfg: &RolloutConfig,
) -> Result<Vec<SnapshotRollout>, GlobalRefinementError> {
    let ProgramSpec {
        arena: orig_arena,
        root: orig_root,
        shape,
    } = program;
    let opt = Optimizer::production().for_lattice(shape);
    let mut eg = opt.egraph();
    let witness = insert_with_witness(orig_arena.term(orig_root), &mut eg, Vocabulary::Runtime)?;
    let root_class = witness.root;
    let uniforms = orig_arena.uniforms().to_vec();

    let mut pos = IncumbentPosition::new_interleaved(eg.graph(), &witness, uniforms.clone(), ce)?;
    let mut applied_targets: HashSet<(RuleIdx, ENodeId)> = HashSet::new();
    let mut backend = ScreeningBackend::Scalar;
    let mut rng = Rng::new(cfg.seed);

    let mut steps = cfg.snapshot_steps.clone();
    steps.sort_unstable();
    steps.dedup();

    let mut horizons = cfg.horizons.clone();
    if !horizons.contains(&0) {
        horizons.insert(0, 0);
    }
    horizons.sort_unstable();
    horizons.dedup();

    let global_cfg = GlobalRefinementConfig {
        max_passes: 1,
        refresh_mode: RefreshMode::Incremental,
        screening: ScreeningPolicy::Gradient,
        split_rejected_batch: true,
        accept_tol: 1e-6,
    };

    let mut snapshots = Vec::new();
    let mut total_commits = 0usize;
    let mut round_idx = 0usize;
    let mut passes = Vec::new();

    for target_step in steps {
        // Advance the trunk episode up to `target_step` applications.
        while total_commits < target_step {
            let step_chunk = cfg
                .rollout_step_size
                .max(1)
                .min(target_step - total_commits);
            let step_cfg = InterleavedConfig {
                max_rounds: 1,
                commit_per_round: step_chunk,
                max_commits: target_step,
                refresh_mode: RefreshMode::Incremental,
                screening: ScreeningPolicy::Gradient,
                split_rejected_batch: true,
                accept_tol: 1e-6,
            };
            let expanded = pos.expand_with_budget(
                &mut eg,
                ce,
                &step_cfg,
                &mut backend,
                &mut applied_targets,
                round_idx,
                &mut total_commits,
            );
            if !expanded {
                break;
            }
            pos.reconcile_after_expansion(eg.graph(), root_class, ce)?;
            let mut visited = HashSet::new();
            visited.insert(pos.sigma().to_vec());
            let mut stop = StopReason::MaxPasses;
            let _ = pos.global_pass(
                ce,
                &global_cfg,
                &mut backend,
                &mut visited,
                round_idx,
                &mut passes,
                &mut stop,
            );
            round_idx += 1;
        }

        // Propose candidate rewrites at this snapshot.
        let (cands, frontier) = pos.propose_candidates_with_frontier(
            &eg,
            ce,
            &applied_targets,
            &mut backend,
            round_idx as u64,
        );
        if cands.len() < 2 {
            break;
        }
        let feats: Vec<MoveFeatures> = cands
            .iter()
            .map(|c| MoveFeatures::from_candidate(c, &frontier))
            .collect();
        let chosen_indices =
            select_diverse_fork_indices(&cands, &feats, cfg.forks_per_snapshot, &mut rng);
        if chosen_indices.len() < 2 {
            continue;
        }

        let snap_egraph = eg.graph().clone();
        let snap_preserved = pos.preserved_witness().to_vec();
        let base_cost = pos.current_cost();

        let mut forks = Vec::with_capacity(chosen_indices.len());
        for &idx in &chosen_indices {
            // Counterfactual sibling exclusion: each fork commits `idx` INSTEAD OF
            // its K-1 sibling alternatives so non-greedy forks cannot free-ride on
            // the greedy move at continuation step 1, while 100% of newly minted
            // downstream unlocked rewrites remain available.
            let mut fork_applied_init = applied_targets.clone();
            for &other in &chosen_indices {
                if other != idx {
                    let ot = cands[other].target;
                    fork_applied_init.insert((ot.rule_idx, ot.tag));
                }
            }
            if let Some(outcome) = run_single_fork(
                &snap_egraph,
                root_class,
                &snap_preserved,
                &uniforms,
                &fork_applied_init,
                cands[idx].target,
                feats[idx],
                shape,
                ce,
                &horizons,
                cfg.rollout_step_size,
                continuation_policy,
            )? {
                forks.push(outcome);
            }
        }
        if forks.len() < 2 {
            continue;
        }

        // Identify the greedy fork (highest immediate gain per minted node).
        let greedy_fork_idx = forks
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.features.imm_score.total_cmp(&b.features.imm_score))
            .map_or(0, |(i, _)| i);

        snapshots.push(SnapshotRollout {
            shader_name: shader_name.to_string(),
            snapshot_step: total_commits,
            base_cost,
            horizons: horizons.clone(),
            greedy_fork_idx,
            forks,
        });
    }

    Ok(snapshots)
}

/// Convert sibling forks from each snapshot into matched supervision pairs
/// `(r_j, r_k, B) -> Δy_{j,k}(B) = (cost(k, B) - cost(j, B)) / base_cost`.
#[must_use]
pub fn build_matched_pairs(snapshots: &[SnapshotRollout]) -> Vec<ForkPair> {
    let mut pairs = Vec::new();
    for snap in snapshots {
        let base = snap.base_cost.max(1e-9);
        let k = snap.forks.len();
        for (hi, &b) in snap.horizons.iter().enumerate() {
            for i in 0..k {
                for j in (i + 1)..k {
                    let ci = snap.forks[i].costs_by_horizon[hi];
                    let cj = snap.forks[j].costs_by_horizon[hi];
                    let delta_y = ((cj - ci) / base) as f32;
                    pairs.push(ForkPair {
                        move_a: snap.forks[i].features,
                        move_b: snap.forks[j].features,
                        budget: b as f32,
                        delta_y,
                    });
                }
            }
        }
    }
    pairs
}

/// Evaluate pairwise ranking accuracy (on non-tied pairs `|Δy| > tol`) and
/// advantage MAE at a specific horizon `B`.
#[must_use]
pub fn evaluate_pairs_at_horizon(
    model: &ActionValueModel,
    pairs: &[ForkPair],
    budget: f32,
    tol: f32,
) -> (usize, usize, f64, f64) {
    let mut total = 0usize;
    let mut non_tied = 0usize;
    let mut correct = 0usize;
    let mut abs_err_sum = 0.0f64;

    for p in pairs {
        if (p.budget - budget).abs() > 0.5 {
            continue;
        }
        total += 1;
        let dq = model.predict_q(&p.move_a, p.budget) - model.predict_q(&p.move_b, p.budget);
        abs_err_sum += f64::from((dq - p.delta_y).abs());
        if p.delta_y.abs() > tol {
            non_tied += 1;
            if (dq > 0.0 && p.delta_y > 0.0) || (dq < 0.0 && p.delta_y < 0.0) {
                correct += 1;
            }
        }
    }
    let acc = if non_tied > 0 {
        correct as f64 / non_tied as f64
    } else {
        0.0
    };
    let mae = if total > 0 {
        abs_err_sum / total as f64
    } else {
        0.0
    };
    (total, non_tied, acc, mae)
}

// ============================================================================
// 4. Budget-Conditioned Policy Integration (Strictly Deterministic Stopping)
// ============================================================================

/// Strictly deterministic termination reason (never early-stops).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetStopReason {
    /// Reached the caller's exact hard application budget `total_commits == total_budget`.
    BudgetExhausted,
    /// Reached saturation quiescence (no applicable unapplied rewrites remain).
    Quiescence,
}

/// Rewrite selection policy sharing the exact same budgeted loop.
#[derive(Clone, Copy)]
pub enum BudgetedPolicy<'a> {
    /// Budget-blind Greedy: highest immediate gain per minted node (`-dot / (raw_cost * minted)`).
    Greedy,
    /// Budget-blind Exp 13 fixed 75/25 exploit/explore split.
    Fixed75_25,
    /// Learned budget-conditioned action-value policy `Q_φ(E, r, remaining_budget)`.
    ActionValue(&'a ActionValueModel),
}

/// Configuration for [`run_budgeted_optimizer`] / [`run_q_guided_budgeted_optimizer`].
#[derive(Clone, Copy, Debug)]
pub struct BudgetedRunConfig {
    /// Hard deterministic application budget supplied by the caller.
    pub total_budget: usize,
    /// Maximum rewrite applications committed per expansion round before
    /// reconciling and running `global_pass`.
    pub commit_per_round: usize,
    pub refresh_mode: RefreshMode,
    pub split_rejected_batch: bool,
    pub accept_tol: f64,
}

impl BudgetedRunConfig {
    #[must_use]
    pub fn with_budget(total_budget: usize) -> Self {
        Self {
            total_budget,
            commit_per_round: 4,
            refresh_mode: RefreshMode::Incremental,
            split_rejected_batch: true,
            accept_tol: 1e-6,
        }
    }
}

/// Output of [`run_budgeted_optimizer`] / [`run_q_guided_budgeted_optimizer`].
#[derive(Clone, Debug)]
pub struct BudgetedRunResult {
    pub final_circuit: Circuit,
    pub final_classes: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub total_commits: usize,
    pub stop_reason: BudgetStopReason,
    pub counters: RunCounters,
    /// Expansion rounds with at least 2 candidate rewrites.
    pub decision_rounds: usize,
    /// Rounds where this policy's #1 ranked candidate differed from Greedy's #1.
    pub top1_flips_from_greedy: usize,
    /// Committed moves that fell outside Greedy's top-`round_cap` set.
    pub selected_non_greedy_moves: usize,
    pub total_us: f64,
}

impl BudgetedRunResult {
    /// Materialize the winning circuit ONCE at the outer output boundary.
    pub fn try_materialize_once(&mut self) -> Result<(ExprArena, ExprId), GlobalRefinementError> {
        let out = self.final_circuit.try_to_arena()?;
        self.counters.materializations += 1;
        Ok(out)
    }
}

/// Rank candidate indices under `policy` for a round of up to `round_cap`
/// commits when `remaining_budget` applications remain before this round.
///
/// For [`BudgetedPolicy::ActionValue`], each slot `slot in 0..round_cap` is
/// chosen using the exact remaining budget after that slot
/// (`remaining_budget.saturating_sub(slot + 1)`), so the final application of
/// any budget is ALWAYS scored at exact `B = 0` (`imm_term`).
fn select_round_order(
    cands: &[ProspectiveCandidate],
    feats: &[MoveFeatures],
    policy: BudgetedPolicy<'_>,
    round_cap: usize,
    remaining_budget: usize,
) -> Vec<usize> {
    let n = cands.len();
    let cmp_tie = |a: usize, b: usize| {
        cands[a]
            .target
            .rule_idx
            .cmp(&cands[b].target.rule_idx)
            .then_with(|| cands[a].target.tag.cmp(&cands[b].target.tag))
    };

    match policy {
        BudgetedPolicy::Greedy => {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                feats[b]
                    .imm_score
                    .total_cmp(&feats[a].imm_score)
                    .then_with(|| cmp_tie(a, b))
            });
            order
        }
        BudgetedPolicy::Fixed75_25 => {
            let mut by_gain: Vec<usize> = (0..n).collect();
            by_gain.sort_by(|&a, &b| {
                feats[b]
                    .imm_score
                    .total_cmp(&feats[a].imm_score)
                    .then_with(|| cmp_tie(a, b))
            });
            let mut by_sens: Vec<usize> = (0..n).collect();
            by_sens.sort_by(|&a, &b| {
                // `x[3]` is `ln(1 + ||g||_2)`, monotonically equivalent to `||g||_2`.
                feats[b].x[3]
                    .total_cmp(&feats[a].x[3])
                    .then_with(|| cmp_tie(a, b))
            });
            let exploit_quota = (round_cap * 3) / 4;
            let explore_quota = round_cap.saturating_sub(exploit_quota);
            let mut order = Vec::with_capacity(n);
            let mut seen = vec![false; n];
            for &idx in by_gain.iter().take(exploit_quota) {
                if !seen[idx] {
                    seen[idx] = true;
                    order.push(idx);
                }
            }
            let mut added_explore = 0usize;
            for &idx in &by_sens {
                if added_explore >= explore_quota {
                    break;
                }
                if !seen[idx] {
                    seen[idx] = true;
                    order.push(idx);
                    added_explore += 1;
                }
            }
            for &idx in &by_gain {
                if !seen[idx] {
                    seen[idx] = true;
                    order.push(idx);
                }
            }
            order
        }
        BudgetedPolicy::ActionValue(model) => {
            let mut order = Vec::with_capacity(n);
            let mut picked = vec![false; n];
            let picks = round_cap.min(n);
            for slot in 0..picks {
                let rem_after = remaining_budget.saturating_sub(slot + 1) as f32;
                let best = (0..n)
                    .filter(|&i| !picked[i])
                    .max_by(|&a, &b| {
                        let qa = model.predict_q(&feats[a], rem_after);
                        let qb = model.predict_q(&feats[b], rem_after);
                        qa.total_cmp(&qb).then_with(|| cmp_tie(b, a))
                    })
                    .unwrap();
                picked[best] = true;
                order.push(best);
            }
            let rem_tail = remaining_budget.saturating_sub(picks) as f32;
            let mut rest: Vec<usize> = (0..n).filter(|&i| !picked[i]).collect();
            rest.sort_by(|&a, &b| {
                let qa = model.predict_q(&feats[a], rem_tail);
                let qb = model.predict_q(&feats[b], rem_tail);
                qb.total_cmp(&qa).then_with(|| cmp_tie(a, b))
            });
            order.extend(rest);
            order
        }
    }
}

/// Run the shared deterministic budgeted optimizer under any [`BudgetedPolicy`].
///
/// Termination is strictly deterministic: stops ONLY when
/// `total_commits == cfg.total_budget` or quiescence is reached.
pub fn run_budgeted_optimizer(
    program: ProgramSpec<'_>,
    ce: &CircuitMatrixCircuitEval<'_>,
    policy: BudgetedPolicy<'_>,
    cfg: BudgetedRunConfig,
    screener: Option<&mut SelfHostedMoveScreener>,
) -> Result<BudgetedRunResult, GlobalRefinementError> {
    let ProgramSpec {
        arena: orig_arena,
        root: orig_root,
        shape,
    } = program;
    let t_total = Instant::now();
    let opt = Optimizer::production().for_lattice(shape);
    let mut eg = opt.egraph();
    let witness = insert_with_witness(orig_arena.term(orig_root), &mut eg, Vocabulary::Runtime)?;
    let root_class = witness.root;

    let mut pos = IncumbentPosition::new_interleaved(
        eg.graph(),
        &witness,
        orig_arena.uniforms().to_vec(),
        ce,
    )?;
    let mut backend = ScreeningBackend::from(screener);
    let mut applied_targets: HashSet<(RuleIdx, ENodeId)> = HashSet::new();
    let mut total_commits = 0usize;
    let mut round_idx = 0usize;
    let mut passes = Vec::new();
    let mut decision_rounds = 0usize;
    let mut top1_flips_from_greedy = 0usize;
    let mut selected_non_greedy_moves = 0usize;

    let global_cfg = GlobalRefinementConfig {
        max_passes: 1,
        refresh_mode: cfg.refresh_mode,
        screening: ScreeningPolicy::Gradient,
        split_rejected_batch: cfg.split_rejected_batch,
        accept_tol: cfg.accept_tol,
    };

    let mut stop_reason = if cfg.total_budget == 0 {
        BudgetStopReason::BudgetExhausted
    } else {
        BudgetStopReason::Quiescence
    };

    while total_commits < cfg.total_budget {
        let remaining = cfg.total_budget - total_commits;
        let round_cap = cfg.commit_per_round.max(1).min(remaining);

        let (cands, frontier) = pos.propose_candidates_with_frontier(
            &eg,
            ce,
            &applied_targets,
            &mut backend,
            round_idx as u64,
        );
        if cands.is_empty() {
            stop_reason = BudgetStopReason::Quiescence;
            break;
        }

        let feats: Vec<MoveFeatures> = cands
            .iter()
            .map(|c| MoveFeatures::from_candidate(c, &frontier))
            .collect();

        // Compute Greedy reference ranking for honest flip accounting.
        let greedy_order =
            select_round_order(&cands, &feats, BudgetedPolicy::Greedy, round_cap, remaining);
        let policy_order = select_round_order(&cands, &feats, policy, round_cap, remaining);

        if cands.len() >= 2 {
            decision_rounds += 1;
            let g0 = cands[greedy_order[0]].target;
            let p0 = cands[policy_order[0]].target;
            if (g0.rule_idx, g0.tag) != (p0.rule_idx, p0.tag) {
                top1_flips_from_greedy += 1;
            }
        }
        let greedy_top_set: HashSet<(RuleIdx, ENodeId)> = greedy_order
            .iter()
            .take(round_cap)
            .map(|&i| (cands[i].target.rule_idx, cands[i].target.tag))
            .collect();

        let mut committed_this_round = 0usize;
        for idx in policy_order {
            if committed_this_round >= round_cap || total_commits >= cfg.total_budget {
                break;
            }
            let t = cands[idx].target;
            let key = (t.rule_idx, t.tag);
            if applied_targets.insert(key) {
                if eg.apply_single_rule(t.rule_idx, t.class_id, t.tag) {
                    total_commits += 1;
                    committed_this_round += 1;
                    pos.counters_mut().rewrites_committed += 1;
                    if !greedy_top_set.contains(&key) {
                        selected_non_greedy_moves += 1;
                    }
                } else {
                    pos.counters_mut().rewrites_failed_apply += 1;
                }
            }
        }

        if committed_this_round == 0 {
            stop_reason = BudgetStopReason::Quiescence;
            break;
        }

        pos.reconcile_after_expansion(eg.graph(), root_class, ce)?;
        let mut round_visited = HashSet::new();
        round_visited.insert(pos.sigma().to_vec());
        let mut round_stop = StopReason::MaxPasses;
        let _ = pos.global_pass(
            ce,
            &global_cfg,
            &mut backend,
            &mut round_visited,
            round_idx,
            &mut passes,
            &mut round_stop,
        );
        round_idx += 1;

        if total_commits >= cfg.total_budget {
            stop_reason = BudgetStopReason::BudgetExhausted;
            break;
        }
    }

    let initial_cost = pos.initial_cost();
    let final_cost = pos.current_cost();
    let counters = pos.counters();
    let final_classes = eg.graph().num_classes();
    Ok(BudgetedRunResult {
        final_circuit: pos.into_circuit(),
        final_classes,
        initial_cost,
        final_cost,
        total_commits,
        stop_reason,
        counters,
        decision_rounds,
        top1_flips_from_greedy,
        selected_non_greedy_moves,
        total_us: t_total.elapsed().as_nanos() as f64 / 1000.0,
    })
}

/// Budget-conditioned optimizer guided by a learned [`ActionValueModel`]
/// `Q_φ(E, r, B)` with strictly deterministic termination.
pub fn run_q_guided_budgeted_optimizer(
    program: ProgramSpec<'_>,
    ce: &CircuitMatrixCircuitEval<'_>,
    model: &ActionValueModel,
    cfg: BudgetedRunConfig,
    screener: Option<&mut SelfHostedMoveScreener>,
) -> Result<BudgetedRunResult, GlobalRefinementError> {
    run_budgeted_optimizer(
        program,
        ce,
        BudgetedPolicy::ActionValue(model),
        cfg,
        screener,
    )
}

// ============================================================================
// 5. Verification Gates
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factor_pgo::{CircuitMatrixEvaluator, KernelSummaryCache, OpVocab};
    use pixelflow_ir::OpKind;

    fn synthetic_move(imm_score: f32, tag_signal: f32, noise: f32) -> MoveFeatures {
        let mut x = [0.0f32; MOVE_FEAT_DIM];
        x[0] = imm_score;
        x[1] = (1.0 + 1.0f32).ln();
        x[2] = 0.5 + 0.8 * tag_signal;
        x[3] = 0.6 + 0.7 * tag_signal;
        x[4] = if tag_signal > 0.5 { -0.2 } else { -0.9 };
        let off_alt = 5;
        let off_dh = off_alt + MOVE_EMBED_SLICE;
        let off_g = off_dh + MOVE_EMBED_SLICE;
        let off_ctx = off_g + MOVE_EMBED_SLICE;
        for d in 0..MOVE_EMBED_SLICE {
            x[off_alt + d] = (d as f32 * 0.37 + tag_signal * 1.7 + noise).sin();
            x[off_dh + d] = (d as f32 * 0.53 + tag_signal * 2.1 - noise).cos();
            x[off_g + d] = (d as f32 * 0.29 - tag_signal * 1.3).sin();
        }
        x[off_ctx] = 3.0;
        x[off_ctx + 1] = 4.0;
        x[off_ctx + 2] = 2.5;
        x[off_ctx + 3] = 3.5;
        MoveFeatures {
            x,
            imm_score,
            raw_dot: -imm_score * 10.0,
            raw_cost: 10.0,
            minted_nodes: 1,
        }
    }

    #[test]
    fn gate1_zero_budget_identity() {
        for seed in [1u64, 42, 999, 2026] {
            let mut model = ActionValueModel::new(seed);
            // Perturb biases and weights arbitrarily to ensure zero-budget law
            // holds by construction, never by small-weight accident.
            model.b2 = [3.5, -4.2, 1.9, -2.7, 5.1, -0.8];
            model.imm_scale_raw = -0.3 + seed as f32 * 0.001;
            for trial in 0..8 {
                let mf = synthetic_move(
                    (trial as f32 - 3.5) * 0.13,
                    (trial % 2) as f32,
                    trial as f32 * 0.11,
                );
                assert_eq!(model.enable_head(&mf, 0.0), 0.0);
                assert_eq!(model.enable_head(&mf, -5.0), 0.0);
                assert_eq!(
                    model.predict_q(&mf, 0.0).to_bits(),
                    model.imm_term(&mf).to_bits(),
                    "Q(E, r, 0) must equal imm_term(r) identically"
                );
                // Strictly positive imm_scale preserves ordering at B = 0.
                assert!(model.imm_scale() > 0.0);
            }
        }
    }

    #[test]
    fn gate2_analytical_gradcheck() {
        let mut model = ActionValueModel::new(1337);
        model.b2 = [0.4, -0.3, 0.2, -0.5, 0.6, -0.1];
        model.imm_scale_raw = 0.35;
        // Scale up `w2` slightly so every `w1` entry has gradient well above f32 finite-diff noise.
        for row in &mut model.w2 {
            for v in row {
                *v *= 2.5;
            }
        }

        let pairs = vec![
            ForkPair {
                move_a: synthetic_move(0.25, 0.0, 0.1),
                move_b: synthetic_move(-0.15, 1.0, -0.2),
                budget: 0.0,
                delta_y: 0.45,
            },
            ForkPair {
                move_a: synthetic_move(0.20, 0.0, 0.3),
                move_b: synthetic_move(-0.10, 1.0, 0.2),
                budget: 4.0,
                delta_y: 0.12,
            },
            ForkPair {
                move_a: synthetic_move(0.15, 0.0, -0.1),
                move_b: synthetic_move(-0.08, 1.0, 0.4),
                budget: 16.0,
                delta_y: -0.35,
            },
            ForkPair {
                move_a: synthetic_move(0.18, 0.0, 0.25),
                move_b: synthetic_move(-0.12, 1.0, -0.15),
                budget: 48.0,
                delta_y: -0.60,
            },
        ];
        let loss_cfg = PairLossConfig {
            reg_weight: 1.0,
            rank_weight: 0.25,
            rank_beta: 4.0,
        };

        let mut grads = ActionValueGrads::zeros();
        let inv_n = 1.0 / pairs.len() as f32;
        for p in &pairs {
            let _ = model.pair_loss_and_grads(p, &loss_cfg, inv_n, &mut grads);
        }
        let analytical: Vec<f32> = grads.flat_iter().collect();

        // Optimal central finite-difference step for f32 is ~(eps_mach)^(1/3) ≈ 5e-3.
        let eps = 5e-3f32;
        let p_len = analytical.len();
        let mut max_rel = 0.0f32;

        #[allow(clippy::needless_range_loop)]
        for idx in 0..p_len {
            let orig = *model.as_flat_mut().nth(idx).unwrap();
            *model.as_flat_mut().nth(idx).unwrap() = orig + eps;
            let lp = model.mean_pair_loss(&pairs, &loss_cfg);
            *model.as_flat_mut().nth(idx).unwrap() = orig - eps;
            let lm = model.mean_pair_loss(&pairs, &loss_cfg);
            *model.as_flat_mut().nth(idx).unwrap() = orig;

            let fd = (lp - lm) / (2.0 * eps);
            let an = analytical[idx];
            let abs_err = (an - fd).abs();
            let denom = an.abs().max(fd.abs()).max(1e-2);
            let rel_err = abs_err / denom;
            max_rel = max_rel.max(rel_err);
            assert!(
                rel_err < 1e-3,
                "param {idx}: analytical={an:.6e} fd={fd:.6e} rel_err={rel_err:.6e}"
            );
        }
        assert!(max_rel < 1e-3);
    }

    #[test]
    fn gate3_synthetic_preference_flip() {
        // Synthetic Rewrite A: +5% now (B=0), +6% at B=64.
        // Synthetic Rewrite B: -2% now (B=0), +20% at B=64.
        let mut train_pairs = Vec::new();
        for s in 0..40 {
            let noise_a = (s as f32 * 0.17).sin() * 0.08;
            let noise_b = (s as f32 * 0.23).cos() * 0.08;
            let move_a = synthetic_move(0.05, 0.0, noise_a);
            let move_b = synthetic_move(-0.02, 1.0, noise_b);

            // At B=0: A gains +0.05, B loses -0.02 => Δy(A vs B) = +0.07
            train_pairs.push(ForkPair {
                move_a,
                move_b,
                budget: 0.0,
                delta_y: 0.07,
            });
            // At B=8: A gains +0.055, B gains +0.04 => Δy(A vs B) = +0.015
            train_pairs.push(ForkPair {
                move_a,
                move_b,
                budget: 8.0,
                delta_y: 0.015,
            });
            // At B=64: A gains +0.06, B gains +0.20 => Δy(A vs B) = -0.14
            train_pairs.push(ForkPair {
                move_a,
                move_b,
                budget: 64.0,
                delta_y: -0.14,
            });
        }

        let mut model = ActionValueModel::new(2026);
        let summary = model.fit(
            &train_pairs,
            ActionValueFitConfig {
                epochs: 350,
                lr: 0.015,
                weight_decay: 1e-4,
                batch_size: 24,
                seed: 777,
                loss: PairLossConfig::default(),
            },
        );
        assert!(summary.final_loss < summary.initial_loss * 0.1);

        // Test on 20 unseen synthetic instances: 100% prefer A at B=0, 100% flip to B at B=64!
        let mut ok_0 = 0usize;
        let mut ok_64 = 0usize;
        for t in 100..120 {
            let move_a = synthetic_move(0.05, 0.0, (t as f32 * 0.19).sin() * 0.08);
            let move_b = synthetic_move(-0.02, 1.0, (t as f32 * 0.31).cos() * 0.08);

            let qa_0 = model.predict_q(&move_a, 0.0);
            let qb_0 = model.predict_q(&move_b, 0.0);
            if qa_0 > qb_0 {
                ok_0 += 1;
            }

            let qa_64 = model.predict_q(&move_a, 64.0);
            let qb_64 = model.predict_q(&move_b, 64.0);
            if qb_64 > qa_64 {
                ok_64 += 1;
            }
        }
        assert_eq!(
            ok_0, 20,
            "must prefer Rewrite A at B=0 on 100% of test cases"
        );
        assert_eq!(
            ok_64, 20,
            "must flip to prefer Rewrite B at B=64 on 100% of test cases"
        );
    }

    #[test]
    fn gate4_forked_rollout_smoke() {
        let vocab = OpVocab::build();
        let eval = CircuitMatrixEvaluator::new(&vocab, 2026);
        let cache = KernelSummaryCache::new();
        let ce = CircuitMatrixCircuitEval {
            eval: &eval,
            vocab: &vocab,
            cache: &cache,
        };

        // Real algebraic expression with multiple valid rewrite paths.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c_half = a.push_const(0.5);
        let c_quarter = a.push_const(0.25);
        let s = a.push_binary(OpKind::Add, x, y);
        let t1 = a.push_binary(OpKind::Mul, s, c_half);
        let t2 = a.push_binary(OpKind::Mul, s, c_quarter);
        let xx = a.push_binary(OpKind::Mul, x, x);
        let sum = a.push_binary(OpKind::Add, t1, t2);
        let root = a.push_binary(OpKind::Add, sum, xx);
        let shape = LatticeShape::new([16, 16]);

        let rollout_cfg = RolloutConfig {
            snapshot_steps: vec![0, 4],
            forks_per_snapshot: 4,
            horizons: vec![0, 4, 12],
            rollout_step_size: 4,
            seed: 42,
        };
        let program = ProgramSpec {
            arena: &a,
            root,
            shape,
        };
        let snaps = collect_forked_rollouts("smoke_poly", program, &ce, &rollout_cfg)
            .expect("forked rollout must succeed");
        assert!(!snaps.is_empty(), "must capture at least one snapshot");
        for snap in &snaps {
            assert!(
                snap.forks.len() >= 2,
                "must roll out multiple sibling forks"
            );
            for fork in &snap.forks {
                assert_eq!(fork.costs_by_horizon.len(), 3);
                for &c in &fork.costs_by_horizon {
                    assert!(
                        c.is_finite() && c > 0.0,
                        "fork cost must be finite positive"
                    );
                }
            }
        }
        let pairs = build_matched_pairs(&snaps);
        assert!(!pairs.is_empty(), "must produce matched training pairs");

        // Fit model briefly and run Q-guided budgeted optimizer with strict budget cap.
        let mut model = ActionValueModel::new(101);
        let _ = model.fit(
            &pairs,
            ActionValueFitConfig {
                epochs: 20,
                lr: 0.01,
                ..ActionValueFitConfig::default()
            },
        );

        let budget = 10usize;
        let mut res = run_q_guided_budgeted_optimizer(
            program,
            &ce,
            &model,
            BudgetedRunConfig {
                total_budget: budget,
                commit_per_round: 4,
                ..BudgetedRunConfig::with_budget(budget)
            },
            None,
        )
        .expect("q-guided budgeted optimizer must succeed");

        assert!(res.total_commits <= budget);
        match res.stop_reason {
            BudgetStopReason::BudgetExhausted => assert_eq!(res.total_commits, budget),
            BudgetStopReason::Quiescence => assert!(res.total_commits < budget),
        }
        assert!(res.final_cost.is_finite());
        assert_eq!(res.counters.materializations, 0);
        let (out_a, out_r) = res.try_materialize_once().unwrap();
        assert_eq!(res.counters.materializations, 1);
        assert!(!out_a.is_empty());
        let _root = out_a.at(out_r);
    }
}
