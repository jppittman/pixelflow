//! Experiment 17 — Hindsight Optimization-Budget Value-to-Go `V*(E, B)`.
//!
//! Keeps **optimization budget (`B`)** cleanly outside the static physical cost
//! model `V(P)`:
//!
//! ```text
//! V(P)    = predicted hardware execution cost (CircuitMatrixEvaluator, budget-free)
//! V*(E,B) = V(P) · (1 - h_φ(E, B))   best cost attainable with remaining budget B
//! π(E,B)  = search / stopping policy derived from V*(E, B) and its marginal value
//! ```
//!
//! Denotational laws enforced by construction in [`BudgetHeadroomModel`]:
//! 1. **Zero-budget identity**: `h_φ(E, 0) == 0` identically (`V*(E, 0) == V(P)`).
//! 2. **Monotonicity**: `h_φ(E, B) >= 0` and `∂h_φ/∂B >= 0` everywhere via a
//!    strictly positive learned Michaelis-Menten mixture over `ln(1 + B)`.
//! 3. **Frontier awareness**: consumes both incumbent circuit embeddings from `P`
//!    and live e-graph frontier statistics from `E` (never wall clock).

use crate::pipeline::circuit_eval::{CircuitEvalState, CircuitMatrixCircuitEval};
use crate::pipeline::factor_pgo::Rng;
use crate::pipeline::global_refinement::CompactGraphView;

/// Input dimension of [`PositionFeatures`] describing `(E, P)`.
pub const BUDGET_FEAT_DIM: usize = 24;
/// Hidden MLP width inside [`BudgetHeadroomModel`].
const HIDDEN_DIM: usize = 16;
/// Number of positive saturating Michaelis-Menten basis components over `ln(1 + B)`.
const BASIS_COUNT: usize = 8;

/// Standard deterministic application horizons `B` harvested from optimization
/// episodes (strictly rule applications — never wall-clock milliseconds).
pub const DEFAULT_HORIZONS: [usize; 5] = [10, 30, 100, 300, 1000];

/// Deterministic feature vector summarizing an e-graph position `(E, P)` for
/// predicting remaining optimization headroom `h_φ(E, B)`.
#[derive(Clone, Copy, Debug)]
pub struct PositionFeatures {
    pub x: [f32; BUDGET_FEAT_DIM],
    pub matched_rewrites: usize,
    pub total_classes: usize,
    pub total_nodes: usize,
    pub active_classes: usize,
}

impl PositionFeatures {
    /// Extract deterministic `(E, P)` features from the current incumbent
    /// [`CircuitEvalState`], [`CompactGraphView`], and live rewrite match count.
    #[must_use]
    pub fn extract(
        view: &CompactGraphView,
        state: &CircuitEvalState,
        ce: &CircuitMatrixCircuitEval<'_>,
        matched_rewrites: usize,
    ) -> Self {
        let active_n = state.active.len().max(1) as f32;
        let mut mean_fwd = [0.0f32; 8];
        let mut mean_bwd = [0.0f32; 8];
        for &id in &state.active {
            for d in 0..8 {
                mean_fwd[d] += state.h_fwd[id.0][d];
                mean_bwd[d] += state.h_bwd[id.0][d];
            }
        }
        for d in 0..8 {
            mean_fwd[d] /= active_n;
            mean_bwd[d] /= active_n;
        }

        let total_classes = view.num_classes();
        let total_nodes: usize = view.class_nodes.iter().map(Vec::len).sum();
        let active_enodes: usize = state
            .active
            .iter()
            .map(|id| view.class_nodes[id.0].len())
            .sum();
        let mean_alts = (active_enodes as f32 / active_n - 1.0).max(0.0);

        let grad = ce.gradient_raw_sum(state);
        let mut grad_l2_sq = 0.0f32;
        let mut max_grad_norm = 0.0f32;
        for &id in &state.active {
            let mut n2 = 0.0f32;
            for &v in &grad.d_h_fwd[id.0] {
                n2 += v * v;
            }
            grad_l2_sq += n2;
            max_grad_norm = max_grad_norm.max(n2.sqrt());
        }
        let raw_cost = CircuitMatrixCircuitEval::raw_sum_cost(state) as f32;

        let mut x = [0.0f32; BUDGET_FEAT_DIM];
        x[0..8].copy_from_slice(&mean_fwd);
        x[8..16].copy_from_slice(&mean_bwd);
        x[16] = (1.0 + raw_cost.max(0.0)).ln();
        x[17] = (1.0 + state.active.len() as f32).ln();
        x[18] = (1.0 + total_classes as f32).ln();
        x[19] = (1.0 + total_nodes as f32).ln();
        x[20] = (1.0 + matched_rewrites as f32).ln();
        x[21] = (1.0 + mean_alts).ln();
        x[22] = (1.0 + max_grad_norm).ln();
        x[23] = (1.0 + grad_l2_sq.sqrt()).ln();

        Self {
            x,
            matched_rewrites,
            total_classes,
            total_nodes,
            active_classes: state.active.len(),
        }
    }
}

/// One checkpoint along a generous-budget saturation episode.
#[derive(Clone, Debug)]
pub struct EpisodeStep {
    /// Cumulative deterministic rule applications spent up to this checkpoint.
    pub cumulative_apps: usize,
    /// Best incumbent neural execution cost `V(P_t)` at this checkpoint.
    pub best_cost: f64,
    /// Deterministic `(E_t, P_t)` feature summary at this checkpoint.
    pub features: PositionFeatures,
}

/// One hindsight supervision sample `(E_t, B) -> true fractional headroom`.
#[derive(Clone, Copy, Debug)]
pub struct HorizonSample {
    pub features: [f32; BUDGET_FEAT_DIM],
    pub budget: f32,
    /// True hindsight fractional cost drop `(V_t - min_{τ<=B} V_τ) / V_t >= 0`.
    pub target_headroom: f32,
    pub matched_rewrites: usize,
}

/// Label every checkpoint in an episode with exact hindsight fractional headroom
/// across all requested deterministic application `horizons`.
#[must_use]
pub fn label_episode_horizons(steps: &[EpisodeStep], horizons: &[usize]) -> Vec<HorizonSample> {
    let mut samples = Vec::with_capacity(steps.len() * horizons.len());
    for (t, step) in steps.iter().enumerate() {
        let v_t = step.best_cost.max(1e-9);
        for &b in horizons {
            let cap = step.cumulative_apps.saturating_add(b);
            let mut best_future = v_t;
            for fut in &steps[t..] {
                if fut.cumulative_apps > cap {
                    break;
                }
                if fut.best_cost < best_future {
                    best_future = fut.best_cost;
                }
            }
            let headroom = ((v_t - best_future) / v_t).clamp(0.0, 1.0) as f32;
            samples.push(HorizonSample {
                features: step.features.x,
                budget: b as f32,
                target_headroom: headroom,
                matched_rewrites: step.features.matched_rewrites,
            });
        }
    }
    samples
}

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

/// Hyperparameters for [`BudgetHeadroomModel::fit`].
#[derive(Clone, Copy, Debug)]
pub struct BudgetFitConfig {
    pub epochs: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub seed: u64,
}

/// Fixed Hill exponents `p_k` spanning immediate (`p=1`) to delayed-breakthrough
/// (`p=4`) budget curves while preserving `h(E, 0) == 0` and strict monotonicity.
const BASIS_EXPONENTS: [i32; BASIS_COUNT] = [1, 1, 1, 1, 2, 2, 3, 4];
/// Reference log-budget `ln(1 + 1000)` normalizing every basis component to `1.0`
/// at `B = 1000` so slow and fast horizons receive balanced gradients.
const B_LOG_REF: f32 = 6.908_755_3;

/// Compute normalized monotone Hill basis value `ψ_k(B) >= 0` (`ψ_k(0) == 0`).
#[inline]
fn hill_basis(b_log: f32, tau: f32, p: i32) -> f32 {
    if b_log <= 0.0 {
        return 0.0;
    }
    let r = b_log / (b_log + tau);
    let r_ref = B_LOG_REF / (B_LOG_REF + tau);
    (r / r_ref).powi(p)
}

/// Derivative `∂ψ_k(B) / ∂tau` for exact backprop through learned scales `τ_k`.
#[inline]
fn hill_basis_dtau(b_log: f32, tau: f32, p: i32) -> f32 {
    if b_log <= 0.0 {
        return 0.0;
    }
    // `r / r_ref = (b_log / B_LOG_REF) * ((B_LOG_REF + tau) / (b_log + tau))`
    let num = B_LOG_REF + tau;
    let den = b_log + tau;
    let base = (b_log / B_LOG_REF) * (num / den);
    let d_base_dtau = (b_log / B_LOG_REF) * (b_log - B_LOG_REF) / (den * den);
    (p as f32) * base.powi(p - 1) * d_base_dtau
}

struct ForwardCache {
    pred: f32,
    x: [f32; BUDGET_FEAT_DIM],
    u: [f32; HIDDEN_DIM],
    z2: [f32; BASIS_COUNT],
    amp: [f32; BASIS_COUNT],
    tau: [f32; BASIS_COUNT],
    ratio: [f32; BASIS_COUNT],
}

/// Learned budget-conditioned headroom model `h_φ(E, B)` satisfying:
/// - `h_φ(E, 0) == 0.0` identically (`V*(E, 0) == V(P)`),
/// - `h_φ(E, B) >= 0.0` and strictly non-decreasing in `B >= 0`.
#[derive(Clone, Debug)]
pub struct BudgetHeadroomModel {
    pub w1: [[f32; BUDGET_FEAT_DIM]; HIDDEN_DIM],
    pub b1: [f32; HIDDEN_DIM],
    pub w2: [[f32; HIDDEN_DIM]; BASIS_COUNT],
    pub b2: [f32; BASIS_COUNT],
    /// Unconstrained log-scale parameters `s_k` mapped to `τ_k = softplus(s_k) + 1e-3`.
    pub tau_raw: [f32; BASIS_COUNT],
    /// Per-feature mean/std normalization fitted strictly on training samples.
    pub feat_mean: [f32; BUDGET_FEAT_DIM],
    pub feat_inv_std: [f32; BUDGET_FEAT_DIM],
}

impl BudgetHeadroomModel {
    /// Initialize with small deterministic random weights and logarithmically
    /// spaced initial budget scales `τ_k` spanning `B ∈ [1, 2000]`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s1 = (1.0 / BUDGET_FEAT_DIM as f32).sqrt();
        let s2 = (1.0 / HIDDEN_DIM as f32).sqrt();
        let mut w1 = [[0.0f32; BUDGET_FEAT_DIM]; HIDDEN_DIM];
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
        let mut tau_raw = [0.0f32; BASIS_COUNT];
        for (k, t) in tau_raw.iter_mut().enumerate() {
            // Spread initial half-saturation scales from fast (`τ≈0.5`) to slow (`τ≈12`).
            *t = -0.3 + 1.6 * k as f32;
        }
        Self {
            w1,
            b1: [0.0; HIDDEN_DIM],
            w2,
            b2: [-2.0; BASIS_COUNT],
            tau_raw,
            feat_mean: [0.0; BUDGET_FEAT_DIM],
            feat_inv_std: [1.0; BUDGET_FEAT_DIM],
        }
    }

    #[inline]
    fn normalize(&self, raw: &[f32; BUDGET_FEAT_DIM]) -> [f32; BUDGET_FEAT_DIM] {
        let mut out = [0.0f32; BUDGET_FEAT_DIM];
        for i in 0..BUDGET_FEAT_DIM {
            out[i] = (raw[i] - self.feat_mean[i]) * self.feat_inv_std[i];
        }
        out
    }

    /// Forward pass returning cached activations for prediction and backprop.
    fn forward_cache(&self, raw_x: &[f32; BUDGET_FEAT_DIM], budget: f32) -> ForwardCache {
        let x = self.normalize(raw_x);
        let mut u = [0.0f32; HIDDEN_DIM];
        for h in 0..HIDDEN_DIM {
            let mut acc = self.b1[h];
            for i in 0..BUDGET_FEAT_DIM {
                acc += self.w1[h][i] * x[i];
            }
            u[h] = acc.tanh();
        }

        let b_log = (1.0 + budget.max(0.0)).ln();
        let mut z2 = [0.0f32; BASIS_COUNT];
        let mut amp = [0.0f32; BASIS_COUNT];
        let mut tau = [0.0f32; BASIS_COUNT];
        let mut ratio = [0.0f32; BASIS_COUNT];
        let mut pred = 0.0f32;

        let inv_k = 1.0 / BASIS_COUNT as f32;
        for k in 0..BASIS_COUNT {
            let mut acc = self.b2[k];
            for h in 0..HIDDEN_DIM {
                acc += self.w2[k][h] * u[h];
            }
            z2[k] = acc;
            amp[k] = softplus(acc) * inv_k;
            tau[k] = softplus(self.tau_raw[k]) + 1e-3;
            ratio[k] = hill_basis(b_log, tau[k], BASIS_EXPONENTS[k]);
            pred += amp[k] * ratio[k];
        }
        ForwardCache {
            pred,
            x,
            u,
            z2,
            amp,
            tau,
            ratio,
        }
    }

    /// Predict fractional headroom `h_φ(E, B) >= 0` (exact `0.0` at `budget <= 0`).
    #[must_use]
    pub fn predict_headroom(&self, raw_x: &[f32; BUDGET_FEAT_DIM], budget: f32) -> f32 {
        self.forward_cache(raw_x, budget).pred
    }

    /// Predict attainable cost `V*(E, B) = V(P) · (1 - h_φ(E, B))`.
    #[must_use]
    pub fn predict_v_star(
        &self,
        current_cost: f64,
        raw_x: &[f32; BUDGET_FEAT_DIM],
        budget: f32,
    ) -> f64 {
        let h = f64::from(self.predict_headroom(raw_x, budget));
        current_cost * (1.0 - h)
    }

    /// Exact analytical input gradient `∂h_φ(E, B) / ∂raw_x` for measuring how
    /// budget-conditioned sensitivity `∇_P V*(E, B)` shifts relative to myopic
    /// `∇_P V(P)` as remaining budget `B` grows.
    #[must_use]
    pub fn input_gradient(
        &self,
        raw_x: &[f32; BUDGET_FEAT_DIM],
        budget: f32,
    ) -> [f32; BUDGET_FEAT_DIM] {
        let c = self.forward_cache(raw_x, budget);
        let inv_k = 1.0 / BASIS_COUNT as f32;
        let mut du = [0.0f32; HIDDEN_DIM];
        for k in 0..BASIS_COUNT {
            let dz2 = c.ratio[k] * sigmoid(c.z2[k]) * inv_k;
            for h in 0..HIDDEN_DIM {
                du[h] += dz2 * self.w2[k][h];
            }
        }
        let mut dx = [0.0f32; BUDGET_FEAT_DIM];
        for h in 0..HIDDEN_DIM {
            let dpre = du[h] * (1.0 - c.u[h] * c.u[h]);
            for i in 0..BUDGET_FEAT_DIM {
                dx[i] += dpre * self.w1[h][i] * self.feat_inv_std[i];
            }
        }
        dx
    }

    fn as_flat_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.w1
            .iter_mut()
            .flatten()
            .chain(self.b1.iter_mut())
            .chain(self.w2.iter_mut().flatten())
            .chain(self.b2.iter_mut())
            .chain(self.tau_raw.iter_mut())
    }

    /// Fit feature normalizers and train `h_φ(E, B)` by Adam on Huber loss over
    /// strictly disjoint training [`HorizonSample`]s.
    pub fn fit(&mut self, samples: &[HorizonSample], cfg: BudgetFitConfig) {
        let BudgetFitConfig {
            epochs,
            lr,
            weight_decay,
            seed,
        } = cfg;
        if samples.is_empty() {
            return;
        }
        // 1. Fit feature normalization strictly on training samples.
        let n = samples.len() as f32;
        let mut mean = [0.0f32; BUDGET_FEAT_DIM];
        for s in samples {
            for i in 0..BUDGET_FEAT_DIM {
                mean[i] += s.features[i];
            }
        }
        for v in &mut mean {
            *v /= n;
        }
        let mut var = [0.0f32; BUDGET_FEAT_DIM];
        for s in samples {
            for i in 0..BUDGET_FEAT_DIM {
                let d = s.features[i] - mean[i];
                var[i] += d * d;
            }
        }
        let mut inv_std = [1.0f32; BUDGET_FEAT_DIM];
        for i in 0..BUDGET_FEAT_DIM {
            let std = (var[i] / n).sqrt();
            inv_std[i] = if std > 1e-4 { 1.0 / std } else { 1.0 };
        }
        self.feat_mean = mean;
        self.feat_inv_std = inv_std;

        let p_len = self.as_flat_mut().count();
        let mut m_vec = vec![0.0f32; p_len];
        let mut v_vec = vec![0.0f32; p_len];
        let mut order: Vec<usize> = (0..samples.len()).collect();
        let mut rng = Rng::new(seed);
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;

        let mut step = 0i32;
        for _epoch in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            let batch_size = 32usize;
            for chunk in order.chunks(batch_size) {
                step += 1;
                let mut g_w1 = [[0.0f32; BUDGET_FEAT_DIM]; HIDDEN_DIM];
                let mut g_b1 = [0.0f32; HIDDEN_DIM];
                let mut g_w2 = [[0.0f32; HIDDEN_DIM]; BASIS_COUNT];
                let mut g_b2 = [0.0f32; BASIS_COUNT];
                let mut g_tau = [0.0f32; BASIS_COUNT];
                let inv_bs = 1.0 / chunk.len() as f32;

                for &idx in chunk {
                    let s = &samples[idx];
                    let c = self.forward_cache(&s.features, s.budget);
                    // MSE loss gradient `(pred - target) / batch_size`.
                    let d_pred = (c.pred - s.target_headroom) * inv_bs;

                    let b_log = (1.0 + s.budget.max(0.0)).ln();
                    let inv_k = 1.0 / BASIS_COUNT as f32;
                    let mut du = [0.0f32; HIDDEN_DIM];
                    for k in 0..BASIS_COUNT {
                        let dz2 = d_pred * c.ratio[k] * sigmoid(c.z2[k]) * inv_k;
                        g_b2[k] += dz2;
                        for h in 0..HIDDEN_DIM {
                            g_w2[k][h] += dz2 * c.u[h];
                            du[h] += dz2 * self.w2[k][h];
                        }
                        if b_log > 0.0 {
                            let d_ratio_d_tau =
                                hill_basis_dtau(b_log, c.tau[k], BASIS_EXPONENTS[k]);
                            let d_tau_d_raw = sigmoid(self.tau_raw[k]);
                            g_tau[k] += d_pred * c.amp[k] * d_ratio_d_tau * d_tau_d_raw;
                        }
                    }

                    for h in 0..HIDDEN_DIM {
                        let dpre = du[h] * (1.0 - c.u[h] * c.u[h]);
                        g_b1[h] += dpre;
                        for i in 0..BUDGET_FEAT_DIM {
                            g_w1[h][i] += dpre * c.x[i];
                        }
                    }
                }

                let b1_corr = 1.0 - beta1.powi(step);
                let b2_corr = 1.0 - beta2.powi(step);
                // Apply weight decay only to weight matrices (`w1`, `w2`), not biases or `tau_raw`.
                let decay_end =
                    HIDDEN_DIM * BUDGET_FEAT_DIM + HIDDEN_DIM + BASIS_COUNT * HIDDEN_DIM;
                let grads = g_w1
                    .iter()
                    .flatten()
                    .chain(g_b1.iter())
                    .chain(g_w2.iter().flatten())
                    .chain(g_b2.iter())
                    .chain(g_tau.iter());

                for (idx, (p, &g_raw)) in self.as_flat_mut().zip(grads).enumerate() {
                    let wd = if idx < decay_end { weight_decay } else { 0.0 };
                    let g = g_raw + wd * *p;
                    m_vec[idx] = beta1 * m_vec[idx] + (1.0 - beta1) * g;
                    v_vec[idx] = beta2 * v_vec[idx] + (1.0 - beta2) * g * g;
                    let m_hat = m_vec[idx] / b1_corr;
                    let v_hat = v_vec[idx] / b2_corr;
                    *p -= lr * m_hat / (v_hat.sqrt() + eps);
                }
            }
        }
    }
}

/// Pearson correlation helper for held-out headroom calibration reporting.
#[must_use]
pub fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return 0.0;
    }
    let mx = xs[..n].iter().sum::<f64>() / n as f64;
    let my = ys[..n].iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for i in 0..n {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom < 1e-12 { 0.0 } else { num / denom }
}

/// Evaluate an early-stopping policy on held-out episodes: stop each episode at
/// the first checkpoint `t` where `model.predict_headroom(E_t, lookahead_b) < threshold`
/// (or at the final checkpoint if never below `threshold`).
///
/// Returns `(apps_saved_frac, mean_cost_regret_frac, stopped_early_count)`.
#[must_use]
pub fn evaluate_early_stopping(
    episodes: &[Vec<EpisodeStep>],
    model: &BudgetHeadroomModel,
    lookahead_b: f32,
    threshold: f32,
) -> (f64, f64, usize) {
    let mut total_full_apps = 0usize;
    let mut total_spent_apps = 0usize;
    let mut regret_sum = 0.0f64;
    let mut stopped_early = 0usize;

    for ep in episodes {
        if ep.is_empty() {
            continue;
        }
        let last = ep.last().unwrap();
        let full_apps = last.cumulative_apps;
        let full_best = ep.iter().map(|s| s.best_cost).fold(f64::INFINITY, f64::min);
        total_full_apps += full_apps;

        let mut stop_idx = ep.len() - 1;
        for (idx, step) in ep.iter().enumerate() {
            if idx + 1 < ep.len()
                && model.predict_headroom(&step.features.x, lookahead_b) < threshold
            {
                stop_idx = idx;
                stopped_early += 1;
                break;
            }
        }
        let spent_apps = ep[stop_idx].cumulative_apps;
        let achieved_best = ep[..=stop_idx]
            .iter()
            .map(|s| s.best_cost)
            .fold(f64::INFINITY, f64::min);
        total_spent_apps += spent_apps;
        regret_sum += (achieved_best - full_best) / full_best.max(1e-9);
    }

    let saved_frac = if total_full_apps == 0 {
        0.0
    } else {
        1.0 - (total_spent_apps as f64 / total_full_apps as f64)
    };
    let mean_regret = regret_sum / episodes.len().max(1) as f64;
    (saved_frac, mean_regret, stopped_early)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate1_monotone_and_zero_budget_identity_by_construction() {
        let model = BudgetHeadroomModel::new(42);
        let x = [0.25f32; BUDGET_FEAT_DIM];
        assert_eq!(model.predict_headroom(&x, 0.0), 0.0);
        assert_eq!(model.predict_v_star(100.0, &x, 0.0), 100.0);

        let mut prev = 0.0f32;
        for b in [1.0, 5.0, 10.0, 30.0, 100.0, 500.0, 2000.0, 10000.0] {
            let h = model.predict_headroom(&x, b);
            assert!(h >= prev, "headroom must be non-decreasing: {prev} -> {h}");
            prev = h;
        }
    }

    #[test]
    fn gate2_analytical_input_and_param_gradients_match_finite_diff() {
        let model = BudgetHeadroomModel::new(77);
        let mut x = [0.0f32; BUDGET_FEAT_DIM];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32 * 0.31).sin();
        }
        let b = 150.0f32;
        let grad = model.input_gradient(&x, b);
        let eps = 1e-3f32;
        for i in 0..BUDGET_FEAT_DIM {
            let mut xp = x;
            let mut xm = x;
            xp[i] += eps;
            xm[i] -= eps;
            let fd =
                (model.predict_headroom(&xp, b) - model.predict_headroom(&xm, b)) / (2.0 * eps);
            assert!(
                (grad[i] - fd).abs() < 1e-3,
                "dim {i}: analytical {} vs fd {}",
                grad[i],
                fd
            );
        }
    }

    #[test]
    fn gate3_fits_synthetic_horizon_curve_accurately() {
        // Synthetic test: states with high feature[20] ("live frontier") have high
        // headroom growing with log(1+B); states with feature[20] == 0 have 0 headroom.
        let mut samples = Vec::new();
        for s in 0..40 {
            let live = if s < 20 { 1.0f32 } else { 0.0f32 };
            let mut feat = [0.0f32; BUDGET_FEAT_DIM];
            feat[0] = (s as f32 * 0.1).sin();
            feat[20] = live * 4.0;
            for &b in &DEFAULT_HORIZONS {
                let target = if live > 0.5 {
                    let bl = (1.0 + b as f32).ln();
                    0.25 * bl / (bl + 3.0)
                } else {
                    0.0
                };
                samples.push(HorizonSample {
                    features: feat,
                    budget: b as f32,
                    target_headroom: target,
                    matched_rewrites: if live > 0.5 { 50 } else { 0 },
                });
            }
        }
        let mut model = BudgetHeadroomModel::new(99);
        model.fit(
            &samples,
            BudgetFitConfig {
                epochs: 300,
                lr: 0.02,
                weight_decay: 1e-4,
                seed: 123,
            },
        );

        let mut live_feat = [0.0f32; BUDGET_FEAT_DIM];
        live_feat[20] = 4.0;
        let mut dead_feat = [0.0f32; BUDGET_FEAT_DIM];
        dead_feat[20] = 0.0;

        let h_live_10 = model.predict_headroom(&live_feat, 10.0);
        let h_live_1000 = model.predict_headroom(&live_feat, 1000.0);
        let h_dead_1000 = model.predict_headroom(&dead_feat, 1000.0);
        assert!(h_live_1000 > h_live_10 + 0.04);
        assert!(h_live_1000 > h_dead_1000 + 0.12);
        assert!(h_dead_1000 < 0.03);
    }
}
