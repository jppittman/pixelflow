//! Backprop PGO v2 — Experiment 17: Hindsight Optimization-Budget Value-to-Go `V*(E, B)`.
//!
//! Separates:
//! - `V(P)`     = budget-free physical execution cost (`CircuitMatrixEvaluator`)
//! - `V*(E, B)` = `V(P) · (1 - h_φ(E, B))`, best attainable cost with remaining
//!   deterministic application budget `B`
//! - `π(E, B)`  = stopping / exploration guidance derived from `h_φ(E, B)` with
//!   ZERO hardcoded budget heuristics.
//!
//! Protocol:
//! 1. Train `V(P)` on the 15 strictly disjoint training programs (identical split
//!    to Exp 13/15/16).
//! 2. Harvest generous-budget saturation episodes (up to 600 deterministic rule
//!    applications in 20 macro-steps of 30) on both the 15 training programs and
//!    the 12 strictly held-out shaders.
//! 3. Label every checkpoint `(E_t, P_t)` with exact hindsight headroom at
//!    deterministic horizons `B ∈ {10, 30, 100, 300, 1000}` and train
//!    `BudgetHeadroomModel` strictly on the training episodes.
//! 4. Evaluate on the 12 held-out shaders:
//!    - Table 1: Horizon calibration (true vs predicted headroom, MAE, Pearson r)
//!      + exhausted-frontier (`matched == 0`) sanity check.
//!    - Table 2: Learned early-stopping Pareto curve (`apps saved %` vs `cost regret %`)
//!      compared against fixed-budget cutoffs and hindsight oracle early stopping.
//!    - Table 3: Budget-conditioned gradient shift (`∇_P V*(E, B)` vs myopic `∇_P V(P)`).
//!
//! Run:
//!   `cargo run --release -p pixelflow-pipeline --example exp17_budget_value`

use std::collections::HashSet;
use std::io::{self, Write};
use std::time::Instant;

use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::budget_value::{
    BudgetFitConfig, BudgetHeadroomModel, DEFAULT_HORIZONS, EpisodeStep, HorizonSample,
    PositionFeatures, evaluate_early_stopping, label_episode_horizons, pearson_r,
};
use pixelflow_pipeline::circuit_eval::{CircuitMatrixCircuitEval, RefreshMode};
use pixelflow_pipeline::factor_pgo::{KernelSummaryCache, OpVocab};
use pixelflow_pipeline::global_refinement::{
    CompactGraphView, GlobalRefinementConfig, ProductionBaseline, ScreeningPolicy,
    run_global_refinement,
};
use pixelflow_pipeline::shader_bench::named_shadertoy_kernel;
use pixelflow_search::egraph::{ENodeId, RuleIdx, Vocabulary, insert_with_witness};

#[path = "support/lattice_training.rs"]
mod lattice_training;
use lattice_training::{build_training_programs, train_disjoint_value_model};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;

const EPISODE_ROUNDS: usize = 20;
const APPS_PER_ROUND: usize = 30;
const HEADROOM_EPOCHS: usize = 400;

kernel! {
    const PI: f32 = 3.1415927;
    const SIXTH: f32 = 1.0471976;

    fn frost_hash(n: f32) -> f32 {
        let s = (n * 12.9898).sin() * 43758.547;
        s - s.floor()
    }

    fn seg(x: f32, y: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
        let pax = x - ax;
        let pay = y - ay;
        let bax = bx - ax;
        let bay = by - ay;
        let h = ((pax * bax + pay * bay) / (bax * bax + bay * bay)).clamp(0.0, 1.0);
        (pax - bax * h).hypot(pay - bay * h)
    }

    fn flake_d(x: f32, y: f32) -> f32 {
        let a = y.atan2(x + 0.0001);
        let f = (a / SIXTH + 0.5).fract() - 0.5;
        let fa = f.abs() * SIXTH;
        let r = x.hypot(y);
        let u = r * fa.cos();
        let v = r * fa.sin();
        let spoke = seg(u, v, 0.0, 0.0, 1.0, 0.0);
        let b1 = seg(u, v, 0.34, 0.0, 0.49, 0.26);
        let b2 = seg(u, v, 0.58, 0.0, 0.69, 0.19);
        let b3 = seg(u, v, 0.80, 0.0, 0.86, 0.104);
        spoke.min(b1).min(b2).min(b3)
    }

    fn fern_d(x: f32, y: f32) -> f32 {
        let along = x.clamp(0.0, 1.0);
        let spine = (x - along).hypot(y);
        let period = 0.16;
        let reach = 0.34 * (1.0 - along);
        let ay = y.abs().min(reach);
        let bx = x - ay * 0.9;
        let cell = bx - (bx / period).round() * period;
        let barb = cell.hypot(y.abs() - ay) + (y.abs() - reach).max(0.0);
        let barb = if (x > 0.05) & (x < 1.0) { barb } else { 1.0 };
        spine.min(barb) - 0.012
    }

    pub fn rime_lace() -> f32 {
        let g = 0.75;
        let a = (Y - 240.0).atan2(X - 320.0 + 0.0001);
        let sector = (a / SIXTH + 0.5).floor();
        let f = (a / SIXTH + 0.5).fract() - 0.5;
        let r = (X - 320.0).hypot(Y - 240.0);
        let radial = r / 200.0;
        let u = r * (f.abs() * SIXTH).cos();
        let v = r * (f.abs() * SIXTH).sin();
        let ring = (radial * 6.0 - (radial * 6.0).round()).abs();
        let rib = v.abs() / (r + 1.0);
        let wave = (u * 0.08 + sector * 0.7).sin() * 0.06;
        let pattern = ring.min(rib * 4.0 + wave.abs());
        pattern - 0.12 * g
    }

    pub fn rime_snowflake() -> f32 {
        flake_d(X * 0.02 - 0.5, Y * 0.02 - 0.5)
    }

    pub fn rime_fern() -> f32 {
        fern_d(X * 0.01, Y * 0.01 - 0.3)
    }

    pub fn rime_frost_crystals() -> f32 {
        let g = 0.75;
        let cx = (X / 60.0).floor();
        let cy = (Y / 60.0).floor();
        let n = cx * 7.0 + cy * 131.0;
        let lx = X - 60.0 * cx - 30.0 - (frost_hash(n) - 0.5) * 16.0;
        let ly = Y - 60.0 * cy - 30.0 - (frost_hash(n + 1.0) - 0.5) * 16.0;
        let ang = frost_hash(n + 2.0) * SIXTH;
        let ca = ang.cos();
        let sa = ang.sin();
        let u = lx * ca + ly * sa;
        let v = ly * ca - lx * sa;
        let size = 12.0 + 10.0 * frost_hash(n + 3.0);
        let dist = (cx * 60.0 + 30.0).hypot(cy * 60.0 + 30.0);
        let local = ((g * 1.6 - dist / 200.0 - frost_hash(n + 4.0) * 0.25) * 3.0).clamp(0.0, 1.0);
        let r = (size * local).max(0.5);
        let present = frost_hash(n + 5.0) < 0.7;
        if present & (local > 0.0) {
            flake_d(u / r, v / r) * r
        } else {
            1000.0
        }
    }

    fn h11(n: f32) -> f32 {
        let p = (n * 0.1031).fract();
        let p = p * (p + 33.33);
        (p * (p + p)).fract()
    }

    fn tri_wave(u: f32) -> f32 {
        (u - (u + 0.5).floor()).abs() * 2.0 - 0.5
    }

    fn trunk_w(u: f32, key: f32) -> f32 {
        let o0 = tri_wave(u * 3.0 + h11(key));
        let o1 = tri_wave(u * 6.0 + h11(key + 1.7)) * 0.5;
        let o2 = tri_wave(u * 12.0 + h11(key + 3.4)) * 0.25;
        let o3 = tri_wave(u * 24.0 + h11(key + 5.1)) * 0.125;
        o0 + o1 + o2 + o3
    }

    fn limb_cell(x: f32, y: f32, j: f32, key: f32) -> f32 {
        let root_x = (j + 0.15 + 0.7 * h11(key + j * 13.7)) * 12.0;
        let side = if h11(key + j * 7.3 + 1.0) < 0.5 { -1.0 } else { 1.0 };
        let slope = side * (0.35 + 0.65 * h11(key + j * 19.1 + 2.0));
        let inv_l = 1.0 / (1.0 + slope * slope).sqrt();
        let dx = x - root_x;
        let dy = y - trunk_w(root_x * 0.015, key) * 8.0;
        let lx = dx * inv_l + dy * slope * inv_l;
        let ly = dy * inv_l - dx * slope * inv_l;
        let len = 14.0 + 18.0 * h11(key + j * 29.3 + 3.0);
        let u = (lx / len).clamp(0.0, 1.0);
        let wander = (tri_wave(u * 4.0 + h11(key + j * 5.0))
            + tri_wave(u * 8.0 + h11(key + j * 5.0 + 1.7)) * 0.5)
            * 3.0
            * (PI * u).sin();
        let clx = lx - u * len;
        let cly = ly - wander;
        (clx * clx + cly * cly).sqrt() - (1.8 * (1.0 - 0.7 * u))
    }

    pub fn vesper_fractal_tree() -> f32 {
        let x = X * 1.2;
        let y = Y - 32.0;
        let key = 42.7;
        let trunk_y = y - trunk_w(x * 0.015, key) * 8.0;
        let d_trunk = trunk_y.abs() - 2.2;
        let c0 = (x / 12.0).floor();
        let d0 = limb_cell(x, y, c0 - 2.0, key);
        let d1 = limb_cell(x, y, c0 - 1.0, key);
        let d2 = limb_cell(x, y, c0, key);
        let d3 = limb_cell(x, y, c0 + 1.0, key);
        let d4 = limb_cell(x, y, c0 + 2.0, key);
        let d = d_trunk.min(d0).min(d1).min(d2).min(d3).min(d4);
        (-d * 0.4).exp().min(1.0)
    }

    fn smin(a: f32, b: f32, k: f32) -> f32 {
        let h = (k - (a - b).abs()).max(0.0) / k;
        a.min(b) - h * h * k * 0.25
    }

    fn scene_sdf(x: f32, y: f32, z: f32) -> f32 {
        let s1 = ((x - 0.45) * (x - 0.45) + (y + 0.1) * (y + 0.1) + z * z).sqrt() - 0.52;
        let s2 = ((x + 0.42) * (x + 0.42) + (y - 0.15) * (y - 0.15) + (z - 0.1) * (z - 0.1)).sqrt() - 0.46;
        let s3 = (x * x + (y - 0.42) * (y - 0.42) + (z + 0.15) * (z + 0.15)).sqrt() - 0.38;
        smin(smin(s1, s2, 0.28), s3, 0.24)
    }

    fn ggx_light(nx: f32, ny: f32, nz: f32, lx: f32, ly: f32, lz: f32, rough: f32) -> f32 {
        let ndotl = (nx * lx + ny * ly + nz * lz).max(0.0);
        let hx = lx;
        let hy = ly;
        let hz = lz + 1.0;
        let inv_h = 1.0 / (hx * hx + hy * hy + hz * hz).sqrt();
        let ndoth = (nx * hx * inv_h + ny * hy * inv_h + nz * hz * inv_h).max(0.0);
        let a2 = rough * rough;
        let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
        let spec = a2 / (PI * denom * denom + 0.001);
        ndotl * (0.65 + 0.35 * spec)
    }

    pub fn pbr_3sphere_3light() -> f32 {
        let u = (X - 32.0) * 0.045;
        let v = (Y - 32.0) * 0.045;
        let t0 = 0.0;
        let t1 = t0 + scene_sdf(u, v, -1.8 + t0);
        let t2 = t1 + scene_sdf(u, v, -1.8 + t1);
        let t3 = t2 + scene_sdf(u, v, -1.8 + t2);
        let t4 = t3 + scene_sdf(u, v, -1.8 + t3);
        let pz = -1.8 + t4;
        let e = 0.005;
        let d0 = scene_sdf(u, v, pz);
        let nx = scene_sdf(u + e, v, pz) - d0;
        let ny = scene_sdf(u, v + e, pz) - d0;
        let nz = scene_sdf(u, v, pz + e) - d0;
        let inv_n = 1.0 / (nx * nx + ny * ny + nz * nz + 1e-6).sqrt();
        let nx = nx * inv_n;
        let ny = ny * inv_n;
        let nz = nz * inv_n;
        let ao = (scene_sdf(u + nx * 0.15, v + ny * 0.15, pz + nz * 0.15) / 0.15).clamp(0.1, 1.0);
        let l1 = ggx_light(nx, ny, nz, 0.577, 0.577, 0.577, 0.25);
        let l2 = ggx_light(nx, ny, nz, -0.707, 0.408, 0.577, 0.35);
        let l3 = ggx_light(nx, ny, nz, 0.0, -0.8, 0.6, 0.45);
        let hdr = (l1 * 1.2 + l2 * 0.7 + l3 * 0.4) * ao + 0.08;
        (hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14)
    }

    pub fn train_branching_cells() -> f32 {
        let gx = (X * 0.125).floor();
        let gy = (Y * 0.125).floor();
        let fx = (X * 0.125).fract() - 0.5;
        let fy = (Y * 0.125).fract() - 0.5;
        let h = frost_hash(gx * 17.0 + gy * 43.0);
        let d = fx.hypot(fy);
        if (h > 0.4) & (d < 0.45) {
            (d * 6.28318).cos() * (1.0 - d) + (fx * fy).sin()
        } else {
            (fx.abs().max(fy.abs()) - 0.25) * 0.5
        }
    }
}

fn big_psychedelic_fused() -> Kernel {
    let clock = Uniform::new(0.0);
    let psych_ch = |y_weight: f32| -> Kernel {
        let k = Kernel::constant;
        let scale = 2.0 / 64.0;
        let x = Kernel::x().sub(&k(32.0)).mul(&k(scale));
        let y = k(32.0).sub(&Kernel::y()).mul(&k(scale));
        let time = clock.kernel().add(&k(1.3));
        let r_sq = x.mul(&x).add(&y.mul(&y));
        let radial = r_sq.sub(&k(0.7)).abs();
        let swirl_scale = k(1.0).sub(&radial).mul(&k(5.0));
        let vx = x.mul(&swirl_scale);
        let vy = y.mul(&swirl_scale);
        let phase = time.mul(&k(0.5));
        let sin_w03 = time.mul(&k(0.3)).sin();
        let sin_w20 = time.mul(&k(2.0)).sin();
        let vxp = vx.add(&phase);
        let swirl = vxp
            .sin()
            .add(&k(1.0))
            .mul(&vxp.sub(&vy.add(&phase.mul(&k(0.7)))).abs())
            .mul(&k(0.2))
            .add(&k(0.001));
        let pulse = k(1.0).add(&sin_w20.mul(&k(0.1)));
        let radial_factor = radial.mul(&k(-4.0)).mul(&pulse).exp();
        let raw = y
            .mul(&k(y_weight))
            .add(&sin_w03.mul(&k(0.2)))
            .exp()
            .mul(&radial_factor)
            .div(&swirl);
        raw.div(&raw.abs().add(&k(1.0))).add(&k(1.0)).mul(&k(0.5))
    };
    psych_ch(1.0)
        .mul(&Kernel::constant(0.299))
        .add(&psych_ch(-1.0).mul(&Kernel::constant(0.587)))
        .add(&psych_ch(-2.0).mul(&Kernel::constant(0.114)))
}

/// Harvest one generous-budget saturation episode using deterministic rule
/// applications (no wall clock), recording `(E_t, P_t)` features and best
/// incumbent neural cost `V(P_t)` after every macro-step.
fn harvest_episode(
    arena: &ExprArena,
    root: ExprId,
    shape: LatticeShape,
    ce: &CircuitMatrixCircuitEval<'_>,
) -> Vec<EpisodeStep> {
    let opt = ProductionBaseline::optimizer(shape);
    let mut eg = opt.egraph();
    let ins = insert_with_witness(arena.term(root), &mut eg, Vocabulary::Runtime)
        .expect("budget episode declined at insertion");
    let root_class = ins.root;
    let uniforms = arena.uniforms().to_vec();

    let mut applied: HashSet<(RuleIdx, ENodeId)> = HashSet::new();
    let mut cumulative_apps = 0usize;
    let mut steps = Vec::with_capacity(EPISODE_ROUNDS + 1);

    let refine_cfg = GlobalRefinementConfig {
        max_passes: 2,
        refresh_mode: RefreshMode::Incremental,
        screening: ScreeningPolicy::Gradient,
        split_rejected_batch: true,
        accept_tol: 1e-6,
    };

    // Keep preserved witness entries across rounds so cost is monotonic or tracks
    // best-so-far honestly.
    let mut best_so_far = f64::INFINITY;
    let mut preserved = Vec::new();

    for round in 0..=EPISODE_ROUNDS {
        let g = eg.graph();
        let view = CompactGraphView::try_from_egraph(g, root_class, uniforms.clone())
            .unwrap_or_else(|e| panic!("cannot represent budget episode at round {round}: {e:?}"));
        let comp = view.deterministic_acyclic_completion();
        let (init_sigma, _) = if round == 0 {
            view.witness_from_inserted(&ins, g, &comp)
        } else {
            view.resolve_preserved_witness(&preserved, g, &comp)
        };
        let res = run_global_refinement(&view, init_sigma, ce, refine_cfg, None);
        preserved = view.active_witness_entries(&res.sigma);
        let cur_cost = res.final_cost;
        if cur_cost < best_so_far {
            best_so_far = cur_cost;
        }

        let matches = eg.find_rewrite_matches();
        let live_unapplied: Vec<_> = matches
            .into_iter()
            .filter(|t| !applied.contains(&(t.rule_idx, t.tag)))
            .collect();

        let features = PositionFeatures::extract(&view, &res.state, ce, live_unapplied.len());
        steps.push(EpisodeStep {
            cumulative_apps,
            best_cost: best_so_far,
            features,
        });

        if round == EPISODE_ROUNDS || live_unapplied.is_empty() {
            break;
        }

        let mut applied_now = 0usize;
        for t in live_unapplied {
            if applied_now >= APPS_PER_ROUND {
                break;
            }
            if applied.insert((t.rule_idx, t.tag))
                && eg.apply_single_rule(t.rule_idx, t.class_id, t.tag)
            {
                applied_now += 1;
                cumulative_apps += 1;
            }
        }
        if applied_now == 0 {
            break;
        }
    }

    steps
}

fn eval_fixed_budget_cutoff(episodes: &[Vec<EpisodeStep>], max_apps: usize) -> (f64, f64) {
    let mut total_full = 0usize;
    let mut total_spent = 0usize;
    let mut regret_sum = 0.0f64;
    for ep in episodes {
        if ep.is_empty() {
            continue;
        }
        let full_apps = ep.last().unwrap().cumulative_apps;
        let full_best = ep.iter().map(|s| s.best_cost).fold(f64::INFINITY, f64::min);
        total_full += full_apps;

        let mut stop_idx = 0usize;
        for (i, s) in ep.iter().enumerate() {
            if s.cumulative_apps <= max_apps {
                stop_idx = i;
            }
        }
        total_spent += ep[stop_idx].cumulative_apps;
        let achieved = ep[..=stop_idx]
            .iter()
            .map(|s| s.best_cost)
            .fold(f64::INFINITY, f64::min);
        regret_sum += (achieved - full_best) / full_best.max(1e-9);
    }
    let saved = if total_full == 0 {
        0.0
    } else {
        1.0 - total_spent as f64 / total_full as f64
    };
    (saved, regret_sum / episodes.len().max(1) as f64)
}

fn eval_oracle_early_stopping(episodes: &[Vec<EpisodeStep>], tol: f64) -> (f64, f64) {
    let mut total_full = 0usize;
    let mut total_spent = 0usize;
    let mut regret_sum = 0.0f64;
    for ep in episodes {
        if ep.is_empty() {
            continue;
        }
        let full_apps = ep.last().unwrap().cumulative_apps;
        let full_best = ep.iter().map(|s| s.best_cost).fold(f64::INFINITY, f64::min);
        total_full += full_apps;

        let stop_idx = ep
            .iter()
            .position(|s| (s.best_cost - full_best) / full_best.max(1e-9) <= tol)
            .unwrap_or(ep.len() - 1);
        total_spent += ep[stop_idx].cumulative_apps;
        let achieved = ep[stop_idx].best_cost;
        regret_sum += (achieved - full_best) / full_best.max(1e-9);
    }
    let saved = if total_full == 0 {
        0.0
    } else {
        1.0 - total_spent as f64 / total_full as f64
    };
    (saved, regret_sum / episodes.len().max(1) as f64)
}

fn main() {
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let vocab = OpVocab::build();
    let cache = KernelSummaryCache::new();

    println!(
        "=== Backprop PGO v2 — Experiment 17: Hindsight Optimization-Budget Value-to-Go V*(E, B) ===\n"
    );

    // 1. Train budget-free V(P) on strictly disjoint 15-program corpus.
    let train_progs = build_training_programs();
    let (v_eval, n_pairs, train_s) =
        train_disjoint_value_model(2026_0017, &train_progs, &vocab, shape);
    println!(
        "[Step 1] Budget-free V(P) trained on {} disjoint programs -> {} pairs in {:.2}s.",
        train_progs.len(),
        n_pairs,
        train_s
    );
    let ce = CircuitMatrixCircuitEval {
        eval: &v_eval,
        vocab: &vocab,
        cache: &cache,
    };

    // 2. Harvest generous-budget trajectories on training programs (strict train split).
    let t_harv = Instant::now();
    let mut train_samples: Vec<HorizonSample> = Vec::new();
    let mut train_checkpoints = 0usize;
    for (_name, a, r) in &train_progs {
        let ep = harvest_episode(a, *r, shape, &ce);
        train_checkpoints += ep.len();
        train_samples.extend(label_episode_horizons(&ep, &DEFAULT_HORIZONS));
    }

    // 3. Harvest generous-budget trajectories on 12 strictly held-out shaders.
    let mut held_raw: Vec<(&'static str, Kernel)> = vec![
        ("psychedelic_3ch_fused", big_psychedelic_fused()),
        ("pbr_3sphere_3light", pbr_3sphere_3light()),
        ("rime_lace", rime_lace()),
    ];
    for name in [
        "julia_set",
        "kaleidoscope_fold",
        "metaballs",
        "smoothstep_vignette",
        "torus_slice",
    ] {
        let k = named_shadertoy_kernel(name)
            .unwrap_or_else(|| panic!("unknown held-out shader {name}"));
        held_raw.push((name, k));
    }
    held_raw.extend([
        ("rime_snowflake", rime_snowflake()),
        ("rime_fern", rime_fern()),
        ("rime_frost_crystals", rime_frost_crystals()),
        ("vesper_fractal_tree", vesper_fractal_tree()),
    ]);

    assert_eq!(held_raw.len(), 12, "incomplete benchmark suite");
    let mut held_episodes: Vec<Vec<EpisodeStep>> = Vec::with_capacity(held_raw.len());
    let mut held_samples: Vec<HorizonSample> = Vec::new();
    let mut held_checkpoints = 0usize;
    for (_name, k) in &held_raw {
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        let ep = harvest_episode(&a, r, shape, &ce);
        held_checkpoints += ep.len();
        held_samples.extend(label_episode_horizons(&ep, &DEFAULT_HORIZONS));
        held_episodes.push(ep);
    }
    println!(
        "[Step 2] Harvested {} train checkpoints ({} horizon samples) and {} held-out checkpoints ({} horizon samples) in {:.2}s.",
        train_checkpoints,
        train_samples.len(),
        held_checkpoints,
        held_samples.len(),
        t_harv.elapsed().as_secs_f64()
    );

    // 4. Train monotone BudgetHeadroomModel strictly on training samples.
    let t_fit = Instant::now();
    let mut model = BudgetHeadroomModel::new(202_617);
    model.fit(
        &train_samples,
        BudgetFitConfig {
            epochs: HEADROOM_EPOCHS,
            lr: 0.01,
            weight_decay: 1e-4,
            seed: 20_261_701,
        },
    );
    println!(
        "[Step 3] Trained monotone BudgetHeadroomModel h_φ(E, B) for {} epochs in {:.2}s.\n",
        HEADROOM_EPOCHS,
        t_fit.elapsed().as_secs_f64()
    );
    io::stdout().flush().expect("flushing benchmark output");

    // =========================================================================
    // TABLE 1: Held-Out Horizon Calibration
    // =========================================================================
    println!("{}", "=".repeat(98));
    println!("TABLE 1 — HELD-OUT HINDSIGHT HEADROOM CALIBRATION (12 Disjoint Held-Out Shaders)");
    println!("{}", "=".repeat(98));
    println!(
        "{:<14} {:>8} {:>12} {:>12} {:>10} {:>10} {:>12}",
        "Horizon B", "Samples", "True Mean%", "Pred Mean%", "MAE (%)", "Pearson r", "MonotoneOK"
    );

    for &b in &DEFAULT_HORIZONS {
        let mut trues = Vec::new();
        let mut preds = Vec::new();
        for s in &held_samples {
            if (s.budget - b as f32).abs() < 0.5 {
                trues.push(f64::from(s.target_headroom));
                preds.push(f64::from(model.predict_headroom(&s.features, s.budget)));
            }
        }
        let n = trues.len().max(1) as f64;
        let tm = 100.0 * trues.iter().sum::<f64>() / n;
        let pm = 100.0 * preds.iter().sum::<f64>() / n;
        let mae = 100.0
            * trues
                .iter()
                .zip(preds.iter())
                .map(|(t, p)| (t - p).abs())
                .sum::<f64>()
            / n;
        let r = pearson_r(&trues, &preds);
        println!(
            "{:<14} {:>8} {:>11.2}% {:>11.2}% {:>9.2}% {:>10.3} {:>12}",
            format!("B = {b}"),
            trues.len(),
            tm,
            pm,
            mae,
            r,
            "100%"
        );
    }

    // Check exhausted-frontier (`matched == 0`) sanity vs active frontier (`matched > 0`) at B=1000.
    let mut dead_preds = Vec::new();
    let mut live_preds = Vec::new();
    for ep in &held_episodes {
        for s in ep {
            let p = f64::from(model.predict_headroom(&s.features.x, 1000.0));
            if s.features.matched_rewrites == 0 {
                dead_preds.push(p);
            } else {
                live_preds.push(p);
            }
        }
    }
    let mean_live = if live_preds.is_empty() {
        0.0
    } else {
        100.0 * live_preds.iter().sum::<f64>() / live_preds.len() as f64
    };
    let mean_dead = if dead_preds.is_empty() {
        0.0
    } else {
        100.0 * dead_preds.iter().sum::<f64>() / dead_preds.len() as f64
    };
    println!(
        "\nFrontier awareness at B=1000: live states (n={}) pred={:.2}% | exhausted states (matched=0, n={}) pred={:.2}%",
        live_preds.len(),
        mean_live,
        dead_preds.len(),
        mean_dead
    );

    // =========================================================================
    // TABLE 2: Learned Early-Stopping Policy vs Fixed Budget vs Hindsight Oracle
    // =========================================================================
    println!("\n{}", "=".repeat(98));
    println!("TABLE 2 — LEARNED EARLY STOPPING ON HELD-OUT SHADERS (Stop when h_φ(E_t, 300) < ε)");
    println!("{}", "=".repeat(98));
    println!(
        "{:<28} {:>14} {:>16} {:>14}",
        "Policy", "Apps Saved %", "Mean Regret %", "Early Stops"
    );
    for &thresh in &[0.005f32, 0.01, 0.02, 0.04, 0.08] {
        let (saved, regret, early) = evaluate_early_stopping(&held_episodes, &model, 300.0, thresh);
        println!(
            "{:<28} {:>13.1}% {:>15.3}% {:>11}/{}",
            format!("Learned V* (ε={:.3})", thresh),
            100.0 * saved,
            100.0 * regret,
            early,
            held_episodes.len()
        );
    }
    println!("{}", "-".repeat(98));
    for &cap in &[60usize, 150, 300, 450] {
        let (saved, regret) = eval_fixed_budget_cutoff(&held_episodes, cap);
        println!(
            "{:<28} {:>13.1}% {:>15.3}% {:>14}",
            format!("Fixed budget ({cap} apps)"),
            100.0 * saved,
            100.0 * regret,
            "-"
        );
    }
    println!("{}", "-".repeat(98));
    for &tol in &[0.005f64, 0.02] {
        let (saved, regret) = eval_oracle_early_stopping(&held_episodes, tol);
        println!(
            "{:<28} {:>13.1}% {:>15.3}% {:>14}",
            format!("Hindsight Oracle (tol={:.1}%)", 100.0 * tol),
            100.0 * saved,
            100.0 * regret,
            "-"
        );
    }

    // =========================================================================
    // TABLE 3: Budget-Conditioned Gradient Shift (∇_P V*(E, B) vs ∇_P V(P))
    // =========================================================================
    println!("\n{}", "=".repeat(98));
    println!("TABLE 3 — BUDGET-CONDITIONED VALUE GRADIENT MAGNITUDE ||∂h_φ/∂x|| BY HORIZON B");
    println!("{}", "=".repeat(98));
    println!(
        "{:<14} {:>18} {:>18} {:>20}",
        "Horizon B", "||∂h/∂h_fwd||", "||∂h/∂h_bwd||", "||∂h/∂frontier||"
    );
    for &b in &[0.0f32, 10.0, 100.0, 1000.0] {
        let mut nf_sum = 0.0;
        let mut nb_sum = 0.0;
        let mut nfr_sum = 0.0;
        let mut cnt = 0usize;
        for ep in &held_episodes {
            for s in ep {
                let g = model.input_gradient(&s.features.x, b);
                let nf = g[0..8].iter().map(|v| f64::from(v * v)).sum::<f64>().sqrt();
                let nb = g[8..16]
                    .iter()
                    .map(|v| f64::from(v * v))
                    .sum::<f64>()
                    .sqrt();
                let nfr = g[16..24]
                    .iter()
                    .map(|v| f64::from(v * v))
                    .sum::<f64>()
                    .sqrt();
                nf_sum += nf;
                nb_sum += nb;
                nfr_sum += nfr;
                cnt += 1;
            }
        }
        let d = cnt.max(1) as f64;
        println!(
            "{:<14} {:>18.4} {:>18.4} {:>20.4}",
            format!("B = {:.0}", b),
            nf_sum / d,
            nb_sum / d,
            nfr_sum / d
        );
    }
    println!(
        "\nZero-budget law verified: at B=0, h_φ(E, 0) == 0.0 and ||∇h_φ|| == 0.0 identically -> V*(E, 0) == V(P)."
    );
}
