//! Backprop PGO v2 — Experiment 18: Budget-Conditioned Action-Value `Q(E, r, B)`
//! via Forked-Rollout Self-Play.
//!
//! Caller supplies a hard deterministic application budget `B`. Termination is
//! strictly deterministic: stop ONLY on quiescence or `remaining_budget == 0`.
//!
//! What we learn is how remaining budget `B` shifts the relative value of
//! candidate rewrite applications `r`:
//! - At `B = 0` (final application): `Q_φ(E, r, 0) == imm_term(r)` identically
//!   (exact Greedy immediate-gain ranking).
//! - At large `B` (`B = 16, 48`): signed `enable_head_φ(x_r, B)` can flip
//!   preference toward enabling/bridge rewrites that unlock deeper downstream
//!   simplifications, using purely structural circuit & frontier signals (zero
//!   rule names, zero `RewriteAction` enum matching).
//!
//! Run:
//!   `cargo run --release -p pixelflow-pipeline --example exp18_action_value_rollouts`

use std::io::{self, Write};
use std::time::Instant;

use pixelflow_codegen::emit::compile as jit_compile;
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::action_value::{
    ActionValueFitConfig, ActionValueModel, BudgetStopReason, BudgetedPolicy, BudgetedRunConfig,
    DEFAULT_ROLLOUT_HORIZONS, ForkPair, PairLossConfig, ProgramSpec, RolloutConfig,
    SnapshotRollout, build_matched_pairs, collect_forked_rollouts,
    collect_forked_rollouts_with_policy, compute_fork_census, evaluate_pairs_at_horizon,
    run_budgeted_optimizer,
};
use pixelflow_pipeline::circuit_eval::CircuitMatrixCircuitEval;
use pixelflow_pipeline::factor_pgo::{KernelSummaryCache, OpVocab};
use pixelflow_pipeline::shader_bench::named_shadertoy_kernel;
use pixelflow_search::egraph::decision::SearchModel;

#[path = "support/lattice_training.rs"]
mod lattice_training;
use lattice_training::{build_training_programs, check_pixels_rel, train_disjoint_value_model};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;
const INTERLEAVED_ROUNDS: usize = 9;

const EVAL_BUDGETS: [usize; 3] = [4, 16, 48];
const COMMIT_PER_ROUND: usize = 4;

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

fn interleaved_jit_bench(
    variants: &[(ExprArena, ExprId)],
    shape: LatticeShape,
    seed: u64,
) -> (Vec<f64>, Vec<f32>, usize) {
    let stride = shape.extent()[0] as usize;
    let total_pixels = (shape.extent()[0] * shape.extent()[1]) as usize;
    let origin = [0.0f32, 0.0f32];

    let compiled: Vec<_> = variants
        .iter()
        .map(|(a, r)| {
            let ck = jit_compile(a, *r, shape).expect("jit compile failed");
            let u: Vec<f32> = a
                .uniforms()
                .iter()
                .map(|d| d.default.unwrap_or(0.0))
                .collect();
            (ck, u)
        })
        .collect();

    let mut out = vec![0.0f32; total_pixels];
    let mut ref_px = Vec::new();
    let mut rels = Vec::with_capacity(compiled.len());
    let mut nonfinite = 0usize;

    for (i, (ck, u)) in compiled.iter().enumerate() {
        let ctx = [u.as_ptr(), origin.as_ptr()];
        for _ in 0..2 {
            unsafe { ck.code.call(ctx.as_ptr(), out.as_mut_ptr(), stride) };
        }
        if i == 0 {
            ref_px = out.clone();
            rels.push(0.0);
        } else {
            let (rel, nf) = check_pixels_rel(&ref_px, &out);
            nonfinite += nf;
            rels.push(rel);
        }
    }

    let mut reps = 2usize;
    {
        let (ref ck0, ref u0) = compiled[0];
        let ctx = [u0.as_ptr(), origin.as_ptr()];
        loop {
            let t0 = Instant::now();
            for _ in 0..reps {
                unsafe { ck0.code.call(ctx.as_ptr(), out.as_mut_ptr(), stride) };
            }
            if t0.elapsed().as_nanos() as u64 >= 300_000 || reps >= 4096 {
                break;
            }
            reps *= 2;
        }
    }

    let mut samples: Vec<Vec<f64>> = vec![Vec::with_capacity(INTERLEAVED_ROUNDS); compiled.len()];
    let mut order: Vec<usize> = (0..compiled.len()).collect();
    let mut rng = seed | 1;
    for _ in 0..INTERLEAVED_ROUNDS {
        for i in (1..order.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            order.swap(i, (rng as usize) % (i + 1));
        }
        for &idx in &order {
            let (ref ck, ref u) = compiled[idx];
            let ctx = [u.as_ptr(), origin.as_ptr()];
            let t0 = Instant::now();
            for _ in 0..reps {
                unsafe { ck.code.call(ctx.as_ptr(), out.as_mut_ptr(), stride) };
            }
            samples[idx].push(t0.elapsed().as_nanos() as f64 / (reps * total_pixels) as f64);
        }
    }
    std::hint::black_box(&out);

    let medians = samples
        .into_iter()
        .map(|mut s| {
            s.sort_by(|a, b| a.total_cmp(b));
            s[s.len() / 2]
        })
        .collect();
    (medians, rels, nonfinite)
}

fn build_held_out_shaders() -> Vec<(&'static str, ExprArena, ExprId)> {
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
        if let Some(k) = named_shadertoy_kernel(name) {
            held_raw.push((name, k));
        }
    }
    held_raw.extend([
        ("rime_snowflake", rime_snowflake()),
        ("rime_fern", rime_fern()),
        ("rime_frost_crystals", rime_frost_crystals()),
        ("vesper_fractal_tree", vesper_fractal_tree()),
    ]);

    held_raw
        .into_iter()
        .map(|(name, k)| {
            let mut a = ExprArena::new();
            let r = a.splice_term(k.term());
            (name, a, r)
        })
        .collect()
}

fn greedy_pair_accuracy(pairs: &[ForkPair], budget: f32, tol: f32) -> (usize, f64) {
    let mut non_tied = 0usize;
    let mut correct = 0usize;
    for p in pairs {
        if (p.budget - budget).abs() > 0.5 || p.delta_y.abs() <= tol {
            continue;
        }
        non_tied += 1;
        let dg = p.move_a.imm_score - p.move_b.imm_score;
        if (dg > 0.0 && p.delta_y > 0.0) || (dg < 0.0 && p.delta_y < 0.0) {
            correct += 1;
        }
    }
    let acc = if non_tied > 0 {
        correct as f64 / non_tied as f64
    } else {
        0.0
    };
    (non_tied, acc)
}

fn print_fork_examples(label: &str, snaps: &[SnapshotRollout], tol: f64) {
    let mut examples = Vec::new();
    for snap in snaps {
        if snap.forks.len() < 2 || snap.horizons.len() < 4 {
            continue;
        }
        let g = &snap.forks[snap.greedy_fork_idx];
        let last = snap.horizons.len() - 1;
        let g0 = g.costs_by_horizon[0];
        let g_last = g.costs_by_horizon[last];
        for (fi, f) in snap.forks.iter().enumerate() {
            if fi == snap.greedy_fork_idx {
                continue;
            }
            let f0 = f.costs_by_horizon[0];
            let f_last = f.costs_by_horizon[last];
            if f_last < g_last - tol {
                let strict = f0 > g0 + tol;
                let adv_pct = 100.0 * (g_last - f_last) / snap.base_cost.max(1e-9);
                examples.push((
                    adv_pct,
                    strict,
                    snap.shader_name.as_str(),
                    snap.snapshot_step,
                    snap.base_cost,
                    g0,
                    f0,
                    g_last,
                    f_last,
                ));
            }
        }
    }
    examples.sort_by(|a, b| b.0.total_cmp(&a.0));
    if examples.is_empty() {
        println!("  [{label}] No non-greedy fork beat greedy at B=48.");
        return;
    }
    println!(
        "  [{label}] Top non-greedy fork wins at B=48 (showing up to 5 of {}):",
        examples.len()
    );
    for (adv, strict, name, step, base, g0, f0, g48, f48) in examples.into_iter().take(5) {
        let kind = if strict {
            "STRICT-FLIP"
        } else {
            "TIE@0->WIN@48"
        };
        println!(
            "    {:<22} step={:<2} [{:<13}] base={:>6.2} | B=0: G={:>6.2} F={:>6.2} | B=48: G={:>6.2} F={:>6.2} (adv=+{:.2}%)",
            name, step, kind, base, g0, f0, g48, f48, adv
        );
    }
}

fn geomean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    let sum_ln: f64 = vals.iter().map(|v| v.max(1e-12).ln()).sum();
    (sum_ln / vals.len() as f64).exp()
}

fn main() {
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let vocab = OpVocab::build();
    let cache = KernelSummaryCache::new();

    println!("=== Backprop PGO v2 — Experiment 18: Budget-Conditioned Action-Value Q(E, r, B) ===");
    println!(
        "[Note] Fork rollout supervision uses the learned proxy V(P) cost model; hardware timing is only used for Step 1 V(P) fitting and final held-out JIT evaluation.\n"
    );

    // -------------------------------------------------------------------------
    // Step 1: Train budget-free physical cost model V(P) on disjoint train set
    // -------------------------------------------------------------------------
    let train_progs = build_training_programs();
    let held_shaders = build_held_out_shaders();
    let _search_model =
        SearchModel::from_cost_model(pixelflow_codegen::platform_cost_model().clone());
    let (v_eval, n_v_pairs, v_train_s) =
        train_disjoint_value_model(2026_0018, &train_progs, &vocab, shape);
    println!(
        "[Step 1] Budget-free V(P) trained on {} disjoint programs -> {} pairs in {:.2}s.",
        train_progs.len(),
        n_v_pairs,
        v_train_s
    );
    let ce = CircuitMatrixCircuitEval {
        eval: &v_eval,
        vocab: &vocab,
        cache: &cache,
    };

    // -------------------------------------------------------------------------
    // Step 2: Collect forked rollouts on Train (for fitting) & Held-Out (census)
    // -------------------------------------------------------------------------
    let t_roll = Instant::now();
    let train_roll_cfg = RolloutConfig {
        snapshot_steps: vec![0, 4, 12, 24, 36],
        forks_per_snapshot: 8,
        horizons: DEFAULT_ROLLOUT_HORIZONS.to_vec(),
        rollout_step_size: COMMIT_PER_ROUND,
        seed: 20_261_800,
    };
    let mut train_snaps = Vec::new();
    for (idx, (name, a, r)) in train_progs.iter().enumerate() {
        let mut cfg = train_roll_cfg.clone();
        cfg.seed = cfg.seed.wrapping_add(idx as u64 * 97);
        let spec = ProgramSpec {
            arena: a,
            root: *r,
            shape,
        };
        if let Ok(snaps) = collect_forked_rollouts(name, spec, &ce, &cfg) {
            train_snaps.extend(snaps);
        }
    }

    let held_roll_cfg = RolloutConfig {
        snapshot_steps: vec![0, 8, 20],
        forks_per_snapshot: 6,
        horizons: DEFAULT_ROLLOUT_HORIZONS.to_vec(),
        rollout_step_size: COMMIT_PER_ROUND,
        seed: 90_261_800,
    };
    let mut held_snaps = Vec::new();
    for (idx, (name, a, r)) in held_shaders.iter().enumerate() {
        let mut cfg = held_roll_cfg.clone();
        cfg.seed = cfg.seed.wrapping_add(idx as u64 * 131);
        let spec = ProgramSpec {
            arena: a,
            root: *r,
            shape,
        };
        if let Ok(snaps) = collect_forked_rollouts(name, spec, &ce, &cfg) {
            held_snaps.extend(snaps);
        }
    }

    let train_pairs = build_matched_pairs(&train_snaps);
    let held_pairs = build_matched_pairs(&held_snaps);
    println!(
        "[Step 2] Forked rollouts collected in {:.2}s: train={} snaps ({} pairs), held-out={} snaps ({} pairs).\n",
        t_roll.elapsed().as_secs_f64(),
        train_snaps.len(),
        train_pairs.len(),
        held_snaps.len(),
        held_pairs.len()
    );
    io::stdout().flush().ok();

    // -------------------------------------------------------------------------
    // TABLE 1: Honest Fork Census (Does Rewrite B exist in PixelFlow's e-graph?)
    // -------------------------------------------------------------------------
    let census_tol = 1e-5;
    let train_census = compute_fork_census(&train_snaps, census_tol);
    let held_census = compute_fork_census(&held_snaps, census_tol);

    println!("{}", "=".repeat(104));
    println!("TABLE 1 — HONEST FORK CENSUS (Does Non-Greedy 'Rewrite B' Beat Greedy at Larger B?)");
    println!("{}", "=".repeat(104));
    println!(
        "{:<16} {:>7} {:>8} {:>18} {:>22} {:>16}",
        "Split", "Horizon", "Snaps", "Any NonGreedy Win", "Strict Flip (Worse@0)", "Mean Win Adv%"
    );
    for (label, census) in [
        ("Train (15)", &train_census),
        ("Held-Out (12)", &held_census),
    ] {
        for &(b, any_w, strict_w, mean_adv) in &census.by_horizon {
            let n = census.total_snapshots.max(1) as f64;
            println!(
                "{:<16} {:>7} {:>8} {:>7}/{:<4} ({:>5.1}%) {:>8}/{:<4} ({:>5.1}%) {:>15.2}%",
                label,
                b,
                census.total_snapshots,
                any_w,
                census.total_snapshots,
                100.0 * any_w as f64 / n,
                strict_w,
                census.total_snapshots,
                100.0 * strict_w as f64 / n,
                100.0 * mean_adv
            );
        }
    }
    print_fork_examples("Train", &train_snaps, census_tol);
    print_fork_examples("Held-Out", &held_snaps, census_tol);
    println!();

    // -------------------------------------------------------------------------
    // Step 3: Iterated Forked-Rollout Self-Play (DAgger / Fitted Q-Iteration)
    // -------------------------------------------------------------------------
    // Round 1: fit Q_1 on base rollouts; Round 2: collect on-policy Q_1 forked
    // rollouts on the SAME training programs so Q_2 learns the self-consistent
    // equilibrium (preventing 1-step off-policy starvation of greedy moves).
    let t_fit = Instant::now();
    let fit_cfg = ActionValueFitConfig {
        epochs: 300,
        lr: 0.015,
        weight_decay: 1e-4,
        batch_size: 32,
        seed: 20_261_809,
        loss: PairLossConfig::default(),
    };
    let mut q_round1 = ActionValueModel::new(202_618);
    let fit1 = q_round1.fit(&train_pairs, fit_cfg);

    let mut selfplay_snaps = Vec::new();
    for (idx, (name, a, r)) in train_progs.iter().enumerate() {
        let mut cfg = train_roll_cfg.clone();
        cfg.seed = cfg.seed.wrapping_add(10_000 + idx as u64 * 97);
        let spec = ProgramSpec {
            arena: a,
            root: *r,
            shape,
        };
        if let Ok(snaps) = collect_forked_rollouts_with_policy(
            name,
            spec,
            &ce,
            BudgetedPolicy::ActionValue(&q_round1),
            &cfg,
        ) {
            selfplay_snaps.extend(snaps);
        }
    }
    let selfplay_pairs = build_matched_pairs(&selfplay_snaps);
    let mut all_train_pairs = Vec::with_capacity(train_pairs.len() + selfplay_pairs.len());
    all_train_pairs.extend_from_slice(&train_pairs);
    all_train_pairs.extend_from_slice(&selfplay_pairs);

    let mut q_model = ActionValueModel::new(202_619);
    let fit_summary = q_model.fit(
        &all_train_pairs,
        ActionValueFitConfig {
            seed: 20_261_819,
            ..fit_cfg
        },
    );
    println!(
        "[Step 3] Self-play training (2 iters) in {:.2}s: iter1({} pairs) loss {:.6}->{:.6}; iter2(+{} on-policy pairs = {}) loss {:.6}->{:.6}, imm_scale={:.4}.\n",
        t_fit.elapsed().as_secs_f64(),
        fit1.train_pairs,
        fit1.initial_loss,
        fit1.final_loss,
        selfplay_pairs.len(),
        fit_summary.train_pairs,
        fit_summary.initial_loss,
        fit_summary.final_loss,
        q_model.imm_scale()
    );

    // -------------------------------------------------------------------------
    // TABLE 2: Pairwise Ranking & Advantage Calibration (Train vs Held-Out)
    // -------------------------------------------------------------------------
    println!("{}", "=".repeat(104));
    println!("TABLE 2 — MATCHED-PAIR RANKING ACCURACY & ADVANTAGE CALIBRATION (Q_φ vs Greedy)");
    println!("{}", "=".repeat(104));
    println!(
        "{:<12} {:>7} {:>8} {:>9} {:>12} {:>12} {:>12}",
        "Split", "Horizon", "Pairs", "Non-Tied", "Greedy Acc%", "Q_φ Acc%", "Q_φ MAE%"
    );
    let pair_tol = 1e-4f32;
    for (label, pairs) in [("Train", &train_pairs), ("Held-Out", &held_pairs)] {
        for &b in &DEFAULT_ROLLOUT_HORIZONS {
            let (total, non_tied, q_acc, mae) =
                evaluate_pairs_at_horizon(&q_model, pairs, b as f32, pair_tol);
            let (_, g_acc) = greedy_pair_accuracy(pairs, b as f32, pair_tol);
            println!(
                "{:<12} {:>7} {:>8} {:>9} {:>11.1}% {:>11.1}% {:>11.3}%",
                label,
                b,
                total,
                non_tied,
                100.0 * g_acc,
                100.0 * q_acc,
                100.0 * mae
            );
        }
    }
    println!();
    io::stdout().flush().ok();

    // -------------------------------------------------------------------------
    // Step 4: Held-Out Fixed-Budget Evaluation + Live Apple Silicon JIT Bench
    // -------------------------------------------------------------------------
    #[derive(Clone, Debug)]
    struct PolicyShaderRow {
        shader: &'static str,
        budget: usize,
        source_cost: f64,
        source_ns: f64,
        greedy_cost: f64,
        greedy_ns: f64,
        fixed_cost: f64,
        fixed_ns: f64,
        q_cost: f64,
        q_ns: f64,
        greedy_commits: usize,
        fixed_commits: usize,
        q_commits: usize,
        q_stop: BudgetStopReason,
        q_decision_rounds: usize,
        q_top1_flips: usize,
        q_non_greedy_moves: usize,
        max_rel_err: f32,
        nonfinite: usize,
    }

    let mut all_rows: Vec<PolicyShaderRow> = Vec::new();
    let t_eval = Instant::now();

    for &budget in &EVAL_BUDGETS {
        for (sidx, (name, orig_a, orig_r)) in held_shaders.iter().enumerate() {
            let cfg = BudgetedRunConfig {
                total_budget: budget,
                commit_per_round: COMMIT_PER_ROUND,
                ..BudgetedRunConfig::with_budget(budget)
            };

            let spec = ProgramSpec {
                arena: orig_a,
                root: *orig_r,
                shape,
            };
            let mut r_greedy = run_budgeted_optimizer(spec, &ce, BudgetedPolicy::Greedy, cfg, None)
                .expect("greedy budgeted run failed");
            let mut r_fixed =
                run_budgeted_optimizer(spec, &ce, BudgetedPolicy::Fixed75_25, cfg, None)
                    .expect("fixed 75/25 budgeted run failed");
            let mut r_q =
                run_budgeted_optimizer(spec, &ce, BudgetedPolicy::ActionValue(&q_model), cfg, None)
                    .expect("action-value budgeted run failed");

            let (ga, gr) = r_greedy.try_materialize_once().unwrap();
            let (fa, fr) = r_fixed.try_materialize_once().unwrap();
            let (qa, qr) = r_q.try_materialize_once().unwrap();

            let variants = vec![(orig_a.clone(), *orig_r), (ga, gr), (fa, fr), (qa, qr)];
            let seed = 0x51A7_0000u64 ^ ((budget as u64) << 16) ^ (sidx as u64);
            let (medians, rels, nf) = interleaved_jit_bench(&variants, shape, seed);
            let max_rel = rels.into_iter().fold(0.0f32, f32::max);

            all_rows.push(PolicyShaderRow {
                shader: name,
                budget,
                source_cost: r_greedy.initial_cost,
                source_ns: medians[0],
                greedy_cost: r_greedy.final_cost,
                greedy_ns: medians[1],
                fixed_cost: r_fixed.final_cost,
                fixed_ns: medians[2],
                q_cost: r_q.final_cost,
                q_ns: medians[3],
                greedy_commits: r_greedy.total_commits,
                fixed_commits: r_fixed.total_commits,
                q_commits: r_q.total_commits,
                q_stop: r_q.stop_reason,
                q_decision_rounds: r_q.decision_rounds,
                q_top1_flips: r_q.top1_flips_from_greedy,
                q_non_greedy_moves: r_q.selected_non_greedy_moves,
                max_rel_err: max_rel,
                nonfinite: nf,
            });
        }
    }

    let total_nonfinite: usize = all_rows.iter().map(|r| r.nonfinite).sum();
    let worst_rel_err: f32 = all_rows
        .iter()
        .map(|r| r.max_rel_err)
        .fold(0.0f32, f32::max);
    println!(
        "[Step 4] Held-out fixed-budget JIT evaluation finished in {:.2}s (nonfinite={}, max_rel_err={:.2e}).\n",
        t_eval.elapsed().as_secs_f64(),
        total_nonfinite,
        worst_rel_err
    );

    // -------------------------------------------------------------------------
    // TABLE 3: Held-Out Fixed-Budget Summary across B in {4, 16, 48}
    // -------------------------------------------------------------------------
    println!("{}", "=".repeat(124));
    println!(
        "TABLE 3 — HELD-OUT FIXED-BUDGET EVALUATION (12 Disjoint Shaders, Interleaved 64x64 Apple Silicon JIT)"
    );
    println!("{}", "=".repeat(124));
    println!(
        "{:<7} {:<16} {:>9} {:>9} {:>10} {:>11} {:>11} {:>13} {:>13} {:>8}",
        "Budget",
        "Policy",
        "Mean V(P)",
        "ΔV vs Src",
        "Geo ns/px",
        "vs Src (x)",
        "vs Grdy (x)",
        "V W/T/L Grdy",
        "ns W/T/L Grdy",
        "Commits"
    );

    for &budget in &EVAL_BUDGETS {
        let rows: Vec<&PolicyShaderRow> = all_rows.iter().filter(|r| r.budget == budget).collect();
        let n = rows.len() as f64;
        let src_v: f64 = rows.iter().map(|r| r.source_cost).sum::<f64>() / n;
        let src_ns_geo = geomean(&rows.iter().map(|r| r.source_ns).collect::<Vec<_>>());
        let greedy_ns_geo = geomean(&rows.iter().map(|r| r.greedy_ns).collect::<Vec<_>>());

        type RowGetter = fn(&PolicyShaderRow) -> (f64, f64, usize);
        let policies: [(&str, RowGetter); 3] = [
            ("Greedy(dot/m)", |r| {
                (r.greedy_cost, r.greedy_ns, r.greedy_commits)
            }),
            ("Fixed 75/25", |r| {
                (r.fixed_cost, r.fixed_ns, r.fixed_commits)
            }),
            ("ActionValue Q", |r| (r.q_cost, r.q_ns, r.q_commits)),
        ];

        for (pname, get) in &policies {
            let mut sum_v = 0.0;
            let mut ns_list = Vec::with_capacity(rows.len());
            let mut sum_c = 0usize;
            let (mut vw, mut vt, mut vl) = (0usize, 0usize, 0usize);
            let (mut nw, mut nt, mut nl) = (0usize, 0usize, 0usize);

            for r in &rows {
                let (v, ns, c) = get(r);
                sum_v += v;
                ns_list.push(ns);
                sum_c += c;

                let v_tol = 1e-4 * r.source_cost.max(1.0);
                if v < r.greedy_cost - v_tol {
                    vw += 1;
                } else if v > r.greedy_cost + v_tol {
                    vl += 1;
                } else {
                    vt += 1;
                }

                // 1% relative noise band for live JIT W/T/L accounting.
                let ns_tol = 0.01 * r.greedy_ns;
                if ns < r.greedy_ns - ns_tol {
                    nw += 1;
                } else if ns > r.greedy_ns + ns_tol {
                    nl += 1;
                } else {
                    nt += 1;
                }
            }
            let mean_v = sum_v / n;
            let dv_pct = 100.0 * (mean_v - src_v) / src_v.max(1e-9);
            let ns_geo = geomean(&ns_list);
            let sp_src = src_ns_geo / ns_geo;
            let sp_grdy = greedy_ns_geo / ns_geo;
            println!(
                "{:<7} {:<16} {:>9.2} {:>+8.2}% {:>10.3} {:>10.3}x {:>10.3}x {:>4}/{:<3}/{:<4} {:>4}/{:<3}/{:<4} {:>8.1}",
                budget,
                pname,
                mean_v,
                dv_pct,
                ns_geo,
                sp_src,
                sp_grdy,
                vw,
                vt,
                vl,
                nw,
                nt,
                nl,
                sum_c as f64 / n
            );
        }
        println!("{}", "-".repeat(124));
    }
    println!();

    // -------------------------------------------------------------------------
    // TABLE 4: Per-Shader Breakdown at B = 48
    // -------------------------------------------------------------------------
    println!("{}", "=".repeat(134));
    println!("TABLE 4 — PER-SHADER HELD-OUT BREAKDOWN AT HARD BUDGET B = 48");
    println!("{}", "=".repeat(134));
    println!(
        "{:<22} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>11} {:>7}",
        "Shader",
        "Src ns",
        "Grdy V",
        "Grdy ns",
        "75/25 V",
        "75/25ns",
        "Q V",
        "Q ns",
        "Q/G ΔV%",
        "Q/G Δns%",
        "Top1Flips",
        "Stop"
    );
    for r in all_rows.iter().filter(|r| r.budget == 48) {
        let dv_pct = 100.0 * (r.q_cost - r.greedy_cost) / r.greedy_cost.max(1e-9);
        let dns_pct = 100.0 * (r.q_ns - r.greedy_ns) / r.greedy_ns.max(1e-9);
        let stop_str = match r.q_stop {
            BudgetStopReason::BudgetExhausted => "BUDGET",
            BudgetStopReason::Quiescence => "QUIESC",
        };
        println!(
            "{:<22} {:>7.3} {:>8.2} {:>8.3} {:>8.2} {:>8.3} {:>8.2} {:>8.3} {:>+7.2}% {:>+7.2}% {:>4}/{:<4}   {:>6}",
            r.shader,
            r.source_ns,
            r.greedy_cost,
            r.greedy_ns,
            r.fixed_cost,
            r.fixed_ns,
            r.q_cost,
            r.q_ns,
            dv_pct,
            dns_pct,
            r.q_top1_flips,
            r.q_decision_rounds,
            stop_str
        );
    }
    println!();

    // -------------------------------------------------------------------------
    // TABLE 5: Preference-Flip Analysis across B in {4, 16, 48}
    // -------------------------------------------------------------------------
    println!("{}", "=".repeat(118));
    println!(
        "TABLE 5 — PREFERENCE-FLIP ANALYSIS (How Often Q Flips Away From Greedy & Flip Win Rate)"
    );
    println!("{}", "=".repeat(118));
    println!(
        "{:<8} {:>16} {:>14} {:>14} {:>14} {:>14} {:>12} {:>12}",
        "Budget",
        "Top1 Flips/Rnds",
        "NonGrdy Moves",
        "Flipped Shdrs",
        "Flip V W/T/L",
        "Flip ns W/T/L",
        "Flip ΔV%",
        "Flip Δns%"
    );
    for &budget in &EVAL_BUDGETS {
        let rows: Vec<&PolicyShaderRow> = all_rows.iter().filter(|r| r.budget == budget).collect();
        let flips: usize = rows.iter().map(|r| r.q_top1_flips).sum();
        let rounds: usize = rows.iter().map(|r| r.q_decision_rounds).sum();
        let non_greedy_moves: usize = rows.iter().map(|r| r.q_non_greedy_moves).sum();

        let flipped: Vec<&PolicyShaderRow> = rows
            .into_iter()
            .filter(|r| r.q_top1_flips > 0 || r.q_non_greedy_moves > 0)
            .collect();

        let (mut vw, mut vt, mut vl) = (0usize, 0usize, 0usize);
        let (mut nw, mut nt, mut nl) = (0usize, 0usize, 0usize);
        let mut dv_sum = 0.0f64;
        let mut dns_sum = 0.0f64;
        for r in &flipped {
            let v_tol = 1e-4 * r.source_cost.max(1.0);
            if r.q_cost < r.greedy_cost - v_tol {
                vw += 1;
            } else if r.q_cost > r.greedy_cost + v_tol {
                vl += 1;
            } else {
                vt += 1;
            }
            let ns_tol = 0.01 * r.greedy_ns;
            if r.q_ns < r.greedy_ns - ns_tol {
                nw += 1;
            } else if r.q_ns > r.greedy_ns + ns_tol {
                nl += 1;
            } else {
                nt += 1;
            }
            dv_sum += 100.0 * (r.q_cost - r.greedy_cost) / r.greedy_cost.max(1e-9);
            dns_sum += 100.0 * (r.q_ns - r.greedy_ns) / r.greedy_ns.max(1e-9);
        }
        let fn_cnt = flipped.len().max(1) as f64;
        println!(
            "{:<8} {:>5}/{:<4} ({:>4.1}%) {:>14} {:>14} {:>4}/{:<3}/{:<4} {:>4}/{:<3}/{:<4} {:>+11.2}% {:>+11.2}%",
            budget,
            flips,
            rounds,
            100.0 * flips as f64 / rounds.max(1) as f64,
            non_greedy_moves,
            flipped.len(),
            vw,
            vt,
            vl,
            nw,
            nt,
            nl,
            if flipped.is_empty() {
                0.0
            } else {
                dv_sum / fn_cnt
            },
            if flipped.is_empty() {
                0.0
            } else {
                dns_sum / fn_cnt
            },
        );
    }
}
