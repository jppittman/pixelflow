//! Backprop PGO v2 — Experiment 13: Three Global Refinement Passes
//!
//! Controlled evaluation of synchronous global bulk refinement over frozen and
//! expanding e-graphs:
//! - Strictly disjoint training set (15 programs including branching) vs
//!   12 held-out evaluation shaders (8 Exp 12 continuity + 4 untouched Vesper/Rime).
//! - Cold AOT self-hosted JIT screener compilation separated from warm per-shader reuse.
//! - Table 1: Pass curve (`0, 1, 2, 3, 5` passes) on frozen `E` with per-pass
//!   marginal gain, simultaneous changes, cycle repairs, dirty fraction & stop reasons.
//! - Table 2: Controlled comparisons on frozen `E` — Bulk Global vs Sequential
//!   control, Batch-Split variant, DP Warm-Start control, Incremental NNUE vs Full
//!   Refresh replay on identical accepted edits, and Trained vs 3 Random Seeds vs
//!   Shuffled Rankings.
//! - Table 3: End-to-end matched-budget comparison — Merged `Production DP (PR #1620)`
//!   vs `Sequential Unified (Exp 12)` vs `Interleaved Global (Exp 13)`.
//! - Every execution time is measured in randomized interleaved Pass B rounds on a
//!   real 2D `64×64` lattice with median + IQR spread and full 4,096-pixel numerical
//!   verification (`max_abs`, `max_rel`, explicit NaN/Inf check).
//!
//! Run:
//!   `cargo run --release -p pixelflow-pipeline --example exp13_global_refinement`

use std::io::{self, Write};
use std::time::Instant;

use pixelflow_codegen::emit::compile as jit_compile;
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::circuit_eval::{CircuitMatrixCircuitEval, RefreshMode};
use pixelflow_pipeline::factor_pgo::{
    CircuitMatrixEvaluator, FactorDag, KernelSummaryCache, NodeTag, OpVocab,
};
use pixelflow_pipeline::global_refinement::{
    CompactGraphView, GlobalRefinementConfig, InterleavedConfig, InterleavedRunResult,
    ProductionBaseline, RefinementResult, ScreeningPolicy, SequentialConfig, StopReason,
    run_global_refinement, run_interleaved_refinement, run_sequential_refinement,
};
use pixelflow_pipeline::self_hosted_engine::SelfHostedMoveScreener;
use pixelflow_pipeline::shader_bench::named_shadertoy_kernel;
use pixelflow_pipeline::unified_optimizer::{UnifiedOptConfig, run_unified_circuit_optimizer};
use pixelflow_search::egraph::EGraph;

#[path = "support/lattice_training.rs"]
mod lattice_training;
use lattice_training::{TRAIN_EPOCHS, build_training_programs, train_disjoint_value_model};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;

const INTERLEAVED_ROUNDS: usize = 9;

const RANDOM_SEEDS: [u64; 3] = [101, 202, 303];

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

    // Exp 12 continuity rime_lace (exact same definition as exp12/exp13_audit)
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

    // Synthetic branching training kernel (strictly in training only, never in eval!)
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

// ── Numerical Check & Interleaved Timing ────────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct NumCheck {
    max_abs: f32,
    max_rel: f32,
    nonfinite_mismatches: usize,
}

fn check_full_pixels(reference: &[f32], cand: &[f32]) -> NumCheck {
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut nonfinite_mismatches = 0usize;
    for (&r, &c) in reference.iter().zip(cand.iter()) {
        if !r.is_finite() || !c.is_finite() {
            if !(r.is_nan() && c.is_nan())
                && !(r.is_infinite() && c.is_infinite() && r.signum() == c.signum())
            {
                nonfinite_mismatches += 1;
            }
            continue;
        }
        let abs = (r - c).abs();
        let rel = abs / (1.0 + r.abs().max(c.abs()));
        if abs > max_abs {
            max_abs = abs;
        }
        if rel > max_rel {
            max_rel = rel;
        }
    }
    NumCheck {
        max_abs,
        max_rel,
        nonfinite_mismatches,
    }
}

fn median_and_iqr(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    let med = v[n / 2];
    let q1 = v[n / 4];
    let q3 = v[(3 * n) / 4];
    (med, q3 - q1)
}

#[derive(Clone, Copy, Debug)]
struct InterleavedTiming {
    median_ns: f64,
    iqr_ns: f64,
    num: NumCheck,
}

/// Compile every variant upfront, verify ALL 4,096 pixels against variant 0 (Source),
/// calibrate one shared rep count, and measure all variants in randomized interleaved
/// order across `INTERLEAVED_ROUNDS` rounds.
fn bench_interleaved_pool(
    variants: &[(ExprArena, ExprId)],
    shape: LatticeShape,
    seed: u64,
) -> Vec<InterleavedTiming> {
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
                .map(|d| d.default.expect("benchmark requires a bound uniform"))
                .collect();
            (ck, u)
        })
        .collect();

    let mut out = vec![0.0f32; total_pixels];
    let mut ref_pixels = Vec::new();
    let mut checks = Vec::with_capacity(compiled.len());

    // Warm up every compiled kernel once & capture full 4,096-pixel reference check.
    for (i, (ck, u)) in compiled.iter().enumerate() {
        let ctx = [u.as_ptr(), origin.as_ptr()];
        for _ in 0..2 {
            unsafe { ck.code.call(ctx.as_ptr(), out.as_mut_ptr(), stride) };
        }
        if i == 0 {
            ref_pixels = out.clone();
            checks.push(NumCheck {
                max_abs: 0.0,
                max_rel: 0.0,
                nonfinite_mismatches: 0,
            });
        } else {
            checks.push(check_full_pixels(&ref_pixels, &out));
        }
    }

    // Calibrate one shared rep count from variant 0 (~300 µs per measurement).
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

    for _round in 0..INTERLEAVED_ROUNDS {
        // Fisher-Yates shuffle variant order every round!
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

    samples
        .into_iter()
        .zip(checks)
        .map(|(s, num)| {
            let (median_ns, iqr_ns) = median_and_iqr(s);
            InterleavedTiming {
                median_ns,
                iqr_ns,
                num,
            }
        })
        .collect()
}

fn stop_short(s: StopReason) -> &'static str {
    match s {
        StopReason::MaxPasses => "MaxPass",
        StopReason::NoChange => "NoChg",
        StopReason::RepeatedSelection => "Repeat",
        StopReason::RejectedBatch => "Reject",
    }
}

struct EvalShader {
    name: &'static str,
    group: &'static str,
    orig_arena: ExprArena,
    orig_root: ExprId,
    frozen_egraph: EGraph,
    prod_sat_ms: f64,
    prod_dp_ms: f64,
    prod_dp_arena: ExprArena,
    prod_dp_root: ExprId,
    prod_dp_ex_sigma: Vec<usize>,
    view: CompactGraphView,
    witness_sigma: Vec<usize>,
    witness_repairs: usize,
}

fn main() {
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let vocab = OpVocab::build();
    let cache = KernelSummaryCache::new();

    println!("=== Backprop PGO v2 — Experiment 13: Three Global Refinement Passes ===\n");

    // 1. Cold AOT compile of SelfHostedMoveScreener (measured separately from warm extraction!).
    let t_aot = Instant::now();
    let mut screener = SelfHostedMoveScreener::compile(512);
    let screener_aot_ms = t_aot.elapsed().as_nanos() as f64 / 1e6;
    println!(
        "[Cold AOT] SelfHostedMoveScreener(512) compiled once in {:.2} ms (reused warmly across all passes).",
        screener_aot_ms
    );

    // 2. Train frozen evaluator on strictly disjoint 15-program corpus.
    let (trained_eval, n_pairs, train_s) =
        train_disjoint_value_model(2026_0013, &build_training_programs(), &vocab, shape);
    println!(
        "[Train]    15 strictly disjoint programs (5 Named + 5 Bezier + 4 ShaderToy[0..4] + 1 branching) -> {} pairs, {} epochs in {:.2}s.\n",
        n_pairs, TRAIN_EPOCHS, train_s
    );
    io::stdout().flush().expect("flushing benchmark output");

    let ce_trained = CircuitMatrixCircuitEval {
        eval: &trained_eval,
        vocab: &vocab,
        cache: &cache,
    };
    let rand_evals: Vec<CircuitMatrixEvaluator> = RANDOM_SEEDS
        .iter()
        .map(|&s| CircuitMatrixEvaluator::new(&vocab, s))
        .collect();

    // 3. Build 12 strictly held-out evaluation shaders & freeze ONE Production E-graph per shader.
    let mut raw_suite: Vec<(&'static str, &'static str, Kernel)> = vec![
        ("psychedelic_3ch_fused", "Exp12", big_psychedelic_fused()),
        ("pbr_3sphere_3light", "Exp12", pbr_3sphere_3light()),
        ("rime_lace", "Exp12", rime_lace()),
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
        raw_suite.push((name, "Exp12", k));
    }
    raw_suite.extend([
        ("rime_snowflake", "HeldOut", rime_snowflake()),
        ("rime_fern", "HeldOut", rime_fern()),
        ("rime_frost_crystals", "HeldOut", rime_frost_crystals()),
        ("vesper_fractal_tree", "HeldOut", vesper_fractal_tree()),
    ]);

    assert_eq!(raw_suite.len(), 12, "incomplete benchmark suite");
    let mut shaders: Vec<EvalShader> = Vec::with_capacity(raw_suite.len());
    for (name, group, k) in raw_suite {
        let mut orig_arena = ExprArena::new();
        let orig_root = orig_arena.splice_term(k.term());

        let ProductionBaseline {
            graph: frozen_egraph,
            witness: ins,
            arena: prod_dp_arena,
            root: prod_dp_root,
            selected: dp_ex,
            saturation,
            extraction,
        } = ProductionBaseline::measure(orig_arena.term(orig_root), shape)
            .unwrap_or_else(|e| panic!("production declined {name}: {e:?}"));
        let root_class = ins.root;
        let prod_sat_ms = saturation.as_secs_f64() * 1e3;
        let prod_dp_ms = extraction.as_secs_f64() * 1e3;

        let view = CompactGraphView::try_from_egraph(
            &frozen_egraph,
            root_class,
            orig_arena.uniforms().to_vec(),
        )
        .unwrap();
        let comp = view.deterministic_acyclic_completion();
        let (witness_sigma, witness_repairs) =
            view.witness_from_inserted(&ins, &frozen_egraph, &comp);
        let prod_dp_ex_sigma = view.sigma_from_optimized(&dp_ex, &comp);

        shaders.push(EvalShader {
            name,
            group,
            orig_arena,
            orig_root,
            frozen_egraph,
            prod_sat_ms,
            prod_dp_ms,
            prod_dp_arena,
            prod_dp_root,
            prod_dp_ex_sigma,
            view,
            witness_sigma,
            witness_repairs,
        });
    }

    // 4. Run ALL treatments per shader, then time EVERY treatment together in ONE
    //    randomized interleaved Pass B pool per shader!
    // Variant indices inside each shader's interleaved timing pool:
    //   0: Source (reference for numerical check)
    //   1: Pass 0 (Witness)
    //   2: Global Pass 1 (Trained, Inc)
    //   3: Global Pass 2 (Trained, Inc)
    //   4: Global Pass 3 (Trained, Inc)
    //   5: Global Pass 5 (Trained, Inc)
    //   6: Global Pass 3 (SplitBatch, Trained, Inc)
    //   7: Sequential Control (3 grad passes, k=8)
    //   8: Sequential Control (16 grad passes, k=8)
    //   9: DP Warm-Start + Global Pass 3 (Trained, Inc)
    //  10: Production DP (PR #1620)
    //  11..14: Random Seeds 0, 1, 2 (Global Pass 3)
    //  14: Shuffled Rankings (Global Pass 3, Trained weights)
    //  15: Sequential Unified (Exp 12, Trained, 180 commits)
    //  16: Interleaved Global (Exp 13, Trained, 180 commits)
    const IDX_P0: usize = 1;
    const IDX_P1: usize = 2;
    const IDX_P2: usize = 3;
    const IDX_P3: usize = 4;
    const IDX_P5: usize = 5;
    const IDX_SPLIT: usize = 6;
    const IDX_SEQ3: usize = 7;
    const IDX_SEQ16: usize = 8;
    const IDX_DPWS: usize = 9;
    const IDX_DP: usize = 10;
    const IDX_R0: usize = 11;
    const IDX_R1: usize = 12;
    const IDX_R2: usize = 13;
    const IDX_SHUF: usize = 14;
    const IDX_UNIF: usize = 15;
    const IDX_INTL: usize = 16;

    struct ShaderOutcome {
        name: &'static str,
        group: &'static str,
        minted: usize,
        canon: usize,
        witness_repairs: usize,
        prod_sat_ms: f64,
        prod_dp_ms: f64,
        r_p: [RefinementResult; 5], // passes 0, 1, 2, 3, 5
        r_p3_full: RefinementResult,
        r_split: RefinementResult,
        r_seq3: RefinementResult,
        r_seq16: RefinementResult,
        r_dpws: RefinementResult,
        r_rand: [RefinementResult; 3],
        r_shuf: RefinementResult,
        unif_ms: f64,
        unif_cls: usize,
        unif_rw: usize,
        unif_adopt: usize,
        intl_res: InterleavedRunResult,
        intl_ms: f64,
        timings: Vec<InterleavedTiming>,
    }

    let mut outcomes: Vec<ShaderOutcome> = Vec::with_capacity(shaders.len());

    for sh in &shaders {
        let mut run_passes = |max_passes: usize, mode: RefreshMode, split: bool| {
            run_global_refinement(
                &sh.view,
                sh.witness_sigma.clone(),
                &ce_trained,
                GlobalRefinementConfig {
                    max_passes,
                    refresh_mode: mode,
                    screening: ScreeningPolicy::Gradient,
                    split_rejected_batch: split,
                    accept_tol: 1e-6,
                },
                Some(&mut screener),
            )
        };

        let mut r0 = run_passes(0, RefreshMode::Incremental, false);
        let mut r1 = run_passes(1, RefreshMode::Incremental, false);
        let mut r2 = run_passes(2, RefreshMode::Incremental, false);
        let mut r3 = run_passes(3, RefreshMode::Incremental, false);
        let mut r5 = run_passes(5, RefreshMode::Incremental, false);
        let r3_full = run_passes(3, RefreshMode::Full, false);
        let mut r_split = run_passes(3, RefreshMode::Incremental, true);

        if r3.sigma != r3_full.sigma {
            eprintln!("DIVERGENCE on {}:", sh.name);
            eprintln!("  r3      passes: {:?}", r3.passes);
            eprintln!("  r3_full passes: {:?}", r3_full.passes);
            for cid in 0..r3.sigma.len() {
                if r3.sigma[cid] != r3_full.sigma[cid] {
                    eprintln!(
                        "  diff cid={} inc={} full={} active_inc={} active_full={}",
                        cid,
                        r3.sigma[cid],
                        r3_full.sigma[cid],
                        r3.state.active_slot[cid] != usize::MAX,
                        r3_full.state.active_slot[cid] != usize::MAX
                    );
                }
            }
            panic!("NNUE Incremental vs Full diverged on {}", sh.name);
        }

        let mut r_seq3 = run_sequential_refinement(
            &sh.view,
            sh.witness_sigma.clone(),
            &ce_trained,
            SequentialConfig {
                verify_k: 8,
                max_steps: 3,
                refresh_mode: RefreshMode::Incremental,
                ..SequentialConfig::default()
            },
            Some(&mut screener),
        );
        let mut r_seq16 = run_sequential_refinement(
            &sh.view,
            sh.witness_sigma.clone(),
            &ce_trained,
            SequentialConfig {
                verify_k: 8,
                max_steps: 16,
                refresh_mode: RefreshMode::Incremental,
                ..SequentialConfig::default()
            },
            Some(&mut screener),
        );
        let mut r_dpws = run_global_refinement(
            &sh.view,
            sh.prod_dp_ex_sigma.clone(),
            &ce_trained,
            GlobalRefinementConfig {
                max_passes: 3,
                refresh_mode: RefreshMode::Incremental,
                screening: ScreeningPolicy::Gradient,
                split_rejected_batch: false,
                accept_tol: 1e-6,
            },
            Some(&mut screener),
        );

        let mut r_rand_vec = Vec::with_capacity(3);
        for re in &rand_evals {
            let ce_r = CircuitMatrixCircuitEval {
                eval: re,
                vocab: &vocab,
                cache: &cache,
            };
            r_rand_vec.push(run_global_refinement(
                &sh.view,
                sh.witness_sigma.clone(),
                &ce_r,
                GlobalRefinementConfig {
                    max_passes: 3,
                    refresh_mode: RefreshMode::Incremental,
                    screening: ScreeningPolicy::Gradient,
                    split_rejected_batch: false,
                    accept_tol: 1e-6,
                },
                Some(&mut screener),
            ));
        }
        let mut r_rand: [RefinementResult; 3] = r_rand_vec.try_into().unwrap();

        let mut r_shuf = run_global_refinement(
            &sh.view,
            sh.witness_sigma.clone(),
            &ce_trained,
            GlobalRefinementConfig {
                max_passes: 3,
                refresh_mode: RefreshMode::Incremental,
                screening: ScreeningPolicy::Shuffled(13_000),
                split_rejected_batch: false,
                accept_tol: 1e-6,
            },
            None,
        );

        // End-to-end matched-budget controls (180 rewrite commits max).
        let t_u = Instant::now();
        let (ua, ur, u_stats) = run_unified_circuit_optimizer(
            &sh.orig_arena,
            sh.orig_root,
            shape,
            &ce_trained,
            UnifiedOptConfig {
                max_rounds: 6,
                max_rewrite_commits: 180,
                verify_prospective_k: 16,
                commit_per_round: 30,
                verify_extraction_k: 12,
            },
        )
        .expect("unified optimizer failed");
        let unif_ms = t_u.elapsed().as_nanos() as f64 / 1e6;

        let t_i = Instant::now();
        let mut intl_res = run_interleaved_refinement(
            &sh.orig_arena,
            sh.orig_root,
            shape,
            &ce_trained,
            InterleavedConfig {
                max_rounds: 6,
                commit_per_round: 30,
                max_commits: 180,
                ..InterleavedConfig::default()
            },
            Some(&mut screener),
        )
        .expect("interleaved global optimizer failed");
        assert_eq!(intl_res.counters.materializations, 0);
        let (ia, ir) = intl_res
            .try_materialize_once()
            .expect("materialize interleaved");
        assert_eq!(intl_res.counters.materializations, 1);
        let intl_ms = t_i.elapsed().as_nanos() as f64 / 1e6;

        // Materialize each winning selection ONCE into the per-shader interleaved timing pool.
        let pool: Vec<(ExprArena, ExprId)> = vec![
            (sh.orig_arena.clone(), sh.orig_root),
            r0.materialize_once(),
            r1.materialize_once(),
            r2.materialize_once(),
            r3.materialize_once(),
            r5.materialize_once(),
            r_split.materialize_once(),
            r_seq3.materialize_once(),
            r_seq16.materialize_once(),
            r_dpws.materialize_once(),
            (sh.prod_dp_arena.clone(), sh.prod_dp_root),
            r_rand[0].materialize_once(),
            r_rand[1].materialize_once(),
            r_rand[2].materialize_once(),
            r_shuf.materialize_once(),
            (ua, ur),
            (ia, ir),
        ];

        let timings = bench_interleaved_pool(&pool, shape, 0xE13_0000 + outcomes.len() as u64);

        outcomes.push(ShaderOutcome {
            name: sh.name,
            group: sh.group,
            minted: sh.frozen_egraph.num_classes(),
            canon: sh.view.num_classes(),
            witness_repairs: sh.witness_repairs,
            prod_sat_ms: sh.prod_sat_ms,
            prod_dp_ms: sh.prod_dp_ms,
            r_p: [r0, r1, r2, r3, r5],
            r_p3_full: r3_full,
            r_split,
            r_seq3,
            r_seq16,
            r_dpws,
            r_rand,
            r_shuf,
            unif_ms,
            unif_cls: u_stats.final_egraph_classes,
            unif_rw: u_stats.rewrites_committed,
            unif_adopt: u_stats.circuit_adoptions,
            intl_res,
            intl_ms,
            timings,
        });
    }

    // ── TABLE 1: PASS CURVE ON FROZEN E (Passes 0, 1, 2, 3, 5) ──────────────
    println!(
        "================================================================================================================="
    );
    println!(
        "TABLE 1 — PASS CURVE ON FROZEN E (Trained Weights, Warm SelfHostedMoveScreener, Incremental Refresh)"
    );
    println!(
        "================================================================================================================="
    );
    println!(
        "{:<22} {:>6} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} | {:>5} {:>5} {:>5} | {:>6} {:>7}",
        "Shader",
        "Minted",
        "Canon",
        "P0(ns)",
        "P1(ns)",
        "P2(ns)",
        "P3(ns)",
        "P5(ns)",
        "Chg1",
        "Chg2",
        "Chg3",
        "P3(ms)",
        "Stop@5"
    );
    let mut sum_p = [0.0f64; 5];
    let mut sum_p_ms = [0.0f64; 5];
    let mut sum_p_s = [0.0f64; 5];
    let mut sum_iqr = [0.0f64; 5];
    let mut sum_chg_pass = [0usize; 5];
    let mut sum_repairs = 0usize;
    let mut max_abs_any = 0.0f32;
    let mut max_rel_any = 0.0f32;
    let mut tot_nonfinite = 0usize;

    for o in &outcomes {
        let idxs = [IDX_P0, IDX_P1, IDX_P2, IDX_P3, IDX_P5];
        for (slot, &vi) in idxs.iter().enumerate() {
            sum_p[slot] += o.timings[vi].median_ns;
            sum_iqr[slot] += o.timings[vi].iqr_ns;
            sum_p_ms[slot] += o.r_p[slot].total_us / 1000.0;
            sum_p_s[slot] += o.r_p[slot].final_cost;
        }
        for t in &o.timings {
            if t.num.max_abs > max_abs_any {
                max_abs_any = t.num.max_abs;
            }
            if t.num.max_rel > max_rel_any {
                max_rel_any = t.num.max_rel;
            }
            tot_nonfinite += t.num.nonfinite_mismatches;
        }
        let chg = |k: usize| -> usize {
            o.r_p[4]
                .passes
                .get(k)
                .filter(|p| p.accepted)
                .map_or(0, |p| p.simultaneous_changes)
        };
        for (k, slot) in sum_chg_pass.iter_mut().enumerate() {
            *slot += chg(k);
        }
        sum_repairs += o.r_p[4].passes.iter().map(|p| p.repairs).sum::<usize>() + o.witness_repairs;
        println!(
            "{:<22} {:>6} {:>6} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} | {:>5} {:>5} {:>5} | {:>6.2} {:>7}",
            o.name,
            o.minted,
            o.canon,
            o.timings[IDX_P0].median_ns,
            o.timings[IDX_P1].median_ns,
            o.timings[IDX_P2].median_ns,
            o.timings[IDX_P3].median_ns,
            o.timings[IDX_P5].median_ns,
            chg(0),
            chg(1),
            chg(2),
            o.r_p[3].total_us / 1000.0,
            stop_short(o.r_p[4].stop_reason)
        );
    }
    println!(
        "-----------------------------------------------------------------------------------------------------------------"
    );
    println!(
        "{:<22} {:>6} {:>6} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} | {:>5} {:>5} {:>5} | {:>6.2}",
        "TOTAL (12 Shaders)",
        "",
        "",
        sum_p[0],
        sum_p[1],
        sum_p[2],
        sum_p[3],
        sum_p[4],
        sum_chg_pass[0],
        sum_chg_pass[1],
        sum_chg_pass[2],
        sum_p_ms[3]
    );
    println!("\nPass Curve Summary (Aggregate across all 12 held-out shaders):");
    println!(
        "{:<8} {:>10} {:>10} {:>10} {:>12} {:>12} {:>10}",
        "Passes", "Exec(ns)", "SumIQR", "DeltaPrev", "RawCost(S)", "Extract(ms)", "AccChanges"
    );
    for (slot, lbl) in [
        (0, "Pass 0"),
        (1, "Pass 1"),
        (2, "Pass 2"),
        (3, "Pass 3"),
        (4, "Pass 5"),
    ] {
        let prev = if slot == 0 { sum_p[0] } else { sum_p[slot - 1] };
        let delta = sum_p[slot] - prev;
        let chg = if slot == 0 {
            0
        } else if slot < 4 {
            sum_chg_pass[slot - 1]
        } else {
            sum_chg_pass[3] + sum_chg_pass[4]
        };
        println!(
            "{:<8} {:>10.3} {:>10.3} {:>+10.3} {:>12.2} {:>12.2} {:>10}",
            lbl, sum_p[slot], sum_iqr[slot], delta, sum_p_s[slot], sum_p_ms[slot], chg
        );
    }
    println!(
        "Total cycle repairs (witness + passes): {} | Full 4096-px max_abs={:.2e} max_rel={:.2e} across 204 variants | nonfinite mismatches: {}\n",
        sum_repairs, max_abs_any, max_rel_any, tot_nonfinite
    );

    // ── TABLE 2A: CONTROLLED COMPARISONS ON FROZEN E ────────────────────────
    println!(
        "================================================================================================================="
    );
    println!(
        "TABLE 2A — CONTROLLED EXTRACTOR COMPARISONS ON IDENTICAL FROZEN E (12 Held-Out Shaders)"
    );
    println!(
        "================================================================================================================="
    );
    let sum_vi = |vi: usize| -> (f64, f64) {
        (
            outcomes.iter().map(|o| o.timings[vi].median_ns).sum(),
            outcomes.iter().map(|o| o.timings[vi].iqr_ns).sum(),
        )
    };
    let (e_p0, i_p0) = sum_vi(IDX_P0);
    let (e_p3, i_p3) = sum_vi(IDX_P3);
    let (e_sp, i_sp) = sum_vi(IDX_SPLIT);
    let (e_s3, i_s3) = sum_vi(IDX_SEQ3);
    let (e_s16, i_s16) = sum_vi(IDX_SEQ16);
    let (e_dpws, i_dpws) = sum_vi(IDX_DPWS);
    let (e_dp, i_dp) = sum_vi(IDX_DP);
    let (e_r0, _) = sum_vi(IDX_R0);
    let (e_r1, _) = sum_vi(IDX_R1);
    let (e_r2, _) = sum_vi(IDX_R2);
    let r_mean = (e_r0 + e_r1 + e_r2) / 3.0;
    let r_std = (((e_r0 - r_mean).powi(2) + (e_r1 - r_mean).powi(2) + (e_r2 - r_mean).powi(2))
        / 3.0)
        .sqrt();
    let (e_shuf, i_shuf) = sum_vi(IDX_SHUF);

    let ms_p3: f64 = outcomes.iter().map(|o| o.r_p[3].total_us / 1000.0).sum();
    let ms_p3_full: f64 = outcomes.iter().map(|o| o.r_p3_full.total_us / 1000.0).sum();
    let ms_sp: f64 = outcomes.iter().map(|o| o.r_split.total_us / 1000.0).sum();
    let ms_s3: f64 = outcomes.iter().map(|o| o.r_seq3.total_us / 1000.0).sum();
    let ms_s16: f64 = outcomes.iter().map(|o| o.r_seq16.total_us / 1000.0).sum();
    let ms_dpws: f64 = outcomes
        .iter()
        .map(|o| o.r_dpws.total_us / 1000.0 + o.prod_dp_ms)
        .sum();
    let ms_dp: f64 = outcomes.iter().map(|o| o.prod_dp_ms).sum();
    let ms_shuf: f64 = outcomes.iter().map(|o| o.r_shuf.total_us / 1000.0).sum();

    let cost_p0: f64 = outcomes.iter().map(|o| o.r_p[0].final_cost).sum();
    let cost_p3: f64 = outcomes.iter().map(|o| o.r_p[3].final_cost).sum();
    let cost_sp: f64 = outcomes.iter().map(|o| o.r_split.final_cost).sum();
    let cost_s3: f64 = outcomes.iter().map(|o| o.r_seq3.final_cost).sum();
    let cost_s16: f64 = outcomes.iter().map(|o| o.r_seq16.final_cost).sum();
    let cost_dpws: f64 = outcomes.iter().map(|o| o.r_dpws.final_cost).sum();
    let cost_shuf: f64 = outcomes.iter().map(|o| o.r_shuf.final_cost).sum();

    let grads_p3: usize = outcomes.iter().map(|o| o.r_p[3].gradients).sum();
    let grads_s3: usize = outcomes.iter().map(|o| o.r_seq3.gradients).sum();
    let grads_s16: usize = outcomes.iter().map(|o| o.r_seq16.gradients).sum();
    let scr_calls: usize = outcomes.iter().map(|o| o.r_p[3].screener_calls).sum();
    let scr_lanes: usize = outcomes.iter().map(|o| o.r_p[3].screener_lanes).sum();
    let scr_fb: usize = outcomes.iter().map(|o| o.r_p[3].screener_fallbacks).sum();

    println!(
        "{:<36} {:>10} {:>9} {:>11} {:>11} {:>8}",
        "Treatment (Frozen E)", "Exec(ns)", "SumIQR", "RawCost(S)", "Extract(ms)", "Grads"
    );
    println!(
        "{:<36} {:>10.3} {:>9.3} {:>11.2} {:>11.2} {:>8}",
        "Witness (Pass 0)", e_p0, i_p0, cost_p0, sum_p_ms[0], 0
    );
    println!(
        "{:<36} {:>10.3} {:>9.3} {:>11.2} {:>11.2} {:>8}",
        "Global 3-Pass (Trained, Inc)", e_p3, i_p3, cost_p3, ms_p3, grads_p3
    );
    println!(
        "{:<36} {:>10.3} {:>9.3} {:>11.2} {:>11.2} {:>8}",
        "Global 3-Pass (SplitBatch, Inc)",
        e_sp,
        i_sp,
        cost_sp,
        ms_sp,
        outcomes.iter().map(|o| o.r_split.gradients).sum::<usize>()
    );
    println!(
        "{:<36} {:>10.3} {:>9.3} {:>11.2} {:>11.2} {:>8}",
        "Sequential Control (3 steps, k=8)", e_s3, i_s3, cost_s3, ms_s3, grads_s3
    );
    println!(
        "{:<36} {:>10.3} {:>9.3} {:>11.2} {:>11.2} {:>8}",
        "Sequential Control (16 steps, k=8)", e_s16, i_s16, cost_s16, ms_s16, grads_s16
    );
    println!(
        "{:<36} {:>10.3} {:>9.3} {:>11.2} {:>11.2} {:>8}",
        "DP Warm-Start + Global 3-Pass",
        e_dpws,
        i_dpws,
        cost_dpws,
        ms_dpws,
        outcomes.iter().map(|o| o.r_dpws.gradients).sum::<usize>()
    );
    println!(
        "{:<36} {:>10.3} {:>9.3} {:>11} {:>11.2} {:>8}",
        "Production DP (PR #1620)", e_dp, i_dp, "—", ms_dp, 0
    );
    println!(
        "-----------------------------------------------------------------------------------------------------------------"
    );
    println!(
        "{:<36} {:>10.3} {:>9} {:>11} {:>11} {:>8}",
        "Random Weights (3 seeds, mean±std)",
        r_mean,
        format!("±{:.3}", r_std),
        "—",
        "—",
        outcomes
            .iter()
            .map(|o| o.r_rand[0].gradients)
            .sum::<usize>()
    );
    println!(
        "{:<36} {:>10.3} {:>9.3} {:>11.2} {:>11.2} {:>8}",
        "Shuffled Rankings (Trained weights)",
        e_shuf,
        i_shuf,
        cost_shuf,
        ms_shuf,
        outcomes.iter().map(|o| o.r_shuf.gradients).sum::<usize>()
    );
    println!(
        "\nSelfHostedMoveScreener stats (Global 3-Pass): calls={}  lanes={}  fallbacks={}  dp_runs=0  materializations=1/shader",
        scr_calls, scr_lanes, scr_fb
    );

    // ── TABLE 2B: NNUE INCREMENTAL VS FULL REFRESH REPLAY ───────────────────
    println!(
        "\n================================================================================================================="
    );
    println!(
        "TABLE 2B — NNUE INCREMENTAL VS FULL REFRESH REPLAY (Identical Accepted Edits, Global 3-Pass)"
    );
    println!(
        "================================================================================================================="
    );
    println!(
        "{:<22} {:>8} {:>9} {:>9} {:>8} {:>9} {:>9}",
        "Shader", "ExactEq", "Inc(ms)", "Full(ms)", "Speedup", "DirtyFrac", "Active"
    );
    let mut sum_dirty = 0usize;
    let mut sum_active = 0usize;
    for o in &outcomes {
        let inc_ms = o.r_p[3].total_us / 1000.0;
        let full_ms = o.r_p3_full.total_us / 1000.0;
        let d_sum: usize = o.r_p[3].passes.iter().map(|p| p.dirty_union).sum();
        let a_sum: usize = o.r_p[3].passes.iter().map(|p| p.active_count).sum();
        sum_dirty += d_sum;
        sum_active += a_sum;
        let frac = if a_sum > 0 {
            100.0 * d_sum as f64 / a_sum as f64
        } else {
            0.0
        };
        let avg_act = if !o.r_p[3].passes.is_empty() {
            a_sum / o.r_p[3].passes.len()
        } else {
            o.r_p[3].state.active.len()
        };
        println!(
            "{:<22} {:>8} {:>9.3} {:>9.3} {:>7.2}x {:>8.1}% {:>9}",
            o.name,
            o.r_p[3].sigma == o.r_p3_full.sigma,
            inc_ms,
            full_ms,
            full_ms / inc_ms.max(1e-9),
            frac,
            avg_act
        );
    }
    println!(
        "-----------------------------------------------------------------------------------------------------------------"
    );
    println!(
        "{:<22} {:>8} {:>9.3} {:>9.3} {:>7.2}x {:>8.1}%",
        "TOTAL",
        "12/12",
        ms_p3,
        ms_p3_full,
        ms_p3_full / ms_p3.max(1e-9),
        if sum_active > 0 {
            100.0 * sum_dirty as f64 / sum_active as f64
        } else {
            0.0
        }
    );

    // ── TABLE 3: END-TO-END MATCHED-BUDGET COMPARISON ───────────────────────
    println!(
        "\n================================================================================================================="
    );
    println!(
        "TABLE 3 — END-TO-END MATCHED-BUDGET COMPARISON (Sat + Extract Combined, 12 Held-Out Shaders)"
    );
    println!(
        "================================================================================================================="
    );
    println!(
        "{:<22} {:<7} | {:>7} {:>7} | {:>7} {:>7} {:>5} | {:>7} {:>7} {:>5}",
        "Shader",
        "Group",
        "ProdMs",
        "ProdNs",
        "UnifMs",
        "UnifNs",
        "Adpt",
        "IntlMs",
        "IntlNs",
        "Adpt"
    );
    let mut tot_prod_ms = 0.0;
    let mut tot_prod_ns = 0.0;
    let mut tot_unif_ms = 0.0;
    let mut tot_unif_ns = 0.0;
    let mut tot_intl_ms = 0.0;
    let mut tot_intl_ns = 0.0;
    let mut tot_u_ad = 0usize;
    let mut tot_i_ad = 0usize;
    let mut tot_u_rw = 0usize;
    let mut tot_i_rw = 0usize;
    let mut tot_u_cls = 0usize;
    let mut tot_i_cls = 0usize;
    let mut tot_p_cls = 0usize;

    let mut exp12_prod_ns = 0.0;
    let mut exp12_p3_ns = 0.0;
    let mut exp12_intl_ns = 0.0;
    let mut held_prod_ns = 0.0;
    let mut held_p3_ns = 0.0;
    let mut held_intl_ns = 0.0;

    for o in &outcomes {
        let p_ms = o.prod_sat_ms + o.prod_dp_ms;
        let p_ns = o.timings[IDX_DP].median_ns;
        let u_ns = o.timings[IDX_UNIF].median_ns;
        let i_ns = o.timings[IDX_INTL].median_ns;
        tot_prod_ms += p_ms;
        tot_prod_ns += p_ns;
        tot_unif_ms += o.unif_ms;
        tot_unif_ns += u_ns;
        tot_intl_ms += o.intl_ms;
        tot_intl_ns += i_ns;
        tot_u_ad += o.unif_adopt;
        tot_i_ad += o.intl_res.counters.accepted_changes;
        tot_u_rw += o.unif_rw;
        tot_i_rw += o.intl_res.counters.rewrites_committed;
        tot_u_cls += o.unif_cls;
        tot_i_cls += o.intl_res.final_classes;
        tot_p_cls += o.minted;

        if o.group == "Exp12" {
            exp12_prod_ns += p_ns;
            exp12_p3_ns += o.timings[IDX_P3].median_ns;
            exp12_intl_ns += i_ns;
        } else {
            held_prod_ns += p_ns;
            held_p3_ns += o.timings[IDX_P3].median_ns;
            held_intl_ns += i_ns;
        }

        println!(
            "{:<22} {:<7} | {:>7.2} {:>7.3} | {:>7.2} {:>7.3} {:>5} | {:>7.2} {:>7.3} {:>5}",
            o.name,
            o.group,
            p_ms,
            p_ns,
            o.unif_ms,
            u_ns,
            o.unif_adopt,
            o.intl_ms,
            i_ns,
            o.intl_res.counters.accepted_changes
        );
    }
    println!(
        "-----------------------------------------------------------------------------------------------------------------"
    );
    println!(
        "{:<22} {:<7} | {:>7.2} {:>7.3} | {:>7.2} {:>7.3} {:>5} | {:>7.2} {:>7.3} {:>5}",
        "TOTAL (12 Shaders)",
        "All",
        tot_prod_ms,
        tot_prod_ns,
        tot_unif_ms,
        tot_unif_ns,
        tot_u_ad,
        tot_intl_ms,
        tot_intl_ns,
        tot_i_ad
    );
    let tot_i_wrep: usize = outcomes
        .iter()
        .map(|o| o.intl_res.counters.witness_repairs)
        .sum();
    let tot_i_dup: usize = outcomes
        .iter()
        .map(|o| o.intl_res.counters.rewrites_duplicate_quota)
        .sum();
    let tot_i_fail: usize = outcomes
        .iter()
        .map(|o| o.intl_res.counters.rewrites_failed_apply)
        .sum();
    let tot_i_rec: usize = outcomes
        .iter()
        .map(|o| o.intl_res.counters.reconciliations)
        .sum();
    let tot_i_mat: usize = outcomes
        .iter()
        .map(|o| o.intl_res.counters.materializations)
        .sum();
    let tot_i_grad: usize = outcomes.iter().map(|o| o.intl_res.counters.gradients).sum();
    let tot_i_trials: usize = outcomes
        .iter()
        .map(|o| o.intl_res.counters.verified_trials)
        .sum();
    let tot_i_rebuilds: usize = outcomes
        .iter()
        .map(|o| o.intl_res.counters.full_circuit_builds)
        .sum();
    println!(
        "\nMinted e-class IDs: Prod={}  SeqUnif={} (rw={})  InterleavedGlobal={} (rw={}, dup_quota={}, fail_apply={}, reconc={}, witness_repairs={}, grads={}, trials={}, full_builds={}, mats={})",
        tot_p_cls,
        tot_u_cls,
        tot_u_rw,
        tot_i_cls,
        tot_i_rw,
        tot_i_dup,
        tot_i_fail,
        tot_i_rec,
        tot_i_wrep,
        tot_i_grad,
        tot_i_trials,
        tot_i_rebuilds,
        tot_i_mat
    );
    let tot_p3_builds: usize = outcomes
        .iter()
        .map(|o| o.r_p[3].counters.full_circuit_builds)
        .sum();
    let tot_p3_ovl: usize = outcomes
        .iter()
        .map(|o| o.r_p[3].counters.overlay_trials)
        .sum();
    let tot_s16_builds: usize = outcomes
        .iter()
        .map(|o| o.r_seq16.counters.full_circuit_builds)
        .sum();
    let tot_s16_ovl: usize = outcomes
        .iter()
        .map(|o| o.r_seq16.counters.overlay_trials)
        .sum();
    let tot_s16_reev: usize = outcomes
        .iter()
        .map(|o| o.r_seq16.counters.winner_re_evals)
        .sum();
    println!(
        "Incremental Zero-Rebuild Audit (12 shaders): Global3 full_builds={} overlay_trials={} | Seq16 full_builds={} overlay_trials={} winner_re_evals={}",
        tot_p3_builds, tot_p3_ovl, tot_s16_builds, tot_s16_ovl, tot_s16_reev
    );
    println!(
        "Group split — Exp12 (8 shaders): ProdDP={:.3} ns/px | Frozen Global3={:.3} ns/px | InterleavedGlobal={:.3} ns/px",
        exp12_prod_ns, exp12_p3_ns, exp12_intl_ns
    );
    println!(
        "Group split — Untouched HeldOut (4 shaders): ProdDP={:.3} ns/px | Frozen Global3={:.3} ns/px | InterleavedGlobal={:.3} ns/px",
        held_prod_ns, held_p3_ns, held_intl_ns
    );

    println!("\n=== STRUCTURAL PARITY TRACE (Pinned per-shader schedule digests) ===");
    println!(
        "{:<22} {:<10} {:>10} {:>10} {:>5} {:>5} {:>6} {:>6} {:>7} {:>18}",
        "Shader", "Schedule", "InitS", "FinalS", "Grad", "Cmt", "Chg", "Reb", "Stop", "DagHash"
    );
    let dag_hash = |a: &ExprArena, r: ExprId| -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let dag = FactorDag::from_arena(a, r);
        let mut h = DefaultHasher::new();
        dag.nodes.len().hash(&mut h);
        for n in &dag.nodes {
            match n.tag {
                NodeTag::Var(v) => (0u8, u64::from(v)).hash(&mut h),
                NodeTag::Param(p) => (1u8, u64::from(p)).hash(&mut h),
                NodeTag::Uniform(d) => (
                    2u8,
                    u64::from(
                        d.default
                            .expect("unbound uniform in benchmark DAG")
                            .to_bits(),
                    ),
                )
                    .hash(&mut h),
                NodeTag::Const(c) => (3u8, u64::from(c.to_bits())).hash(&mut h),
                NodeTag::Int(i) => (4u8, i as u32 as u64).hash(&mut h),
                NodeTag::Mask(b) => (5u8, u64::from(b)).hash(&mut h),
                NodeTag::Op(op) => (6u8, op as u64).hash(&mut h),
                NodeTag::Kernel(k) => {
                    7u8.hash(&mut h);
                    k.hash(&mut h);
                }
            }
            n.children.hash(&mut h);
        }
        h.finish()
    };
    for o in &outcomes {
        let print_row = |sched: &str, r: &RefinementResult| {
            let (a, rt) = r.state.circuit.to_arena();
            let chg: usize = r
                .passes
                .iter()
                .filter(|p| p.accepted)
                .map(|p| p.simultaneous_changes)
                .sum();
            println!(
                "{:<22} {:<10} {:>10.4} {:>10.4} {:>5} {:>5} {:>6} {:>6} {:>7} 0x{:016x}",
                o.name,
                sched,
                r.initial_cost,
                r.final_cost,
                r.gradients,
                r.commits,
                chg,
                r.circuit_rebuilds,
                stop_short(r.stop_reason),
                dag_hash(&a, rt)
            );
        };
        print_row("Global3", &o.r_p[3]);
        print_row("Split3", &o.r_split);
        print_row("Seq3", &o.r_seq3);
        print_row("Seq16", &o.r_seq16);
    }
}
