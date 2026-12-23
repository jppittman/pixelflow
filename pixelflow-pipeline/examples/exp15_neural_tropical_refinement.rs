//! Backprop PGO v2 — Experiment 15: Neural-Priced Self-Hosted Tropical Global Refinement
//!
//! Head-to-head shootout comparing:
//! 1. `Source`          — Programmer's original factorization (4,096-pixel reference)
//! 2. `Prod DP`         — Merged Production DP (host platform prices + shared DAG and critical path)
//! 3. `Exp13 Global`    — 3-pass synchronous per-class gradient reselection + cycle repair + prefix split
//! 4. `Exp13 Seq(k=8)`  — Top-8 singleton hill climbing (`max_steps = 16`)
//! 5. `Exp15 Trop(Src)` — 3-pass Neural-Priced Self-Hosted Tropical Global (8 parallel trust-region
//!    lanes in PixelFlow's PR #1622 `UMin` + `UAddSat` JIT), starting from Source
//! 6. `Exp15 Trop(DP)`  — Same self-hosted tropical solver warm-started from Production DP
//!
//! All treatments run on the **exact same frozen saturated e-graphs** (12 strictly held-out
//! shaders) and the **exact same trained `CircuitMatrixEvaluator`** (trained on 15 strictly
//! disjoint programs), with randomized interleaved 64×64 2D lattice hardware timings and full
//! 4,096-pixel numerical checks.
//!
//! Run:
//!   `cargo run --release -p pixelflow-pipeline --example exp15_neural_tropical_refinement`

use std::io::{self, Write};
use std::time::Instant;

use pixelflow_codegen::emit::compile as jit_compile;
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::bitsliced_extract::BitSlicedEGraph;
use pixelflow_pipeline::circuit_eval::{CircuitMatrixCircuitEval, RefreshMode};
use pixelflow_pipeline::factor_pgo::{KernelSummaryCache, OpVocab};
use pixelflow_pipeline::finite_compiler_passes::{SelfHostedTropicalSlackEngine, SlackCapacity};
use pixelflow_pipeline::global_refinement::{
    CompactGraphView, GlobalRefinementConfig, ProductionBaseline, ScreeningPolicy,
    SequentialConfig, run_global_refinement, run_sequential_refinement,
};
use pixelflow_pipeline::self_hosted_engine::SelfHostedMoveScreener;
use pixelflow_pipeline::shader_bench::named_shadertoy_kernel;
use pixelflow_pipeline::tropical_refinement::{
    DEFAULT_TRUST_REGION_LANES, TropicalProblem, TropicalRefinementConfig,
    run_tropical_global_refinement,
};

#[path = "support/lattice_training.rs"]
mod lattice_training;
use lattice_training::{TRAIN_EPOCHS, build_training_programs, train_disjoint_value_model};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;

const INTERLEAVED_ROUNDS: usize = 9;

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

// ── Numerical Check & Interleaved Timing ────────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct NumCheck {
    max_rel: f32,
    nonfinite_mismatches: usize,
}

fn check_full_pixels(reference: &[f32], cand: &[f32]) -> NumCheck {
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
        if rel > max_rel {
            max_rel = rel;
        }
    }
    NumCheck {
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

    for (i, (ck, u)) in compiled.iter().enumerate() {
        let ctx = [u.as_ptr(), origin.as_ptr()];
        for _ in 0..2 {
            unsafe { ck.code.call(ctx.as_ptr(), out.as_mut_ptr(), stride) };
        }
        if i == 0 {
            ref_pixels = out.clone();
            checks.push(NumCheck {
                max_rel: 0.0,
                nonfinite_mismatches: 0,
            });
        } else {
            checks.push(check_full_pixels(&ref_pixels, &out));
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

    for _round in 0..INTERLEAVED_ROUNDS {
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

struct EvalShader {
    name: &'static str,
    orig_arena: ExprArena,
    orig_root: ExprId,
    prod_dp_arena: ExprArena,
    prod_dp_root: ExprId,
    prod_dp_sigma: Vec<usize>,
    view: CompactGraphView,
    bs: BitSlicedEGraph,
    witness_sigma: Vec<usize>,
}

fn main() {
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let vocab = OpVocab::build();
    let cache = KernelSummaryCache::new();

    println!(
        "=== Backprop PGO v2 — Experiment 15: Neural-Priced Self-Hosted Tropical Global Refinement ===\n"
    );

    // 1. Train frozen evaluator on strictly disjoint 15-program corpus (identical to Exp 13).
    let (trained_eval, n_pairs, train_s) =
        train_disjoint_value_model(2026_0013, &build_training_programs(), &vocab, shape);
    println!(
        "[Train]    15 strictly disjoint programs -> {} pairs, {} epochs in {:.2}s.",
        n_pairs, TRAIN_EPOCHS, train_s
    );
    let ce = CircuitMatrixCircuitEval {
        eval: &trained_eval,
        vocab: &vocab,
        cache: &cache,
    };

    // 2. Build 12 strictly held-out evaluation shaders & freeze ONE saturated e-graph per shader.
    let mut raw_suite: Vec<(&'static str, Kernel)> = vec![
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
        raw_suite.push((name, k));
    }
    raw_suite.extend([
        ("rime_snowflake", rime_snowflake()),
        ("rime_fern", rime_fern()),
        ("rime_frost_crystals", rime_frost_crystals()),
        ("vesper_fractal_tree", vesper_fractal_tree()),
    ]);

    assert_eq!(raw_suite.len(), 12, "incomplete benchmark suite");
    let mut shaders: Vec<EvalShader> = Vec::with_capacity(raw_suite.len());
    for (name, k) in raw_suite {
        let mut orig_arena = ExprArena::new();
        let orig_root = orig_arena.splice_term(k.term());

        let ProductionBaseline {
            graph: frozen_egraph,
            witness: ins,
            arena: prod_dp_arena,
            root: prod_dp_root,
            selected: dp_ex,
            ..
        } = ProductionBaseline::measure(orig_arena.term(orig_root), shape)
            .unwrap_or_else(|e| panic!("production declined {name}: {e:?}"));
        let root_class = ins.root;

        let view = CompactGraphView::try_from_egraph(
            &frozen_egraph,
            root_class,
            orig_arena.uniforms().to_vec(),
        )
        .unwrap();
        let bs = view.to_bitsliced_topology();
        let comp = view.deterministic_acyclic_completion();
        let (witness_sigma, _) = view.witness_from_inserted(&ins, &frozen_egraph, &comp);
        let prod_dp_sigma = view.sigma_from_optimized(&dp_ex, &comp);

        shaders.push(EvalShader {
            name,
            orig_arena,
            orig_root,
            prod_dp_arena,
            prod_dp_root,
            prod_dp_sigma,
            view,
            bs,
            witness_sigma,
        });
    }

    // 3. Cold AOT compile of both self-hosted engines ONCE for the entire 12-shader suite.
    let t_scr = Instant::now();
    let mut screener = SelfHostedMoveScreener::compile(512);
    let scr_aot_ms = t_scr.elapsed().as_secs_f64() * 1e3;

    let bs_refs: Vec<&BitSlicedEGraph> = shaders.iter().map(|s| &s.bs).collect();
    let cap = SlackCapacity::for_egraphs(&bs_refs, DEFAULT_TRUST_REGION_LANES.len());
    let t_trop = Instant::now();
    let mut tropical_engine = SelfHostedTropicalSlackEngine::compile(cap);
    let trop_aot_ms = t_trop.elapsed().as_secs_f64() * 1e3;
    let ir_trace = tropical_engine.ir_trace();
    let addrs_before = tropical_engine.resident_entry_addrs();

    println!(
        "[Cold AOT] SelfHostedMoveScreener(512): {:.2} ms | SelfHostedTropicalSlackEngine(8 lanes): {:.2} ms",
        scr_aot_ms, trop_aot_ms
    );
    println!("[IR Trace] Tropical engine PR #1622 ops: {:?}\n", ir_trace);
    io::stdout().flush().expect("flushing benchmark output");

    let exp13_global_cfg = GlobalRefinementConfig {
        max_passes: 3,
        refresh_mode: RefreshMode::Incremental,
        screening: ScreeningPolicy::Gradient,
        split_rejected_batch: true,
        accept_tol: 1e-6,
    };
    let exp13_seq_cfg = SequentialConfig {
        verify_k: 8,
        max_steps: 16,
        refresh_mode: RefreshMode::Incremental,
        screening: ScreeningPolicy::Gradient,
        accept_tol: 1e-6,
    };
    let trop_cfg = TropicalRefinementConfig {
        max_passes: 3,
        lanes: DEFAULT_TRUST_REGION_LANES.to_vec(),
        cost_scale: 512.0,
        accept_tol: 1e-6,
        refresh_mode: RefreshMode::Incremental,
        compute_slack_census: false,
    };

    // =========================================================================
    // TABLE 1: Surrogate Cost Optimization & Phase Breakdown (Trained Weights)
    // =========================================================================
    println!("{}", "=".repeat(134));
    println!(
        "TABLE 1 — SURROGATE OPTIMIZATION QUALITY (Trained Weights, 3 Passes on Frozen E-Graphs)"
    );
    println!("{}", "=".repeat(134));
    println!(
        "{:<22} {:>4} {:>5} {:>8} {:>9} {:>9} {:>9} {:>7} {:>4} {:>5} {:>5} {:>6} {:>7} {:>7} {:>7}",
        "Shader",
        "Cls",
        "Nodes",
        "InitS",
        "Exp13G%",
        "Exp13S%",
        "Exp15T%",
        "15vs13G",
        "Cyc",
        "Edits",
        "VLn",
        "RepMs",
        "JitMs",
        "VerMs",
        "TotMs"
    );

    let mut total_lane_wins_src = vec![0usize; DEFAULT_TRUST_REGION_LANES.len()];
    let mut total_lane_wins_dp = vec![0usize; DEFAULT_TRUST_REGION_LANES.len()];
    let mut total_overshot_rescues_src = 0usize;
    let mut solver_misses = 0usize;
    let mut total_accepted_passes_src = 0usize;
    let mut total_cycles = 0usize;
    let mut sum_init_s = 0.0f64;
    let mut sum_exp13g_s = 0.0f64;
    let mut sum_exp13s_s = 0.0f64;
    let mut sum_exp15t_s = 0.0f64;
    let mut sum_exp13g_ms = 0.0f64;
    let mut sum_exp13s_ms = 0.0f64;
    let mut sum_exp15t_ms = 0.0f64;

    // Collect materialized variants per shader for Table 2 hardware benchmarking.
    let mut hw_rows: Vec<(&'static str, Vec<InterleavedTiming>)> =
        Vec::with_capacity(shaders.len());

    for (sidx, sh) in shaders.iter().enumerate() {
        let mut r_g = run_global_refinement(
            &sh.view,
            sh.witness_sigma.clone(),
            &ce,
            exp13_global_cfg,
            Some(&mut screener),
        );
        let mut r_s = run_sequential_refinement(
            &sh.view,
            sh.witness_sigma.clone(),
            &ce,
            exp13_seq_cfg,
            Some(&mut screener),
        );
        let misses_before = pixelflow_codegen::jit_cache::stats().misses;
        let mut r_t = run_tropical_global_refinement(
            TropicalProblem {
                view: &sh.view,
                bs: &sh.bs,
                initial_sigma: sh.witness_sigma.clone(),
            },
            &ce,
            &mut tropical_engine,
            &trop_cfg,
        );
        let mut r_t_dp = run_tropical_global_refinement(
            TropicalProblem {
                view: &sh.view,
                bs: &sh.bs,
                initial_sigma: sh.prod_dp_sigma.clone(),
            },
            &ce,
            &mut tropical_engine,
            &trop_cfg,
        );

        solver_misses += pixelflow_codegen::jit_cache::stats().misses - misses_before;

        let pct = |final_c: f64, init_c: f64| 100.0 * (final_c - init_c) / init_c.max(1e-9);
        let p13g = pct(r_g.final_cost, r_g.initial_cost);
        let p13s = pct(r_s.final_cost, r_s.initial_cost);
        let p15t = pct(r_t.final_cost, r_t.initial_cost);
        let delta_15_vs_13g = 100.0 * (r_t.final_cost - r_g.final_cost) / r_g.final_cost.max(1e-9);

        let cyc: usize = r_t.passes.iter().map(|p| p.cycles_detected).sum();
        let edits: usize = r_t
            .passes
            .iter()
            .filter(|p| p.accepted)
            .map(|p| p.simultaneous_changes)
            .sum();
        let rep_ms: f64 = r_t.passes.iter().map(|p| p.reprice_us).sum::<f64>() / 1e3;
        let jit_ms: f64 = r_t.passes.iter().map(|p| p.tropical_jit_us).sum::<f64>() / 1e3;
        let ver_ms: f64 = r_t.passes.iter().map(|p| p.verify_us).sum::<f64>() / 1e3;
        let opt_pct = r_t.passes.first().map_or(0usize, |p| p.valid_lanes);

        total_cycles += cyc;
        sum_init_s += r_t.initial_cost;
        sum_exp13g_s += r_g.final_cost;
        sum_exp13s_s += r_s.final_cost;
        sum_exp15t_s += r_t.final_cost;
        sum_exp13g_ms += r_g.total_us / 1e3;
        sum_exp13s_ms += r_s.total_us / 1e3;
        sum_exp15t_ms += r_t.total_us / 1e3;

        for (l, &cnt) in r_t.lane_win_counts.iter().enumerate() {
            total_lane_wins_src[l] += cnt;
        }
        for (l, &cnt) in r_t_dp.lane_win_counts.iter().enumerate() {
            total_lane_wins_dp[l] += cnt;
        }
        for p in &r_t.passes {
            if p.accepted {
                total_accepted_passes_src += 1;
                if p.unconstrained_overshot {
                    total_overshot_rescues_src += 1;
                }
            }
        }

        println!(
            "{:<22} {:>4} {:>5} {:>8.2} {:>+8.2}% {:>+8.2}% {:>+8.2}% {:>+6.2}% {:>4} {:>5} {:>4}/8 {:>6.2} {:>7.2} {:>7.2} {:>7.2}",
            sh.name,
            sh.view.num_classes(),
            sh.bs.num_nodes(),
            r_t.initial_cost,
            p13g,
            p13s,
            p15t,
            delta_15_vs_13g,
            cyc,
            edits,
            opt_pct,
            rep_ms,
            jit_ms,
            ver_ms,
            r_t.total_us / 1e3
        );
        io::stdout().flush().expect("flushing benchmark output");

        let (a_g, id_g) = r_g.materialize_once();
        let (a_s, id_s) = r_s.materialize_once();
        let (a_t, id_t) = r_t.materialize_once();
        let (a_tdp, id_tdp) = r_t_dp.materialize_once();

        let variants = vec![
            (sh.orig_arena.clone(), sh.orig_root),
            (sh.prod_dp_arena.clone(), sh.prod_dp_root),
            (a_g, id_g),
            (a_s, id_s),
            (a_t, id_t),
            (a_tdp, id_tdp),
        ];
        let timings = bench_interleaved_pool(&variants, shape, 0x1500_0000 + sidx as u64);
        hw_rows.push((sh.name, timings));
    }

    println!("{}", "-".repeat(134));
    println!(
        "{:<22} {:>10} {:>8.2} {:>+8.2}% {:>+8.2}% {:>+8.2}% {:>+6.2}% {:>4}  | Compile ms: Exp13G={:.2}  Exp13S={:.2}  Exp15T={:.2}",
        "TOTAL (12 shaders)",
        "",
        sum_init_s,
        100.0 * (sum_exp13g_s - sum_init_s) / sum_init_s,
        100.0 * (sum_exp13s_s - sum_init_s) / sum_init_s,
        100.0 * (sum_exp15t_s - sum_init_s) / sum_init_s,
        100.0 * (sum_exp15t_s - sum_exp13g_s) / sum_exp13g_s,
        total_cycles,
        sum_exp13g_ms,
        sum_exp13s_ms,
        sum_exp15t_ms
    );

    assert_eq!(
        addrs_before,
        tropical_engine.resident_entry_addrs(),
        "resident solver entry addresses changed"
    );
    assert_eq!(
        total_cycles, 0,
        "Tropical argmin extraction must produce zero cycles!"
    );

    // =========================================================================
    // TABLE 2: Real Hardware Execution Shootout (64×64 Interleaved Pass B)
    // =========================================================================
    println!("\n{}", "=".repeat(134));
    println!(
        "TABLE 2 — REAL HARDWARE EXECUTION (64×64 Lattice, {} Interleaved Rounds, Median ns/px [IQR])",
        INTERLEAVED_ROUNDS
    );
    println!("{}", "=".repeat(134));
    println!(
        "{:<22} {:>13} {:>13} {:>13} {:>13} {:>13} {:>13} {:>10}",
        "Shader",
        "Source",
        "Prod DP",
        "Exp13 Global",
        "Exp13 Seq8",
        "Exp15 Trop",
        "Exp15 Tr(DP)",
        "MaxRelErr"
    );

    let mut sums = [0.0f64; 6];
    let mut worst_rel = 0.0f32;
    let mut total_nonfinite = 0usize;

    for (name, timings) in &hw_rows {
        let mut row_rel = 0.0f32;
        for (i, t) in timings.iter().enumerate() {
            sums[i] += t.median_ns;
            row_rel = row_rel.max(t.num.max_rel);
            total_nonfinite += t.num.nonfinite_mismatches;
        }
        worst_rel = worst_rel.max(row_rel);
        println!(
            "{:<22} {:>7.3}[{:>4.2}] {:>7.3}[{:>4.2}] {:>7.3}[{:>4.2}] {:>7.3}[{:>4.2}] {:>7.3}[{:>4.2}] {:>7.3}[{:>4.2}] {:>10.2e}",
            name,
            timings[0].median_ns,
            timings[0].iqr_ns,
            timings[1].median_ns,
            timings[1].iqr_ns,
            timings[2].median_ns,
            timings[2].iqr_ns,
            timings[3].median_ns,
            timings[3].iqr_ns,
            timings[4].median_ns,
            timings[4].iqr_ns,
            timings[5].median_ns,
            timings[5].iqr_ns,
            row_rel
        );
    }
    println!("{}", "-".repeat(134));
    println!(
        "{:<22} {:>13.3} {:>13.3} {:>13.3} {:>13.3} {:>13.3} {:>13.3} {:>10.2e}",
        "SUM (12 shaders)", sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], worst_rel
    );
    println!(
        "{:<22} {:>13} {:>+12.2}% {:>+12.2}% {:>+12.2}% {:>+12.2}% {:>+12.2}%  nonfinite={}",
        "vs Source",
        "0.00%",
        100.0 * (sums[1] - sums[0]) / sums[0],
        100.0 * (sums[2] - sums[0]) / sums[0],
        100.0 * (sums[3] - sums[0]) / sums[0],
        100.0 * (sums[4] - sums[0]) / sums[0],
        100.0 * (sums[5] - sums[0]) / sums[0],
        total_nonfinite
    );
    println!(
        "{:<22} {:>+12.2}% {:>13} {:>+12.2}% {:>+12.2}% {:>+12.2}% {:>+12.2}%",
        "vs Prod DP",
        100.0 * (sums[0] - sums[1]) / sums[1],
        "0.00%",
        100.0 * (sums[2] - sums[1]) / sums[1],
        100.0 * (sums[3] - sums[1]) / sums[1],
        100.0 * (sums[4] - sums[1]) / sums[1],
        100.0 * (sums[5] - sums[1]) / sums[1],
    );

    // =========================================================================
    // TABLE 3: 8-Lane Trust-Region Telemetry
    // =========================================================================
    println!("\n{}", "=".repeat(92));
    println!("TABLE 3 — 8-LANE TRUST-REGION & SHARING TELEMETRY (Zero Recompilation Verified)");
    println!("{}", "=".repeat(92));
    println!(
        "{:<4} {:<14} {:>6} {:>8} {:>8} {:>12} {:>12}",
        "Lane", "Label", "alpha", "lambda", "Amort?", "Wins(Src)", "Wins(DP)"
    );
    for (l, spec) in DEFAULT_TRUST_REGION_LANES.iter().enumerate() {
        println!(
            "{:<4} {:<14} {:>6.2} {:>8.2} {:>8} {:>12} {:>12}",
            l,
            spec.label,
            spec.alpha,
            spec.lambda_rel,
            if spec.amortize_sharing {
                "1/use"
            } else {
                "tree"
            },
            total_lane_wins_src[l],
            total_lane_wins_dp[l]
        );
    }
    println!(
        "\nTrust-region rescues (from Source): unconstrained `grad_free` overshot on {}/{} accepted passes and a damped/amortized lane rescued the pass.",
        total_overshot_rescues_src, total_accepted_passes_src
    );
    println!(
        "Resident entry addresses unchanged. New JIT cache keys during the 24 refinement runs = {solver_misses}."
    );
}
