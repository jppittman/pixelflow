//! Backprop PGO v2 — Experiment 16: Multi-Objective Supported Pareto Family
//! via Self-Hosted Tropical Lagrangian `μ`-Sweeps (Min-Sum + Min-Max-Plus).
//!
//! Broadcasts 8 execution-resource code-size multipliers `μ ∈ [0, 50]` across
//! the SIMD lanes of [`SelfHostedTropicalSlackEngine`] in PixelFlow itself:
//! - One 8-lane **Min-Sum** pass (`UMin` + `UAddSat`, sharing-amortized)
//! - One 8-lane **Min-Max-Plus critical-path** pass (`UMin` + `~UMin(~a,~b)` +
//!   `UAddSat`, immune to exponential tree-path saturation on deep DAGs such as
//!   `pbr_3sphere_3light`)
//!
//! Compare against Source at 4,096 samples. Reject mismatches by the same
//! criterion as training. Rank candidates on nine randomized rounds and
//! report a separate nine rounds for those fixed choices. An extra copy of
//! production measures timing noise and cannot compete. This measures an
//! offline family, not an online prediction or a proof of equivalence.
//!
//! Run:
//!   `cargo run --release -p pixelflow-pipeline --example exp16_pareto_family`

use std::io::{self, Write};
use std::time::Instant;

use pixelflow_codegen::emit::compile as jit_compile;
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::bitsliced_extract::BitSlicedEGraph;
use pixelflow_pipeline::circuit_eval::CircuitMatrixCircuitEval;
use pixelflow_pipeline::factor_pgo::{KernelSummaryCache, OpVocab};
use pixelflow_pipeline::finite_compiler_passes::{SelfHostedTropicalSlackEngine, SlackCapacity};
use pixelflow_pipeline::global_refinement::{CompactGraphView, ProductionBaseline};
use pixelflow_pipeline::pareto_family::{
    DEFAULT_PARETO_MUS, MeasuredImpl, ParetoProblem, TropicalSemiring,
    generate_neural_pareto_family, nondominated_2d_speed_size, nondominated_3d_speed_size_spills,
};
use pixelflow_pipeline::shader_bench::named_shadertoy_kernel;

#[path = "support/lattice_training.rs"]
mod lattice_training;
use lattice_training::{
    TRAIN_EPOCHS, build_training_programs, check_pixels_rel, train_disjoint_value_model,
};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;

const SELECTION_ROUNDS: usize = 9;
const INTERLEAVED_ROUNDS: usize = 2 * SELECTION_ROUNDS;
const DP: usize = 1;
const REPLICA: usize = 2;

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

fn median_and_iqr(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    (v[n / 2], v[(3 * n) / 4] - v[n / 4])
}

#[derive(Clone)]
struct FamilyVariant {
    label: String,
    semiring: Option<TropicalSemiring>,
    mu_size: Option<f32>,
    active_nodes: usize,
    arena: ExprArena,
    root: ExprId,
}

struct Measurements {
    /// Only eligible candidates participate. The frontier is selected on the first half.
    selection: Vec<MeasuredImpl>,
    /// Aligned with selection. Never used to choose a candidate.
    holdout_ns: Vec<f64>,
    production: Option<usize>,
    replica_ns: f64,
    rejected: usize,
    nonfinite_mismatches: usize,
}

fn measure_family(
    name: &str,
    variants: &[FamilyVariant],
    shape: LatticeShape,
    seed: u64,
) -> Measurements {
    let stride = shape.extent()[0] as usize;
    let total_pixels = (shape.extent()[0] * shape.extent()[1]) as usize;
    let origin = [0.0f32, 0.0f32];

    let compiled: Vec<_> = variants
        .iter()
        .map(|v| {
            let ck = jit_compile(&v.arena, v.root, shape).expect("jit compile failed");
            let u: Vec<f32> = v
                .arena
                .uniforms()
                .iter()
                .map(|d| d.default.expect("benchmark requires a bound uniform"))
                .collect();
            (ck, u)
        })
        .collect();

    let mut out = vec![0.0f32; total_pixels];
    let mut ref_px = Vec::new();
    let mut rels = Vec::with_capacity(compiled.len());
    let mut total_nonfinite = 0usize;
    let mut eligible = Vec::with_capacity(compiled.len());
    assert_eq!(
        compiled[DP].0.code.as_bytes(),
        compiled[REPLICA].0.code.as_bytes(),
        "A/A machine code differs"
    );
    assert_eq!(compiled[DP].1, compiled[REPLICA].1);
    let mut dp_pixels = Vec::new();

    for (i, (ck, u)) in compiled.iter().enumerate() {
        let ctx = [u.as_ptr(), origin.as_ptr()];
        for _ in 0..2 {
            unsafe { ck.code.call(ctx.as_ptr(), out.as_mut_ptr(), stride) };
        }
        if i == 0 {
            ref_px = out.clone();
            let count = ref_px.iter().filter(|v| !v.is_finite()).count();
            if count > 0 {
                eprintln!(
                    "[Source] {name} contains {count} nonfinite samples. Matching nonfinite values count as matches."
                );
            }
        }
        if i == DP {
            dp_pixels = out.iter().map(|v| v.to_bits()).collect();
        }
        if i == REPLICA {
            assert!(
                dp_pixels
                    .iter()
                    .copied()
                    .eq(out.iter().map(|v| v.to_bits())),
                "A/A output differs"
            );
        }
        let (rel, nf) = check_pixels_rel(&ref_px, &out);
        rels.push(rel);
        let ok = lattice_training::passes_screen(rel, nf);
        eligible.push(ok);
        if i != REPLICA {
            total_nonfinite += nf;
            if !ok {
                eprintln!(
                    "[Screen] {name} excluded {} max_rel={rel} nonfinite_mismatches={nf}",
                    variants[i].label
                );
            }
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
    let mut rng = seed.checked_mul(2).expect("benchmark seed overflow") | 1;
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

    assert!(
        samples.iter().all(
            |xs| xs.len() == INTERLEAVED_ROUNDS && xs.iter().all(|&x| x.is_finite() && x > 0.0)
        ),
        "invalid timings for {name}"
    );
    let retime = |i: usize| median_and_iqr(samples[i][SELECTION_ROUNDS..].to_vec()).0;
    let mut holdout_ns = Vec::new();
    let mut production = None;
    let selection = variants
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != REPLICA && eligible[*i])
        .map(|(i, v)| {
            if i == DP {
                production = Some(holdout_ns.len());
            }
            holdout_ns.push(retime(i));
            let (median_ns, iqr_ns) = median_and_iqr(samples[i][..SELECTION_ROUNDS].to_vec());
            let ck = &compiled[i].0;
            MeasuredImpl {
                label: v.label.clone(),
                semiring: v.semiring,
                mu_size: v.mu_size,
                median_ns,
                iqr_ns,
                code_bytes: ck.code.as_bytes().len(),
                spill_count: ck.spill_count,
                frame_bytes: ck.frame_bytes,
                hoisted_values: ck.hoisted_values,
                active_nodes: v.active_nodes,
                max_rel_err: rels[i],
            }
        })
        .collect();
    Measurements {
        selection,
        holdout_ns,
        production,
        replica_ns: retime(REPLICA),
        rejected: eligible
            .iter()
            .enumerate()
            .filter(|&(i, &ok)| i != REPLICA && !ok)
            .count(),
        nonfinite_mismatches: total_nonfinite,
    }
}

fn main() {
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let vocab = OpVocab::build();
    let cache = KernelSummaryCache::new();

    println!(
        "=== Backprop PGO v2 — Experiment 16: Multi-Objective Supported Pareto Family (μ-Sweep) ===\n"
    );

    let (trained_eval, n_pairs, train_s) =
        train_disjoint_value_model(2026_0016, &build_training_programs(), &vocab, shape);
    println!(
        "[Train]    15 disjoint programs -> {} pairs, {} epochs in {:.2}s.",
        n_pairs, TRAIN_EPOCHS, train_s
    );
    let ce = CircuitMatrixCircuitEval {
        eval: &trained_eval,
        vocab: &vocab,
        cache: &cache,
    };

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

    struct BuiltShader {
        name: &'static str,
        orig_arena: ExprArena,
        orig_root: ExprId,
        dp_arena: ExprArena,
        dp_root: ExprId,
        view: CompactGraphView,
        bs: BitSlicedEGraph,
        witness_sigma: Vec<usize>,
    }

    assert_eq!(raw_suite.len(), 12, "incomplete benchmark suite");
    let mut shaders = Vec::with_capacity(raw_suite.len());
    for (name, k) in raw_suite {
        let mut orig_arena = ExprArena::new();
        let orig_root = orig_arena.splice_term(k.term());
        let ProductionBaseline {
            graph: g,
            witness: ins,
            arena: dp_arena,
            root: dp_root,
            ..
        } = ProductionBaseline::measure(orig_arena.term(orig_root), shape)
            .unwrap_or_else(|e| panic!("production declined {name}: {e:?}"));
        let rc = ins.root;

        let view =
            CompactGraphView::try_from_egraph(&g, rc, orig_arena.uniforms().to_vec()).unwrap();
        let bs = view.to_bitsliced_topology();
        let comp = view.deterministic_acyclic_completion();
        let (witness_sigma, _) = view.witness_from_inserted(&ins, &g, &comp);
        shaders.push(BuiltShader {
            name,
            orig_arena,
            orig_root,
            dp_arena,
            dp_root,
            view,
            bs,
            witness_sigma,
        });
    }

    let bs_refs: Vec<&BitSlicedEGraph> = shaders.iter().map(|s| &s.bs).collect();
    let cap = SlackCapacity::for_egraphs(&bs_refs, DEFAULT_PARETO_MUS.len());
    let t_aot = Instant::now();
    let mut engine = SelfHostedTropicalSlackEngine::compile(cap);
    let aot_ms = t_aot.elapsed().as_secs_f64() * 1e3;
    let addrs_before = engine.resident_entry_addrs();
    println!(
        "[Cold AOT] SelfHostedTropicalSlackEngine (8 lanes, MinSum + MinMaxPlus): {:.2} ms",
        aot_ms
    );
    println!("[IR Trace] {:?}\n", engine.ir_trace());

    println!("{}", "=".repeat(138));
    println!(
        "TABLE 1 — HOLDOUT TIMES FOR THE SELECTED PARETO FAMILY (12 Held-Out Shaders, μ ∈ {:?})",
        DEFAULT_PARETO_MUS
    );
    println!("{}", "=".repeat(138));
    println!(
        "{:<22} {:>4} {:>4} {:>4} {:>4} {:>4} {:>9} {:>10} {:>10} {:>10} {:>10} {:>10} {:>7}",
        "Shader",
        "SumV",
        "CPV",
        "Uniq",
        "P2D",
        "P3D",
        "ProdDP ns",
        "ProdDP B",
        "Picked ns",
        "Fast B",
        "Small ns",
        "Small B",
        "JitMs"
    );

    let mut sum_dp_ns = 0.0;
    let mut sum_aa_ns = 0.0;
    let mut total_rejected = 0;
    let mut solver_misses = 0;
    let mut compared = 0usize;
    let mut sum_fast_ns = 0.0;
    let mut sum_dp_bytes = 0usize;
    let mut sum_small_bytes = 0usize;
    let mut total_p2 = 0usize;
    let mut total_p3 = 0usize;
    let mut total_nf = 0usize;
    let mut total_cyc = 0usize;
    let mut dp_dominated_count = 0usize;
    let mut cp_frontier_wins = 0usize;

    let mut pbr_detail: Vec<MeasuredImpl> = Vec::new();
    let mut pbr_p2: Vec<usize> = Vec::new();
    let mut psych_detail: Vec<MeasuredImpl> = Vec::new();
    let mut psych_p2: Vec<usize> = Vec::new();

    for (sidx, sh) in shaders.iter().enumerate() {
        let misses_before = pixelflow_codegen::jit_cache::stats().misses;
        let sweep = generate_neural_pareto_family(
            ParetoProblem {
                view: &sh.view,
                bs: &sh.bs,
                incumbent_sigma: &sh.witness_sigma,
            },
            &ce,
            &mut engine,
            &DEFAULT_PARETO_MUS,
        );
        solver_misses += pixelflow_codegen::jit_cache::stats().misses - misses_before;
        total_cyc += sweep.cycles_detected;

        let mut variants = vec![
            FamilyVariant {
                label: "Source".to_string(),
                semiring: None,
                mu_size: None,
                active_nodes: sh
                    .view
                    .circuit_for_sigma(&sh.witness_sigma)
                    .active_postorder()
                    .len(),
                arena: sh.orig_arena.clone(),
                root: sh.orig_root,
            },
            FamilyVariant {
                label: "ProdDP".to_string(),
                semiring: None,
                mu_size: None,
                active_nodes: sh.dp_arena.dag().len(),
                arena: sh.dp_arena.clone(),
                root: sh.dp_root,
            },
        ];

        let mut replica = variants[DP].clone();
        replica.label = "ProdDP A/A".into();
        assert_eq!(variants.len(), REPLICA);
        variants.push(replica);
        for c in &sweep.candidates {
            let circ = sh.view.circuit_for_sigma(&c.sigma);
            let (a, r) = circ.to_arena();
            let semi = match c.semiring {
                TropicalSemiring::MinSum => "Sum",
                TropicalSemiring::MinMaxPlus => "CP",
            };
            variants.push(FamilyVariant {
                label: format!("{semi}(μ={})", c.mu_size),
                semiring: Some(c.semiring),
                mu_size: Some(c.mu_size),
                active_nodes: c.active_nodes,
                arena: a,
                root: r,
            });
        }

        let run = measure_family(sh.name, &variants, shape, 0x1600_0000 + sidx as u64);
        total_nf += run.nonfinite_mismatches;
        total_rejected += run.rejected;
        let Some(dp_id) = run.production else {
            println!(
                "{:<22} Production failed the numerical screen. Excluded from paired totals.",
                sh.name
            );
            continue;
        };
        compared += 1;
        let measured = run.selection;
        let p2 = nondominated_2d_speed_size(&measured);
        let p3 = nondominated_3d_speed_size_spills(&measured);
        total_p2 += p2.len();
        total_p3 += p3.len();
        if !p2.contains(&dp_id) {
            dp_dominated_count += 1;
        }
        if p2
            .iter()
            .any(|&i| measured[i].semiring == Some(TropicalSemiring::MinMaxPlus))
        {
            cp_frontier_wins += 1;
        }

        let dp = &measured[dp_id];
        let dp_ns = run.holdout_ns[dp_id];
        let fast_ns = run.holdout_ns[p2[0]];
        let small_ns = run.holdout_ns[*p2.last().expect("eligible frontier")];
        sum_aa_ns += run.replica_ns;
        let fastest = &measured[p2[0]];
        let smallest = &measured[*p2.last().expect("eligible frontier")];
        sum_dp_ns += dp_ns;
        sum_fast_ns += fast_ns;
        sum_dp_bytes += dp.code_bytes;
        sum_small_bytes += smallest.code_bytes;

        println!(
            "{:<22} {:>2}/8 {:>2}/8 {:>4} {:>4} {:>4} {:>9.3} {:>10} {:>10.3} {:>10} {:>10.3} {:>10} {:>7.2}",
            sh.name,
            sweep.min_sum_valid_lanes,
            sweep.min_max_valid_lanes,
            sweep.candidates.len(),
            p2.len(),
            p3.len(),
            dp_ns,
            dp.code_bytes,
            fast_ns,
            fastest.code_bytes,
            small_ns,
            smallest.code_bytes,
            sweep.jit_us / 1e3
        );
        io::stdout().flush().expect("flushing benchmark output");

        if sh.name == "pbr_3sphere_3light" {
            pbr_detail = measured;
            pbr_p2 = p2;
        } else if sh.name == "psychedelic_3ch_fused" {
            psych_detail = measured;
            psych_p2 = p2;
        }
    }

    assert_eq!(addrs_before, engine.resident_entry_addrs());
    assert_eq!(total_cyc, 0);

    assert!(compared > 0, "no eligible production measurements");
    println!("{}", "-".repeat(138));
    println!(
        "Retimed on rounds 10-18. Rejected variants = {total_rejected}. Production A/A = {sum_aa_ns:.3} ns/px."
    );
    println!(
        "TOTAL ({compared}/12 shaders): ProdDP={:.3} ns/px ({} B) | Selected={:.3} ns/px ({:+.2}% vs DP) | Pareto-Smallest={} B ({:+.2}% vs DP)",
        sum_dp_ns,
        sum_dp_bytes,
        sum_fast_ns,
        100.0 * (sum_fast_ns - sum_dp_ns) / sum_dp_ns,
        sum_small_bytes,
        100.0 * (sum_small_bytes as f64 - sum_dp_bytes as f64) / sum_dp_bytes as f64,
    );
    println!(
        "Frontier stats: avg 2D Pareto family = {:.2} impls | avg 3D (ns,B,spills) = {:.2} impls | ProdDP absent on {}/{compared} selection frontiers | MinMaxPlus on 2D frontier in {}/{compared} shaders | cycles={} | nonfinite={}",
        total_p2 as f64 / compared as f64,
        total_p3 as f64 / compared as f64,
        dp_dominated_count,
        cp_frontier_wins,
        total_cyc,
        total_nf
    );

    let print_frontier = |title: &str, all: &[MeasuredImpl], p2: &[usize]| {
        println!("\n--- {title} (Selection only, 2D frontier + Source/ProdDP) ---");
        println!(
            "{:<18} {:>9} {:>7} {:>8} {:>7} {:>8} {:>7} {:>8}",
            "Variant", "Med ns/px", "IQR", "Bytes", "Spills", "FrameB", "Nodes", "Pareto2D"
        );
        for (idx, m) in all.iter().enumerate() {
            let on_p2 = p2.contains(&idx);
            if idx <= 1 || on_p2 {
                println!(
                    "{:<18} {:>9.3} {:>7.3} {:>8} {:>7} {:>8} {:>7} {:>8}",
                    m.label,
                    m.median_ns,
                    m.iqr_ns,
                    m.code_bytes,
                    m.spill_count,
                    m.frame_bytes,
                    m.active_nodes,
                    if on_p2 { "*" } else { "" }
                );
            }
        }
    };
    print_frontier("pbr_3sphere_3light", &pbr_detail, &pbr_p2);
    print_frontier("psychedelic_3ch_fused", &psych_detail, &psych_p2);
    println!(
        "\nResident entry addresses unchanged. New JIT cache keys during all 12 sweeps = {solver_misses}."
    );
}
