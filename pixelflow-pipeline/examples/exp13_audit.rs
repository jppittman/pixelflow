//! Forensic audit of Exp 12's zero-adoption path (`pbr_3sphere_3light`,
//! `rime_lace`, `metaballs`, `psychedelic_3ch_fused`):
//! - Structural DAG fingerprints (preserving sharing, child order, outputs, constants, uniforms)
//! - Exact emitted machine-code byte length & FNV-1a fingerprint (`CompiledKernel::as_bytes()`)
//! - Controls: Source, No-Op `Circuit::from_arena -> to_arena`, Expand-Only (adoption disabled),
//!   Normal Unified, Production DP
//! - Interleaved A/A timings on identical emitted code
//! - Exact e-graph counter breakdown (`minted`, `canonical`, `live_enodes`, `applications`, `stop`)
//!
//! Run:
//!   `cargo run --release -p pixelflow-pipeline --example exp13_audit`

use std::collections::HashMap;
use std::time::Instant;

use pixelflow_codegen::emit::compile as jit_compile;
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_ir::{ExprArena, ExprData, ExprId, LatticeShape};
use pixelflow_pipeline::bitsliced_extract::BitSlicedEGraph;
use pixelflow_pipeline::circuit_eval::{Circuit, CircuitMatrixCircuitEval};
use pixelflow_pipeline::factor_pgo::{CircuitMatrixEvaluator, KernelSummaryCache, OpVocab};
use pixelflow_pipeline::shader_bench::named_shadertoy_kernel;
use pixelflow_pipeline::unified_optimizer::{UnifiedOptConfig, run_unified_circuit_optimizer};
use pixelflow_search::egraph::{CostModel, EGraph, Optimizer, Vocabulary, extract, insert};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;

kernel! {
    const PI: f32 = 3.1415927;
    const SIXTH: f32 = 1.0471976;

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

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Exact structural DAG fingerprint preserving sharing, child order, outputs,
/// constants (f32 bits), and `ExprData` variants.
fn arena_dag_fingerprint(arena: &ExprArena, root: ExprId) -> (usize, usize, u64) {
    fn visit(
        arena: &ExprArena,
        eid: ExprId,
        seen: &mut HashMap<ExprId, usize>,
        h: &mut u64,
    ) -> usize {
        if let Some(&id) = seen.get(&eid) {
            // Encode shared-reference edge explicitly!
            *h ^= 0x55AA_u64.wrapping_add(id as u64);
            *h = h.wrapping_mul(0x100000001b3);
            return id;
        }
        let node = arena.at(eid);
        let kids: Vec<ExprId> = node.children().map(|c| arena.id_of(c)).collect();
        let mut child_ids = Vec::with_capacity(kids.len());
        for c in kids {
            child_ids.push(visit(arena, c, seen, h));
        }
        let my_id = seen.len();
        seen.insert(eid, my_id);

        let tag_word: u64 = match node.get() {
            ExprData::Var(v) => 0x1000_0000 | u64::from(*v),
            ExprData::Const(_) => {
                0x2000_0000 | u64::from(node.get().as_f32().unwrap_or(0.0).to_bits())
            }
            ExprData::Op(op) => 0x3000_0000 | (*op as u64),
            ExprData::Param(p) => 0x4000_0000 | u64::from(*p),
            other => 0x5000_0000 | (other.kind() as u64),
        };
        *h ^= tag_word ^ ((child_ids.len() as u64) << 40);
        *h = h.wrapping_mul(0x100000001b3);
        for cid in child_ids {
            *h ^= (cid as u64).wrapping_mul(0x9e3779b97f4a7c15);
            *h = h.wrapping_mul(0x100000001b3);
        }
        my_id
    }
    let mut seen = HashMap::new();
    let mut h = 0xcbf29ce484222325u64;
    visit(arena, root, &mut seen, &mut h);
    (arena.len(), seen.len(), h)
}

fn egraph_counters(
    g: &EGraph,
    root: pixelflow_search::egraph::EClassId,
    prior: &CostModel,
) -> (usize, usize, usize) {
    let minted = g.num_classes();
    let bs = BitSlicedEGraph::from_egraph(g, root, prior);
    (minted, bs.num_classes(), bs.num_nodes())
}

fn time_interleaved(
    variants: &[(&str, &ExprArena, ExprId)],
    shape: LatticeShape,
    rounds: usize,
) -> Vec<(f64, f64, usize, u64)> {
    let w = shape.extent()[0] as usize;
    let h = shape.extent()[1] as usize;
    let total_pixels = w * h;
    let stride = w;

    struct CompiledVar {
        code: pixelflow_codegen::emit::CompiledKernel,
        uniforms: Vec<f32>,
        bytes_len: usize,
        bytes_hash: u64,
    }
    let compiled: Vec<CompiledVar> = variants
        .iter()
        .map(|(_, arena, root)| {
            let ck = jit_compile(arena, *root, shape).unwrap().code;
            let bytes = ck.as_bytes();
            let bytes_len = bytes.len();
            let bytes_hash = fnv1a_bytes(bytes);
            let uniforms = arena
                .uniforms()
                .iter()
                .map(|u| u.default.unwrap_or(0.0))
                .collect();
            CompiledVar {
                code: ck,
                uniforms,
                bytes_len,
                bytes_hash,
            }
        })
        .collect();

    let origin = [0.0f32, 0.0f32];
    let mut out = vec![0.0f32; total_pixels];

    // Calibrate shared rep count on variant 0 after warm-up!
    for cv in &compiled {
        let ctx = [cv.uniforms.as_ptr(), origin.as_ptr()];
        for _ in 0..8 {
            unsafe { cv.code.call(ctx.as_ptr(), out.as_mut_ptr(), stride) };
        }
    }
    let mut reps = 4usize;
    loop {
        let ctx = [compiled[0].uniforms.as_ptr(), origin.as_ptr()];
        let t0 = Instant::now();
        for _ in 0..reps {
            unsafe {
                compiled[0]
                    .code
                    .call(ctx.as_ptr(), out.as_mut_ptr(), stride)
            };
        }
        if t0.elapsed().as_nanos() as u64 >= 300_000 || reps >= 2048 {
            break;
        }
        reps *= 2;
    }

    // Interleaved randomized passes across all variants!
    let mut per_var: Vec<Vec<f64>> = vec![Vec::with_capacity(rounds); compiled.len()];
    let mut rng: u64 = 0xA0D1_7001;
    for _ in 0..rounds {
        let mut order: Vec<usize> = (0..compiled.len()).collect();
        for i in (1..order.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            order.swap(i, (rng as usize) % (i + 1));
        }
        for idx in order {
            let cv = &compiled[idx];
            let ctx = [cv.uniforms.as_ptr(), origin.as_ptr()];
            let t0 = Instant::now();
            for _ in 0..reps {
                unsafe { cv.code.call(ctx.as_ptr(), out.as_mut_ptr(), stride) };
            }
            let ns_px = t0.elapsed().as_nanos() as f64 / (reps * total_pixels) as f64;
            per_var[idx].push(ns_px);
        }
    }
    std::hint::black_box(&out);

    compiled
        .iter()
        .enumerate()
        .map(|(i, cv)| {
            let mut s = per_var[i].clone();
            s.sort_by(|a, b| a.total_cmp(b));
            let med = s[s.len() / 2];
            let iqr = s[(3 * s.len()) / 4] - s[s.len() / 4];
            (med, iqr, cv.bytes_len, cv.bytes_hash)
        })
        .collect()
}

fn main() {
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let prior = CostModel::latency_prior();
    let vocab = OpVocab::build();
    let eval = CircuitMatrixEvaluator::new(&vocab, 2026);
    let cache = KernelSummaryCache::new();
    let ce = CircuitMatrixCircuitEval {
        eval: &eval,
        vocab: &vocab,
        cache: &cache,
    };

    let mut suite: Vec<(&str, ExprArena, ExprId)> = Vec::new();
    for (name, k) in [
        ("pbr_3sphere_3light", pbr_3sphere_3light()),
        ("rime_lace", rime_lace()),
        ("psychedelic_3ch_fused", big_psychedelic_fused()),
    ] {
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        suite.push((name, a, r));
    }
    if let Some(k) = named_shadertoy_kernel("metaballs") {
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        suite.push(("metaballs", a, r));
    }

    println!(
        "=== Exp 13 Forensic Audit: Zero-Adoption Trace, Fingerprints & Interleaved A/A Timings ===\n"
    );

    for (name, orig_a, orig_r) in &suite {
        // 1. No-op round-trip through `Circuit::from_arena -> to_arena` (ZERO e-graph!)
        let circ_noop = Circuit::from_arena(orig_a, *orig_r);
        let (noop_a, noop_r) = circ_noop.to_arena();

        // 2. Expand-only (adoption disabled: `verify_extraction_k = 0`)
        let cfg_expand_only = UnifiedOptConfig {
            max_rounds: 6,
            max_rewrite_commits: 120,
            verify_prospective_k: 16,
            commit_per_round: 20,
            verify_extraction_k: 0,
        };
        let (exp_a, exp_r, st_exp) =
            run_unified_circuit_optimizer(orig_a, *orig_r, shape, &ce, cfg_expand_only).unwrap();

        // 3. Normal Unified (same config as Exp 12)
        let cfg_norm = UnifiedOptConfig {
            max_rounds: 6,
            max_rewrite_commits: 120,
            verify_prospective_k: 16,
            commit_per_round: 20,
            verify_extraction_k: 12,
        };
        let (unif_a, unif_r, st_unif) =
            run_unified_circuit_optimizer(orig_a, *orig_r, shape, &ce, cfg_norm).unwrap();

        // 4. Production DP (merged PR #1620)
        let mut opt = Optimizer::production().for_lattice(shape);
        let mut eg = opt.egraph();
        let rc = insert(orig_a.term(*orig_r), &mut eg, Vocabulary::Runtime).unwrap();
        let opt_out = opt.run(&mut eg, rc);
        let g = eg.into_graph();
        let (prod_minted, prod_canon, prod_enodes) = egraph_counters(&g, rc, &prior);
        let (prod_a, prod_r, _) = extract(&g, rc, &prior);

        println!("--- {name} ---");
        println!(
            "  Prod egraph: minted_ids={prod_minted}, reach_canonical={prod_canon}, reach_live_enodes={prod_enodes}, apps={}, unions={}, stop={:?}",
            opt_out.stats.applications, opt_out.stats.unions, opt_out.stats.stop
        );
        println!(
            "  Unified: expand_only(rw={}, adopt={}, cls={}) | normal(rw={}, adopt={}, cls={})",
            st_exp.rewrites_committed,
            st_exp.circuit_adoptions,
            st_exp.final_egraph_classes,
            st_unif.rewrites_committed,
            st_unif.circuit_adoptions,
            st_unif.final_egraph_classes,
        );

        // Interleaved A/A timings (including A/A duplicate of Source!) across 9 randomized rounds!
        let variants: Vec<(&str, &ExprArena, ExprId)> = vec![
            ("Source A", orig_a, *orig_r),
            ("Source B (A/A)", orig_a, *orig_r),
            ("NoOp Circuit", &noop_a, noop_r),
            ("ExpandOnly", &exp_a, exp_r),
            ("NormalUnif", &unif_a, unif_r),
            ("ProdDP", &prod_a, prod_r),
        ];
        let timed = time_interleaved(&variants, shape, 9);

        println!(
            "  {:<16} {:>6} {:>6} {:>18} {:>7} {:>18} {:>9} {:>7}",
            "Variant", "Arena", "Reach", "DAG_Hash", "CodeB", "Code_Hash", "Med(ns)", "IQR"
        );
        for ((vlabel, va, vr), (med, iqr, cbytes, chash)) in variants.iter().zip(timed.iter()) {
            let (alen, rlen, dhash) = arena_dag_fingerprint(va, *vr);
            println!(
                "  {:<16} {:>6} {:>6} {:#018x} {:>7} {:#018x} {:>9.3} {:>7.3}",
                vlabel, alen, rlen, dhash, cbytes, chash, med, iqr
            );
        }
        println!();
    }
}
