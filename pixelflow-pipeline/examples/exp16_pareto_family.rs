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

use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::bitsliced_extract::BitSlicedEGraph;
use pixelflow_pipeline::circuit_eval::CircuitMatrixCircuitEval;
use pixelflow_pipeline::factor_pgo::{KernelSummaryCache, OpVocab};
use pixelflow_pipeline::finite_compiler_passes::{SelfHostedTropicalSlackEngine, SlackCapacity};
use pixelflow_pipeline::global_refinement::{CompactGraphView, ProductionBaseline};
use pixelflow_pipeline::jit_bench::BenchSession;
use pixelflow_pipeline::pareto_family::{
    DEFAULT_PARETO_MUS, MeasuredImpl, ParetoProblem, TropicalSemiring,
    generate_neural_pareto_family, nondominated_2d_speed_size, nondominated_3d_speed_size_spills,
};

#[path = "support/lattice_fixtures.rs"]
mod lattice_fixtures;

#[path = "support/lattice_training.rs"]
mod lattice_training;
use lattice_training::{TRAIN_EPOCHS, build_training_programs, train_disjoint_value_model};

const LATTICE_W: u32 = 64;
const LATTICE_H: u32 = 64;

const SELECTION_ROUNDS: usize = 9;
const INTERLEAVED_ROUNDS: usize = 2 * SELECTION_ROUNDS;
const DP: usize = 1;
const REPLICA: usize = 2;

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
    session: &mut BenchSession,
    name: &str,
    variants: &[FamilyVariant],
    shape: LatticeShape,
    seed: u64,
) -> Measurements {
    let run = session
        .interleave_lattice(
            variants.iter().map(|v| (&v.arena, v.root)),
            shape,
            seed,
            INTERLEAVED_ROUNDS,
        )
        .unwrap_or_else(|e| panic!("benchmark failed for {name}: {e}"));
    let mut total_nonfinite = 0;
    let mut eligible = Vec::with_capacity(variants.len());
    assert_eq!(
        run.timings[DP].identical_to, run.timings[REPLICA].identical_to,
        "A/A machine code or bindings differ"
    );
    if run.source_nonfinite > 0 {
        eprintln!(
            "[Source] {name} contains {} nonfinite samples. Matching nonfinite values count as matches.",
            run.source_nonfinite
        );
    }
    for (i, timing) in run.timings.iter().enumerate() {
        let rel = timing.num.max_rel;
        let nf = timing.num.nonfinite_mismatches;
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

    let retime = |i: usize| run.timings[i].summarize(SELECTION_ROUNDS..).0;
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
            let (median_ns, iqr_ns) = run.timings[i].summarize(..SELECTION_ROUNDS);
            let ck = &run.timings[i];
            MeasuredImpl {
                label: v.label.clone(),
                semiring: v.semiring,
                mu_size: v.mu_size,
                median_ns,
                iqr_ns,
                code_bytes: ck.bytes,
                spill_count: ck.spill_count,
                frame_bytes: ck.frame_bytes,
                hoisted_values: ck.hoisted_values,
                active_nodes: v.active_nodes,
                max_rel_err: ck.num.max_rel,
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
    let mut session = BenchSession::new();
    let shape = LatticeShape::new([LATTICE_W, LATTICE_H]);
    let vocab = OpVocab::build();
    let cache = KernelSummaryCache::new();

    println!(
        "=== Backprop PGO v2 — Experiment 16: Multi-Objective Supported Pareto Family (μ-Sweep) ===\n"
    );

    let (trained_eval, n_pairs, train_s) = train_disjoint_value_model(
        &mut session,
        2026_0016,
        &build_training_programs(),
        &vocab,
        shape,
    );
    println!(
        "[Train]    15 disjoint programs -> {} pairs, {} epochs in {:.2}s.",
        n_pairs, TRAIN_EPOCHS, train_s
    );
    let ce = CircuitMatrixCircuitEval {
        eval: &trained_eval,
        vocab: &vocab,
        cache: &cache,
    };

    let raw_suite = lattice_fixtures::evaluation().map(|(name, _, k)| (name, k));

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

        let run = measure_family(
            &mut session,
            sh.name,
            &variants,
            shape,
            0x1600_0000 + sidx as u64,
        );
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
