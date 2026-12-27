//! Experiment 14 — Self-Hosted PR #1622 Finite-Arithmetic Compiler Passes
//!
//! Verifies and benchmarks both self-hosted passes built directly on PR #1622
//! (`6f771c90c`) primitives:
//! 1. `SelfHostedBitMatrixReachability`: `BitMatrix::or_of_ands` (`OpKind::BitMatOr`)
//!    with a labeled `BitMatrix::xor_of_ands` (`OpKind::BitMatXor`) diamond control.
//! 2. `SelfHostedTropicalSlackEngine`: `Cost` (`OpKind::UAddSat`, `OpKind::UMin`,
//!    `Monoid::UMIN`, `Monoid::SATURATING_SUM`) evaluating 8 cost models in parallel
//!    with zero recompilation.
//!
//! Run:
//!   `cargo run --release -p pixelflow-pipeline --example exp14_finite_compiler_passes`

use std::time::Instant;

use pixelflow_compiler::kernel;
use pixelflow_ir::{ExprArena, LatticeShape, OpKind};
use pixelflow_pipeline::bitsliced_extract::BitSlicedEGraph;
use pixelflow_pipeline::finite_compiler_passes::{
    BitMatrixCapacity, PathJoin, SelfHostedBitMatrixReachability, SelfHostedTropicalSlackEngine,
    SlackCapacity, scalar_reachability, scalar_tropical_slack,
};
use pixelflow_pipeline::global_refinement::{CompactGraphView, ProductionBaseline};
use pixelflow_pipeline::shader_bench::named_shadertoy_kernel;
use pixelflow_search::egraph::native::{CostModel, EGraph, ENode, Vocabulary, insert};

kernel! {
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
}

fn build_cost_lanes(g: &EGraph, bs: &BitSlicedEGraph, prior: &CostModel) -> Vec<Vec<u32>> {
    let n_len = bs.num_nodes();
    let mut lanes = vec![vec![0u32; n_len]; 8];
    for n in 0..n_len {
        let cid = bs.node_class[n];
        let local_idx = n - bs.class_nodes[cid].start;
        let node = g.nodes(bs.orig_class[cid]).nth(local_idx).unwrap();
        let (base, op_opt) = match node {
            ENode::Op { op, .. } => (prior.cost(*op) as u32, Some(*op)),
            ENode::Derivative { .. } => (prior.cost(OpKind::Dwrt) as u32, Some(OpKind::Dwrt)),
            _ => (0, None),
        };
        lanes[0][n] = base; // LatencyPrior
        lanes[1][n] = u32::from(op_opt.is_some()); // Unit op count
        lanes[2][n] = match op_opt {
            Some(OpKind::Mul) => base.saturating_mul(3),
            _ => base,
        };
        lanes[3][n] = match op_opt {
            Some(OpKind::Div | OpKind::Recip | OpKind::Sqrt | OpKind::Rsqrt) => {
                base.saturating_mul(4)
            }
            _ => base,
        };
        lanes[4][n] = match op_opt {
            Some(OpKind::MulAdd) => 1,
            _ => base,
        };
        lanes[5][n] = match op_opt {
            Some(OpKind::Sin | OpKind::Cos | OpKind::Exp | OpKind::Ln | OpKind::Atan2) => {
                base.saturating_mul(5)
            }
            _ => base,
        };
        lanes[6][n] = if op_opt.is_some() {
            u32::MAX / 2 + 13
        } else {
            0
        }; // Saturation stress
        lanes[7][n] = base.saturating_add(((n as u32).wrapping_mul(2_654_435_761)) >> 28);
    }
    lanes
}

fn main() {
    let shape = LatticeShape::new([64, 64]);
    let prior = pixelflow_codegen::platform_cost_model();

    println!("=== Experiment 14: Self-Hosted PR #1622 Finite-Arithmetic Compiler Passes ===\n");

    // ── Part 1: 2,048-case BitMatrix::or_of_ands vs xor_of_ands Census ───────
    let t_bm_aot = Instant::now();
    let mut census_bm = SelfHostedBitMatrixReachability::compile(BitMatrixCapacity {
        max_blocks: 4,
        max_block_in_deg: 4,
        word_lanes: 16, // 64 seeds in parallel!
    });
    let census_aot_ms = t_bm_aot.elapsed().as_nanos() as f64 / 1e6;
    let or_tr = census_bm.or_ir_trace();
    let xor_tr = census_bm.xor_control_ir_trace();
    println!(
        "[Part 1] BitMatrix Reachability AOT (4 blk, 64 parallel seeds): {:.2} ms",
        census_aot_ms
    );
    println!("         OR  kernel IR trace: {:?}", or_tr);
    println!("         XOR control IR trace: {:?}", xor_tr);

    let mut rng: u64 = 0x1622_2048_DEAD_BEEF;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut exact_matches = 0usize;
    let mut xor_disagreements = 0usize;
    for _ in 0..2048 {
        let n = 8 + (next_u64() as usize % 17);
        let e_cnt = n + (next_u64() as usize % (n * 2));
        let mut edges = Vec::with_capacity(e_cnt);
        for _ in 0..e_cnt {
            edges.push(((next_u64() as usize) % n, (next_u64() as usize) % n));
        }
        let s = (next_u64() as usize) % n;
        census_bm.load_directed_graph(n, &edges);
        let (r_jit, _) = census_bm.solve_multi_seed(&[&[s]]);
        let r_ref = scalar_reachability(n, &edges, &[s]);
        if r_jit[0] == r_ref {
            exact_matches += 1;
        }
        let h2_or = census_bm.multi_hop_step(&[&[s]], 2, PathJoin::Or);
        let h2_xor = census_bm.multi_hop_step(&[&[s]], 2, PathJoin::Xor);
        if h2_or[0] != h2_xor[0] {
            xor_disagreements += 1;
        }
    }
    println!(
        "         2,048-case census: or_of_ands = {}/2048 bit-exact | xor_of_ands 2-hop cancellations = {}/2048\n",
        exact_matches, xor_disagreements
    );
    assert_eq!(exact_matches, 2048);

    // ── Build 6 Real Saturated PixelFlow Shaders ─────────────────────────────
    let mut shaders: Vec<(&str, EGraph, BitSlicedEGraph, CompactGraphView, Vec<usize>)> =
        Vec::new();
    let mut raw = vec![("rime_lace", rime_lace())];
    for name in [
        "kaleidoscope_fold",
        "smoothstep_vignette",
        "torus_slice",
        "metaballs",
        "julia_set",
    ] {
        let k = named_shadertoy_kernel(name).unwrap_or_else(|| panic!("missing shader {name}"));
        raw.push((name, k));
    }
    for (name, k) in raw {
        let mut a = ExprArena::new();
        let r = a.splice_term(k.term());
        let mut opt = ProductionBaseline::optimizer(shape);
        let mut eg = opt.egraph();
        let rc = insert(a.term(r), &mut eg, Vocabulary::Runtime).unwrap();
        let _ = opt.run(&mut eg, rc);
        let g = eg.into_graph();
        let bs = BitSlicedEGraph::from_egraph(&g, rc, prior);
        let view = CompactGraphView::try_from_egraph(&g, rc, a.uniforms().to_vec()).unwrap();
        let sig = view.deterministic_acyclic_completion();
        shaders.push((name, g, bs, view, sig));
    }

    // ── Part 2: BitMatrix::or_of_ands Multi-Seed Reachability on Real Shaders ─
    let max_blocks = shaders
        .iter()
        .map(|(_, _, _, v, _)| v.num_classes().div_ceil(8))
        .max()
        .unwrap();
    let max_bin = shaders
        .iter()
        .map(|(_, _, _, v, sig)| {
            let b = v.num_classes().div_ceil(8);
            let mut inc: Vec<std::collections::HashSet<usize>> =
                vec![std::collections::HashSet::new(); b];
            for (cid, &nidx) in sig.iter().enumerate() {
                for &ch in &v.class_nodes[cid][nidx].1 {
                    inc[ch / 8].insert(cid / 8);
                }
            }
            inc.iter()
                .map(std::collections::HashSet::len)
                .max()
                .unwrap_or(1)
        })
        .max()
        .unwrap()
        .max(1);

    let t_r_aot = Instant::now();
    let mut reach_eng = SelfHostedBitMatrixReachability::compile(BitMatrixCapacity {
        max_blocks,
        max_block_in_deg: max_bin,
        word_lanes: 16, // 64 seeds simultaneously!
    });
    let r_aot_ms = t_r_aot.elapsed().as_nanos() as f64 / 1e6;
    let r_addrs_before = reach_eng.resident_entry_addrs();

    println!(
        "=========================================================================================="
    );
    println!(
        "PART 2 — BitMatrix::or_of_ands Multi-Seed Reachability (64 seeds/call, AOT = {:.2} ms)",
        r_aot_ms
    );
    println!(
        "=========================================================================================="
    );
    println!(
        "{:<22} {:>7} {:>6} {:>6} {:>10} {:>10} {:>8}",
        "Shader", "Classes", "Blocks", "Iters", "JIT64(us)", "Scalar64", "ExactEq"
    );
    for (name, _, _, view, sig) in &shaders {
        reach_eng.load_egraph_extraction(view, sig);
        let c_len = view.num_classes();
        let seed_vecs: Vec<[usize; 1]> = (0..64).map(|i| [(i * 7) % c_len]).collect();
        let seed_slices: Vec<&[usize]> = seed_vecs.iter().map(|s| s.as_slice()).collect();

        // Warmup + timed 64-seed JIT solve.
        let (r_jit, iters) = reach_eng.solve_multi_seed(&seed_slices);
        let t_j = Instant::now();
        let (r_jit2, _) = reach_eng.solve_multi_seed(&seed_slices);
        let jit_us = t_j.elapsed().as_nanos() as f64 / 1000.0;
        assert_eq!(r_jit, r_jit2);

        let mut edges = Vec::new();
        for (cid, &nidx) in sig.iter().enumerate() {
            for &ch in &view.class_nodes[cid][nidx].1 {
                edges.push((cid, ch));
            }
        }
        let t_s = Instant::now();
        let mut all_eq = true;
        for (idx, s) in seed_slices.iter().enumerate() {
            let r_ref = scalar_reachability(c_len, &edges, s);
            if r_jit[idx] != r_ref {
                all_eq = false;
            }
        }
        let scalar_us = t_s.elapsed().as_nanos() as f64 / 1000.0;
        assert!(all_eq, "reachability mismatch on {name}");

        println!(
            "{:<22} {:>7} {:>6} {:>6} {:>10.1} {:>10.1} {:>8}",
            name,
            c_len,
            c_len.div_ceil(8),
            iters,
            jit_us,
            scalar_us,
            all_eq
        );
    }
    assert_eq!(r_addrs_before, reach_eng.resident_entry_addrs());
    println!("Zero recompilation verified across all 6 shaders (resident pointers identical).\n");

    // ── Part 3: Tropical (UMin, UAddSat) 8-Lane Slack Engine on Real Shaders ─
    let bs_refs: Vec<&BitSlicedEGraph> = shaders.iter().map(|(_, _, bs, _, _)| bs).collect();
    let slack_cap = SlackCapacity::for_egraphs(&bs_refs, 8);
    let t_sl_aot = Instant::now();
    let mut slack_eng = SelfHostedTropicalSlackEngine::compile(slack_cap);
    let sl_aot_ms = t_sl_aot.elapsed().as_nanos() as f64 / 1e6;
    let sl_addrs_before = slack_eng.resident_entry_addrs();

    println!(
        "=========================================================================================="
    );
    println!(
        "PART 3 — Tropical Cost (UMin + UAddSat) 8-Lane Slack Engine (AOT = {:.2} ms)",
        sl_aot_ms
    );
    println!("         IR trace: {:?}", slack_eng.ir_trace());
    println!(
        "=========================================================================================="
    );
    println!(
        "{:<22} {:>6} {:>6} {:>5} {:>5} {:>9} {:>9} {:>7} {:>7} {:>8}",
        "Shader",
        "Cls",
        "Nodes",
        "FwdI",
        "BwdI",
        "JIT8(us)",
        "Scal8(us)",
        "Opt%",
        "Inf%",
        "ExactEq"
    );

    for (name, g, bs, _, _) in &shaders {
        let lanes = build_cost_lanes(g, bs, prior);
        let lane_slices: Vec<&[u32]> = lanes.iter().map(Vec::as_slice).collect();
        slack_eng.load_egraph(bs);

        let res = slack_eng.solve_slack_multi_lane(&lane_slices);
        let t_j = Instant::now();
        let res2 = slack_eng.solve_slack_multi_lane(&lane_slices);
        let jit_us = t_j.elapsed().as_nanos() as f64 / 1000.0;

        let t_s = Instant::now();
        let mut exact = true;
        for (l, costs) in lane_slices.iter().enumerate() {
            let expected = scalar_tropical_slack(bs, costs);
            if res.lanes[l] != expected || res2.lanes[l] != expected {
                exact = false;
            }
        }
        let scalar_us = t_s.elapsed().as_nanos() as f64 / 1000.0;
        assert!(exact, "tropical slack mismatch on {name}");

        // Lane 0 (LatencyPrior) pruning breakdown:
        let l0 = &res.lanes[0];
        let n_len = l0.node_slack.len();
        let opt_cnt = l0.node_slack.iter().filter(|&&s| s == 0).count();
        let inf_cnt = l0.node_slack.iter().filter(|&&s| s == u32::MAX).count();
        println!(
            "{:<22} {:>6} {:>6} {:>5} {:>5} {:>9.1} {:>9.1} {:>6.1}% {:>6.1}% {:>8}",
            name,
            bs.num_classes(),
            n_len,
            res.fwd_iters,
            res.bwd_iters,
            jit_us,
            scalar_us,
            100.0 * opt_cnt as f64 / n_len.max(1) as f64,
            100.0 * inf_cnt as f64 / n_len.max(1) as f64,
            exact
        );
    }
    assert_eq!(sl_addrs_before, slack_eng.resident_entry_addrs());
    println!("Zero recompilation verified across all 6 shaders (3 resident pointers identical).");
}
