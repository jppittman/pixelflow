//! The measurement and research tools, run by the one `pipeline` binary:
//! `cargo run --release -p pixelflow --features pipeline --bin pipeline -- <tool> [args]`.

mod bench_jit_compile_cost;
mod bench_jit_corpus;
mod bench_jit_profile;
mod corpus_gaps;
mod counterfactual_credit;
mod egraph_profile;
mod eval_control_guides;
mod gen_r2g_trajectories;
mod gen_strict_labels;
mod guide_coverage_table;
mod guide_headroom;
mod guide_scope_saturation_delta;
mod measure_latency_prior;
mod phase3_at_budget_eval;
mod phase3_bilinear_eval;
mod phase3_bisect_eval;
mod phase3_round2_new_rules;
mod phase3_round2_unguided_curves;
mod phase3_unguided_baseline;
mod r2g_spread_vs_budget;
mod skew_test_bilinear_guide;
mod skew_test_linear_guide;
mod strict_label_output_class_recount;
mod tightened_labeler_rank;
mod train_guide;
mod train_guide_bilinear;
mod train_guide_r2g;
mod validate_corpus;

const TOOLS: &[&str] = &[
    "bench_jit_compile_cost",
    "bench_jit_corpus",
    "bench_jit_profile",
    "corpus_gaps",
    "counterfactual_credit",
    "egraph_profile",
    "eval_control_guides",
    "gen_r2g_trajectories",
    "gen_strict_labels",
    "guide_coverage_table",
    "guide_headroom",
    "guide_scope_saturation_delta",
    "measure_latency_prior",
    "phase3_at_budget_eval",
    "phase3_bilinear_eval",
    "phase3_bisect_eval",
    "phase3_round2_new_rules",
    "phase3_round2_unguided_curves",
    "phase3_unguided_baseline",
    "r2g_spread_vs_budget",
    "skew_test_bilinear_guide",
    "skew_test_linear_guide",
    "strict_label_output_class_recount",
    "tightened_labeler_rank",
    "train_guide",
    "train_guide_bilinear",
    "train_guide_r2g",
    "validate_corpus",
];

/// Runs the tool named by `argv[0]` with the remaining arguments.
pub fn run(argv: Vec<String>) {
    let tool = argv
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("no tool named; expected one of {TOOLS:?}"));
    match tool.as_str() {
        "bench_jit_compile_cost" => {
            refuse_arguments(&argv);
            bench_jit_compile_cost::run()
        }
        "bench_jit_corpus" => bench_jit_corpus::run(argv),
        "bench_jit_profile" => {
            refuse_arguments(&argv);
            bench_jit_profile::run()
        }
        "corpus_gaps" => corpus_gaps::run(argv),
        "counterfactual_credit" => counterfactual_credit::run(argv),
        #[cfg(feature = "profiling")]
        "egraph_profile" => {
            refuse_arguments(&argv);
            egraph_profile::run()
        }
        #[cfg(not(feature = "profiling"))]
        "egraph_profile" => {
            panic!("egraph_profile counts allocations: build with --features profiling")
        }
        "eval_control_guides" => eval_control_guides::run(argv),
        "gen_r2g_trajectories" => gen_r2g_trajectories::run(argv),
        "gen_strict_labels" => gen_strict_labels::run(argv),
        "guide_coverage_table" => guide_coverage_table::run(argv),
        "guide_headroom" => guide_headroom::run(argv),
        "guide_scope_saturation_delta" => guide_scope_saturation_delta::run(argv),
        "measure_latency_prior" => {
            refuse_arguments(&argv);
            measure_latency_prior::run()
        }
        "phase3_at_budget_eval" => phase3_at_budget_eval::run(argv),
        "phase3_bilinear_eval" => phase3_bilinear_eval::run(argv),
        "phase3_bisect_eval" => phase3_bisect_eval::run(argv),
        "phase3_round2_new_rules" => phase3_round2_new_rules::run(argv),
        "phase3_round2_unguided_curves" => phase3_round2_unguided_curves::run(argv),
        "phase3_unguided_baseline" => phase3_unguided_baseline::run(argv),
        "r2g_spread_vs_budget" => r2g_spread_vs_budget::run(argv),
        "skew_test_bilinear_guide" => skew_test_bilinear_guide::run(argv),
        "skew_test_linear_guide" => skew_test_linear_guide::run(argv),
        "strict_label_output_class_recount" => strict_label_output_class_recount::run(argv),
        "tightened_labeler_rank" => tightened_labeler_rank::run(argv),
        "train_guide" => train_guide::run(argv),
        "train_guide_bilinear" => train_guide_bilinear::run(argv),
        "train_guide_r2g" => train_guide_r2g::run(argv),
        "validate_corpus" => validate_corpus::run(argv),
        unknown => panic!("unknown tool `{unknown}`; expected one of {TOOLS:?}"),
    }
}

/// A tool that reads no arguments refuses them rather than ignoring them.
fn refuse_arguments(argv: &[String]) {
    assert!(
        argv.len() == 1,
        "{} takes no arguments, got {:?}",
        argv[0],
        &argv[1..]
    );
}
