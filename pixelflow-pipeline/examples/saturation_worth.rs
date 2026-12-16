//! Compare direct emission against the current runtime optimizer on the same
//! latency batch. Both arms use the same session and uniform defaults.
//!
//! cargo run --release -p pixelflow-pipeline --example saturation_worth

use pixelflow_pipeline::jit_bench::{BenchMode, BenchSession};
use pixelflow_pipeline::shader_bench::{SHADERTOY_KERNEL_NAMES, named_shadertoy_kernel};
use pixelflow_search::runtime::optimize_runtime;

fn main() {
    println!(
        "{:<22} {:>5} {:>5} {:>10} {:>10} {:>9}",
        "kernel", "raw", "opt", "identity", "saturated", "speedup"
    );
    let mut session = BenchSession::new();
    let mut total_identity = 0.0;
    let mut total_saturated = 0.0;
    let mode = BenchMode::Latency;
    for name in SHADERTOY_KERNEL_NAMES {
        let kernel =
            named_shadertoy_kernel(name).unwrap_or_else(|| panic!("missing shader {name}"));
        let mut arena = pixelflow_ir::ExprArena::new();
        let root = arena.splice_term(kernel.term());
        let optimized = optimize_runtime(kernel.term(), mode.shape())
            .unwrap_or_else(|e| panic!("{name}: optimization failed: {e:?}"));
        let (opt, opt_root) = optimized.as_ref();
        let identity = session
            .benchmark_arena(&arena, root, mode)
            .unwrap_or_else(|e| panic!("{name}: identity measurement failed: {e}"));
        let saturated = session
            .benchmark_arena(opt, *opt_root, mode)
            .unwrap_or_else(|e| panic!("{name}: optimized measurement failed: {e}"));
        total_identity += identity.ns;
        total_saturated += saturated.ns;
        println!(
            "{name:<22} {:>5} {:>5} {:>9.3}ns {:>9.3}ns {:>8.2}x",
            arena.len(),
            opt.len(),
            identity.ns,
            saturated.ns,
            identity.ns / saturated.ns
        );
    }
    println!(
        "total: identity {total_identity:.3}ns, saturated {total_saturated:.3}ns — {:.2}x",
        total_identity / total_saturated
    );
}
