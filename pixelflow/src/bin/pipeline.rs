//! Runs one of `pixelflow`'s measurement and research tools; see
//! `src/pipeline/tools/mod.rs`.

#[cfg(feature = "profiling")]
#[global_allocator]
static GLOBAL: pixelflow::__private::CountingAlloc = pixelflow::__private::CountingAlloc;

fn main() {
    pixelflow::__private::run_pipeline_tool(std::env::args().skip(1).collect());
}
