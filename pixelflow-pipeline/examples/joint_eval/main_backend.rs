use pixelflow_codegen::emit::CompileResult;
use pixelflow_codegen::jit_cache::FrameImages;
use pixelflow_ir::{LatticeShape, Term};
use pixelflow_pipeline::global_refinement::ProductionBaseline;
use pixelflow_search::egraph::decision::SearchModel;
pub const BASE: &str = "main";

pub(super) fn prices(_: &str) -> std::collections::BTreeMap<(&'static str, &'static str), u32> {
    panic!("the upstream control only accepts main")
}

pub(super) fn attention(_: &std::path::Path) -> Box<dyn super::Attention> {
    panic!("the upstream control only accepts main")
}

pub fn select(source: Term<'_>, shape: LatticeShape, _: &SearchModel) -> ProductionBaseline {
    ProductionBaseline::measure(source, shape).expect("production selection")
}
pub fn emit(selected: Term<'_>, shape: LatticeShape, _: &SearchModel) -> CompileResult {
    FrameImages::new(None)
        .profile_extracted(selected, shape)
        .expect("production emission")
}
