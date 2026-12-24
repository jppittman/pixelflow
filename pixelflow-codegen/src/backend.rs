//! Optimize and relink a field before handing it to a target emitter.
use crate::CompileError;
use pixelflow_ir::{ExprArena, ExprId, Kernel, LatticeShape, key::Canonical};

pub(crate) trait Backend {
    type Program;
    type Error: From<CompileError>;
    /// Platform search model (op/branch cost vector + derived cache/call
    /// matrix) governing e-graph extraction before emitting for this backend.
    fn search_model(&self) -> &'static pixelflow_search::egraph::decision::SearchModel;
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Self::Program, Self::Error>;

    // Optimize named units before linking. Extraction can reorder slots, so
    // restore the canonical ABI shared by the caller and the compiled code.
    fn compile(&self, kernel: &Kernel, shape: LatticeShape) -> Result<Self::Program, Self::Error> {
        let optimized = pixelflow_search::runtime::optimize_runtime_with_search(
            kernel.term(),
            shape,
            self.search_model(),
        )
        .map_err(CompileError::Optimization)?;
        with_linked(
            &optimized,
            &kernel.link_signature().expanded,
            |arena, root| self.emit(arena, root, shape),
        )
    }
}
pub(crate) fn with_linked<T>(
    (arena, root): &(ExprArena, ExprId),
    link: &Canonical,
    emit: impl FnOnce(&ExprArena, ExprId) -> T,
) -> T {
    if link.buffers.is_empty() && link.uniforms.is_empty() {
        return emit(arena, *root);
    }
    let (linked, root) = arena.relink(*root, &link.buffers, &link.uniforms);
    emit(&linked, root)
}
