//! Optimize and relink a field before handing it to a target emitter.
use alloc::borrow::Cow;

use crate::CompileError;
use pixelflow_ir::{ExprArena, ExprId, Kernel, LatticeShape, key::Canonical};

pub(crate) trait Backend {
    type Program;
    type Error: From<CompileError>;
    /// Platform search model (op/branch cost vector + derived cache/call
    /// matrix) governing e-graph extraction before emitting for this backend.
    fn search_model(&self) -> &'static pixelflow_search::egraph::decision::SearchModel;
    /// Samples per row instruction. A scalar shader invocation handles one.
    fn row_lanes(&self) -> core::num::NonZeroU32;
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Self::Program, Self::Error>;

    // Optimize named units before linking. Extraction can reorder slots, so
    // restore the canonical ABI shared by the caller and the compiled code.
    fn compile(&self, kernel: &Kernel, shape: LatticeShape) -> Result<Self::Program, Self::Error> {
        self.compile_with_search(kernel, shape, self.search_model())
    }
    fn compile_with_search(
        &self,
        kernel: &Kernel,
        shape: LatticeShape,
        model: &pixelflow_search::egraph::decision::SearchModel,
    ) -> Result<Self::Program, Self::Error> {
        let optimized = pixelflow_search::runtime::RowPricing {
            lanes: self.row_lanes(),
            model,
        }
        .optimize(kernel.term(), shape)
        .map_err(CompileError::Optimization)?;
        let term = linked(&optimized, &kernel.link_signature().expanded);
        self.emit(&term.0, term.1, shape)
    }
}

/// `term` with its slots in `link`'s order; `term` itself when it has none.
pub(crate) fn linked<'a>(
    term: &'a (ExprArena, ExprId),
    link: &Canonical,
) -> Cow<'a, (ExprArena, ExprId)> {
    if link.buffers.is_empty() && link.uniforms.is_empty() {
        return Cow::Borrowed(term);
    }
    let (arena, root) = term;
    Cow::Owned(arena.relink(*root, &link.buffers, &link.uniforms))
}
