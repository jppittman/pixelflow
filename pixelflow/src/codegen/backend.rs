//! Optimize and relink a field before handing it to a target emitter.
use alloc::borrow::Cow;

use crate::codegen::CompileError;
use crate::ir::{ExprArena, ExprId, Kernel, bounds, key::Canonical};

pub(crate) trait Backend {
    type Program;
    type Error: From<CompileError>;
    /// Platform search model (op/branch cost vector + derived cache/call
    /// matrix) governing e-graph extraction before emitting for this backend.
    fn search_model(&self) -> &'static crate::search::egraph::decision::SearchModel;
    /// Extract the row expression for this backend under `model`.
    fn extract_rows(
        &self,
        kernel: &Kernel,
        shape: bounds::Axes,
        model: &crate::search::egraph::decision::SearchModel,
    ) -> Result<alloc::sync::Arc<(ExprArena, ExprId)>, Self::Error>;
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: bounds::Axes,
    ) -> Result<Self::Program, Self::Error>;

    // Optimize named units before linking. Extraction can reorder slots, so
    // restore the canonical ABI shared by the caller and the compiled code.
    fn compile(&self, kernel: &Kernel, shape: bounds::Axes) -> Result<Self::Program, Self::Error> {
        self.compile_with_search(kernel, shape, self.search_model())
    }
    fn compile_with_search(
        &self,
        kernel: &Kernel,
        shape: bounds::Axes,
        model: &crate::search::egraph::decision::SearchModel,
    ) -> Result<Self::Program, Self::Error> {
        let optimized = self.extract_rows(kernel, shape, model)?;
        let term = linked(&optimized, &kernel.link_signature().expanded);
        self.emit(&term.0, term.1, shape)
    }
}

/// A caller may retain unused inputs. Slot order is independent of the search key.
#[derive(Clone, Copy)]
pub(crate) struct Slots<'a> {
    pub buffers: &'a [crate::ir::arena::BufferDecl],
    pub uniforms: &'a [crate::ir::arena::UniformDecl],
}
impl<'a> From<&'a Canonical> for Slots<'a> {
    fn from(c: &'a Canonical) -> Self {
        Self {
            buffers: &c.buffers,
            uniforms: &c.uniforms,
        }
    }
}

/// Rebind a selected expression to the caller's slots.
pub(crate) fn linked<'a, 'b>(
    term: &'a (ExprArena, ExprId),
    link: impl Into<Slots<'b>>,
) -> Cow<'a, (ExprArena, ExprId)> {
    let link = link.into();
    // Extraction can leave dead declarations even when the caller has
    // no inputs. They would displace the private schedule slots.
    if term.0.buffers() == link.buffers && term.0.uniforms() == link.uniforms {
        return Cow::Borrowed(term);
    }
    let (arena, root) = term;
    Cow::Owned(arena.relink(*root, link.buffers, link.uniforms))
}
