//! Optimize and relink a field before handing it to a target emitter.
use crate::CompileError;
use pixelflow_ir::{
    ExprArena, ExprId, Kernel, LatticeShape,
    arena::{BufferDecl, UniformDecl},
};

pub(crate) trait Backend {
    type Program;
    type Error: From<CompileError>;
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Self::Program, Self::Error>;

    // Optimize named units before linking. Extraction can reorder slots, so
    // restore the canonical ABI shared by the caller and the compiled code.
    fn compile(
        &self,
        kernel: &Kernel,
        shape: LatticeShape,
        buffers: &[BufferDecl],
        uniforms: &[UniformDecl],
    ) -> Result<Self::Program, Self::Error> {
        let (arena, root) = kernel.parts();
        let optimized = pixelflow_search::runtime::optimize_runtime_arena(arena, root, shape)
            .map_err(CompileError::Optimization)?;
        let (arena, root) = optimized.as_ref();
        if buffers.is_empty() && uniforms.is_empty() {
            return self.emit(arena, *root, shape);
        }
        let (linked, root) = arena.relink(*root, buffers, uniforms);
        self.emit(&linked, root, shape)
    }
}
