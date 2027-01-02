pub(crate) use super::backend::Backend;
pub(crate) use super::emit::shader::Sort;
pub(crate) use super::linker::factored;
pub use super::metal_cost::{cost_model, cost_vector};
pub(crate) use super::msl::{
    Destination, Input, Linked, Metal, Sampling, TILE, metal_search_model,
};
pub(crate) use super::program::{DensePlan, Linearize, TailPadding, dense_plan};
pub(crate) use super::wgsl::WgslCaps;
pub(crate) use super::wgsl_compute::{ComputeKind, bind_grid, decode_device_caps};
pub(crate) use super::wgsl_program::{Compilation, Shader, Target};

pub trait FrameImagesInternal {
    fn compile_linearized(
        &self,
        kernel: &crate::ir::Kernel,
        shape: crate::ir::bounds::Axes,
        lin: Linearize,
    ) -> Result<super::jit_cache::Linked, super::CompileError>;
}

impl FrameImagesInternal for super::jit_cache::FrameImages<'_> {
    fn compile_linearized(
        &self,
        kernel: &crate::ir::Kernel,
        shape: crate::ir::bounds::Axes,
        lin: Linearize,
    ) -> Result<super::jit_cache::Linked, super::CompileError> {
        self.linearized(kernel, shape, lin)
    }
}
