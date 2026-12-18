//! A JIT entry owns immutable module bytes in the shared heap. Each agent
//! links an instance against that heap before execution.
use pixelflow_search::egraph::quotient::Rates;
/// Relative compilation and tabulation prices for this emitter.
pub const PRODUCT_RATES: Rates = Rates {
    expansion: 1_200_000,
    digit: 12,
    index: 2,
    group: 3,
    ..Rates::SIMD
};

use crate::CompileError;
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A shared, shape-specialized SIMD program.
pub struct CompiledKernel {
    id: usize,
    bytes: Box<[u8]>,
}
/// Result expected by the common compile cache.
pub struct CompileResult {
    pub code: CompiledKernel,
}

impl crate::jit_cache::Cpu {
    pub(crate) fn compile_rows(
        &self,
        kernel: &pixelflow_ir::Kernel,
        shape: LatticeShape,
        buffers: &[pixelflow_ir::arena::BufferDecl],
        uniforms: &[pixelflow_ir::arena::UniformDecl],
    ) -> Result<CompileResult, CompileError> {
        use crate::backend::Backend;
        self.compile(kernel, shape, buffers, uniforms)
    }
}

pub(crate) fn compile(
    arena: &ExprArena,
    root: ExprId,
    shape: LatticeShape,
) -> Result<CompileResult, CompileError> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let bytes = crate::web::executable(arena, root, shape)
        .unwrap_or_else(|e| panic!("Wasm kernel emission failed: {e}"));
    let id = NEXT
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .expect("exhausted Wasm JIT ids");
    Ok(CompileResult {
        code: CompiledKernel {
            id,
            bytes: bytes.into_boxed_slice(),
        },
    })
}

impl CompiledKernel {
    /// Stable entry identity and module bytes for linking on another agent.
    #[must_use]
    pub fn module(&self) -> (usize, &[u8]) {
        (self.id, &self.bytes)
    }

    /// Execute a pitched region on this worker.
    /// # Safety
    /// The directory, scalar block, origin and output must satisfy the
    /// compiled link and remain valid until the synchronous call returns.
    pub unsafe fn call_tables(
        &self,
        tables: *const *const f32,
        [args, origin]: [*const f32; 2],
        out: *mut f32,
        pitch: usize,
    ) {
        #[link(wasm_import_module = "jit")]
        unsafe extern "C" {
            fn invoke(
                id: usize,
                bytes: *const u8,
                len: usize,
                origin: *const f32,
                pitch: usize,
                tables: *const *const f32,
                args: *const f32,
                out: *mut f32,
            );
        }
        // SAFETY: the caller lends the region for the duration of invoke.
        unsafe {
            invoke(
                self.id,
                self.bytes.as_ptr(),
                self.bytes.len(),
                origin,
                pitch,
                tables,
                args,
                out,
            )
        }
    }
}
