//! A JIT entry owns immutable module bytes in the shared heap. Each agent
//! links an instance against that heap before execution.
#[path = "../emit/call.rs"]
mod call;

use crate::CompileError;
pub use call::CallContext;
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_search::egraph::decision::SearchModel;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A shared, shape-specialized SIMD program.
#[derive(Clone)]
pub struct CompiledKernel {
    id: usize,
    bytes: std::borrow::Cow<'static, [u8]>,
}
/// Result expected by the common compile cache.
pub struct CompileResult {
    pub code: CompiledKernel,
}

impl crate::jit_cache::Cpu {
    // The web backend has its own optimizer and no native row witness.
    pub(crate) fn compile_band(
        &self,
        kernel: &pixelflow_ir::Kernel,
        shape: LatticeShape,
        crate::jit_cache::Band { model, witness }: crate::jit_cache::Band<'_>,
    ) -> Result<CompiledKernel, CompileError> {
        assert!(
            witness.is_none(),
            "native row witness supplied to the web compiler"
        );
        let result = match model {
            Some(model) => self.scheduled_rows(kernel, shape, model)?,
            None => self.compile_rows(kernel, shape)?,
        };
        Ok(result.code)
    }
    pub(crate) fn scheduled_rows(
        &self,
        kernel: &pixelflow_ir::Kernel,
        shape: LatticeShape,
        model: &SearchModel,
    ) -> Result<CompileResult, CompileError> {
        let abi = &kernel.link_signature().expanded;
        use crate::backend::Backend;
        let optimized = pixelflow_search::runtime::RowPricing {
            lanes: self.row_lanes(),
            model,
        }
        .optimize(kernel.term(), shape)
        .map_err(CompileError::Optimization)?;
        let linked = crate::backend::linked(&optimized, abi);
        self.scheduled_emit(linked.0.term(linked.1), shape, model)
    }

    pub(crate) fn scheduled_emit(
        &self,
        term: pixelflow_ir::Term<'_>,
        shape: LatticeShape,
        model: &SearchModel,
    ) -> Result<CompileResult, CompileError> {
        emit_module(term, shape, model)
    }

    pub(crate) fn compile_rows(
        &self,
        kernel: &pixelflow_ir::Kernel,
        shape: LatticeShape,
    ) -> Result<CompileResult, CompileError> {
        use crate::backend::Backend;
        self.compile(kernel, shape)
    }
}

pub(crate) fn compile(
    arena: &ExprArena,
    root: ExprId,
    shape: LatticeShape,
) -> Result<CompileResult, CompileError> {
    emit_module(arena.term(root), shape, crate::platform_search_model())
}

#[link(wasm_import_module = "jit")]
unsafe extern "C" {
    // No pointers cross the boundary; the browser probes Relaxed SIMD once via
    // `WebAssembly.validate` and returns 1 when supported or 0 otherwise.
    safe fn supports_relaxed_simd() -> u32;
}

pub(crate) fn supports_relaxed_simd_flag() -> u32 {
    supports_relaxed_simd()
}

static EMISSIONS: AtomicUsize = AtomicUsize::new(0);

/// Modules emitted by this process, excluding linked programs.
#[must_use]
pub fn emission_count() -> usize {
    EMISSIONS.load(Ordering::Relaxed)
}

fn emit_module(
    term: pixelflow_ir::Term<'_>,
    shape: LatticeShape,
    model: &SearchModel,
) -> Result<CompileResult, CompileError> {
    EMISSIONS.fetch_add(1, Ordering::Relaxed);
    let bytes = crate::web::host_profile()
        .executable_with_schedule(term, shape, model)
        .unwrap_or_else(|e| panic!("Wasm kernel emission failed: {e}"));
    Ok(CompileResult {
        code: CompiledKernel::new(bytes.into()),
    })
}

impl CompiledKernel {
    pub(crate) fn new(bytes: std::borrow::Cow<'static, [u8]>) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("exhausted Wasm JIT ids");
        Self { id, bytes }
    }

    /// Emitted Wasm module bytes (parallel to native `CompiledKernel::as_bytes`).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Stable entry identity and module bytes for linking on another agent.
    #[must_use]
    pub fn module(&self) -> (usize, &[u8]) {
        (self.id, &self.bytes)
    }

    /// Execute a pitched region on this worker.
    /// # Safety
    /// The directory, scalar block, origin and output must satisfy the
    /// compiled link and remain valid until the synchronous call returns.
    pub unsafe fn call_tables(&self, context: CallContext, out: *mut f32, pitch: usize) {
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
                context.origin,
                pitch,
                context.tables,
                context.uniforms,
                out,
            )
        }
    }
}
