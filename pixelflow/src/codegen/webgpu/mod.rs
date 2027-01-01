//! Browser WebGPU compilation and execution parallel to `metal`.
use crate::codegen::{
    backend::Backend,
    wgsl::{ArgsStorage, TableBindings, WgslCaps, WgslOptions},
    wgsl_compute::{ComputeKind, ComputeSpec, RUN_ROWS, VerticalRuns},
};
use crate::ir::{ExprArena, ExprId, Kernel, LatticeShape, arena::BufferDecl};
use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
mod device;
#[cfg(target_arch = "wasm32")]
pub use device::*;

type Error = Box<dyn std::error::Error>;

const KIND_SURFACE: u32 = 0;
const KIND_COMPUTE_REAL: u32 = 1;
const KIND_COMPUTE_WORD: u32 = 2;
const KIND_ARGS_STORAGE: u32 = 1 << 8;
#[derive(Clone, Copy)]
enum Target {
    Surface,
    Compute(ComputeKind),
}

struct WebGpuCompiler<'a> {
    target: Target,
    tables: &'a [(u32, u32)],
    planes: &'a [usize],
    options: WgslOptions,
    runs: VerticalRuns,
}

impl Backend for WebGpuCompiler<'_> {
    type Program = (u32, String);
    type Error = Error;

    fn extract_rows(
        &self,
        kernel: &Kernel,
        shape: LatticeShape,
        model: &crate::search::egraph::decision::SearchModel,
    ) -> Result<alloc::sync::Arc<(ExprArena, ExprId)>, Error> {
        Ok(
            crate::codegen::schedule::Rows::independent(core::num::NonZeroU32::MIN, model)
                .extract(kernel, shape)?,
        )
    }
    fn search_model(&self) -> &'static crate::search::egraph::decision::SearchModel {
        crate::codegen::wgsl::search_model()
    }

    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Self::Program, Error> {
        let args_flag = if ArgsStorage::for_count(arena.uniforms().len()).is_storage() {
            KIND_ARGS_STORAGE
        } else {
            0
        };
        let (kind, source) = match self.target {
            Target::Surface => (
                KIND_SURFACE | args_flag,
                self.options.pixels(arena, root, self.tables)?,
            ),
            Target::Compute(compute_kind) => {
                let base_kind = match compute_kind {
                    ComputeKind::RealIndices => KIND_COMPUTE_REAL,
                    ComputeKind::WordPixels | ComputeKind::WordIndices => KIND_COMPUTE_WORD,
                };
                (
                    base_kind | args_flag,
                    ComputeSpec {
                        extent: shape.extent(),
                        bindings: TableBindings {
                            tables: self.tables,
                            planes: self.planes,
                        },
                        kind: compute_kind,
                        options: self.options,
                        runs: self.runs,
                    }
                    .emit(arena, root)?,
                )
            }
        };
        Ok((kind, source))
    }
}

/// Device-independent result of a WebGPU compilation.
struct Shader {
    kind: u32,
    source: String,
    tables: Vec<Arc<[f32]>>,
    planes: usize,
    workgroups: [u32; 2],
}

/// Device and lattice for which extraction is priced.
struct Compilation {
    shape: LatticeShape,
    target: Target,
    caps: WgslCaps,
}

impl Compilation {
    fn prepare(
        self,
        kernel: &Kernel,
        mut open: Option<&mut Vec<BufferDecl>>,
    ) -> Result<Shader, Error> {
        let Self {
            shape,
            target,
            caps,
        } = self;
        let extent = shape.extent();
        let [w, h] = extent;
        if w == 0 || h == 0 || w.checked_mul(h).is_none() {
            return Err("invalid WebGPU grid for 32-bit output indices".into());
        }
        let plan = &kernel.link_signature().expanded;
        let mut tables = Vec::with_capacity(plan.buffers.len());
        let mut captures = Vec::new();
        let mut offset = 0_u32;
        let mut planes = Vec::new();
        for decl in &plan.buffers {
            let len = decl
                .width
                .checked_mul(decl.height)
                .filter(|&n| n > 0 && n <= u32::MAX / 4)
                .ok_or("invalid WebGPU input extent")?;
            let Some((_, data)) = kernel.buffer_data().find(|(id, _)| *id == decl.id) else {
                let slots = open
                    .as_mut()
                    .ok_or_else(|| format!("missing WebGPU input {:?}", decl.id))?;
                slots.push(*decl);
                planes.push(tables.len());
                tables.push((0, len));
                continue;
            };
            if data.len() != len as usize {
                return Err(format!("invalid WebGPU table size for {:?}", decl.id).into());
            }
            tables.push((offset, len));
            offset = offset.checked_add(len).ok_or("WebGPU table overflow")?;
            captures.push(Arc::clone(data));
        }
        let options = WgslOptions { caps };
        let (runs, workgroups) = match target {
            Target::Surface => {
                // Keep the fragment layout independent of how many inputs the
                // scene reads. Each open plane follows the captured prefix.
                for slot in planes.drain(..) {
                    let (start, len) = &mut tables[slot];
                    *start = offset;
                    offset = offset
                        .checked_add(*len)
                        .filter(|&n| n <= u32::MAX / 4)
                        .ok_or("WebGPU surface table overflow")?;
                }
                (VerticalRuns::Single, [0, 0])
            }
            Target::Compute(_) => {
                let runs = if extent[1].is_multiple_of(RUN_ROWS) {
                    VerticalRuns::Multi
                } else {
                    VerticalRuns::Single
                };
                let dispatch = crate::codegen::wgsl_compute::plan_grid(extent, runs)?;
                (runs, dispatch.workgroups())
            }
        };
        let compiler = WebGpuCompiler {
            target,
            tables: &tables,
            planes: &planes,
            options,
            runs,
        };
        let (kind, source) = compiler.compile(kernel, shape)?;
        Ok(Shader {
            kind,
            source,
            tables: captures,
            planes: planes.len(),
            workgroups,
        })
    }
}

/// Cross-compile with the portable WebGPU capabilities.
pub(super) fn surface(kernel: &Kernel, shape: LatticeShape) -> Result<String, Error> {
    Ok(Compilation {
        shape,
        target: Target::Surface,
        caps: WgslCaps::default(),
    }
    .prepare(kernel, None)?
    .source)
}
