//! Browser WebGPU compilation and execution parallel to `metal`.
use crate::codegen::{
    backend::Backend,
    wgsl::{ArgsStorage, TableBindings, WgslCaps, WgslOptions},
    wgsl_compute::{ComputeKind, ComputeSpec, VerticalRuns},
};
use crate::ir::Traversal as _;
use crate::ir::{ExprArena, ExprId, Kernel, arena::BufferDecl, bounds};
use std::sync::Arc;
use crate::codegen::linker::Selections;

type Error = Box<dyn std::error::Error>;

const KIND_SURFACE: u32 = 0;
const KIND_COMPUTE_REAL: u32 = 1;
const KIND_COMPUTE_WORD: u32 = 2;
const KIND_ARGS_STORAGE: u32 = 1 << 8;
#[derive(Clone, Copy)]
pub(crate) enum Target {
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

    fn lanes(&self) -> core::num::NonZeroU32 {
        core::num::NonZeroU32::MIN
    }
    fn search_model(&self) -> &'static crate::search::egraph::decision::SearchModel {
        crate::codegen::wgsl::search_model()
    }

    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: bounds::Axes,
    ) -> Result<Self::Program, Error> {
        let schedule_slots = match self.target {
            Target::Surface => 0,
            Target::Compute(_) => 2,
        };
        let args_flag =
            if ArgsStorage::for_count(arena.uniforms().len() + schedule_slots).is_storage() {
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
                    ComputeKind::WordIndices => KIND_COMPUTE_WORD,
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
pub(crate) struct Shader {
    pub(crate) kind: u32,
    pub(crate) source: String,
    pub(crate) tables: Vec<Arc<[f32]>>,
    pub(crate) planes: usize,
    pub(crate) frame_words: u32,
    pub(crate) tile: [u32; 2],
    pub(crate) workgroups: [u32; 2],
}

/// Device and lattice for which extraction is priced.
pub(crate) struct Compilation {
    pub(crate) shape: bounds::Axes,
    pub(crate) target: Target,
    pub(crate) caps: WgslCaps,
}

/// Price one workgroup. The dispatch grid is bound separately.
pub(crate) const TILE: bounds::Axes = bounds::fixed(crate::codegen::wgsl_compute::WORKGROUP);
impl Compilation {
    pub(crate) fn prepare(
        self,
        kernel: &Kernel,
        open: Option<&mut Vec<BufferDecl>>,
        image: Option<(u32, &str, [u32; 2])>,
    ) -> Result<Shader, Error> {
        self.prepare_with(&mut Selections::new(kernel), open, image)
    }

    fn prepare_with(
        self,
        selections: &mut Selections<'_>,
        mut open: Option<&mut Vec<BufferDecl>>,
        image: Option<(u32, &str, [u32; 2])>,
    ) -> Result<Shader, Error> {
        let kernel = selections.kernel;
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
        let captured_words = offset;
        let (runs, tile, workgroups) = match target {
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
                (VerticalRuns::Single, [0, 0], [0, 0])
            }
            Target::Compute(_) => {
                let runs = VerticalRuns::Multi;
                use crate::codegen::wgsl_compute::{bind_grid, plan_grid};
                let tile = match image {
                    Some((_, _, tile)) => tile,
                    None => plan_grid(TILE.extent(), runs)?.tile(),
                };
                (runs, tile, bind_grid(extent, tile)?)
            }
        };
        let compiler = WebGpuCompiler {
            target,
            tables: &tables,
            planes: &planes,
            options,
            runs,
        };
        let (kind, source) = match image {
            Some((kind, source, _)) => (kind, source.to_owned()),
            None => selections.emit(&compiler, TILE, compiler.search_model())?,
        };
        Ok(Shader {
            kind,
            source,
            tables: captures,
            planes: planes.len(),
            frame_words: offset - captured_words,
            tile,
            workgroups,
        })
    }
}

/// Cross-compile with the portable WebGPU capabilities.
pub(crate) fn surface(kernel: &Kernel, shape: bounds::Axes) -> Result<String, Error> {
    portable(&mut Selections::new(kernel), shape, Target::Surface).map(|(_, source, _)| source)
}

/// Emit a portable module using the baseline capabilities.
pub(crate) fn portable(
    selections: &mut Selections<'_>,
    shape: bounds::Axes,
    target: Target,
) -> Result<(u32, String, [u32; 2]), Error> {
    let mut slots = Vec::new();
    let open = Some(&mut slots);
    let shader = Compilation {
        shape,
        target,
        caps: WgslCaps::default(),
    }
    .prepare_with(selections, open, None)?;
    Ok((shader.kind, shader.source, shader.tile))
}
