//! Cross-compile packed pixel kernels. Both targets share one optimized DAG,
//! canonical argument order and contiguous, read-only f32 table image.
mod wasm;
use crate::{CompileError, backend::Backend};
use pixelflow_ir::{ExprArena, ExprId, Kernel, LatticeShape, Uniform};
pub use wasm::row_dispatch;
type Error = Box<dyn std::error::Error>;

/// A browser program with its linked input data.
pub struct Pixels {
    graph: Graph,
    /// Read-only tables in little-endian order.
    pub tables: Vec<u8>,
    /// Canonical slot for each caller argument.
    pub slots: Vec<usize>,
    /// Initial argument block including captured constants.
    pub defaults: Vec<f32>,
}

struct Graph {
    arena: ExprArena,
    root: ExprId,
    extent: [u32; 2],
    tables: Vec<(u32, u32)>,
    words: u32,
}

impl Pixels {
    /// Shared memory required by the SIMD module, in 64 KiB Wasm pages.
    pub fn minimum_pages(&self) -> Result<u64, Error> {
        let g = &self.graph;
        wasm::minimum_pages(g.extent, g.words, g.arena.uniforms().len())
    }

    /// Emit a SIMD128 module importing shared env.memory. The exported
    /// collapse(first_row, exclusive_end, tables, args, output) takes byte
    /// addresses. Output begins at the first pixel of the supplied stripe.
    pub fn wasm(&self) -> Result<Vec<u8>, Error> {
        let g = &self.graph;
        use pixelflow_ir::{Variance, variance};
        use wasm::Scope;
        let dag = g.arena.dag();
        let table = variance::table(dag);
        let placement = dag
            .iter()
            .map(|node| match table[node] {
                Variance::CONST => Ok(Scope::Call),
                Variance::Y => Ok(Scope::Row),
                Variance::X | Variance::COORDS => Ok(Scope::Batch),
                other => Err(format!("unsupported SIMD variance {other:?}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        wasm::pixels(
            (&g.arena, g.root),
            g.extent,
            &g.tables,
            self.minimum_pages()?,
            &placement,
        )
    }

    /// Emit a fullscreen triangle and fragment shader. The low byte is red.
    /// Storage bindings 0 and 1 hold canonical arguments and tables respectively.
    pub fn wgsl(&self) -> Result<String, Error> {
        let g = &self.graph;
        crate::wgsl::pixels(&g.arena, g.root, &g.tables)
    }
}

struct Browser;
impl Backend for Browser {
    type Program = Graph;
    type Error = Error;
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Self::Program, Error> {
        let (arena, root) =
            pixelflow_ir::passes::legalize_front(arena, root).map_err(CompileError::Legalize)?;
        let (arena, root) = pixelflow_ir::passes::legalize_back(&arena, root);
        let (arena, root) = arena.compact(root);
        let mut words = 0u32;
        let mut tables = Vec::new();
        for b in arena.buffers() {
            let len = b
                .width
                .checked_mul(b.height)
                .filter(|&n| n > 0)
                .ok_or("invalid table extent")?;
            tables.push((words, len));
            words = words.checked_add(len).ok_or("table overflow")?;
        }
        Ok(Graph {
            arena,
            root,
            extent: shape.extent(),
            tables,
            words,
        })
    }
}
/// Compile a packed-word field sampled at pixel centers. Arguments are linked by identity.
pub fn pixels(kernel: &Kernel, extent: [u32; 2], args: &[Uniform]) -> Result<Pixels, Error> {
    if extent.contains(&0) {
        return Err("empty browser lattice".into());
    }
    let shape = LatticeShape::new(extent);
    let plan = &kernel.link_signature().expanded;
    let slots = args
        .iter()
        .map(|a| {
            plan.uniforms
                .iter()
                .position(|u| a.identity() == u.id)
                .ok_or("missing browser uniform")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut tables = Vec::new();
    for b in &plan.buffers {
        let (_, data) = kernel
            .buffer_data()
            .find(|(id, _)| *id == b.id)
            .ok_or("missing browser table")?;
        if b.width.checked_mul(b.height) != Some(u32::try_from(data.len())?) {
            return Err("browser table length mismatch".into());
        }
        tables.extend(data.iter().flat_map(|x| x.to_le_bytes()));
    }
    let graph = Browser.compile(kernel, shape, &plan.buffers, &plan.uniforms)?;
    Ok(Pixels {
        graph,
        tables,
        slots,
        defaults: plan.uniforms.iter().map(|u| u.default).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_arguments_keep_captured_defaults() {
        let a = Uniform::new(2.);
        let b = Uniform::new(7.);
        let k = Kernel::x()
            .mul(&a.kernel())
            .add(&b.kernel())
            .trunc_to_int()
            .into_kernel();
        let linked = pixels(&k, [8, 2], &[b]).unwrap();
        assert_eq!(linked.defaults[linked.slots[0]], 7.);
        assert!(linked.defaults.contains(&2.));
        assert!(linked.wasm().unwrap().starts_with(b"\0asm"));
        assert!(linked.wgsl().unwrap().contains("@fragment"));
        assert!(pixels(&k, [8, 2], &[Uniform::new(7.)]).is_err());
    }

    #[test]
    fn shared_memory_includes_the_uniform_after_a_full_plane() {
        let u = Uniform::new(1.);
        let k = Kernel::x().add(&u.kernel());
        let linked = pixels(&k, [2048, 2048], &[u]).unwrap();
        assert_eq!(linked.minimum_pages().unwrap(), 257);
    }

    #[test]
    fn unsupported_simd_tail_does_not_prevent_gpu_compilation() {
        let k = Kernel::x().trunc_to_int().into_kernel();
        let linked = pixels(&k, [7, 2], &[]).unwrap();
        assert!(linked.wasm().unwrap_err().to_string().contains("divisible"));
        linked.wgsl().unwrap();
        assert!(pixels(&k, [0, 2], &[]).is_err());
    }
}
