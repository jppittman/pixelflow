//! Split a CPU record demand at the existing scalar ABI. Cache the binding
//! permutation beside each program, never beside shared machine code.

use super::archive::{Archive, Loader};
use super::std::collections::HashSet;
use super::{Directory, DiscreteArgument, Link, Manifold, UniformBlock};
use crate::lattice::record::Product;
use crate::{Collapse, Cpu, Lattice, LatticeKernel, Record, RecordKernel, RecordTable};
use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};
use pixelflow_ir::arena::{BufferDecl, UniformDecl};
use pixelflow_ir::{Bindings, ExprArena, ExprData, Kernel, OpKind};

#[derive(Clone)]
struct Plane {
    program: Manifold,
    offsets: Arc<[usize]>,
}

impl Plane {
    fn inputs(&self) -> impl Iterator<Item = &BufferDecl> {
        let codes = &self.program.codes;
        // A fully captured program has already consumed its capture list.
        codes
            .slots
            .iter()
            .zip(&codes.captured)
            .filter_map(|(slot, base)| base.is_none().then_some(slot))
    }
}

/// A CPU program for one record, specialized to one extent.
#[derive(Clone)]
pub struct RecordManifold<R> {
    planes: Product<R, Plane>,
    block: UniformBlock,
    extent: [u32; 2],
}

/// Split at the final sampling coordinates. Application search can inline
/// an earlier name or choose a different expansion for each result. Name
/// a shared comparison *after* that substitution so each use gets the same
/// optimization unit. A demand for one field never needs this walk.
fn split<R: Record>(record: &RecordKernel<R>) -> RecordKernel<R> {
    if record.outputs.len() == 1 {
        return record.clone();
    }
    let mut source = ExprArena::new();
    let roots = record.map(|_, field| source.splice_term(field.linked().term()));
    let mut first = BTreeMap::new();
    let mut shared = BTreeMap::new();
    for &(name, root) in roots.outputs.iter() {
        for node in source.at(root).descendants() {
            if let (ExprData::Op(OpKind::If), [condition, _, _]) = (node.get(), &*node.kids()) {
                let mask = source.id_of(*condition);
                if *first.entry(mask).or_insert(root) != root {
                    shared.insert(mask, name);
                }
            }
        }
    }
    if shared.is_empty() {
        return record.clone();
    }
    // Symbolic differentiation opens every name it reaches. A split
    // cannot promise one extraction for a decision under that derivative.
    for node in source.dag().iter() {
        if let (ExprData::Op(OpKind::Dwrt), [operand, _]) = (node.get(), &*node.kids()) {
            for child in operand.descendants() {
                if let Some(name) = shared.get(&source.id_of(child)) {
                    panic!("cannot split CPU output `{name}`: derivative reaches a shared mask");
                }
            }
        }
    }
    // Children have lower IDs. A mask depending on an earlier decision
    // must use that same unit too. Each name carries code only, so the
    // global store never owns a frame's table data.
    let mut result = ExprArena::new();
    let mut names = Vec::new();
    for (mask, name) in shared {
        assert!(
            source.free_index(mask).is_none(),
            "cannot split CPU output `{name}`: shared mask reads an enclosing fold index"
        );
        let root = result.splice_replacing(&source, mask, &names);
        let (body, root) = result.compact(root);
        let unit = Kernel::from_parts(body, root).by_ref();
        names.push((mask, result.splice_term(unit.term())));
    }
    let entries: Vec<_> = roots
        .outputs
        .iter()
        .map(|&(_, root)| result.splice_replacing(&source, root, &names))
        .collect();
    let mut kernels = Kernel::from_roots(result, &entries).into_iter();
    record.map(|_, field| {
        let code = kernels.next().expect("one linked root per distinct output");
        field.buffer_data().fold(code, |k, (id, data)| {
            k.with_buffer_data(id, Arc::clone(data))
        })
    })
}

impl<R: Record> LatticeKernel<Cpu> for RecordKernel<R> {
    type Program = RecordManifold<R>;
    type Table = RecordTable<R>;

    fn prepare(&self, grid: &Lattice) -> Self::Program {
        self.prepare_with(grid, |name, kernel| {
            Manifold::compile_output(kernel, grid.extent, name).scheduled(kernel)
        })
    }

    fn tabulate(&self, grid: &Lattice) -> Self::Table {
        if grid.is_empty() {
            return self.map(|_, field| grid.bake(field));
        }
        grid.collapse(&grid.compile(self))
    }
}

impl<R: Record> RecordKernel<R> {
    /// Compile a single row and record all of its possible worker spans.
    /// The application's argument and table identities remain local.
    ///
    /// # Panics
    /// Requires a nonempty single row and compilable output fields.
    #[must_use]
    pub fn export_line(&self, grid: &Lattice, archive: &mut Archive) -> RecordManifold<R> {
        let extent = grid.extent;
        assert_eq!(extent[1], 1, "expected a record line");
        self.prepare_with(grid, |_, kernel| {
            archive.compile_blocks(kernel, extent, Manifold::spans(extent))
        })
    }

    /// Bind one row recorded by [Self::export_line] to the current inputs.
    ///
    /// # Panics
    /// Rejects a different extent or a different output expression.
    #[must_use]
    pub fn link_line(&self, grid: &Lattice, loader: &mut Loader<'_>) -> RecordManifold<R> {
        let extent = grid.extent;
        assert_eq!(extent[1], 1, "expected a record line");
        self.prepare_with(grid, |_, kernel| {
            loader.blocks(kernel, extent, Manifold::spans(extent))
        })
    }

    fn prepare_with(
        &self,
        grid: &Lattice,
        prepare: impl FnMut(&'static str, &Kernel) -> Manifold,
    ) -> RecordManifold<R> {
        let extent = grid.extent;
        let programs = split(self).map(prepare);
        let mut seen = HashSet::new();
        let declared: Vec<_> = self
            .outputs
            .iter()
            .flat_map(|(_, k)| k.uniforms())
            .filter(|d| seen.insert(d.id))
            .copied()
            .collect();
        seen.clear();
        let live = programs
            .outputs
            .iter()
            .flat_map(|(_, p)| p.uniforms())
            .filter(|d| seen.insert(d.id))
            .copied()
            .collect();
        let link = Arc::new(Link::new(live, &declared));
        let planes = programs.map(|_, program| {
            let offsets = program
                .uniforms()
                .iter()
                .map(|u| {
                    link.offset(u.id)
                        .expect("record link must contain every live uniform")
                })
                .collect();
            Plane {
                program: program.clone(),
                offsets,
            }
        });
        let values = Arc::new(Bindings::new(&link.decls));
        RecordManifold {
            planes,
            block: UniformBlock { values, link },
            extent,
        }
    }
}

impl<R: Record> RecordManifold<R> {
    /// Extents shared by every plane.
    #[must_use]
    pub fn extent(&self) -> [u32; 2] {
        self.extent
    }

    /// Live uniforms, once per identity in block order.
    #[must_use]
    pub fn uniforms(&self) -> &[UniformDecl] {
        &self.block.link.decls
    }

    /// A writable snapshot for the entire record, including positional
    /// binding through the entry's generated `Args::write_into`.
    #[must_use]
    pub fn block(&self) -> UniformBlock {
        self.block.clone()
    }

    /// Rebind each plane through its own link from a single snapshot.
    ///
    /// # Panics
    /// Panics if the block belongs to another program, or has an argument
    /// with no value.
    #[must_use]
    pub fn with_uniforms(&self, block: &UniformBlock) -> Self {
        assert!(
            Arc::ptr_eq(&self.block.link, &block.link),
            "record block belongs to a different program"
        );
        let planes = self.planes.map(|_, plane| {
            let values = plane.program.uniforms.filled(&block.values, &plane.offsets);
            let values =
                values.unwrap_or_else(|open| panic!("RecordManifold::with_uniforms: {open}"));
            let local = UniformBlock {
                values: Arc::new(values),
                link: Arc::clone(&plane.program.codes.link),
            };
            Plane {
                program: plane.program.with_uniforms(&local),
                offsets: Arc::clone(&plane.offsets),
            }
        });
        Self {
            planes,
            block: block.clone(),
            extent: self.extent,
        }
    }

    /// Does any prepared output read this open table? A projection or
    /// a constant coordinate can erase a parameter at compile time.
    #[must_use]
    pub fn requires(&self, param: crate::DiscreteParam) -> bool {
        self.planes
            .outputs
            .iter()
            .any(|(_, plane)| plane.inputs().any(|decl| param.matches(decl)))
    }

    /// Bind one snapshot per distinct open table, in any order.
    ///
    /// # Panics
    /// Panics for missing, duplicate or unexpected inputs.
    #[must_use]
    pub fn with_inputs(&self, values: &[DiscreteArgument]) -> Self {
        let mut used = HashSet::new();
        let planes = self.planes.map(|name, plane| {
            let local: Vec<_> = plane
                .inputs()
                .map(|decl| {
                    let value = values
                        .iter()
                        .find(|v| v.param.matches(decl))
                        .unwrap_or_else(|| {
                            panic!("CPU output `{name}`: missing discrete argument or wrong domain")
                        });
                    used.insert(decl.id);
                    value.clone()
                })
                .collect();
            Plane {
                program: plane.program.with_inputs(&local),
                offsets: Arc::clone(&plane.offsets),
            }
        });
        assert_eq!(
            used.len(),
            values.len(),
            "duplicate or unexpected record inputs"
        );
        Self {
            planes,
            ..self.clone()
        }
    }
}

impl<R: Record> Collapse for RecordManifold<R> {
    type Table = RecordTable<R>;

    fn collapse_on(&self, grid: Lattice) -> Self::Table {
        assert_eq!(
            grid.extent, self.extent,
            "record compiled for a different extent"
        );
        for (name, plane) in self.planes.outputs.iter() {
            assert!(
                !matches!(plane.program.directory, Directory::Open),
                "CPU output `{name}`: missing discrete arguments"
            );
        }
        self.planes.map(|_, plane| grid.collapse(&plane.program))
    }
}
