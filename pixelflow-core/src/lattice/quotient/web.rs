//! Link the same product of lattices to a device in a different process.
//! Only integer slots, declared extents and data cross the boundary.
use super::{ProductBackend, ProductCost, Rates, Stages, Use};
use crate::{DiscreteParam, Kernel, Lattice};
use alloc::{boxed::Box, format, sync::Arc, vec::Vec};
use pixelflow_codegen::web::Compute;
use pixelflow_ir::arena::BufferDecl;

type Error = Box<dyn core::error::Error>;
type Binding = (BufferDecl, usize);

/// Cross-compile real-valued integer lattices for WebGPU.
#[derive(Clone, Copy, Debug)]
pub struct WebGpu;

impl ProductBackend for WebGpu {
    type Program = Compute;
    type Error = Error;
    const RATES: Rates = Rates {
        setup: 0,
        expansion: 0,
        launch: 5_000_000,
        occupancy: 32_768,
        digit: 1,
        index: 10,
        group: 1,
    };
    fn stage(&self, k: &Kernel, extent: [u32; 2]) -> Result<Compute, Error> {
        Compute::compile(k, extent)
    }
}

/// Canonical shader bindings refer to caller inputs first, captured data
/// second and then each earlier output in order of production.
pub struct Dispatch {
    /// One field, including its dispatch grid.
    pub field: Compute,
    /// Slot for each buffer consumed by the field, in shader binding order.
    pub inputs: Vec<usize>,
}

/// An executable graph with an ordered input ABI. The last output is the
/// result. All other outputs stay in device storage across dispatches.
pub struct Graph {
    /// Parameter extents in caller order.
    pub parameters: Vec<[u32; 2]>,
    /// Immutable tables, uploaded once.
    pub tables: Vec<Arc<[f32]>>,
    /// Fields in dependency order.
    pub dispatches: Vec<Dispatch>,
    /// Chosen factors, empty for a direct traversal.
    pub radices: Vec<u32>,
}

impl Dispatch {
    fn bind(field: Compute, slots: &[Binding]) -> Result<Self, Error> {
        let inputs = field
            .inputs
            .iter()
            .map(|decl| {
                slots
                    .iter()
                    .find_map(|&(d, slot)| (d == *decl).then_some(slot))
                    .ok_or_else(|| format!("unbound GPU table {:?}", decl.id).into())
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self { field, inputs })
    }
}

impl Lattice<WebGpu> {
    /// Compile the complete demand for repeated execution at the supplied
    /// parameter shapes. Input values bind only when the driver pulls.
    pub fn compute(&self, kernel: &Kernel, parameters: &[DiscreteParam]) -> Result<Graph, Error> {
        // Compilation is paid by the export, so this comparison includes
        // direct execution and prices only the cost of each later pull.
        let selected = self.product(kernel, |f| f.at_rates(Use::Once, WebGpu::RATES))?;
        self.link(kernel, parameters, selected)
    }

    /// Cross-compile the same field using a supplied device price model.
    pub fn price_compute(
        &self,
        kernel: &Kernel,
        parameters: &[DiscreteParam],
        prices: &impl ProductCost,
    ) -> Result<Graph, Error> {
        self.link(kernel, parameters, self.price_product(kernel, prices)?)
    }

    fn link(
        &self,
        kernel: &Kernel,
        parameters: &[DiscreteParam],
        selected: Option<Stages<Compute>>,
    ) -> Result<Graph, Error> {
        let signature = &kernel.link_signature().expanded;
        let mut graph = Graph {
            parameters: Vec::new(),
            tables: Vec::new(),
            dispatches: Vec::new(),
            radices: Vec::new(),
        };
        let mut arguments = Vec::new();
        for p in parameters {
            let decl = p.declaration();
            if !signature.buffers.contains(&decl)
                || arguments.iter().any(|&(d, _)| d == decl)
                || kernel.buffer_data().any(|(id, _)| id == decl.id)
            {
                return Err("unknown, repeated or already captured GPU parameter".into());
            }
            arguments.push((decl, arguments.len()));
            graph.parameters.push([decl.width, decl.height]);
        }
        for &decl in &signature.buffers {
            if arguments.iter().any(|&(d, _)| d == decl) {
                continue;
            }
            let (_, data) = kernel
                .buffer_data()
                .find(|(id, _)| *id == decl.id)
                .ok_or_else(|| format!("missing GPU input {:?}", decl.id))?;
            if decl.width.checked_mul(decl.height) != Some(u32::try_from(data.len())?) {
                return Err("wrong GPU table length".into());
            }
            arguments.push((decl, arguments.len()));
            graph.tables.push(Arc::clone(data));
        }
        let Some(stages) = selected else {
            let direct = self.backend.stage(kernel, self.extent)?;
            graph.dispatches.push(Dispatch::bind(direct, &arguments)?);
            return Ok(graph);
        };
        graph.radices = stages.digits;
        stages
            .layout
            .pull(stages.programs.into_iter(), |field, stage, slots| {
                let inputs = stage.bindings(slots, &arguments, |&p| p);
                let slot = arguments.len() + graph.dispatches.len();
                graph.dispatches.push(Dispatch::bind(field, &inputs)?);
                Ok::<_, Error>((stage.output.declaration(), slot))
            })?;
        Ok(graph)
    }
}
