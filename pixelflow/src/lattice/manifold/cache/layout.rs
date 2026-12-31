//! Stable description of the work around a compiled entry. Machine code
//! alone cannot identify its input permutation, captured values or demand.
use super::*;
use crate::Uniform;
use crate::lattice::materialize::{domain::Gate, window::Window};
use alloc::boxed::Box;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ProgramLayout {
    extent: [u32; 2],
    band_rows: usize,
    strip: Option<(u32, Vec<u32>)>,
    shapes: Vec<[u32; 2]>,
    tile: Option<([usize; 2], Vec<usize>)>,
    uniforms: Vec<(Option<usize>, Option<u32>)>,
    buffers: Vec<([u32; 2], BindingLayout)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum BindingLayout {
    Capture(Vec<u32>),
    Index(usize),
    Argument,
    Plane(Box<PlaneLayout>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PlaneLayout {
    first_reader: usize,
    tile: [usize; 2],
    edges: Edges,
    source: ProgramLayout,
    gates: Vec<Gate>,
    window: Window,
}

mod archive;

impl Manifold {
    pub(crate) fn program_layout(
        &self,
        params: &[Uniform],
        indices: &[DiscreteParam],
    ) -> ProgramLayout {
        let codes = &self.codes;
        let planes = self.cache.as_ref().map_or(&[][..], |c| c.inputs.as_slice());
        let mut readers = planes.iter().enumerate();
        let captures = codes.source.captures();
        let mut used = alloc::vec![false; indices.len()];
        let buffers = codes
            .slots
            .iter()
            .map(|decl| {
                let binding = if let Some(values) = captures.get(&decl.id) {
                    BindingLayout::Capture(values.iter().map(|x| x.to_bits()).collect())
                } else if let Some(index) = indices.iter().position(|p| p.matches(decl)) {
                    assert!(
                        !core::mem::replace(&mut used[index], true),
                        "duplicate table reader"
                    );
                    BindingLayout::Index(index)
                } else if self.open_inputs().any(|input| input == decl) {
                    BindingLayout::Argument
                } else {
                    // with_cached_planes installs the remaining inputs in ABI order.
                    let (at, input) = readers.next().expect("unidentified frame buffer");
                    let plane = &input.plane;
                    let first_reader = planes[..at]
                        .iter()
                        .position(|p| Arc::ptr_eq(&p.plane, plane))
                        .unwrap_or(at);
                    BindingLayout::Plane(Box::new(PlaneLayout {
                        first_reader,
                        tile: plane.tiles.tile(),
                        edges: plane.edges,
                        source: plane.source.program_layout(params, &[]),
                        gates: input.reader.gates.clone(),
                        window: input.reader.window.clone(),
                    }))
                };
                ([decl.width, decl.height], binding)
            })
            .collect();
        assert!(readers.next().is_none(), "unused cache reader");
        assert!(used.into_iter().all(|v| v), "unused index table");
        let uniforms = self
            .uniforms()
            .iter()
            .map(|decl| {
                let slot = params.iter().position(|u| u.identity() == decl.id);
                (slot, decl.default.map(f32::to_bits))
            })
            .collect();
        ProgramLayout {
            extent: self.extent,
            band_rows: codes.band_rows,
            strip: codes.strip.as_ref().map(|strip| {
                (
                    strip.step,
                    strip.words.iter().map(|word| word.to_bits()).collect(),
                )
            }),
            shapes: codes.resident.iter().map(|(s, _)| s.extent()).collect(),
            tile: codes.tile.as_ref().map(|t| (t.extent, t.axes.clone())),
            uniforms,
            buffers,
        }
    }
}
