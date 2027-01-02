//! A bounded stack of choices whose placement and material are frame data.
//! The topmost covering cell supplies both the paint and the reply.
use super::{Hit, Picker, Size, Surface, fields};
use crate::colors::Rgba;
use pixelflow_compiler::kernel;
use pixelflow_core::{DiscreteParam, Kernel, RecordKernel};
use std::sync::Arc;

const COLUMNS: u32 = 8;

fn words<const N: usize>() -> usize {
    assert!(
        (1..=usize::from(u16::MAX)).contains(&N),
        "invalid region capacity"
    );
    N * COLUMNS as usize
}

/// An ordered presentation of at most N choices. An empty slot passes
/// through. A visible cell with no action shields the surface beneath it.
pub struct Regions<A, const N: usize> {
    rows: Arc<Vec<f32>>,
    actions: Vec<Option<A>>,
}

impl<A, const N: usize> Default for Regions<A, N> {
    fn default() -> Self {
        Self {
            rows: Arc::new(vec![0.; words::<N>()]),
            actions: Vec::new(),
        }
    }
}

impl<A, const N: usize> Regions<A, N> {
    fn push(&mut self, action: Option<A>, row: [f32; 8]) {
        assert!(self.actions.len() < N, "region capacity {N} exceeded");
        assert!(row.iter().all(|n| n.is_finite()), "nonfinite region");
        let offset = self.actions.len() * COLUMNS as usize;
        Arc::make_mut(&mut self.rows)[offset..offset + row.len()].copy_from_slice(&row);
        self.actions.push(action);
    }

    /// Place a centered rectangle with an optional 45-degree corner cut.
    /// The boundary is exclusive. A positive margin expands the hit and paint mask.
    ///
    /// # Panics
    /// Rejects invalid geometry, nonfinite values and capacity overflow.
    pub fn rectangle(
        &mut self,
        action: Option<A>,
        [x, y, w, h]: [f32; 4],
        cut: f32,
        margin: f32,
        material: f32,
    ) {
        let size = Size::new(w, h);
        assert!(
            (0.0..=size.width().min(size.height()) * 0.5).contains(&cut),
            "invalid corner cut"
        );
        let active = if action.is_some() { 1. } else { 2. };
        self.push(action, [x, y, w, h, cut, margin, material, active]);
    }

    /// Place an open disc.
    ///
    /// # Panics
    /// Rejects invalid geometry, nonfinite values and capacity overflow.
    pub fn disc(&mut self, action: A, [x, y]: [f32; 2], radius: f32, material: f32) {
        assert!(radius > 0., "invalid region radius");
        self.push(
            Some(action),
            [x, y, 2. * radius, 2. * radius, -1., 0., material, 1.],
        );
    }

    /// Freeze this presentation in the declared order for a linked scene.
    #[must_use]
    pub fn samples(&self) -> Arc<Vec<f32>> {
        Arc::clone(&self.rows)
    }

    /// Pair this presentation with a picker linked from the same field.
    ///
    /// # Panics
    /// Rejects a foreign picker.
    pub fn bind(self, field: &RegionField<N>, picker: Picker) -> RegionPicker<A> {
        assert!(picker.requires(field.input), "picker has no region input");
        let Self { rows, actions } = self;
        RegionPicker {
            picker,
            input: field.input.snapshot(rows),
            actions,
        }
    }
}

/// One presentation's input projection and its inverse choice map.
pub struct RegionPicker<A> {
    picker: Picker,
    input: pixelflow_core::DiscreteArgument,
    actions: Vec<Option<A>>,
}

impl<A> RegionPicker<A> {
    /// Sample the linked batch. Passing and shielded points yield no action.
    ///
    /// # Panics
    /// Rejects the wrong batch size, nonfinite points or invalid choice identities.
    pub fn sample(&self, points: &[[f32; 2]]) -> Vec<Option<&A>> {
        self.picker
            .sample_with_inputs(points, std::slice::from_ref(&self.input))
            .into_iter()
            .map(|hit| match hit {
                Hit::Pass | Hit::Block => None,
                Hit::Button(id) => Some(
                    self.actions[usize::from(id.0.get() - 1)]
                        .as_ref()
                        .expect("inactive region hit"),
                ),
                Hit::Slider(..) => panic!("unexpected region slider"),
            })
            .collect()
    }
}

/// The winning material and its geometry. Coordinates are relative to its center.
pub struct Cell {
    /// Application-defined material.
    pub material: Kernel,
    /// Signed distance before applying the margin.
    pub distance: Kernel,
    /// Horizontal coordinate.
    pub x: Kernel,
    /// Full width.
    pub width: Kernel,
    /// Full height.
    pub height: Kernel,
    /// Vertical coordinate.
    pub y: Kernel,
}

// Open tables enter the equations through coordinate substitution.
fn boundary(w: &Kernel, h: &Kernel, cut: &Kernel) -> Kernel {
    let side = kernel!(|| X.abs() - Y * 0.5);
    let u = side.at([&Kernel::x(), w]);
    let v = side.at([&Kernel::y(), h]);
    let bevel = kernel!(|| (X + Y) * 0.70710677).at([&u.add(&v), cut]);
    let rect = u.max(&v).max(&bevel);
    let disc = kernel!(|| X.hypot(Y)).sub(&w.mul(&0.5.into()));
    cut.lt(&0.0.into()).select(disc, rect)
}

/// A fixed declaration shared by scene and pointer export.
pub struct RegionField<const N: usize> {
    input: DiscreteParam,
}

impl<const N: usize> Default for RegionField<N> {
    fn default() -> Self {
        words::<N>();
        Self {
            input: DiscreteParam::new([COLUMNS, N as u32]),
        }
    }
}

impl<const N: usize> RegionField<N> {
    /// Include this parameter in the scene's open tables.
    #[must_use]
    pub fn input(&self) -> DiscreteParam {
        self.input
    }

    /// Describe the stack once. The painter is applied only to the winning
    /// material. Its output must be premultiplied. Pointer-only exports can
    /// supply a transparent painter. These regions are pointer-only and
    /// contribute no placeholders to the keyboard focus order.
    pub fn surface(&self, paint: impl FnOnce(Cell) -> Rgba) -> Surface {
        let table = self.input.nearest();
        let read = |row: &Kernel, col: f32| table.at([Kernel::constant(col), row.clone()]);
        let distance = |row: &Kernel| {
            let [x, y, w, h, c] = [0., 1., 2., 3., 4.].map(|i| read(row, i));
            boundary(&w, &h, &c).at([Kernel::x().sub(&x), Kernel::y().sub(&y)])
        };
        let mut top = Kernel::constant(-1.);
        // Carry the winning distance with the row. Pulling the winning row
        // back through a local translation would select a different cell.
        let mut edge = Kernel::constant(0.);
        let mut surface = Surface::clear();
        for i in 0..N {
            let row = Kernel::constant(i as f32);
            let active = read(&row, 7.);
            let d = distance(&row);
            let inside = d.lt(&read(&row, 5.)).and(&active.gt(&0.0.into()));
            top = inside.select(row, top);
            edge = inside.select(d, edge);
            let cell = RecordKernel::select_record(
                &active.lt(&1.5.into()),
                &fields::choose((i + 1) as f32),
                &fields::block(),
            );
            surface.reply = RecordKernel::select_record(&inside, &cell, &surface.reply);
        }
        let row = top.max(&0.0.into());
        let ink = paint(Cell {
            material: read(&row, 6.),
            distance: edge,
            x: Kernel::x().sub(&read(&row, 0.)),
            width: read(&row, 2.),
            height: read(&row, 3.),
            y: Kernel::y().sub(&read(&row, 1.)),
        });
        surface.color = ink.select(&top.ge(&0.0.into()), &Rgba::clear());
        surface
    }
}
