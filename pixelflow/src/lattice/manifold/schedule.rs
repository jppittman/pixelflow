//! A compiled field is valid at arbitrary origins. A finite table is valid
//! only on its proven domain. Carry that distinction through collapse.
use super::std::{self, sync::OnceLock};
use super::{Arc, Directory, Kernel, Manifold, PlaneRegion};
use crate::lattice::materialize::{Domains, Frame, Plan, Tables, platform_frame_model};
use crate::{DiscreteManifold, IndexRange, Lattice, Uniform};
use alloc::vec::Vec;

// Repeated compilation of the same immutable, buffer-free field can
// reuse its plan. Keep a single entry per compiling thread, never a
// bound snapshot. Pointer equality is safe because the entry retains
// its source kernel. A new binding always gets fresh OnceLocks.
struct Recent {
    field: Kernel,
    slots: Vec<crate::ir::arena::UniformDecl>,
    extent: [u32; 2],
    plan: Option<Arc<Indexed>>,
}

std::thread_local! {
    static RECENT: core::cell::RefCell<Option<Recent>> = const { core::cell::RefCell::new(None) };
}

pub(super) enum Schedule {
    Product(Arc<crate::lattice::quotient::Quotient>),
    Indexed {
        plan: Arc<Indexed>,
        indices: OnceLock<Manifold>,
        pixels: OnceLock<Manifold>,
    },
}

pub(super) struct Indexed {
    tables: Tables,
    pixel_tables: Option<Tables>,
    residual: Manifold,
    args: Vec<Uniform>,
}

impl Indexed {
    fn new(tables: Tables, residual: Manifold, params: &[Uniform]) -> Self {
        // The direct image defines the public argument block. A stored
        // alternative may discard a slot but cannot require a new one.
        let args: Vec<_> = params
            .iter()
            .copied()
            .filter(|u| residual.uniforms().contains(&u.decl()))
            .collect();
        assert_eq!(
            args.len(),
            residual.uniforms().len(),
            "unbound index residual input"
        );
        Self {
            tables,
            pixel_tables: None,
            residual,
            args,
        }
    }
}

impl Schedule {
    fn indexed(plan: Arc<Indexed>) -> Self {
        Self::Indexed {
            plan,
            indices: OnceLock::new(),
            pixels: OnceLock::new(),
        }
    }

    pub(super) fn rebound(&self) -> Arc<Self> {
        Arc::new(match self {
            Self::Product(p) => Self::Product(Arc::clone(p)),
            Self::Indexed { plan, .. } => Self::indexed(Arc::clone(plan)),
        })
    }
}

impl Manifold {
    pub(super) fn scheduled(self, kernel: &Kernel) -> Self {
        let [w, h] = self.extent;
        if self.codes.parameters != 0 {
            return self;
        }
        let selected = if h == 1 && self.uniforms().is_empty() {
            let Ok(product) = Lattice::new(self.extent).once(kernel);
            product.map(|p| Schedule::Product(Arc::new(p)))
        } else if w > 1 && h > 1 && kernel.link_signature().has_reductions {
            self.prepared_indices(kernel).map(Schedule::indexed)
        } else {
            None
        };
        self.with_schedule(selected)
    }

    fn with_schedule(mut self, selected: Option<Schedule>) -> Self {
        if let Some(plan) = selected {
            let Directory::Shared(tables) = self.directory else {
                unreachable!("a freshly compiled closed program owns its tables");
            };
            self.directory = Directory::Scheduled {
                tables,
                plan: Arc::new(plan),
            };
        }
        self
    }

    fn schedule(&self) -> Option<&Schedule> {
        match &self.directory {
            Directory::Scheduled { plan, .. } => Some(plan),
            _ => None,
        }
    }

    fn prepared_indices(&self, kernel: &Kernel) -> Option<Arc<Indexed>> {
        // A caller that explicitly names resident shapes owns that exact set.
        // Do not let a previous full-grid plan remove its edge programs.
        if !self.codes.resident.is_empty() || !kernel.link_signature().expanded.buffers.is_empty() {
            return self.index_plan(kernel).map(Arc::new);
        }
        let extent = self.extent;
        if let Some(hit) = RECENT.with_borrow(|entry| {
            let entry = entry.as_ref()?;
            (entry.extent == extent
                && entry.slots == self.uniforms()
                && core::ptr::eq(entry.field.link_signature(), kernel.link_signature()))
            .then(|| entry.plan.clone())
        }) {
            return hit;
        }
        let plan = self.index_plan(kernel).map(Arc::new);
        RECENT.set(Some(Recent {
            field: kernel.clone(),
            slots: self.uniforms().to_vec(),
            extent,
            plan: plan.clone(),
        }));
        plan
    }

    fn index_plan(&self, kernel: &Kernel) -> Option<Indexed> {
        let params: Vec<_> = kernel.linked_uniforms().collect();
        assert!(
            params
                .iter()
                .map(|u| u.decl())
                .eq(self.uniforms().iter().copied()),
            "Manifold: index planner and program disagree on input slots"
        );
        let model = platform_frame_model().focused("frame", kernel.term());
        let ((field, decisions), _) = Plan::frame(
            kernel,
            Frame {
                extent: self.extent,
                varying: &params,
                sampling: None,
                frames: core::num::NonZeroU32::MIN,
                model: &model,
                domains: Domains::LatticeIndices,
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "Manifold: index placement at {:?} failed: {error:?}",
                self.extent
            )
        });
        let tables = Tables::compile_with_search(&field, &decisions, &params);
        if tables.size().0 == 0 {
            return None;
        }
        let residual = if self.codes.resident.is_empty() {
            Self::compile_output(&field, self.extent, "index residual")
        } else {
            // Compile the selected residual, without recursively planning another one.
            let shapes = self.codes.resident.iter().map(|(shape, _)| shape.extent());
            Self::regions_with(
                &field,
                self.extent,
                shapes,
                crate::codegen::jit_cache::compile,
            )
        };
        Some(Indexed::new(tables, residual, &params))
    }

    pub(crate) fn product_on(&self, range: IndexRange) -> Option<DiscreteManifold> {
        let Schedule::Product(plan) = self.schedule()? else {
            return None;
        };
        (range.x0() == 0
            && range.y0() == 0
            && [range.width(), range.rows()] == self.extent.map(|e| e as usize))
        .then(|| plan.collapse(&[]))
    }

    /// Fill the tables a pixel band reads, which the first one drawn would
    /// otherwise do while the rest waited for it.
    pub(crate) fn tabulate_pixels(&self) {
        self.projected_on(PlaneRegion::pixels(0, 0, 1, 1));
    }

    pub(super) fn projected_on(&self, region: PlaneRegion) -> Option<&Manifold> {
        let Schedule::Indexed {
            plan,
            indices,
            pixels,
        } = self.schedule()?
        else {
            return None;
        };
        let (offset, snapshot, producer): (_, _, fn(usize, usize) -> PlaneRegion) =
            match region.pixel_origin {
                Some(xy) => (xy, pixels, PlaneRegion::ordinal_pixels),
                None => {
                    let [x, y] = region.origin;
                    if x < 0. || y < 0. || x.fract() != 0. || y.fract() != 0. {
                        return None;
                    }
                    ([x as usize, y as usize], indices, PlaneRegion::ordinal)
                }
            };
        if offset[0].checked_add(region.width)? > self.extent[0] as usize
            || offset[1].checked_add(region.rows)? > self.extent[1] as usize
        {
            return None;
        }
        Some(snapshot.get_or_init(|| {
            let values = self
                .uniforms
                .values()
                .unwrap_or_else(|open| panic!("Manifold: {open}"));
            let tables = match (&plan.pixel_tables, region.pixel_origin) {
                (Some(pixels), Some(_)) => pixels,
                _ => &plan.tables,
            };
            let inputs = tables.clone().bind_at(values, producer);
            let mut block = plan.residual.block();
            for &u in &plan.args {
                let slot = self
                    .codes
                    .link
                    .offset(u.identity())
                    .expect("linked argument");
                block.set(u, values[slot]).expect("residual argument");
            }
            plan.residual.with_inputs(&inputs).with_uniforms(&block)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_lifts_even_a_cheap_factor_and_bake_uses_the_same_schedule() {
        let field = Kernel::sum_over(8, |i| Kernel::x().add(i).mul(&Kernel::y().sub(i)));
        let grid = Lattice::new([32, 4]);
        let code = grid.compile(&field);
        let Some(Schedule::Indexed { indices, .. }) = code.schedule() else {
            panic!("a cheap fold was left inline");
        };
        let actual = grid.collapse(&code);
        assert!(indices.get().is_some());
        assert_eq!(actual.buffer(), grid.bake(&field).buffer());
        for (p, &got) in actual.buffer().iter().enumerate() {
            let x = (p % 32) as f32;
            let y = (p / 32) as f32;
            let want = (0..8).map(|i| (x + i as f32) * (y - i as f32)).sum::<f32>();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn integer_collapse_reuses_the_selected_tables_per_binding() {
        let arg = Uniform::new(0.25);
        let field = Kernel::sum_over(8, |i| {
            let u = Kernel::x().add(i).add(&arg.kernel()).sin().sin().sin();
            let v = Kernel::y().sub(i).sin().sin().sin();
            u.mul(&v)
        });
        let grid = Lattice::new([64, 32]);
        let code = grid.compile(&field);
        let Some(Schedule::Indexed {
            plan,
            indices: snapshot,
            pixels,
        }) = code.schedule()
        else {
            panic!("missing integer lattice plan");
        };
        assert_eq!(plan.tables.size(), (2, 8 * (64 + 32)));
        assert!(snapshot.get().is_none());
        let out = grid.collapse(&code);
        assert!(snapshot.get().is_some());
        assert!(pixels.get().is_none());
        let mut row = [0.; 64];
        code.collapse_rows(PlaneRegion::rows(64, 7, 1), &mut row, 64);
        assert!(pixels.get().is_some());
        for (x, got) in row.into_iter().enumerate() {
            let want = code.eval_at(x as f32 + 0.5, 7.5);
            assert!((got - want).abs() < 0.001, "{got} vs {want}");
        }
        assert_eq!(out.buffer(), grid.bake(&field).buffer());
        let direct = Manifold::compile_output(&field, [64, 32], "reference");
        for value in [0.25, 1.5] {
            let bind = |p: &Manifold| {
                let mut block = p.block();
                block.set(arg, value).unwrap();
                p.with_uniforms(&block)
            };
            let actual = bind(&code);
            let expected = bind(&direct);
            let test = grid.collapse(&actual);
            let reference = grid.collapse(&expected);
            for (got, want) in test.buffer().iter().zip(reference.buffer()) {
                assert!((got - want).abs() < 0.001, "{got} vs {want}");
            }
            for (x, y) in [(0.5, 2.5), (70., 9.), (-1., 0.)] {
                assert_eq!(actual.eval_at(x, y), expected.eval_at(x, y));
            }
        }
        assert_eq!(out.buffer(), grid.collapse(&code).buffer());
    }

    #[test]
    fn a_named_derivative_of_a_fold_agrees_with_the_unnamed_one() {
        let fold = Kernel::sum_over(8, |i| {
            Kernel::x().add(i).sin().mul(&Kernel::y().sub(i).sin())
        });
        let grid = Lattice::new([64, 32]);
        let plain = fold.dx();
        let named = plain.by_ref();
        for (field, reference) in [
            (named.clone(), plain.clone()),
            (named.add(&Kernel::x()), plain.add(&Kernel::x())),
        ] {
            let want = grid.collapse(&Manifold::compile_output(&reference, [64, 32], "reference"));
            for got in [grid.collapse(&grid.compile(&field)), grid.bake(&field)] {
                for (got, want) in got.buffer().iter().zip(want.buffer()) {
                    assert!((got - want).abs() < 0.001, "{got} vs {want}");
                }
            }
        }
    }
}
