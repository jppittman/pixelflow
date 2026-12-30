//! A compiled field is valid at arbitrary origins. A finite table is valid
//! only on its proven domain. Carry that distinction through collapse.
use super::archive::{Archive, Loader};
use super::std::{self, sync::OnceLock};
use super::{Arc, Directory, Kernel, Manifold, PlaneRegion, ProgramLayout};
use crate::lattice::materialize::{Domains, Frame, Plan, Tables, platform_frame_model};
use crate::{DiscreteManifold, IndexRange, Lattice, Uniform};
use alloc::vec::Vec;

// Repeated compilation of the same immutable, buffer-free field can
// reuse its plan. Keep a single entry per compiling thread, never a
// bound snapshot. Pointer equality is safe because the entry retains
// its source kernel. A new binding always gets fresh OnceLocks.
struct Recent {
    field: Kernel,
    slots: Vec<pixelflow_ir::arena::UniformDecl>,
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

    // Each linked family owns its snapshots. Producer keys contain only
    // scalar arguments, so pixel centers and ordinals need distinct owners.
    fn share_outputs(mut self) -> Self {
        let mut pixels = self.tables.clone();
        self.tables.share_outputs();
        pixels.share_outputs();
        self.pixel_tables = Some(pixels);
        self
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

    // Keep direct rows for arbitrary origins. The index plan uses the
    // expanded direct slot order rather than the sample family's argument order.
    pub(super) fn store_sample(&self, params: &[Uniform], w: &mut Archive) {
        let indexed = match self.schedule() {
            Some(Schedule::Indexed { plan, .. }) => Some(plan),
            _ => None,
        };
        w.word(indexed.is_some().into());
        self.program_layout(params, &[]).store(self, w);
        if let Some(plan) = indexed {
            let slots: Vec<_> = self.codes.source.kernel().linked_uniforms().collect();
            plan.tables.store(&plan.residual, &slots, w);
        }
    }

    pub(super) fn load_sample(r: &mut Loader<'_>, params: &[Uniform]) -> Self {
        match r.word() {
            0 => return ProgramLayout::load(r, params, &[]),
            1 => (),
            tag => panic!("invalid sample schedule {tag}"),
        }
        let mut slots = Vec::new();
        let direct = r.load_program(params, &[], |u| slots.push(u));
        // SAFETY: store_sample follows the tagged direct layout with exactly
        // one Tables record using the direct layout's expanded slots.
        let (residual, tables) = unsafe { Tables::load(r, &slots) };
        assert_eq!(direct.extent, residual.extent, "sample residual extent");
        let plan = Indexed::new(tables, residual, &slots).share_outputs();
        direct.with_schedule(Some(Schedule::indexed(Arc::new(plan))))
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
                pixelflow_codegen::jit_cache::compile,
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
    fn linked_samples_refresh_only_the_changed_fold_factor() {
        use crate::lattice::{
            backend::sample_centers,
            manifold::{SearchModel, archive::Samples, jit_cache},
        };
        use crate::raster;
        use alloc::vec;

        let shape = [64, 32];
        let grid = Lattice::new(shape);
        let phase = Uniform::new(0.);
        let bias = Uniform::new(1.);
        let fixed = Uniform::new(1.);
        let wave = |v: Kernel| v.sin().sin().sin();
        let field = Kernel::sum_over(8, |i| {
            let x = Kernel::x().add(&phase.kernel()).sub(i);
            let y = Kernel::y().sub(&fixed.kernel()).sub(i);
            wave(x).mul(&wave(y))
        })
        .add(&bias.kernel());

        // Recover the chosen row kernels from the ordinary compiler. Re-emit
        // only for the test linker and verify each entry against the archive.
        let native = Manifold::compile_regions(
            &sample_centers(&field),
            shape,
            raster::sample_regions(shape),
        );
        let Some(Schedule::Indexed { plan, .. }) = native.schedule() else {
            panic!("missing sample schedule");
        };
        assert_eq!(plan.tables.size(), (2, 8 * (64 + 32)));
        let mut archive = Archive::default();
        archive.samples(
            &grid,
            Samples {
                fields: [field],
                params: vec![bias, Uniform::new(0.), phase],
                inputs: vec![],
                assets: vec![],
            },
        );
        let data = archive.take_layout();
        let (bytes, text) = archive.finish();
        assert!(Loader::tables(&bytes).is_empty());
        let entry = |i: usize, n: usize| {
            let mut model = SearchModel::default();
            model.calls.reuse.bytes = 1;
            let entries = [&native, &plan.residual]
                .into_iter()
                .map(|p| (p, false))
                .chain(plan.tables.producer_programs().map(|p| (p, true)));
            for (program, extracted) in entries {
                for (shape, code) in &program.codes.resident {
                    if code.as_bytes() != text[i] || n != program.codes.slots.len() {
                        continue;
                    }
                    let source = program.codes.source.kernel();
                    let row = {
                        let images = jit_cache::FrameImages::new(Some(&model));
                        if extracted {
                            images.extracted(source, *shape)
                        } else {
                            images.rows(source, *shape)
                        }
                    }
                    .unwrap()
                    .kernel;
                    assert_eq!(row.as_bytes(), text[i]);
                    return Arc::try_unwrap(row)
                        .unwrap_or_else(|_| panic!("test entry still shared"));
                }
            }
            panic!("missing sample entry {i}");
        };
        let offset = Uniform::new(0.);
        let shift = Uniform::new(1.);
        // SAFETY: the resolver checks the row bytes and the table ABI.
        let [pass] = unsafe { Loader::new(&data, &[], &entry) }
            .samples(&[shift, Uniform::new(0.), offset], &|_| {
                panic!("unexpected asset")
            });
        let bind = |p: &Manifold, x, b, value| {
            let mut block = p.block();
            block.set(x, value).unwrap();
            block.set(b, 3.).unwrap();
            p.with_uniforms(&block)
        };
        let first = bind(&pass, offset, shift, 0.25);
        let next = bind(&pass, offset, shift, 1.5);
        let ordinal = PlaneRegion::ordinal(64, 32);
        let pixels = PlaneRegion::rows(64, 0, 32);
        let owners = |p: &Manifold, region| {
            let residual = p.projected_on(region).expect("lost sample projection");
            let Directory::Inline { owners, .. } = &residual.directory else {
                panic!("expected two projected tables");
            };
            let owner = |n| {
                owners
                    .iter()
                    .flatten()
                    .find(|v| v.len() == n)
                    .unwrap()
                    .clone()
            };
            (owner(8 * 64), owner(8 * 32))
        };
        let (x, y) = owners(&first, ordinal);
        let (px, py) = owners(&first, pixels);
        assert!(!Arc::ptr_eq(&x, &px) && !Arc::ptr_eq(&y, &py));
        let (x2, y2) = owners(&next, ordinal);
        let (px2, py2) = owners(&next, pixels);
        assert!(!Arc::ptr_eq(&x, &x2) && Arc::ptr_eq(&y, &y2));
        assert!(!Arc::ptr_eq(&px, &px2) && Arc::ptr_eq(&py, &py2));
        for (bound, value) in [(&next, 1.5), (&first, 0.25)] {
            let reference = bind(&native, phase, bias, value);
            assert_eq!(
                grid.collapse(bound).buffer(),
                grid.collapse(&reference).buffer()
            );
            let mut out = vec![0.; 64 * 32];
            bound.collapse_rows(pixels, &mut out, 64);
            for (at, got) in out.into_iter().enumerate() {
                let x = (at % 64) as f32 + 1. + value;
                let y = (at / 64) as f32;
                let wave = |v: f32| v.sin().sin().sin();
                let expected = (0..8)
                    .map(|i| wave(x - i as f32) * wave(y - i as f32))
                    .sum::<f32>()
                    + 3.;
                assert!((got - expected).abs() < 0.001, "{got} vs {expected}");
            }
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
