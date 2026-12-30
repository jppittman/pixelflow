//! Ahead-of-time CPU scene families. The build supplies immutable captures,
//! either fixed plans or one factored field with a coordinate map. Scheduling
//! creates private frame state without invoking the source compiler.
use super::*;
use crate::render::packed::{Schedule, Variant};
use pixelflow_core::lattice::{
    manifold::archive::{Archive, CompiledKernel, Loader},
    materialize::BindingGuard,
};
use std::{collections::BTreeMap, sync::Mutex};
mod export;
mod resize;
pub(crate) mod surface;
use resize::Resize;
pub use resize::{LinkedScene, Viewport};

/// Which loop bounds are known to the build.
#[derive(Clone, Copy)]
pub enum Geometry {
    /// Compile the exact lattice, including its choice of materializations.
    Fixed([u32; 2]),
    /// Keep the viewport and fold counts open for scheduling.
    Adaptive(Viewport),
}

// One coordinate substitution and one argument order for every consumer
// of this image. Only instruction selection depends on the destination.
struct Projection {
    words: pixelflow_core::Kernel,
    params: Vec<Uniform>,
    view: Viewport,
}

const FORMAT: usize = 0x50465305;

// Only the slot order and shape survive the build. Each link mints fresh
// identities shared by all variants and regions of that schedule.
fn write_inputs(w: &mut Archive) {
    w.word(w.inputs().len());
    for i in 0..w.inputs().len() {
        for side in w.inputs()[i].extent() {
            w.word(side as usize);
        }
    }
}

fn read_inputs(r: &mut Loader<'_>) -> Vec<DiscreteParam> {
    (0..r.word())
        .map(|_| {
            let size =
                std::array::from_fn(|_| u32::try_from(r.word()).expect("invalid scene grid"));
            DiscreteParam::new(size)
        })
        .collect()
}

/// A closed set of linked CPU schedules for one scene and target.
pub struct SceneLibrary<const N: usize> {
    surface: surface::Image,
    entries: BTreeMap<[u32; 2], &'static [u8]>,
    resize: Option<Mutex<Resize<N>>>,
    tables: Vec<std::sync::Arc<[f32]>>,
    link: Box<dyn Fn(usize, usize) -> CompiledKernel + Send + Sync>,
}

impl<const N: usize> CpuScene<N> {
    /// Capture this scene for the build's CPU target. Store both sides
    /// of any specialization, including any closed shared row. Binding
    /// inputs and rendering a frame are deferred until the schedule runs.
    /// Inputs must have finite defaults. Constrained inputs are rejected.
    pub fn archive(&self, w: &mut Archive) -> Vec<u8> {
        assert!(
            self.schedule.programs().all(|(p, _)| p
                .raster
                .pages
                .iter()
                .all(|q| q.coordinates.is_none())),
            "re-archive the original field, not a bound schedule"
        );
        w.set_inputs(&self.inputs);
        w.word(FORMAT);
        write_inputs(w);
        w.word(N);
        for p in self.params {
            let d = p.decl();
            assert!(matches!(d.id.admits(), pixelflow_ir::arena::Admits::Finite));
            w.word(
                d.default
                    .expect("frame parameter must have a default")
                    .to_bits() as usize,
            );
        }
        if let Some(guard) = self.guard() {
            let (slot, bits) = guard.parts();
            w.word(slot + 1);
            w.word(bits as usize);
        } else {
            w.word(0)
        }
        for (code, tables, slots) in self.variants() {
            w.slots(slots);
            tables.store(code, &self.params, w);
        }
        w.take_layout()
    }
}

impl<const N: usize> SceneLibrary<N> {
    /// Link a family produced by the build for this exact target.
    ///
    /// # Safety
    /// Each manifest must be original, unmodified output of [`CpuField::bake`],
    /// [`CpuField::bake_with_search`] or [`CpuScene::archive`].
    /// Supply captures and executable code at exactly the indices emitted by this build
    /// and with its original table ABI. Never accept user-provided images.
    pub unsafe fn link(
        entries: impl IntoIterator<Item = ([u32; 2], &'static [u8])>,
        tables: &[u8],
        link: impl Fn(usize, usize) -> CompiledKernel + Send + Sync + 'static,
    ) -> Self {
        let tables = Loader::tables(tables);
        let mut map = BTreeMap::new();
        let mut resize = None;
        for (extent, data) in entries {
            if data.starts_with(&resize::MAGIC.to_le_bytes()) {
                assert!(resize.is_none() && map.is_empty(), "multiple scene roots");
                // SAFETY: this trusted record and the producer text were sealed together.
                let (record, tail) = data.split_at(data.len().checked_sub(8).expect("short scene"));
                let slot = u32::from_le_bytes(tail[..4].try_into().unwrap()) as usize;
                let guard = slot.checked_sub(1).map(|i| {
                    assert!(i < N, "invalid guard slot");
                    BindingGuard::from_parts(i, u32::from_le_bytes(tail[4..].try_into().unwrap()))
                });
                let reader = unsafe { Loader::new(&record[4..], &tables, &link) };
                resize = Some(Mutex::new(Resize::load(reader, extent, guard)));
                continue;
            }
            assert!(resize.is_none(), "mixed fixed and parametric scene records");
            assert!(
                !extent.contains(&0) && map.insert(extent, data).is_none(),
                "invalid or duplicated extent"
            );
        }
        assert!(resize.is_some() || !map.is_empty(), "empty scene library");
        Self {
            surface: Default::default(),
            entries: map,
            tables,
            resize,
            link: Box::new(link),
        }
    }

    /// Select prepared code for the actual extent. An adaptive archive
    /// retains its price deltas across calls, independently of live frames.
    ///
    /// # Errors
    /// Rejects unprepared sizes on fixed archives and missing loop counts.
    pub fn schedule(&self, extent: [u32; 2]) -> Result<CpuScene<N>, String> {
        self.schedule_with(extent, &[])
    }

    /// Supply only the loop bound slots. Each belongs to the installed
    /// schedule and must keep its value through every frame of that schedule.
    ///
    /// # Errors
    /// Returns an error for invalid counts, slots, or unsupported geometry.
    pub fn schedule_with(
        &self,
        extent: [u32; 2],
        counts: &[(usize, f32)],
    ) -> Result<CpuScene<N>, String> {
        if extent.contains(&0) {
            return Err("empty viewport".into());
        }
        let mut pinned = Vec::new();
        if let Some(state) = &self.resize {
            let mut state = state.lock().expect("poisoned resize state");
            let values = state.bind(counts)?;
            pinned.extend(counts.iter().map(|&(i, v)| (i, v.to_bits())));
            let mut scene = state.schedule(extent, values, pinned)?;
            scene.surface = self.surface.clone();
            return Ok(scene);
        } else if !counts.is_empty() {
            return Err("fixed scene has no schedule slots".into());
        }
        let &data = self
            .entries
            .get(&extent)
            .ok_or_else(|| format!("unprepared scene extent {extent:?}"))?;
        // SAFETY: link checked the contract for this immutable pair.
        let mut r = unsafe { Loader::new(data, &self.tables, &*self.link) };
        assert_eq!(r.word(), FORMAT, "incompatible scene version");
        let inputs = read_inputs(&mut r);
        let mut r = r.with_inputs(&inputs);
        assert_eq!(r.word(), N, "scene arity mismatch");
        let params = std::array::from_fn(|_| Uniform::new(f32::from_bits(r.word() as u32)));
        let guard = r.word().checked_sub(1).map(|i| {
            assert!(i < N);
            BindingGuard::from_parts(i, r.word() as u32)
        });
        let mut get = || {
            let slots = r.slots();
            assert!(slots.iter().all(|i| *i < N));
            // SAFETY: both variants are written in this order by archive.
            let (program, tables) = unsafe { Tables::load(&mut r, &params) };
            assert_eq!(program.extent(), extent);
            Variant {
                program: Program::fixed(program, tables),
                slots,
            }
        };
        let general: Variant<Program> = get();
        let temporal = guard.map(|g| (g, get()));
        r.finish();
        Ok(CpuScene {
            inputs,
            schedule: Schedule { general, temporal },
            params,
            pinned,
            surface: self.surface.clone(),
        })
    }
}

#[cfg(test)]
#[test]
fn packed_gradient_is_one_closed_capture_across_worker_bands() {
    use crate::unit::Unit;
    use pixelflow_compiler::kernel;
    use pixelflow_core::{Lattice, PlaneRegion};
    const SHAPE: [u32; 2] = [960, 540];
    let lattice = Lattice::new(SHAPE);
    let shade = Unit::smooth_coverage(kernel!(|| X * (1.0 / 2048.0) + Y * (1.0 / 1024.0)));
    let color = Rgba::new(shade, 0., 1., 1.);
    let scene = lattice.compile_scene(&color, []).unwrap();
    let costly = pixelflow_core::lattice::materialize::platform_frame_model()
        .reweighted([(("calls.materialize", "read"), 1_000_000)])
        .unwrap();
    let direct = CpuScene::compile_with_search(
        &lattice,
        CpuField {
            color: &color,
            params: [],
            sampling: None,
        },
        &costly,
    )
    .unwrap();
    assert!(
        direct
            .variants()
            .next()
            .unwrap()
            .0
            .resident_entries()
            .next()
            .is_some()
    );
    let mut archive = Archive::default();
    let layout = scene.archive(&mut archive);
    let (data, code) = archive.finish();
    let words = Loader::tables(&data);
    assert_eq!(words.iter().map(|a| a.len()).collect::<Vec<_>>(), [2038]);
    assert!(code.is_empty(), "closed rows do not need worker code");
    // SAFETY: the only entry is the original manifest for this CPU and
    // capture. An unexpected text reference fails immediately.
    let library = unsafe {
        SceneLibrary::<0>::link(
            [(SHAPE, Box::leak(layout.into_boxed_slice()) as &'static [u8])],
            &data,
            |_, _| panic!("worker entry requested for captured rows"),
        )
    };
    let linked = library.schedule(SHAPE).unwrap();
    for pitch in [960, 977] {
        let render = |scene: &CpuScene<0>| {
            let p = scene.variants().next().unwrap().0;
            let mut out = vec![0xdead_beef; pitch * 540];
            let rows = p.preferred_band_rows();
            for y in (0..540).step_by(rows).rev() {
                p.collapse_int_rows(
                    PlaneRegion::rows(960, y, rows.min(540 - y)),
                    &mut out[y * pitch..],
                    pitch,
                );
            }
            out
        };
        let reference = render(&direct);
        let cached = render(&scene);
        let replay = render(&linked);
        assert!(cached == replay);
        for (y, row) in cached.chunks_exact(pitch).enumerate() {
            assert!(row[960..].iter().all(|&v| v == 0xdead_beef));
            assert!(
                row[..960]
                    .iter()
                    .copied()
                    .eq(words[0][2 * y..2 * y + 960].iter().map(|x| x.to_bits()))
            );
        }
        assert!(cached.iter().zip(reference).all(|(a, b)| {
            a.to_le_bytes()
                .into_iter()
                .zip(b.to_le_bytes())
                .all(|(v, w)| v.abs_diff(w) <= 1)
        }));
    }
}

#[cfg(test)]
#[test]
fn moving_overlay_keeps_one_closed_gradient_in_the_frame() {
    use crate::unit::Unit;
    use pixelflow_compiler::kernel;
    use pixelflow_core::{Lattice, PlaneRegion};
    use pixelflow_ir::Kernel;
    let lattice = Lattice::new([960, 540]);
    let shade = Unit::smooth_coverage(kernel!(|| X * (1.0 / 2048.0) + Y * (1.0 / 1024.0)));
    let center = Uniform::new(112.);
    let distance = Kernel::x().sub(&center.kernel()).abs();
    let fade = Unit::ramp(8., 24., distance);
    let color = Rgba::new(shade.mul(&fade), fade.invert(), 1., 1.);
    // Admit both alternatives and vary just the read price: a clean 1D gather
    // address is cheaper than the cubic on NEON, so pin the direct reference
    // with a costly read price (as above) and the captured scene with a free one.
    let costly = pixelflow_core::lattice::materialize::platform_frame_model()
        .reweighted([(("calls.materialize", "read"), 1_000_000)])
        .unwrap();
    let direct = CpuScene::compile_with_search(
        &lattice,
        CpuField {
            color: &color,
            params: [center],
            sampling: None,
        },
        &costly,
    )
    .unwrap();
    let free = pixelflow_core::lattice::materialize::platform_frame_model()
        .reweighted([(("calls.materialize", "read"), 0)])
        .unwrap();
    let scene = CpuScene::compile_with_search(
        &lattice,
        CpuField {
            color: &color,
            params: [center],
            sampling: None,
        },
        &free,
    )
    .unwrap();
    let captures = |scene: &CpuScene<1>| {
        let mut archive = Archive::default();
        let _manifest = scene.archive(&mut archive);
        let (data, code) = archive.finish();
        assert!(
            !code.is_empty(),
            "moving overlay must execute at render time"
        );
        Loader::tables(&data)
    };
    let tables = captures(&scene);
    assert_eq!(tables.len(), 1);
    assert_eq!(tables[0].len(), 2038);
    for (k, &value) in tables[0].iter().enumerate() {
        let t = (k as f32 + 1.5) / 2048.;
        let expected = t * t * (3. - 2. * t);
        assert!(
            (value - expected).abs() <= 1. / 510.,
            "gradient[{k}] = {value}"
        );
    }
    assert!(captures(&direct).is_empty());
    let bind = |scene: &CpuScene<1>, pos| {
        let p = scene.variants().next().unwrap().0;
        let mut args = p.block();
        args.set(center, pos).unwrap();
        p.with_uniforms(&args)
    };
    let render = |bound: &pixelflow_core::Manifold| {
        let mut out = vec![0; 960 * 540];
        let rows = bound.preferred_band_rows();
        for y in (0..540).step_by(rows).rev() {
            bound.collapse_int_rows(
                PlaneRegion::rows(960, y, rows.min(540 - y)),
                &mut out[y * 960..],
                960,
            );
        }
        out
    };
    // Keep two live bindings, consume the newer one first, then replay it.
    let a = bind(&scene, 112.);
    let b = bind(&scene, 704.);
    let frames = [(&b, 704.), (&a, 112.)].map(|(bound, pos)| {
        let cached = render(bound);
        let reference = render(&bind(&direct, pos));
        assert!(cached.iter().zip(reference).all(|(a, b)| {
            a.to_le_bytes()
                .into_iter()
                .zip(b.to_le_bytes())
                .all(|(v, w)| v.abs_diff(w) <= 1)
        }));
        cached
    });
    assert_ne!(frames[0][112], frames[1][112]);
    assert_ne!(frames[0][704], frames[1][704]);
    assert_eq!(frames[0][450], frames[1][450]);
    assert!(frames[0] == render(&b));
}
