//! One frame extraction, paged over the actual drawable. The page size
//! fixes the addressing ABI. Only the coordinate binding, cache identities
//! and edge schedule change when a different viewport is installed.
use super::*;
use pixelflow_core::{
    Kernel, Lattice,
    lattice::manifold::{PageGrid, SpanSource, archive::SpanPlan},
};

pub(super) const MAGIC: u32 = 0x50465306;

/// The authored reference extent and its mapping to an arbitrary drawable.
#[derive(Clone, Copy, Debug)]
pub enum Viewport {
    /// Same device coordinates at every size.
    Pixels([u32; 2]),
    /// Preserve the reference rectangle, centered with a uniform scale.
    /// The field is sampled beyond the rectangle if the aspect ratio changes.
    Fit([u32; 2]),
}

/// Schedule an existing CPU scene on a lattice. This path cannot compile.
/// Source-based compilation is a separate, explicit build operation.
pub trait LinkedScene {
    /// # Errors
    /// Rejects an absent schedule or unsupported extent.
    fn scene<const N: usize>(&self, library: &SceneLibrary<N>) -> Result<CpuScene<N>, String>;
}
impl LinkedScene for Lattice {
    fn scene<const N: usize>(&self, library: &SceneLibrary<N>) -> Result<CpuScene<N>, String> {
        library.schedule(self.extent)
    }
}

impl<const N: usize> CpuField<'_, N> {
    /// Compile the factored frame and its coordinate binding ahead
    /// of time. Link the returned record with [SceneLibrary::link].
    ///
    /// # Errors
    /// Reports an empty reference extent, missing defaults, constrained inputs,
    /// unsupported bounds or a scene the target cannot prepare. On error the
    /// archive remains available for another attempt.
    pub fn bake(&self, viewport: Viewport, archive: &mut Archive) -> Result<Vec<u8>, String> {
        self.output()
            .bake(viewport, archive, None)
            .map(|(layout, _)| layout)
    }

    /// Price the whole parametric plan with one policy.
    ///
    /// # Errors
    /// As for [Self::bake].
    pub fn bake_with_search(
        &self,
        viewport: Viewport,
        archive: &mut Archive,
        model: &SearchModel,
    ) -> Result<Vec<u8>, String> {
        self.output()
            .bake(viewport, archive, Some(model))
            .map(|(layout, _)| layout)
    }
}

impl<const N: usize> Output<N> {
    pub(super) fn bake(
        self,
        viewport: Viewport,
        archive: &mut Archive,
        explicit: Option<&SearchModel>,
    ) -> Result<(Vec<u8>, Projection), String> {
        check_inputs(&self.words, archive.inputs())?;
        let size = viewport.size();
        if size.contains(&0) {
            return Err("empty reference size".into());
        }
        let configured = match explicit {
            Some(_) => None,
            None => configured_frame_model(self.words.term()),
        };
        let model = explicit
            .or(configured.as_ref())
            .unwrap_or_else(|| pixelflow_core::lattice::materialize::platform_frame_model());
        let (field, camera) = viewport.project(self.words);
        let mut params = self.params.to_vec();
        params.extend(camera);
        let projection = Projection {
            words: field,
            params,
            view: viewport,
        };
        let params = &projection.params;
        let inputs = params
            .iter()
            .map(|p| {
                let decl = p.decl();
                if !matches!(decl.id.admits(), pixelflow_ir::arena::Admits::Finite) {
                    return Err(format!("unsupported constrained scene input {}", decl.id));
                }
                decl.default
                    .ok_or_else(|| format!("missing linked default for {}", decl.id))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let layout = archive.try_layout(|archive| {
            archive.word(MAGIC as usize);
            write_inputs(archive);
            archive.word(N);
            for n in size {
                archive.word(n as usize);
            }
            archive.word(usize::from(matches!(viewport, Viewport::Fit(_))));
            for default in inputs {
                archive.word(default.to_bits() as usize);
            }
            let request = crate::render::packed::FrameRequest {
                extent: size,
                params,
                sampling: self.sampling,
                domains: Domains::Paged(camera.map(|p| p.identity())),
                policy: Some(model),
            };
            let mut variants = 0;
            let selected =
                Schedule::compile(&projection.words, request, |residual, cache, choices| {
                    let tables = Tables::compile_with_search(residual, choices, params);
                    if std::env::var_os("PF_PATH_AUDIT").is_some() {
                        eprintln!(
                            "FRAME_PLAN {} {} {:?} {:?}",
                            variants,
                            choices.planes.len(),
                            tables.size(),
                            cache.samples()
                        );
                    }
                    archive.frame_spans(
                        SpanSource {
                            residual,
                            params,
                            cache,
                            tables: &tables,
                        },
                        model,
                        size,
                    )?;
                    variants += 1;
                    Ok(())
                })
                .map_err(|e| e.to_string())?;
            let guard = selected.guard().map(|g| g.parts());
            assert_eq!(variants, 1 + usize::from(guard.is_some()));
            let (slot, bits) = guard.map_or((0, 0), |(i, b)| (i + 1, b));
            archive.word(slot);
            archive.word(bits as usize);
            Ok::<_, String>(())
        })?;
        Ok((layout, projection))
    }
}

impl Viewport {
    pub(super) fn size(self) -> [u32; 2] {
        match self {
            Self::Pixels(size) | Self::Fit(size) => size,
        }
    }

    pub(super) fn project(self, kernel: Kernel) -> (Kernel, [Uniform; 3]) {
        let size = self.size();
        let defaults = self.coordinates(size, [0, 0]);
        let camera = defaults.map(Uniform::new);
        let [cx, cy, scale] = camera.map(Uniform::kernel);
        let axis = |v: Kernel, shift: Kernel, n: u32| {
            let shifted = v.add(&shift);
            match self {
                Viewport::Pixels(_) => shifted,
                Viewport::Fit(_) => shifted.mul(&scale).add(&Kernel::constant(n as f32 * 0.5)),
            }
        };
        let field = kernel.at(
            axis(Kernel::x(), cx, size[0]),
            axis(Kernel::y(), cy, size[1]),
        );
        (field, camera)
    }

    pub(super) fn coordinates(self, extent: [u32; 2], origin: [u32; 2]) -> [f32; 3] {
        let [x, y] = origin.map(|v| v as f32);
        match self {
            Self::Pixels(_) => [x, y, 1.],
            Self::Fit(size) => {
                let [w, h] = extent.map(|v| v as f32);
                let scale = (w / size[0] as f32).min(h / size[1] as f32).recip();
                [x - w * 0.5, y - h * 0.5, scale]
            }
        }
    }
}

pub(super) struct Resize<const N: usize> {
    inputs: Vec<DiscreteParam>,
    params: [Uniform; N],
    camera: [Uniform; 3],
    viewport: Viewport,
    general: SpanPlan,
    temporal: Option<(BindingGuard, SpanPlan)>,
    counts: Vec<usize>,
}

impl<const N: usize> Resize<N> {
    pub(super) fn load(
        mut reader: Loader<'_>,
        size: [u32; 2],
        guard: Option<BindingGuard>,
    ) -> Self {
        let inputs = read_inputs(&mut reader);
        let mut reader = reader.with_inputs(&inputs);
        assert_eq!(reader.word(), N, "frame input arity");
        assert!(!size.contains(&0));
        for n in size {
            assert_eq!(reader.word(), n as usize, "reference extent mismatch");
        }
        let viewport = match reader.word() {
            0 => Viewport::Pixels(size),
            1 => Viewport::Fit(size),
            _ => panic!("invalid viewport"),
        };
        let mut input = || Uniform::new(f32::from_bits(reader.word() as u32));
        let params = std::array::from_fn(|_| input());
        let camera = std::array::from_fn(|_| input());
        let mut slots = params.to_vec();
        slots.extend(camera);
        let general = reader.spans(&slots);
        let temporal = guard.map(|g| (g, reader.spans(&slots)));
        reader.finish();
        let mut counts: Vec<_> = general
            .count_slots()
            .chain(temporal.iter().flat_map(|(_, p)| p.count_slots()))
            .collect();
        counts.sort_unstable();
        counts.dedup();
        assert!(counts.iter().all(|&i| i < N), "viewport in trip count");
        Self {
            inputs,
            params,
            camera,
            viewport,
            general,
            temporal,
            counts,
        }
    }
    pub(super) fn bind(&self, counts: &[(usize, f32)]) -> Result<[f32; N], String> {
        if self.counts.len() != counts.len() {
            return Err("missing or extra schedule parameters".into());
        }
        let mut args = [0.; N];
        for &slot in &self.counts {
            args[slot] = counts
                .iter()
                .find(|(i, _)| *i == slot)
                .ok_or_else(|| format!("missing schedule slot {slot}"))?
                .1;
        }
        Ok(args)
    }
    pub(super) fn schedule(
        &mut self,
        extent: [u32; 2],
        args: [f32; N],
        pinned: Vec<(usize, u32)>,
    ) -> Result<CpuScene<N>, String> {
        let Self {
            params,
            camera,
            viewport,
            general,
            temporal,
            ..
        } = self;
        let size = viewport.size();
        let camera = *camera;
        let params = *params;
        let build = |plan: &mut SpanPlan| -> Result<Variant<Program>, String> {
            let mut pages = Vec::new();
            for (program, tables, coordinates) in plan.pages(
                PageGrid {
                    extent,
                    size,
                    camera,
                },
                &args,
                |origin| viewport.coordinates(extent, origin),
            )? {
                let mut block = program.block();
                for (u, v) in camera.into_iter().zip(coordinates) {
                    if program.uniforms().iter().any(|d| d.id == u.identity()) {
                        block.set(u, v).map_err(|e| e.to_string())?;
                    }
                }
                pages.push(Page {
                    code: program,
                    block,
                    tables,
                    coordinates: Some(coordinates),
                });
            }
            let reads = pages[0].code.uniforms();
            let slots = (0..N)
                .filter(|&i| reads.iter().any(|d| d.id == params[i].identity()))
                .collect();
            Ok(Variant {
                program: Program::new(extent, size, pages),
                slots,
            })
        };
        let general = build(general)?;
        let temporal = match temporal {
            Some((g, t)) => Some((*g, build(t)?)),
            None => None,
        };
        Ok(CpuScene {
            inputs: self.inputs.clone(),
            schedule: Schedule { general, temporal },
            params,
            pinned,
            surface: Default::default(),
        })
    }
}

#[test]
fn failed_adaptive_bakes_leave_the_archive_ready_for_retry() {
    use pixelflow_ir::arena::{Admits, Parameter};
    static OPEN: Parameter = Parameter {
        of: "scene",
        name: "open",
        admits: Admits::Finite,
    };
    static BOUNDED: Parameter = Parameter {
        of: "scene",
        name: "bounded",
        admits: Admits::Within([0., 1.]),
    };

    let mut archive = Archive::default();
    let view = Viewport::Fit([13, 7]);
    let model = SearchModel::default();
    let red = Uniform::new(0.5);
    let color = Rgba::new(red.kernel(), 0., 0., 1.);
    let field = |input| CpuField {
        color: &color,
        params: [input],
        sampling: None,
    };
    for (input, reason) in [
        (Uniform::open(&OPEN), "missing linked default"),
        (
            Uniform::open(&BOUNDED),
            "unsupported constrained scene input",
        ),
        (Uniform::new(0.), "unknown scene input"),
    ] {
        let error = field(input)
            .bake_with_search(view, &mut archive, &model)
            .unwrap_err();
        assert!(error.contains(reason), "{error}");
        assert!(
            archive.take_layout().is_empty(),
            "partial scene after {error}"
        );
    }
    let layout = field(red)
        .bake_with_search(view, &mut archive, &model)
        .unwrap();
    assert!(layout.starts_with(&MAGIC.to_le_bytes()));
    let (_, text) = archive.finish();
    assert!(!text.is_empty());
}
