//! Reconnect the index producers to the very same slots the residual reads.
use super::*;
use crate::lattice::manifold::archive::{Archive, Loader};

// Reserve a count outside the producer range. A scene without windows keeps
// the original stream, with no per-producer tags or additional entries.
const WITH_WINDOWS: usize = u32::MAX as usize;

impl resident::Window {
    fn store(&self, writer: &mut Archive, params: &[Uniform]) {
        writer.word(self.group);
        writer.slots(&self.slots);
        for origin in &self.origins {
            origin
                .code
                .program_layout(params, &[])
                .store(&origin.code, writer);
        }
    }

    fn load(reader: &mut Loader<'_>, params: &[Uniform]) -> Self {
        let group = reader.word();
        let slots = reader.slots();
        assert!(
            slots.iter().all(|&slot| slot < params.len()),
            "invalid cell capture slot"
        );
        let origins = core::array::from_fn(|_| {
            let code = ProgramLayout::load(reader, params, &[]);
            resident::Origin::new(code, params)
        });
        // The linked record supplies executable entries, never previous samples.
        Self {
            group,
            slots,
            origins,
            last: None,
        }
    }
}

impl Tables {
    /// Store the selected index programs and their residual together.
    pub fn store(&self, program: &Manifold, params: &[Uniform], writer: &mut Archive) {
        let layout = self.layout(program, params);
        assert!(self.0.len() < WITH_WINDOWS, "too many index producers");
        let extended = self
            .0
            .iter()
            .any(|p| p.resident.is_some() || p.update.is_some());
        if extended {
            writer.word(WITH_WINDOWS);
        }
        writer.word(self.0.len());
        assert_eq!(
            layout.producers.len(),
            self.0.len(),
            "index producer count changed during archive"
        );
        for (slot, ((entry, gates), producer)) in layout.producers.iter().zip(&self.0).enumerate() {
            if *TRACE {
                std::eprintln!("TABLE_ARCHIVE {slot} {:?}", producer.input.declaration().id);
            }
            entry.store(&producer.code, writer);
            writer.gates(gates);
            writer.slots(
                &producer
                    .args
                    .iter()
                    .map(|&(slot, _)| slot)
                    .collect::<Vec<_>>(),
            );
            if extended {
                match (&producer.resident, &producer.update) {
                    (None, None) => writer.word(0),
                    (Some(window), None) => {
                        writer.word(1);
                        window.store(writer, params);
                    }
                    (None, Some(u)) => {
                        writer.word(2);
                        for &(x, end) in u.spans.rows() {
                            writer.bits(x);
                            writer.bits(end);
                        }
                    }
                    _ => panic!("conflicting cell protocols"),
                }
            }
        }
        layout.residual.store(program, writer);
    }

    /// Load the sealed layout at its original build-time extent.
    ///
    /// # Safety
    /// The cursor must point to the start of a matching Tables record.
    pub unsafe fn load(reader: &mut Loader<'_>, params: &[Uniform]) -> (Manifold, Self) {
        let mut inputs = Vec::new();
        let header = reader.word();
        let extended = header == WITH_WINDOWS;
        let count = if extended { reader.word() } else { header };
        assert!(count < WITH_WINDOWS, "invalid index producer count");
        let producers = (0..count)
            .map(|slot| {
                let code = ProgramLayout::load(reader, params, &[]);
                let grid = code.extent();
                let input = DiscreteParam::new(grid);
                if *TRACE {
                    std::eprintln!("TABLE_RESTORE {slot} {:?}", input.declaration().id);
                }
                inputs.push(input);
                let gates = reader.gates();
                let args = reader.slots().into_iter().map(|i| (i, params[i])).collect();
                let (resident, update) = match extended.then(|| reader.word()) {
                    None | Some(0) => (None, None),
                    Some(1) => (Some(resident::Window::load(reader, params)), None),
                    Some(2) => {
                        let rows = (0..grid[1])
                            .map(|_| (reader.bits(), reader.bits()))
                            .collect();
                        (None, Some(Update::new(CellSpans::new(grid, rows))))
                    }
                    Some(tag) => panic!("invalid cell window tag {tag}"),
                };
                Producer {
                    update,
                    block: code.block(),
                    code,
                    args,
                    input,
                    gates,
                    samples: Storage::new(grid),
                    ready: false,
                    shared: None,
                    resident,
                }
            })
            .collect();
        (
            ProgramLayout::load(reader, params, &inputs),
            Self(producers),
        )
    }
}

#[cfg(test)]
#[test]
fn archive_restores_origin_bindings_but_never_reuses_previous_samples() {
    use pixelflow_codegen::jit_cache::FrameImages;
    use pixelflow_ir::LatticeShape;
    use pixelflow_search::runtime::tiles::Persistent;

    let a = Uniform::new(0.);
    let b = Uniform::new(0.);
    let args = [a, b];
    let origin = a.kernel().floor();
    let cue = Persistent {
        body: Kernel::x().add(&b.kernel()),
        origins: [origin.clone(), origin.clone()],
    };
    let decisions = Decisions::default();
    let compile = |k: &Kernel, shape| FrameImages::new(Some(&decisions.model)).extracted(k, shape);
    let window = resident::Families::default().prepare(&cue, &args, |k| {
        Manifold::regions_with(k, [1, 1], [], compile)
    });
    let mut archive = Archive::default();
    window.store(&mut archive, &args);
    let layout = archive.take_layout();
    let (captures, sections) = archive.finish();
    let tables = Loader::tables(&captures);
    assert_eq!(sections.len(), 1);
    let entry = |i: usize, n: usize| {
        assert_eq!((i, n), (0, 0));
        let code = compile(&origin, LatticeShape::new([1, 1])).expect("compile test origin");
        assert_eq!(code.kernel.as_bytes(), sections[i]);
        Arc::try_unwrap(code.kernel).unwrap_or_else(|_| panic!("unexpected shared test image"))
    };
    let rebound = [Uniform::new(0.), Uniform::new(0.)];
    // SAFETY: only the exact original bytes and ABI above can reach the loader.
    let mut loader = unsafe { Loader::new(&layout, &tables, &entry) };
    let restored = resident::Window::load(&mut loader, &rebound);
    loader.finish();
    assert!(restored.last.is_none());
    assert_eq!(restored.slots, [1]);
    assert_eq!(window.layout(&args), restored.layout(&rebound));
}
