//! A program is a resident entry set and a layout. Store source tables
//! once for each bit pattern, outside the interned executable text.
use super::*;
use crate::lattice::manifold::archive::{Archive, Loader};
use pixelflow_codegen::linker::resident::Call;
use pixelflow_ir::arena::{Admits, UniformIdentity};

impl ProgramLayout {
    pub(crate) fn store(&self, program: &Manifold, w: &mut Archive) {
        let codes = &program.codes;
        let planes = program
            .cache
            .as_ref()
            .map_or(&[][..], |p| p.inputs.as_slice());
        let mut index = 0;
        for x in self.extent {
            w.bits(x)
        }
        w.word(self.band_rows);
        w.word(self.uniforms.len());
        for (&(slot, default), decl) in self.uniforms.iter().zip(program.uniforms()) {
            assert!(
                matches!(decl.id.admits(), Admits::Finite),
                "unsupported constrained scene input"
            );
            w.word(slot.map_or(0, |i| i + 1));
            w.word(default.is_some().into());
            if let Some(bits) = default {
                w.bits(bits);
            }
        }
        w.word(self.buffers.len());
        for (shape, layout) in &self.buffers {
            for &x in shape {
                w.bits(x)
            }
            match layout {
                BindingLayout::Capture(words) => {
                    w.word(0);
                    w.capture(words);
                }
                BindingLayout::Index(i) => {
                    w.word(1);
                    w.word(*i);
                }
                BindingLayout::Plane(p) => {
                    w.word(2);
                    w.word(p.first_reader);
                    if p.first_reader == index {
                        for n in p.tile {
                            w.word(n)
                        }
                        w.word(match p.edges {
                            Edges::Padded => 1,
                            Edges::Partial => 0,
                        });
                        p.source.store(&planes[index].plane.source, w);
                    }
                    w.gates(&p.gates);
                    p.window.write(w);
                    index += 1;
                }
            }
        }
        assert_eq!(index, planes.len());
        w.word(self.shapes.len());
        for (&shape, (s, code)) in self.shapes.iter().zip(&codes.resident) {
            assert_eq!(shape, s.extent());
            for x in shape {
                w.bits(x)
            }
            w.entry(code, |text| Call::row(text, shape, codes.source.kernel()));
        }
        if let Some((step, words)) = &self.strip {
            assert!(
                self.shapes.is_empty()
                    && self.tile.is_none()
                    && self.buffers.is_empty()
                    && self.uniforms.is_empty(),
                "a closed strip cannot carry other entries"
            );
            w.word(2);
            w.bits(*step);
            w.capture(words);
            return;
        }
        w.word(self.tile.is_some().into());
        if let Some((size, axes)) = &self.tile {
            for &n in size {
                w.word(n)
            }
            w.slots(axes);
            let tile = codes.tile.as_ref().expect("missing tile");
            w.entry(&tile.code, |text| {
                Call::tile(
                    text,
                    size.map(|n| u32::try_from(n).expect("tile extent")),
                    self.buffers.len(),
                )
            });
        }
        assert!(
            self.tile.is_some() || !self.shapes.is_empty(),
            "empty resident plan"
        );
    }

    pub(crate) fn load(
        r: &mut Loader<'_>,
        params: &[Uniform],
        indices: &[DiscreteParam],
    ) -> Manifold {
        let extent = [r.bits(), r.bits()];
        let band_rows = r.word();
        assert!(band_rows > 0 && !extent.contains(&0));
        let uniforms: Vec<_> = (0..r.word())
            .map(|_| {
                let slot = r.word().checked_sub(1);
                let default = match r.word() {
                    0 => None,
                    1 => Some(f32::from_bits(r.bits())),
                    type_id => panic!("invalid default {type_id}"),
                };
                let id = match slot {
                    Some(i) => {
                        assert_eq!(
                            params[i].decl().default.map(f32::to_bits),
                            default.map(f32::to_bits)
                        );
                        params[i].identity()
                    }
                    None => {
                        assert!(default.is_some(), "unbound static argument");
                        UniformIdentity::mint()
                    }
                };
                UniformDecl { id, default }
            })
            .collect();
        let mut captured = Vec::new();
        let mut inputs: Vec<Input> = Vec::new();
        let mut buffers = Vec::new();
        for _ in 0..r.word() {
            let grid = [r.bits(), r.bits()];
            let slot = match r.word() {
                0 => {
                    let p = DiscreteParam::new(grid);
                    let n = buffer_len(&p.declaration());
                    let data = r.capture(n);
                    captured.push((p.id, data));
                    p
                }
                1 => indices[r.word()],
                2 => {
                    let first = r.word();
                    let plane = if first == inputs.len() {
                        let tile = [r.word(), r.word()];
                        let edges = match r.word() {
                            0 => Edges::Partial,
                            1 => Edges::Padded,
                            v => panic!("invalid edge {v}"),
                        };
                        let source = Self::load(r, params, &[]);
                        assert_eq!(source.extent.map(|v| v as usize), tile);
                        Arc::new(Plane::reserved(source, grid, edges))
                    } else {
                        inputs[first].plane.clone()
                    };
                    let reader = Reader {
                        gates: r.gates(),
                        window: Window::read(r),
                    };
                    inputs.push(Input { plane, reader });
                    DiscreteParam::new(grid)
                }
                tag => panic!("invalid input {tag}"),
            };
            assert_eq!(slot.extent(), grid);
            buffers.push(slot.declaration());
        }
        let rows: Vec<_> = (0..r.word())
            .map(|_| {
                let shape = LatticeShape::new([r.bits(), r.bits()]);
                (shape, Arc::new(r.entry(buffers.len())))
            })
            .collect();
        let mut strip = None;
        let kernel = match r.word() {
            0 => None,
            1 => Some(Arc::new(PixelTile {
                extent: [r.word(), r.word()],
                axes: r.slots(),
                code: r.entry(buffers.len()),
            })),
            2 => {
                assert!(
                    rows.is_empty() && buffers.is_empty() && uniforms.is_empty(),
                    "invalid closed strip layout"
                );
                let step = r.bits();
                let n = PixelStrip::length(extent, step);
                strip = Some(PixelStrip {
                    step,
                    words: r.capture(n),
                });
                None
            }
            v => panic!("invalid traversal {v}"),
        };
        let mut program = SourceProgram::Linked(captured).bind(
            extent,
            jit_cache::Linked {
                kernel,
                buffers,
                uniforms,
            },
            rows,
        );
        let codes = Arc::get_mut(&mut program.codes).expect("new program");
        codes.make_resident();
        codes.band_rows = band_rows;
        codes.strip = strip;
        if codes.parameters == 0 {
            assert!(inputs.is_empty() && indices.is_empty());
            return program;
        }
        let mut readers = inputs.into_iter();
        let result = program.install(indices, |_| readers.next().expect("missing plane"));
        assert!(readers.next().is_none(), "unused plane");
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PlaneRegion;

    fn closed(value: f32) -> (Manifold, Uniform) {
        let shape = [11, 3];
        let input = DiscreteParam::new(shape);
        let arg = Uniform::new(3.);
        let field = input
            .capture(input.nearest(), alloc::vec![value;33].into())
            .add(&arg.kernel());
        let mut model = SearchModel::default();
        model.calls.reuse.bytes = 1;
        let compile =
            |kernel: &Kernel, shape| jit_cache::FrameImages::new(Some(&model)).rows(kernel, shape);
        let program = Manifold::regions_with(&field, shape, [], compile);
        let layout = program.program_layout(&[arg], &[]);
        let mut out = Archive::default();
        layout.store(&program, &mut out);
        let data = out.take_layout();
        let (bytes, text) = out.finish();
        let tables = Loader::tables(&bytes);
        assert_eq!(text.len(), 1);
        // A fresh compilation supplies the executable test fixture. Check
        // its bytes against the archive before handing it to the loader.
        let entry = |i: usize, n: usize| {
            assert_eq!((i, n), (0, 1));
            let linked = compile(&field, LatticeShape::new(shape)).expect("test compile");
            assert_eq!(text[i], linked.kernel.as_bytes());
            Arc::try_unwrap(linked.kernel).unwrap_or_else(|_| panic!("test entry still shared"))
        };
        // SAFETY: the only entry has the original bytes and table layout.
        let mut loader = unsafe { Loader::new(&data, &tables, &entry) };
        let rebound = Uniform::new(3.);
        let linked = ProgramLayout::load(&mut loader, &[rebound], &[]);
        loader.finish();
        assert_eq!(layout, linked.program_layout(&[rebound], &[]));
        (linked, rebound)
    }

    #[test]
    fn archive_keeps_captures_and_rebinds_argument_slots() {
        for v in [17., -32.] {
            let (linked, arg) = closed(v);
            for n in [2., 7.] {
                let mut block = linked.block();
                block.set(arg, n).unwrap();
                let mut samples = [0.; 33];
                linked.with_uniforms(&block).collapse_rows(
                    PlaneRegion::rows(11, 0, 3),
                    &mut samples,
                    11,
                );
                assert_eq!(samples, [v + n; 33]);
            }
        }
    }

    #[test]
    #[should_panic(expected = "closed scene has no source")]
    fn archive_never_compiles_a_missing_worker_shape() {
        let (linked, _) = closed(2.);
        linked.collapse_rows(PlaneRegion::rows(11, 0, 1), &mut [0.; 11], 11);
    }
}
