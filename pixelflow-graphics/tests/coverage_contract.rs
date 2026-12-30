//! A graphics consumer exercises the full path from a precision requirement
//! to closed native pixels. The reference uses exact dyadic sample positions.
use pixelflow_compiler::kernel;
use pixelflow_core::Manifold;
use pixelflow_graphics::{Bgra8, Rgba8, colors::Rgba, unit::Unit};

#[test]
fn cubic_coverage_is_bounded_before_and_after_byte_packing() {
    let t = kernel!(|| X);
    let c = Unit::smooth_coverage(t);
    let scalar = Manifold::compile(c.kernel(), [1, 1]);
    let color = Rgba::new(c.clone(), 0.0, 1.0, 1.0);
    let rgba = Manifold::compile(&color.packed_for::<Rgba8>(), [1, 1]);
    let bgra = Manifold::compile(&color.packed_for::<Bgra8>(), [1, 1]);
    for i in -1..=16385 {
        let x = i as f32 / 16384.;
        let t = f64::from(x).clamp(0., 1.);
        let exact = t * t * (3. - 2. * t);
        let actual = scalar.eval_at(x, 0.);
        assert!((0.0..=1.0).contains(&actual));
        assert!(
            (f64::from(actual) - exact).abs() <= 1. / 510.,
            "{x} {actual} {exact}"
        );
        let red = (actual * 255.) as u8;
        assert!(red.abs_diff((exact * 255.) as u8) <= 1);
        let bytes = |m: &Manifold| m.eval_at(x, 0.).to_bits().to_le_bytes();
        // A different consumer can select another certified implementation.
        // Check the byte against the real function, independent of the scalar.
        let [packed, g, b, a] = bytes(&rgba);
        assert!(packed.abs_diff((exact * 255.) as u8) <= 1);
        assert_eq!([g, b, a], [0, 255, 255]);
        assert_eq!(bytes(&bgra), [255, 0, packed, 255]);
    }
}

#[test]
fn one_shared_obligation_reprices_the_packed_consumer() {
    use pixelflow_ir::{ExprData, LatticeShape, OpKind as O};
    use pixelflow_search::{egraph::decision::Site, runtime::RowPricing};
    use std::{
        num::NonZeroU32,
        sync::{Arc, Mutex},
    };

    let curve = Unit::smooth_coverage(kernel!(|| X)).into_kernel().by_ref();
    let warped = curve.at(kernel!(|| X + Y), 0.).by_ref();
    let field = Rgba::new(warped.clone(), warped, 0., 1.).packed_for::<Rgba8>();
    assert!(field.term().has_precision());
    let linked = field.linked();
    let proofs: Vec<_> = linked
        .root()
        .descendants()
        .filter_map(|n| match n.get() {
            ExprData::Precision(p) => Some(p.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(proofs.len(), 1);
    let count = proofs[0].alternatives.len();
    assert!(count > 1);
    let select = |lanes: u32, banned: O, pack: O| {
        let log = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&log);
        let mut model = pixelflow_codegen::platform_search_model()
            .clone()
            .observe(move |o| {
                if let Site::Precision {
                    trial,
                    lanes: width,
                } = o.site
                {
                    assert_eq!(width, lanes);
                    assert_eq!(o.site.row(), "costs.extraction.choice");
                    let mut rows = sink.lock().unwrap();
                    assert_eq!(trial, rows.len());
                    assert_eq!(
                        o.score,
                        o.inputs
                            .iter()
                            .zip(o.weights)
                            .map(|(x, w)| x * u128::from(*w))
                            .sum::<u128>()
                    );
                    rows.push(o.score);
                }
            });
        // x86 prices can turn a - b into a + (-b). Charge both floating
        // forms when testing the fixed-point alternative.
        if banned == O::Sub {
            model.costs.set_cost(O::Neg, 10_000);
        }
        model.costs.set_cost(banned, 10_000);
        model.costs.set_cost(pack, 10_000);
        let result = RowPricing {
            lanes: NonZeroU32::new(lanes).unwrap(),
            model: &model,
        }
        .optimize(field.term(), LatticeShape::new([17, 3]))
        .unwrap();
        let term = result.0.term(result.1);
        assert!(!term.has_precision());
        let ops: Vec<_> = term.node().descendants().map(|n| n.kind()).collect();
        assert_eq!(ops.contains(&O::IMul), banned == O::Sub);
        assert_eq!(
            ops.contains(&O::IntToFloat),
            pack == O::IMin && banned == O::Sub
        );
        let scores = log.lock().unwrap();
        assert_eq!(scores.len(), count, "a shared edge was priced twice");
        scores.clone()
    };
    let narrow = select(4, O::IMul, O::IntToFloat);
    let wide = select(8, O::IMul, O::IntToFloat);
    assert!(wide.iter().zip(&narrow).all(|(w, n)| w < n));
    select(4, O::Sub, O::IntToFloat);
    select(4, O::Sub, O::IMin);
}

#[test]
fn a_saved_gradient_uses_the_same_precision_as_rows() {
    use pixelflow_core::{
        PlaneRegion,
        lattice::manifold::image::{Drawing, encode_pixels},
    };
    let shade = Unit::smooth_coverage(kernel!(|| X * (1.0 / 32.0) + Y * (1.0 / 64.0)));
    let packed = Rgba::new(shade, 0., 1., 1.).packed_for::<Rgba8>();
    let extent = [31, 5];
    let reference = Manifold::compile(&packed, extent);
    let image = encode_pixels(&packed, &[], extent);
    let mut drawing = Drawing::new(&image.bytes);
    let loaded = drawing.bind(extent, &[]);
    let rows = |m: &Manifold| {
        let mut values = [0u32; 31 * 5];
        m.collapse_int_rows(PlaneRegion::rows(31, 0, 5), &mut values, 31);
        values
    };
    assert_eq!(rows(&reference), rows(&loaded));
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;

    #[test]
    fn routing_prices_choose_the_emitted_width_and_preserve_the_word_result() {
        use pixelflow_codegen::{jit_cache as jit, platform_search_model};
        use pixelflow_ir::LatticeShape;
        use pixelflow_search::egraph::decision::Site;
        use std::sync::{Arc, Mutex};
        let shade = Unit::smooth_coverage(kernel!(|| X * (1.0 / 16384.0) + Y * (1.0 / 32768.0)));
        let field = Rgba::new(shade, 0., 1., 1.).packed_for::<Rgba8>();
        // The first row visits every Q14 value, both clamped endpoints and
        // an unpaired final sample. The second lies between quantization steps.
        let width = 16393usize;
        let shape = LatticeShape::new([width as u32, 2]);
        let pitch = width + 5;
        // A compatible image can win before routing is evaluated. Warm it
        // deliberately, then price a fresh search for every control.
        let warm = jit::compile(&field, shape).expect("compile default coverage");
        let reuse = jit::compile_with_schedule(&field, shape, platform_search_model())
            .expect("price warm coverage");
        assert!(Arc::ptr_eq(&reuse.kernel, &warm.kernel));
        let render = |changes: &[&str], costly_lookup: bool| {
            let visits = Arc::new(Mutex::new(Vec::new()));
            let log = Arc::clone(&visits);
            let mut model = platform_search_model()
                .reweighted(
                    changes
                        .iter()
                        .map(|&key| (("costs.extraction.routing", key), 100))
                        .chain([(("calls.reuse", "bytes"), 1)]),
                )
                .expect("registered routing coefficients")
                .observe(move |obs| {
                    if let Site::Precision { trial, lanes } = obs.site {
                        let mut choices = log.lock().unwrap();
                        assert_eq!(trial, choices.len());
                        choices.push((obs.score, lanes));
                    }
                });
            if costly_lookup {
                model.costs.set_cost(pixelflow_ir::OpKind::Lookup, 100);
            }
            let p = jit::compile_with_schedule(&field, shape, &model).unwrap();
            assert!(!Arc::ptr_eq(&p.kernel, &warm.kernel));
            assert!(p.buffers.is_empty() && p.uniforms.is_empty());
            let mut out = vec![0x12345678u32; pitch * 2];
            let origin = [-4f32, 0.];
            let ctx = [core::ptr::null(), origin.as_ptr()];
            // SAFETY: the kernel uses just the origin. The two full pitched
            // rows are writable, and both context entries live across the call.
            unsafe {
                p.kernel.call(ctx.as_ptr(), out.as_mut_ptr().cast(), pitch);
            }
            for row in out.chunks_exact(pitch) {
                assert!(row[width..].iter().all(|&v| v == 0x12345678));
            }
            let choices = visits.lock().unwrap();
            let width = choices
                .iter()
                .min_by_key(|v| v.0)
                .expect("fresh compilation must price the precision alternatives")
                .1;
            (p.kernel.as_bytes().to_vec(), width, out)
        };
        // The matrix compiler can synthesize the input from two byte
        // lookups even when both single-instruction merges are expensive.
        let merges = ["gather", "transpose"];
        let (wide, w, words) = render(&merges, true);
        let (table, t, table_values) = render(&merges, false);
        let (narrow, n, values) = render(&[], false);
        assert_eq!(narrow, warm.kernel.as_bytes());
        assert_eq!(t, 8);
        assert_ne!(table, wide);
        assert_ne!(table, narrow);
        assert_eq!(table_values, words);
        assert_eq!((w, n), (4, 8));
        assert_ne!(wide, narrow);
        assert_eq!(words, values);
        for keys in [&["interleave"][..], &["interleave", "gather"][..]] {
            let (other, n, restored) = render(keys, false);
            assert_eq!(n, 8);
            assert_ne!(other, narrow);
            assert_eq!(restored, words);
        }
        for (i, &value) in values[..width].iter().enumerate() {
            let t = ((i as f64 - 4.) / 16384.).clamp(0., 1.);
            let byte = (255. * t * t * (3. - 2. * t)) as u8;
            assert!((value as u8).abs_diff(byte) <= 1);
            assert_eq!(value >> 8, 0xffff00);
        }
    }

    #[test]
    fn q14_byte_pack_truncates_every_code_including_ties() {
        use pixelflow_codegen::jit_cache as jit;
        use pixelflow_ir::{Bits, Int, LatticeShape};
        // Use the real precision entry so the shared representation selector
        // sees the entire consumer. Keep the cubic out of the conversion test.
        kernel! {
            pub fn unit_interval() -> Real where abs_error <= 0 {
                X.clamp(0,1)
            }
        }
        let t = unit_interval().at(kernel!(|| X * (1.0 / 16384.0)), 0.);
        let q = t
            .mul(&pixelflow_ir::Kernel::constant(16384.))
            .trunc_to_int()
            .int();
        let field = q
            .mul(&Int::constant(255))
            .sar(14)
            .bits()
            .or(&Bits::constant(0xffff0000))
            .into_kernel();
        const WIDTH: usize = 16392;
        let entry = jit::compile(&field, LatticeShape::new([WIDTH as u32, 1]))
            .expect("compile channel pack");
        assert!(entry.buffers.is_empty() && entry.uniforms.is_empty());
        let mut out = vec![0u32; WIDTH];
        let origin = [0f32, 0.];
        let ctx = [core::ptr::null(), origin.as_ptr()];
        // SAFETY: One row of WIDTH words, a live origin and no captured resources.
        unsafe {
            entry
                .kernel
                .call(ctx.as_ptr(), out.as_mut_ptr().cast(), WIDTH);
        }
        for (code, word) in out.into_iter().enumerate() {
            let red = ((code.min(16384) as f32 / 16384.0) * 255.) as u8;
            assert_eq!(word, 0xffff0000 | u32::from(red), "Q14 code {code}");
        }
        let instructions = entry
            .kernel
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .take_while(|&word| word != 0xd65f03c0);
        assert!(
            instructions
                .into_iter()
                .any(|word| word & 0xffe0_fc00 == 0x4e60_b400),
            "test must reach SQDMULH"
        );
    }

    #[test]
    fn a_bound_lattice_may_replace_quantization_under_the_same_prices() {
        use pixelflow_codegen::{jit_cache as jit, platform_search_model};
        use pixelflow_ir::{LatticeShape, OpKind};
        let shade = Unit::smooth_coverage(kernel!(|| X * (1.0 / 2048.0) + Y * (1.0 / 1024.0)));
        let k = Rgba::new(shade, 0., 1., 1.).packed_for::<Rgba8>();
        let shape = LatticeShape::new([960, 540]);
        for (origin, price, interleave, induction) in [
            ([0.5, 0.5], None, 1, true),
            ([3.5, 71.5], None, 100, true),
            ([0.1, 0.5], None, 1, false),
            ([8000., 2000.], None, 1, false),
            ([0.5, 0.5], Some(128), 1, false),
        ] {
            // Price both entries fresh. Hold placement direct here to
            // isolate induction, since a table can win for either layout.
            let mut model = platform_search_model()
                .reweighted([
                    (("calls.reuse", "bytes"), 1),
                    (("calls.materialize", "read"), 1_000_000),
                ])
                .expect("price a fresh control");
            if let Some(n) = price {
                model.costs.set_cost(OpKind::IAdd, n);
            }
            model.costs.extraction.routing.interleave = interleave;
            let plain = jit::compile_with_schedule(&k, shape, &model).unwrap();
            let grid =
                jit::grid::compile_grid(&k, jit::grid::Grid { shape, origin }, &model).unwrap();
            assert!(grid.kernel.joint_key().is_none());
            assert_eq!(
                plain.kernel.as_bytes() != grid.kernel.as_bytes(),
                induction,
                "{origin:?}"
            );
            assert!(
                grid.uniforms.is_empty()
                    && grid.buffers.is_empty()
                    && plain.uniforms.is_empty()
                    && plain.buffers.is_empty()
            );
            let ctx = [core::ptr::null(), origin.as_ptr()];
            let mut a = vec![0xabaddeedu32; 967 * 540];
            let mut b = a.clone();
            // SAFETY: No captures, one full pitched plane each, live origin.
            unsafe {
                plain.kernel.call(ctx.as_ptr(), a.as_mut_ptr().cast(), 967);
                grid.kernel.call(
                    jit::grid::GridInputs {
                        tables: core::ptr::null(),
                        uniforms: core::ptr::null(),
                    },
                    b.as_mut_ptr().cast(),
                    967,
                );
            }
            assert!(
                a == b,
                "induction or lane order changed output at {origin:?}"
            );
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod bound_rows {
    use super::*;
    #[test]
    fn projected_rows_and_direct_rows_agree_at_both_pitches() {
        use pixelflow_codegen::{
            jit_cache::grid::{Grid, GridInputs, compile_grid},
            platform_search_model,
        };
        use pixelflow_ir::LatticeShape;
        let shade = Unit::smooth_coverage(kernel!(|| X * (1.0 / 2048.0) + Y * (1.0 / 1024.0)));
        let field = Rgba::new(shade, 0., 1., 1.).packed_for::<Rgba8>();
        let grid = Grid {
            shape: LatticeShape::new([960, 540]),
            origin: [0.5; 2],
        };
        let model = platform_search_model();
        let direct = model
            .reweighted([(("calls.materialize", "read"), 1_000_000)])
            .unwrap();
        let strip = compile_grid(&field, grid, model).unwrap();
        let full = compile_grid(&field, grid, &direct).unwrap();
        assert!(full.kernel.joint_key().is_none());
        let key = strip
            .kernel
            .joint_key()
            .expect("the coverage cut has one joint coordinate");
        assert_eq!((key.step(), key.keys()), (2, 2038));
        assert!(strip.buffers.is_empty() && strip.uniforms.is_empty());
        assert!(full.buffers.is_empty() && full.uniforms.is_empty());
        for pitch in [960, 977] {
            let mut expected = vec![0xaabbccddu32; pitch * 540];
            let mut rows = expected.clone();
            let inputs = GridInputs {
                tables: core::ptr::null(),
                uniforms: core::ptr::null(),
            };
            // SAFETY: both programs are closed and have 540 rows with 960
            // active words. The two output buffers include all row padding.
            unsafe {
                full.kernel
                    .call(inputs, expected.as_mut_ptr().cast(), pitch);
                strip.kernel.call(inputs, rows.as_mut_ptr().cast(), pitch);
            }
            assert!(
                rows == expected,
                "first disagreement at {:?}",
                rows.iter().zip(&expected).position(|(a, b)| a != b)
            );
            assert!(
                rows.chunks_exact(pitch)
                    .all(|row| row[960..].iter().all(|&v| v == 0xaabbccdd))
            );
        }
    }
}

#[test]
fn scene_tables_are_declared_once_and_snapshotted_per_frame() {
    use pixelflow_core::{DiscreteParam, Lattice};
    use pixelflow_graphics::render::{
        Frame,
        color::PlatformPixel,
        scene::{SceneField, SceneLattice, SceneProgram},
    };
    use std::sync::Arc;

    let grid = Lattice::new([16, 2]);
    let ink = DiscreteParam::new([2, 1]);
    let other = DiscreteParam::new([2, 1]);
    let field = SceneField {
        color: &Rgba::new(ink.nearest(), 0., 0., 1.),
        params: [],
        sampling: None,
    };
    assert!(grid.compile_scene(field.color, []).is_err());
    for args in [&[][..], &[ink, ink], &[other]] {
        assert!(field.compile_with_inputs(&grid, args).is_err());
    }
    let mut scene = field.compile_with_inputs(&grid, &[ink]).unwrap();
    let mut pixels = Frame::<PlatformPixel>::new(16, 2);
    let black = scene.bind_with_inputs([], &[ink.snapshot(Arc::new(vec![0.; 2]))]);
    let red = scene.bind_with_inputs([], &[ink.snapshot(Arc::new(vec![1.; 2]))]);
    for (frame, r) in [(red, 255), (black, 0)] {
        frame.render(&mut pixels, 1);
        assert!(pixels.as_slice().iter().all(|pixel| pixel.r() == r));
    }
}

#[test]
fn same_size_texture_channels_bind_by_identity_through_scene_program() {
    use pixelflow_core::{DiscreteParam, Lattice};
    use pixelflow_graphics::{
        colors::Texture,
        render::{
            Frame,
            color::PlatformPixel,
            scene::{SceneField, SceneProgram},
        },
    };
    use std::sync::Arc;

    let channels = [(); 3].map(|_| DiscreteParam::new([2, 2]));
    let field = SceneField {
        color: &Texture::rgb_inputs(channels).at(0.5, 0.5),
        params: [],
        sampling: None,
    };
    let mut program = field
        .compile_with_inputs(&Lattice::new([4, 2]), &channels)
        .unwrap();
    let scene: &mut dyn SceneProgram<0> = &mut program;
    let [r, g, b] = channels;
    assert_eq!(scene.inputs(), &channels);
    let args = [
        b.snapshot(Arc::new(vec![0.; 4])),
        r.snapshot(Arc::new(vec![1.; 4])),
        g.snapshot(Arc::new(vec![0.5; 4])),
    ];
    let mut frame = Frame::<PlatformPixel>::new(4, 2);
    scene.bind_with_inputs([], &args).render(&mut frame, 1);
    for p in frame.as_slice() {
        assert_eq!([p.r(), p.g(), p.b(), p.a()], [255, 127, 0, 255]);
    }
}
