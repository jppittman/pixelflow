//! A track owns its local coordinates. Place and choose the entire contact,
//! then project one result or tabulate the whole record.

use pixelflow_compiler::kernel_raw;
use pixelflow_core::{Kernel, Lattice};

#[path = "common/program.rs"]
mod program;
use program::assert_same_program;

macro_rules! sliders {
    ($compiler:ident) => {
        pixelflow_compiler::$compiler! {
            pub struct Contact {
                pub distance: f32,
                pub volume: f32,
            }

            fn track_at(x: f32, y: f32) -> Contact {
                let u = x.clamp(-1.0, 1.0);
                let dx = x - u;
                Contact {
                    distance: (dx * dx + y * y).sqrt(),
                    volume: (u + 1.0) * 0.5,
                }
            }

            fn nearer(a: Contact, b: Contact) -> Contact {
                (a.distance <= b.distance).select(a, b)
            }

            pub fn slider() -> Contact { track_at(X, Y) }

            pub fn both(f: impl Fn(f32, f32) -> f32) -> Contact {
                let track = track_at(f(X, Y), Y);
                nearer(track.at(2.0 - X, Y - 1.0), track.at(X - 2.0, Y - 3.0))
            }

            pub fn scaled(unused: f32, gain: f32, bias: Contact) -> Contact {
                Contact {
                    volume: bias.volume + gain * Y,
                    distance: gain * X + bias.distance,
                }
            }

            pub fn boundary(t: f32) -> Contact {
                let a = Contact { distance: X, volume: 1.0 };
                let b = Contact { distance: -X, volume: 0.0 };
                (X * X + X <= t).select(a, b)
            }

            pub fn requested_volume() -> f32 {
                let track = track_at(X, Y);
                let upper = track.at(2.0 - X, Y - 1.0);
                let lower = track.at(X - 2.0, Y - 3.0);
                nearer(upper, lower).volume
            }

            pub fn volume() -> f32 { track_at(X, Y).at(2.0 - X, 0.0).volume }
            pub fn distance() -> f32 { track_at(X, Y).at(2.0 - X, 0.0).distance }

            pub fn covered(cover: Contact) -> f32 {
                let track = track_at(X, Y).at(2.0 - X, 0.0);
                (X < 2.0).select(cover, track).volume
            }

            pub fn staged(f: impl Fn(f32, f32) -> f32) -> f32 {
                let track = track_at(f(X, Y), Y);
                let upper = track.at(2.0 - X, Y - 1.0);
                let lower = track.at(X - 2.0, Y - 3.0);
                let chosen: Contact = if upper.distance <= lower.distance { upper } else { lower };
                chosen.volume
            }
        }

        #[test]
        fn a_public_record_can_be_projected_on_either_side_of_collapse() {
            use pixelflow_core::{Kernel, Lattice};
            let grid = Lattice::index(5);
            let track = slider().at([Kernel::from(Kernel::constant(2.).sub(&Kernel::x())), Kernel::from(0.)]);
            let program = grid.compile(&track);
            let table = grid.collapse(&program);
            let again = grid.bake(&table.kernel());
            for (field, expected) in [
                (Contact::DISTANCE, [1., 0., 0., 0., 1.]),
                (Contact::VOLUME, [1., 1., 0.5, 0., 0.]),
            ] {
                assert_eq!(grid.bake(&track.project(field)).buffer(), expected);
                assert_eq!(table.project(field).buffer(), expected);
                assert_eq!(again.project(field).buffer(), expected);
            }
        }

        #[test]
        fn one_snapshot_supplies_shared_distinct_and_unused_arguments() {
            let grid = pixelflow_core::Lattice::frame(19, 9);
            let field = scaled(
                0.,
                2.,
                Contact {
                    distance: 3.,
                    volume: 4.,
                },
            );
            let program = grid.compile(&field);
            assert_eq!(program.uniforms().len(), 3);
            let mut block = program.block();
            let mut args = ScaledArgs {
                unused: 100.,
                gain: 7.,
                bias: Contact {
                    distance: 9.,
                    volume: -3.,
                },
            };
            args.write_into(&mut block).expect("all four declarations");
            let bound = program.with_uniforms(&block);
            args.gain = 0.;
            args.write_into(&mut block)
                .expect("the previous snapshot is immutable");
            let table = grid.collapse(&bound);
            let distance = table.project(Contact::DISTANCE);
            let volume = table.project(Contact::VOLUME);
            for i in 0..grid.len() {
                assert_eq!(distance.buffer()[i], 7. * (i % 19) as f32 + 9.);
                assert_eq!(volume.buffer()[i], 7. * (i / 19) as f32 - 3.);
            }
            assert_eq!(
                grid.collapse(&program.with_uniforms(&block))
                    .project(Contact::VOLUME)
                    .buffer(),
                [-3.; 171]
            );
            assert_eq!(
                grid.collapse(&program).project(Contact::VOLUME).buffer()[0],
                4.
            );
        }

        #[test]
        fn adjacent_thresholds_choose_one_whole_contact() {
            use pixelflow_core::Kernel;
            let grid = pixelflow_core::Lattice::index(19);
            let field = boundary(72.).at([Kernel::from(Kernel::constant(18.).sub(&Kernel::x())), Kernel::from(0.)]);
            let program = grid.compile(&field);
            let mut block = program.block();
            for t in [72_f32.next_down(), 72., 72_f32.next_up()] {
                BoundaryArgs { t }
                    .write_into(&mut block)
                    .expect("one threshold");
                let table = grid.collapse(&program.with_uniforms(&block));
                let distance = table.project(Contact::DISTANCE);
                let volume = table.project(Contact::VOLUME);
                for i in 0..19 {
                    let x = (18 - i) as f32;
                    let expected = if x * x + x <= t { (x, 1.) } else { (-x, 0.) };
                    assert_eq!((distance.buffer()[i], volume.buffer()[i]), expected);
                }
            }
        }

        #[test]
        fn a_cover_can_be_rebound_when_its_distance_is_unused() {
            let grid = pixelflow_core::Lattice::index(19);
            let program = grid.compile(&covered(Contact {
                distance: 9.,
                volume: 1.,
            }));
            let mut block = program.block();
            let args = CoveredArgs {
                cover: Contact {
                    distance: 4.,
                    volume: 0.25,
                },
            };
            args.write_into(&mut block)
                .expect("both declared slots survive projection");
            let mut expected = [0.; 19];
            expected[..3].copy_from_slice(&[0.25, 0.25, 0.5]);
            assert_eq!(
                grid.collapse(&program.with_uniforms(&block)).buffer(),
                expected
            );
        }
    };
}

mod raw {
    sliders!(kernel_raw);
}

mod optimized {
    sliders!(kernel);
}

#[test]
fn a_pointer_batch_samples_the_placed_slider_without_a_frame() {
    use optimized::{Contact, slider};
    use pixelflow_core::DiscreteParam;
    use std::sync::Arc;

    let pointers = Lattice::index(3);
    let x = DiscreteParam::new(pointers.extent);
    let y = DiscreteParam::new(pointers.extent);
    let center = Kernel::input(10.);
    let track = slider().at([x.nearest().sub(&center.clone()), y.nearest()]);
    let program = pointers.compile(&track);
    let xs = x.snapshot(Arc::new(vec![9., 10., 11.]));
    let ys = y.snapshot(Arc::new(vec![0., 2., 0.]));
    let bound = program.with_inputs(&[xs.clone(), ys]);
    let table = pointers.collapse(&bound);
    assert_eq!(table.project(Contact::DISTANCE).buffer(), [0., 2., 0.]);
    assert_eq!(table.project(Contact::VOLUME).buffer(), [0., 0.5, 1.]);

    let mut block = program.block();
    block
        .set(&center, 11.)
        .expect("both fields read the placement");
    let moved = pointers.collapse(&bound.with_uniforms(&block));
    assert_eq!(moved.project(Contact::DISTANCE).buffer(), [1., 2., 0.]);
    assert_eq!(moved.project(Contact::VOLUME).buffer(), [0., 0., 0.5]);

    // Volume alone never needs the pointer heights.
    let volume = pointers.compile(&track.project(Contact::VOLUME));
    assert_eq!(
        pointers.collapse(&volume.with_inputs(&[xs])).buffer(),
        [0., 0.5, 1.]
    );
}

#[test]
fn a_reversed_track_can_answer_either_question() {
    let line = Lattice::index(5);
    for volume in [raw::volume(), optimized::volume()] {
        assert_eq!(line.bake(&volume).buffer(), &[1., 1., 0.5, 0., 0.]);
    }
    for distance in [raw::distance(), optimized::distance()] {
        assert_eq!(line.bake(&distance).buffer(), &[1., 0., 0., 0., 1.]);
    }
}

#[test]
fn nearer_chooses_the_volume_of_the_winning_track_including_ties() {
    let grid = Lattice::frame(5, 5);
    let upper = [1., 1., 0.5, 0., 0.];
    let lower = [0., 0., 0.5, 1., 1.];
    // At Y = 2 the distances agree. The upper track wins every tie.
    let expected = [upper, upper, upper, lower, lower].concat();
    for k in [
        raw::requested_volume(),
        optimized::requested_volume(),
        raw::staged(Kernel::x()),
        optimized::staged(Kernel::x()),
    ] {
        assert_eq!(grid.bake(&k).buffer(), expected);
    }
    let chosen = grid.bake(&optimized::both(Kernel::x()));
    assert_eq!(
        chosen.project(optimized::Contact::VOLUME).buffer(),
        expected
    );
    assert_eq!(
        &chosen.project(optimized::Contact::DISTANCE).buffer()[11..14],
        &[1.; 3]
    );
    let raw = grid.bake(&raw::both(Kernel::x()));
    assert_eq!(raw.project(raw::Contact::VOLUME).buffer(), expected);
}

#[test]
fn projection_keeps_exactly_the_scalar_dependencies_before_optimization() {
    let volume = kernel_raw!(|| (X.clamp(-1.0, 1.0) + 1.0) * 0.5);
    let distance = kernel_raw!(|| {
        let dx = X - X.clamp(-1.0, 1.0);
        (dx * dx + Y * Y).sqrt()
    });
    let track = raw::slider();
    assert_same_program(&track.project(raw::Contact::VOLUME), &volume);
    assert_same_program(&track.project(raw::Contact::DISTANCE), &distance);
    let upper_x = Kernel::constant(2.).sub(&Kernel::x());
    let lower_x = Kernel::x().sub(&Kernel::constant(2.));
    let upper_y = Kernel::y().sub(&Kernel::constant(1.));
    let lower_y = Kernel::y().sub(&Kernel::constant(3.));
    assert_same_program(
        &raw::volume(),
        &volume.at([Kernel::from(&upper_x), Kernel::from(0.0)]),
    );
    let mask = distance
        .at([&upper_x, &upper_y])
        .le(&distance.at([&lower_x, &lower_y]));
    let expected = mask.select(
        volume.at([&upper_x, &upper_y]),
        volume.at([&lower_x, &lower_y]),
    );
    assert_same_program(&raw::requested_volume(), &expected);
    assert_same_program(&raw::staged(Kernel::x()), &expected);
}

kernel_raw! {
    pub struct Pair { pub a: f32, pub b: f32 }

    pub struct Triple { pub d: f32, pub squared: f32, pub alias: f32 }

    pub fn repeated() -> Triple {
        let d = X + 1.0;
        Triple { alias: d, squared: d * d, d }
    }

    pub fn axes() -> Pair { pair(X, Y) }
    pub fn differentiated_choice() -> Pair {
        let chosen = (X < 1.0).select(pair(X, Y), pair(Y, X));
        pair(DX(chosen.a), chosen.b)
    }

    pub fn fold_choice() -> Pair {
        let a = (0..3).map(|i| if (i as f32) < X { Y } else { X }).sum();
        let b = (0..3).map(|i| if (i as f32) < X { X } else { Y }).sum();
        pair(a, b)
    }
    pub fn sides(a: f32, b: f32) -> Pair { pair(X + a, X + b) }
    pub fn nested(unused: f32, cutoff: f32, back: Pair) -> Pair {
        let chosen = (X <= cutoff).select(pair(1.0, 2.0), back);
        if chosen.a < Y { chosen } else { pair(3.0, 4.0) }
    }

    fn pair(a: f32, b: f32) -> Pair { Pair { b, a } }

    pub fn derivative() -> f32 {
        pair(X * X, DX(X * X)).at(2.0 * X, Y).b
    }

    pub fn along_track() -> f32 {
        let track = pair(X, Y);
        (0..3).map(|i| track.at(X + (i as f32), Y).a).sum()
    }

    pub fn masked(background: Pair) -> f32 {
        let foreground = pair(X, Y);
        let chosen = (X < 2.0).select(foreground, background);
        let moved = chosen.at(3.0 - X, X);
        moved.a + 10.0 * moved.b
    }
}

#[test]
#[should_panic(expected = "derivative reaches a shared mask")]
fn a_split_refuses_a_mask_that_differentiation_would_inline() {
    let _program = Lattice::index(5).compile(&differentiated_choice());
}

#[test]
#[should_panic(expected = "shared mask reads an enclosing fold index")]
fn a_split_cannot_name_an_open_mask() {
    let grid = Lattice::index(5);
    let field = fold_choice();
    assert_eq!(
        grid.bake(&field.project(Pair::A)).buffer(),
        [0., 2., 2., 0., 0.]
    );
    let _program = grid.compile(&field);
}

#[test]
fn a_nested_mask_reads_the_same_rebound_argument_as_its_output() {
    let grid = Lattice::frame(5, 3);
    let field = nested(1., 0., Pair { a: 0., b: 0. });
    let program = grid.compile(&field);
    let mut block = program.block();
    NestedArgs {
        unused: 9.,
        cutoff: 2.,
        back: Pair { a: -1., b: -2. },
    }
    .write_into(&mut block)
    .expect("all declarations in argument order");
    let table = grid.collapse(&program.with_uniforms(&block));
    assert_eq!(
        table.project(Pair::A).buffer(),
        [
            3., 3., 3., -1., -1., 3., 3., 3., -1., -1., 1., 1., 1., -1., -1.
        ]
    );
    assert_eq!(
        table.project(Pair::B).buffer(),
        [
            4., 4., 4., -2., -2., 4., 4., 4., -2., -2., 2., 2., 2., -2., -2.
        ]
    );
}

#[test]
fn duplicate_roots_share_a_plane_but_equal_code_with_distinct_inputs_does_not() {
    let grid = Lattice::index(5);
    let table = grid.bake(&repeated());
    let d = table.project(Triple::D);
    let alias = table.project(Triple::ALIAS);
    assert_eq!(d.buffer().as_ptr(), alias.buffer().as_ptr());
    assert_eq!(d.buffer(), [1., 2., 3., 4., 5.]);
    assert_eq!(
        table.project(Triple::SQUARED).buffer(),
        [1., 4., 9., 16., 25.]
    );
    let program = grid.compile(&sides(1., 1.));
    let mut block = program.block();
    SidesArgs { a: 2., b: 4. }
        .write_into(&mut block)
        .expect("two inputs");
    let table = grid.collapse(&program.with_uniforms(&block));
    assert_eq!(table.project(Pair::A).buffer(), [2., 3., 4., 5., 6.]);
    assert_eq!(table.project(Pair::B).buffer(), [4., 5., 6., 7., 8.]);
}

#[test]
fn a_host_choice_and_a_warp_use_captured_and_supplied_tables_together() {
    use pixelflow_core::{DiscreteParam, RecordKernel};
    use std::sync::Arc;
    let grid = Lattice::index(5);
    let x = DiscreteParam::new(grid.extent);
    let y = DiscreteParam::new(grid.extent);
    let bg = grid.bake(&axes().at([Kernel::from(4.), Kernel::from(5.)])).kernel();
    let fg = axes().at([x.nearest(), y.nearest()]);
    let mask = Kernel::x().lt(&Kernel::constant(2.));
    let chosen = RecordKernel::select_record(&mask, &fg, &bg);
    let program = grid.compile(&chosen);
    let xs = x.snapshot(Arc::new(vec![1.; 5]));
    let ys = y.snapshot(Arc::new(vec![2.; 5]));
    let table = grid.collapse(&program.with_inputs(&[ys, xs.clone()]));
    assert_eq!(table.project(Pair::A).buffer(), [1., 1., 4., 4., 4.]);
    assert_eq!(table.project(Pair::B).buffer(), [2., 2., 5., 5., 5.]);
    let shared = grid.compile(&axes().at([x.nearest(), x.nearest()]));
    let table = grid.collapse(&shared.with_inputs(&[xs]));
    assert_eq!(table.project(Pair::A).buffer(), [1.; 5]);
    assert_eq!(table.project(Pair::B).buffer(), [1.; 5]);
}

#[test]
fn empty_bake_retains_each_plane_extent() {
    let empty = Lattice::frame(0, 3).bake(&axes());
    for field in [Pair::A, Pair::B] {
        let plane = empty.project(field);
        assert_eq!((plane.width(), plane.height()), (0, 3));
        assert!(plane.buffer().is_empty());
    }
}

#[test]
#[should_panic(expected = "different program")]
fn foreign_blocks_are_refused_even_when_the_arity_agrees() {
    let grid = Lattice::index(4);
    let other = grid.compile(&sides(1., 2.));
    let _bound = grid.compile(&sides(3., 4.)).with_uniforms(&other.block());
}

#[test]
#[should_panic(expected = "different extent")]
fn a_prepared_record_has_one_extent() {
    let program = Lattice::index(4).compile(&axes());
    let _table = Lattice::index(5).collapse(&program);
}

#[test]
#[should_panic(expected = "CPU output `b`: missing discrete arguments")]
fn missing_inputs_name_the_field_before_collapse() {
    let grid = Lattice::index(4);
    let open = pixelflow_core::DiscreteParam::new(grid.extent);
    let _table = grid.bake(&axes().at([Kernel::from(1.), Kernel::from(open.nearest())]));
}

#[test]
fn projections_keep_the_chain_rule_and_fold_scope() {
    let grid = Lattice::index(4);
    assert_eq!(grid.bake(&derivative()).buffer(), &[0., 8., 16., 24.]);
    assert_eq!(grid.bake(&along_track()).buffer(), &[3., 6., 9., 12.]);
}

#[test]
fn warping_a_choice_moves_its_mask_and_both_fields_together() {
    // The literal lists fields in reverse order. The parameter follows declaration order.
    let k = masked(Pair { a: 4., b: 5. });
    assert_eq!(Lattice::index(4).bake(&k).buffer(), &[54., 54., 21., 30.]);
}
