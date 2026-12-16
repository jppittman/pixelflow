//! A track owns its local coordinates. Place and choose the entire contact,
//! then project one output for the existing scalar compiler.

use pixelflow_compiler::kernel_raw;
use pixelflow_core::{Kernel, Lattice};

mod common;
use common::assert_same_program;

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
}

#[test]
fn projection_keeps_exactly_the_scalar_dependencies_before_optimization() {
    let volume = kernel_raw!(|| (X.clamp(-1.0, 1.0) + 1.0) * 0.5);
    let distance = kernel_raw!(|| {
        let dx = X - X.clamp(-1.0, 1.0);
        (dx * dx + Y * Y).sqrt()
    });
    let upper_x = Kernel::constant(2.).sub(&Kernel::x());
    let lower_x = Kernel::x().sub(&Kernel::constant(2.));
    let upper_y = Kernel::y().sub(&Kernel::constant(1.));
    let lower_y = Kernel::y().sub(&Kernel::constant(3.));
    assert_same_program(&raw::volume(), &volume.at(&upper_x, 0.0));
    let mask = distance
        .at(&upper_x, &upper_y)
        .le(&distance.at(&lower_x, &lower_y));
    let expected = mask.select(volume.at(&upper_x, &upper_y), volume.at(&lower_x, &lower_y));
    assert_same_program(&raw::requested_volume(), &expected);
    assert_same_program(&raw::staged(Kernel::x()), &expected);
}

kernel_raw! {
    pub struct Pair { pub a: f32, pub b: f32 }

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
