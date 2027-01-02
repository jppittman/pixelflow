//! Entries remain fields when named inside the block. Only the outer
//! signature declares uniforms, even across several calls and placements.
use pixelflow_core::{Kernel, Lattice};

macro_rules! suite {
    ($compiler:ident) => {
        pixelflow_compiler::$compiler! {
            pub struct Sample { pub volume: f32, pub fill: f32 }

            pub fn settings(current: f32) -> Sample {
                let control = slider(current);
                let dial = control.at(X.atan2(-Y) * 0.5, X.hypot(Y) - 1.);
                (X < 0.).select(control.at(X + 2., Y), dial.at(X - 2., Y))
            }

            pub fn slider(current: f32) -> Sample {
                let u = ((X + 1.) * 0.5).clamp(0., 1.);
                Sample { volume: u, fill: ((u <= current) & (Y.abs() <= 0.25)).select(1., 0.) }
            }

            pub fn brightness(f: impl Fn(f32, f32) -> f32) -> f32 { f(X, Y) + X }
            pub fn mirrored(f: impl Fn(f32, f32) -> f32) -> f32 { brightness(f).at(-X, Y) }

            pub fn total(n: usize) -> f32 { (0..n).map(|i| X + i as f32).sum() }
            pub fn twice(n: usize) -> f32 { total(n) + total(2) }

            pub fn twice_x() -> f32 { X * 2. }
            pub fn product(gain: f32) -> f32 { gain * X }
            pub fn warped_argument() -> f32 { product(twice_x()).at(X + 1., Y) }
        }

        #[test]
        fn a_line_and_a_dial_share_one_binding_and_keep_their_local_coordinates() {
            let grid = Lattice::index(5);
            let line = settings(0.25).at([Kernel::from(Kernel::x().sub(&2.0.into())), Kernel::from(-1.)]);
            let prepared = grid.compile(&line);
            assert_eq!(prepared.uniforms().len(), 1);
            let before = grid.collapse(&prepared);
            assert_eq!(before.project(Sample::VOLUME).buffer()[0], 0.5);
            assert_eq!(before.project(Sample::VOLUME).buffer()[4], 0.5);
            assert_eq!(before.project(Sample::FILL).buffer()[4], 0.);
            let mut block = prepared.block();
            SettingsArgs { current: 0.75 }
                .write_into(&mut block)
                .expect("outer binding");
            let after = grid.collapse(&prepared.with_uniforms(&block));
            assert_eq!(after.project(Sample::FILL).buffer()[4], 1.);
            assert_eq!(after.project(Sample::FILL).buffer()[0], 0.);
            let original = slider(0.75);
            assert_eq!(grid.bake(&original.project(Sample::FILL)).buffer()[0], 1.);
        }

        #[test]
        fn staged_fields_and_count_arguments_reach_the_same_inliner() {
            let grid = Lattice::index(3);
            assert_eq!(grid.bake(&mirrored(Kernel::x())).buffer(), [0., -2., -4.]);
            assert_eq!(grid.bake(&twice(3)).buffer(), [4., 9., 14.]);
            assert_eq!(grid.bake(&warped_argument()).buffer(), [2., 8., 18.]);
        }
    };
}

pub mod raw {
    use super::*;
    suite!(kernel_raw);
}
pub mod optimized {
    use super::*;
    suite!(kernel);
}
