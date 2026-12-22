//! `with <coords> { <body> }` is lexical ambient-coordinate scoping (Reader `local`
//! over `(X, Y)`).
//!
//! Unlike `.at(u, v)`, which warps every coordinate inside an already-constructed
//! field value (dynamic contramap), `with` binds ambient `(X, Y)` lexically for
//! its block:
//!
//! - Outer `let` bindings already hold their lowered terms, so reading them
//!   inside `with` leaves them unwarped.
//! - Direct reads of `X` and `Y` inside `with` — and inside any `pub fn` entry
//!   called from `with` — resolve to the `with` coordinates.
//! - Nested `with` composes outer-then-inner while preserving the outer `with`'s
//!   `let` bindings inside the inner `with`.
//! - `DX`/`DY` inside `with` differentiate the resulting expression with respect
//!   to screen `(X, Y)` (exact chain rule).
//! - Staged `impl Fn(f32, f32) -> f32` kernel parameters receive the active
//!   `(u, v)` coordinates when applied as `k(X, Y)` inside `with`.
//! - Both explicit pairs `with (u, v) { ... }` and 2-`f32`-field records
//!   `with p { ... }` are supported, in both closure and items forms and in
//!   every expression position.

use pixelflow_core::{Kernel, Lattice};

fn eval(k: &Kernel, x: f32, y: f32) -> f32 {
    Lattice::eval_at(k, x, y)
}

macro_rules! suite {
    ($compiler:ident) => {
        pixelflow_compiler::$compiler! {
            pub struct Point2 {
                pub x: f32,
                pub y: f32,
            }

            pub fn radial_sq() -> f32 {
                X * X + Y * Y
            }

            /// 1. Lexical scoping: outer `let` is unwarped while inner `X`, `Y` are bound.
            pub fn lexical_vs_inner() -> f32 {
                let outer_x = X;
                let outer_y = Y;
                let scoped = with (X + 10.0, Y * 2.0) {
                    outer_x + outer_y * 100.0 + X * 10.0 + Y * 1000.0
                };
                // After `with`, `X` and `Y` refer to the original screen coordinates again.
                scoped + X * 0.5 + Y * 0.25
            }

            /// 2. Calling another `pub fn` entry inside `with` inherits `(u, v)`.
            pub fn shifted_radial(cx: f32, cy: f32) -> f32 {
                with (X - cx, Y - cy) {
                    radial_sq()
                }
            }

            /// 3. Nested `with` composes outer-then-inner and preserves outer `with`'s `let`s.
            pub fn nested_with() -> f32 {
                let screen_x = X;
                with (X * 2.0, Y + 1.0) {
                    let mid_x = X;
                    let inner = with (X + 3.0, Y * 4.0) {
                        // screen_x = X
                        // mid_x    = 2*X
                        // X        = 2*X + 3
                        // Y        = (Y + 1) * 4
                        screen_x + mid_x * 10.0 + X * 100.0 + Y * 1000.0
                    };
                    // Outer `with` coordinates (2*X, Y + 1) are restored here.
                    inner + X * 0.5
                }
            }

            /// 4. `with` + `DX`/`DY` chain rule.
            pub fn chain_rule_dx() -> f32 {
                // d/dX ((2X)^2 + 3Y) = 8X
                with (X * 2.0, Y * 3.0) {
                    DX(X * X + Y)
                }
            }

            pub fn chain_rule_dy() -> f32 {
                // d/dY (2X + (3Y)^2) = 18Y
                with (X * 2.0, Y * 3.0) {
                    DY(X + Y * Y)
                }
            }

            pub fn chain_rule_mixed_lexical() -> f32 {
                // outer `orig = X`, inner `X = 2X`, product = 2X^2, d/dX = 4X
                let orig = X;
                with (X * 2.0, Y) {
                    DX(orig * X)
                }
            }

            /// 5. `with` + staged `impl Fn(f32, f32) -> f32` kernel parameter.
            pub fn apply_staged(k: impl Fn(f32, f32) -> f32, dx: f32, dy: f32) -> f32 {
                let unshifted = k(X, Y);
                let shifted = with (X - dx, Y - dy) {
                    k(X, Y)
                };
                shifted - unshifted
            }

            /// 6. `with` with a 2-`f32`-field record (`Point2`).
            pub fn eval_at_point_param(p: Point2) -> f32 {
                with p {
                    X * 2.0 + Y * 3.0
                }
            }

            pub fn shift_point(dx: f32, dy: f32) -> Point2 {
                Point2 {
                    x: X + dx,
                    y: Y + dy,
                }
            }

            pub fn eval_at_computed_point(dx: f32, dy: f32) -> f32 {
                with shift_point(dx, dy) {
                    radial_sq()
                }
            }

            /// 7. `with` inside a `Reduce` fold, and a `Reduce` fold inside `with`.
            pub fn with_inside_fold(n: usize) -> f32 {
                (0..n)
                    .map(|i| with (X + i as f32, Y) { radial_sq() })
                    .sum()
            }

            pub fn fold_inside_with() -> f32 {
                with (X * 2.0, Y + 1.0) {
                    (0..3).map(|i| X + Y + i as f32).sum()
                }
            }

            /// 8. `with` returning a record, `bool`, inside `if`/`else`, and method chaining.
            pub fn with_returning_record(dx: f32, dy: f32) -> Point2 {
                with (X + dx, Y + dy) {
                    Point2 { x: X, y: Y }
                }
            }

            pub fn with_returning_bool_and_if() -> f32 {
                if with (X + 5.0, Y) { X > Y } {
                    with (X * 2.0, Y) { X }.clamp(0.0, 10.0)
                } else {
                    with (X, Y * 2.0) { Y } + 1.0
                }
            }
        }

        #[test]
        fn lexical_scoping_does_not_warp_outer_lets_and_restores_coordinates() {
            let k = lexical_vs_inner();
            let (x, y) = (3.0, 5.0);
            let expected =
                x + y * 100.0 + (x + 10.0) * 10.0 + (y * 2.0) * 1000.0 + x * 0.5 + y * 0.25;
            assert_eq!(eval(&k, x, y), expected);
        }

        #[test]
        fn calling_another_entry_inside_with_inherits_coordinates() {
            let k = shifted_radial(1.0, 2.0);
            let (x, y) = (4.0, 6.0);
            assert_eq!(eval(&k, x, y), (x - 1.0).powi(2) + (y - 2.0).powi(2));
        }

        #[test]
        fn nested_with_composes_and_preserves_outer_with_lets() {
            let k = nested_with();
            let (x, y) = (3.0, 5.0);
            let mid_x = x * 2.0;
            let inner_x = mid_x + 3.0;
            let inner_y = (y + 1.0) * 4.0;
            let expected = x + mid_x * 10.0 + inner_x * 100.0 + inner_y * 1000.0 + mid_x * 0.5;
            assert_eq!(eval(&k, x, y), expected);
        }

        #[test]
        fn derivatives_inside_with_follow_the_chain_rule() {
            assert_eq!(eval(&chain_rule_dx(), 3.0, 5.0), 24.0); // 8 * 3
            assert_eq!(eval(&chain_rule_dy(), 3.0, 5.0), 90.0); // 18 * 5
            assert_eq!(eval(&chain_rule_mixed_lexical(), 3.0, 5.0), 12.0); // 4 * 3
        }

        #[test]
        fn staged_kernel_parameter_receives_with_coordinates() {
            let f = Kernel::x().mul(&Kernel::x()).add(&Kernel::y());
            let (x, y, dx, dy): (f32, f32, f32, f32) = (4.0, 7.0, 1.5, 2.0);
            let expected = ((x - dx).powi(2) + (y - dy)) - (x * x + y);
            assert_eq!(eval(&apply_staged(&f, dx, dy), x, y), expected);
            assert_eq!(eval(&apply_staged(f.by_ref(), dx, dy), x, y), expected);
        }

        #[test]
        fn with_accepts_two_field_records_as_param_and_computed_expression() {
            let k_param = eval_at_point_param(Point2 { x: 4.0, y: 9.0 });
            assert_eq!(eval(&k_param, 100.0, 200.0), 4.0 * 2.0 + 9.0 * 3.0);

            let k_computed = eval_at_computed_point(2.0, -1.0);
            let (x, y) = (3.0, 5.0);
            assert_eq!(eval(&k_computed, x, y), (x + 2.0).powi(2) + (y - 1.0).powi(2));
        }

        #[test]
        fn with_composes_inside_and_around_reduce_folds() {
            let k_in_fold = with_inside_fold(4);
            let (x, y) = (2.0, 3.0);
            let expected: f32 = (0..4).map(|i| (x + i as f32).powi(2) + y * y).sum();
            assert_eq!(eval(&k_in_fold, x, y), expected);

            let k_around_fold = fold_inside_with();
            let expected_around: f32 = (0..3).map(|i| (x * 2.0) + (y + 1.0) + i as f32).sum();
            assert_eq!(eval(&k_around_fold, x, y), expected_around);
        }

        #[test]
        fn with_returns_records_bools_and_works_in_if_and_method_chains() {
            let grid = Lattice::index(3);
            let rec = with_returning_record(10.0, 20.0);
            let xs = grid.bake(&rec.project(Point2::X));
            let ys = grid.bake(&rec.project(Point2::Y));
            assert_eq!(xs.buffer(), [10.0, 11.0, 12.0]);
            assert_eq!(ys.buffer(), [20.0, 20.0, 20.0]);

            let cond = with_returning_bool_and_if();
            // (3 + 5) > 5 is true -> (3 * 2).clamp(0, 10) = 6
            assert_eq!(eval(&cond, 3.0, 5.0), 6.0);
            // (6 + 5) > 5 is true -> (6 * 2).clamp(0, 10) = 10
            assert_eq!(eval(&cond, 6.0, 5.0), 10.0);
            // (1 + 5) > 10 is false -> (10 * 2) + 1 = 21
            assert_eq!(eval(&cond, 1.0, 10.0), 21.0);
        }

        #[test]
        fn closure_form_and_method_chaining_and_simultaneous_swap() {
            let shifted = pixelflow_compiler::$compiler!(|cx: f32| with (X - cx, Y) {
                X * X + Y * Y
            });
            assert_eq!(eval(&shifted(2.0), 5.0, 4.0), 3.0 * 3.0 + 4.0 * 4.0);

            let clamped = pixelflow_compiler::$compiler!(|| with (X - 1.0, Y) { X }.clamp(0.0, 1.0));
            assert_eq!(eval(&clamped, 0.5, 0.0), 0.0);
            assert_eq!(eval(&clamped, 1.25, 0.0), 0.25);
            assert_eq!(eval(&clamped, 5.0, 0.0), 1.0);

            let swapped = pixelflow_compiler::$compiler!(|| with (Y, X) { X - Y });
            assert_eq!(eval(&swapped, 3.0, 5.0), 2.0);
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
