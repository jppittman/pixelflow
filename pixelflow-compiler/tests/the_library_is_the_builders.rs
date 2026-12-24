//! What the IR defines, `kernel!` builds through, and so does the builder:
//! a library method or a derivative written in the syntax is the one
//! `Kernel`'s method builds — the same arena, by
//! `Term::canonical` — because both call
//! `pixelflow_ir::library`'s one definition of it
//! (docs/language/2026-09-25-the-language-is-kernel.md §1.1, B5).
//!
//! `fract`, `hypot` and `clamp` are library, not primitives; `DX`, `DY`
//! and the Hessian family are `Dwrt` chains, one per axis. Each is written
//! once, in `pixelflow_ir::library`; a copy is a future divergence
//! (AGENTS.md). `kernel_raw!` keeps the lowered
//! shape, so each comparison is the front end's word and not the
//! optimizer's. `fold_is_kernel_over.rs` pins the folds the same way.

use pixelflow_compiler::kernel_raw;
use pixelflow_core::Kernel;

#[path = "common/program.rs"]
mod program;
use program::assert_same_program;

fn k(value: f32) -> Kernel {
    Kernel::constant(value)
}

#[test]
fn fract_is_kernel_fract() {
    let written = kernel_raw!(|| (X * 0.25).fract());
    let built = Kernel::x().mul(&k(0.25)).fract();
    assert_same_program(&written, &built);
}

#[test]
fn hypot_is_kernel_hypot() {
    let written = kernel_raw!(|| (X - 3.0).hypot(Y * 0.5));
    let built = Kernel::x().sub(&k(3.0)).hypot(&Kernel::y().mul(&k(0.5)));
    assert_same_program(&written, &built);
}

/// A bound read from a parameter is a uniform in both: the key numbers a
/// uniform by where it is first read, so one argument in the same place is
/// one program.
#[test]
fn clamp_is_kernel_clamp() {
    let written = kernel_raw!(|lo: f32| X.clamp(lo, Y * 2.0))(0.25);
    let lo = pixelflow_ir::Uniform::new(0.25).kernel();
    let built = Kernel::x().clamp(&lo, &Kernel::y().mul(&k(2.0)));
    assert_same_program(&written, &built);
}

/// `V(e)` is `e`: every arena expression is already a value.
#[test]
fn v_is_the_value() {
    let written = kernel_raw!(|| V(X * Y));
    let built = Kernel::x().mul(&Kernel::y());
    assert_same_program(&written, &built);
}

#[test]
fn dx_is_kernel_dx() {
    let written = kernel_raw!(|| DX(X * X * Y));
    let built = Kernel::x().mul(&Kernel::x()).mul(&Kernel::y()).dx();
    assert_same_program(&written, &built);
}

#[test]
fn dy_is_kernel_dy() {
    let written = kernel_raw!(|| DY(X * X * Y));
    let built = Kernel::x().mul(&Kernel::x()).mul(&Kernel::y()).dy();
    assert_same_program(&written, &built);
}

/// The Hessian family is the derivative taken twice, innermost first:
/// `DXY(e)` is `e.dx().dy()`, not `e.dy().dx()` — the same function, and a
/// different term.
#[test]
fn the_hessian_is_the_derivative_twice() {
    let e = || {
        Kernel::x()
            .mul(&Kernel::x())
            .mul(&Kernel::y())
            .mul(&Kernel::y())
    };
    assert_same_program(&kernel_raw!(|| DXX(X * X * Y * Y)), &e().dx().dx());
    assert_same_program(&kernel_raw!(|| DXY(X * X * Y * Y)), &e().dx().dy());
    assert_same_program(&kernel_raw!(|| DYY(X * X * Y * Y)), &e().dy().dy());

    let written = kernel_raw!(|| DXY(X * X * Y * Y));
    let swapped = e().dy().dx();
    assert_ne!(
        written.term().canonical().key,
        swapped.term().canonical().key,
        "DXY differentiates by X first"
    );
}

/// `Kernel::dwrt` by axis index is `dx`/`dy`: one numbering of the axes.
#[test]
fn dwrt_by_index_is_dx_and_dy() {
    let e = Kernel::x().mul(&Kernel::y()).sin();
    assert_same_program(&e.dwrt(0), &e.dx());
    assert_same_program(&e.dwrt(1), &e.dy());
}

kernel_raw! {
    /// A library method in a helper.
    fn radius(x: f32, y: f32) -> f32 {
        x.hypot(y)
    }

    /// Its derivative, through two more library methods.
    pub fn slope() -> f32 {
        DX(radius(X - 8.0, Y).clamp(1.0, 5.0).fract())
    }
}

/// The definitions compose as terms: a derivative of a library method, in
/// a helper, is the builder's derivative of its method.
#[test]
fn a_derivative_of_a_library_method_in_a_helper_is_the_builders() {
    let built = Kernel::x()
        .sub(&k(8.0))
        .hypot(&Kernel::y())
        .clamp(&k(1.0), &k(5.0))
        .fract()
        .dx();
    assert_same_program(&slope(), &built);
}
