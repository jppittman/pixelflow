//! Distinct types of number: `struct Pulse(f32 in 1.0..=2.0);`
//! (docs/language/2026-09-25-the-language-is-kernel.md §1.3).
#![deny(warnings)]

use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice, WrongArguments};

kernel! {
    const REST: f32 = 1.0;

    /// How far a heartbeat swells.
    pub struct Pulse(f32 in REST..=REST + 1.0);
    /// A signed lean.
    pub struct Lean(f32 in -0.5..=0.5);
    /// Points above the ground.
    pub struct Height(f32);

    pub struct Pose { pub pulse: Pulse, pub height: Height, pub glow: f32 }

    fn swollen(radius: f32, pulse: Pulse) -> f32 { radius * pulse }
    fn settle(pulse: Pulse) -> Pulse { Pulse::clamp(pulse * 0.5) }

    /// Reads one of each as the number it is.
    pub fn body(pulse: Pulse, lean: Lean, height: Height) -> f32 {
        swollen(X, pulse) + lean * 10.0 + height
    }
    pub fn posed(pose: Pose) -> f32 { pose.pulse * pose.glow + pose.height + X }
    pub fn settled(pulse: Pulse) -> f32 { settle(pulse) }
    pub fn quieted(pulse: Pulse) -> Pulse { settle(pulse) }
    pub fn scaled(k: impl Fn(f32, f32) -> f32) -> Pulse { Pulse::clamp(k(X,Y)) }
    pub fn held(level: f32) -> f32 { Pulse::clamp(level) }
    /// Numbers known at expansion are checked there.
    pub fn known() -> f32 {
        let steady: Pulse = 1.5;
        let raised: Height = Height(X + 1.0);
        swollen(2.0, steady) + swollen(2.0, REST) + raised
    }
    pub fn beside(k: impl Fn(f32, f32) -> f32, pulse: Pulse) -> f32 { k(X, Y) * pulse }
    /// A parameter may have any name, the binding's own included.
    pub fn named(block: Pulse, values: f32) -> f32 { block + values }
}

fn at(kernel: &Kernel, x: f32) -> f32 {
    Lattice::eval_at(kernel, x, 0.0)
}

#[test]
fn a_number_type_reads_as_its_number() {
    let kernel = body(Pulse::of(2.0), Lean::of(-0.5), Height::of(100.0));
    assert_eq!(at(&kernel, 3.0), 101.0);
    let pose = Pose {
        pulse: Pulse::of(1.5),
        height: Height::of(1.0),
        glow: 4.0,
    };
    assert_eq!(at(&posed(pose), 0.0), 7.0);
    assert_eq!(at(&beside(Kernel::x(), Pulse::of(2.0)), 3.0), 6.0);
    assert_eq!(at(&known(), 0.0), 2.0 * 1.5 + 2.0 + 1.0);
}

#[test]
fn a_clamp_in_a_body_holds_the_range() {
    for (level, held_at) in [(-7.0, 1.0), (1.25, 1.25), (9.0, 2.0)] {
        assert_eq!(at(&held(level), 0.0), held_at);
    }
    assert_eq!(at(&settled(Pulse::of(2.0)), 0.0), 1.0);
    let ordinary: Kernel<Pulse> = quieted(Pulse::of(2.0)).by_ref().linked();
    let staged: Kernel<Pulse> = scaled(Kernel::x()).by_ref().linked();
    assert_eq!(at(&ordinary.real(), 0.0), 1.0);
    assert_eq!(at(&staged.real(), 5.0), 2.0);
    let _ = Lattice::new([1, 1]).compile(&ordinary);
}

#[test]
fn a_value_outside_the_range_never_becomes_one() {
    assert_eq!(Pulse::try_from(1.0).map(Pulse::get), Ok(1.0));
    assert_eq!(Pulse::try_from(2.0).map(Pulse::get), Ok(2.0));
    for outside in [0.999, 2.001, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let refusal = Pulse::try_from(outside).expect_err("outside");
        assert!(
            refusal
                .to_string()
                .contains("not a `Pulse`, which is in 1..=2")
        );
    }
    assert!(Height::try_from(-1e30).is_ok());
    for outside in [f32::NAN, f32::INFINITY] {
        let refusal = Height::try_from(outside).expect_err("not finite");
        assert!(refusal.to_string().contains("which is a finite number"));
    }
    assert_eq!((Pulse::MIN, Pulse::MAX), (1.0, 2.0));
    assert_eq!(Pulse::clamp(f32::INFINITY), Pulse::of(2.0));
    assert_eq!(f32::from(Lean::clamp(-3.0)), -0.5);
}

/// Checked when the crate compiles.
const RESTING: Pulse = Pulse::of(1.0);

#[test]
#[should_panic(expected = "not a `Pulse`, which is in 1..=2")]
fn of_refuses_loudly() {
    assert_eq!(RESTING.get(), 1.0);
    let _pulse = Pulse::of(3.0);
}

#[test]
#[should_panic(expected = "NaN is not a `Pulse`")]
fn nothing_is_nearest_to_nan() {
    let _pulse = Pulse::clamp(f32::NAN);
}

#[test]
fn args_carry_the_types_and_rebind() {
    let program = pixelflow_core::Lattice::new([1, 1]).compile(&named(Pulse::of(1.0), 0.0));
    let mut block = program.block();
    NamedArgs {
        block: Pulse::of(2.0),
        values: 5.0,
    }
    .write_into(&mut block)
    .expect("its own");
    assert_eq!(program.with_uniforms(&block).eval(), 7.0);
}

/// A plain `f32` has every finite value and no other.
#[test]
fn a_plain_argument_that_is_not_finite_is_refused_by_name() {
    let grid = Lattice::index(1);
    let program = grid.compile(&named(Pulse::of(1.0), 0.0));
    let mut block = program.block();
    for value in [f32::NAN, f32::INFINITY] {
        let refusal = NamedArgs {
            block: Pulse::of(2.0),
            values: value,
        }
        .write_into(&mut block)
        .expect_err("not a number to draw with");
        assert!(matches!(refusal, WrongArguments::Inadmissible(_)));
        assert!(refusal.to_string().contains("`named.values`"), "{refusal}");
        assert_eq!(block.values(), program.block().values(), "nothing written");
    }
}

#[test]
#[should_panic(expected = "NaN supplied for `named.values`")]
fn a_call_with_nan_is_refused_by_name() {
    let _kernel = named(Pulse::of(1.0), f32::NAN);
}

/// A block inside a function declares its types there.
#[test]
fn a_number_type_can_be_declared_in_a_function() {
    kernel! {
        struct Share(f32 in 0.0..=1.0);
        // The share remains normalized. The output budget is one binary32
        // ULP at the largest possible output, 8.
        pub fn shared(share: { s in Real | 0 <= s and s <= 1 }) -> Real
        where abs_error <= 1 / 1048576 {
            share * 8.0
        }
    }
    for (share, expected) in [(0.0, 0.0), (0.25, 2.0), (1.0, 8.0)] {
        assert_eq!(at(&shared(Share::of(share).get()), 0.0), expected);
    }
}

/// A write by position is held to the ranges too, in a record's field and
/// beside a kernel, where no `Args` record is.
#[test]
fn a_write_by_position_is_held_to_the_range() {
    let pose = Pose {
        pulse: Pulse::of(1.5),
        height: Height::of(1.0),
        glow: 4.0,
    };
    let program = pixelflow_core::Lattice::new([1, 1]).compile(&posed(pose));
    let mut block = program.block();
    let refusal = block.set_declared([9.0, 0.0, 0.0]).expect_err("no `Pulse`");
    assert!(matches!(refusal, WrongArguments::Inadmissible(_)));
    assert!(
        refusal
            .to_string()
            .contains("9 supplied for `posed.pose.pulse`, which is in 1..=2"),
        "{refusal}"
    );
    block.set_declared([2.0, -9.0, 9.0]).expect("each its own");

    let program = pixelflow_core::Lattice::new([1, 1]).compile(&beside(Kernel::x(), Pulse::of(2.0)));
    let refusal = program.block().set_declared([0.5]);
    assert!(matches!(refusal, Err(WrongArguments::Inadmissible(_))));
}

/// Another block's `Pulse` is another type, even where this one is in scope.
mod another_block {
    use super::*;

    kernel! {
        struct Pulse(f32 in 60.0..=180.0);
        pub fn rate(pulse: { p in Real | 60 <= p and p <= 180 }) -> Real
        where abs_error <= 0 {
            pulse
        }
    }

    #[test]
    fn two_blocks_may_use_one_name() {
        for rate_value in [60.0, 72.0, 180.0] {
            assert_eq!(at(&rate(Pulse::of(rate_value).get()), 0.0), rate_value);
        }
        assert_eq!(super::Pulse::MAX, 2.0);
    }
}

/// The expansion binds no name a type could have.
#[expect(non_camel_case_types, reason = "the lowercase names are the test")]
mod lowercase {
    use super::*;

    kernel! {
        struct value(f32 in 0.0..=1.0);
        struct number(f32);
        pub fn both(a: value, b: number) -> f32 { a + b }
    }

    #[test]
    fn a_type_may_be_called_value() {
        assert_eq!(at(&both(value::of(0.5), number::of(2.0)), 0.0), 2.5);
    }
}

mod result_contract {
    use super::*;
    kernel! {
        pub type Channel = { v in Real | 0 <= v and v <= 1 };
        pub type Byte = { v in Count | 0 <= v and v <= 255 };
        pub fn unit(x: Channel) -> Channel where abs_error <= 0 { x }
        pub fn byte(x: Byte) -> Byte where abs_error <= 0 { x as f32 }
        pub fn widened(x: Channel) -> Real where abs_error <= 0 { x }
    }

    #[test]
    fn named_results_survive_pullback_selection_and_linking() {
        let channel: Kernel<Channel> = unit(Channel::of(0.5));
        let pulled: Kernel<Channel> = channel.by_ref().at([Kernel::y(), Kernel::x()]);
        let other = unit(Channel::of(0.25));
        let selected: Kernel<Channel> = Kernel::x().lt(&Kernel::constant(1.)).select(pulled, other);
        let linked: Kernel<Channel> = selected.linked();
        let grid = Lattice::frame(2, 1);
        let field = grid.compile(&linked);
        assert_eq!(grid.collapse(&field).buffer(), &[0.5, 0.25]);
        let count: Kernel<Byte> = byte(Byte::of(255)).by_ref().linked();
        assert_eq!(grid.bake(&count).buffer(), &[255., 255.]);
    }

    #[test]
    fn result_bounds_participate_in_link_identity() {
        let x = Channel::of(0.5);
        let bounded = unit(x);
        let widened = widened(x);
        assert_ne!(
            bounded.link_signature().expanded.key,
            widened.link_signature().expanded.key
        );
    }
}
