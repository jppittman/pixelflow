//! Enums and the `match` that covers one
//! (docs/language/2026-09-25-the-language-is-kernel.md §1.3).
#![deny(warnings)]

use pixelflow_compiler::{kernel, kernel_raw};
use pixelflow_core::{Kernel, Lattice, WrongArguments};

kernel! {
    /// What a blow is made of.
    #[derive(Default)]
    pub enum Element {
        /// Burns.
        #[default]
        Fire,
        Frost,
        Storm,
    }
    pub struct Heat(f32 in 0.0..=1.0);
    pub struct Blow { pub element: Element, pub reach: f32 }
    pub struct Tint { pub red: f32, pub blue: f32 }

    /// Private to the block, and named nowhere on the host.
    enum Side { Near, Far }

    fn glow(e: Element) -> f32 {
        match e {
            Element::Fire => 1.0,
            Element::Frost => 0.5,
            Element::Storm => 0.25,
        }
    }
    fn heat(e: Element) -> Heat {
        match e { Element::Fire => 1.0, _ => Heat::clamp(glow(e) * 0.5) }
    }
    fn thawed(e: Element) -> Element {
        match e { Element::Frost | Element::Storm => Element::Fire, Element::Fire => e }
    }
    fn side(x: f32) -> Side { if x < 0.0 { Side::Near } else { Side::Far } }

    pub fn lit(element: Element) -> f32 { glow(element) * X }
    pub fn warmed(element: Element) -> f32 { heat(element) + glow(thawed(element)) }
    pub fn struck(blow: Blow) -> f32 { glow(blow.element) * blow.reach + X }
    pub fn built() -> f32 {
        let blow = Blow { element: Element::Frost, reach: X };
        glow(blow.element) * blow.reach
    }
    /// A different variant at each sample, read at another.
    pub fn across() -> f32 {
        let here = side(X);
        let there = here.at(X - 2.0, Y);
        let tens = match there { Side::Near => 10.0, Side::Far => 20.0 };
        tens + match here { Side::Near => 1.0, Side::Far => 2.0 }
    }
    pub fn tinted(element: Element) -> Tint {
        match element {
            Element::Fire => Tint { red: X, blue: 0.0 },
            Element::Frost | Element::Storm => {
                let cold = X + 1.0;
                Tint { red: 0.0, blue: cold }
            }
        }
    }
    pub fn masked(element: Element) -> f32 {
        let frozen = match element { Element::Frost => X < 1.0, _ => X < 0.0 };
        if frozen { 1.0 } else { 0.0 }
    }
    pub fn through(k: impl Fn(f32, f32) -> f32, element: Element) -> f32 {
        match element { Element::Fire => k(X, Y), _ => 0.0 }
    }
    pub fn Packed(level: f32) -> u32 {
        match side(level) { Side::Near => 3, Side::Far => 5 }
    }
    pub fn sloped(element: Element) -> f32 {
        DX(match element { Element::Fire => X * 3.0, _ => X * X })
    }
}

const EVERY: [Element; 3] = [Element::Fire, Element::Frost, Element::Storm];

fn at(kernel: &Kernel, x: f32) -> f32 {
    Lattice::eval_at(kernel, x, 0.0)
}

#[test]
fn a_match_gives_each_variant_its_value() {
    for (element, glow) in EVERY.into_iter().zip([1.0, 0.5, 0.25]) {
        assert_eq!(at(&lit(element), 4.0), 4.0 * glow, "{element:?}");
    }
    let warm = EVERY.map(|element| at(&warmed(element), 0.0));
    assert_eq!(warm, [2.0, 1.25, 1.125]);
    let sloped = EVERY.map(|element| at(&sloped(element), 5.0));
    assert_eq!(sloped, [3.0, 10.0, 10.0]);
    let masked = EVERY.map(|element| at(&masked(element), 0.5));
    assert_eq!(masked, [0.0, 1.0, 0.0]);
    let through = EVERY.map(|element| at(&through(Kernel::x(), element), 7.0));
    assert_eq!(through, [7.0, 0.0, 0.0]);
}

#[test]
fn a_record_holds_one_and_a_match_gives_one() {
    let blow = Blow {
        element: Element::Storm,
        reach: 8.0,
    };
    assert_eq!(at(&struck(blow), 1.0), 3.0);
    assert_eq!(at(&built(), 6.0), 3.0);
    for (element, tint) in EVERY.into_iter().zip([[4.0, 0.0], [0.0, 5.0], [0.0, 5.0]]) {
        let kernel = tinted(element);
        let planes = [Tint::RED, Tint::BLUE].map(|plane| at(&kernel.project(plane), 4.0));
        assert_eq!(planes, tint, "{element:?}");
    }
}

#[test]
fn a_variant_varies_across_the_samples() {
    let drawn = [-1.0, 1.0, 3.0].map(|x| at(&across(), x));
    assert_eq!(drawn, [11.0, 12.0, 22.0]);
    let word = Packed().at([Kernel::x()]).into_kernel();
    let bits = |x: f32| at(&word, x).to_bits();
    assert_eq!([bits(-1.0), bits(1.0)], [3, 5]);
}

#[test]
fn the_host_enum_is_an_ordinary_one() {
    assert_eq!(Element::default(), Element::Fire);
    let seen: std::collections::HashSet<_> = EVERY.into_iter().collect();
    assert_eq!(seen.len(), 3);
}

#[test]
fn a_program_is_rebound_to_another_variant() {
    let shifted = lit(Element::Fire).at([Kernel::constant(8.0), Kernel::constant(0.0)]);
    let program = pixelflow_core::Lattice::new([1, 1]).compile(&shifted);
    let mut block = program.block();
    for (element, glow) in EVERY.into_iter().zip([1.0, 0.5, 0.25]) {
        LitArgs { element }.write_into(&mut block).expect("its own");
        let drawn = program.with_uniforms(&block).eval();
        assert_eq!(drawn, 8.0 * glow, "{element:?}");
    }
}

/// A write by position is a number, and only a variant's place is taken.
#[test]
fn a_number_that_is_no_variant_is_refused() {
    let blow = Blow {
        element: Element::Fire,
        reach: 1.0,
    };
    let program = Lattice::index(1).compile(&struck(blow));
    let mut block = program.block();
    for no_variant in [0.5, 3.0, -1.0, f32::NAN] {
        let refusal = block.set_declared([no_variant, 1.0]).expect_err("none");
        assert!(matches!(refusal, WrongArguments::Inadmissible(_)));
        let refusal = refusal.to_string();
        assert!(
            refusal.contains("for `struck.blow.element`, which is a whole number in 0..=2"),
            "{refusal}"
        );
        assert_eq!(block.values(), program.block().values(), "nothing written");
    }
    block.set_declared([2.0, 1.0]).expect("`Storm`");
}

/// Unoptimized at expansion, and declared where it is used, with raw names.
#[test]
fn an_enum_can_be_declared_in_a_function() {
    kernel_raw! {
        #[deprecated]
        #[doc(hidden)]
        enum Old {
            #[deprecated]
            Kept,
        }
        enum Gait { r#Self_, r#Walk, Run }
        pub fn pace(gait: Gait) -> f32 {
            match (gait) { | Gait::Walk => 1.0, (Gait::Run) => 2.0, Gait::Self_ => 0.0 }
        }
    }
    assert_eq!(at(&pace(Gait::Self_), 0.0), 0.0);
    assert_eq!(at(&pace(Gait::Walk), 0.0), 1.0);
    assert_eq!(at(&pace(Gait::Run), 0.0), 2.0);
}
