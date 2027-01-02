//! Word functions bind fields at their call site.
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Lattice};

kernel! {
    fn pair(lo: u32, hi: u32) -> u32 {
        lo | (hi << 8)
    }

    pub fn Choose(x: f32, y: f32, threshold: f32) -> u32 {
        let a = x.trunc_to_int();
        let b = y.trunc_to_int();
        if x < threshold { pair(a, b) } else { pair(b, a) }
    }
}

#[test]
fn word_choice_keeps_the_callers_uniform_and_coordinates() {
    let threshold = Kernel::input(5.0);
    let packed = Choose()
        .at([Kernel::x(), Kernel::y(), threshold.clone()])
        .into_kernel();
    assert_eq!(packed.uniforms().len(), 1);
    assert_eq!(packed.uniforms()[0].id, threshold.uniforms()[0].id);
    let image = Lattice::frame(17, 3).bake(&packed);
    for (i, value) in image.buffer().iter().enumerate() {
        let (x, y) = ((i % 17) as u32, (i / 17) as u32);
        let expected = if x < 5 { x | (y << 8) } else { y | (x << 8) };
        assert_eq!(value.to_bits(), expected);
    }
}

kernel! {
    pub fn LiteralWord(x:f32)->u32 {
        let full=0xff000001;
        if x < 1. { full } else { 0x80000000 | x.trunc_to_int() }
    }
}

#[test]
fn exact_word_literals() {
    let image = Lattice::frame(3, 1).bake(&LiteralWord().at([Kernel::x()]).into_kernel());
    assert_eq!(
        image
            .buffer()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        [0xff000001, 0x80000001, 0x80000002]
    );
}

kernel! {
    pub fn signed_product() -> f32 {
        X.trunc_to_int().wrapping_mul(0xffffffff).wrapping_add(1).int_to_float()
    }
    pub fn address() -> f32 {
        (X.floor().trunc_to_int().wrapping_add(1) & 255).int_to_float()
    }
}

#[test]
fn cyclic_words_return_to_values_after_the_last_word_operation() {
    use pixelflow_core::{Kernel};
    let ux = Kernel::input(0.0);
    let signed = pixelflow_core::Lattice::new([1, 1]).compile(&signed_product().at([ux.clone(), Kernel::y()]));
    let address = pixelflow_core::Lattice::new([1, 1]).compile(&address().at([ux.clone(), Kernel::y()]));
    let mut sb = signed.block();
    let mut ab = address.block();
    for n in -1024_i32..=1024 {
        let x = n as f32 + 0.75;
        sb.set(&ux, x).unwrap();
        ab.set(&ux, x).unwrap();
        assert_eq!(signed.with_uniforms(&sb).eval(), 1. - x.trunc());
        assert_eq!(
            address.with_uniforms(&ab).eval(),
            (n + 1).rem_euclid(256) as f32
        );
    }
}
