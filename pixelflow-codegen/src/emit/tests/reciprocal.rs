//! Reciprocal precision through the native x86 emitter.
use super::*;

/// A shared denominator may turn several ordinary divisions into
/// products. Check the actual implementation on each x86 CI tier.
#[test]
fn reciprocal_instructions_preserve_full_precision_on_x86() {
    for op in [OpKind::Recip, OpKind::Rsqrt] {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let root = arena.push_unary(op, x);
        let program = compile(&arena, root, POINT).expect("compile reciprocal");
        for x in [0.0f32, 0.25, 3.0, 4.0, 17.0, 256.0, f32::INFINITY] {
            let expected = if op == OpKind::Rsqrt { x.sqrt() } else { x };
            let result = eval_point(&program.code, x, 0.0);
            assert_eq!(result.to_bits(), expected.recip().to_bits(), "{op:?}({x})");
        }
        let negative = arena.push_unary(OpKind::Neg, x);
        let root = arena.push_unary(op, negative);
        assert_eq!(run1(&arena, root, 0.0), f32::NEG_INFINITY);
        let negative = run1(&arena, root, 4.0);
        if op == OpKind::Recip {
            assert_eq!(negative, -0.25);
        } else {
            assert!(negative.is_nan());
        }
    }
}
