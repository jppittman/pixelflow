//! Build-local linked terms. Slot identities belong to the receiving program.
use alloc::{sync::Arc, vec::Vec};
use pixelflow_ir::{
    ExprArena, ExprData, ExprId, Kernel, LatticeShape, Lit, OpKind,
    arena::{BufferId, UniformId},
    fold::{Binder, Bound, Fold, Monoid},
    kind::OpCode,
};

pub(super) fn word(out: &mut Vec<u8>, n: usize) {
    out.extend(
        u32::try_from(n)
            .expect("scene offset overflow")
            .to_le_bytes(),
    );
}

pub(super) fn write(out: &mut Vec<u8>, a: &ExprArena, root: ExprId) {
    use ExprData::*;
    word(out, a.len());
    let mut position = a.dag().side_table(0usize);
    for (index, node) in a.dag().iter().enumerate() {
        position[node] = index;
        match node.get() {
            Var(x) => out.extend([0, *x]),
            Const(Lit::Real(x)) => {
                out.push(1);
                out.extend(x.to_le_bytes());
            }
            Const(Lit::Mask(x)) => out.extend([2, u8::from(*x)]),
            Const(Lit::Int(x)) => {
                out.push(10);
                out.extend(x.to_le_bytes());
            }
            Buffer(x) => {
                out.push(3);
                word(out, x.0 as usize);
            }
            Uniform(x) => {
                out.push(4);
                word(out, x.0 as usize);
            }
            Op(op) => {
                let arity = node.children().count();
                out.push(match arity {
                    1 => 5,
                    2 => 6,
                    3 => 7,
                    _ => 8,
                });
                out.extend(op.marshal().to_bytes());
                if !(1..=3).contains(&arity) {
                    word(out, arity);
                }
                for child in node.children() {
                    word(out, position[child]);
                }
            }
            Precision(proof) => {
                out.push(11);
                proof.write(out);
                for child in node.children() {
                    word(out, position[child]);
                }
            }
            Reduce(header) => {
                let fold = header.fold();
                let mut children = node.children();
                let body = children.next().expect("reduction body");
                let (Bound::Lit(lo), Bound::Lit(hi)) = header.attach(children) else {
                    panic!("scene export requires static bounds")
                };
                assert_eq!(
                    fold.combine_op(),
                    OpKind::Add,
                    "SIMD requires sum reduction"
                );
                out.extend([9, fold.binder().slot()]);
                for x in [
                    lo,
                    hi,
                    header.known_range().expect("static sum range").stride(),
                ] {
                    word(out, x as usize);
                }
                word(out, position[body]);
            }
            other => panic!("unsupported linked scene node {other:?}"),
        }
    }
    word(out, position[a.at(root)]);
}

pub(super) fn byte(b: &mut &[u8]) -> u8 {
    *b.split_off_first().expect("short scene")
}
pub(super) fn number(b: &mut &[u8]) -> u32 {
    u32::from_le_bytes(
        b.split_off(..4)
            .expect("short scene word")
            .try_into()
            .unwrap(),
    )
}
pub(super) fn op(b: &mut &[u8]) -> OpKind {
    OpKind::unmarshal(OpCode::from_bytes([byte(b)])).expect("unknown scene opcode")
}

pub(super) fn read(input: &mut &[u8], a: ExprArena) -> Kernel {
    let (a, root) = read_arena(input, a);
    Kernel::from_parts(a, root)
}

pub(super) fn read_arena(input: &mut &[u8], mut a: ExprArena) -> (ExprArena, ExprId) {
    let n = number(input) as usize;
    assert!(n <= input.len(), "truncated term");
    let mut ids: Vec<ExprId> = Vec::with_capacity(n);
    for _ in 0..n {
        let id = |b: &mut &[u8]| ids[number(b) as usize];
        let x = match byte(input) {
            0 => a.push_var(byte(input)),
            1 => a.push_const(f32::from_bits(number(input))),
            2 => a.push_lit(Lit::Mask(match byte(input) {
                0 => false,
                1 => true,
                _ => panic!("invalid mask"),
            })),
            3 => a.push_buffer(BufferId(
                number(input).try_into().expect("invalid buffer slot"),
            )),
            4 => a.push_uniform(UniformId(number(input).into())),
            5 => a.push_unary(op(input), id(input)),
            6 => a.push_binary(op(input), id(input), id(input)),
            7 => a.push_ternary(op(input), id(input), id(input), id(input)),
            8 => {
                let k = op(input);
                let children: Vec<_> = (0..number(input)).map(|_| id(input)).collect();
                a.push_nary(k, &children)
            }
            9 => {
                let binder = Binder::from_slot(byte(input)).expect("invalid scene binder");
                let [lo, hi, stride] = [number(input), number(input), number(input)].map(u64::from);
                a.push_reduce(
                    Fold::strided(Monoid::SUM, binder, stride),
                    Bound::Lit(lo),
                    Bound::Lit(hi),
                    id(input),
                )
            }
            10 => a.push_lit(Lit::Int(number(input) as i32)),
            11 => {
                let proof = pixelflow_ir::requirement::Precision::read(input);
                let kids: Vec<_> = (0..=proof.alternatives.len()).map(|_| id(input)).collect();
                a.push_precision(proof.into(), &kids)
            }
            other => panic!("invalid scene record {other}"),
        };
        ids.push(x);
    }
    (a, ids[number(input) as usize])
}

pub(super) fn bind(body: &Kernel, input: &mut &[u8]) -> Kernel {
    let slots = &body.link_signature().expanded;
    assert_eq!(
        number(input) as usize,
        slots.key.len(),
        "build image does not match the field"
    );
    *input = input
        .strip_prefix(slots.key.as_slice())
        .expect("build image does not match the field");
    let mut a = pixelflow_ir::ExprArena::new();
    for b in &slots.buffers {
        a.declare_buffer(*b);
    }
    for u in &slots.uniforms {
        a.declare_uniform(*u);
    }
    capture(body, read(input, a))
}

// Use the same target as native row compilation for obligations stored
// in a build-local image. Preserve existing policy on unconstrained fields.
pub(super) fn rows(body: &Kernel, shape: LatticeShape) -> Arc<(ExprArena, ExprId)> {
    if body.term().has_precision() {
        let lanes = core::num::NonZeroU32::new((pixelflow_codegen::jit_vector_bytes() / 4) as u32)
            .expect("SIMD lanes");
        pixelflow_search::runtime::RowPricing {
            lanes,
            model: pixelflow_codegen::platform_search_model(),
        }
        .optimize(body.term(), shape)
        .expect("extract constrained field")
    } else {
        pixelflow_search::runtime::optimize_runtime(body.term(), shape)
            .expect("extract continuous field")
    }
}

/// `body` extracted at `extent`, reading the slots `body` declares.
pub(super) fn extract(body: &Kernel, extent: [u32; 2]) -> (ExprArena, ExprId) {
    let slots = &body.link_signature().expanded;
    let extracted = rows(body, LatticeShape::new(extent));
    let (arena, root) = extracted.as_ref();
    arena.relink(*root, &slots.buffers, &slots.uniforms)
}

/// `term`, an extraction of `body`, with the tables `body` captured.
pub(super) fn capture(body: &Kernel, mut term: Kernel) -> Kernel {
    let slots = &body.link_signature().expanded;
    for (id, data) in body.buffer_data() {
        if slots.buffers.iter().any(|b| b.id == id) {
            term = term.with_buffer_data(id, Arc::clone(data));
        }
    }
    term
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A constant comes back with its sort, whichever literals share its lane.
    #[test]
    fn a_literal_round_trips_with_its_sort() {
        for literal in [
            Lit::Int(-1),
            Lit::Int(0),
            Lit::Int(i32::MIN),
            Lit::Mask(true),
            Lit::Mask(false),
            Lit::Real(-0.0),
            Lit::Real(f32::from_bits(u32::MAX)),
        ] {
            let mut arena = ExprArena::new();
            let root = arena.push_lit(literal);
            let mut image = Vec::new();
            write(&mut image, &arena, root);
            let mut input = image.as_slice();
            let (back, root) = read_arena(&mut input, ExprArena::new());
            assert!(matches!(*back.at(root), ExprData::Const(got) if got == literal));
        }
    }
}
