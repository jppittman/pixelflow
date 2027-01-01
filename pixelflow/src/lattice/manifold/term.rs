//! Build-local linked terms. Slot identities belong to the receiving program.
//! Encoded and decoded through [`crate::codegen::linker::wire`] (`v1alpha4`).
use crate::ir::{ExprArena, ExprId, Kernel, LatticeShape};
use alloc::{sync::Arc, vec::Vec};

pub(super) fn word(out: &mut Vec<u8>, n: usize) {
    out.extend(
        u32::try_from(n)
            .expect("scene offset overflow")
            .to_le_bytes(),
    );
}

pub(super) fn write(out: &mut Vec<u8>, a: &ExprArena, root: ExprId) {
    crate::codegen::linker::wire::write_bound_term(out, a, root);
}

pub(super) fn number(b: &mut &[u8]) -> u32 {
    u32::from_le_bytes(
        b.split_off(..4)
            .expect("short scene word")
            .try_into()
            .unwrap(),
    )
}

pub(super) fn read(input: &mut &[u8], a: ExprArena) -> Kernel {
    let (a, root) = crate::codegen::linker::wire::read_bound_term(input, a, |pk| {
        crate::codegen::linker::LinkRegistry::global().resolve_ref(pk)
    })
    .expect("invalid archived term wire IR");
    Kernel::from_parts(a, root)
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
    let mut a = crate::ir::ExprArena::new();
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
        crate::codegen::jit_cache::optimize_precision_rows(body.term(), shape)
            .expect("extract constrained field")
    } else {
        crate::search::runtime::optimize_runtime(body.term(), shape)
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
    use crate::ir::{ExprData, Lit};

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
            let back = read(&mut input, ExprArena::new());
            assert!(input.is_empty());
            assert!(matches!(*back.root().get(), ExprData::Const(got) if got == literal));
        }
    }
}
