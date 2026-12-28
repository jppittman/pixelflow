//! Helpers that more than one module's tests share.

use pixelflow_ir::{ExprArena, ExprData, ExprId, Kernel, OpKind};

/// The kernel's term in an arena of its own, for the readers that index one
/// (a dump, a digest, an op census). The kernel stays the value; this is a
/// copy of what it reaches.
pub(crate) fn owned_term(kernel: &Kernel) -> (ExprArena, ExprId) {
    let mut arena = ExprArena::new();
    let root = arena.splice_term(kernel.term());
    (arena, root)
}

/// FNV-1a over every node of `arena` in arena order, then `root`: the
/// optimized program as a sequence, not as a canonical key. The key is
/// order-free, so two selections that differ only in a commutative
/// operand's position share one and emit different bytes; this digest does
/// not.
///
/// A node is hashed as what it *is* (its variant, operator, payload and
/// child ids) and not as its `Debug` text, so the pin moves when the
/// selection does and not when a field is added to a node's `Debug` output.
/// The match is exhaustive on purpose: a new kind of node fails the build
/// here until someone decides what distinguishes it.
pub(crate) fn program_digest(arena: &ExprArena, root: ExprId) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(FNV_PRIME);
        }
    };
    // A position is what the digest writes for an edge: the node's place in
    // arena order, which is the order walked below.
    let dag = arena.dag();
    let mut position = dag.side_table(0u32);
    for (i, node) in dag.iter().enumerate() {
        position[node] = u32::try_from(i).expect("an arena position fits u32");
    }
    for node in dag.iter() {
        let (variant, op, payload): (u8, Option<OpKind>, u128) = match node.get() {
            ExprData::Precision(proof) => {
                let mut bytes = Vec::new();
                proof.write(&mut bytes);
                feed(&bytes);
                (10, None, 0)
            }
            ExprData::Placeholder(identity) => (9, None, u128::from(*identity)),
            ExprData::Var(i) => (0, None, u128::from(*i)),
            ExprData::Const(v) => (1, None, u128::from(v.bits())),
            ExprData::Param(i) => (2, None, u128::from(*i)),
            ExprData::Buffer(b) => (3, None, u128::from(b.0)),
            ExprData::Uniform(u) => (4, None, u128::from(u.0)),
            ExprData::Ref(referent) => (5, None, u128::from(referent.key().bits())),
            ExprData::Apply(referent) => (9, None, u128::from(referent.key().bits())),
            ExprData::Op(op) => (6, Some(*op), 0),
            ExprData::Reduce(header) => (7, None, header.to_bits()),
        };
        feed(&[variant]);
        feed(&op.map_or(0, |op| op as u64).to_le_bytes());
        feed(&payload.to_le_bytes());
        for child in node.children() {
            feed(&position[child].to_le_bytes());
        }
    }
    feed(&position[arena.at(root)].to_le_bytes());
    hash
}

#[test]
fn a_value_bound_is_in_the_program_digest() {
    use pixelflow_ir::{Binder, Bound, Fold, Monoid, Uniform};

    /// `Σ_{k<n} k`, with `n` the `slot`-th of two declared uniforms. Both are
    /// leaves of the arena, so the arenas differ in one child edge and nothing
    /// else.
    fn counted_by(slot: usize) -> (ExprArena, ExprId) {
        let mut arena = ExprArena::new();
        let slots = [3.0, 5.0].map(|default| arena.declare_uniform(Uniform::new(default).decl()));
        let counts = slots.map(|slot| arena.push_uniform(slot));
        let count = counts[slot];
        let binder = Binder::from_slot(0).expect("the first binder");
        let index = arena.push_var(binder.var());
        let root = arena.push_reduce(
            Fold::new(Monoid::SUM, binder),
            Bound::Lit(0),
            Bound::Value(count),
            index,
        );
        (arena, root)
    }

    let (by_first, first_root) = counted_by(0);
    let (by_second, second_root) = counted_by(1);
    assert_ne!(
        program_digest(&by_first, first_root),
        program_digest(&by_second, second_root),
        "the digest reads the bound's child"
    );
    let (again, again_root) = counted_by(0);
    assert_eq!(
        program_digest(&by_first, first_root),
        program_digest(&again, again_root),
        "and is a function of the program"
    );
}
