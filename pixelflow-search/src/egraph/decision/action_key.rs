//! Key the rule, operand positions and ordered producer alphabets of one
//! admissible edit. Graph handles remain private and do not enter the key.
use super::super::{EGraph, RewriteAction};
use super::{RuleId, binding::Inputs};
use pixelflow_ir::key::fnv1a64;

impl Inputs {
    pub(super) fn action_key(&self, id: RuleId, graph: &EGraph, action: &RewriteAction) -> u64 {
        let ports = self;
        let mut k = id.get();
        for v in [
            ports.left_member,
            ports.right_member,
            ports.ordered,
            ports.swap_left,
            ports.swap_right,
            ports.swap_both,
            ports.swap_root,
        ] {
            k = joint(k, u64::try_from(v).expect("binding port overflow"));
        }
        edit_key(k, graph, action)
    }
}
fn joint(a: u64, b: u64) -> u64 {
    fnv1a64(&(u128::from(a) << 64 | u128::from(b)).to_le_bytes())
}
fn edit_key(start: u64, graph: &EGraph, edit: &RewriteAction) -> u64 {
    use RewriteAction::*;
    let add = |state, id| {
        let mut mask = 0u64;
        for n in graph.nodes(id) {
            let code = n.op().map_or(256, |o| u64::from(o.marshal().to_bytes()[0]));
            mask |= 1u64 << (joint(0, code) % 64);
        }
        joint(state, mask)
    };
    match edit {
        Factor {
            common,
            unique_l,
            unique_r,
            ..
        } => add(add(add(start, *common), *unique_l), *unique_r),
        Distribute { a, b, c, .. }
        | Associate { a, b, c, .. }
        | ReverseAssociate { a, b, c, .. }
        | PowerCombine {
            base: a,
            exp_a: b,
            exp_b: c,
        } => add(add(add(start, *a), *b), *c),
        Canonicalize { a, b, .. }
        | AngleAddition { a, b, .. }
        | Homomorphism { a, b, .. }
        | ReverseAngleAddition { a, b, .. }
        | ExpandSquare { a, b }
        | DiffOfSquares { a, b }
        | LogPower {
            base: a,
            exponent: b,
            ..
        } => add(add(start, *a), *b),
        Instantiate { bindings, .. } => bindings.iter().copied().fold(start, add),
        Union(a)
        | OddParity { inner: a, .. }
        | HalfAngleProduct { x: a }
        | Doubling { a }
        | Halving { a }
        | PowerRecurrence { base: a, .. } => add(start, *a),
        Create(n) | Differentiate { inner: n, .. } => {
            n.children_slice().iter().copied().fold(start, add)
        }
        // A plan exposes its rule and ordered binding record, not arena IDs.
        Plan(_) => start,
    }
}
