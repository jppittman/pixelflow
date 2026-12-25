//! Structural input to the packed attention head. Bits describe the authored
//! DAG before any compiler decision, including bodies reached through names.
//! Presence is OR. Only the downstream attention contraction uses parity.

use pixelflow_ir::{ExprData, KernelKey, Lit, Term, key::fnv1a64};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct Code {
    atom: u64,
    tree: u64,
}

fn pair(left: u64, right: u64) -> u64 {
    let packed = u128::from(left) << 64 | u128::from(right);
    fnv1a64(&packed.to_le_bytes())
}

fn atom(data: &ExprData) -> u64 {
    match data {
        ExprData::Op(op) => fnv1a64(op.variant_name().as_bytes()),
        ExprData::Var(index) => pair(fnv1a64(b"axis"), u64::from(*index)),
        ExprData::Precision(_) => fnv1a64(b"precision"),
        ExprData::Param(index) => pair(fnv1a64(b"parameter"), u64::from(*index)),
        ExprData::Const(Lit::Real(_)) => fnv1a64(b"real"),
        ExprData::Const(Lit::Int(_)) => fnv1a64(b"int"),
        ExprData::Const(Lit::Mask(_)) => fnv1a64(b"mask"),
        ExprData::Uniform(_) => fnv1a64(b"uniform"),
        ExprData::Buffer(_) => fnv1a64(b"buffer"),
        ExprData::Reduce(header) => pair(
            fnv1a64(b"fold"),
            fnv1a64(header.fold().combine_op().variant_name().as_bytes()),
        ),
        ExprData::Ref(_) => fnv1a64(b"ref"),
        ExprData::Apply(_) => fnv1a64(b"apply"),
        ExprData::Placeholder(_) => panic!("attention needs a closed binder"),
    }
}

#[derive(Default)]
struct Sketch {
    atoms: u128,
    wires: u128,
    neighbors: u64,
    shared: u64,
    trees: u128,
    // Keys only memoize work. Their bits never enter the query.
    bodies: BTreeMap<KernelKey, Code>,
}

// Fold all bytes before bucketing. The low bits of FNV alone have poor spread.
fn bucket(hash: u64) -> u8 {
    hash.to_le_bytes().into_iter().fold(0, |a, b| a ^ b)
}

fn wide(hash: u64) -> u128 {
    1 << (bucket(hash) % 128)
}

fn narrow(hash: u64) -> u64 {
    1 << (bucket(hash) % 64)
}

impl Sketch {
    fn encode(
        &mut self,
        term: Term<'_>,
        emit: &mut impl FnMut(usize, u64, pixelflow_ir::Node<'_, ExprData>),
    ) -> Code {
        let root = term.node();
        let dag = root.dag();
        let mut uses = dag.side_table(0usize);
        uses[root] = 1;
        for node in root.descendants() {
            for child in node.children() {
                uses[child] += 1;
            }
        }
        let mut codes = dag.side_table(None);
        for node in dag.iter().filter(|&n| uses[n] != 0) {
            let label = atom(node.get());
            emit(usize::from(bucket(label) % 128), label, node);
            self.atoms |= wide(label);
            let mut tree = match node.get() {
                ExprData::Const(lit) => pair(label, u64::from(lit.bits())),
                ExprData::Reduce(h) => pair(label, fnv1a64(&h.to_bits().to_le_bytes())),
                _ => label,
            };
            let mut local = label;
            // Preserve a call boundary and attach its definition after its
            // ordered coordinate arguments. Never expand a definition per call.
            let body = match node.get() {
                ExprData::Ref(r) | ExprData::Apply(r) => {
                    let key = r.key();
                    if let Some(&code) = self.bodies.get(&key) {
                        Some(code)
                    } else {
                        let code = self.encode(r.kernel().term(), emit);
                        assert!(self.bodies.insert(key, code).is_none());
                        Some(code)
                    }
                }
                _ => None,
            };
            let args = node
                .children()
                .map(|c| codes[c].expect("missing child code"));
            for (port, child) in args.chain(body).enumerate() {
                let wire = pair(pair(label, port as u64), child.atom);
                emit(128 + usize::from(bucket(wire) % 128), wire, node);
                self.wires |= wide(wire);
                local = pair(local, child.atom);
                tree = pair(tree, child.tree);
            }
            emit(256 + usize::from(bucket(local) % 64), local, node);
            self.neighbors |= narrow(local);
            if uses[node] > 1 {
                let key = pair(local, uses[node] as u64);
                emit(320 + usize::from(bucket(key) % 64), key, node);
                self.shared |= narrow(key);
            }
            emit(384 + usize::from(bucket(tree) % 128), tree, node);
            self.trees |= wide(tree);
            codes[node] = Some(Code { atom: label, tree });
        }
        codes[root].expect("unvisited root")
    }
}

/// Return the 512-bit support of operators, directed operand ports, ordered
/// neighborhoods, multiply-read producers and rooted subexpressions. Only
/// the final subexpression band includes static literals and fold headers.
/// Uniform values, source labels and arena indices are never model inputs.
/// Buckets may collide. This sketch must never stand in for expression identity.
#[must_use]
pub fn query(term: Term<'_>) -> [u64; 8] {
    query_with_tokens(term, |_, _, _| {})
}

/// Observe support before projection into small buckets. Each callback
/// receives a bit coordinate, the 64-bit structural fingerprint, and its
/// owner for diagnostics. Repeated occurrences use presence semantics.
#[must_use]
pub fn query_with_tokens(
    term: Term<'_>,
    mut emit: impl FnMut(usize, u64, pixelflow_ir::Node<'_, ExprData>),
) -> [u64; 8] {
    let mut sketch = Sketch::default();
    let root = sketch.encode(term, &mut emit);
    let key = pair(fnv1a64(b"root"), root.tree);
    emit(384 + usize::from(bucket(key) % 128), key, term.node());
    sketch.trees |= wide(key);
    [
        sketch.atoms as u64,
        (sketch.atoms >> 64) as u64,
        sketch.wires as u64,
        (sketch.wires >> 64) as u64,
        sketch.neighbors,
        sketch.shared,
        sketch.trees as u64,
        (sketch.trees >> 64) as u64,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{ExprArena, Kernel, OpKind, Uniform};

    #[test]
    fn swap_changes_directed_ports_with_identical_operators() {
        let (x, y) = (Kernel::x(), Kernel::y());
        let left = query(x.sub(&y).term());
        let right = query(y.sub(&x).term());
        assert_eq!(&left[..2], &right[..2]);
        assert_ne!(&left[2..4], &right[2..4]);
    }

    #[test]
    fn same_operators_and_wires_can_have_different_sharing() {
        let mut a = ExprArena::new();
        let u = a.declare_uniform(Uniform::new(2.).decl());
        let v = a.declare_uniform(Uniform::new(2.).decl());
        let left = a.push_uniform(u);
        let right = a.push_uniform(v);
        let one = a.push_binary(OpKind::Sub, left, left);
        let two = a.push_binary(OpKind::Sub, left, right);
        let shared = query(a.term(one));
        let separate = query(a.term(two));
        assert_eq!(&shared[..5], &separate[..5]);
        assert_ne!(shared[5], 0);
        assert_eq!(separate[5], 0);
    }

    #[test]
    fn unreachable_nodes_and_allocation_order_do_not_change_the_query() {
        let mut a = ExprArena::new();
        let y = a.push_var(1);
        let _dead = a.push_unary(OpKind::Exp, y);
        let x = a.push_var(0);
        let r = a.push_binary(OpKind::Sub, x, y);
        let expected = query(Kernel::x().sub(&Kernel::y()).term());
        assert_eq!(query(a.term(r)), expected);
        let _dead_after = a.push_unary(OpKind::Cos, r);
        assert_eq!(query(a.term(r)), expected);
    }

    #[test]
    fn named_bodies_contribute_structure_without_capture_values() {
        let named = |value| {
            Kernel::x()
                .add(&Uniform::new(value).kernel())
                .sin()
                .by_ref()
        };
        assert_eq!(query(named(0.).term()), query(named(1.).term()));
        assert_ne!(
            query(named(0.).term()),
            query(Kernel::x().cos().by_ref().term())
        );
    }
}
