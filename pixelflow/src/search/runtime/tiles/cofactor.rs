//! Exact Boolean cofactors for the guarded edges of the demand pullback.
//! One u32 packs all completions of five predicates, including repeated
//! reads of the same predicate. Opaque predicates remain existentially free.
use crate::ir::arena::UniformDecl;
use crate::ir::{ExprArena, ExprData, ExprId, OpKind, Term};

/// The operand reached through one side of a selection.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Arm {
    Then,
    Else,
}

use crate::search::egraph::quotient::keys::{classes, predicate_support, predicates};

#[derive(Clone, Debug, Eq, PartialEq)]
struct Test {
    bit: u8,
    slot: usize,
    comparison: OpKind,
    limit: u32,
}

impl Test {
    fn assignment(&self, values: &[f32]) -> u8 {
        let x = values[self.slot];
        let limit = f32::from_bits(self.limit);
        let yes = match self.comparison {
            OpKind::Lt => x < limit,
            OpKind::Le => x <= limit,
            OpKind::Gt => x > limit,
            OpKind::Ge => x >= limit,
            _ => unreachable!("invalid guard comparison"),
        };
        if yes { self.bit } else { 0 }
    }
}

/// An existential projection of a Boolean branch onto the arguments known at bind.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Gate {
    accepted: u32,
    tests: Vec<Test>,
}

impl Gate {
    /// Can any completion of the unbound predicates reach this reader?
    ///
    /// # Panics
    /// The values must supply the slots passed to the projection.
    #[must_use]
    pub fn admits(&self, values: &[f32]) -> bool {
        let assignment = self.tests.iter().fold(0, |b, t| b | t.assignment(values));
        self.accepted & (1 << assignment) != 0
    }

    /// Construct one guarded edge. None means that every bind must
    /// conservatively preserve demand for this edge.
    #[must_use]
    pub fn project(mask: Term<'_>, arm: Arm, uniforms: &[UniformDecl]) -> Option<Self> {
        // Beyond the exact width no exclusion is proved. The reader keeps
        // requesting both branches, exactly as for an opaque expression.
        let (bits, atoms) = predicates(mask.node())?;
        // For select(p,a,b) the two Boolean derivatives wrt the data
        // operands are p and !p. All reader paths must allow an exclusion.
        let accepted = if arm == Arm::Then { bits } else { !bits };
        let mut tests = Vec::new();
        let support = predicate_support(accepted, atoms.len());
        for (k, node) in atoms.into_iter().enumerate() {
            let bit = 1 << k;
            if support & bit == 0 {
                continue;
            }

            let (ExprData::Op(op @ (OpKind::Lt | OpKind::Le | OpKind::Gt | OpKind::Ge)), &[l, r]) =
                (node.get(), &*node.kids())
            else {
                continue;
            };
            let ExprData::Uniform(u) = *l else { continue };
            let Some(slot) = uniforms.iter().position(|v| {
                v.id == mask.env().uniforms
                    [usize::try_from(u.0).expect("invalid mask uniform slot")]
                .id
            }) else {
                continue;
            };
            if let ExprData::Const(v) = *r
                && let Some(limit) = v.real()
            {
                tests.push(Test {
                    bit,
                    slot,
                    comparison: *op,
                    limit: limit.to_bits(),
                });
            }
        }
        let bound = tests.iter().fold(0, |b, t| b | t.bit);
        let accepted = classes(accepted, bound)
            .into_iter()
            .filter(|&(residual, _)| residual != 0)
            .fold(0, |mask, (_, members)| mask | members);
        (accepted == 0 || !tests.is_empty()).then_some(Self { accepted, tests })
    }
}

// The same cofactor proof is useful before variance analysis. A mask
// with only one possible value cannot introduce a spatial dependency.
pub(super) fn constant(a: &ExprArena, root: ExprId) -> Option<bool> {
    match predicates(a.at(root))?.0 {
        0 => Some(false),
        u32::MAX => Some(true),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Kernel, Uniform};

    #[test]
    fn project_uses_binding_order_and_discards_irrelevant_predicates() {
        let [a, b, c] = std::array::from_fn(|_| Uniform::new(1.));
        let left = a.kernel().lt(&Kernel::constant(1.));
        let right = b.kernel().gt(&Kernel::constant(0.));
        let mask = left.or(&left.and(&right));
        let gate = Gate::project(mask.term(), Arm::Then, &[b.decl(), c.decl(), a.decl()])
            .expect("the left comparison controls the branch");
        assert_eq!(gate.tests.len(), 1);
        assert!(gate.admits(&[1., 0., 0.]));
        assert!(!gate.admits(&[-1., 0., 1.]));
    }

    #[test]
    fn ambiguous_class_can_reach_both_arms() {
        let [a, b] = [Uniform::new(0.), Uniform::new(0.)];
        let test = |x: Kernel| x.gt(&Kernel::constant(0.));
        let opaque = test(Kernel::x());
        let left = test(a.kernel());
        let right = test(b.kernel());
        let mask = opaque.select(&left, &right);
        let gates = [Arm::Then, Arm::Else]
            .map(|arm| Gate::project(mask.term(), arm, &[b.decl(), a.decl()]).unwrap());
        for a in [0., 1.] {
            for b in [0., 1.] {
                assert_eq!(gates[0].admits(&[b, a]), a > 0. || b > 0.);
                assert_eq!(gates[1].admits(&[b, a]), a == 0. || b == 0.);
            }
        }
    }

    #[test]
    fn the_sixth_atom_cannot_prove_an_exclusion() {
        let vars: [Uniform; 6] = std::array::from_fn(|_| Uniform::new(1.));
        let decls = vars.map(|v| v.decl());
        let mut guards = vars.iter().map(|u| u.kernel().gt(&Kernel::constant(0.)));
        let first = guards.next().unwrap();
        let five = guards.by_ref().take(4).fold(first, |x, y| x.and(&y));
        let six = five.and(&guards.next().unwrap());
        let mut a = ExprArena::new();
        let r = a.splice_term(five.term());
        let gate = Gate::project(a.term(r), Arm::Then, &decls).expect("exact width");
        assert!(gate.admits(&[1.; 6]));
        assert!(!gate.admits(&[0.; 6]));
        let r = a.splice_term(six.term());
        assert!(Gate::project(a.term(r), Arm::Then, &decls).is_none());
        assert!(Gate::project(a.term(r), Arm::Else, &decls).is_none());
    }
}
