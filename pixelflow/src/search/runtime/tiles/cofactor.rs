//! Exact Boolean cofactors for the guarded edges of the demand pullback.
//! Repeated predicates share an identity. Opaque predicates are quantified out.
use crate::ir::arena::UniformDecl;
use crate::ir::{ExprArena, ExprData, ExprId, OpKind, Term};

/// The operand reached through one side of a selection.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Arm {
    Then,
    Else,
}

use crate::ir::library::Terms;
use crate::ir::variance::finite::{TRUE, predicates};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Eq, PartialEq)]
struct Test {
    slot: usize,
    comparison: OpKind,
    limit: u32,
}

impl Test {
    fn assignment(&self, values: &[f32]) -> bool {
        let x = values[self.slot];
        let limit = f32::from_bits(self.limit);
        match self.comparison {
            OpKind::Lt => x < limit,
            OpKind::Le => x <= limit,
            OpKind::Gt => x > limit,
            OpKind::Ge => x >= limit,
            _ => unreachable!("invalid guard comparison"),
        }
    }
}

/// An existential projection of a Boolean branch onto the arguments known at bind.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Gate {
    root: usize,
    tests: Vec<(Test, [usize; 2])>,
}

impl Gate {
    /// Can any completion of the unbound predicates reach this reader?
    ///
    /// # Panics
    /// The values must supply the slots passed to the projection.
    #[must_use]
    pub fn admits(&self, values: &[f32]) -> bool {
        let mut state = self.root;
        while state >= 2 {
            let (test, arms) = &self.tests[state - 2];
            state = arms[usize::from(test.assignment(values))];
        }
        state == 1
    }

    /// Construct one guarded edge. None means that every bind must
    /// conservatively preserve demand for this edge.
    #[must_use]
    pub fn project(mask: Term<'_>, arm: Arm, uniforms: &[UniformDecl]) -> Option<Self> {
        let cut = predicates(mask.node())?;
        let (mut d, root) = cut.diagram()?;
        let accepted = if arm == Arm::Then {
            root
        } else {
            d.binary(OpKind::BitXor, [root, TRUE])
        };
        let mut bound = BTreeMap::new();
        for (k, node) in cut.key.into_iter().enumerate() {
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
                bound.insert(
                    k,
                    Test {
                        slot,
                        comparison: *op,
                        limit: limit.to_bits(),
                    },
                );
            }
        }
        // Existential quantification joins the two residuals of a free port.
        let mut projected = BTreeMap::from([(0, 0), (TRUE, TRUE)]);
        for f in d.order(accepted) {
            if let Some((i, [l, r])) = d.split(f) {
                let arms = [projected[&l], projected[&r]];
                let value = if bound.contains_key(&i) {
                    d.branch(i, arms)
                } else {
                    d.binary(OpKind::BitOr, arms)
                };
                projected.insert(f, value);
            }
        }
        let root = projected[&accepted];
        if root == TRUE {
            return None;
        }
        let mut tests = Vec::new();
        let mut ids = BTreeMap::from([(0, 0), (TRUE, 1)]);
        for f in d.order(root) {
            if let Some((i, [l, r])) = d.split(f) {
                ids.insert(f, tests.len() + 2);
                tests.push((bound[&i].clone(), [ids[&l], ids[&r]]));
            }
        }
        Some(Self {
            root: ids[&root],
            tests,
        })
    }
}

// The same cofactor proof is useful before variance analysis. A mask
// with only one possible value cannot introduce a spatial dependency.
pub(super) fn constant(a: &ExprArena, root: ExprId) -> Option<bool> {
    match predicates(a.at(root))?.diagram()?.1 {
        0 => Some(false),
        TRUE => Some(true),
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
    fn a_guard_can_depend_on_more_than_a_machine_word_of_atoms() {
        let vars: [Uniform; 80] = std::array::from_fn(|_| Uniform::new(1.));
        let decls = vars.map(|v| v.decl());
        let mask = vars
            .iter()
            .map(|u| u.kernel().gt(&Kernel::constant(0.)))
            .reduce(|a, b| a.and(&b))
            .unwrap();
        let [yes, no] =
            [Arm::Then, Arm::Else].map(|arm| Gate::project(mask.term(), arm, &decls).unwrap());
        let mut values = [1.; 80];
        assert!(yes.admits(&values));
        assert!(!no.admits(&values));
        for i in 0..80 {
            values[i] = 0.;
            assert!(!yes.admits(&values));
            assert!(no.admits(&values));
            values[i] = 1.;
        }
    }
}
