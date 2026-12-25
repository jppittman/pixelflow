//! Exact Boolean cofactors for the guarded edges of the demand pullback.
//! One u32 packs all completions of five predicates, including repeated
//! reads of the same predicate. Opaque predicates remain existentially free.
use pixelflow_ir::arena::UniformDecl;
use pixelflow_ir::{ExprArena, ExprData, ExprId, Node, OpKind, Term};
use std::collections::BTreeMap;

/// The operand reached through one side of a selection.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Arm {
    Then,
    Else,
}

const COLUMNS: [u32; 5] = [
    0xaaaa_aaaa,
    0xcccc_cccc,
    0xf0f0_f0f0,
    0xff00_ff00,
    0xffff_0000,
];

#[derive(Clone, Debug, Eq, PartialEq)]
struct Test {
    column: u32,
    slot: usize,
    comparison: OpKind,
    limit: u32,
}

impl Test {
    fn assignments(&self, values: &[f32]) -> u32 {
        let x = values[self.slot];
        let limit = f32::from_bits(self.limit);
        let yes = match self.comparison {
            OpKind::Lt => x < limit,
            OpKind::Le => x <= limit,
            OpKind::Gt => x > limit,
            OpKind::Ge => x >= limit,
            _ => unreachable!("invalid guard comparison"),
        };
        if yes { self.column } else { !self.column }
    }
}

/// An existential projection of a Boolean branch onto the arguments known at bind.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Gate {
    accepted: u32,
    tests: Vec<Test>,
}

impl Gate {
    /// Frozen projection columns in ABI slot order, for build-local frame layouts.
    #[must_use]
    pub fn columns(&self) -> (u32, Vec<(u32, usize, OpKind, u32)>) {
        (
            self.accepted,
            self.tests
                .iter()
                .map(|t| (t.column, t.slot, t.comparison, t.limit))
                .collect(),
        )
    }

    /// Restore a projection without interpreting or simplifying the source DAG.
    #[must_use]
    pub fn from_columns(
        accepted: u32,
        columns: impl Iterator<Item = (u32, usize, OpKind, u32)>,
    ) -> Self {
        let tests = columns
            .map(|(column, slot, comparison, limit)| {
                assert!(COLUMNS.contains(&column));
                assert!(matches!(
                    comparison,
                    OpKind::Lt | OpKind::Gt | OpKind::Le | OpKind::Ge
                ));
                Test {
                    column,
                    slot,
                    comparison,
                    limit,
                }
            })
            .collect();
        Self { accepted, tests }
    }

    /// Can any completion of the unbound predicates reach this reader?
    ///
    /// # Panics
    /// The values must supply the slots passed to the projection.
    #[must_use]
    pub fn admits(&self, values: &[f32]) -> bool {
        self.tests
            .iter()
            .fold(self.accepted, |bits, test| bits & test.assignments(values))
            != 0
    }

    /// Construct one guarded edge. None means that every bind must
    /// conservatively preserve demand for this edge.
    #[must_use]
    pub fn project(mask: Term<'_>, arm: Arm, uniforms: &[UniformDecl]) -> Option<Self> {
        let mut table = Cofactors::default();
        // Beyond the exact width no exclusion is proved. The reader keeps
        // requesting both branches, exactly as for an opaque expression.
        let bits = table.slice(mask.node())?;
        // For select(p,a,b) the two Boolean derivatives wrt the data
        // operands are p and !p. All reader paths must allow an exclusion.
        let accepted = if arm == Arm::Then { bits } else { !bits };
        let mut tests = Vec::new();
        for (k, node) in table.atoms.into_iter().enumerate() {
            let column = COLUMNS[k];
            let derivative = (accepted ^ (accepted >> (1 << k))) & !column;
            if derivative == 0 {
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
                    column,
                    slot,
                    comparison: *op,
                    limit: limit.to_bits(),
                });
            }
        }
        (accepted == 0 || !tests.is_empty()).then_some(Self { accepted, tests })
    }
}

// The same cofactor proof is useful before variance analysis. A mask
// with only one possible value cannot introduce a spatial dependency.
pub(super) fn constant(a: &ExprArena, root: ExprId) -> Option<bool> {
    match Cofactors::default().slice(a.at(root))? {
        0 => Some(false),
        u32::MAX => Some(true),
        _ => None,
    }
}

// Word operations act on each bit independently. Arithmetic boundaries
// are atoms. A table covers every assignment, even for correlated atoms.
#[derive(Default)]
struct Cofactors<'a> {
    atoms: Vec<Node<'a, ExprData>>,
    known: BTreeMap<Node<'a, ExprData>, u32>,
}

impl<'a> Cofactors<'a> {
    fn slice(&mut self, n: Node<'a, ExprData>) -> Option<u32> {
        if let Some(&bits) = self.known.get(&n) {
            return Some(bits);
        }
        let mut child = |c| self.slice(c);
        let result = match (n.get(), &*n.kids()) {
            (ExprData::Const(v), _) if v.mask().is_some() => {
                if v.mask().unwrap() {
                    u32::MAX
                } else {
                    0
                }
            }
            (ExprData::Op(OpKind::BitAnd), &[a, b]) => child(a)? & child(b)?,
            (ExprData::Op(OpKind::BitOr), &[a, b]) => child(a)? | child(b)?,
            (ExprData::Op(OpKind::BitXor), &[a, b]) => child(a)? ^ child(b)?,
            (ExprData::Op(OpKind::If), &[p, a, b]) => {
                let m = child(p)?;
                let x = child(a)?;
                let y = child(b)?;
                y ^ (m & (x ^ y))
            }
            _ => {
                let &column = COLUMNS.get(self.atoms.len())?;
                self.atoms.push(n);
                column
            }
        };
        self.known.insert(n, result);
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::{Kernel, Uniform};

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

#[test]
fn archive_keeps_boolean_columns_and_parameter_positions() {
    let gate = Gate::from_columns(
        COLUMNS[0] & !COLUMNS[1],
        [
            (COLUMNS[0], 2, OpKind::Lt, 1f32.to_bits()),
            (COLUMNS[1], 0, OpKind::Gt, 0f32.to_bits()),
        ]
        .into_iter(),
    );
    let (accepted, tests) = gate.columns();
    let restored = Gate::from_columns(accepted, tests.into_iter());
    assert_eq!(gate, restored);
    assert!(restored.admits(&[-1., 0., 0.]));
    assert!(!restored.admits(&[1., 0., 0.]));
    assert!(!restored.admits(&[-1., 0., 1.]));
}
