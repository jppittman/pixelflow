//! Read-only producer/consumer contract for semantic facts that survive extraction.
//!
//! Saturation columns ([`super::enclosure::Enclosure`], decomposition pools,
//! union-find state) are private to [`super::Saturation`] and end when the graph
//! is frozen and extracted. Lowering never reads `EClassId`s or mutable search
//! columns; instead it queries a compact, arena-scoped [`ProvenFacts`] table
//! derived via the same checked [`super::enclosure`] transfer algebra over the
//! extracted arena's declared [`pixelflow_ir::arena::Admits`] assumptions.
//!
//! **Law:**
//! - `ValueFact::UNKNOWN` is a first-class answer and never authorizes a narrow
//!   instruction.
//! - Each [`ProvenFacts`] is bound to the specific arena and its declared
//!   assumptions; colliding numeric `ExprId`s in another arena live in a
//!   separate table.
//! - Authorization of a narrower operation (e.g. [`ProvenFacts::authorizes_packed_u8_add`])
//!   must discharge **both** intermediate operand bounds and result bounds,
//!   integrality, signedness, and zero-error semantics — a range proof on a
//!   root alone never authorizes an intermediate that can overflow or saturate.

use super::enclosure::Enclosure;
use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_ir::{ExprData, Lit, Monoid, OpKind};
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

fn arena_fingerprint(arena: &ExprArena) -> u64 {
    let mut h = DefaultHasher::new();
    let dag = arena.dag();
    dag.len().hash(&mut h);
    for u in arena.uniforms() {
        u.id.hash(&mut h);
    }
    for n in dag.iter() {
        arena.id_of(n).hash(&mut h);
        core::mem::discriminant(n.get()).hash(&mut h);
        match *n.get() {
            ExprData::Const(lit) => lit.hash(&mut h),
            ExprData::Var(v) => v.hash(&mut h),
            ExprData::Uniform(slot) => slot.0.hash(&mut h),
            ExprData::Op(op) => op.hash(&mut h),
            ExprData::Reduce(header) => {
                header.fold().monoid().hash(&mut h);
                header.known_range().hash(&mut h);
            }
            _ => {}
        }
        for c in n.children() {
            arena.id_of(c).hash(&mut h);
        }
    }
    h.finish()
}

/// Read-only semantic fact proven for one selected value in an extracted arena.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueFact {
    /// Sound finite ordered enclosure, or `None` when unknown / contradictory.
    pub enclosure: Option<Enclosure>,
    /// True iff every concrete evaluation is proven to be an exact integer.
    pub integral: bool,
}

impl ValueFact {
    /// First-class unknown fact: authorizes no narrowing.
    pub const UNKNOWN: Self = Self {
        enclosure: None,
        integral: false,
    };

    fn from_enclosure(enc: Enclosure) -> Self {
        if enc.is_finite_ordered() {
            Self {
                enclosure: Some(enc),
                integral: enc.integral,
            }
        } else {
            Self::UNKNOWN
        }
    }

    /// True iff this value is proven exact integer within `[lo, hi]` with zero error.
    #[must_use]
    pub fn is_exact_int_in(self, lo: f64, hi: f64) -> bool {
        let Some(enc) = self.enclosure else {
            return false;
        };
        self.integral && enc.abs_error == 0.0 && enc.lower() >= lo && enc.upper() <= hi
    }
}

/// Compact read-only fact projection keyed by extracted [`ExprId`] for one
/// `(arena, root)` under its declared uniform [`pixelflow_ir::arena::Admits`].
#[derive(Clone, Debug)]
pub struct ProvenFacts {
    origin_fingerprint: u64,
    facts: HashMap<ExprId, ValueFact>,
}

impl ProvenFacts {
    /// Derive proven facts bottom-up over all nodes reachable from `(arena, root)`
    /// using the shared checked [`Enclosure`] transfer algebra.
    #[must_use]
    pub fn derive(arena: &ExprArena, root: ExprId) -> Self {
        let dag = arena.dag();
        let mut live = dag.side_table(false);
        live[arena.at(root)] = true;
        for n in dag.iter().rev() {
            if !live[n] {
                continue;
            }
            for c in n.children() {
                live[c] = true;
            }
        }

        let mut enclosures: HashMap<ExprId, Enclosure> = HashMap::new();
        for n in dag.iter() {
            if !live[n] {
                continue;
            }
            let id = arena.id_of(n);
            let child = |idx: usize| -> Enclosure {
                n.children()
                    .nth(idx)
                    .and_then(|c| enclosures.get(&arena.id_of(c)).copied())
                    .unwrap_or(Enclosure::ALL)
            };
            let enc = match *n.get() {
                ExprData::Const(Lit::Real(v)) => Enclosure::exact(v),
                ExprData::Uniform(slot) => {
                    let decl = arena.uniforms()[slot.0 as usize];
                    Enclosure::from_admits(decl.id.admits())
                }
                ExprData::Op(op) => match op {
                    OpKind::Neg => -child(0),
                    OpKind::Abs => child(0).abs(),
                    OpKind::Add => child(0) + child(1),
                    OpKind::Sub => child(0) - child(1),
                    OpKind::Mul => child(0) * child(1),
                    OpKind::Min => child(0).min(child(1)),
                    OpKind::Max => child(0).max(child(1)),
                    OpKind::MulAdd => child(0) * child(1) + child(2),
                    OpKind::NegMulAdd => child(2) - child(0) * child(1),
                    OpKind::Floor => {
                        let ea = child(0);
                        if ea.is_finite_ordered() {
                            let lo = ea.lower().floor();
                            let hi = ea.upper().floor();
                            if lo.is_finite() && hi.is_finite() {
                                Enclosure::integer(lo, hi)
                            } else {
                                Enclosure::ALL
                            }
                        } else {
                            Enclosure::ALL
                        }
                    }
                    OpKind::Sin | OpKind::Cos => Enclosure::bounded([-1.0, 1.0], 0.0),
                    OpKind::If => child(1).hull(child(2)),
                    _ => Enclosure::ALL,
                },
                ExprData::Reduce(header) => {
                    let body = child(0);
                    match (header.known_range(), header.fold().monoid()) {
                        (Some(range), Monoid::SUM) if range.is_empty() => Enclosure::exact(0.0),
                        (Some(range), Monoid::PRODUCT) if range.is_empty() => Enclosure::exact(1.0),
                        (Some(range), Monoid::MIN | Monoid::MAX)
                            if !range.is_empty() && body.is_finite_ordered() =>
                        {
                            body
                        }
                        (Some(range), Monoid::SUM)
                            if body.is_finite_ordered() && range.len() <= (1u64 << 53) =>
                        {
                            body * Enclosure::integer(range.len() as f64, range.len() as f64)
                        }
                        _ => Enclosure::ALL,
                    }
                }
                _ => Enclosure::ALL,
            };
            enclosures.insert(id, enc);
        }

        let facts = enclosures
            .into_iter()
            .map(|(id, enc)| (id, ValueFact::from_enclosure(enc)))
            .collect();
        Self {
            origin_fingerprint: arena_fingerprint(arena),
            facts,
        }
    }

    /// Read-only semantic fact for `id`, or [`ValueFact::UNKNOWN`] if unproven.
    #[must_use]
    pub fn fact(&self, id: ExprId) -> ValueFact {
        self.facts.get(&id).copied().unwrap_or(ValueFact::UNKNOWN)
    }

    /// Checked legality gate for an unscaled unsigned 8-bit packed addition:
    /// requires `arena` to match the arena these facts were derived from, and
    /// `id` to be `Add(a, b)` where both operands AND the sum are proven exact
    /// integers in `[0, 255]` with zero error.
    #[must_use]
    pub fn authorizes_packed_u8_add(&self, arena: &ExprArena, id: ExprId) -> bool {
        if arena_fingerprint(arena) != self.origin_fingerprint {
            return false;
        }
        let node = arena.at(id);
        if !matches!(*node.get(), ExprData::Op(OpKind::Add)) {
            return false;
        }
        let kids: Vec<ExprId> = node.children().map(|c| arena.id_of(c)).collect();
        if kids.len() != 2 {
            return false;
        }
        self.fact(kids[0]).is_exact_int_in(0.0, 255.0)
            && self.fact(kids[1]).is_exact_int_in(0.0, 255.0)
            && self.fact(id).is_exact_int_in(0.0, 255.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::arena::{Admits, UniformDecl, UniformIdentity};

    fn make_add(admits_a: Admits, admits_b: Admits) -> (ExprArena, ExprId) {
        let mut a = ExprArena::new();
        let ua = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(admits_a),
            default: None,
        });
        let ub = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(admits_b),
            default: None,
        });
        let va = a.push_uniform(ua);
        let vb = a.push_uniform(ub);
        let sum = a.push_binary(OpKind::Add, va, vb);
        (a, sum)
    }

    #[test]
    fn vertical_contract_authorizes_count_1_5_and_refuses_overflow_non_integral_and_unknown() {
        // 1. Count[1,5] + Count[1,5] => exact integral [2,10] -> authorized for u8 add.
        let (a_ok, root_ok) = make_add(Admits::Count([1, 5]), Admits::Count([1, 5]));
        let facts_ok = ProvenFacts::derive(&a_ok, root_ok);
        let f_ok = facts_ok.fact(root_ok);
        assert!(f_ok.is_exact_int_in(2.0, 10.0));
        assert!(facts_ok.authorizes_packed_u8_add(&a_ok, root_ok));

        // 2. Count[1,200] + Count[1,200] => [2,400] > 255 -> refused!
        let (a_ovf, root_ovf) = make_add(Admits::Count([1, 200]), Admits::Count([1, 200]));
        let facts_ovf = ProvenFacts::derive(&a_ovf, root_ovf);
        assert!(!facts_ovf.authorizes_packed_u8_add(&a_ovf, root_ovf));

        // 3. Within[1,5] + Within[1,5] => non-integral (1.25 + 1.5 = 2.75) -> refused!
        let (a_real, root_real) = make_add(Admits::Within([1.0, 5.0]), Admits::Within([1.0, 5.0]));
        let facts_real = ProvenFacts::derive(&a_real, root_real);
        assert!(!facts_real.fact(root_real).integral);
        assert!(!facts_real.authorizes_packed_u8_add(&a_real, root_real));

        // 4. Unknown (Finite) => UNKNOWN -> refused!
        let (a_unk, root_unk) = make_add(Admits::Finite, Admits::Finite);
        let facts_unk = ProvenFacts::derive(&a_unk, root_unk);
        assert_eq!(facts_unk.fact(root_unk), ValueFact::UNKNOWN);
        assert!(!facts_unk.authorizes_packed_u8_add(&a_unk, root_unk));

        // 5. Intermediate overflow in `(a + b) - b` with Count[0,255]:
        //    even though root could be in [0,255], intermediate `a + b` reaches 510 -> refused!
        let mut a_mid = ExprArena::new();
        let ua = a_mid.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(Admits::Count([0, 255])),
            default: None,
        });
        let ub = a_mid.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(Admits::Count([0, 255])),
            default: None,
        });
        let (va, vb) = (a_mid.push_uniform(ua), a_mid.push_uniform(ub));
        let sum = a_mid.push_binary(OpKind::Add, va, vb);
        let diff = a_mid.push_binary(OpKind::Sub, sum, vb);
        let facts_mid = ProvenFacts::derive(&a_mid, diff);
        assert!(!facts_mid.authorizes_packed_u8_add(&a_mid, sum));

        // 6. Colliding numeric ExprIds across two arenas remain isolated AND
        //    facts derived from arena A refuse authorization when queried against arena B!
        assert_eq!(root_ok, root_ovf);
        assert!(facts_ok.authorizes_packed_u8_add(&a_ok, root_ok));
        assert!(!facts_ovf.authorizes_packed_u8_add(&a_ovf, root_ovf));
        assert!(!facts_ok.authorizes_packed_u8_add(&a_ovf, root_ovf));
    }

    #[test]
    fn empty_min_and_max_folds_are_unknown_and_never_authorize_packed_u8_add() {
        use pixelflow_ir::fold::{Binder, Bound, Fold};

        for monoid in [Monoid::MIN, Monoid::MAX] {
            let mut a = ExprArena::new();
            let one = a.push_const(1.0);
            let binder = Binder::from_slot(0).expect("slot 0");
            let empty_fold =
                a.push_reduce(Fold::new(monoid, binder), Bound::Lit(0), Bound::Lit(0), one);
            let sum = a.push_binary(OpKind::Add, empty_fold, one);
            let facts = ProvenFacts::derive(&a, sum);
            assert_eq!(facts.fact(empty_fold), ValueFact::UNKNOWN);
            assert_eq!(facts.fact(sum), ValueFact::UNKNOWN);
            assert!(!facts.authorizes_packed_u8_add(&a, sum));
        }
    }
}
