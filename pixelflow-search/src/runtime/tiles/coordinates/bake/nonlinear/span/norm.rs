//! A change of frame by reflection is non-expansive. This holds even
//! when the surface normal changes arbitrarily quickly with a binding.
use super::*;
use OpKind::{Add, Div, If, Mul, Neg, Sqrt};

fn magnitude(x: Term<'_>) -> Term<'_> {
    if x.kind() == Neg { x.kids()[0] } else { x }
}

// Match components to DISTINCT summands in the squared length. In
// particular, reusing one component of a normalized vector twice is not
// evidence that the resulting vector has length at most one.
fn normalized(v: &[Term<'_>], values: &SideTable<Span>) -> bool {
    if !v.iter().all(|n| n.kind() == Div) {
        return false;
    }
    let norm = v[0].kids()[1];
    if norm.kind() != Sqrt || values[norm].0 <= 0. || !v.iter().all(|n| n.kids()[1] == norm) {
        return false;
    }
    let mut todo = vec![norm.kids()[0]];
    let mut terms: Vec<_> = v.iter().map(|n| magnitude(n.kids()[0])).collect();
    while let Some(n) = todo.pop() {
        let k = n.kids();
        if n.kind() == Add {
            // A length with n terms has n-1 additions.
            if todo.len() + 2 > terms.len() {
                return false;
            }
            todo.extend(n.children());
            continue;
        }
        let base = if n.kind() == Mul && k[0] == k[1] {
            magnitude(k[0])
        } else if matches!(*n, ExprData::Const(Lit::Real(1.))) {
            n
        } else {
            return false;
        };
        let Some(i) = terms.iter().position(|&q| q == base) else {
            return false;
        };
        terms.swap_remove(i);
    }
    terms.is_empty()
}

fn unit(v: &[Term<'_>], values: &SideTable<Span>) -> bool {
    let proof = |parts: &[Term<'_>]| {
        normalized(parts, values)
            || (parts
                .iter()
                .all(|n| matches!(**n, ExprData::Const(Lit::Real(-1. | 0. | 1.))))
                && parts
                    .iter()
                    .filter(|n| !matches!(***n, ExprData::Const(Lit::Real(0.))))
                    .count()
                    <= 1)
    };
    if v[0].kind() != If {
        return proof(v);
    }
    let guard = v[0].kids()[0];
    v.iter().all(|n| n.kind() == If && n.kids()[0] == guard)
        && [1, 2]
            .into_iter()
            .all(|i| proof(&v.iter().map(|n| n.kids()[i]).collect::<Vec<_>>()))
}

// For ||v||, ||n|| ≤ 1, ||v - 2n(v·n)||² =
// ||v||² - 4(1-||n||²)(v·n)² ≤ 1. Check every ordered pair in the dot.
pub(super) fn reflection(bounds: &Enclosures<'_>, v: Term<'_>, projected: Term<'_>) -> bool {
    if projected.kind() != Mul {
        return false;
    }
    reflection_parts(bounds, v, [projected.kids()[0], projected.kids()[1]])
}

pub(super) fn reflection_parts(
    bounds: &Enclosures<'_>,
    v: Term<'_>,
    [normal, twice]: [Term<'_>; 2],
) -> bool {
    let values = &bounds.values;
    let arena = bounds.arena;
    if twice.kind() != Mul || !matches!(*twice.kids()[1], ExprData::Const(Lit::Real(2.))) {
        return false;
    }
    let mut todo = vec![twice.kids()[0]];
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut sums = std::collections::BTreeSet::new();
    let mut found = false;
    while let Some(n) = todo.pop() {
        if n.kind() == Add {
            // Do not expand a shared sum into a tree or silently drop
            // a repeated summand from the dot product.
            if !sums.insert(arena.id_of(n)) {
                return false;
            }
            todo.extend(n.children());
        } else if n.kind() == Mul {
            let k = n.kids();
            a.push(k[0]);
            b.push(k[1]);
            found |= k[0] == v && k[1] == normal;
        } else {
            return false;
        }
    }
    found && unit(&a, values) && unit(&b, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Uniform;

    fn support(k: Kernel) -> [i64; 2] {
        let mut a = ExprArena::new();
        let root = a.splice_term(k.term());
        let mut spans = Enclosures::new(&a, [64, 32]);
        for n in a.dag().iter() {
            spans.visit(n);
        }
        spans.support(root).expect("bounded direction")
    }

    #[test]
    fn reflection_requires_all_components_and_one_branch_per_vector() {
        let k = Kernel::constant;
        let t = Uniform::new(0.).kernel();
        let v = Kernel::x().add(&t);
        let length = v.mul(&v).add(&k(1.)).sqrt();
        let x = v.div(&length);
        let y = k(1.).div(&length);
        let a = t.gt(&k(0.));
        let b = t.gt(&k(1.));
        let nx = a.select(x.clone(), k(0.));
        let ny = a.select(y.clone(), k(1.));
        let wrong = b.select(y.clone(), k(1.));
        let reflect = |v: &Kernel, m: &Kernel| {
            let dot = x.mul(&nx).add(&v.mul(m));
            x.sub(&nx.mul(&dot.mul(&k(2.))))
        };
        assert_eq!(support(reflect(&y, &ny)), [-1, 1]);
        assert_ne!(support(reflect(&x, &ny)), [-1, 1]);
        assert_ne!(support(reflect(&y, &wrong)), [-1, 1]);
    }
}
