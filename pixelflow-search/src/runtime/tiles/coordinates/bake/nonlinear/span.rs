//! Enclosures for label arguments in a finite pixel domain. A missing
//! endpoint stays unbounded until an operator proves a bound of its own.
//! In particular no frame uniform is specialized to its first binding.
use super::*;
mod norm;

#[derive(Clone, Copy, Debug)]
struct Span(f32, f32);

/// Structural identities require the original producers on every input.
#[derive(Clone, Copy)]
enum InputSource {
    Original,
    Reconstructed,
}

impl Span {
    const ANY: Self = Self(f32::NEG_INFINITY, f32::INFINITY);
    const UNIT: Self = Self(-1., 1.);

    fn support(self) -> Option<[i64; 2]> {
        let bound = CENTER_LIMIT as f32;
        (self.0 >= -bound && self.1 <= bound && self.0 <= self.1)
            .then(|| [self.0.floor() as i64, self.1.floor() as i64])
    }

    fn neg(self) -> Self {
        Self(-self.1, -self.0)
    }

    fn plus(self, y: Self) -> Self {
        Self((self.0 + y.0).next_down(), (self.1 + y.1).next_up())
    }

    fn times(self, y: Self) -> Self {
        let products = [self.0 * y.0, self.0 * y.1, self.1 * y.0, self.1 * y.1];
        if products.iter().any(|p| p.is_nan()) {
            return Self::ANY;
        }
        let lo = products.into_iter().fold(f32::INFINITY, f32::min);
        let hi = products.into_iter().fold(f32::NEG_INFINITY, f32::max);
        Self(lo.next_down(), hi.next_up())
    }

    fn square(self) -> Self {
        let a = self.0 * self.0;
        let b = self.1 * self.1;
        let lo = if self.0 <= 0. && self.1 >= 0. {
            0.
        } else {
            a.min(b).next_down().max(0.)
        };
        Self(lo, a.max(b).next_up())
    }

    fn abs(self) -> Self {
        Self(0., (-self.0).max(self.1))
    }

    fn infer(n: Term<'_>, bounds: &Enclosures<'_>, source: InputSource) -> Self {
        let exact = matches!(source, InputSource::Original);
        let values = &bounds.values;
        let extent = bounds.extent;
        use OpKind::*;
        let k = n.kids();
        let x = || values[k[0]];
        let y = || values[k[1]];
        match *n {
            ExprData::Var(i @ 0..=1) => Self(0., (extent[usize::from(i)] as f32).next_up()),
            ExprData::Const(Lit::Real(c)) if c.is_finite() => Self(c, c),
            ExprData::Op(op) => match op {
                Add => x().plus(y()),
                Sub if exact && norm::reflection(bounds, k[0], k[1]) => Self::UNIT,
                Sub => x().plus(y().neg()),
                Neg => x().neg(),
                Abs => x().abs(),
                Min => Self(x().0.min(y().0), x().1.min(y().1)),
                Max => Self(x().0.max(y().0), x().1.max(y().1)),
                If => Self(y().0.min(values[k[2]].0), y().1.max(values[k[2]].1)),
                Floor => Self(x().0.floor(), x().1.floor()),
                Sin | Cos => Self::UNIT,
                Atan2 => {
                    let hi = if y().0 >= 0. {
                        core::f32::consts::FRAC_PI_2
                    } else {
                        core::f32::consts::PI
                    };
                    Self(-hi.next_up(), hi.next_up())
                }
                Sqrt if x().0 >= 0. => {
                    Self(x().0.sqrt().next_down().max(0.), x().1.sqrt().next_up())
                }
                Mul if k[0] == k[1] => x().square(),
                Mul if exact && smooth(k[0], k[1], values) => Self(0., 1.),
                Mul => {
                    // (a*x)*x has the sign of a, even across a zero crossing.
                    if exact && k[0].kind() == Mul {
                        let m = k[0].kids();
                        if m[1] == k[1] {
                            return values[m[0]].times(y().square());
                        }
                    }
                    x().times(y())
                }
                NegMulAdd if exact && norm::reflection_parts(bounds, k[2], [k[0], k[1]]) => {
                    Self::UNIT
                }
                op if op.meaning().is_some() => op
                    .meaning()
                    .and_then(|m| {
                        m.eval(
                            |i| Some(values[k[i]]),
                            |prim, v| match prim {
                                Abs => Some(v.abs()),
                                _ => None,
                            },
                            |prim, l, r| match prim {
                                Add => Some(l.plus(r)),
                                Sub => Some(l.plus(r.neg())),
                                Mul => Some(l.times(r)),
                                _ => None,
                            },
                        )
                    })
                    .unwrap_or(Self::ANY),
                Div if exact && y().0 > 0. && normalized(bounds, k[0], k[1]) => Self::UNIT,
                Div if y().0 > 0. || y().1 < 0. => {
                    x().times(Self(y().1.recip().next_down(), y().0.recip().next_up()))
                }
                _ => Self::ANY,
            },
            _ => Self::ANY,
        }
    }
}

// The cubic x²(3−2x) is monotone on the unit interval. Both uses must
// refer to exactly the same argument.
fn smooth(square: Term<'_>, linear: Term<'_>, values: &SideTable<Span>) -> bool {
    if square.kind() != OpKind::Mul {
        return false;
    }
    let x = square.kids()[0];
    if x != square.kids()[1] || values[x].0 < 0. || values[x].1 > 1. {
        return false;
    }
    let is_two = |t: Term<'_>| matches!(*t, ExprData::Const(Lit::Real(2.)));
    let is_three = |t: Term<'_>| matches!(*t, ExprData::Const(Lit::Real(3.)));
    match linear.kind() {
        OpKind::Sub => {
            let m = linear.kids()[1];
            is_three(linear.kids()[0])
                && m.kind() == OpKind::Mul
                && m.kids()[1] == x
                && is_two(m.kids()[0])
        }
        OpKind::NegMulAdd => {
            let k = linear.kids();
            is_three(k[2]) && ((is_two(k[0]) && k[1] == x) || (k[0] == x && is_two(k[1])))
        }
        _ => false,
    }
}

// |±x / sqrt(x² + s)| ≤ 1 for nonnegative s and a positive denominator.
// The component need not itself have a known range.
fn normalized(bounds: &Enclosures<'_>, mut x: Term<'_>, norm: Term<'_>) -> bool {
    let values = &bounds.values;
    let arena = bounds.arena;
    if norm.kind() != OpKind::Sqrt {
        return false;
    }
    if x.kind() == OpKind::Neg {
        x = x.kids()[0];
    }
    let mut pending = vec![norm.kids()[0]];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(n) = pending.pop() {
        if !seen.insert(arena.id_of(n)) {
            continue;
        }
        let k = n.kids();
        if n.kind() == OpKind::Mul && k[0] == x && k[1] == x {
            return true;
        }
        if n.kind() == OpKind::Add {
            for i in 0..2 {
                if values[k[1 - i]].0 >= 0. {
                    pending.push(k[i]);
                }
            }
        }
    }
    false
}

/// Forward facts are meaningful only on the original linked DAG at its
/// frame extent. Unvisited and ineligible sites have no finite support.
pub(super) struct Enclosures<'a> {
    arena: &'a ExprArena,
    extent: [u32; 2],
    values: SideTable<Span>,
}
impl<'a> Enclosures<'a> {
    pub(super) fn new(arena: &'a ExprArena, extent: [u32; 2]) -> Self {
        Self {
            arena,
            extent,
            values: arena.dag().side_table(Span::ANY),
        }
    }
    pub(super) fn visit(&mut self, n: Term<'a>) {
        self.values[n] = Span::infer(n, self, InputSource::Original);
    }
    /// A provably dead equality arm cannot demand exact operands. Both
    /// intervals include every binding, including disjoint constant spans.
    pub(super) fn disjoint_equality(&self, test: Term<'_>) -> bool {
        if test.kind() != OpKind::Eq {
            return false;
        }
        let k = test.kids();
        let left = self.values[k[0]];
        let right = self.values[k[1]];
        left.1 < right.0 || right.1 < left.0
    }
    pub(super) fn support(&self, id: ExprId) -> Option<[i64; 2]> {
        self.values[self.arena.at(id)].support()
    }
}

impl Enclosures<'_> {
    // A visible sample must be demanded by at least one path to the root.
    // A whole slab may be omitted only if every replaced value becomes
    // irrelevant, including the opacity or guard producing that result.
    // Vary the companion axis freely. On the exterior the outermost texel
    // centers and every convex interpolation of them lie in the same hull.
    pub(super) fn visible(
        &self,
        root: ExprId,
        args: [ExprId; 2],
        sites: &std::collections::BTreeSet<ExprId>,
    ) -> [[i64; 2]; 2] {
        let a = self.arena;
        let mut facts = Enclosures::new(a, self.extent);
        let mut active = a.dag().side_table(false);
        let mut cut = a.dag().side_table(false);
        for &id in sites {
            cut[a.at(id)] = true;
        }
        let mut live = a.dag().side_table(false);
        for n in a.at(root).descendants() {
            live[n] = true;
        }
        let mut dependent = a.dag().side_table(false);
        let mut changed = a.dag().side_table(false);
        let mut suffix = Vec::new();
        for n in a.dag().iter().filter(|n| live[*n]) {
            dependent[n] = args.contains(&a.id_of(n)) || n.children().any(|c| dependent[c]);
            if dependent[n] {
                // A producer can move anywhere inside its interval.
                // Identities spanning the producer and its caller (unit
                // normals, reflections, smoothsteps) no longer follow.
                let exact = n.children().all(|c| !changed[c]);
                changed[n] = cut[n] || !exact;
                let source = if exact {
                    InputSource::Original
                } else {
                    InputSource::Reconstructed
                };
                suffix.push((n, source));
            } else {
                facts.values[n] = self.values[n];
            }
        }
        let mut exterior = |axis: usize, interval: Span| {
            for &(n, source) in &suffix {
                let id = a.id_of(n);
                let range = if id == args[axis] {
                    interval
                } else if id == args[1 - axis] {
                    Span::ANY
                } else if n.kind() == OpKind::Mul
                    && n.children().any(|c| {
                        let s = facts.values[c];
                        s.0 == 0. && s.1 == 0.
                    })
                {
                    Span(0., 0.)
                } else {
                    Span::infer(n, &facts, source)
                };
                facts.values[n] = range;
                active[n] = cut[n] || (range.0 != range.1 && n.children().any(|c| active[c]));
            }
            !active[a.at(root)]
        };
        std::array::from_fn(|axis| {
            let [mut lo, mut hi] = self.support(args[axis]).expect("finite projection");
            let mut r = 1;
            while r < -lo {
                if exterior(axis, Span(f32::NEG_INFINITY, -(r as f32))) {
                    lo = -r;
                    break;
                }
                r *= 2;
            }
            r = 1;
            while r < hi {
                if exterior(axis, Span(r as f32, f32::INFINITY)) {
                    hi = r;
                    break;
                }
                r *= 2;
            }
            [lo, hi]
        })
    }
}

/// Check a local body's domain independent of any one view. A floor
/// partitions the domain. The reader must compare its actual label at the
/// query with every contributing sample, including nested floors.
pub(super) fn piecewise(body: &Kernel) -> bool {
    use OpKind::*;
    let mut a = ExprArena::new();
    let root = a.splice_term(body.term());
    let mut bounds = Enclosures::new(&a, [1, 1]);
    for n in a.dag().iter() {
        let k = n.kids();
        match *n {
            ExprData::Var(0..=1) => {
                // The finite signed supports, including the sample halo.
                bounds.values[n] = Span(-2. * CENTER_LIMIT as f32, 2. * CENTER_LIMIT as f32);
                continue;
            }
            ExprData::Const(Lit::Real(r)) if r.is_finite() => {}
            ExprData::Op(Add | Sub | Mul | MulAdd | Abs | Min | Max | Neg | Sin | Cos | Floor) => {}
            ExprData::Op(Div) if bounds.values[k[1]].0 > 0. || bounds.values[k[1]].1 < 0. => {}
            ExprData::Op(Sqrt) if bounds.values[k[0]].0 >= 0. => {}
            ExprData::Op(Atan2) if bounds.values[k[1]].0 > 0. => {}
            _ => return false,
        }
        let mut range = Span::infer(n, &bounds, InputSource::Reconstructed);
        if n.kind() == Add && k.iter().all(|&x| bounds.values[x].0 >= 0.) {
            // The outward rounding of 0 + 0 crosses zero, but a sum of
            // nonnegative values is a valid square-root argument.
            range.0 = range.0.max(0.);
        }
        if !range.0.is_finite() || !range.1.is_finite() {
            return false;
        }
        bounds.values[n] = range;
    }
    a.at(root).kind() != Floor
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn a_reconstructed_denominator_no_longer_normalizes_its_numerator() {
        let x = Kernel::x();
        let y = Kernel::y();
        let u = x.add(&y);
        let norm = u.mul(&u).add(&Kernel::constant(1.)).sqrt();
        let value = u
            .div(&norm)
            .sub(&Kernel::constant(2.))
            .max(&Kernel::constant(0.));
        let mut arena = ExprArena::new();
        let root = arena.splice_term(value.term());
        let cut = arena.splice_term(norm.term());
        let args = [x, y].map(|k| arena.splice_term(k.term()));
        let mut ranges = Enclosures::new(&arena, [256, 128]);
        for n in arena.dag().iter() {
            ranges.visit(n);
        }
        assert_eq!(
            ranges.visible(root, args, &BTreeSet::from([cut])),
            [[0, 256], [0, 128]]
        );
    }
}
