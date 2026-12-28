//! Conservative fixed point enclosures for a cut of an immutable source DAG.
//! One unit is 2^-32. Every arithmetic endpoint rounds outwards. An opaque
//! input or a result beyond the workspace bound makes the fact unknown.
use super::*;
const ONE: i128 = 1 << 32;
const LIMIT: i128 = 1 << 61;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Range(pub i128, pub i128);
impl Range {
    fn checked(lo: i128, hi: i128) -> Option<Self> {
        assert!(lo <= hi);
        (lo >= -LIMIT && hi <= LIMIT).then_some(Self(lo, hi))
    }
    fn real(x: f32) -> Option<Self> {
        let raw = x.to_bits();
        let exp = (raw >> 23) & 255;
        if exp == 255 {
            return None;
        }
        let sig = i128::from((raw & 0x7fffff) | if exp == 0 { 0 } else { 1 << 23 });
        let shift = i32::try_from(exp.max(1)).unwrap() - 127 - 23 + 32;
        if shift > 38 {
            return None;
        }
        let (lo, hi) = if shift >= 0 {
            (sig << shift, sig << shift)
        } else {
            let d = 1i128 << (-shift);
            (sig / d, (sig + d - 1) / d)
        };
        if raw >> 31 == 0 {
            Self::checked(lo, hi)
        } else {
            Self::checked(-hi, -lo)
        }
    }
    pub(super) fn integer(n: i32) -> Self {
        let v = i128::from(n) * ONE;
        Self(v, v)
    }
    pub(super) fn exact(self) -> Option<i32> {
        (self.0 == self.1 && self.0 % ONE == 0).then(|| i32::try_from(self.0 / ONE).unwrap())
    }
    fn add(self, b: Self) -> Option<Self> {
        Self::checked(self.0 + b.0, self.1 + b.1)
    }
    fn neg(self) -> Self {
        Self(-self.1, -self.0)
    }
    fn abs(self) -> Self {
        if self.0 >= 0 {
            self
        } else if self.1 <= 0 {
            self.neg()
        } else {
            Self(0, (-self.0).max(self.1))
        }
    }
    fn mul(self, b: Self) -> Option<Self> {
        let a = [self.0 * b.0, self.0 * b.1, self.1 * b.0, self.1 * b.1];
        Self::checked(
            a.iter().min().unwrap().div_euclid(ONE),
            -(-a.iter().max().unwrap()).div_euclid(ONE),
        )
    }
    fn div(self, b: Self) -> Option<Self> {
        if b.0 <= 0 && b.1 >= 0 {
            return None;
        }
        if b.1 < 0 {
            return self.neg().div(b.neg());
        }
        let mut lo = i128::MAX;
        let mut hi = i128::MIN;
        for x in [self.0 * ONE, self.1 * ONE] {
            for y in [b.0, b.1] {
                lo = lo.min(x.div_euclid(y));
                hi = hi.max(-(-x).div_euclid(y));
            }
        }
        Self::checked(lo, hi)
    }
    fn floor(self) -> Self {
        Self(self.0.div_euclid(ONE) * ONE, self.1.div_euclid(ONE) * ONE)
    }
    fn sqrt(self) -> Option<Self> {
        if self.0 < 0 {
            return None;
        }
        let h = (self.1 * ONE).isqrt();
        Self::checked(
            (self.0 * ONE).isqrt(),
            h + i128::from(h * h != self.1 * ONE),
        )
    }
    fn less(self, b: Self) -> Self {
        if self.1 < b.0 {
            Self(ONE, ONE)
        } else if self.0 >= b.1 {
            Self(0, 0)
        } else {
            Self(0, ONE)
        }
    }
    fn invert(self) -> Self {
        Self(ONE - self.1, ONE - self.0)
    }
    fn meet(self, b: Self) -> Self {
        Self(self.0.min(b.0), self.1.min(b.1))
    }
    fn join(self, b: Self) -> Self {
        Self(self.0.max(b.0), self.1.max(b.1))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Region(pub [[u8; 2]; 2]);
impl Region {
    pub const FULL: Self = Self([[0, 63], [0, 63]]);
    pub fn bisect(self, axes: u8) -> Option<[Self; 2]> {
        let i = (0..2)
            .filter(|i| axes & (1 << i) != 0)
            .max_by_key(|&i| self.0[i][1] - self.0[i][0])?;
        let [a, b] = self.0[i];
        if a == b {
            return None;
        }
        let mut halves = [self; 2];
        halves[0].0[i][1] = (a + b) / 2;
        halves[1].0[i][0] = (a + b) / 2 + 1;
        Some(halves)
    }
}

pub(super) type Facts = Vec<Option<Range>>;
// Boolean operations are restricted to masks. Never interpret a bitwise
// operation on a real or a word as logical conjunction.
pub(super) fn mask(n: ENode) -> bool {
    matches!(n, ENode::Const(pixelflow_ir::Lit::Mask(_)))
        || matches!(
            n.op(),
            Some(OpKind::Gt | OpKind::Lt | OpKind::Ge | OpKind::Le)
        )
}
pub(super) fn enclose(
    node: ENode,
    region: Region,
    values: &Facts,
    nodes: &[Option<ENode>],
) -> Option<Range> {
    use OpKind::*;
    let (op, c) = match node {
        ENode::Var(i @ 0..=1) => {
            let [a, b] = region.0[i as usize];
            return Some(Range(i128::from(a) * ONE, i128::from(b) * ONE));
        }
        ENode::Const(pixelflow_ir::Lit::Mask(b)) => return Some(Range::integer(i32::from(b))),
        ENode::Const(_) => return Range::real(node.as_f32()?),
        ENode::Op { op, .. } => (op, node.children_slice()),
        _ => return None,
    };
    let get = |i: usize| values[c[i].index()];
    let decl = |i: usize| nodes[c[i].index()];
    if op == Sub && decl(1).is_some_and(|n| n.op() == Some(Floor) && n.children_slice() == [c[0]]) {
        return Some(Range(0, ONE));
    }
    if matches!(op, Sin | Cos) {
        return Some(Range(-ONE, ONE));
    }
    if op == If {
        return match get(0).and_then(Range::exact) {
            Some(0) => get(2),
            Some(1) => get(1),
            _ => Some(Range(get(1)?.0.min(get(2)?.0), get(1)?.1.max(get(2)?.1))),
        };
    }
    let a = get(0)?;
    match op {
        Add => a.add(get(1)?),
        Sub => a.add(get(1)?.neg()),
        Mul if c[0] == c[1] => a.abs().mul(a.abs()),
        Mul => a.mul(get(1)?),
        Div => a.div(get(1)?),
        MulAdd => a.mul(get(1)?)?.add(get(2)?),
        NegMulAdd => get(2)?.add(a.mul(get(1)?)?.neg()),
        Neg => Some(a.neg()),
        Abs => Some(a.abs()),
        Sqrt => a.sqrt(),
        Recip => Range::integer(1).div(a),
        Min => Some(a.meet(get(1)?)),
        Max => Some(a.join(get(1)?)),
        Floor => Some(a.floor()),
        Ceil => Some(a.neg().floor().neg()),
        Lt => Some(a.less(get(1)?)),
        Gt => Some(get(1)?.less(a)),
        Ge => Some(a.less(get(1)?).invert()),
        Le => Some(get(1)?.less(a).invert()),
        BitAnd | BitOr if decl(0).is_some_and(mask) && decl(1).is_some_and(mask) => {
            if op == BitAnd {
                Some(a.meet(get(1)?))
            } else {
                Some(a.join(get(1)?))
            }
        }
        _ => None,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn outward_endpoints() {
        let one = Range::integer(1);
        let third = one.div(Range::integer(3)).unwrap();
        let x = third.mul(Range::integer(3)).unwrap();
        assert!(x.0 < ONE && x.1 > ONE);
        assert!(one.div(Range(-1, 1)).is_none());
        assert_eq!(Range::real(-0.25).unwrap().floor().exact(), Some(-1));
        assert_eq!(Range::real(f32::from_bits(1)), Some(Range(0, 1)));
        assert_eq!(Range::real(1.0), Some(one));
        assert!(Range::real(f32::MAX).is_none());
    }
}
