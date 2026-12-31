//! Facts on incoming control paths. Numeric endpoints are inclusive f32
//! values. A failed ordered comparison also admits unordered inputs.
use super::{Demand, EClassId, FrozenGraph};
use crate::ir::{Lit, OpKind};
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq)]
/// Inclusive scalar bounds used by extraction and by bounded lattice reads.
pub struct Interval {
    lo: f32,
    hi: f32,
    unordered: bool,
}

impl Interval {
    const ALL: Self = Self {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
        unordered: true,
    };

    /// Bounds common to both demands. The result can be empty.
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        Self {
            lo: self.lo.max(other.lo),
            hi: self.hi.min(other.hi),
            unordered: self.unordered && other.unordered,
        }
    }

    /// Smallest interval containing both demands.
    #[must_use]
    pub fn hull(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            unordered: self.unordered || other.unordered,
        }
    }

    /// A single ordered sample.
    #[must_use]
    pub fn point(value: f32) -> Self {
        assert!(!value.is_nan(), "unordered interval endpoint");
        Self {
            lo: value,
            hi: value,
            unordered: false,
        }
    }

    /// Finite ordered endpoints, if this interval contains any.
    #[must_use]
    pub fn endpoints(self) -> Option<[f32; 2]> {
        (!self.unordered && self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi)
            .then_some([self.lo, self.hi])
    }

    fn implies(self, test: Self) -> Demand {
        if self.hi < test.lo || self.lo > test.hi {
            return Demand::Else;
        }
        if !self.unordered && self.lo >= test.lo && self.hi <= test.hi {
            return Demand::Then;
        }
        Demand::Either
    }
}

#[derive(Clone, Copy)]
enum Predicate {
    Compare(EClassId, Interval, Interval),
    Both(EClassId, EClassId),
    Either(EClassId, EClassId),
}

fn literal(g: &FrozenGraph, id: EClassId) -> Option<f32> {
    g.nodes(id).find_map(|n| match n.literal() {
        Some(Lit::Real(x)) if x.is_finite() => Some(x),
        _ => None,
    })
}

// A translated absolute value is the common spelling of a box axis.
// The subject is an e-class, so coordinates and procedural fields work alike.
struct Band {
    subject: EClassId,
    center: f32,
}

impl Band {
    fn of(g: &FrozenGraph, id: EClassId) -> Option<Self> {
        let distance = g.nodes(id).find(|n| n.op() == Some(OpKind::Abs))?;
        let delta = g.find(distance.children_slice()[0]);
        let shifted = g.nodes(delta).find_map(|n| {
            let [a, b] = n.children_slice() else {
                return None;
            };
            let (a, b) = (g.find(*a), g.find(*b));
            let (subject, center) = match n.op()? {
                OpKind::Sub => (a, literal(g, b)?),
                OpKind::Add => {
                    if let Some(c) = literal(g, b) {
                        (a, -c)
                    } else {
                        (b, -literal(g, a)?)
                    }
                }
                _ => return None,
            };
            Some(Self { subject, center })
        });
        Some(shifted.unwrap_or(Self {
            subject: delta,
            center: 0.,
        }))
    }

    fn preimage(&self, r: Interval) -> Interval {
        // Enclose all inputs that round to a distance inside the band,
        // including rounding of the inverse translation at large centers.
        let radius = r.hi.next_up();
        Interval {
            lo: (self.center - radius).next_down(),
            hi: (self.center + radius).next_up(),
            unordered: r.unordered,
        }
    }

    fn image(&self, r: Interval) -> Interval {
        let a = (r.lo - self.center).abs();
        let b = (r.hi - self.center).abs();
        let crosses = r.lo <= self.center && self.center <= r.hi;
        Interval {
            lo: if crosses { 0. } else { a.min(b) },
            hi: a.max(b),
            unordered: r.unordered,
        }
    }
}

fn predicate(g: &FrozenGraph, mask: EClassId) -> Option<Predicate> {
    use OpKind::{BitAnd, BitOr, Ge, Gt, Le, Lt};
    g.nodes(mask).find_map(|n| {
        let [a, b] = n.children_slice() else {
            return None;
        };
        let (a, b) = (g.find(*a), g.find(*b));
        let (lo, hi, strict) = match n.op()? {
            BitAnd => return Some(Predicate::Both(a, b)),
            BitOr => return Some(Predicate::Either(a, b)),
            Lt => (a, b, true),
            Le => (a, b, false),
            Gt => (b, a, true),
            Ge => (b, a, false),
            _ => return None,
        };
        if let Some(x) = literal(g, hi) {
            return Some(Predicate::Compare(
                lo,
                Interval {
                    hi: if strict { x.next_down() } else { x },
                    unordered: false,
                    ..Interval::ALL
                },
                Interval {
                    lo: if strict { x } else { x.next_up() },
                    ..Interval::ALL
                },
            ));
        }
        let x = literal(g, lo)?;
        Some(Predicate::Compare(
            hi,
            Interval {
                lo: if strict { x.next_up() } else { x },
                unordered: false,
                ..Interval::ALL
            },
            Interval {
                hi: if strict { x } else { x.next_down() },
                ..Interval::ALL
            },
        ))
    })
}

// Bound boolean decomposition on cyclic e-graphs. Unexplored submasks
// remain unknown. Exact mask identity works even at the depth limit.
const MASK_DEPTH: usize = 8;

#[derive(Default, Clone)]
pub(super) struct Path {
    masks: Vec<(EClassId, Demand)>,
    bounds: Vec<(EClassId, Interval)>,
}

impl Path {
    pub(super) fn is_empty(&self) -> bool {
        self.masks.is_empty() && self.bounds.is_empty()
    }

    pub(super) fn join(&mut self, incoming: &Self) -> bool {
        let size = self.masks.len() + self.bounds.len();
        self.masks.retain(|pair| incoming.masks.contains(pair));
        let mut widened = false;
        self.bounds.retain_mut(|(id, range)| {
            let Some(other) = incoming.range(*id) else {
                return false;
            };
            let hull = range.hull(other);
            widened |= hull != *range;
            *range = hull;
            true
        });
        widened || size != self.masks.len() + self.bounds.len()
    }

    fn range(&self, id: EClassId) -> Option<Interval> {
        self.bounds.iter().find(|(x, _)| *x == id).map(|&(_, r)| r)
    }

    fn restrict(&mut self, id: EClassId, constraint: Interval) {
        if let Some((_, range)) = self.bounds.iter_mut().find(|(x, _)| *x == id) {
            *range = range.intersect(constraint);
        } else {
            self.bounds.push((id, constraint));
        }
    }

    pub(super) fn branch(&self, g: &FrozenGraph, mask: EClassId, arm: Demand) -> Self {
        let mut next = self.clone();
        next.assume(g, mask, arm, MASK_DEPTH);
        next
    }

    fn assume(&mut self, g: &FrozenGraph, mask: EClassId, arm: Demand, depth: usize) {
        if self.masks.iter().any(|&(m, _)| m == mask) {
            return;
        }
        self.masks.push((mask, arm));
        if depth == 0 {
            return;
        }
        match (predicate(g, mask), arm) {
            (Some(Predicate::Both(a, b)), Demand::Then)
            | (Some(Predicate::Either(a, b)), Demand::Else) => {
                self.assume(g, a, arm, depth - 1);
                self.assume(g, b, arm, depth - 1);
            }
            (Some(Predicate::Compare(id, yes, no)), _) => {
                let constraint = arm.arms(yes, no).0;
                self.restrict(id, constraint);
                if constraint.hi.is_finite()
                    && constraint.hi >= 0.
                    && let Some(band) = Band::of(g, id)
                {
                    self.restrict(band.subject, band.preimage(constraint));
                }
            }
            _ => {}
        }
    }

    pub(super) fn demand(&self, g: &FrozenGraph, mask: EClassId) -> Demand {
        if self.is_empty() {
            return Demand::Either;
        }
        self.prove(g, mask, MASK_DEPTH)
    }

    fn prove(&self, g: &FrozenGraph, mask: EClassId, depth: usize) -> Demand {
        use Demand::{Either, Else, Then};
        if let Some(&(_, arm)) = self.masks.iter().find(|&&(m, _)| m == mask) {
            return arm;
        }
        if depth == 0 {
            return Either;
        }
        let sub = |m| self.prove(g, m, depth - 1);
        match predicate(g, mask) {
            Some(Predicate::Compare(id, test, _)) => {
                let mut range = self.range(id).unwrap_or(Interval::ALL);
                if let Some(band) = Band::of(g, id)
                    && let Some(input) = self.range(band.subject)
                {
                    range = range.intersect(band.image(input));
                }
                range.implies(test)
            }
            Some(Predicate::Both(a, b)) => match (sub(a), sub(b)) {
                (Else, _) | (_, Else) => Else,
                (Then, Then) => Then,
                _ => Either,
            },
            Some(Predicate::Either(a, b)) => match (sub(a), sub(b)) {
                (Then, _) | (_, Then) => Then,
                (Else, Else) => Else,
                _ => Either,
            },
            None => Either,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::{EGraph, ENode};

    #[test]
    fn endpoints_unordered_values_and_joined_paths() {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let ten = g.add(ENode::constant(10.));
        let twenty = g.add(ENode::constant(20.));
        let lt = g.add(ENode::apply(OpKind::Lt, &[x, ten]));
        let le = g.add(ENode::apply(OpKind::Le, &[x, ten]));
        let ge = g.add(ENode::apply(OpKind::Ge, &[x, ten]));
        let wide = g.add(ENode::apply(OpKind::Gt, &[twenty, x]));
        let g = g.as_frozen();
        let under = Path::default().branch(g, lt, Demand::Then);
        assert_eq!(under.demand(g, le), Demand::Then);
        assert_eq!(under.demand(g, ge), Demand::Else);
        let inclusive = Path::default().branch(g, le, Demand::Then);
        assert_eq!(inclusive.demand(g, lt), Demand::Either);
        let mut joined = under;
        assert!(joined.join(&inclusive));
        assert_eq!(joined.demand(g, wide), Demand::Then);
        assert_eq!(joined.demand(g, lt), Demand::Either);
        let outside = Path::default().branch(g, wide, Demand::Else);
        assert_eq!(outside.demand(g, ge), Demand::Either);
        assert_eq!(outside.demand(g, le), Demand::Else);
        assert!(joined.join(&outside));
        assert_eq!(joined.demand(g, wide), Demand::Either);
    }

    #[test]
    fn translated_masks_disjoint_or_inside_but_overlapping_is_unknown() {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let mut band = |center, radius| {
            let c = g.add(ENode::constant(center));
            let r = g.add(ENode::constant(radius));
            let u = g.add(ENode::apply(OpKind::Sub, &[x, c]));
            let d = g.add(ENode::apply(OpKind::Abs, &[u]));
            g.add(ENode::apply(OpKind::Lt, &[d, r]))
        };
        let a = band(10., 2.);
        let outer = band(11., 4.);
        let near = band(14., 3.);
        let far = band(20., 1.);
        let either = g.add(ENode::apply(OpKind::BitOr, &[outer, far]));
        let both = g.add(ENode::apply(OpKind::BitAnd, &[a, near]));
        let g = g.as_frozen();
        let path = Path::default().branch(g, a, Demand::Then);
        assert_eq!(path.demand(g, outer), Demand::Then);
        assert_eq!(path.demand(g, near), Demand::Either);
        assert_eq!(path.demand(g, far), Demand::Else);
        assert_eq!(path.demand(g, either), Demand::Then);
        assert_eq!(
            Path::default()
                .branch(g, both, Demand::Then)
                .demand(g, outer),
            Demand::Then
        );
        assert_eq!(
            Path::default().branch(g, both, Demand::Else).demand(g, a),
            Demand::Either
        );
        assert_eq!(
            Path::default()
                .branch(g, either, Demand::Else)
                .demand(g, outer),
            Demand::Else
        );
    }
}
