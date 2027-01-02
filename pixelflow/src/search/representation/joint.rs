//! Exact joint coordinate classes of a settled pointwise expression.
//! A cut c + a*x + b*y with b = s*a has the same value at (x,y) and
//! (x+s*y,0). Any pure consumer of cuts with the same s inherits that
//! equality. The producer evaluates the original DAG on a single row.

use crate::ir::Traversal as _;
use super::{IndexExpr, O, Term as Expr};
use crate::ir::variance::{labels, live_children, uses_from};
use crate::ir::{
    Binder, ExprData, Fold, KnownRange, bounds, Lit, SideTable, Term, arena::UniformDecl,
};
use std::collections::BTreeMap;

/// An overlapping row strip for one expression, extent and sample origin.
/// Both dimensions use the lattice's pixel-index type. Row y starts at
/// offset `y * step`. Every offset in `0..keys` has at least one reader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JointKey {
    shape: bounds::Axes,
    step: u32,
    keys: u32,
}

impl JointKey {
    /// Prove equality on both the requested grid and the extended producer
    /// row. Returns `None` without a common exact cut or overlapping rows.
    /// No equality is exported outside these two domains.
    #[must_use]
    pub fn prove(term: Term<'_>, shape: bounds::Axes, origin: [f32; 2]) -> Option<Self> {
        let [width, height] = shape.extent();
        // The dyadic form has one zero. A negative-zero seed may expose
        // different bits when a zero coordinate increment is elided.
        if width < 2
            || height < 2
            || origin
                .iter()
                .any(|v| !v.is_finite() || v.to_bits() == (-0.0f32).to_bits())
        {
            return None;
        }
        let grid = Grid::new(shape, origin)?;
        let step = slope(term, [grid, grid])?;
        let (key, strip) = Self::strip(shape, step, origin)?;
        // Require one common cut, with the same syntax and coefficients
        // certified on both domains. Separate proofs could pick different cuts.
        (slope(term, [grid, strip])? == step).then_some(key)
    }

    fn strip(shape: bounds::Axes, step: u32, origin: [f32; 2]) -> Option<(Self, Grid)> {
        let [width, height] = shape.extent();
        if step == 0 || step >= width || height < 2 {
            return None;
        }
        let keys = width.checked_add(step.checked_mul(height - 1)?)?;
        let strip = Grid::new(bounds::fixed([keys, 1]), origin)?;
        Some((Self { shape, step, keys }, strip))
    }

    /// For each binding, a strip reproduces the value of its cut on the
    /// frame. Keep closed prefixes at a change of lifetime, even when the
    /// reader has the same key. No free index can escape its binder.
    pub(crate) fn boundaries<'a>(
        term: Term<'a>,
        shape: bounds::Axes,
        varies: &dyn Fn(&UniformDecl) -> bool,
    ) -> Vec<(Expr<'a>, Sort, Self)> {
        let [width, height] = shape.extent();
        if width < 2 || height < 2 {
            return Vec::new();
        }
        let origin = [0.5; 2];
        let Some(grid) = Grid::new(shape, origin) else {
            return Vec::new();
        };
        let root = term.node();
        let dag = root.dag();
        let (live, facts) = analyze(&[root], [grid, grid]);
        let key = |n| {
            facts[n].and_then(|f| match f.key {
                Some([Some(s)]) if s < width => Some(s),
                _ => None,
            })
        };
        // An interior gather would open an otherwise closed output ABI
        // and preclude the contiguous row-copy implementation.
        if key(root).is_some()
            && term.env().uniforms.is_empty()
            && term.env().buffers.is_empty()
            && Self::prove(term, shape, origin).is_some()
        {
            return Vec::new();
        }
        let dynamic = crate::ir::variance::binding_changes(
            term,
            |u| u.default.is_none() || varies(u),
            |_| true,
        );
        let mut boundary = dag.side_table(false);
        let mut reader = dag.side_table(None);
        // Include edges to unsupported readers, but never to dead terms
        // left behind by an earlier rebuild of the arena.
        for n in dag.iter().filter(|&n| live[n] != 0) {
            for c in live_children(n) {
                if let Some(s) = key(c) {
                    boundary[c] |= key(n) != Some(s)
                        || (dynamic[n] && !dynamic[c])
                        || facts[c].map(|f| f.sort) != facts[n].map(|f| f.sort)
                        || matches!(*n, ExprData::Fold(_))
                        || reader[c].is_some_and(|r| r != n);
                    reader[c] = Some(n);
                }
            }
        }
        let mut groups = BTreeMap::<u32, Vec<_>>::new();
        for n in dag.iter().filter(|&n| boundary[n]) {
            if n.free_index().is_none() {
                groups
                    .entry(key(n).expect("missing joint step"))
                    .or_default()
                    .push(n);
            }
        }
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "JOINT_GRID reachable={} strips={} slopes={} sites={}",
                dag.iter().filter(|&n| live[n] != 0).count(),
                dag.iter().filter(|&n| key(n).is_some()).count(),
                groups.len(),
                groups.values().map(Vec::len).sum::<usize>(),
            );
        }
        // Recheck the extended row once per slope, sharing the proof of
        // common ancestors across closed and changing cuts.
        let mut out = Vec::new();
        for (step, sites) in groups {
            let Some((key, strip)) = Self::strip(shape, step, origin) else {
                continue;
            };
            let (_, checked) = analyze(&sites, [grid, strip]);
            for site in sites {
                if let Some(f) = checked[site]
                    && f.key == Some([Some(step)])
                {
                    out.push((site, f.sort, key));
                }
            }
        }
        out
    }

    /// Exact coordinate witnesses for the current integer demand. The
    /// same affine proof recognizes identity arguments after composition.
    pub(crate) fn integer_images(
        term: Term<'_>,
        shape: bounds::Axes,
    ) -> SideTable<crate::ir::variance::SpatialImage> {
        let extent = shape.extent();
        let origin = [0.; 2];
        let grid = Grid::new(shape, origin).expect("integer demand must be exactly representable");
        let (_, facts) = analyze(&[term.node()], [grid, grid]);
        crate::ir::variance::spatial_images(
            term,
            |n| {
                let fact = facts[n]?;
                let linear = fact.form?;
                if fact.sort != Sort::Real || linear.may_negative_zero {
                    return None;
                }
                let ([base, x, y], frac) = linear.forms[0].coefficients();
                let unit = 1_i64.checked_shl(frac)?;
                match (base, x, y) {
                    (0, a, 0) if a == unit => Some((0, extent[0])),
                    (0, 0, b) if b == unit => Some((1, extent[1])),
                    _ => None,
                }
            },
            |t| {
                let [Some(step)] = facts[t.node()]?.key? else {
                    return None;
                };
                let (key, strip) = Self::strip(shape, step, origin)?;
                (slope(t, [grid, strip])? == step).then_some((step as usize, key.keys() as usize))
            },
        )
    }

    /// Original consumer lattice.
    #[must_use]
    pub fn shape(&self) -> bounds::Axes {
        self.shape
    }

    /// Distance in words between consecutive row starts.
    #[must_use]
    pub fn step(self) -> u32 {
        self.step
    }

    /// Width of the single producer row, in words.
    #[must_use]
    pub fn keys(self) -> u32 {
        self.keys
    }
}

type Form = IndexExpr<3>;

#[derive(Clone, Copy)]
struct Grid([Form; 2]);

impl Grid {
    fn new(shape: bounds::Axes, origin: [f32; 2]) -> Option<Self> {
        let coord = |axis: usize| {
            let extent = u64::from(shape.extent()[axis]);
            if extent > Fold::EXACT_BOUND {
                return None;
            }
            let index = Form::index(axis, KnownRange::new(0..extent, 1))?;
            index.binary(O::Add, Form::literal(origin[axis])?)
        };
        Some(Self([coord(0)?, coord(1)?]))
    }
}

/// Each form denotes the same affine expression, bounded on its own domain.
#[derive(Clone, Copy)]
struct Linear {
    forms: [Form; 2],
    // A mathematical zero alone cannot certify the bits of a signed zero.
    may_negative: bool,
    may_negative_zero: bool,
}

impl Linear {
    fn literal(v: f32) -> Option<Self> {
        Some(Self {
            forms: [Form::literal(v)?; 2],
            may_negative: v.is_sign_negative(),
            may_negative_zero: v.to_bits() == (-0.0f32).to_bits(),
        })
    }

    fn binary(self, op: O, rhs: Self) -> Option<Self> {
        let pair = |i: usize| self.forms[i].binary(op, rhs.forms[i]);
        let forms = [pair(0)?, pair(1)?];
        let may_negative = self.may_negative || rhs.may_negative;
        let may_negative_zero = match op {
            O::Add => self.may_negative_zero && rhs.may_negative_zero,
            O::Sub => self.may_negative_zero,
            O::Mul => may_negative,
            _ => unreachable!("only affine arithmetic participates in a cut"),
        };
        Some(Self {
            forms,
            may_negative: may_negative || op == O::Sub,
            may_negative_zero,
        })
    }

    fn integral(self) -> Option<Self> {
        let (c, f) = self.forms[0].coefficients();
        c.iter().all(|x| x % (1_i64 << f) == 0).then_some(Self {
            may_negative_zero: false,
            ..self
        })
    }

    fn key(self) -> Dependence {
        let ([_, x, y], _) = self.forms[0].coefficients();
        if self.may_negative_zero {
            return None;
        }
        if x == 0 && y == 0 {
            return Some([None]);
        }
        if let Some(step) = y.checked_div(x)
            && y.checked_rem(x) == Some(0)
            && step > 0
            && let Ok(step) = u32::try_from(step)
        {
            return Some([Some(step)]);
        }
        None
    }
}

// A strip admits one distinct slope. Two different slopes exceed the cut.
type Dependence = Option<[Option<u32>; 1]>;

// A raw arena can be built without the author's typed wrappers. In
// particular, IAdd(X,Y) adds the representations of two reals. Treating
// that circuit as a real addition would manufacture a false cut.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum Sort {
    Real,
    Word,
    Mask,
}

impl Sort {
    fn result(op: O, inputs: &[Self]) -> Option<Self> {
        use Sort::{Mask, Real, Word};
        Some(match (op, inputs) {
            (O::Bits | O::TruncToInt, [Real]) => Word,
            (O::Float | O::IntToFloat, [Word]) => Real,
            (O::Popcount, [Word]) => Word,
            (
                O::IAdd
                | O::ISub
                | O::IMul
                | O::IMax
                | O::IMin
                | O::UAddSat
                | O::UMin
                | O::BitAnd
                | O::BitOr
                | O::BitXor,
                [Word, Word],
            ) => Word,
            (O::BitAnd | O::BitOr, [Mask, Mask]) => Mask,
            (O::Shl | O::Shr | O::Sar, [Word, Real]) => Word,
            (O::BitMatXor | O::BitMatOr, [Word, Word, Word]) => Word,
            (O::If, [Mask, a, b]) if a == b => *a,
            (O::Lt | O::Le | O::Gt | O::Ge | O::Eq | O::Ne, [Real, Real]) => Mask,
            (O::AbsLt | O::AbsLe | O::AbsGt | O::AbsGe, [Real, Real]) => Mask,
            (op, [Real, Real, Real])
                if op
                    .meaning()
                    .is_some_and(|m| m.all_ops(|p| matches!(p, O::Add | O::Sub | O::Mul))) =>
            {
                Real
            }
            (
                O::Add
                | O::Sub
                | O::Mul
                | O::Div
                | O::Min
                | O::Max
                | O::Pow
                | O::Atan2
                | O::AbsDiff,
                [Real, Real],
            ) => Real,
            (
                O::Neg
                | O::Sqrt
                | O::Rsqrt
                | O::Abs
                | O::Recip
                | O::Floor
                | O::Ceil
                | O::Round
                | O::Sin
                | O::Cos
                | O::Tan
                | O::Asin
                | O::Acos
                | O::Atan
                | O::Exp
                | O::Exp2
                | O::Ln
                | O::Log2
                | O::Log10,
                [Real],
            ) => Real,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy)]
struct Fact {
    form: Option<Linear>,
    key: Dependence,
    sort: Sort,
}

fn linear(op: O, inputs: &[Fact]) -> Option<Linear> {
    match (op, inputs) {
        (O::Add | O::Sub | O::Mul, [a, b]) => a.form?.binary(op, b.form?),
        (op, args) if op.meaning().is_some() => op.meaning()?.eval(
            |i| args.get(i)?.form,
            |_, _| None,
            |prim, l, r| l.binary(prim, r),
        ),
        (O::Neg, [a]) => a.form?.binary(O::Mul, Linear::literal(-1.)?),
        (O::TruncToInt | O::IntToFloat, [a]) => a.form?.integral(),
        (O::IAdd | O::ISub | O::IMul, [a, b]) => {
            let real = match op {
                O::IAdd => O::Add,
                O::ISub => O::Sub,
                _ => O::Mul,
            };
            a.form?.binary(real, b.form?)?.integral()
        }
        _ => None,
    }
}

// Failure belongs to a node and its users. An open parent does not
// invalidate the closed fragments underneath it.
fn analyze(roots: &[Expr<'_>], grids: [Grid; 2]) -> (SideTable<usize>, SideTable<Option<Fact>>) {
    let live = uses_from(roots);
    let dag = roots[0].dag();
    let mut facts: SideTable<Option<Fact>> = dag.side_table(None);
    for n in dag.iter().filter(|&n| live[n] != 0) {
        facts[n] = node_fact(n, grids, &facts);
    }
    (live, facts)
}

fn node_fact(n: Expr<'_>, grids: [Grid; 2], facts: &SideTable<Option<Fact>>) -> Option<Fact> {
    let (form, inherited, sort) = match *n {
        ExprData::Const(lit) => {
            let (form, sort) = match lit {
                Lit::Real(x) if x.is_finite() => (Linear::literal(x), Sort::Real),
                Lit::Real(_) => return None,
                Lit::Int(x) if u64::from(x.unsigned_abs()) <= Fold::EXACT_BOUND => {
                    (Linear::literal(x as f32), Sort::Word)
                }
                Lit::Int(_) => (None, Sort::Word),
                Lit::Mask(_) => (None, Sort::Mask),
            };
            (form, Some([None]), sort)
        }
        ExprData::Var(i @ 0..=1) => {
            let forms = grids.map(|g| g.0[usize::from(i)]);
            let ([start, ..], _) = forms[0].coefficients();
            (
                Some(Linear {
                    forms,
                    may_negative: start < 0,
                    may_negative_zero: false,
                }),
                None,
                Sort::Real,
            )
        }
        // Compare matching iterations at the same frame binding. Neither
        // input is a literal coefficient for the affine proof.
        ExprData::Uniform(_) => (None, Some([None]), Sort::Real),
        ExprData::Var(i) if Binder::from_var(i).is_some() => (None, Some([None]), Sort::Real),
        ExprData::Fold(_) => {
            let mut ports = live_children(n);
            let init_node = ports.next().expect("fold residual needs init");
            let init = facts[init_node].or_else(|| match *init_node {
                ExprData::Const(Lit::Real(_)) => Some(Fact {
                    form: None,
                    key: Some([None]),
                    sort: Sort::Real,
                }),
                _ => None,
            })?;
            // An empty fold has only its initializer. Compare the same
            // iteration at both points, keeping all live endpoint keys.
            let Some(step) = ports.next() else {
                return Some(init);
            };
            let step = facts[step]?;
            if step.sort != init.sort {
                return None;
            }
            let mut key = labels([init.key, step.key]);
            for c in ports {
                let end = facts[c]?;
                if end.sort != Sort::Real {
                    return None;
                }
                key = labels([key, end.key]);
            }
            (None, key, init.sort)
        }
        ExprData::Op(op) => {
            if n.child_count() != op.arity() {
                return None;
            }
            if matches!(op, O::Shl | O::Shr | O::Sar) {
                crate::ir::ShiftCount::from_literal(n.kids()[1].as_f32()?)?;
            }
            let mut inputs = [Fact {
                form: None,
                key: Some([None]),
                sort: Sort::Real,
            }; 3];
            for (arg, kid) in inputs.iter_mut().zip(live_children(n)) {
                *arg = facts[kid]?;
            }
            let sorts = inputs.map(|arg| arg.sort);
            let args = inputs.get(..op.arity())?;
            let sort = Sort::result(op, &sorts[..args.len()])?;
            let key = labels(args.iter().map(|f| f.key));
            (linear(op, args), key, sort)
        }
        _ => return None,
    };
    let key = match inherited {
        None => form.map_or(inherited, Linear::key),
        _ => inherited,
    };
    Some(Fact { form, key, sort })
}

fn slope(term: Term<'_>, grids: [Grid; 2]) -> Option<u32> {
    let root = term.node();
    // Whole-image row copy is restricted to closed pointwise programs.
    // Only the frame table path below a reader can carry bind-time inputs.
    if root.descendants().any(|n| {
        matches!(
            *n,
            ExprData::Uniform(_) | ExprData::Fold(_) | ExprData::Var(2..)
        )
    }) {
        return None;
    }
    let (_, facts) = analyze(&[root], grids);
    match facts[root]?.key {
        Some([Some(step)]) => Some(step),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExprArena, ExprId, Kernel, Uniform};

    const SHAPE: bounds::Axes = bounds::fixed([8, 32]);

    fn cut(a: &mut ExprArena, scale: [f32; 2]) -> ExprId {
        let x = a.push_var(0);
        let y = a.push_var(1);
        let [sx, sy] = scale.map(|v| a.push_const(v));
        let u = a.push_binary(O::Mul, x, sx);
        a.push_ternary(O::MulAdd, y, sy, u)
    }

    #[test]
    fn fold_requires_one_strip_for_init_and_step_unless_empty() {
        use crate::ir::Bound;
        let mut a = ExprArena::new();
        let init = cut(&mut a, [1., 2.]);
        let step = cut(&mut a, [1., 3.]);
        let fold = Fold::new(Binder::from_slot(0).unwrap(), Binder::from_slot(1).unwrap());
        let grid = Grid::new(SHAPE, [0.5; 2]).unwrap();
        for (trips, expected) in [(0, Some([Some(2)])), (3, None)] {
            let root = a.push_fold(fold, [Bound::Lit(0), Bound::Lit(trips)], [init, step]);
            let (_, facts) = analyze(&[a.at(root)], [grid, grid]);
            assert_eq!(facts[a.at(root)].unwrap().key, expected);
        }
    }

    #[test]
    fn joint_reduction_keeps_its_binder_and_refuses_a_second_slope() {
        use crate::ir::{Bound, Monoid};
        let mut a = ExprArena::new();
        let binder = Binder::from_slot(0).unwrap();
        let xy = cut(&mut a, [1., 2.]);
        let i = a.push_var(binder.var());
        let indexed = a.push_binary(O::Add, xy, i);
        let body = a.push_unary(O::Sin, indexed);
        let other = cut(&mut a, [1., 3.]);
        for op in [Monoid::SUM, Monoid::MIN, Monoid::MAX, Monoid::PRODUCT] {
            let sum = a.push_monoid_strided((op, binder, 3), [Bound::Lit(2), Bound::Lit(14)], body);
            let mixed = a.push_binary(O::Add, other, sum);
            let x = a.push_var(0);
            let root = a.push_binary(O::Add, mixed, x);
            let candidates = JointKey::boundaries(a.term(root), SHAPE, &|_| true);
            assert!(
                candidates
                    .iter()
                    .any(|(s, _, k)| *s == a.at(sum) && k.step() == 2)
            );
            assert!(
                candidates
                    .iter()
                    .any(|(s, _, k)| *s == a.at(other) && k.step() == 3)
            );
            assert!(
                candidates
                    .iter()
                    .all(|(s, _, _)| *s != a.at(mixed) && s.free_index().is_none())
            );
        }
    }

    #[test]
    fn reconstructs_every_packed_word_of_a_centered_gradient() {
        let mut a = ExprArena::new();
        let q = cut(&mut a, [1. / 2048., 1. / 1024.]);
        let one = a.push_const(1.);
        let clamped = a.push_binary(O::Min, q, one);
        let scale = a.push_const(16384.);
        let scaled = a.push_binary(O::Mul, clamped, scale);
        let word = a.push_unary(O::TruncToInt, scaled);
        let square = a.push_binary(O::IMul, word, word);
        let count = a.push_const(14.);
        let red = a.push_binary(O::Sar, square, count);
        let mask = a.push_lit(Lit::Int(0xff00_0000_u32 as i32));
        let packed = a.push_binary(O::BitOr, red, mask);
        let out = a.push_unary(O::Float, packed);
        let shape = bounds::fixed([960, 540]);
        let key = JointKey::prove(a.term(out), shape, [0.5, 0.5]).unwrap();
        assert_eq!(key.shape(), shape);
        assert_eq!(key.step(), 2);
        assert_eq!(key.keys(), 2038);
        let pixel = |x: u32, y: u32| {
            let q = (12 + 8 * x + 16 * y).min(16384);
            ((q * q) >> 14) | 0xff00_0000
        };
        let strip: Vec<_> = (0..key.keys()).map(|x| pixel(x, 0)).collect();
        for y in 0..540 {
            for x in 0..960 {
                assert_eq!(strip[(x + key.step() * y) as usize], pixel(x, y));
            }
        }
    }

    #[test]
    fn independent_cuts_must_agree_and_cover_every_varying_operand() {
        let mut a = ExprArena::new();
        let p = cut(&mut a, [2., 4.]);
        let p = a.push_unary(O::Sin, p);
        let q = cut(&mut a, [3., 6.]);
        let q = a.push_unary(O::Cos, q);
        let shared = a.push_binary(O::Mul, p, q);
        let r = cut(&mut a, [1., 3.]);
        let conflict = a.push_binary(O::Add, shared, r);
        let x = a.push_var(0);
        let varying = a.push_binary(O::Add, shared, x);
        let condition = a.push_binary(O::Lt, x, r);
        let branch = a.push_ternary(O::If, condition, p, q);
        let proof = |id| JointKey::prove(a.term(id), SHAPE, [3.5, 1.25]);
        assert_eq!(proof(shared).unwrap().step(), 2);
        for root in [conflict, varying, branch] {
            assert!(proof(root).is_none());
        }
    }

    #[test]
    fn original_bounds_alone_cannot_certify_a_longer_producer_row() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        // Both products are exact on 0..8. The second loses low bits
        // toward the end of the longer strip even though the slopes cancel.
        let large = a.push_const(524_288.);
        let less = a.push_const(524_287.);
        let wide = a.push_binary(O::Mul, x, large);
        let near = a.push_binary(O::Mul, x, less);
        let delta = a.push_binary(O::Sub, wide, near);
        let two = a.push_const(2.);
        let root = a.push_ternary(O::MulAdd, y, two, delta);
        let g = Grid::new(SHAPE, [0.; 2]).unwrap();
        assert_eq!(slope(a.term(root), [g, g]), Some(2));
        assert!(JointKey::prove(a.term(root), SHAPE, [0.; 2]).is_none());
    }

    #[test]
    fn requires_a_positive_integral_overlapping_step_and_exact_coordinates() {
        let mut a = ExprArena::new();
        for scale in [[0., 1.], [1., 0.], [1., -1.], [2., 3.], [1., 8.], [1., 0.1]] {
            let q = cut(&mut a, scale);
            assert!(
                JointKey::prove(a.term(q), SHAPE, [0.; 2]).is_none(),
                "{scale:?}"
            );
        }
        let q = cut(&mut a, [1., 2.]);
        for origin in [
            [0.1, 0.],
            [-0., 0.],
            [0., -0.],
            [0., f32::NAN],
            [f32::INFINITY, 0.],
        ] {
            assert!(JointKey::prove(a.term(q), SHAPE, origin).is_none());
        }
        for extent in [[0, 2], [2, 1], [5, 0], [8, u32::MAX]] {
            assert!(JointKey::prove(a.term(q), bounds::fixed(extent), [0.; 2]).is_none());
        }
    }

    #[test]
    fn a_word_sum_requires_proven_integer_inputs() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let ix = a.push_unary(O::TruncToInt, x);
        let iy = a.push_unary(O::TruncToInt, y);
        let good = a.push_binary(O::IAdd, ix, iy);
        let raw = a.push_binary(O::IAdd, x, y);
        let mixed = a.push_binary(O::Add, x, iy);
        let cast = a.push_unary(O::IntToFloat, x);
        let invalid = a.push_binary(O::Add, cast, y);
        let int = a.push_lit(Lit::Int(2));
        let bad_fma = a.push_ternary(O::MulAdd, y, int, x);
        let rounded = a.push_lit(Lit::Int(16_777_217));
        let offset = a.push_binary(O::IAdd, ix, rounded);
        let shifted = a.push_binary(O::ISub, offset, rounded);
        let over = a.push_binary(O::IAdd, shifted, iy);
        let prove = |id| JointKey::prove(a.term(id), SHAPE, [0.; 2]);
        assert_eq!(prove(good).unwrap().step(), 1);
        assert!(JointKey::prove(a.term(good), SHAPE, [0.5; 2]).is_none());
        for bad in [raw, mixed, invalid, bad_fma, over] {
            assert!(prove(bad).is_none());
        }
    }

    #[test]
    fn opaque_consumers_cannot_ignore_the_sign_of_zero() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let d = a.push_binary(O::Sub, x, y);
        let zero = a.push_const(0.);
        let z = a.push_binary(O::Mul, d, zero);
        let bits = a.push_unary(O::Bits, z);
        let q = a.push_binary(O::Add, x, y);
        let common = a.push_unary(O::Bits, q);
        let out = a.push_binary(O::BitXor, bits, common);
        assert!(JointKey::prove(a.term(out), SHAPE, [0.; 2]).is_none());
    }

    #[test]
    fn refuses_names_unresolved_values_and_reductions() {
        let cut = Kernel::x().add(&Kernel::y());
        let uniform = Uniform::new(7.);
        for field in [
            cut.by_ref(),
            cut.add(&uniform.kernel()),
            Kernel::sum_over(2, |i| cut.add(i)),
        ] {
            assert!(JointKey::prove(field.term(), SHAPE, [0.; 2]).is_none());
        }
    }
}
