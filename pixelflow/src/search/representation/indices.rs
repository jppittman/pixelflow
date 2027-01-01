//! Interpret the front end's fixed-point program on an affine form.
//! Entry zero is the constant. Each remaining entry is the exact
//! difference for one increment of an independent fold index.
use super::{Arithmetic, Encoded, KnownRange, O, Result, decode, decoding_error};
use crate::ir::{ExprArena, ExprId, Fold, Monoid};

#[derive(Clone, Copy)]
/// Exact affine expression of any number of known fold indices.
/// A rejected operation remains eligible for ordinary lowering.
pub struct IndexExpr<const N: usize>(Encoded<[i64; N]>);

struct Differences;
impl<const N: usize> Arithmetic<[i64; N]> for Differences {
    fn integer(&mut self, k: i32) -> [i64; N] {
        let mut c = [0; N];
        c[0] = k.into();
        c
    }
    fn apply(&mut self, op: O, x: [i64; N], y: [i64; N]) -> Result<[i64; N]> {
        let constant = |a: &[i64; N]| a[1..].iter().all(|&v| v == 0);
        let mut out = [0; N];
        for (i, v) in out.iter_mut().enumerate() {
            *v = match op {
                O::IAdd => x[i].checked_add(y[i]),
                O::ISub => x[i].checked_sub(y[i]),
                O::IMul if constant(&x) => x[0].checked_mul(y[i]),
                O::IMul if constant(&y) => y[0].checked_mul(x[i]),
                _ => return Err("non-affine index expression"),
            }
            .ok_or("index difference overflow")?;
        }
        Ok(out)
    }
}

impl<const N: usize> IndexExpr<N> {
    /// Signed coefficients in units of 2^(-fractional bits).
    pub(super) fn coefficients(self) -> ([i64; N], u32) {
        (self.0.id, self.0.frac)
    }

    /// A literal on the same dyadic grid used by kernel lowering.
    ///
    /// # Panics
    /// A form without a constant column cannot represent a literal.
    #[must_use]
    pub fn literal(x: f32) -> Option<Self> {
        assert!(N > 0, "an affine form requires a constant column");
        Encoded::literal(x, &mut Differences).ok().map(Self)
    }
    /// A coordinate of the fold product. Axes are zero based.
    ///
    /// # Panics
    /// If the requested axis does not fit this form.
    #[must_use]
    pub fn index(axis: usize, range: impl Into<crate::ir::fold::IndexDomain>) -> Option<Self> {
        assert!(axis < N.saturating_sub(1), "index axis outside affine form");
        let indices = range.into();
        let [_, last] = indices.bounds()?;
        // Address width and the real lane's mantissa are independent.
        if indices.significant_bits() > f32::MANTISSA_DIGITS || last > i32::MAX as u64 {
            return None;
        }
        let mut id = [0; N];
        id[axis + 1] = 1;
        Some(Self(Encoded {
            id,
            mag: last,
            err: 0,
            frac: 0,
        }))
    }
    /// Require exact agreement with the original binary32 operation at
    /// each node, including both stages of a contracted multiply-add.
    #[must_use]
    pub fn binary(self, op: O, rhs: Self) -> Option<Self> {
        let x = self.0.combine(rhs.0, op, &mut Differences).ok()?;
        (x.mag <= crate::ir::Fold::EXACT_BOUND && x.err == 0).then_some(Self(x))
    }
    /// Upper bound after conversion toward zero, when the nonnegative
    /// index axes and all affine coefficients prove an unsigned result.
    #[must_use]
    pub fn unsigned_max(self) -> Option<u32> {
        self.0.id.iter().all(|&k| k >= 0).then(|| {
            u32::try_from(self.0.mag >> self.0.frac).expect("index magnitude escaped word")
        })
    }

    /// Lower bound after conversion toward zero, when the nonnegative
    /// index axes and all affine coefficients prove an unsigned result.
    #[must_use]
    pub fn unsigned_min(self) -> Option<u32> {
        self.0.id.iter().all(|&k| k >= 0).then(|| {
            u32::try_from((self.0.id[0] as u64) >> self.0.frac)
                .expect("index constant escaped word")
        })
    }

    /// Whether every axis slope is an integer and the constant offset is
    /// either an integer (`frac == 0`) or a half-integer (`frac == 1`).
    #[must_use]
    pub fn is_integer_or_half(self) -> bool {
        self.0.frac == 0 || (self.0.frac == 1 && self.0.id[1..].iter().all(|&c| c & 1 == 0))
    }

    /// Constant nonnegative integer value when this form depends on no axis.
    #[must_use]
    pub fn constant_unsigned(self) -> Option<u32> {
        (self.0.frac == 0 && self.0.id[0] >= 0 && self.0.id[1..].iter().all(|&c| c == 0))
            .then(|| u32::try_from(self.0.id[0]).ok())
            .flatten()
    }

    /// Exact `floor` for nonnegative integer or half-integer affine forms.
    #[must_use]
    pub fn floor(self) -> Option<Self> {
        if self.0.frac == 0 {
            return Some(self);
        }
        if self.0.frac == 1
            && self.0.id.iter().all(|&k| k >= 0)
            && self.0.id[1..].iter().all(|&c| c & 1 == 0)
        {
            let mut id = self.0.id;
            for c in &mut id {
                *c >>= 1;
            }
            return Some(Self(Encoded {
                id,
                mag: self.0.mag >> 1,
                err: 0,
                frac: 0,
            }));
        }
        None
    }

    /// Exact `ceil` / `round` when this form is already integer-valued.
    #[must_use]
    pub fn integer_only(self) -> Option<Self> {
        (self.0.frac == 0).then_some(self)
    }

    /// `min(self, rhs)` when both are integer constants or one constant upper
    /// bound is a proven no-op over an exact integer affine form.
    #[must_use]
    pub fn min(self, rhs: Self) -> Option<Self> {
        if let (Some(a), Some(b)) = (self.constant_unsigned(), rhs.constant_unsigned()) {
            return Self::literal(a.min(b) as f32);
        }
        if self.0.frac == 0
            && let Some(bound) = rhs.constant_unsigned()
            && self.unsigned_max().is_some_and(|hi| hi <= bound)
        {
            return Some(self);
        }
        if rhs.0.frac == 0
            && let Some(bound) = self.constant_unsigned()
            && rhs.unsigned_max().is_some_and(|hi| hi <= bound)
        {
            return Some(rhs);
        }
        None
    }

    /// `max(self, rhs)` when both are integer constants or one constant lower
    /// bound is a proven no-op over an exact integer affine form.
    #[must_use]
    pub fn max(self, rhs: Self) -> Option<Self> {
        if let (Some(a), Some(b)) = (self.constant_unsigned(), rhs.constant_unsigned()) {
            return Self::literal(a.max(b) as f32);
        }
        if self.0.frac == 0
            && let Some(bound) = rhs.constant_unsigned()
            && self.unsigned_min().is_some_and(|lo| lo >= bound)
        {
            return Some(self);
        }
        if rhs.0.frac == 0
            && let Some(bound) = self.constant_unsigned()
            && rhs.unsigned_min().is_some_and(|lo| lo >= bound)
        {
            return Some(rhs);
        }
        None
    }

    /// Whether this form is a nonnegative integer or half-integer affine
    /// expression with unit stride (`+1`) along `axis`.
    #[must_use]
    pub fn is_unit_stride_in(self, axis: usize) -> bool {
        let unit = 1i64 << self.0.frac;
        self.is_integer_or_half()
            && self.0.id.iter().all(|&k| k >= 0)
            && self.0.id[axis + 1] == unit
    }

    /// Whether this form is `col + lane` (with optional `+ 0.5` center offset)
    /// and no other offset or axis term.
    #[must_use]
    pub fn is_bare_sweep(self, col_axis: usize, lane_axis: usize) -> bool {
        if !self.is_unit_stride_in(lane_axis) {
            return false;
        }
        let unit = 1i64 << self.0.frac;
        if self.0.id[0] > i64::from(self.0.frac) || self.0.id[col_axis + 1] != unit {
            return false;
        }
        self.0
            .id
            .iter()
            .enumerate()
            .skip(1)
            .all(|(i, &c)| i == col_axis + 1 || i == lane_axis + 1 || c == 0)
    }

    /// Exact nonnegative `[lo, hi]` bounds scaled by 2 (`2 * value`), for
    /// integer (`frac == 0`) or half-integer (`frac == 1`) affine forms.
    #[must_use]
    pub fn half_bounds(self) -> Option<[u64; 2]> {
        if !self.is_integer_or_half() || !self.0.id.iter().all(|&k| k >= 0) {
            return None;
        }
        let shift = 1 - self.0.frac;
        let lo = (self.0.id[0] as u64).checked_shl(shift)?;
        let hi = self.0.mag.checked_shl(shift)?;
        Some([lo, hi])
    }

    /// Decide an exact comparison between two nonnegative integer/half-integer
    /// affine forms when their provable bounds separate completely.
    #[must_use]
    pub fn compare(self, op: O, rhs: Self) -> Option<bool> {
        let [la, ha] = self.half_bounds()?;
        let [lb, hb] = rhs.half_bounds()?;
        match op {
            O::Lt => {
                if ha < lb {
                    Some(true)
                } else if la >= hb {
                    Some(false)
                } else {
                    None
                }
            }
            O::Le => {
                if ha <= lb {
                    Some(true)
                } else if la > hb {
                    Some(false)
                } else {
                    None
                }
            }
            O::Gt => {
                if la > hb {
                    Some(true)
                } else if ha <= lb {
                    Some(false)
                } else {
                    None
                }
            }
            O::Ge => {
                if la >= hb {
                    Some(true)
                } else if ha < lb {
                    Some(false)
                } else {
                    None
                }
            }
            O::Eq => {
                if ha < lb || la > hb {
                    Some(false)
                } else if la == ha && lb == hb && la == lb {
                    Some(true)
                } else {
                    None
                }
            }
            O::Ne => {
                if ha < lb || la > hb {
                    Some(true)
                } else if la == ha && lb == hb && la == lb {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Return coefficients in target units only when every value fits
    /// the unsigned lane, with no rounding or wrap before a clamp.
    #[must_use]
    pub fn unsigned(self, frac: u8) -> Option<[u16; N]> {
        if u32::from(frac) < self.0.frac || frac > 30 {
            return None;
        }
        let x = self.0.align(&mut Differences, frac.into()).ok()?;
        if x.mag > u64::from(u16::MAX) {
            return None;
        }
        let mut out = [0; N];
        for (dst, src) in out.iter_mut().zip(x.id) {
            *dst = u16::try_from(src).ok()?;
        }
        Some(out)
    }
}

// Interpret the front end's arithmetic once. Every node builds a word
// expression. When affine, it also carries its first difference, so the
// same proof can offer a closed reduction without walking the DAG again.
type Word = (ExprId, Option<[i64; 2]>);
struct Words<'a>(&'a mut ExprArena);
impl Arithmetic<Word> for Words<'_> {
    fn integer(&mut self, k: i32) -> Word {
        (self.0.integer(k), Some(Differences.integer(k)))
    }
    fn apply(&mut self, op: O, x: Word, y: Word) -> Result<Word> {
        let id = Arithmetic::apply(self.0, op, x.0, y.0)?;
        let form =
            x.1.zip(y.1)
                .and_then(|(a, b)| Differences.apply(op, a, b).ok());
        Ok((id, form))
    }
}

/// A closed reduction may enter the e-graph only with zero error.
/// The algebra identifies both signs of real zero. Integer and mask
/// constants are never interpreted as real literals here.
#[derive(Clone, Copy)]
pub(crate) struct Exact(Encoded<Word>);
impl Exact {
    pub(crate) fn literal(x: f32, a: &mut ExprArena) -> Option<Self> {
        Encoded::literal(x, &mut Words(a)).ok().map(Self)
    }
    pub(crate) fn index(axis: u8, r: KnownRange, a: &mut ExprArena) -> Option<Self> {
        let v = a.push_var(axis);
        let id = a.push_unary(O::TruncToInt, v);
        let index = IndexExpr::<2>::index(0, r)?.0;
        Some(Self(Encoded {
            id: (id, Some(index.id)),
            mag: index.mag,
            err: 0,
            frac: 0,
        }))
    }
    pub(crate) fn binary(self, op: O, y: Self, a: &mut ExprArena) -> Option<Self> {
        let value = self.0.combine(y.0, op, &mut Words(a)).ok()?;
        (decoding_error(value.mag, value.err) == Ok(0)).then_some(Self(value))
    }

    /// All partial sums must be exact even if terms are regrouped.
    /// For extrema only the visited endpoints of an affine form matter.
    pub(crate) fn closed(self, monoid: Monoid, r: KnownRange) -> Option<f32> {
        let x = self.0;
        let [a, b] = x.id.1?.map(i128::from);
        let n = i128::from(r.len());
        let first = i128::from(r.range().start);
        let last = i128::from(r.peel_back()?.1);
        let total = match monoid {
            Monoid::SUM if self.fits_sum(r) => n * a + (n * (first + last) / 2) * b,
            Monoid::MIN => (a + b * first).min(a + b * last),
            Monoid::MAX => (a + b * first).max(a + b * last),
            _ => return None,
        };
        Some(total as f32 / (1u32 << x.frac) as f32)
    }
    fn fits_sum(self, r: KnownRange) -> bool {
        // A nonzero error can only be spent by a precision obligation.
        self.0
            .sum_bound(r.len())
            .and_then(|sum| decoding_error(sum.mag, sum.err))
            == Ok(0)
    }
    pub(crate) fn reduction(self, domain: MonoidRange, a: &mut ExprArena) -> Option<ExprId> {
        let MonoidRange {
            fold,
            monoid,
            range: r,
        } = domain;
        let value = self.0;
        let word = value.id.0;
        let (f, lo, hi) = fold.over::<ExprId>(r);
        let acc = a.push_var(f.acc().var());
        if monoid == Monoid::SUM {
            if !self.fits_sum(r) {
                return None;
            }
            let init = a.push_lit(crate::ir::Lit::Int(0));
            let step = a.push_binary(O::IAdd, acc, word);
            let total = a.push_fold(f, [lo, hi], [init, step]);
            return Some(decode(a, total, value.frac));
        }
        let term = decode(a, word, value.frac);
        let init = a.push_lit(monoid.identity());
        let step = a.push_binary(crate::ir::internal::monoid_op(monoid), acc, term);
        Some(a.push_fold(f, [lo, hi], [init, step]))
    }
}

/// A monoidal fold over a known range, ready to lower to a word accumulator.
#[derive(Copy, Clone)]
pub(crate) struct MonoidRange {
    pub(crate) fold: Fold,
    pub(crate) monoid: Monoid,
    pub(crate) range: KnownRange,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Binder, Bound, ExprArena, Monoid, requirement::Requirement};

    #[test]
    #[should_panic(expected = "index axis outside affine form")]
    fn oversized_axis_cannot_alias_the_constant_in_release() {
        IndexExpr::<2>::index(usize::MAX, KnownRange::new(0..1, 1)).expect("nonempty range");
    }

    #[test]
    #[should_panic(expected = "an affine form requires a constant column")]
    fn empty_form_rejects_a_missing_constant() {
        IndexExpr::<0>::literal(0.).expect("zero is representable");
    }

    #[test]
    fn a_sibling_fold_cannot_certify_a_free_index() {
        let mut a = ExprArena::new();
        let b = Binder::from_slot(0).unwrap();
        let i = a.push_var(b.var());
        let sum = a.push_monoid_fold((Monoid::SUM, b), [Bound::Lit(0), Bound::Lit(2)], i);
        let root = a.push_binary(O::Add, sum, i);
        let req = Requirement {
            output: None,
            inputs: vec![],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };
        assert_eq!(
            super::super::select(&a, root, &req).err(),
            Some("unbound index")
        );
        assert_eq!(
            super::super::defer(&a, root, &req).err(),
            Some("unbound index")
        );
    }

    #[test]
    fn repeated_slots_keep_the_wider_range_in_either_order() {
        let mut a = ExprArena::new();
        let b = Binder::from_slot(0).unwrap();
        let i = a.push_var(b.var());
        let scale = a.push_const(4096.);
        let product = a.push_binary(O::Mul, i, scale);
        let near = a.push_monoid_fold((Monoid::SUM, b), [Bound::Lit(0), Bound::Lit(2)], i);
        let far = a.push_monoid_fold(
            (Monoid::SUM, b),
            [Bound::Lit(1_000_000), Bound::Lit(1_000_001)],
            product,
        );
        let req = Requirement {
            output: None,
            inputs: vec![],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };
        for (x, y) in [(near, far), (far, near)] {
            let root = a.push_binary(O::Add, x, y);
            assert_eq!(
                super::super::select(&a, root, &req).err(),
                Some("signed word range exceeded")
            );
        }
    }

    #[test]
    fn value_bounds_use_the_schedule_envelope_instead_of_the_default() {
        use crate::ir::{
            arena::{UniformDecl, UniformIdentity},
            requirement::Domain,
        };
        let mut a = ExprArena::new();
        let slot = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(3.),
        });
        let upper = a.push_uniform(slot);
        let b = Binder::from_slot(0).unwrap();
        let i = a.push_var(b.var());
        let root = a.push_monoid_fold((Monoid::SUM, b), [Bound::Lit(2), Bound::Value(upper)], i);
        let mut req = Requirement {
            output: None,
            inputs: vec![Domain::Count([3, 9])],
            scheduled: 1,
            abs_error: (0, 1.try_into().unwrap()),
        };
        let range = super::super::range(a.at(root), &req).unwrap();
        assert_eq!(range, KnownRange::new(2..9, 1));
        req.scheduled = 0;
        assert!(super::super::defer(&a, root, &req).is_err());
        req.scheduled = 1;
        req.inputs[0] = Domain::Count([2, 1]);
        assert_eq!(
            super::super::defer(&a, root, &req).err(),
            Some("invalid input domain")
        );
    }

    #[test]
    fn row_batch_and_lane_reconstruct_a_centered_affine_grid() {
        type F = IndexExpr<4>;
        let y = F::index(0, KnownRange::new(0..540, 1)).unwrap();
        let col = F::index(1, KnownRange::new(0..960, 4)).unwrap();
        let lane = F::index(2, KnownRange::new(0..4, 1)).unwrap();
        let x = col.binary(O::Add, lane).unwrap();
        let centered = |axis: F, step| {
            axis.binary(O::Add, F::literal(0.5).unwrap())
                .unwrap()
                .binary(O::Mul, F::literal(step).unwrap())
                .unwrap()
        };
        let grid = centered(x, 1. / 2048.)
            .binary(O::Add, centered(y, 1. / 1024.))
            .unwrap();
        assert_eq!(grid.unsigned(14), Some([12, 16, 8, 8]));
        assert!(grid.unsigned(17).is_none(), "a complete row would overflow");
        assert!(F::index(0, KnownRange::new(0..0, 1)).is_none());
        assert!(F::literal(f32::from_bits(1)).is_none());
        assert!(F::literal(f32::INFINITY).is_none());
        assert!(F::literal(f32::NAN).is_none());
    }

    #[test]
    fn strided_nonzero_index_keeps_its_last_visited_value() {
        let mut arena = ExprArena::new();
        let b = Binder::from_slot(0).unwrap();
        let index = arena.push_var(b.var());
        let root = arena.push_monoid_strided(
            (Monoid::SUM, b, 4),
            [Bound::Lit(1), Bound::Lit(65537)],
            index,
        );
        let req = Requirement {
            output: None,
            inputs: vec![],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };
        let r = super::super::range(arena.at(root), &req).unwrap();
        assert_eq!(r.len(), 16384);
        assert_eq!(r.peel_back().unwrap().1, 65533);
        let x = IndexExpr::<2>::index(0, r).unwrap();
        assert_eq!(x.unsigned(0), Some([0, 1]));
        assert!(x.binary(O::Mul, x).is_none());
    }

    #[test]
    fn bound_of_unrelated_index_cannot_inflate_a_small_sum() {
        let mut arena = ExprArena::new();
        let i = Binder::from_slot(0).unwrap();
        let j = Binder::from_slot(1).unwrap();
        let iv = arena.push_var(i.var());
        let jv = arena.push_var(j.var());
        let c = arena.push_const(4096.);
        let product = arena.push_binary(O::Mul, iv, c);
        let a = arena.push_monoid_fold((Monoid::SUM, i), [Bound::Lit(0), Bound::Lit(3)], product);
        let b = arena.push_monoid_fold(
            (Monoid::SUM, j),
            [Bound::Lit(1_000_000), Bound::Lit(1_000_001)],
            jv,
        );
        let root = arena.push_binary(O::Add, a, b);
        let req = Requirement {
            output: None,
            inputs: vec![],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };
        let choice = super::super::select(&arena, root, &req).unwrap();
        assert_eq!(choice.error.0, 0);
    }

    #[test]
    fn products_require_constant_slope_and_every_intermediate_exact() {
        type F = IndexExpr<3>;
        let x = F::index(0, KnownRange::new(0..12, 1)).unwrap();
        let y = F::index(1, KnownRange::new(0..24, 1)).unwrap();
        assert!(x.binary(O::Mul, y).is_none());
        let t = x
            .binary(O::Add, F::literal(0.5).unwrap())
            .unwrap()
            .binary(O::Mul, F::literal(0.125).unwrap())
            .unwrap()
            .binary(O::Add, y)
            .unwrap();
        assert_eq!(t.unsigned(4), Some([1, 2, 16]));
        assert!(t.unsigned(3).is_none());
        assert!(
            x.binary(O::Add, F::literal((1u32 << 24) as f32).unwrap())
                .is_none()
        );
        assert!(t.unsigned(14).is_none());
    }
}
