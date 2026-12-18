//! Finite folds weighted by an action. A field describes the whole sum or
//! other commutative reduction. Pricing determines which digits are shared.
use super::{Pricing, ProductCost, ProductField, Rates, Schedule, Source, Stages, Use, quotient};
use crate::{Kernel as K, Lattice, LatticeKernel, Monoid};
use alloc::vec;
use pixelflow_ir::Fold;
use pixelflow_search::egraph::quotient::polynomial::Polynomial;

/// A cyclic action by endomorphisms of a componentwise commutative monoid.
///
/// Implementations supply expressions, never samples. For all vectors v,w
/// and residues s,t, R(0)v = v, R(s+t)v = R(s)(R(t)v) modulo the stated
/// period, and R(s)(v ⊕ w) = R(s)v ⊕ R(s)w. R must preserve the identity.
/// The law is a contract of the implementation. Do not read extra inputs,
/// lattice axes or state inside the action. Open data belongs to the source.
pub trait Action {
    /// Number of components required for one value.
    fn components(&self) -> u32;
    /// A positive period of this action, in the exact integer domain.
    fn period(&self) -> u32;
    /// The monoid on which this action distributes.
    fn monoid(&self) -> Monoid {
        Monoid::SUM
    }
    /// Produce component c of R(t)v, given an expression for v at any component.
    fn apply(&self, t: &K, c: &K, v: &dyn Fn(&K) -> K) -> K;
}

/// At each x, reduce R(P(i,x)) value(i) over i in the horizontal domain.
/// The vertical axis enumerates components. P is an integer polynomial
/// written with X for i and Y for x. It is interpreted modulo the period.
pub struct Weighted<A> {
    value: K,
    exponent: Polynomial,
    action: A,
}

fn k(i: u32) -> K {
    K::constant(i as f32)
}

fn rem(x: &K, m: u32) -> K {
    if m == 1 {
        return k(0);
    }
    x.sub(&quotient(x, m).mul(&k(m)))
}

/// Arithmetic on *expressions* in the residue ring. The upper bound is
/// inclusive. Keep all integer intermediates exact, even if their naive
/// product would lose low digits in a floating-point lane.
#[derive(Clone)]
struct Residue {
    value: K,
    max: u32,
}
impl Residue {
    fn literal(i: u32) -> Self {
        Self {
            value: k(i),
            max: i,
        }
    }
    fn new(x: &K, bound: u32, m: u32) -> Self {
        if bound < m {
            Self {
                value: x.clone(),
                max: bound,
            }
        } else {
            Self {
                value: rem(x, m),
                max: m - 1,
            }
        }
    }
    fn add(&self, rhs: &Self, m: u32) -> Self {
        if self.max == 0 {
            return rhs.clone();
        }
        if rhs.max == 0 {
            return self.clone();
        }
        let max = self.max + rhs.max;
        let sum = self.value.add(&rhs.value);
        if max < m {
            return Self { value: sum, max };
        }
        // In the upper arm the unreduced sum might not be representable.
        let gap = k(m).sub(&rhs.value);
        let value = self.value.ge(&gap).select(self.value.sub(&gap), sum);
        Self { value, max: m - 1 }
    }
    fn mul(&self, rhs: &Self, m: u32) -> Self {
        let bound = u64::from(self.max) * u64::from(rhs.max);
        if bound == 0 {
            return Self::literal(0);
        }
        if bound < Fold::EXACT_BOUND {
            return Self::new(&self.value.mul(&rhs.value), bound as u32, m);
        }
        // Binary expansion builds a finite expression over the same lattice.
        // Every doubling reduces before another operation can consume it.
        let (a, b) = if self.max < rhs.max {
            (rhs, self)
        } else {
            (self, rhs)
        };
        let mut result = Self::literal(0);
        for bit in (0..=b.max.ilog2()).rev() {
            if result.max != 0 {
                result = result.add(&result, m);
            }
            let next = result.add(a, m);
            let one = rem(&quotient(&b.value, 1 << bit), 2).gt(&k(0));
            result = Self {
                value: one.select(next.value, result.value),
                max: next.max.max(result.max),
            };
        }
        result
    }
    fn pow(&self, mut degree: u32, m: u32) -> Self {
        if degree == 1 {
            return self.clone();
        }
        let mut base = self.clone();
        let mut result = Self::literal(1 % m);
        while degree != 0 {
            if degree & 1 == 1 {
                result = result.mul(&base, m);
            }
            degree >>= 1;
            if degree != 0 {
                base = base.mul(&base, m);
            }
        }
        result
    }
}

struct Cost {
    width: u32,
    usage: Use,
    points: u64,
    rates: Rates,
}
impl ProductCost for Cost {
    fn direct(&self) -> Option<u64> {
        Some(self.factor(0, 0, self.width))
    }
    fn factor(&self, _: u32, _: u32, radix: u32) -> u64 {
        let visits = u128::from(self.points + u64::from(self.rates.occupancy)) * u128::from(radix);
        // A term computes a residue, a component transformation and
        // a reduction. Charge a minimum for preparing each new plane.
        // These heuristic ratios affect selection only. See the paired
        // timings in docs/results/2026-12-17-periodic-actions.md.
        const TERM: u128 = 64;
        const PLANE: u128 = 128 * TERM;
        let setup = match self.usage {
            Use::Prepared => 0,
            Use::Once => u128::from(self.rates.setup) + TERM * u128::from(self.rates.expansion),
        };
        let total = setup
            + u128::from(self.rates.launch).max(PLANE)
            + visits * TERM
            + u128::from(self.points) * u128::from(self.rates.index);
        total.min(u128::from(u64::MAX)) as u64
    }
}

impl<A: Action> Weighted<A> {
    /// Construct a weighted reduction without sampling the input.
    pub fn new(value: K, index: &K, action: A) -> Result<Self, &'static str> {
        if action.monoid().identity().real().is_none() {
            return Err("the component lattice requires a real-valued monoid");
        }
        if !(1..=Fold::EXACT_BOUND).contains(&u64::from(action.components())) {
            return Err("component count outside the exact index domain");
        }
        let exponent = Polynomial::new(index, action.period())?;
        Ok(Self {
            value,
            exponent,
            action,
        })
    }

    fn validate(&self, [n, c]: [u32; 2]) {
        assert_eq!(
            c,
            self.action.components(),
            "action component count differs from the lattice"
        );
        assert!(
            n > 0 && c > 0 && u64::from(n) * u64::from(c) <= Fold::EXACT_BOUND,
            "component table needs nonempty, exact linear indices"
        );
    }

    fn field(&self, source: &K, n: u32, stride: u32, radix: u32) -> Result<K, &'static str> {
        let m = self.exponent.modulus();
        let terms = self.exponent.difference(stride)?;
        let end = stride * radix;
        let width = n / stride;
        let x = K::x();
        let low = rem(&x, stride);
        let query = quotient(&x, stride);
        let high = rem(&query, n / end).mul(&k(end));
        let lower = Residue::new(&low, stride - 1, m);
        let output = Residue::new(&query, width - 1, m);
        Ok(K::over(self.action.monoid(), 0..radix, |digit| {
            let at = low.add(&digit.mul(&k(stride))).add(&high);
            let slot = Residue::new(digit, radix - 1, m);
            let variables = [&lower, &slot, &output];
            let mut exponent = Residue::literal(0);
            for &(powers, coefficient) in &terms {
                let mut term = Residue::literal(coefficient);
                for (var, degree) in variables.into_iter().zip(powers) {
                    if degree != 0 {
                        term = term.mul(&var.pow(degree, m), m);
                    }
                }
                exponent = exponent.add(&term, m);
            }
            self.action.apply(&exponent.value, &K::y(), &|component| {
                source.at(&at, component)
            })
        }))
    }
}

impl<A: Action> ProductField for Weighted<A> {
    fn direct(&self, extent: [u32; 2]) -> K {
        self.validate(extent);
        self.field(&self.value, extent[0], 1, extent[0])
            .expect("direct polynomial is already normalized")
    }
    fn schedule(&self, extent: [u32; 2], pricing: Pricing<'_>) -> Schedule {
        let scalar = self.direct(extent);
        let [n, c] = extent;
        let digits = match pricing {
            Pricing::Custom(cost) => self.exponent.choose(&scalar, n, cost),
            Pricing::Target(usage, rates) => self.exponent.choose(
                &scalar,
                n,
                &Cost {
                    width: n,
                    usage,
                    points: u64::from(n) * u64::from(c),
                    rates,
                },
            ),
        };
        if digits.len() < 2 {
            return Schedule::Direct(scalar);
        }
        let mut plan = Stages::new(digits.clone());
        let mut stride = n;
        let mut input = Source::Arguments;
        let mut read = self.value.clone();
        for &radix in digits.iter().rev() {
            assert!(stride.is_multiple_of(radix));
            stride /= radix;
            let kernel = self
                .field(&read, n, stride, radix)
                .expect("certified polynomial expansion exceeds the product budget");
            (read, input) = plan.push(kernel, extent, vec![input]);
        }
        assert_eq!(stride, 1);
        Schedule::Product(plan)
    }
}

impl<A: Action, B: super::BakeProduct> LatticeKernel<B> for Weighted<A> {
    type Program = Result<Stages<B::Program>, B::Error>;
    type Table = B::Baked;
    fn prepare(&self, grid: &Lattice<B>) -> Self::Program {
        grid.prepared(self, Use::Prepared)
    }
    fn tabulate(&self, grid: &Lattice<B>) -> Self::Table {
        B::bake_product(grid.prepared(self, Use::Once))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::IndexRange;

    #[test]
    fn large_products_and_modular_carries_keep_the_low_digits() {
        let last = (1 << 24) - 1;
        for m in [65_537, last - 2, last + 1] {
            let x = Residue::new(&K::x(), last, m);
            let y = Residue::new(&K::y(), last, m);
            let product = x.mul(&y, m).add(&x, m);
            let range = IndexRange::new((last - 39) as usize, (last - 2) as usize, 40, 3);
            let table = range.bake(&product.value);
            for (j, &actual) in table.buffer().iter().enumerate() {
                let a = u64::from(last - 39) + (j % 40) as u64;
                let b = u64::from(last - 2) + (j / 40) as u64;
                let expected = a * (b + 1) % u64::from(m);
                assert_eq!(actual, expected as f32, "{a} * ({b}+1) mod {m}");
            }
        }
    }
}
