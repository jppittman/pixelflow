//! Specialize a comparison between two legal implementations of an X fold.
//! Costs here never grant permission to materialize an expression.
use super::{
    cache_cost::{DecisionMatrix, Inputs},
    work::Frequencies,
};
use crate::ir::{Bound, Fold, Kernel, Lit, Uniform, Variance, operations::UniformLoopError};
use crate::search::egraph::CostModel;

/// The direct entry also implements the language's invalid-bound behavior.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route {
    /// Evaluate the expression in each row.
    Direct,
    /// Evaluate one row, then consume it on every row.
    Strip,
    /// Execute the original fold with its original invalid bound.
    InvalidBound,
}

/// Reasons for declining to construct this particular comparison.
#[derive(Debug, Eq, PartialEq)]
pub enum Refusal {
    /// Invalid or unaddressable strip.
    Extent,
    /// A different dependency shape needs a different schedule.
    NotX,
    /// A different count or loop structure.
    Bound(UniformLoopError),
    /// The common consumer must have the same price on both sides.
    InconsistentResidual,
    /// An exact cost or coefficient would not fit.
    Overflow,
}

/// Evaluate fixed + N * step + max(N - 1, 0) * combine > threshold.
/// Common consumer work and common producer visits have already cancelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Comparison {
    fixed: u128,
    step: u128,
    combine: u128,
    threshold: u128,
}
impl Comparison {
    /// Coefficients in evaluation order, for replay.
    #[must_use]
    pub fn coefficients(self) -> [u128; 4] {
        [self.fixed, self.step, self.combine, self.threshold]
    }

    /// Evaluate the residual scalar predicate once for this binding.
    /// The compiler checked the maximum valid count at specialization.
    #[must_use]
    pub fn select(self, value: f32) -> Route {
        let (_, upper) =
            Bound::discover(Bound::Lit(0), Bound::Value(value), |x| Some(Lit::Real(x)))
                .expect("a real uniform is never a mask");
        let Bound::Lit(count) = upper else {
            return Route::InvalidBound;
        };
        let n = u128::from(count);
        let combines = if n == 0 { 0 } else { n - 1 };
        // All three coefficients are nonnegative. The closed interval was
        // checked once for overflow when this comparison was constructed.
        let benefit = self.fixed + self.step * n + self.combine * combines;
        if benefit > self.threshold {
            Route::Strip
        } else {
            Route::Direct
        }
    }

    /// A second entry is useless if even the largest valid count loses.
    #[must_use]
    pub fn can_win(self) -> bool {
        self.select(Fold::EXACT_BOUND as f32) == Route::Strip
    }

    /// Bind target prices and the lattice. The argument is only the fold
    /// producer. The identical remaining consumer has already cancelled.
    ///
    /// # Errors
    /// Requires a single X-only fold over 0..N, matching residual prices,
    /// an exact address domain and representable costs.
    pub fn compile(
        k: &Kernel,
        n: Uniform,
        [w, h]: [u32; 2],
        prices: &CostModel,
        model: &DecisionMatrix,
    ) -> Result<Self, Refusal> {
        if w == 0 || h == 0 || u64::from(w) > Fold::EXACT_BOUND || u64::from(h) > Fold::EXACT_BOUND
        {
            return Err(Refusal::Extent);
        }
        if model.direct.residual != model.materialize.residual {
            return Err(Refusal::InconsistentResidual);
        }
        let terms = k.operations().uniform_loop(n).map_err(Refusal::Bound)?;
        if terms.axes != Variance::X || terms.result != Variance::X {
            return Err(Refusal::NotX);
        }
        let w = u128::from(w);
        let area = w * u128::from(h);
        // In the full score the direct path pays for the whole original
        // consumer. The strip path may also carry a coefficient on removed
        // work. It charges the same quantity, so cancel it before comparing.
        let direct = u128::from(
            model
                .direct
                .residual
                .saturating_sub(model.materialize.removed),
        );
        let producer = u128::from(model.materialize.producer);
        let original = area * direct;
        let one_row = w * producer;
        // If even the row costs more, there are no profitable bindings.
        if original <= one_row {
            return Ok(Self {
                fixed: 0,
                step: 0,
                combine: 0,
                threshold: 0,
            });
        }
        let saved = original - one_row;
        let x = Frequencies([0, 1, 0, 0]);
        let invariant = Frequencies([1, 0, 0, 0]).price(&terms.fixed, prices);
        let fixed = x
            .price(&terms.fixed, prices)
            .checked_mul(saved)
            .ok_or(Refusal::Overflow)?;
        let step = x
            .price(&terms.step, prices)
            .checked_mul(saved)
            .ok_or(Refusal::Overflow)?;
        let combine = x
            .price(&terms.combine, prices)
            .checked_mul(saved)
            .ok_or(Refusal::Overflow)?;
        let setup = model.materialize.dot(Inputs {
            stores: w,
            bytes: 4 * w,
            x_reads: area,
            planes: 1,
            ..Inputs::default()
        });
        let common = direct.min(producer);
        let fixed = fixed
            .checked_add(
                invariant
                    .checked_mul(direct - common)
                    .ok_or(Refusal::Overflow)?,
            )
            .ok_or(Refusal::Overflow)?;
        let threshold = setup
            .checked_add(
                invariant
                    .checked_mul(producer - common)
                    .ok_or(Refusal::Overflow)?,
            )
            .ok_or(Refusal::Overflow)?;
        let max = u128::from(Fold::EXACT_BOUND);
        fixed
            .checked_add(step.checked_mul(max).ok_or(Refusal::Overflow)?)
            .and_then(|v| v.checked_add(combine.checked_mul(max - 1)?))
            .ok_or(Refusal::Overflow)?;
        Ok(Self {
            fixed,
            step,
            combine,
            threshold,
        })
    }
}
