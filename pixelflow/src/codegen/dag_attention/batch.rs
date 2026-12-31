//! Batch projection for comparing successive policies on a fixed corpus.
//! The production single-query path and the batch path share installation.
use super::{Column, Policy, Query, SearchModel, budget, support};
use crate::codegen::packed::projection::{Masks, Parity};
use crate::search::contraction::rows::updates::Prices;

pub const BIAS: usize = size_of::<Query>() * 8;

/// Query coordinates with a constant intercept row.
#[must_use]
pub fn masks(inputs: &[Query]) -> Masks {
    Masks::new(BIAS + 1, inputs.len(), |bit, i| support(inputs[i], bit))
}

/// A fixed batch of authored inputs. Only the model varies between probes.
pub struct Batch<'a> {
    inputs: &'a [Query],
    masks: Masks,
}
impl<'a> Batch<'a> {
    #[must_use]
    pub fn new(inputs: &'a [Query]) -> Self {
        Self {
            inputs,
            masks: masks(inputs),
        }
    }

    #[must_use]
    pub fn projector(&self, rows: usize, prices: Prices) -> Projector<'_> {
        Projector {
            inputs: self.inputs,
            previous: vec![Column::default(); rows],
            product: Parity::zero(rows, &self.masks, prices),
        }
    }
}

pub struct Projector<'a> {
    inputs: &'a [Query],
    previous: Vec<Column>,
    product: Parity<'a>,
}

impl Projector<'_> {
    /// Project once per change. The returned binder borrows both the policy
    /// and its gate bits, preventing another projection until the last use.
    pub fn project<'a>(
        &'a mut self,
        policy: &'a Policy,
    ) -> impl Fn(usize, &SearchModel) -> SearchModel + 'a {
        assert_eq!(
            self.previous.len(),
            policy.columns.len(),
            "wrong policy width"
        );
        let mut edits = Vec::new();
        for (r, (old, new)) in self
            .previous
            .iter_mut()
            .zip(policy.columns.values())
            .enumerate()
        {
            if old.bias != new.bias {
                edits.push((r, BIAS));
            }
            for (j, (&a, b)) in old.bits.iter().zip(new.bits).enumerate() {
                let mut diff = a ^ b;
                while diff != 0 {
                    edits.push((r, j * u64::BITS as usize + diff.trailing_zeros() as usize));
                    diff &= diff - 1;
                }
            }
            *old = *new;
        }
        if !edits.is_empty() {
            self.product.toggle(&edits);
        }
        let result = self.product.result();
        let inputs = self.inputs;
        move |i, prior| {
            let choices = policy
                .columns
                .keys()
                .enumerate()
                .map(|(r, key)| {
                    (
                        key.as_str(),
                        (!policy.fixed_caps || !budget(key)) && result.at(r, i),
                    )
                })
                .collect();
            policy.install(inputs[i], prior, choices)
        }
    }
}

#[test]
fn batch_matches_each_policy_with_updates_reverts_and_fixed_caps() {
    use super::platform_search_model;
    let base = platform_search_model();
    let stock = base.coefficients();
    let mut alt = stock.clone();
    for (&(r, _), v) in &mut alt {
        if !budget(r) {
            *v ^= 1;
        }
    }
    let mut p = Policy::new(&stock, &alt);
    let mut qs = [[0; 8]; 67];
    qs[66][7] = 1 << 63;
    qs[34][0] = 1;
    let batch = Batch::new(&qs);
    let mut state = batch.projector(p.columns.len(), Prices::default());
    for bit in [BIAS, 511, 0, 511, BIAS, 0] {
        for col in p.columns.values_mut().step_by(2) {
            col.flip(bit);
        }
        let bind = state.project(&p);
        for i in [0, 34, 66] {
            assert_eq!(
                bind(i, base).coefficients(),
                p.bind_on(qs[i], base).coefficients()
            );
        }
    }
}
