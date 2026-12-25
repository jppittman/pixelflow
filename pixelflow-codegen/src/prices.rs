//! The search model as the emitter's price list.
//!
//! `emit/` asks ([`Prices`]) and names no optimizer; the optimizer's table
//! holds the coefficients and names no register. The model's allocation rows start
//! from the target cost vector and include any caller overrides.

use crate::emit::{Eviction, Prices, Saved};
use pixelflow_ir::{FoldHeader, PlatformCostVector};
use pixelflow_search::egraph::CostFunction;
use pixelflow_search::egraph::decision::SearchModel;
use pixelflow_search::egraph::decision::allocation::{carry, eviction, reserve};

impl Prices for SearchModel {
    fn costs(&self) -> &PlatformCostVector {
        self.costs.platform_vector()
    }

    fn trips(&self, fold: FoldHeader) -> u64 {
        self.costs.trips(fold)
    }

    fn carry(&self, value: u64, across: usize, saved: Saved) -> u128 {
        let inputs = carry::Inputs {
            reloads: saved.reloads,
            pool_reads: saved.pool_reads,
            idioms: saved.idioms,
            latch_stores: saved.latch_stores,
        };
        self.carry_benefit(value, across, inputs)
    }

    fn vector_reserve(&self, batches: u128) -> u128 {
        self.vector_reserve(reserve::Inputs { fixed: 1, batches })
    }

    fn general_reserve(&self, batches: u128) -> u128 {
        self.general_reserve(reserve::Inputs { fixed: 1, batches })
    }

    fn eviction(&self, value: u64, given_up: Eviction) -> eviction::Key {
        let inputs = eviction::Inputs {
            stored: given_up.stored.into(),
            unstored: given_up.unstored.into(),
            nearness: given_up.nearness.into(),
        };
        self.eviction_cost(value, inputs)
    }
}
