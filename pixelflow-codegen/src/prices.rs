//! The search model as the emitter's price list.
//!
//! `emit/` asks ([`Prices`]) and names no optimizer; the optimizer's table
//! holds the coefficients and names no register. This is where they meet, and
//! where each tier's own allocation rows are written.

use crate::emit::{Eviction, Prices, Saved};
use crate::isa::Isa;
use pixelflow_ir::{FoldHeader, PlatformCostVector};
use pixelflow_search::egraph::CostFunction;
use pixelflow_search::egraph::decision::SearchModel;
use pixelflow_search::egraph::decision::allocation::{Matrix, carry, eviction, reserve};

/// Calibrated empirically on `frame_bake` and `constant_traffic`: 2:1 avoids
/// evicting hot spilled values for single-use constants while keeping heavily
/// reused `vbroadcastss` constants from saturating load ports (8:1 regressed
/// `packed_kernel_hot_loop` by +12% despite fewer stack loads).
const AVX2_CARRY: carry::Weights = carry::Weights {
    reloads: 2,
    pool_reads: 1,
    idioms: 0,
    latch_stores: 2,
};

/// 64-byte `zmm` stack spills are 2x wider than AVX2's 32-byte spills while
/// `vbroadcastss` remains a 4-byte RIP-relative broadcast; 3:1 favors spills
/// slightly more strongly without risking load-port saturation.
const AVX512_CARRY: carry::Weights = carry::Weights {
    reloads: 3,
    pool_reads: 1,
    idioms: 0,
    latch_stores: 3,
};

/// Both stack reloads and pool loads are 16-byte `ldr q`, while stack spills
/// also incur a store and stack pressure.
const NEON_CARRY: carry::Weights = carry::Weights {
    reloads: 2,
    pool_reads: 1,
    idioms: 0,
    latch_stores: 2,
};

/// The register allocator's rows for `isa`: the shared prior with its tier's
/// own carry prices.
pub(crate) const fn allocation(isa: Isa) -> Matrix {
    Matrix::with_carry(match isa {
        Isa::Avx2 => AVX2_CARRY,
        Isa::Avx512 => AVX512_CARRY,
        Isa::Neon => NEON_CARRY,
    })
}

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
