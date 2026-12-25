//! What a target's register allocator prefers, as rows of [`SearchModel`].
//!
//! The allocator measures and the target prices. Which registers exist,
//! which values are live and which choices are legal stay with the backend:
//! nothing here names an instruction. The rows are part of the model so that
//! one coefficient table reaches every choice a compile makes.

use super::{SearchModel, Site};

/// Memory traffic avoided by holding one value in a register across a loop,
/// each column already multiplied by the trips of the loop it happens in.
pub mod carry {
    crate::decision::features! {
        /// Reads that would reload the value from its stack slot.
        reloads,
        /// Reads that would load it again from the constant pool.
        pool_reads,
        /// Reads that would recompute it without touching memory.
        idioms,
        /// Stores of a loop parameter's next value into its slot.
        latch_stores,
    }
}

/// Registers of one file that a loop's body keeps for itself.
pub mod reserve {
    crate::decision::features! {
        /// One body, whatever its width.
        fixed,
        /// Independent vectors interleaved in the body.
        batches,
    }
}

/// What giving up a value's register costs.
pub mod eviction {
    crate::decision::features! {
        /// The slot already holds the value: a read reloads it.
        stored,
        /// The register holds the only copy: a store, then a reload.
        unstored,
        /// `u64::MAX` less the instructions to its next read, or 0 for none.
        nearness,
    }

    /// The primary score, then the secondary one, both minimized.
    pub type Key = [u128; 2];
}

/// The allocator's rows for one target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix {
    /// Benefit of a carry. The largest is taken first, and a carry that
    /// scores zero is never taken.
    pub carry: carry::Weights,
    /// Vector registers a loop's carries leave free.
    pub vector_reserve: reserve::Weights,
    /// General registers a loop's carries leave free.
    pub general_reserve: reserve::Weights,
    /// Cost of an eviction. The smallest is taken first.
    pub evict: eviction::Weights,
    /// Secondary eviction score, compared only at equal primary scores.
    pub evict_tie: eviction::Weights,
}

impl Matrix {
    /// Initialize the tunable carry row from the supplied target's hardware prices.
    #[must_use]
    pub const fn from_platform(vector: &pixelflow_ir::PlatformCostVector) -> Self {
        Self::with_carry(Self::carry_weights(vector.carry()))
    }

    const fn carry_weights(prices: pixelflow_ir::cost::CarryPrices) -> carry::Weights {
        let pixelflow_ir::cost::CarryPrices {
            reloads,
            pool_reads,
            idioms,
            latch_stores,
        } = prices;
        carry::Weights {
            reloads,
            pool_reads,
            idioms,
            latch_stores,
        }
    }

    /// The carry row and nothing else is a target's own today: a wider
    /// register costs more to spill.
    #[must_use]
    pub const fn with_carry(carry: carry::Weights) -> Self {
        Self {
            carry,
            ..Self::DEFAULT
        }
    }

    /// The prior every target starts from.
    pub const DEFAULT: Self = Self {
        carry: Self::carry_weights(pixelflow_ir::PlatformCostVector::NEUTRAL.carry()),
        // Seven is the constant the carry pricing was fitted with
        // (docs/archive/plans/2026-09-01-register-allocation-escape-hatches.md,
        // the 2026-09-04 and 05 blocks, where three principled replacements
        // lost to it): 16 vector registers carry 9. The body needs the widest
        // instruction's operands (a `MulAdd` reads three and writes one) and
        // the reloads and copies the allocator inserts beside it. Interleaved
        // vectors each need their own, and share the loop's invariants.
        vector_reserve: reserve::Weights {
            fixed: 0,
            batches: 7,
        },
        // Five leaves x86's nine members four carries: the context pointer,
        // `out` and `pitch`, which are leased like any other value, and one
        // more. aarch64 keeps the same reserve.
        general_reserve: reserve::Weights {
            fixed: 5,
            batches: 0,
        },
        // The traffic an eviction causes outweighs how long it waits to cause
        // it, so Belady's distance only breaks ties.
        evict: eviction::Weights {
            stored: 1,
            unstored: 2,
            nearness: 0,
        },
        evict_tie: eviction::Weights {
            nearness: 1,
            ..eviction::Weights::ZERO
        },
    };
}

impl Default for Matrix {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl SearchModel {
    /// Benefit of carrying value `value` across loop `fold`.
    #[must_use]
    pub fn carry_benefit(&self, value: u64, fold: usize, inputs: carry::Inputs) -> u128 {
        self.trace().price(
            Site::Carry(value, fold),
            carry::COLUMNS,
            inputs.row(),
            self.allocation.carry.row(),
        )
    }

    /// Vector registers every loop's body keeps.
    #[must_use]
    pub fn vector_reserve(&self, inputs: reserve::Inputs) -> u128 {
        self.trace().price(
            Site::VectorReserve,
            reserve::COLUMNS,
            inputs.row(),
            self.allocation.vector_reserve.row(),
        )
    }

    /// General registers every loop's body keeps.
    #[must_use]
    pub fn general_reserve(&self, inputs: reserve::Inputs) -> u128 {
        self.trace().price(
            Site::GeneralReserve,
            reserve::COLUMNS,
            inputs.row(),
            self.allocation.general_reserve.row(),
        )
    }

    /// Cost of taking value `value`'s register away.
    #[must_use]
    pub fn eviction_cost(&self, value: u64, inputs: eviction::Inputs) -> eviction::Key {
        let price = |site, row: eviction::Weights| {
            self.trace()
                .price(site, eviction::COLUMNS, inputs.row(), row.row())
        };
        [
            price(Site::Evict(value), self.allocation.evict),
            price(Site::EvictTie(value), self.allocation.evict_tie),
        ]
    }
}
