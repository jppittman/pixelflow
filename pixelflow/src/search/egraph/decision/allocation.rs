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
    crate::search::decision::features! {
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
    crate::search::decision::features! {
        /// One body, whatever its width.
        fixed,
        /// Independent vectors interleaved in the body.
        batches,
    }
}

/// Opmask registers a loop's body keeps for itself.
pub mod opmask {
    crate::search::decision::features! {
        /// Allocatable mask registers supplied by the active register file.
        available,
        /// One body, whatever its width.
        fixed,
        /// Independent vectors interleaved in the body.
        batches,
    }
}

/// What giving up a value's register costs.
pub mod eviction {
    crate::search::decision::features! {
        /// The slot already holds the value: a read reloads it.
        stored,
        /// The register holds the only copy: a store, then a reload.
        unstored,
        /// A read places the definition again, without a spill.
        rematerialize,
        /// Repeating the definition reads the constant pool.
        pool,
        /// `u64::MAX` less the instructions to its next read, or 0 for none.
        nearness,
    }

    /// The primary score, then the secondary one, both minimized.
    pub type Key = [u128; 2];

    /// Value-local rows. The live distances and slot state are repriced for
    /// each decision, even when its operand query has already been answered.
    #[derive(Clone, Copy)]
    pub struct Rows {
        pub(super) primary: Weights,
        pub(super) secondary: Weights,
        pub(super) order: super::order::Weights,
    }
}

/// Position among available candidates. The complementary column permits
/// either direction with nonnegative coefficients.
pub mod order {
    crate::search::decision::features! {
        /// Original position or value ID.
        position,
        /// Distance from the largest representable position.
        reverse,
    }
    impl Weights {
        pub(super) const FORWARD: Self = Self {
            position: 1,
            reverse: 0,
        };
    }
}

/// One legal destination for a write, parameter or temporary address.
pub mod register {
    crate::search::decision::features! {
        /// Physical register number.
        number,
        /// Complement of the register number.
        reverse,
        /// The destination differs from the available home.
        ordinary,
        /// Direct argument or loop update in its home.
        home,
        /// A read relinquishes the register at this instruction.
        dying,
        /// A currently unused register.
        free,
        /// A copy to establish a new home.
        copy,
        /// A register outside the leaf's volatile bank.
        extended,
    }
}

/// Candidates already proved equivalent by the target.
pub mod retie {
    crate::search::decision::features! {
        /// Copy the tied input because it is still live.
        copy,
        /// Use a different encoding.
        changed,
        /// The tied write does not complete a carried update.
        ordinary,
        /// Tied operand position.
        port,
        /// Complement of the operand position.
        reverse,
    }
}

/// The stack address of an available slot and time since it became free.
pub mod slot {
    crate::search::decision::features! {
        /// Byte offset in the frame.
        offset,
        /// Complement of the byte offset.
        reverse,
        /// Distance from the previous end to the new start, for vectors.
        gap,
        /// Previous interval end, for vectors.
        end,
    }
}

/// A definition that the ISA permits placing again.
pub mod definition {
    crate::search::decision::features! {
        /// One repeatable definition.
        fixed,
        /// Reads the constant pool.
        pool,
        /// A zero, immediate or other instruction with no memory read.
        idiom,
        /// Recreating the value also requires a live operand.
        dependent,
        /// Direct reads in selected instructions.
        reads,
    }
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
    /// Opmask registers a loop's carries leave free.
    pub opmask_reserve: opmask::Weights,
    /// Cost of an eviction. The smallest is taken first.
    pub evict: eviction::Weights,
    /// Secondary eviction score, compared only at equal primary scores.
    pub evict_tie: eviction::Weights,
    /// Order of equally beneficial loop carries.
    pub carry_tie: order::Weights,
    /// Overlapping loops competing for the same carry.
    pub carry_scope: order::Weights,
    /// Final eviction order after cost and distance.
    pub evict_order: order::Weights,
    /// Order of making pinned reads resident.
    pub read_order: order::Weights,
    /// Order of spilling uncarried residents at a loop head.
    pub flush_order: order::Weights,
    /// Order of ready parallel moves at a latch.
    pub move_order: order::Weights,
    /// Order of binding incoming loop arguments.
    pub parameter_order: order::Weights,
    /// Order of narrow values whose intervals begin together.
    pub narrow_order: order::Weights,
    /// Order of dominating spill points, starting at the outermost completed loop exit.
    pub store_order: order::Weights,
    /// Order of carried parameters competing for the same update.
    pub home_order: order::Weights,
    /// Cost of taking a free register, a dying read or a loop home.
    pub reuse: register::Weights,
    /// Physical register order at equal reuse cost.
    pub register: register::Weights,
    /// Choice among equivalent destructive encodings.
    pub retie: retie::Weights,
    /// Reuse of a free narrow frame slot.
    pub narrow_slot: slot::Weights,
    /// Reuse of a disjoint vector slot.
    pub vector_slot: slot::Weights,
    /// Place a repeatable definition on demand.
    pub rematerialize: definition::Weights,
    /// Place a repeatable definition once and allow spilling.
    pub materialize: definition::Weights,
}

impl Matrix {
    /// Initialize the tunable carry row from the supplied target's hardware prices.
    #[must_use]
    pub const fn from_platform(vector: &crate::ir::PlatformCostVector) -> Self {
        Self::with_carry(Self::carry_weights(vector.carry()))
    }

    const fn carry_weights(prices: crate::ir::cost::CarryPrices) -> carry::Weights {
        let crate::ir::cost::CarryPrices {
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
        carry: Self::carry_weights(crate::ir::PlatformCostVector::NEUTRAL.carry()),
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
        // Retain the whole target bank for the body until repriced.
        opmask_reserve: opmask::Weights {
            available: 1,
            ..opmask::Weights::ZERO
        },
        // The traffic an eviction causes outweighs how long it waits to cause
        // it, so Belady's distance only breaks ties.
        evict: eviction::Weights {
            stored: 1,
            unstored: 2,
            ..eviction::Weights::ZERO
        },
        evict_tie: eviction::Weights {
            nearness: 1,
            ..eviction::Weights::ZERO
        },
        carry_tie: order::Weights::FORWARD,
        carry_scope: order::Weights::FORWARD,
        evict_order: order::Weights::FORWARD,
        read_order: order::Weights::FORWARD,
        flush_order: order::Weights::FORWARD,
        move_order: order::Weights::FORWARD,
        parameter_order: order::Weights::FORWARD,
        narrow_order: order::Weights::FORWARD,
        store_order: order::Weights::FORWARD,
        home_order: order::Weights::FORWARD,
        reuse: register::Weights {
            ordinary: 1,
            ..register::Weights::ZERO
        },
        register: register::Weights {
            number: 1,
            ..register::Weights::ZERO
        },
        // Prefer the original if reusable, then a retie into the loop
        // home, then another dying input, and finally a copy.
        retie: retie::Weights {
            copy: 2,
            changed: 1,
            ordinary: 1,
            ..retie::Weights::ZERO
        },
        narrow_slot: slot::Weights {
            offset: 1,
            ..slot::Weights::ZERO
        },
        vector_slot: slot::Weights {
            gap: 1,
            ..slot::Weights::ZERO
        },
        rematerialize: definition::Weights::ZERO,
        materialize: definition::Weights::ZERO,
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
        self.evaluator().price(
            Site::Carry(value, fold),
            carry::COLUMNS,
            inputs.row(),
            self.allocation.carry.row(),
        )
    }

    /// Vector registers every loop's body keeps.
    #[must_use]
    pub fn vector_reserve(&self, inputs: reserve::Inputs) -> u128 {
        self.evaluator().price(
            Site::VectorReserve,
            reserve::COLUMNS,
            inputs.row(),
            self.allocation.vector_reserve.row(),
        )
    }

    /// General registers every loop's body keeps.
    #[must_use]
    pub fn general_reserve(&self, inputs: reserve::Inputs) -> u128 {
        self.evaluator().price(
            Site::GeneralReserve,
            reserve::COLUMNS,
            inputs.row(),
            self.allocation.general_reserve.row(),
        )
    }

    /// Opmask registers every loop's body keeps before legality bounds.
    #[must_use]
    pub fn opmask_reserve(&self, inputs: opmask::Inputs) -> u128 {
        self.evaluator().price(
            Site::OpmaskReserve,
            opmask::COLUMNS,
            inputs.row(),
            self.allocation.opmask_reserve.row(),
        )
    }

    /// Cost of taking value `value`'s register away.
    #[must_use]
    pub fn eviction_cost(&self, value: u64, inputs: eviction::Inputs) -> eviction::Key {
        self.eviction_scores(value, inputs, self.eviction_rows())
    }

    /// Only the three immutable eviction rows need to survive a local query.
    #[must_use]
    pub fn eviction_rows(&self) -> eviction::Rows {
        eviction::Rows {
            primary: self.allocation.evict,
            secondary: self.allocation.evict_tie,
            order: self.allocation.evict_order,
        }
    }

    /// Price a live victim in the existing primary, secondary, position order.
    #[must_use]
    pub fn eviction_rank(
        &self,
        value: u64,
        inputs: eviction::Inputs,
        rows: eviction::Rows,
    ) -> [u128; 3] {
        let [first, second] = self.eviction_scores(value, inputs, rows);
        let position = self.order_cost(Site::EvictOrder(value), value, rows.order);
        [first, second, position]
    }

    fn eviction_scores(
        &self,
        value: u64,
        inputs: eviction::Inputs,
        rows: eviction::Rows,
    ) -> eviction::Key {
        let price = |site, row: eviction::Weights| {
            self.evaluator()
                .price(site, eviction::COLUMNS, inputs.row(), row.row())
        };
        [
            price(Site::Evict(value), rows.primary),
            price(Site::EvictTie(value), rows.secondary),
        ]
    }
}

impl SearchModel {
    /// The stock positional ordering can be implemented directly by the
    /// existing iterator when no observations have been requested.
    #[must_use]
    pub fn allocation_observed(&self) -> bool {
        self.evaluator().enabled()
    }

    /// Score a candidate in a positional allocation row.
    ///
    /// # Panics
    /// Only positional allocation sites can use this row shape.
    #[must_use]
    pub fn allocation_order(&self, site: Site, position: u64) -> u128 {
        let weights = match site {
            Site::CarryTie(..) => self.allocation.carry_tie,
            Site::CarryScope(..) => self.allocation.carry_scope,
            Site::EvictOrder(..) => self.allocation.evict_order,
            Site::ReadOrder(..) => self.allocation.read_order,
            Site::FlushOrder(..) => self.allocation.flush_order,
            Site::MoveOrder(..) => self.allocation.move_order,
            Site::ParameterOrder(..) => self.allocation.parameter_order,
            Site::NarrowOrder(..) => self.allocation.narrow_order,
            Site::StoreOrder(..) => self.allocation.store_order,
            Site::HomeOrder(..) => self.allocation.home_order,
            _ => panic!("expected allocator ordering site, got {site:?}"),
        };
        self.order_cost(site, position, weights)
    }

    fn order_cost(&self, site: Site, position: u64, weights: order::Weights) -> u128 {
        let inputs = order::Inputs {
            position: position.into(),
            reverse: (!position).into(),
        };
        self.evaluator()
            .price(site, order::COLUMNS, inputs.row(), weights.row())
    }

    /// Rank a legal destination by reuse cost, then physical preference.
    #[must_use]
    pub fn register_cost(&self, value: u64, number: u8, inputs: register::Inputs) -> [u128; 2] {
        let price = |site, weights: register::Weights| {
            self.evaluator()
                .price(site, register::COLUMNS, inputs.row(), weights.row())
        };
        [
            price(Site::Reuse(value, number), self.allocation.reuse),
            price(Site::Register(value, number), self.allocation.register),
        ]
    }

    /// Cost of one legal destructive encoding.
    #[must_use]
    pub fn retie_cost(&self, value: u64, port: usize, inputs: retie::Inputs) -> u128 {
        self.evaluator().price(
            Site::Retie(value, port),
            retie::COLUMNS,
            inputs.row(),
            self.allocation.retie.row(),
        )
    }

    /// Rank a free frame location. A narrow slot has no previous vector end.
    #[must_use]
    pub fn slot_cost(&self, value: u64, offset: u64, previous: Option<(usize, usize)>) -> u128 {
        let (site, weights, gap, end) = match previous {
            None => (
                Site::NarrowSlot(value, offset),
                self.allocation.narrow_slot,
                0,
                0,
            ),
            Some((end, start)) => {
                assert!(end < start, "overlapping vector slot");
                (
                    Site::VectorSlot(value, offset),
                    self.allocation.vector_slot,
                    start - end,
                    end,
                )
            }
        };
        let inputs = slot::Inputs {
            offset: offset.into(),
            reverse: (!offset).into(),
            gap: gap as u128,
            end: end as u128,
        };
        self.evaluator()
            .price(site, slot::COLUMNS, inputs.row(), weights.row())
    }

    /// Equal costs keep eligible definitions deferred.
    #[must_use]
    pub fn defer_definition(&self, value: u64, inputs: definition::Inputs) -> bool {
        let [defer, eager] = self.evaluator().priorities(
            [Site::Rematerialize(value), Site::Materialize(value)],
            inputs.row(),
            crate::search::egraph::decision::Columns(
                definition::COLUMNS,
                [
                    self.allocation.rematerialize.row(),
                    self.allocation.materialize.row(),
                ],
            ),
        );
        defer <= eager
    }
}
