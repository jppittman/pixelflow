//! The search model as the emitter's price list.
//!
//! `emit/` asks ([`Prices`]) and names no optimizer; the optimizer's table
//! holds the coefficients and names no register. The model's allocation rows start
//! from the target cost vector and include any caller overrides.

use crate::codegen::emit::{Definition, Destination, Eviction, Prices, Saved, Tie};
use crate::ir::{FoldHeader, PlatformCostVector};
use crate::search::egraph::CostFunction;
use crate::search::egraph::decision::SearchModel;
use crate::search::egraph::decision::allocation::{carry, eviction, opmask, reserve};

impl crate::codegen::emit::ColumnPrices for SearchModel {
    fn column_cost(
        &self,
        vectors: u32,
        trips: u32,
        crate::codegen::emit::Column { definitions, arms }: crate::codegen::emit::Column,
    ) -> u128 {
        use crate::search::egraph::decision::interleave;
        self.interleave_cost(
            vectors,
            interleave::Inputs {
                fixed: 1,
                trips: trips.into(),
                definitions: definitions as u128 * u128::from(vectors),
                arms: arms as u128 * u128::from(vectors),
            },
        )
    }
}

impl Prices for SearchModel {
    type Edits = crate::search::egraph::decision::focus::Edits;
    fn has_focus(&self) -> bool {
        SearchModel::has_focus(self)
    }

    fn edits(
        &self,
        scope: &'static str,
        probe: &dyn Fn(&[u16]) -> Option<u64>,
    ) -> Option<Self::Edits> {
        let edits = self.focus_edits(scope, probe);
        (!edits.is_empty()).then_some(edits)
    }

    fn apply_edits(&self, edits: &Self::Edits) -> Self {
        self.reweighted(edits.iter().copied())
            .expect("invalid allocation edits")
    }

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

    fn opmask_reserve(&self, available: usize, batches: u128) -> u128 {
        self.opmask_reserve(opmask::Inputs {
            available: available as u128,
            fixed: 1,
            batches,
        })
    }

    fn eviction(&self, value: u64, given_up: Eviction) -> [u128; 3] {
        let inputs = eviction::Inputs {
            stored: given_up.stored.into(),
            unstored: given_up.unstored.into(),
            rematerialize: given_up.rematerialize.into(),
            pool: given_up.pool.into(),
            nearness: given_up.nearness.into(),
        };
        self.eviction_rank(value, inputs, self.eviction_rows())
    }

    fn ordered(&self, order: crate::codegen::emit::Order) -> bool {
        use crate::codegen::emit::Order;
        let row = match order {
            Order::CarryTie => self.allocation.carry_tie,
            Order::CarryScope => self.allocation.carry_scope,
            Order::Read => self.allocation.read_order,
            Order::Flush => self.allocation.flush_order,
            Order::Move => self.allocation.move_order,
            Order::Parameter => self.allocation.parameter_order,
            Order::Narrow => self.allocation.narrow_order,
            Order::Store => self.allocation.store_order,
            Order::Home => self.allocation.home_order,
        };
        self.allocation_observed() || row.reverse > row.position
    }

    #[inline]
    fn rank(&self, order: crate::codegen::emit::Order, value: u64, position: u64) -> u128 {
        use crate::codegen::emit::Order;
        use crate::search::egraph::decision::Site;
        let site = match order {
            Order::CarryTie => Site::CarryTie(value),
            Order::CarryScope => Site::CarryScope(value),
            Order::Read => Site::ReadOrder(value),
            Order::Flush => Site::FlushOrder(value),
            Order::Move => Site::MoveOrder(value),
            Order::Parameter => Site::ParameterOrder(value),
            Order::Narrow => Site::NarrowOrder(value),
            Order::Store => Site::StoreOrder(value),
            Order::Home => Site::HomeOrder(value),
        };
        self.allocation_order(site, position)
    }

    #[inline]
    fn destination(
        &self,
        value: u64,
        Destination {
            number,
            seat,
            extended,
        }: Destination,
    ) -> [u128; 2] {
        use crate::codegen::emit::Seat;
        use crate::search::egraph::decision::allocation::{Matrix, register};
        if !self.allocation_observed()
            && self.allocation.reuse == Matrix::DEFAULT.reuse
            && self.allocation.register == Matrix::DEFAULT.register
        {
            return [u128::from(seat != Seat::Home), number.into()];
        }
        self.register_cost(
            value,
            number,
            register::Inputs {
                number: number.into(),
                reverse: (!number).into(),
                ordinary: u128::from(seat != Seat::Home),
                home: u128::from(seat == Seat::Home),
                dying: u128::from(seat == Seat::Dying),
                free: u128::from(seat == Seat::Free),
                copy: u128::from(seat == Seat::Copy),
                extended: extended.into(),
            },
        )
    }

    fn retie(
        &self,
        value: u64,
        Tie {
            port,
            changed,
            copy,
            update,
        }: Tie,
    ) -> u128 {
        use crate::search::egraph::decision::allocation::retie;
        self.retie_cost(
            value,
            port,
            retie::Inputs {
                copy: copy.into(),
                changed: changed.into(),
                ordinary: u128::from(!update),
                port: port as u128,
                reverse: (!port) as u128,
            },
        )
    }

    fn price_definitions(&self) -> bool {
        self.allocation_observed() || self.allocation.materialize != self.allocation.rematerialize
    }

    fn defer(
        &self,
        value: u64,
        Definition {
            pool,
            idiom,
            dependent,
            reads,
        }: Definition,
    ) -> bool {
        use crate::search::egraph::decision::allocation::definition;
        self.defer_definition(
            value,
            definition::Inputs {
                fixed: 1,
                pool: pool.into(),
                idiom: idiom.into(),
                dependent: dependent.into(),
                reads: reads as u128,
            },
        )
    }

    fn price_slots(&self, pool: crate::codegen::emit::SlotPool) -> bool {
        use crate::search::egraph::decision::allocation::Matrix;
        self.allocation_observed()
            || if pool == crate::codegen::emit::SlotPool::Vector {
                self.allocation.vector_slot != Matrix::DEFAULT.vector_slot
            } else {
                self.allocation.narrow_slot != Matrix::DEFAULT.narrow_slot
            }
    }

    fn slot(&self, value: u64, offset: u64, previous: Option<(usize, usize)>) -> u128 {
        self.slot_cost(value, offset, previous)
    }
}
