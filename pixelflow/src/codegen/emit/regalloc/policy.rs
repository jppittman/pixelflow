//! What the allocator prefers, apart from how it finds the registers.
//!
//! Which roots to carry across a loop ([`carried`]). It looks at no schedule
//! and no register. What a carry is worth, what an eviction costs and how many
//! registers a loop's body keeps are asked of the caller's [`Prices`].

use alloc::vec;
use alloc::vec::Vec;

use crate::codegen::emit::FileId;
use crate::ir::{FoldHeader, PlatformCostVector};

/// Independent orders over candidates already filtered for legality.
#[derive(Copy, Clone)]
pub(crate) enum Order {
    CarryTie,
    CarryScope,
    Read,
    Flush,
    Move,
    Parameter,
    Narrow,
    Store,
    Home,
}

/// The two independently priced spill slot pools.
#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) enum SlotPool {
    Narrow,
    Vector,
}

/// Source of a register available for the current write.
#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) enum Seat {
    Free,
    Dying,
    Home,
    Copy,
}

/// A register available for a destination and how it became available.
pub(crate) struct Destination {
    pub number: u8,
    pub seat: Seat,
    pub extended: bool,
}
/// A legal destructive encoding, including its input copy requirement.
pub(crate) struct Tie {
    pub port: usize,
    pub changed: bool,
    pub copy: bool,
    pub update: bool,
}
/// Work that can be deferred from definition to use.
pub(crate) struct Definition {
    pub pool: bool,
    pub idiom: bool,
    pub dependent: bool,
    pub reads: usize,
}

/// What the emitter's choices cost. The emitter measures and asks; whoever
/// drives it answers, so no number here is the emitter's own.
pub(crate) trait Prices: Clone {
    /// Prices depend on local operands only when a caller explicitly asks.
    fn has_focus(&self) -> bool;
    /// Sparse edits can be shared across equal outputs of the policy.
    type Edits: Ord;
    fn edits(
        &self,
        scope: &'static str,
        probe: &dyn Fn(&[u16]) -> Option<u64>,
    ) -> Option<Self::Edits>;
    fn apply_edits(&self, edits: &Self::Edits) -> Self;
    /// Cycles per operation and per branch.
    fn costs(&self) -> &PlatformCostVector;
    /// Times the body of a fold with a value bound is priced as running.
    fn trips(&self, fold: FoldHeader) -> u64;
    /// Benefit of carrying `value` across loop `across`. The largest is taken
    /// first, and a carry worth nothing is never taken.
    fn carry(&self, value: u64, across: usize, saved: Saved) -> u128;
    /// Vector registers a loop's carries leave to a body of `batches`
    /// interleaved vectors.
    fn vector_reserve(&self, batches: u128) -> u128;
    /// General registers a loop's carries leave to the same body.
    fn general_reserve(&self, batches: u128) -> u128;
    /// Mask registers to leave free in a bank of `available` registers.
    fn opmask_reserve(&self, available: usize, batches: u128) -> u128;
    /// Cost of taking `value`'s register away, compared in order. The smallest
    /// is taken first.
    fn eviction(&self, value: u64, given_up: Eviction) -> [u128; 3];
    fn ordered(&self, order: Order) -> bool;
    fn rank(&self, order: Order, value: u64, position: u64) -> u128;
    fn destination(&self, value: u64, observation: Destination) -> [u128; 2];
    fn retie(&self, value: u64, observation: Tie) -> u128;
    fn price_definitions(&self) -> bool;
    fn defer(&self, value: u64, observation: Definition) -> bool;
    fn price_slots(&self, pool: SlotPool) -> bool;
    fn slot(&self, value: u64, offset: u64, previous: Option<(usize, usize)>) -> u128;
}

/// What a carry saves, each count multiplied by the trips it runs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Saved {
    /// Reads that would reload the value from its slot.
    pub(crate) reloads: u128,
    /// Reads that would load it again from the constant pool.
    pub(crate) pool_reads: u128,
    /// Reads that would recompute it without touching memory.
    pub(crate) idioms: u128,
    /// Stores of a loop parameter's next value into its slot.
    pub(crate) latch_stores: u128,
}

/// A value whose register could be given up. One that is defined again where
/// it is read is neither `stored` nor `unstored`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Eviction {
    /// The slot already holds the value.
    pub(crate) stored: bool,
    /// The register holds the only copy.
    pub(crate) unstored: bool,
    /// A read places the definition again, without a spill.
    pub(crate) rematerialize: bool,
    /// Repeating the definition reads the constant pool.
    pub(crate) pool: bool,
    /// `u64::MAX` less the instructions to its next read, or 0 for none.
    pub(crate) nearness: u64,
}

/// The per-file budgets [`carried`] fills, indexed by `FileId as usize`. A
/// carry holds one register of one file from before a loop to its latch;
/// `Flags` is never carried. The stock reserve leaves all mask registers
/// available to the body, so an incoming predicate is stored by default.
pub(super) type Budget = [usize; 4];

/// A root that could be carried, and what it would cost the scopes it is
/// live across.
pub(super) struct Candidate<R> {
    pub(super) weight: u128,
    pub(super) tie: u128,
    pub(super) class: FileId,
    /// The scopes the carry is live across, by index.
    pub(super) live_across: Vec<usize>,
    pub(super) root: R,
}

/// The roots to carry, hottest first: the candidates by weight, then taken
/// greedily while no scope they are live across has more of their class
/// carried than `above_floor` allows.
///
/// `scopes` is how many scopes `live_across` indexes into. The sort is
/// stable, so the order the candidates arrive in breaks ties.
pub(super) fn carried<R>(
    mut candidates: Vec<Candidate<R>>,
    scopes: usize,
    above_floor: Budget,
) -> Vec<R> {
    candidates.sort_by_key(|c| (core::cmp::Reverse(c.weight), c.tie));

    let mut count: Vec<Budget> = vec![[0; 4]; scopes];
    let mut taken = Vec::new();
    for candidate in candidates {
        let class = candidate.class as usize;
        if candidate
            .live_across
            .iter()
            .any(|&s| count[s][class] >= above_floor[class])
        {
            continue;
        }
        for &s in &candidate.live_across {
            count[s][class] += 1;
        }
        taken.push(candidate.root);
    }
    taken
}
