//! What the allocator prefers, apart from how it finds the registers.
//!
//! Which roots to carry across a loop ([`carried`]). It looks at no schedule
//! and no register. What a carry is worth, what an eviction costs and how many
//! registers a loop's body keeps are asked of the caller's [`Prices`].

use alloc::vec;
use alloc::vec::Vec;

use crate::emit::FileId;
use pixelflow_ir::{FoldHeader, PlatformCostVector};

/// What the emitter's choices cost. The emitter measures and asks; whoever
/// drives it answers, so no number here is the emitter's own.
pub(crate) trait Prices {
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
    /// Cost of taking `value`'s register away, compared in order. The smallest
    /// is taken first.
    fn eviction(&self, value: u64, given_up: Eviction) -> [u128; 2];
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
    /// `u64::MAX` less the instructions to its next read, or 0 for none.
    pub(crate) nearness: u64,
}

/// The per-file budgets [`carried`] fills, indexed by `FileId as usize`. A
/// carry holds one register of one file from before a loop to its latch;
/// `Flags` is never carried, and the Opmask budget is zero: a predicate live
/// into a loop head is stored there.
pub(super) type Budget = [usize; 4];

/// A root that could be carried, and what it would cost the scopes it is
/// live across.
pub(super) struct Candidate<R> {
    pub(super) weight: u128,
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
    candidates.sort_by_key(|c| core::cmp::Reverse(c.weight));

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
