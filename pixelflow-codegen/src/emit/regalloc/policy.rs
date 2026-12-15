//! What the allocator prefers, apart from how it finds the registers.
//!
//! Two policies, both pure: what giving up a register costs
//! ([`EvictionRank`]), and which roots to carry across a loop ([`carried`]).
//! Neither looks at a schedule or a register, so whatever finds the registers
//! asks them the same questions.

use alloc::vec;
use alloc::vec::Vec;

use crate::emit::FileId;

/// Whether giving up a value's register costs a store, cheapest first.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Store {
    /// The value is defined again where it is read: its definition is
    /// rematerializable, so it has no slot and never will.
    Never,
    /// The slot already holds the value.
    NotNeeded,
    /// The register holds the only copy.
    Needed,
}

/// What giving up a register costs, cheapest first — the order eviction picks
/// its loser in.
///
/// A value defined again where it is read needs no store, nor does one whose
/// slot already holds it; anything else has to be written out. Belady's
/// distance breaks ties *within* a tier and only within one: the traffic an
/// eviction causes outweighs how long it waits to cause it.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct EvictionRank {
    /// Whether losing the register costs a store: not for a value defined
    /// again where it is read, nor once the slot holds it.
    store: Store,
    /// Nearest next read *last*, so the cheapest loser is the one used
    /// farthest out.
    nearest: core::cmp::Reverse<usize>,
}

impl EvictionRank {
    /// The rank of a value whose next read is `distance` instructions away if
    /// it has one.
    pub(super) fn new(store: Store, distance: Option<usize>) -> Self {
        Self {
            store,
            nearest: core::cmp::Reverse(distance.unwrap_or(usize::MAX)),
        }
    }
}

/// The per-file budgets [`carried`] fills, indexed by `FileId as usize`. A
/// carry holds one register of one file from before a loop to its latch;
/// `Flags` is never carried, and the Opmask budget is zero: a predicate live
/// into a loop head is stored there.
pub(super) type Budget = [usize; 4];

/// The vector registers a loop's body keeps for itself when it carries as many
/// as it can, per independent vector. Interleaving two vectors gives each
/// its own temporaries while loop invariants are still shared.
///
/// Seven is the constant the carry pricing was fitted with (escape-hatches,
/// 2026-09-04 and 05, where three principled replacements lost to it): 16
/// vector registers carry 9. What the body needs from the seven is the widest
/// instruction's operands (a `MulAdd` reads three and writes one) and the
/// reloads and copies the allocator inserts beside it.
pub(super) const CARRY_RESERVE: usize = 7;

/// The same for the general file. Five leaves x86's nine members four carries:
/// the context pointer, `out` and `pitch`, which are leased like any other
/// value, and one more; constants are RIP-relative, so there is no pool base.
/// aarch64 keeps the same reserve.
pub(super) const GENERAL_CARRY_RESERVE: usize = 5;

/// Priority tier for carrying a root across a loop, highest priority first.
///
/// A value that would otherwise spill to a frame slot (or a general-file anchor
/// such as a constant-pool base) claims scarce carry slots before a
/// pool-reading constant, which can still be hoisted into any spare slots that
/// remain.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum CarryTier {
    /// Non-rematerializable value or general-file anchor.
    Primary,
    /// Vector-file rematerializable constant that reads the constant pool.
    PoolConst,
}

/// A root that could be carried, and what it would cost the scopes it is
/// live across.
pub(super) struct Candidate<R> {
    pub(super) tier: CarryTier,
    pub(super) weight: usize,
    pub(super) class: FileId,
    /// The scopes the carry is live across, by index.
    pub(super) live_across: Vec<usize>,
    pub(super) root: R,
}

/// The roots to carry, highest-priority tier first and hottest first within
/// each tier, then taken greedily while no scope they are live across has more
/// of their class carried than `above_floor` allows.
///
/// `scopes` is how many scopes `live_across` indexes into. The sort is
/// stable, so the order the candidates arrive in breaks ties.
pub(super) fn carried<R>(
    mut candidates: Vec<Candidate<R>>,
    scopes: usize,
    above_floor: Budget,
) -> Vec<R> {
    candidates.sort_by_key(|c| (c.tier, core::cmp::Reverse(c.weight)));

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

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(
        root: &'static str,
        tier: CarryTier,
        weight: usize,
        class: FileId,
        live_across: Vec<usize>,
    ) -> Candidate<&'static str> {
        Candidate {
            tier,
            weight,
            class,
            live_across,
            root,
        }
    }

    #[test]
    fn contested_budget_prefers_all_primary_over_heavier_pool_consts() {
        let candidates = vec![
            candidate(
                "hot_const_a",
                CarryTier::PoolConst,
                10_000,
                FileId::Vector,
                vec![0],
            ),
            candidate(
                "hot_const_b",
                CarryTier::PoolConst,
                9_000,
                FileId::Vector,
                vec![0],
            ),
            candidate("spill_low", CarryTier::Primary, 5, FileId::Vector, vec![0]),
            candidate(
                "spill_high",
                CarryTier::Primary,
                50,
                FileId::Vector,
                vec![0],
            ),
            candidate("spill_mid", CarryTier::Primary, 20, FileId::Vector, vec![0]),
        ];

        let budget = [2, 0, 0, 0];
        let taken = carried(candidates, 1, budget);
        assert_eq!(taken, vec!["spill_high", "spill_mid"]);
    }

    #[test]
    fn spare_budget_fills_remaining_slots_with_hottest_pool_consts() {
        let candidates = vec![
            candidate(
                "const_cold",
                CarryTier::PoolConst,
                100,
                FileId::Vector,
                vec![0],
            ),
            candidate(
                "const_hot",
                CarryTier::PoolConst,
                5_000,
                FileId::Vector,
                vec![0],
            ),
            candidate(
                "const_warm",
                CarryTier::PoolConst,
                1_000,
                FileId::Vector,
                vec![0],
            ),
            candidate("spill_a", CarryTier::Primary, 10, FileId::Vector, vec![0]),
            candidate("spill_b", CarryTier::Primary, 30, FileId::Vector, vec![0]),
        ];

        let budget = [4, 0, 0, 0];
        let taken = carried(candidates, 1, budget);
        assert_eq!(taken, vec!["spill_b", "spill_a", "const_hot", "const_warm"]);
    }

    #[test]
    fn nested_scopes_and_general_file_budgets_are_independent() {
        let candidates = vec![
            candidate(
                "outer_const",
                CarryTier::PoolConst,
                5_000,
                FileId::Vector,
                vec![0, 1],
            ),
            candidate(
                "outer_only_const",
                CarryTier::PoolConst,
                200,
                FileId::Vector,
                vec![0],
            ),
            candidate(
                "inner_spill_a",
                CarryTier::Primary,
                10,
                FileId::Vector,
                vec![1],
            ),
            candidate(
                "inner_spill_b",
                CarryTier::Primary,
                20,
                FileId::Vector,
                vec![1],
            ),
            candidate(
                "pool_base",
                CarryTier::Primary,
                100,
                FileId::General,
                vec![0, 1],
            ),
        ];

        // Scope 1 has 2 vector slots filled by inner_spill_{a,b}, blocking outer_const,
        // while scope 0 still has spare vector budget for outer_only_const, and
        // FileId::General has its own budget for pool_base.
        let budget = [2, 1, 0, 0];
        let taken = carried(candidates, 2, budget);
        assert_eq!(
            taken,
            vec![
                "pool_base",
                "inner_spill_b",
                "inner_spill_a",
                "outer_only_const"
            ]
        );
    }
}
