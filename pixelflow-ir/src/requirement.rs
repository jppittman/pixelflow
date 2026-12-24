//! Entry contracts before choosing a machine representation.
use alloc::vec::Vec;
use core::num::NonZeroU64;

/// Closed bounds in the entry's declared algebra.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Domain {
    /// Nonnegative integers exactly representable by the current fold ABI.
    Count([u32; 2]),
    /// Finite real inputs transported by the scalar ABI.
    Real([f32; 2]),
}

/// The outer group is immutable for a specialization. The remainder are frame arguments.
#[derive(Clone, Debug)]
pub struct Requirement {
    /// Input domains in lowering order.
    pub inputs: Vec<Domain>,
    /// Length of the outer group.
    pub scheduled: usize,
    /// Maximum absolute output error as an exact rational.
    pub abs_error: (u64, NonZeroU64),
}
