//! Register allocation for selected functions.
//!
//! [`RegisterAllocator`] is a function from a selected [`Function`] to an
//! [`Allocated`] one; [`LinearScan`] (`local`) is its one implementation.
//! [`policy`] is what an allocator prefers, and [`resource`] is what it
//! allocates from: the pool, the frame, and the tokens they lend.

mod local;
mod policy;
pub(super) mod resource;

pub(super) use local::LinearScan;
pub(crate) use policy::{
    Definition, Destination, Eviction, Order, Prices, Saved, Seat, SlotPool, Tie,
};

use crate::codegen::emit::asm::{AsmProgram, Item, Label, Labels};
use crate::codegen::emit::{Block, Bound, CONST_POOL_ALIGN, Constants, Function, IsaBackend, Loop};
use crate::codegen::error::CompileError;
use alloc::vec::Vec;

/// Why an instruction is there. `EmitTraffic` counts them per scope.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::codegen::emit) enum Origin {
    Selected,
    /// A definition the backend can recompute, placed again where a read needs
    /// its value in a register ([`IsaBackend::rematerializable`]):
    /// `EmitTraffic`'s remats when it reads the constant pool
    /// ([`IsaBackend::reads_pool`]).
    Remat,
    Spill,
    Reload,
    /// A register copy ([`IsaBackend::copy`]): an operand the instruction
    /// overwrites in place, which is read again later.
    Copy,
}

/// An allocated instruction, and why it is there.
pub(in crate::codegen::emit) struct Emitted<'m, B: IsaBackend> {
    pub(in crate::codegen::emit) inst: B::Inst<Bound<'m, B>>,
    pub(in crate::codegen::emit) origin: Origin,
}

/// An allocated kernel: every register a borrowed token, every slot a
/// borrowed slot, every block argument a placed move. A block has no
/// parameters: they are slots.
pub(in crate::codegen::emit) struct Allocated<'m, B: IsaBackend> {
    pub(in crate::codegen::emit) blocks: Vec<Block<Emitted<'m, B>>>,
    pub(in crate::codegen::emit) loops: Vec<Loop>,
    constants: Constants<B::Constant>,
    labels: Labels,
    /// The position after the last instruction, where the data section's
    /// padding begins.
    pub(in crate::codegen::emit) text_end: Label,
    pub(in crate::codegen::emit) writes: super::RegisterMask,
    pub(in crate::codegen::emit) pressure: resource::Pressure,
    /// Selected (loop, value) pairs in the allocator's carry plan.
    pub(in crate::codegen::emit) carried: u64,
    pub(in crate::codegen::emit) frame_bytes: u64,
    /// Frame slots minted.
    pub(in crate::codegen::emit) slots: u64,
    /// Values read inside a loop that does not contain their definition.
    pub(in crate::codegen::emit) hoisted: u64,
    pub(in crate::codegen::emit) scheduled: Vec<u64>,
}

impl<'m, B: IsaBackend> Allocated<'m, B> {
    /// The kernel as a program for the assembler: its code, then its pool.
    /// The program owns the label mint from here on.
    pub(in crate::codegen::emit) fn program(&mut self) -> AsmProgram<&Emitted<'m, B>> {
        let mut text = Vec::new();
        for block in &self.blocks {
            text.push(Item::Bind(block.label));
            text.extend(block.insts.iter().map(Item::Inst));
        }
        text.push(Item::Bind(self.text_end));
        let mut data = Vec::new();
        if !self.constants.entries.is_empty() {
            data.push(Item::Align(CONST_POOL_ALIGN as u64));
        }
        data.push(Item::Bind(self.constants.label));
        for &(label, constant) in &self.constants.entries {
            let bytes = B::constant_bytes(constant);
            assert_eq!(
                bytes.len(),
                size_of::<B::Constant>(),
                "pool entries sit back to back, so `Constant::offset` is the entry's size times its index"
            );
            data.push(Item::Bind(label));
            data.push(Item::Bytes(bytes));
        }
        AsmProgram {
            text,
            data,
            labels: core::mem::take(&mut self.labels),
        }
    }
}

/// Binds every value of a selected function to a register or a frame slot.
pub(in crate::codegen::emit) trait RegisterAllocator<'m, B: IsaBackend> {
    /// # Errors
    /// [`CompileError::BudgetExceeded`] when the frame cannot hold the spills.
    fn allocate(self, function: Function<B>) -> Result<Allocated<'m, B>, CompileError>;
}
