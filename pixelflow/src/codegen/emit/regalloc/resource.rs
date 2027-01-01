//! The machine's resources: registers and frame slots, as tokens.
//!
//! A leaf module: a [`Reg`] is minted only by [`Pool::mint`], a [`Lease`] only
//! by [`Leases::new`], a [`FrameSlot`] only by [`Frame`], and an [`In`],
//! [`Out`] or [`InOut`] only from a lease, so a register chosen anywhere but
//! the allocator does not compile. Values and labels are names and copy;
//! these are resources and move.
//!
//! What an encoder's register field takes is one of those borrows, never a
//! number: the number is read off the token at the field ([`Reg::number`]),
//! and a register the ISA or the ABI fixes (`rsp`, `sp`, `xzr`, `x30`, `k0`)
//! is not a register here at all but bits of the word that names it.

use super::policy::{Prices, SlotPool};
use crate::codegen::emit::{
    Class, File, FileId, FlagsFile, GeneralFile, IsaBackend, OpmaskFile, VectorFile,
};
use crate::codegen::error::CompileError;
use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::cell::Cell;
use core::marker::PhantomData;
use core::ops::{Deref, RangeInclusive};

/// The largest frame a kernel may lay out. [`Frame::lease_vector`] refuses a vector
/// slot past it, and the nest's layout refuses the whole frame (spills, fold
/// roots and parks) past it, so every slot offset is below it by construction.
pub(in crate::codegen::emit) const MAX_FRAME: u32 = 2 * 1024 * 1024;

/// Why a frame was refused for passing [`MAX_FRAME`].
pub(in crate::codegen::emit) const FRAME_OVERFLOW: &str =
    "spill frame overflow: exceeds 2MB stack limit";

/// Whether a register is volatile (caller-saved) or must be moved into the
/// frame save pool on entry and restored on exit if written.
///
/// Ordered `Volatile < CalleeSaved` so allocator tie-breaking prefers
/// caller-saved registers before borrowing a callee-saved one.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum RegisterTier {
    Volatile,
    CalleeSaved,
}

/// The table of callee-saved registers owned by the caller's ABI for a
/// [`Pool`]: tracks which registers require save/restore guards on entry/exit.
#[derive(Copy, Clone, Debug)]
pub(super) struct CalleeSavedTable {
    masks: super::super::RegisterMask,
}

impl CalleeSavedTable {
    fn from_file(bank: super::super::RegisterFile) -> Self {
        Self {
            masks: [
                bank.callee_saved_mask(FileId::Vector),
                bank.callee_saved_mask(FileId::General),
                bank.callee_saved_mask(FileId::Opmask),
                bank.callee_saved_mask(FileId::Flags),
            ],
        }
    }

    pub(super) fn tier(&self, file: FileId, number: u8) -> RegisterTier {
        if self.masks[file as usize] & (1u64 << number) != 0 {
            RegisterTier::CalleeSaved
        } else {
            RegisterTier::Volatile
        }
    }

    /// Filter the pool's written-register mask down to the callee-saved subset
    /// that `Enter`/`Ret` must save into the frame pool and restore on return.
    pub(super) fn save_mask(
        &self,
        writes: super::super::RegisterMask,
    ) -> super::super::RegisterMask {
        [
            writes[FileId::Vector as usize] & self.masks[FileId::Vector as usize],
            writes[FileId::General as usize] & self.masks[FileId::General as usize],
            writes[FileId::Opmask as usize] & self.masks[FileId::Opmask as usize],
            writes[FileId::Flags as usize] & self.masks[FileId::Flags as usize],
        ]
    }
}

/// A physical register of file `F` on backend `B`. A resource, not a name.
///
/// Branded by backend, so an AVX-512 token cannot reach an AVX2 encoder, whose
/// VEX prefix would drop bit 4 and encode `zmm20` as `ymm12`.
pub(in crate::codegen::emit) struct Reg<B: IsaBackend, F: File> {
    number: u8,
    written: Cell<bool>,
    extended: bool,
    tier: RegisterTier,
    _brand: PhantomData<fn() -> (B, F)>,
}

impl<B: IsaBackend, F: File> Reg<B, F> {
    /// The number the encoding's register fields take (`ModRM`, `VEX.vvvv`,
    /// `Rd`/`Rn`/`Rm`): a width the ISA dictates. The one way a number leaves
    /// this module, and it is reached only through an [`In`], [`Out`] or
    /// [`InOut`], at the field that holds it.
    pub(in crate::codegen::emit) fn number(&self) -> u8 {
        self.number
    }
}

/// Every member of the active register file, minted. One per compile.
pub(in crate::codegen::emit) struct Pool<B: IsaBackend> {
    pub(super) file: super::super::RegisterFile,
    callee_saved: CalleeSavedTable,
    vector: Box<[Reg<B, VectorFile>]>,
    general: Box<[Reg<B, GeneralFile>]>,
    opmask: Box<[Reg<B, OpmaskFile>]>,
    flags: Box<[Reg<B, FlagsFile>]>,
}

impl<B: IsaBackend> Pool<B> {
    /// The only constructor of a [`Reg`].
    pub(in crate::codegen::emit) fn mint() -> Self {
        Self::with_file(B::FILE)
    }

    pub(in crate::codegen::emit) fn with_file(bank: super::super::RegisterFile) -> Self {
        let callee_saved = CalleeSavedTable::from_file(bank);
        fn file<B: IsaBackend, F: File>(
            bank: super::super::RegisterFile,
            callee_saved: CalleeSavedTable,
        ) -> Box<[Reg<B, F>]> {
            bank.members(F::ID)
                .iter()
                .map(|&number| Reg {
                    number,
                    written: Cell::new(false),
                    extended: !B::FILE.members(F::ID).contains(&number),
                    tier: callee_saved.tier(F::ID, number),
                    _brand: PhantomData,
                })
                .collect()
        }
        Self {
            file: bank,
            callee_saved,
            vector: file(bank, callee_saved),
            general: file(bank, callee_saved),
            opmask: file(bank, callee_saved),
            flags: file(bank, callee_saved),
        }
    }

    pub(super) fn callee_saved(&self) -> CalleeSavedTable {
        self.callee_saved
    }

    /// Include tied writes, copies, rematerialization and late spill addresses.
    pub(super) fn writes(&self) -> super::super::RegisterMask {
        fn mask<B: IsaBackend, F: File>(file: &[Reg<B, F>]) -> u64 {
            file.iter()
                .filter(|reg| reg.written.get())
                .fold(0, |m, r| m | 1u64 << r.number)
        }
        [
            mask(&self.vector),
            mask(&self.general),
            mask(&self.opmask),
            mask(&self.flags),
        ]
    }

    /// A lease of general register `number` at a point the scan has left: the
    /// allocator's one past-tense lease. [`Leases::new`] lends every register
    /// once, for the present; this lends one again, for a store placed behind
    /// the scan (`local::Scan::store_at_definition`), whose address register
    /// is the one the allocator's own record of that point says was lent to
    /// nothing there (`general_free_at`). It binds that store and is dropped.
    ///
    /// # Panics
    /// If `number` is not a member of the general file.
    pub(super) fn past(&self, number: u8) -> Lent<'_, B> {
        let reg = self.general.iter().find(|reg| reg.number == number);
        let reg = reg.unwrap_or_else(|| panic!("general register {number} is in no pool"));
        Lent::General(Lease(reg))
    }
}

/// Physical pressure is capacity minus the fewest free leases, independently
/// per file. Sample only states where a free list can shrink. Transfers, ties,
/// and returning leases cannot raise the peak. No walk over live values.
pub(in crate::codegen::emit) struct Pressure {
    capacity: [u8; 4],
    fewest_free: [usize; 4],
}

impl Pressure {
    pub(super) fn at_entry<B: IsaBackend>(pool: &Pool<B>, free: &[Vec<Lent<'_, B>>; 4]) -> Self {
        let capacity = [
            FileId::Vector,
            FileId::General,
            FileId::Opmask,
            FileId::Flags,
        ]
        .map(|file| u8::try_from(pool.file.members(file).len()).expect("register count fits u8"));
        Self {
            capacity,
            fewest_free: free.each_ref().map(Vec::len),
        }
    }

    pub(super) fn observe(&mut self, file: FileId, free: usize) {
        let fewest = &mut self.fewest_free[file as usize];
        *fewest = (*fewest).min(free);
    }

    /// A spill inserted behind the scan borrows one address register
    /// temporarily, relative to the free set at the insertion point.
    pub(super) fn late_address(&mut self, free: u64, number: u8) {
        let bit = 1u64 << number;
        assert_ne!(free & bit, 0, "a late address needs a free register");
        self.observe(FileId::General, (free ^ bit).count_ones() as usize);
    }

    pub(in crate::codegen::emit) fn capacity(&self, file: FileId) -> u8 {
        self.capacity[file as usize]
    }

    pub(in crate::codegen::emit) fn peak(&self, file: FileId) -> u8 {
        let free = u8::try_from(self.fewest_free[file as usize]).expect("free count fits u8");
        self.capacity(file)
            .checked_sub(free)
            .expect("free leases exceed capacity")
    }
}

#[test]
fn late_addresses_count_at_the_store_and_release_between_stores() {
    let mut pressure = Pressure {
        capacity: [16, 8, 7, 1],
        fewest_free: [16, 6, 7, 1],
    };
    pressure.observe(FileId::Opmask, 4);
    pressure.observe(FileId::Opmask, 6);
    let free_at_store = (1 << 3) | (1 << 12) | (1 << 14);
    pressure.late_address(free_at_store, 3);
    pressure.late_address(free_at_store, 14);
    assert_eq!(pressure.peak(FileId::General), 6);
    assert_eq!(pressure.peak(FileId::Opmask), 3);
    assert_eq!(pressure.peak(FileId::Vector), 0);
}

/// The allocator's exclusive right to one register for one allocation.
///
/// Not `Copy`, not `Clone`. [`Leases::new`] makes exactly one per member of a
/// pool, and only the allocator can call it. During allocation a free list
/// owns a lease, binding a value moves the lease into the value's state, and
/// eviction and death move it back. So two live values in one register is
/// unrepresentable in the scan's state.
pub(in crate::codegen::emit) struct Lease<'m, B: IsaBackend, F: File>(&'m Reg<B, F>);

impl<'m, B: IsaBackend, F: File> Lease<'m, B, F> {
    fn number(&self) -> u8 {
        self.0.number
    }

    /// The register as an instruction's read.
    pub(super) fn read<C: Class<File = F>>(&self) -> In<'m, B, C> {
        In(self.0, PhantomData)
    }

    /// The register as an instruction's write or early write.
    pub(super) fn write<C: Class<File = F>>(&self) -> Out<'m, B, C> {
        self.0.written.set(true);
        Out(self.0, PhantomData)
    }

    /// The register as a read the instruction overwrites in place.
    pub(super) fn tie<C: Class<File = F>>(&self) -> InOut<'m, B, C> {
        self.0.written.set(true);
        InOut(self.0, PhantomData)
    }
}

/// A lease whose file is a run-time fact: what the scan, which meets values of
/// every class, holds. [`File::lease`] gets the typed lease back where an
/// instruction field has a class.
pub(in crate::codegen::emit) enum Lent<'m, B: IsaBackend> {
    Vector(Lease<'m, B, VectorFile>),
    General(Lease<'m, B, GeneralFile>),
    Opmask(Lease<'m, B, OpmaskFile>),
    Flags(Lease<'m, B, FlagsFile>),
}

impl<B: IsaBackend> Lent<'_, B> {
    pub(super) fn file(&self) -> FileId {
        match self {
            Lent::Vector(_) => FileId::Vector,
            Lent::General(_) => FileId::General,
            Lent::Opmask(_) => FileId::Opmask,
            Lent::Flags(_) => FileId::Flags,
        }
    }

    /// The caller has made a bank outside the volatile leaf set available.
    pub(super) fn extended(&self) -> bool {
        match self {
            Lent::Vector(lease) => lease.0.extended,
            Lent::General(lease) => lease.0.extended,
            Lent::Opmask(lease) => lease.0.extended,
            Lent::Flags(lease) => lease.0.extended,
        }
    }

    /// Whether this register is volatile or belongs to the callee-saved table.
    pub(super) fn tier(&self) -> RegisterTier {
        match self {
            Lent::Vector(lease) => lease.0.tier,
            Lent::General(lease) => lease.0.tier,
            Lent::Opmask(lease) => lease.0.tier,
            Lent::Flags(lease) => lease.0.tier,
        }
    }

    /// The register's hardware number.
    pub(super) fn number(&self) -> u8 {
        match self {
            Lent::Vector(lease) => lease.number(),
            Lent::General(lease) => lease.number(),
            Lent::Opmask(lease) => lease.number(),
            Lent::Flags(lease) => lease.number(),
        }
    }
}

impl<B: IsaBackend> core::fmt::Debug for Lent<'_, B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:?} register {}", self.file(), self.number())
    }
}

/// The registers the ABI hands the entry block, already bound: initial
/// ownership, not a reservation, so once a parameter is dead or spilled its
/// register is free.
pub(super) struct EntryLeases<'m, B: IsaBackend> {
    pub(super) ctx: Lease<'m, B, GeneralFile>,
    pub(super) out: Lease<'m, B, GeneralFile>,
    pub(super) pitch: Lease<'m, B, GeneralFile>,
}

/// One allocation's leases. The entry's three are handed out already bound,
/// so the allocator never looks a register up by number.
pub(super) struct Leases<'m, B: IsaBackend> {
    pub(super) vector: Vec<Lease<'m, B, VectorFile>>,
    pub(super) general: Vec<Lease<'m, B, GeneralFile>>,
    pub(super) opmask: Vec<Lease<'m, B, OpmaskFile>>,
    pub(super) flags: Vec<Lease<'m, B, FlagsFile>>,
    pub(super) entry: EntryLeases<'m, B>,
}

impl<'m, B: IsaBackend> Leases<'m, B> {
    /// `pub(super)`: `regalloc` only. Selection, the backends and the
    /// assembler cannot obtain a lease.
    pub(super) fn new(pool: &'m Pool<B>) -> Self {
        fn all<'m, B: IsaBackend, F: File>(regs: &'m [Reg<B, F>]) -> Vec<Lease<'m, B, F>> {
            regs.iter().map(Lease).collect()
        }
        fn take<'m, B: IsaBackend>(
            general: &mut Vec<Lease<'m, B, GeneralFile>>,
            number: u8,
        ) -> Lease<'m, B, GeneralFile> {
            let at = general
                .iter()
                .position(|lease| lease.number() == number)
                .expect("RegisterFile::new proves each entry register is a general member");
            general.remove(at)
        }
        let mut general = all(&pool.general);
        let abi = pool.file.entry();
        let entry = EntryLeases {
            ctx: take(&mut general, abi.ctx),
            out: take(&mut general, abi.out),
            pitch: take(&mut general, abi.pitch),
        };
        Self {
            vector: all(&pool.vector),
            general,
            opmask: all(&pool.opmask),
            flags: all(&pool.flags),
            entry,
        }
    }
}

/// A register as one instruction's read, one write or one in-place update: a
/// shared borrow of the pool's token, copied out of the lease its value held
/// at that instruction. Three types, so that `walk` cannot put a read where a
/// write belongs. Each is made only from a [`Lease`], and none is `Copy`:
/// each is produced for exactly one operand.
pub(in crate::codegen::emit) struct In<'m, B: IsaBackend, C: Class>(
    &'m Reg<B, C::File>,
    PhantomData<C>,
);
/// See [`In`].
pub(in crate::codegen::emit) struct Out<'m, B: IsaBackend, C: Class>(
    &'m Reg<B, C::File>,
    PhantomData<C>,
);
/// See [`In`].
pub(in crate::codegen::emit) struct InOut<'m, B: IsaBackend, C: Class>(
    &'m Reg<B, C::File>,
    PhantomData<C>,
);

macro_rules! deref_to_reg {
    ($($operand:ident),*) => {$(
        impl<'m, B: IsaBackend, C: Class> Deref for $operand<'m, B, C> {
            type Target = Reg<B, C::File>;
            fn deref(&self) -> &Reg<B, C::File> {
                self.0
            }
        }
    )*};
}
deref_to_reg!(In, Out, InOut);

/// A frame slot's name: `Copy`, carried by selected-stage instructions the way
/// [`ValueName`](crate::codegen::emit::ValueName) is.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::codegen::emit) struct SlotName(u64);

/// A frame slot: at `offset` from the stack pointer, fixed at mint. A
/// descriptor, `Copy`: the instruction the allocator binds as it places it
/// carries one while the frame is still growing. The right to use the slot is
/// the frame's ([`SlotLease`], and the vector spans [`Frame::lease_vector`]
/// keeps), not the descriptor's.
#[derive(Copy, Clone, Debug)]
pub(in crate::codegen::emit) struct FrameSlot {
    name: SlotName,
    offset: u64,
}

impl FrameSlot {
    /// Bytes from the stack pointer. The control plane is 64-bit: each encoder
    /// narrows this to its displacement field, and the backend's `spill` and
    /// `reload` turn an offset that does not fit into address arithmetic.
    pub(in crate::codegen::emit) fn offset(&self) -> u64 {
        self.offset
    }

    pub(in crate::codegen::emit) fn name(&self) -> SlotName {
        self.name
    }
}

/// The allocator's exclusive right to one narrow slot, until it is released.
/// Affine, with no lifetime: the offset is fixed at mint, so nothing borrows
/// the frame while the scan grows it. A vector slot has no such token: it is
/// leased for the span of one value, and [`Frame::lease_vector`] checks the
/// spans.
pub(super) struct SlotLease {
    name: SlotName,
}

impl SlotLease {
    pub(super) fn name(&self) -> SlotName {
        self.name
    }
}

/// Bytes of a narrow slot: a `Pointer`, an `Integer` or an `Opmask`.
const NARROW_BYTES: u64 = 8;
/// The most narrow slots: an `ldr x, [sp, #imm12·8]` on aarch64 reaches
/// `imm12` 0 through 4095, which is 4096 slots, and one bound serves every
/// target.
const MAX_NARROW_SLOTS: u64 = 4096;
/// The stack pointer's alignment, on both ABIs.
const SP_ALIGN: u64 = 16;

const fn align_up(n: u64, to: u64) -> u64 {
    n.next_multiple_of(to)
}

/// One function's frame, and the stack pointer with it.
///
/// - **Layout.** The narrow region (8 bytes a slot) occupies `[0, 8·N)`, where
///   `N` is the peak number of simultaneously live narrow values, measured by
///   the allocator before the scan. The vector region starts at
///   `align_up(8·N, max(16, vector_bytes))` and grows as the scan leases
///   slots.
/// - **A vector slot is leased for a span.** A value is stored right after its
///   definition, but the scan only learns it must be when it first evicts the
///   value, so slots are not handed out in the order their spans begin. A
///   slot is shared by values whose spans are disjoint. The stock price
///   favors the one freed latest.
/// - **Size.** The vector region's high-water mark, or the narrow region
///   alone when no vector was spilled, aligned to the stack pointer's 16.
/// - **The stack pointer is the frame's.** Its only readers are frame-slot
///   operands and the backend's slot address, and its only writers are the
///   function's `Enter` and `Ret`. It is in no class.
pub(in crate::codegen::emit) struct Frame {
    vector_bytes: u64,
    /// The narrow region's slots first, then the vector region's, in mint
    /// order: a name is an index.
    slots: Vec<FrameSlot>,
    narrow: u64,
    vector_start: u64,
    free_narrow: BTreeSet<SlotName>,
    /// Each vector slot, by the last position any value leased it holds it to.
    vector_ends: BTreeSet<(usize, SlotName)>,
}

impl Frame {
    pub(in crate::codegen::emit) fn empty(vector_bytes: u64) -> Self {
        Self {
            vector_bytes,
            slots: Vec::new(),
            narrow: 0,
            vector_start: 0,
            free_narrow: BTreeSet::new(),
            vector_ends: BTreeSet::new(),
        }
    }

    /// Lay out the narrow region for `peak` simultaneously live narrow values.
    /// Once, before any lease.
    ///
    /// # Errors
    /// [`CompileError::BudgetExceeded`] past [`MAX_NARROW_SLOTS`].
    pub(super) fn reserve_narrow(&mut self, peak: u64) -> Result<(), CompileError> {
        assert!(
            self.slots.is_empty(),
            "the narrow region is laid out once, before any slot is leased"
        );
        if peak > MAX_NARROW_SLOTS {
            return Err(CompileError::BudgetExceeded(
                "more live pointers and integers than the narrow frame region addresses",
            ));
        }
        self.narrow = peak;
        self.vector_start = align_up(peak * NARROW_BYTES, SP_ALIGN.max(self.vector_bytes));
        for offset in (0..peak).map(|i| i * NARROW_BYTES) {
            self.mint(offset);
        }
        self.free_narrow = self.slots.iter().map(FrameSlot::name).collect();
        Ok(())
    }

    fn mint(&mut self, offset: u64) -> SlotName {
        let name = SlotName(self.slots.len() as u64);
        self.slots.push(FrameSlot { name, offset });
        name
    }

    /// A free narrow slot. The stock row chooses the lowest offset.
    ///
    /// # Panics
    /// More narrow values live than the peak [`reserve_narrow`](Self::reserve_narrow)
    /// laid out is an allocator bug: the peak is measured before the scan.
    pub(super) fn lease_narrow(&mut self, value: u64, prices: &impl Prices) -> SlotLease {
        let name = if prices.price_slots(SlotPool::Narrow) {
            let best = self
                .free_narrow
                .iter()
                .copied()
                .min_by_key(|&slot| prices.slot(value, self.slot(slot).offset(), None));
            best.map(|slot| self.free_narrow.take(&slot).expect("ranked slot is free"))
        } else {
            self.free_narrow.pop_first()
        }
        .expect("more narrow values live than the peak the frame was laid out for");
        SlotLease { name }
    }

    /// A vector slot whose span no other value's span
    /// meets, minting one past the vector region's high-water mark when there
    /// is none.
    ///
    /// A lease is taken at a scan position inside its own span, and every
    /// earlier lease began at or before its own, so an earlier span meets this
    /// one exactly when it ends at or after this one starts: a slot is free
    /// when the last position it was leased to is before `span`'s start.
    ///
    /// # Errors
    /// [`CompileError::BudgetExceeded`] when the frame would pass `MAX_FRAME`.
    pub(super) fn lease_vector(
        &mut self,
        value: u64,
        span: RangeInclusive<usize>,
        prices: &impl Prices,
    ) -> Result<SlotName, CompileError> {
        let mut free = self
            .vector_ends
            .range(..(*span.start(), SlotName(0)))
            .rev()
            .copied();
        // Iterating latest end first preserves the existing equal-end order.
        let freed = if prices.price_slots(SlotPool::Vector) {
            free.min_by_key(|&(end, slot)| {
                prices.slot(value, self.slot(slot).offset(), Some((end, *span.start())))
            })
        } else {
            free.next()
        };
        let name = match freed {
            Some(slot) => {
                assert!(self.vector_ends.remove(&slot), "ranked vector slot is free");
                slot.1
            }
            None => {
                let offset = self.vector_end();
                if offset + self.vector_bytes > u64::from(MAX_FRAME) {
                    return Err(CompileError::BudgetExceeded(FRAME_OVERFLOW));
                }
                self.mint(offset)
            }
        };
        assert!(
            self.vector_ends.insert((*span.end(), name)),
            "vector slot leased twice"
        );
        Ok(name)
    }

    /// Where the next vector slot would start.
    fn vector_end(&self) -> u64 {
        let vectors = self.slots.len() as u64 - self.narrow;
        self.vector_start + vectors * self.vector_bytes
    }

    /// Return a narrow slot: its value is dead.
    pub(super) fn release(&mut self, slot: SlotLease) {
        assert!(
            self.free_narrow.insert(slot.name),
            "narrow slot returned twice"
        );
    }

    /// How many slots the frame has minted: the narrow region's, then the
    /// vector region's.
    pub(super) fn minted(&self) -> u64 {
        self.slots.len() as u64
    }

    pub(in crate::codegen::emit) fn slot(&self, name: SlotName) -> FrameSlot {
        self.slots[name.0 as usize]
    }

    /// The frame's size in bytes: what `Enter` subtracts from the stack
    /// pointer.
    pub(in crate::codegen::emit) fn bytes(&self) -> u64 {
        let vectors = self.slots.len() as u64 - self.narrow;
        if vectors == 0 {
            return align_up(self.narrow * NARROW_BYTES, SP_ALIGN);
        }
        self.vector_end()
    }
}

/// The frame's finalized size and lazy callee-saved write mask, as `Enter` and
/// `Ret` take them: set once, when the scan ends and both the frame and the set
/// of written registers are final. An instruction is bound as the scan places
/// it, before either is final, so it holds this handle and the encoder reads
/// them through it. Owned beside the pool, for one compile.
pub(in crate::codegen::emit) struct FrameBytes {
    bytes: Cell<Option<u64>>,
    saved: Cell<Option<super::super::RegisterMask>>,
}

impl FrameBytes {
    pub(in crate::codegen::emit) fn pending() -> Self {
        Self {
            bytes: Cell::new(None),
            saved: Cell::new(None),
        }
    }

    /// # Panics
    /// If the frame was finalized already: the frame is final once.
    pub(super) fn set(&self, bytes: u64, saved: super::super::RegisterMask) {
        assert!(
            self.bytes.replace(Some(bytes)).is_none() && self.saved.replace(Some(saved)).is_none(),
            "the frame's size is set once, when the scan ends"
        );
    }

    /// # Panics
    /// If the scan has not ended: nothing encodes before allocation is done.
    pub(in crate::codegen::emit) fn get(&self) -> u64 {
        self.bytes
            .get()
            .expect("the frame's size is read before the scan ended")
    }

    /// Callee-saved registers written during this allocation, per file.
    ///
    /// # Panics
    /// If the scan has not ended: nothing encodes before allocation is done.
    pub(in crate::codegen::emit) fn saved(&self) -> super::super::RegisterMask {
        self.saved
            .get()
            .expect("the saved register mask is read before the scan ended")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::decision::SearchModel;

    #[test]
    fn price_only_free_slots_and_keep_the_end_of_a_span_live() {
        let stock = SearchModel::production();
        let trial = stock
            .reweighted([
                (("allocation.narrow_slot", "reverse"), 2),
                (("allocation.vector_slot", "end"), 2),
            ])
            .unwrap();
        for (prices, first_offset, reused_offset) in [(stock, 0, 32), (&trial, 8, 16)] {
            let mut frame = Frame::empty(16);
            frame.reserve_narrow(2).unwrap();
            let first = frame.lease_narrow(0, prices);
            let second = frame.lease_narrow(1, prices);
            assert_eq!(frame.slot(first.name()).offset(), first_offset);
            assert_ne!(first.name(), second.name());
            frame.release(first);
            let next = frame.lease_narrow(2, prices);
            assert_eq!(frame.slot(next.name()).offset(), first_offset);

            let a = frame.lease_vector(3, 0..=5, prices).unwrap();
            let b = frame.lease_vector(4, 2..=7, prices).unwrap();
            assert_ne!(a, b);
            // Both intervals end before the next begins.
            let reused = frame.lease_vector(5, 8..=10, prices).unwrap();
            assert_eq!(frame.slot(reused).offset(), reused_offset);
            // A late eviction can ask to store an older definition. Even
            // the interval ending exactly at 5 overlaps this one.
            let overlapping = frame.lease_vector(6, 5..=11, prices).unwrap();
            assert_eq!(frame.slot(overlapping).offset(), 48);
        }
    }
}
