//! JIT code emission for expression DAGs.
//!
//! ## Phases
//!
//! A schedule becomes machine code in three phases, `Pass`es run in a row
//! by `machine` on the backend of the tier it names:
//! - **Selection** (`Select`) walks the scoped schedule and builds a
//!   `Function`: blocks of instructions over values, which no register has
//!   been chosen for.
//! - **Allocation** (a `RegisterAllocator`, `LinearScan`, in `regalloc`) chooses every register and
//!   frame slot, and inserts the copies, spills and reloads its choices need.
//! - **Assembly** (`Assemble`, over `asm`) lays the blocks out and encodes
//!   them.
//!
//! The backends (`avx2`, `avx512`, `aarch64`) are `IsaBackend`s: what a
//! target contributes is its register file and its instructions, and nothing
//! else about a target reaches selection or allocation.
//!
//! ## The loop nest
//!
//! There is no collapse scaffold. A kernel reaches this module already
//! wrapped in the lattice's folds — rows, columns, lanes — by
//! [`pixelflow_ir::passes::legalize_back`], so the emitted function is one scope
//! (what runs once per call) with folds nested in it, every one a loop of
//! blocks: preheader, head, latch, exit. The lane fold is the one the `Write`
//! inside names as its lane, and it is executed *by lanes*: its binder is the
//! constant `[0, 1, …, L−1]`, it has no counter and no back edge, and its body
//! is inlined into the column fold's
//! (docs/archive/plans/2026-09-16-collapse-is-a-fold.md §2.2).
//!
//! A fold whose bound is a value arrives inside the guard
//! [`pixelflow_ir::passes::legalize_back`] builds (an `If`'s arm): its counter
//! starts at `lo`'s lane (plus zero, so a `-0.0` count starts at the integer 0
//! a literal seeds) and its latch compares against `hi`'s, and the arm is
//! skipped when the range is empty or a bound is not a count in `[0, 2²⁴]` (a
//! fraction, NaN and an infinity are none). The latch's compare reads two
//! registers, so `hi` is one the allocator carries across the loop or reloads
//! at each latch, where a literal end is a constant placed again at its read.
//!
//! The guard's masks are the call's when the bounds are. Its arm tests sit
//! where the fold does, in the innermost scope of the nest that the fold reads,
//! and run as often as that scope does. The first of these that holds:
//! - in an enclosing fold's scope, once per trip of it, when the fold's body or
//!   bound reads that fold's index (the innermost such fold's);
//! - in the column fold, in every batch of it, when it reads `X`;
//! - in the row fold, once per row, when it reads `Y`;
//! - in the body, once per call, when it reads none of these.
//!
//! A mask the register file cannot keep across the trips of that scope (an
//! opmask, on AVX-512) is reloaded each time the scope runs.
//!
//! ## Spilling
//!
//! Values the register file cannot hold go to frame slots, which the allocator
//! leases from the function's `Frame`. A spilled
//! value is stored right after its definition, which every path that reads it
//! has run, and reloaded into a register the allocator chose for the reload.

mod aarch64;
mod asm;
mod avx2;
mod avx512;
mod build;
mod call;
mod encoded;
mod executable;
mod regalloc;
mod register_file;
mod select;
mod traffic;
mod x86_64;

#[cfg(feature = "schedule-model")]
pub use crate::pipeline::compile_rows_with_schedule;
#[cfg(test)]
use crate::pipeline::{compile, compile_term};
pub use call::CallContext;
pub(crate) use executable::place;
pub use executable::{CompiledKernel, Page, StaticKernel};
pub use traffic::{EmitTraffic, ScopeTraffic, Trips};

use asm::{Encoding, Label, Labels, Patch};
use encoded::EncodedInst;
use regalloc::resource::{FrameBytes, FrameSlot, In, InOut, Lease, Lent, Out, SlotName};
pub(crate) use regalloc::{
    Definition, Destination, Eviction, Order, Prices, Saved, Seat, SlotPool, Tie,
};

/// Work in one body of the vector sweep, before interleaving.
pub(crate) struct Column {
    pub definitions: usize,
    pub arms: usize,
}

/// A closed symbol and its caller's directory.
struct Callee {
    ctx: Value<Pointer>,
    symbol: u64,
}

/// Prices for legal groupings of independent vectors before allocation.
pub(crate) trait ColumnPrices {
    fn column_cost(&self, vectors: u32, trips: u32, body: Column) -> u128;
}
use register_file::RegisterFile;

use crate::pass::Pass;
use crate::program::{Flow, IfArm, Scope, ScopedSchedule};

use alloc::vec::Vec;
use core::marker::PhantomData;

use crate::error::CompileError;
use crate::isa::{self, Feature, Isa};
use pixelflow_ir::kind::{OpKind, OpSet};

/// The constant pool's alignment: one NEON pool entry, so every `LDR Qt` from
/// it is an aligned vector load. x86's four-byte entries need no alignment and
/// take this one for the cache line. The padding that reaches it from the
/// last instruction follows the code's length, which is why a kernel's
/// trailing bytes can differ between two allocations of it by less than this.
const CONST_POOL_ALIGN: usize = 16;

/// What a value is at the machine level: the type an instruction's operand
/// field is declared with. `Pointer` and `Integer` live in the same file and
/// are different classes, so a base address cannot be handed a `row * pitch`
/// product.
///
/// Sealed: these five are all there are.
trait Class: sealed::Class + Copy + 'static {
    /// The register file a value of this class lives in.
    type File: File;
    /// This class as data: the allocator's view of a [`Value`].
    const ID: ClassId;
}

mod sealed {
    pub trait Class {}
    pub trait File {}
}

/// A physical register file of the machine. Sealed: these four are all any
/// target here has. A backend whose machine lacks one declares it empty, and
/// no instruction of that backend has a field in it.
trait File: sealed::File + Sized + 'static {
    const ID: FileId;
    /// The lease of this file that `lent` is, whose file was chosen at run
    /// time.
    ///
    /// # Panics
    /// If `lent` is a lease of another file.
    fn lease<'a, 'm, B: IsaBackend>(lent: &'a Lent<'m, B>) -> &'a Lease<'m, B, Self>;
}

/// `ymm`, `zmm`, `v`.
enum VectorFile {}
/// The 64-bit general-purpose registers.
enum GeneralFile {}
/// AVX-512's `k1`-`k7`. `k0` is not a member: an EVEX `aaa` of 0 means "no
/// mask".
enum OpmaskFile {}
/// x86 `EFLAGS`: one member. aarch64 has none, because nothing selected there
/// reads or writes `NZCV`.
enum FlagsFile {}

/// A [`File`] as data.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum FileId {
    Vector,
    General,
    Opmask,
    Flags,
}

impl sealed::File for VectorFile {}
impl sealed::File for GeneralFile {}
impl sealed::File for OpmaskFile {}
impl sealed::File for FlagsFile {}

impl File for VectorFile {
    const ID: FileId = FileId::Vector;
    fn lease<'a, 'm, B: IsaBackend>(lent: &'a Lent<'m, B>) -> &'a Lease<'m, B, Self> {
        match lent {
            Lent::Vector(lease) => lease,
            other => panic!("{other:?} is not a lease of the vector file"),
        }
    }
}
impl File for GeneralFile {
    const ID: FileId = FileId::General;
    fn lease<'a, 'm, B: IsaBackend>(lent: &'a Lent<'m, B>) -> &'a Lease<'m, B, Self> {
        match lent {
            Lent::General(lease) => lease,
            other => panic!("{other:?} is not a lease of the general file"),
        }
    }
}
impl File for OpmaskFile {
    const ID: FileId = FileId::Opmask;
    fn lease<'a, 'm, B: IsaBackend>(lent: &'a Lent<'m, B>) -> &'a Lease<'m, B, Self> {
        match lent {
            Lent::Opmask(lease) => lease,
            other => panic!("{other:?} is not a lease of the opmask file"),
        }
    }
}
impl File for FlagsFile {
    const ID: FileId = FileId::Flags;
    fn lease<'a, 'm, B: IsaBackend>(lent: &'a Lent<'m, B>) -> &'a Lease<'m, B, Self> {
        match lent {
            Lent::Flags(lease) => lease,
            other => panic!("{other:?} is not a lease of the flags file"),
        }
    }
}

/// A [`Class`] as data.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ClassId {
    Vector,
    Pointer,
    Integer,
    Opmask,
    Flags,
}

impl ClassId {
    /// The register file a value of this class lives in.
    fn file(self) -> FileId {
        match self {
            ClassId::Vector => FileId::Vector,
            ClassId::Pointer | ClassId::Integer => FileId::General,
            ClassId::Opmask => FileId::Opmask,
            ClassId::Flags => FileId::Flags,
        }
    }
}

/// One batch of `f32` lanes, which on a machine with one lane file is also a
/// mask.
#[derive(Copy, Clone, Debug)]
enum Vector {}

/// An address.
#[derive(Copy, Clone, Debug)]
enum Pointer {}

/// An integer: an index, a product.
#[derive(Copy, Clone, Debug)]
enum Integer {}

/// The condition flags.
#[derive(Copy, Clone, Debug)]
enum Flags {}

/// One batch of predicate bits, in AVX-512's mask file: a lane per bit.
#[derive(Copy, Clone, Debug)]
enum Opmask {}

impl sealed::Class for Vector {}
impl sealed::Class for Pointer {}
impl sealed::Class for Integer {}
impl sealed::Class for Flags {}
impl sealed::Class for Opmask {}

impl Class for Vector {
    type File = VectorFile;
    const ID: ClassId = ClassId::Vector;
}

impl Class for Pointer {
    type File = GeneralFile;
    const ID: ClassId = ClassId::Pointer;
}

impl Class for Integer {
    type File = GeneralFile;
    const ID: ClassId = ClassId::Integer;
}

impl Class for Flags {
    type File = FlagsFile;
    const ID: ClassId = ClassId::Flags;
}

impl Class for Opmask {
    type File = OpmaskFile;
    const ID: ClassId = ClassId::Opmask;
}

/// The classes the allocator's own instructions define: everything but
/// `Flags`, so a copy, a spill or a reload cannot write the flags.
trait Spill: Class {}

impl Spill for Vector {}
impl Spill for Pointer {}
impl Spill for Integer {}
impl Spill for Opmask {}

/// What the operands of an instruction are. An instruction enum is generic
/// over a stage and declares each field by what it does to its register.
trait Stage {
    /// A register the instruction defines.
    type Write<C: Class>;
    /// A register the instruction defines before it is done reading, so no
    /// operand may share it.
    type Early<C: Class>;
    /// A register the instruction reads.
    type Read<C: Class>;
    /// A register the instruction reads and overwrites in place.
    type Tie<C: Class>;
    /// A frame slot, as the instructions the allocator builds name one.
    type Slot;
    /// Where a branch goes.
    type Target;
    /// The frame's size, as `Enter` and `Ret` take it.
    type FrameSize;
}

/// A name for something computed, of class `C`: one definition, any number
/// of reads. A name, so `Copy`: names copy, resources move.
///
/// Minted by [`build::Builder`], whose `Def` is the right to define one.
#[derive(Copy, Clone, Debug)]
struct Value<C: Class> {
    id: u64,
    _class: PhantomData<C>,
}

impl<C: Class> Value<C> {
    /// The same name with its class as data.
    fn name(self) -> ValueName {
        ValueName {
            id: self.id,
            class: C::ID,
        }
    }
}

/// The same name with its class as data: the allocator's view.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ValueName {
    id: u64,
    class: ClassId,
}

impl ValueName {
    /// This name as a `Value<C>`.
    ///
    /// # Panics
    /// If the name is not of class `C`.
    fn typed<C: Class>(self) -> Value<C> {
        assert_eq!(self.class, C::ID, "{self:?} is not of the class asked for");
        Value {
            id: self.id,
            _class: PhantomData,
        }
    }
}

/// The stage selection builds at: operands are names, and the rights to
/// define them.
enum Selected {}

impl Stage for Selected {
    type Write<C: Class> = build::Def<C>;
    type Early<C: Class> = build::Early<C>;
    type Read<C: Class> = Value<C>;
    type Tie<C: Class> = build::Tie<C>;
    // Only instructions the allocator builds carry one.
    type Slot = SlotName;
    type Target = Target;
    type FrameSize = FrameSize;
}

/// The frame's size, as an operand of `Enter` and `Ret`: not known until the
/// allocator has laid the frame out.
#[derive(Copy, Clone, Debug)]
struct FrameSize;

/// How far a function's entry may move the stack pointer before it touches
/// what it moved over: one guard page is the smallest a thread's stack can
/// end in, and every host's page is at least this.
const STACK_PAGE: u32 = 4096;

/// A stage whose fields hold nothing: what [`IsaBackend::walk`] builds when
/// only the traversal matters.
enum Observed {}

impl Stage for Observed {
    type Write<C: Class> = ();
    type Early<C: Class> = ();
    type Read<C: Class> = ();
    type Tie<C: Class> = ();
    type Slot = ();
    type Target = ();
    type FrameSize = ();
}

/// The stage allocation builds, one instruction at a time as the scan places
/// it: borrowed tokens, slots as descriptors, block arguments already placed
/// as moves, and the frame's size as a handle the scan fills when it ends.
struct Bound<'m, B>(!, PhantomData<&'m fn() -> B>);

impl<'m, B: IsaBackend> Stage for Bound<'m, B> {
    type Write<C: Class> = Out<'m, B, C>;
    type Early<C: Class> = Out<'m, B, C>;
    type Read<C: Class> = In<'m, B, C>;
    type Tie<C: Class> = InOut<'m, B, C>;
    type Slot = FrameSlot;
    type Target = Label;
    type FrameSize = &'m FrameBytes;
}

/// Bytes from the stack pointer: a `disp32`.
fn slot_disp(slot: FrameSlot) -> i32 {
    i32::try_from(slot.offset()).expect("MAX_FRAME bounds every slot offset")
}

/// The frame's size, as the encoding's immediate.
fn frame_bytes(size: &FrameBytes) -> u32 {
    u32::try_from(size.get()).expect("MAX_FRAME bounds the frame")
}

/// How an instruction is rebuilt at stage `T`, one operand at a time. Each
/// method is the only way to turn its kind of field into `T`'s, so `walk` can
/// neither misreport an access nor skip a register.
trait Rebind<T: Stage> {
    fn read<C: Class>(&mut self, v: Value<C>) -> T::Read<C>;
    fn write<C: Class>(&mut self, d: &build::Def<C>) -> T::Write<C>;
    fn early<C: Class>(&mut self, d: &build::Early<C>) -> T::Early<C>;
    fn tie<C: Class>(&mut self, t: &build::Tie<C>) -> T::Tie<C>;
    fn slot(&mut self, s: SlotName) -> T::Slot;
    fn target(&mut self, t: &Target) -> T::Target;
    fn frame_size(&mut self) -> T::FrameSize;
}

/// How an instruction touches a register operand. A `Tie` yields two
/// entries: `Read`, and a `Tied` write naming that read's entry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Access {
    Read,
    Write,
    /// Written before the instruction is done reading: no read shares its
    /// register.
    Early,
    /// Overwrites the read at this index of the operand list, in place.
    Tied {
        read: usize,
    },
}

impl Access {
    /// Whether the operand's value must already be defined.
    fn reads(self) -> bool {
        matches!(self, Access::Read)
    }
}

/// One operand, as the allocator and the CFG read it. Immediates are typed
/// fields no phase before encoding reads, and an address is a composite
/// whose registers are listed here as reads.
#[derive(Debug)]
enum Operand {
    Reg {
        value: ValueName,
        access: Access,
    },
    /// A branch target and the arguments it passes. A block's successors are
    /// the `Target` operands of its last instruction.
    Target(Target),
    /// A frame slot: only on instructions the allocator inserted.
    Frame(SlotName),
}

/// Every operand of `inst`, in walk order: `walk` at a stage whose fields are
/// `()`, recording as it goes. The operand list and the binding are one
/// traversal, so they cannot disagree.
fn operands<B: IsaBackend>(inst: &B::Inst<Selected>) -> Vec<Operand> {
    struct Recorder(Vec<Operand>);

    impl Recorder {
        fn reg<C: Class>(&mut self, value: Value<C>, access: Access) {
            self.0.push(Operand::Reg {
                value: value.name(),
                access,
            });
        }
    }

    impl Rebind<Observed> for Recorder {
        fn read<C: Class>(&mut self, v: Value<C>) {
            self.reg(v, Access::Read);
        }
        fn write<C: Class>(&mut self, d: &build::Def<C>) {
            self.reg(d.value(), Access::Write);
        }
        fn early<C: Class>(&mut self, d: &build::Early<C>) {
            self.reg(d.value(), Access::Early);
        }
        fn tie<C: Class>(&mut self, t: &build::Tie<C>) {
            let read = self.0.len();
            self.reg(t.read(), Access::Read);
            self.reg(t.write(), Access::Tied { read });
        }
        fn slot(&mut self, s: SlotName) {
            self.0.push(Operand::Frame(s));
        }
        fn target(&mut self, t: &Target) {
            self.0.push(Operand::Target(t.clone()));
        }
        fn frame_size(&mut self) {}
    }

    let mut recorder = Recorder(Vec::new());
    let _ = B::walk(inst, &mut recorder);
    recorder.0
}

/// A label operand before allocation: where to go, and the values for the
/// target's parameters, in order.
#[derive(Clone, Debug)]
struct Target {
    label: Label,
    args: Vec<ValueName>,
}

/// An instruction and its [`operands`], computed once when selection pushed
/// it. The list is the instruction's own, so no entry holds one without the
/// other.
struct Pushed<I> {
    inst: I,
    operands: Vec<Operand>,
}

/// A label, the values defined on entry to it, and its instructions.
struct Block<I> {
    label: Label,
    /// Values defined on entry: what a phi is.
    params: Vec<ValueName>,
    insts: Vec<I>,
    /// The nest scope this block's code belongs to, for traffic and trip
    /// weighting.
    scope: Scope,
}

/// The ABI's three arguments: the entry block's parameters, with their
/// classes.
#[derive(Copy, Clone, Debug)]
struct Entry {
    ctx: Value<Pointer>,
    out: Value<Pointer>,
    pitch: Value<Integer>,
}

/// One sample's place in the lattice, as exact indices.
#[derive(Copy, Clone, Debug)]
struct Cell {
    row: Value<Integer>,
    col: Value<Integer>,
}

/// One surviving fold's loop: a contiguous run of blocks from `head` to the
/// one block that branches back to it.
struct Loop {
    head: Label,
    /// The enclosing loop, as an index into [`Function::loops`].
    parent: Option<usize>,
    /// How many times its body runs per call, or an estimate's price where a
    /// fold's range is not known: its own trips nested in its parent's.
    trips: Trips,
}

/// The pool section: its label, then each entry with its own label, in order.
struct Constants<K> {
    label: Label,
    entries: Vec<(Label, K)>,
}

/// One pool entry: its label (x86 reads it RIP-relative) and its byte offset
/// in the section (aarch64 reads `[pool base, #offset]`).
#[derive(Copy, Clone, Debug)]
struct Constant {
    label: Label,
    offset: u64,
}

/// A whole kernel, in layout order.
///
/// Invariants, established by selection and asserted by
/// [`build::Builder::finish`]:
/// - `blocks[0]` is the entry. Its parameters are `entry`'s three.
/// - Every minted label is bound by exactly one block or data item.
/// - Only a block's last instruction has `Target` operands.
/// - Exactly one block has none: the last.
/// - Every `Target`'s arguments match its block's parameters in arity and
///   class.
/// - A conditional branch has two targets, `taken` then `next`. `next` is the
///   following block and has no parameters.
/// - Every backward branch comes from the last block of a loop in `loops`
///   and targets that loop's head, and a loop has one.
/// - A forward branch that skips blocks stays in one scope and does not enter
///   or leave a loop.
///
/// **Dominance is relaxed in one way, and only one.**
/// - A guarded value may feed several selects on the same path of masks
///   and polarities. Each later block on that path takes the same branches.
/// - On the path where the arm's guard skipped it (no lane selects the arm),
///   the select still runs, and reads a register nothing wrote there. It takes
///   every lane from the arm that ran, so that register is never observed.
/// - So a definition dominates every read that *observes* it, not every
///   syntactic read.
/// - Interval liveness never carries the value above its definition, and join
///   invariant 2 takes its location from the path that defines it.
/// - No phase inserts a phi for it.
struct Function<B: IsaBackend> {
    /// Largest number of independent vector bodies live together.
    batches: u32,
    blocks: Vec<Block<Pushed<B::Inst<Selected>>>>,
    entry: Entry,
    loops: Vec<Loop>,
    constants: Constants<B::Constant>,
    labels: Labels,
    /// The class of every value, by id: the allocator numbers the values it
    /// mints from where this ends.
    classes: Vec<ClassId>,
    /// Scheduled ops the driver selected, per scope (the body, then the folds):
    /// what [`EmitTraffic`] reports as a scope's `instructions`.
    scheduled: Vec<u64>,
}

/// How a read gets a value that no register holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reread {
    /// From the value's stack slot.
    Slot,
    /// From the constant pool, by placing its definition again.
    Pool,
    /// By an instruction that reads no memory: a zero, an all-ones, an
    /// immediate.
    Idiom,
}

/// One physical register bit per hardware register, indexed by FileId.
type RegisterMask = [u64; 4];
type Definitions = alloc::collections::BTreeMap<u64, Machine>;

/// Everything about a target that selection needs. The driver and the
/// allocator are generic over it, and neither names a register, an opcode or an
/// encoding. The assembler is not generic over it: it imports nothing, and
/// takes the program a backend's `encode` produces.
trait IsaBackend: Sized + 'static {
    type Inst<S: Stage>;
    /// Exact selected opcode token for an ordered local query. The instruction
    /// family occupies the high word, its opcode field the low word. Neither
    /// a virtual value number nor an allocated register enters the token.
    fn opcode_token(inst: &Self::Inst<Selected>) -> u64;
    /// One pool entry: x86 `u32` (each load broadcasts a scalar), aarch64
    /// `[u32; 4]`. It occupies `size_of` bytes of the pool section.
    type Constant: Copy + Ord;
    /// What selection keeps for the whole function: aarch64's pool base value;
    /// nothing on x86.
    type Anchors: Default;
    /// One IR lane value as this machine holds it: `Value<Vector>` on AVX2
    /// and NEON; a `Vector` or an `Opmask` value on AVX-512.
    type Lane: Copy;
    /// The allocatable registers, by number, and where the ABI puts the
    /// arguments.
    const FILE: RegisterFile;
    /// Maximum additional simultaneous general registers that this backend
    /// needs to address a vector spill outside the immediate range.
    const VECTOR_SPILL_GPRS: usize = 0;
    /// Standalone C-ABI entry file: volatile registers plus any callee-saved
    /// registers lazily preserved by `Enter`/`Ret` if written.
    const STANDALONE_FILE: RegisterFile = Self::FILE;
    /// An outer entry may borrow additional registers under its ABI prologue.
    const CALLER_FILE: RegisterFile = Self::FILE;
    fn call_live<'a, 'm>(
        _inst: &'a mut Self::Inst<Bound<'m, Self>>,
    ) -> Option<&'a mut Option<RegisterMask>> {
        None
    }
    fn encode_caller(
        _inst: &Self::Inst<Bound<'_, Self>>,
        _out: &mut Encoding<'_>,
        _defs: &Definitions,
    ) {
        panic!("ISA has no internal call convention")
    }
    /// How many pool entries an instruction can reach. aarch64:
    /// `ldr q, [p, #imm12·16]`, so 4096. x86: `i32::MAX / 4`.
    const POOL_REACH: u64;
    /// Implemented store group sizes, in increasing tie order.
    const COLUMN_FACTORS: &'static [u32] = &[1];
    /// The optional ops (`Lookup`, `Popcount`, `UAddSat`, the bit matrix
    /// products) every machine of this tier has an instruction for. With what
    /// a target's features add ([`native_ops`]), these are what
    /// `passes::legalize_back` keeps; it writes every other in word
    /// arithmetic, so [`IsaBackend::lane`] is never handed one.
    const NATIVE: OpSet;

    fn byte_indices(
        _b: &mut build::Builder<Self>,
        _bytes: crate::packed::register_map::Mask,
    ) -> Result<Self::Lane, CompileError> {
        panic!("target has no register selector constants")
    }
    fn half(
        _b: &mut build::Builder<Self>,
        _op: crate::program::HalfOp,
        _operands: [Self::Lane; 2],
    ) -> Result<Self::Lane, CompileError> {
        panic!("target did not advertise halfword arithmetic")
    }
    // Selection. Operands are values; the driver resolved them.
    fn lane(
        b: &mut build::Builder<Self>,
        op: LaneOp<Self::Lane>,
    ) -> Result<Self::Lane, CompileError>;
    /// Select a lane op with target-agnostic consumer information from the
    /// schedule. Backends that defer single-use definitions override this;
    /// others inherit [`Self::lane`].
    fn lane_with_use(
        b: &mut build::Builder<Self>,
        op: LaneOp<Self::Lane>,
        _use_kind: crate::program::UseKind,
    ) -> Result<Self::Lane, CompileError> {
        Self::lane(b, op)
    }
    /// Whether the most recently selected constant is rematerializable (so the
    /// driver does not count it as an eager scheduled op).
    fn constant_is_rematerializable(b: &build::Builder<Self>) -> bool {
        b.ends_rematerializable()
    }
    /// Materialize `lane` as a concrete machine value name when it crosses a
    /// block or loop boundary (branch arguments, loop seeds/latches, stores).
    fn materialize(
        b: &mut build::Builder<Self>,
        lane: Self::Lane,
    ) -> Result<ValueName, CompileError>;
    /// A block parameter, read back as a lane.
    fn param_lane(param: ValueName) -> Self::Lane;
    fn call(
        _b: &mut build::Builder<Self>,
        _callee: Callee,
        _point: [Self::Lane; 2],
    ) -> Result<Self::Lane, CompileError> {
        panic!("ISA has no batch call ABI")
    }
    fn argument(_b: &mut build::Builder<Self>, _out: Value<Pointer>, _axis: u8) -> Self::Lane {
        panic!("ISA has no batch input ABI")
    }
    fn context(
        b: &mut build::Builder<Self>,
        ctx: Value<Pointer>,
        slot: u64,
    ) -> Result<Value<Pointer>, CompileError>;
    /// Exact lattice indices. Only a coordinate read enters the sample domain.
    fn index(b: &mut build::Builder<Self>, value: u32) -> Value<Integer>;
    fn coordinate(b: &mut build::Builder<Self>, index: Value<Integer>) -> Self::Lane;
    fn advance(b: &mut build::Builder<Self>, index: Value<Integer>, stride: u32) -> Value<Integer>;
    fn repeat(
        b: &mut build::Builder<Self>,
        index: Value<Integer>,
        end: Value<Integer>,
        edges: Edges,
    );
    /// Starting output address of a column sweep within a pitched row.
    fn address(b: &mut build::Builder<Self>, entry: Entry, cell: Cell) -> Value<Pointer>;
    /// Write the live lanes and return the address after them.
    fn store(
        b: &mut build::Builder<Self>,
        base: Value<Pointer>,
        values: &[Self::Lane],
        lanes: u32,
    ) -> Result<Value<Pointer>, CompileError>;
    /// End the block: go to `edges.taken` when no lane of `test.cond` selects
    /// `test.dead`'s arm; otherwise fall through to `edges.next`.
    fn branch(
        b: &mut build::Builder<Self>,
        test: Test<Self>,
        edges: Edges,
    ) -> Result<(), CompileError>;
    /// End the block: go to `to`. A `Fallthrough` when `to` is `next`.
    fn jump(b: &mut build::Builder<Self>, to: Target, next: Label);
    /// The entry block's `Enter`, and the backend's per-function values
    /// ([`build::Builder::anchors`]: aarch64's pool base).
    fn enter(b: &mut build::Builder<Self>);
    fn ret(b: &mut build::Builder<Self>);

    // The allocator's own instructions.
    // They take a class as data and match it once: `Flags` cannot be copied,
    // stored or loaded, and each backend refuses it.
    /// A fresh value holding `src`.
    fn copy(b: &mut build::Spiller<'_, Self>, src: ValueName) -> ValueName;
    /// Store `src` to `slot`. When `slot.offset()` does not encode: the slot's
    /// address into a fresh `Pointer`, then the store through it.
    fn spill(b: &mut build::Spiller<'_, Self>, src: ValueName, slot: FrameSlot);
    /// A fresh value of `class`, loaded from `slot`.
    fn reload(b: &mut build::Spiller<'_, Self>, class: ClassId, slot: FrameSlot) -> ValueName;

    /// Whether the allocator may place this instruction again where a read
    /// needs its definition, instead of storing it. It must have no effect,
    /// write one register first, of any class but `Flags`, and otherwise only
    /// read. The allocator asserts that, and places what it reads first (a
    /// pool load through aarch64's base register reads the base, which is
    /// itself one): pool loads, `movi`/`fmov` immediates, the zero and
    /// all-ones idioms.
    fn rematerializable(inst: &Self::Inst<Selected>) -> bool;

    /// Whether `inst` reads a constant from the pool: the memory read
    /// [`EmitTraffic`] counts as a remat. The zero and all-ones idioms bring a
    /// constant into a register without reading memory.
    fn reads_pool<S: Stage>(inst: &Self::Inst<S>) -> bool;

    /// How a read gets the value `inst` defines when no register holds it:
    /// which column of the target's `allocation.carry` row the read counts in.
    fn reread(inst: &Self::Inst<Selected>) -> Reread;

    /// If `inst` has an equivalent destructive encoding whose tied write
    /// overwrites read operand index `new_tied_read` instead of its current
    /// tied operand, return that re-tied instruction.
    fn retie_to_read(
        _inst: &Self::Inst<Selected>,
        _operands: &[Operand],
        _new_tied_read: usize,
    ) -> Option<Self::Inst<Selected>> {
        None
    }

    /// Rebuild `inst` at stage `T`, visiting each operand once, in field
    /// order. The only per-instruction traversal.
    fn walk<T: Stage>(inst: &Self::Inst<Selected>, f: &mut impl Rebind<T>) -> Self::Inst<T>;

    /// Encode one allocated instruction: its bytes, and the label fields in
    /// them.
    fn encode(inst: &Self::Inst<Bound<'_, Self>>, out: &mut Encoding<'_>);

    /// A pool entry as the bytes the data section holds.
    fn constant_bytes(constant: Self::Constant) -> Vec<u8>;
}

type LaneOp<L> = crate::selection::LaneOp<L, Value<Pointer>>;

/// Write the first `lanes` samples at the current column cursor.
struct Store<B: IsaBackend> {
    base: Value<Pointer>,
    value: B::Lane,
    lanes: u32,
}

/// A branch condition: the lane to test, and the arm that is dead when no
/// lane of it is set.
struct Test<B: IsaBackend> {
    cond: B::Lane,
    dead: IfArm,
}

/// Where a conditional branch goes: `taken`, or `next`, the block laid out
/// right after.
struct Edges {
    taken: Target,
    next: Label,
}

/// The executable and static traffic counts for one compiled program.
/// [`crate::lattice::compile`] returns these together for measurement.
pub struct CompileResult {
    /// The executable code.
    pub code: CompiledKernel,
    /// Frame slots minted: every slot a value or block parameter lives in.
    pub spill_count: u64,
    /// The frame's size in bytes, capped at 2 MiB: the encoders address a slot
    /// through a disp32 / imm12.
    pub frame_bytes: u64,
    /// Values computed outside a loop and read inside it: the values that
    /// live to a loop's latch.
    pub hoisted_values: u64,
    /// What was emitted, per scope of the nest — the static half of a cost
    /// model's inputs. Counted, never optimized: see [`EmitTraffic`].
    pub traffic: EmitTraffic,
}

// =============================================================================
// The one place a target decides anything
// =============================================================================

/// The target advertises physical projections. Deriving legal schedules
/// from these matrices belongs to the program builder.
pub(crate) fn half_dictionary()
-> impl IntoIterator<Item = (crate::program::HalfOp, crate::packed::register_map::Matrix)> {
    aarch64::projections::dictionary()
}

pub(crate) fn supports_half(target: isa::Target, batches: u32) -> bool {
    target.isa() == Isa::Neon && aarch64::Neon::COLUMN_FACTORS.contains(&batches)
}

/// Run `front`, the stages that make a scoped schedule, and then the emitter
/// on it, for `target`, on its tier's backend, stopping at the bytes
/// ([`Machine`]).
///
/// Every backend compiles on every host — emission is a pure function of the
/// program into a `Vec<u8>`, and an x86 machine is perfectly capable of
/// computing NEON instruction words. So the target does not decide which
/// backends *exist*; it decides which one is *instantiated*. The JIT names
/// the target `isa::target` read off CPUID at startup and maps the
/// result ([`Machine::load`]); `crate::aot` names each tier's guaranteed target
/// in turn and links the bytes instead. Each arm monomorphizes [`compile_on`] against one
/// concrete backend: static dispatch inside the compile, no `dyn`, no vtable.
/// The one `match` a compile takes is this, and it runs once per kernel, not
/// once per instruction.
///
/// `prices` answers what the emitter chooses by: which arms are guarded, which
/// values a loop carries and which register is given up. The caller supplies it,
/// and the emitter names nothing of where it comes from ([`Prices`]).
///
/// `front` is built once the backend is chosen, from the lane count its
/// register file gives: the width of a vector is the backend's to state.
///
/// No arm carries a `cfg`: the other architecture's backend is typechecked
/// and unit-tested on this host. There is no tier below AVX2+FMA on x86-64
/// (docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md).
///
/// Genuinely host-bound code lives in [`executable`] (the `KernelFn` ABI types
/// and the `mmap`/`mprotect` that makes bytes callable) and nowhere else.
pub(crate) fn machine<P, F, M>(
    target: isa::Target,
    front: F,
    input: P::Input,
    prices: &M,
) -> Result<Machine, CompileError>
where
    P: Pass<Output = ScopedSchedule<Flow>>,
    F: FnOnce(u32, crate::schedule::Native) -> P,
    M: Prices + ColumnPrices,
{
    Link::Entry(Default::default()).machine_linked(target, Lowering { front, input }, prices)
}

/// The front-end pass builder and the expression it will consume.
pub(crate) struct Lowering<F, T> {
    pub front: F,
    pub input: T,
}

static EMISSIONS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Process-wide number of native machine emissions started, including unsuccessful attempts.
/// For runtime isolation checks, compare snapshots in a dedicated process.
#[must_use]
pub fn emission_count() -> usize {
    EMISSIONS.load(core::sync::atomic::Ordering::Relaxed)
}

impl Link {
    pub(crate) fn machine_linked<P, F, M>(
        self,
        target: isa::Target,
        Lowering { front, input }: Lowering<F, P::Input>,
        prices: &M,
    ) -> Result<Machine, CompileError>
    where
        P: Pass<Output = ScopedSchedule<Flow>>,
        F: FnOnce(u32, crate::schedule::Native) -> P,
        M: Prices + ColumnPrices,
    {
        EMISSIONS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let link = self;
        let front = |lanes| front(lanes, native_schedule(target));
        match target.isa() {
            Isa::Avx2 => compile_on::<avx2::Avx2, P, _, _>(
                crate::emit::Lowering { front, input },
                prices,
                link,
            ),
            Isa::Avx512 => compile_on::<avx512::Avx512, P, _, _>(
                crate::emit::Lowering { front, input },
                prices,
                link,
            ),
            Isa::Neon => compile_on::<aarch64::Neon, P, _, _>(
                crate::emit::Lowering { front, input },
                prices,
                link,
            ),
        }
    }
}

/// Compute the fixed-shape platform cost vector for `target`: its tier's base
/// vector with each enabled optional CPU feature's native price applied.
#[must_use]
fn build_cost_vector(target: isa::Target) -> pixelflow_ir::PlatformCostVector {
    let base = match target.isa() {
        Isa::Avx2 => avx2::COST_VECTOR,
        Isa::Avx512 => avx512::COST_VECTOR,
        Isa::Neon => aarch64::COST_VECTOR,
    };
    target.features().fold(base, apply_feature_cost)
}

/// Apply the native op cost unlocked by one optional CPU [`Feature`]. Mirrors
/// [`feature_ops`].
const fn apply_feature_cost(
    vec: pixelflow_ir::PlatformCostVector,
    feature: Feature,
) -> pixelflow_ir::PlatformCostVector {
    match feature {
        // `vgf2p8affineqb` computes BitMatXor in one vector instruction.
        Feature::Gfni => vec.with_op(OpKind::BitMatXor, 5),
        // `vpopcntd` computes 16-lane Popcount in one 512-bit vector instruction.
        Feature::Vpopcntdq => vec.with_op(OpKind::Popcount, 3),
        // `sdot`/`udot` accumulate a 4-byte dot product in one instruction.
        // The mixed product has none: `legalize_back` writes it as two signed
        // ones, an exclusive or, a shift and an add (`MixedDot::ThroughSigned`),
        // and this is what those cost.
        Feature::DotProd => vec
            .with_op(OpKind::IDot, 4)
            .with_op(OpKind::UDot, 4)
            .with_op(OpKind::UIDot, 11),
    }
}

/// Fixed-shape platform cost vector for `target` (including any enabled
/// optional CPU features such as GFNI and VPOPCNTDQ).
#[must_use]
pub(crate) fn cost_vector(target: isa::Target) -> &'static pixelflow_ir::PlatformCostVector {
    static VECTORS: [std::sync::OnceLock<pixelflow_ir::PlatformCostVector>;
        isa::Target::SLOT_COUNT] = [const { std::sync::OnceLock::new() }; isa::Target::SLOT_COUNT];
    VECTORS[target.slot_index()].get_or_init(|| build_cost_vector(target))
}

/// Bytes in one vector register of `isa`'s backend: the batch the lattice's
/// lane fold is executed by. The arms mirror [`machine`]'s.
#[must_use]
pub(crate) fn vector_bytes(isa: Isa) -> usize {
    match isa {
        Isa::Avx2 => avx2::Avx2::FILE.vector_bytes() as usize,
        Isa::Avx512 => avx512::Avx512::FILE.vector_bytes() as usize,
        Isa::Neon => aarch64::Neon::FILE.vector_bytes() as usize,
    }
}

pub(crate) fn native_schedule(target: isa::Target) -> crate::schedule::Native {
    use crate::program::XorLayout;
    let xor = match target.isa() {
        Isa::Neon => XorLayout::Nibbles,
        Isa::Avx2 | Isa::Avx512 => XorLayout::Rows,
    };
    crate::schedule::Native::cpu(native_ops(target), xor)
}

/// The optional word ops `target` has an instruction for: its tier's
/// ([`IsaBackend::NATIVE`]) and each of its features'.
#[must_use]
pub(crate) fn native_ops(target: isa::Target) -> OpSet {
    let tier = match target.isa() {
        Isa::Avx2 => avx2::Avx2::NATIVE,
        Isa::Avx512 => avx512::Avx512::NATIVE,
        Isa::Neon => aarch64::Neon::NATIVE,
    };
    target.features().map(feature_ops).fold(tier, OpSet::union)
}

/// The ops an optional CPU feature adds an instruction for, on every tier that
/// can have it. The backends' [`IsaBackend::lane`] emits them.
///
/// It can only give an op its first instruction. `lane` is not told the target,
/// so on one tier an op has at most one instruction: a feature with a better
/// one for an op that is native already, or that another feature serves, does
/// not fit here. A fold's own saturating add reads [`IsaBackend::NATIVE`]
/// alone, so a feature that adds `UAddSat` does not reach it.
const fn feature_ops(feature: Feature) -> OpSet {
    match feature {
        // `vgf2p8affineqb` is the XOR-of-ANDs product. The or-of-ANDs one is no
        // function of parities, so it is not here.
        Feature::Gfni => OpSet::EMPTY.with(OpKind::BitMatXor),
        Feature::Vpopcntdq => OpSet::EMPTY.with(OpKind::Popcount),
        // No `UIDot`: `FEAT_DotProd` has no unsigned by signed product
        // (`USDOT` is `FEAT_I8MM`, which no row here probes).
        Feature::DotProd => OpSet::EMPTY.with(OpKind::IDot).with(OpKind::UDot),
    }
}

/// Lanes in one vector of backend `B`: a lane is one `f32`.
fn lanes_of<B: IsaBackend>() -> u32 {
    (B::FILE.vector_bytes() / core::mem::size_of::<f32>() as u64) as u32
}

/// `front` at `B`'s lane count, then select, allocate, assemble: the chain on
/// one backend.
fn compile_on<B, P, F, M>(
    Lowering { front, input }: Lowering<F, P::Input>,
    prices: &M,
    link: Link,
) -> Result<Machine, CompileError>
where
    B: IsaBackend,
    P: Pass<Output = ScopedSchedule<Flow>>,
    F: FnOnce(u32) -> P,
    M: Prices + ColumnPrices,
{
    let pool = match &link {
        Link::Entry(defs) if !defs.is_empty() => {
            regalloc::resource::Pool::<B>::with_file(B::CALLER_FILE)
        }
        Link::Entry(_) => regalloc::resource::Pool::<B>::with_file(B::STANDALONE_FILE),
        Link::Definition => regalloc::resource::Pool::<B>::mint(),
    };
    let mut frame = regalloc::resource::Frame::empty(B::FILE.vector_bytes());
    let frame_bytes = FrameBytes::pending();
    front(lanes_of::<B>())
        .then(crate::selection::Select(select::Native::<B, M>::new(
            prices,
        )))
        .then(regalloc::LinearScan {
            pool: &pool,
            frame: &mut frame,
            frame_bytes: &frame_bytes,
            prices,
        })
        .then(Assemble::<B>(PhantomData, link))
        .run(input)
}

/// Lay the allocated blocks out and encode them: a [`Machine`].
struct Assemble<'m, B: IsaBackend>(PhantomData<&'m fn() -> B>, Link);

pub(crate) enum Link {
    Entry(Definitions),
    Definition,
}

impl<'m, B: IsaBackend> Pass for Assemble<'m, B> {
    type Input = regalloc::Allocated<'m, B>;
    type Output = Machine;

    fn run(self, mut allocated: Self::Input) -> Result<Machine, CompileError> {
        let program = allocated.program();
        let assembled = match &self.1 {
            Link::Entry(definitions) if !definitions.is_empty() => asm::assemble_with(
                &program,
                |emitted, out| B::encode_caller(&emitted.inst, out, definitions),
                definitions,
            ),
            Link::Definition | Link::Entry(_) => {
                asm::assemble(&program, |emitted, out| B::encode(&emitted.inst, out))
            }
        };
        let traffic = EmitTraffic::of(&allocated, &assembled);
        Ok(Machine {
            code: assembled.code,
            writes: allocated.writes,
            spill_count: allocated.slots,
            frame_bytes: allocated.frame_bytes,
            hoisted_values: allocated.hoisted,
            traffic,
        })
    }
}

/// One tier's assembled code, still bytes: a [`CompileResult`] before its
/// code is mapped executable.
///
/// The bytes are position-independent with one condition, which whoever
/// places them must keep: they start on a 4 KiB boundary. aarch64's `ADRP`
/// reaches the constant pool by page, computed from buffer offsets (see
/// `aarch64::Inst::AdrpAdd`), so a base off a page boundary is off by a page.
pub(crate) struct Machine {
    writes: RegisterMask,
    pub(crate) code: Vec<u8>,
    spill_count: u64,
    frame_bytes: u64,
    hoisted_values: u64,
    traffic: EmitTraffic,
}

impl AsRef<[u8]> for Machine {
    fn as_ref(&self) -> &[u8] {
        &self.code
    }
}

impl Machine {
    /// Map the code executable: the JIT's ending. Only for the host's tier.
    pub(crate) fn load(self) -> Result<CompileResult, CompileError> {
        let code = unsafe { executable::CompiledKernel::from_code(&self.code)? };
        Ok(CompileResult {
            code,
            spill_count: self.spill_count,
            frame_bytes: self.frame_bytes,
            hoisted_values: self.hoisted_values,
            traffic: self.traffic,
        })
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{BinaryOp, Layout, Nest, Own};
    use pixelflow_ir::LatticeShape;
    use pixelflow_ir::arena::{ExprArena, ExprId};
    use pixelflow_ir::lit::Lit;
    use pixelflow_search::egraph::decision::SearchModel;

    /// The model of `B`'s own tier, whatever host runs the test.
    fn model_for<B: IsaBackend>() -> &'static SearchModel {
        let is_b = |isa: &Isa| vector_bytes(*isa) as u64 == B::FILE.vector_bytes();
        let isa = Isa::ALL.into_iter().find(is_b).expect("B is a tier's");
        isa.guaranteed().search_model()
    }

    mod guard_join;

    /// `a` compiled for backend `B` on whatever host runs the test: the
    /// schedule at `B`'s own lane count, then the stages `compile` runs after it.
    fn compile_for<B: IsaBackend>(
        term: pixelflow_ir::Term<'_>,
        shape: LatticeShape,
    ) -> Result<CompileResult, CompileError> {
        let scoped = Nest.then(Own).then(Layout);
        let lowered = crate::schedule::legalization(shape, lanes_of::<B>(), B::NATIVE)
            .then(crate::schedule::Lower(crate::program::XorLayout::Rows))
            .run(term)
            .expect("legalize");
        let mut result = compile_on::<B, _, _, _>(
            crate::emit::Lowering {
                front: |_| scoped,
                input: lowered,
            },
            model_for::<B>(),
            Link::Entry(Default::default()),
        )?
        .load()?;
        result.code.tables = term.env().buffers.len();
        Ok(result)
    }

    /// Every op a target's [`native_ops`] claims a hardware instruction for
    /// must be priced strictly below the software-emulated neutral baseline in
    /// that target's [`cost_vector`].
    #[test]
    fn every_native_op_is_priced_below_the_neutral_software_fallback() {
        let neutral = pixelflow_ir::PlatformCostVector::NEUTRAL;
        for (_, name) in isa::PROFILES {
            let target = isa::Target::parse(name).expect("a target");
            let costs = cost_vector(target);
            for op in native_ops(target).iter() {
                assert!(
                    costs.op_cost(op) < neutral.op_cost(op),
                    "{name}: native {op:?} priced {} >= neutral {}",
                    costs.op_cost(op),
                    neutral.op_cost(op),
                );
            }
        }
    }

    /// An absolute-value fusion is priced as what the target emits for it: one
    /// instruction on NEON (`FABD`, `FACGT`, `FACGE`), so strictly cheaper
    /// than its meaning's steps there, and the steps themselves on every
    /// other target, so the e-graph is indifferent where nothing is saved.
    /// Wasm's two profiles are checked beside their tables (`web`).
    #[test]
    fn an_absolute_fusion_is_priced_as_its_instruction_or_as_its_steps() {
        const FUSIONS: [OpKind; 5] = [
            OpKind::AbsDiff,
            OpKind::AbsLt,
            OpKind::AbsLe,
            OpKind::AbsGt,
            OpKind::AbsGe,
        ];
        let prices = |costs: &pixelflow_ir::PlatformCostVector, op| {
            (costs.op_cost(op), costs.with_meaning_price(op).op_cost(op))
        };
        for (_, name) in isa::PROFILES {
            let target = isa::Target::parse(name).expect("a target");
            for op in FUSIONS {
                let (fused, steps) = prices(cost_vector(target), op);
                match target.isa() {
                    Isa::Neon => assert!(fused < steps, "{name}: {op:?} {fused} >= {steps}"),
                    Isa::Avx2 | Isa::Avx512 => {
                        assert_eq!(fused, steps, "{name}: {op:?} has no instruction")
                    }
                }
            }
        }
        let elsewhere = [
            ("metal", crate::metal_cost::cost_vector()),
            ("wgsl", crate::wgsl::cost_vector()),
        ];
        for (name, costs) in elsewhere {
            for op in FUSIONS {
                let (fused, steps) = prices(costs, op);
                assert_eq!(fused, steps, "{name}: {op:?} has no instruction");
            }
        }
    }

    /// [`feature_ops`]' limit: two sources for one op on one tier would emit
    /// one source's instruction for a target that has only the other.
    #[test]
    fn an_op_has_one_source_of_its_instruction_on_a_tier() {
        for tier in Isa::ALL {
            let mut features: Vec<Feature> = Vec::new();
            for (_, name) in isa::PROFILES {
                let target = isa::Target::parse(name).expect("a target");
                let new = target.features().filter(|f| !features.contains(f));
                let new: Vec<_> = new.filter(|_| target.isa() == tier).collect();
                features.extend(new);
            }
            let mut served = native_ops(tier.guaranteed());
            for feature in features {
                for op in feature_ops(feature).iter() {
                    assert!(!served.contains(op), "{feature:?} adds {op:?} to {tier:?}");
                    served = served.with(op);
                }
            }
        }
    }

    /// Lanes in one SIMD batch at the tier this host selected.
    fn lanes() -> usize {
        crate::jit_vector_bytes() / core::mem::size_of::<f32>()
    }

    /// One sample, so the lattice's origin *is* the point the kernel is
    /// evaluated at: what a test about arithmetic rather than about the loop
    /// nest compiles for.
    const POINT: LatticeShape = LatticeShape::new([1, 1]);

    /// One full batch of one row: `x` runs `x0 .. x0 + lanes()`, which is
    /// what a test about per-lane behaviour needs.
    fn batch() -> LatticeShape {
        LatticeShape::new([lanes() as u32, 1])
    }

    /// Run the collapse `code` is over a plane of exactly `shape`'s extent,
    /// and hand the plane back.
    ///
    /// `buffers` binds the arena's buffer slots, `uniforms` its uniform
    /// block, and `(x, y)` is where the lattice's sample `(0, 0)` lies. The
    /// pitch is the width, so a sample reads as `out[row * width + col]`.
    fn collapse_into(
        code: &executable::CompiledKernel,
        buffers: &[*const f32],
        uniforms: &[f32],
        origin: [f32; 2],
        shape: LatticeShape,
    ) -> Vec<f32> {
        let [width, height] = shape.extent().map(|n| n as usize);
        let mut out = alloc::vec![f32::NAN; width * height];
        let mut ctx: Vec<*const f32> = buffers.to_vec();
        ctx.push(uniforms.as_ptr());
        ctx.push(origin.as_ptr());
        // SAFETY: `ctx` binds every buffer the arena declared, then the
        // uniform block and the origin block, each live for the call; `out`
        // is the whole plane the kernel was compiled at.
        unsafe {
            code.call(ctx.as_ptr(), out.as_mut_ptr(), width);
        }
        out
    }

    /// Evaluate a kernel compiled at [`POINT`] at one lattice point.
    fn eval_point(code: &executable::CompiledKernel, x: f32, y: f32) -> f32 {
        collapse_into(code, &[], &[], [x, y], POINT)[0]
    }

    /// Evaluate a kernel compiled at [`batch`]: one row of `lanes()` samples
    /// from `(x, y)`.
    fn eval_batch(
        code: &executable::CompiledKernel,
        buffers: &[*const f32],
        uniforms: &[f32],
        x: f32,
        y: f32,
    ) -> Vec<f32> {
        collapse_into(code, buffers, uniforms, [x, y], batch())
    }

    mod induction;

    /// The route that *does* work: the compile entry expands the reference
    /// before it schedules, so a kernel composed by reference emits exactly
    /// what the spliced composition emits.
    #[test]
    fn a_reference_compiles_through_the_entry_point() {
        let body = pixelflow_ir::Kernel::x().mul(&pixelflow_ir::Kernel::constant(3.0));
        let named = body.by_ref().add(&pixelflow_ir::Kernel::y());
        let direct = body.add(&pixelflow_ir::Kernel::y());
        let named_code = compile_term(named.term(), POINT).expect("a named kernel compiles");
        let direct_code = compile_term(direct.term(), POINT).expect("and so does the spliced one");
        for (x, y) in [(0.0f32, 0.0f32), (1.5, -2.0), (-3.25, 7.5)] {
            let want = eval_point(&direct_code.code, x, y);
            let got = eval_point(&named_code.code, x, y);
            assert_eq!(got, want, "at ({x}, {y})");
        }
    }

    /// `passes::legalize_back` leaves every `Reduce` standing, so a fold reaches
    /// the emitter as a loop; this builds one by hand and compiles it.
    ///
    /// `SUM` over four terms, matched against the closed form
    /// `⊕_{i<4}(X+i) = 4X + 6`; `MIN` over the same range, matched against
    /// whichever term is smallest for a given `X` — two different monoids,
    /// so a bug specific to one algebra's identity or combine opcode has
    /// somewhere to show up.
    #[test]
    fn a_surviving_reduce_compiles_and_runs() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let binder = Binder::from_slot(0).expect("slot 0 exists");

        // sum_{i=0}^{3} (X + i) = 4*X + (0+1+2+3) = 4*X + 6
        let mut sum_arena = ExprArena::new();
        let x = sum_arena.push_var(0);
        let i = sum_arena.push_var(binder.var());
        let body = sum_arena.push_binary(OpKind::Add, x, i);
        let sum_fold = Fold::new(Monoid::SUM, binder);
        let sum_root = sum_arena.push_reduce(sum_fold, Bound::Lit(0), Bound::Lit(4), body);
        let sum_code =
            compile(&sum_arena, sum_root, POINT).expect("a surviving SUM Reduce compiles");

        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&sum_code.code, x, 0.0);
            let want = 4.0 * x + 6.0;
            assert_eq!(got, want, "SUM at x={x}");
        }

        // min_{i=0}^{3} (X - i) = X - 3, always the last term.
        let mut min_arena = ExprArena::new();
        let x = min_arena.push_var(0);
        let i = min_arena.push_var(binder.var());
        let body = min_arena.push_binary(OpKind::Sub, x, i);
        let min_fold = Fold::new(Monoid::MIN, binder);
        let min_root = min_arena.push_reduce(min_fold, Bound::Lit(0), Bound::Lit(4), body);
        let min_code =
            compile(&min_arena, min_root, POINT).expect("a surviving MIN Reduce compiles");

        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&min_code.code, x, 0.0);
            let want = x - 3.0;
            assert_eq!(got, want, "MIN at x={x}");
        }
    }

    /// A fold whose result is *not* the kernel's own root, and whose body
    /// shares an invariant leaf with code outside it.
    ///
    /// Both are the two ways `extract_folds` could get this wrong: reading
    /// the `Reduce` as an ordinary operand (most kernels' folds feed further
    /// arithmetic, unlike the previous test's bare fold) exercises the same
    /// slot override every other spilled value's reader already goes
    /// through; the shared `shared = X * X` node exercises that removing a
    /// fold's body must be *variance*-driven, not *reachability*-driven —
    /// reachability would drop `shared`'s def from the body's own schedule
    /// too and orphan its other reader.
    ///
    /// `reduce = sum_{i=0}^{2}(shared + i) = 3*shared + 3`;
    /// `root = reduce + shared + Y = 4*shared + 3 + Y`.
    #[test]
    fn a_surviving_reduce_shares_a_leaf_and_feeds_further_arithmetic() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let shared = a.push_binary(OpKind::Mul, x, x);
        let binder = Binder::from_slot(0).expect("slot 0 exists");
        let i = a.push_var(binder.var());
        let body = a.push_binary(OpKind::Add, shared, i);
        let fold = Fold::new(Monoid::SUM, binder);
        let reduce = a.push_reduce(fold, Bound::Lit(0), Bound::Lit(3), body);
        let plus_shared = a.push_binary(OpKind::Add, reduce, shared);
        let root = a.push_binary(OpKind::Add, plus_shared, y);

        let code = compile(&a, root, POINT).expect("a fold that feeds further arithmetic compiles");

        for (x, y) in [(0.0f32, 0.0f32), (2.0, 1.0), (-1.5, 3.0), (10.0, -4.0)] {
            let got = eval_point(&code.code, x, y);
            let want = 4.0 * x * x + 3.0 + y;
            assert_eq!(got, want, "at (x={x}, y={y})");
        }
    }

    /// A surviving fold's own per-iteration recompute of a shared invariant
    /// leaf must not clobber the outer scope's copy of that same value.
    ///
    /// Same DAG as `a_surviving_reduce_shares_a_leaf_and_feeds_further_arithmetic`
    /// (`shared` read once inside the fold's body, once again after it),
    /// but pushed to the arena in the *interleaved* order unrolling a fold
    /// produces (const, add, const, add, const, add) rather than all three
    /// constants first. That reordering alone, with no change to the DAG's
    /// shape, must still compute `21`, not `24`: the outer scope's own copy of `shared`
    /// must not share a register with the fold's own per-iteration recompute
    /// of it, whose last iteration's write would clobber it.
    ///
    /// `shared = (X+0)+(X+1)+(X+2) = 3X+3`;
    /// `reduce = sum_{i=0}^{3}(shared + i) = 4*shared + 6`;
    /// `root = shared + reduce = 5*shared + 6`.
    #[test]
    fn a_surviving_reduces_own_recompute_of_a_shared_leaf_does_not_clobber_the_outer_copy() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let c0 = a.push_const(0.0);
        let t0 = a.push_binary(OpKind::Add, x, c0);
        let c1 = a.push_const(1.0);
        let t1 = a.push_binary(OpKind::Add, x, c1);
        let c2 = a.push_const(2.0);
        let t2 = a.push_binary(OpKind::Add, x, c2);
        let s01 = a.push_binary(OpKind::Add, t0, t1);
        let shared = a.push_binary(OpKind::Add, s01, t2);
        let binder = Binder::from_slot(0).expect("slot 0 exists");
        let i = a.push_var(binder.var());
        let body = a.push_binary(OpKind::Add, shared, i);
        let fold = Fold::new(Monoid::SUM, binder);
        let reduce = a.push_reduce(fold, Bound::Lit(0), Bound::Lit(4), body);
        let root = a.push_binary(OpKind::Add, shared, reduce);

        let code = compile(&a, root, POINT).expect("interleaved shared-leaf order compiles");

        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&code.code, x, 0.0);
            let shared_val = 3.0 * x + 3.0;
            let want = shared_val + (4.0 * shared_val + 6.0);
            assert_eq!(got, want, "at x={x}");
        }
    }

    /// A fold's spill slots do not alias its parent's.
    ///
    /// Scopes that run one after another may share slots: an earlier scope's
    /// own slots are dead by the time a later one opens. A fold is the scope
    /// that is not like that: its loop runs in the middle of its parent's
    /// schedule, and the parent's spilled values are live across it. Sharing
    /// a base would let the fold's body write its own temporaries over them.
    ///
    /// It took real pressure on both sides to see: for a glyph, a 2,472-def
    /// fold body over a 2,130-def parent, which is every slot the parent had,
    /// and the whole atlas came out blank. So this builds that shape rather
    /// than a minimal fold — `K` values live across the loop and `K` more
    /// inside it, all defined before anything consumes them, which is what
    /// forces both scopes past the register file and into slots.
    ///
    /// `p_k = X + k`; `B(i) = Σ_j (i + j)·p_j`; `reduce = Σ_{i<R} B(i)`;
    /// `root = Σ_k (p_k + reduce)`.
    #[test]
    fn a_folds_spill_slots_do_not_alias_its_parents() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        const K: usize = 20;
        const R: u64 = 3;

        // A balanced sum, pushed level by level: every leaf is defined before
        // the first combine, so they are all live at once.
        fn tree_sum(a: &mut ExprArena, mut ids: alloc::vec::Vec<ExprId>) -> ExprId {
            while ids.len() > 1 {
                let mut next = alloc::vec::Vec::new();
                for pair in ids.chunks(2) {
                    next.push(match pair {
                        [l, r] => a.push_binary(OpKind::Add, *l, *r),
                        [only] => *only,
                        _ => unreachable!("chunks(2) yields 1 or 2"),
                    });
                }
                ids = next;
            }
            ids[0]
        }

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        // Live across the loop: defined here, consumed only past the `Reduce`.
        let p: alloc::vec::Vec<ExprId> = (0..K)
            .map(|k| {
                let c = a.push_const(k as f32);
                a.push_binary(OpKind::Add, x, c)
            })
            .collect();

        let binder = Binder::from_slot(0).expect("slot 0 exists");
        let i = a.push_var(binder.var());
        // Live inside the loop, and sharing every `p_j` with the parent.
        let q: alloc::vec::Vec<ExprId> = (0..K)
            .map(|j| {
                let c = a.push_const(j as f32);
                let ij = a.push_binary(OpKind::Add, i, c);
                a.push_binary(OpKind::Mul, ij, p[j])
            })
            .collect();
        let body = tree_sum(&mut a, q);
        let reduce = a.push_reduce(
            Fold::new(Monoid::SUM, binder),
            Bound::Lit(0),
            Bound::Lit(R),
            body,
        );

        let joined: alloc::vec::Vec<ExprId> = p
            .iter()
            .map(|&pk| a.push_binary(OpKind::Add, pk, reduce))
            .collect();
        let root = tree_sum(&mut a, joined);

        let code = compile(&a, root, POINT).expect("a fold under register pressure compiles");

        for xv in [0.0f32, 1.0, -2.5, 7.0] {
            let got = eval_point(&code.code, xv, 0.0);
            let pv = |k: usize| xv + k as f32;
            let reduce_v: f32 = (0..R)
                .map(|iv| (0..K).map(|j| (iv as f32 + j as f32) * pv(j)).sum::<f32>())
                .sum();
            let want: f32 = (0..K).map(|k| pv(k) + reduce_v).sum();
            // Summation order differs from the emitted tree's, so this is a
            // tolerance on rounding — the bug it guards was off by the whole
            // value, not the last bits.
            let tol = want.abs() * 1e-4 + 1e-3;
            assert!(
                (got - want).abs() <= tol,
                "at x={xv}: got {got}, want {want}"
            );
        }
    }

    /// A fold inside a fold's body is a loop inside a loop.
    ///
    /// `extract_folds` carves the inner fold out of the outer fold's closure,
    /// the same way it carves the outer one out of the body. The inner body reads
    /// *both* binders — a contraction — which is what exercises the outer
    /// binder staying in its register across the inner loop, and the inner
    /// scope being handed the outer binder's park.
    ///
    /// `inner(j) = Σ_{i<3} (X + i·j) = 3X + 3j`;
    /// `root = Σ_{j<2} inner(j) = 6X + 3`.
    #[test]
    fn a_reduce_inside_a_reduce_compiles_and_runs() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let inner_binder = Binder::from_slot(0).expect("slot 0 exists");
        let outer_binder = Binder::from_slot(1).expect("slot 1 exists");
        let i = a.push_var(inner_binder.var());
        let j = a.push_var(outer_binder.var());
        let ij = a.push_binary(OpKind::Mul, i, j);
        let inner_body = a.push_binary(OpKind::Add, x, ij);
        let inner = a.push_reduce(
            Fold::new(Monoid::SUM, inner_binder),
            Bound::Lit(0),
            Bound::Lit(3),
            inner_body,
        );
        let root = a.push_reduce(
            Fold::new(Monoid::SUM, outer_binder),
            Bound::Lit(0),
            Bound::Lit(2),
            inner,
        );

        let code = compile(&a, root, POINT).expect("a fold inside a fold compiles");
        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&code.code, x, 0.0);
            let want = 6.0 * x + 3.0;
            assert_eq!(got, want, "at x={x}");
        }
    }

    /// Three deep, every level's binder read at the bottom, and the inner
    /// fold's result feeding further arithmetic in its parent's body rather
    /// than being the parent's whole body.
    ///
    /// `Σ_{k<2} (k + Σ_{j<2} (j + Σ_{i<2} (X + i + j + k)))`: the innermost
    /// sums to `2X + 1 + 2j + 2k`, the middle to `Σ_j (2X + 1 + 2k + 3j)` =
    /// `4X + 5 + 4k`, the outer to `Σ_k (4X + 5 + 5k)` = `8X + 15`.
    #[test]
    fn a_reduce_three_deep_compiles_and_runs() {
        let (a, root) = three_deep_contraction();
        let code = compile(&a, root, POINT).expect("a fold three deep compiles");
        assert_three_deep(&code);
    }

    /// The three-deep contraction of the test above, as an arena.
    fn three_deep_contraction() -> (ExprArena, ExprId) {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let bi = Binder::from_slot(0).expect("slot 0 exists");
        let bj = Binder::from_slot(1).expect("slot 1 exists");
        let bk = Binder::from_slot(2).expect("slot 2 exists");
        let i = a.push_var(bi.var());
        let j = a.push_var(bj.var());
        let k = a.push_var(bk.var());
        let xi = a.push_binary(OpKind::Add, x, i);
        let xij = a.push_binary(OpKind::Add, xi, j);
        let xijk = a.push_binary(OpKind::Add, xij, k);
        let inner = a.push_reduce(
            Fold::new(Monoid::SUM, bi),
            Bound::Lit(0),
            Bound::Lit(2),
            xijk,
        );
        let j_inner = a.push_binary(OpKind::Add, j, inner);
        let middle = a.push_reduce(
            Fold::new(Monoid::SUM, bj),
            Bound::Lit(0),
            Bound::Lit(2),
            j_inner,
        );
        let k_middle = a.push_binary(OpKind::Add, k, middle);
        let root = a.push_reduce(
            Fold::new(Monoid::SUM, bk),
            Bound::Lit(0),
            Bound::Lit(2),
            k_middle,
        );
        (a, root)
    }

    /// `8X + 15`, at four points.
    fn assert_three_deep(code: &CompileResult) {
        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&code.code, x, 0.0);
            let want = 8.0 * x + 15.0;
            assert_eq!(got, want, "at x={x}");
        }
    }

    /// Two sibling folds binding the same slot read one `Var` node, and
    /// each reads its own counter through it.
    ///
    /// A glyph's distance and winding folds are this shape, and the e-graph
    /// hash-conses their binder leaf into one node. A binder slot keyed by
    /// that node would be one slot for two loops: the fold allocated last
    /// would own it, and the other would step its own counter but test and
    /// read the sibling's.
    ///
    /// `Σ_{i<3} (X + i) + Σ_{i<2} 2i = (3X + 3) + 2 = 3X + 5`.
    #[test]
    fn sibling_folds_sharing_a_binder_node_read_their_own_counters() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let bi = Binder::from_slot(0).expect("slot 0 exists");
        let i = a.push_var(bi.var());
        let xi = a.push_binary(OpKind::Add, x, i);
        let left = a.push_reduce(Fold::new(Monoid::SUM, bi), Bound::Lit(0), Bound::Lit(3), xi);
        let two = a.push_const(2.0);
        let two_i = a.push_binary(OpKind::Mul, two, i);
        let right = a.push_reduce(
            Fold::new(Monoid::SUM, bi),
            Bound::Lit(0),
            Bound::Lit(2),
            two_i,
        );
        let root = a.push_binary(OpKind::Add, left, right);

        let code = compile(&a, root, POINT).expect("sibling folds compile");
        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&code.code, x, 0.0);
            let want = 3.0 * x + 5.0;
            assert_eq!(got, want, "at x={x}");
        }
    }

    /// A fold invariant across the lattice is the **body's** own fold — it
    /// opens once per call, outside the lattice's row, column and lane folds
    /// — and its result reaches the scopes inside from wherever its loop left
    /// it.
    ///
    /// A carried fold result reaches the scopes inside as the value the loop
    /// bound, never in a register nothing had loaded.
    /// `X + Σ_{i<3} 2i = X + 6`.
    #[test]
    fn a_lattice_invariant_fold_is_the_bodys_own() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let bi = Binder::from_slot(0).expect("slot 0 exists");
        let i = a.push_var(bi.var());
        let two = a.push_const(2.0);
        let two_i = a.push_binary(OpKind::Mul, two, i);
        let sum = a.push_reduce(
            Fold::new(Monoid::SUM, bi),
            Bound::Lit(0),
            Bound::Lit(3),
            two_i,
        );
        let root = a.push_binary(OpKind::Add, x, sum);

        let code = compile(&a, root, POINT).expect("a hoisted fold compiles");
        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&code.code, x, 0.0);
            assert_eq!(got, x + 6.0, "at x={x}");
        }
    }

    /// The values a fold's body reads and its enclosing scopes computed are
    /// its roots; a fold over a few of them and over more than any vector file
    /// holds computes the same sum.
    ///
    /// `Σ_{i<5} Σ_k (x·c_k + y)·i`, with `k` over the roots.
    #[test]
    fn a_fold_over_many_roots_computes_its_value() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
        /// The fold's trips, which no lattice loop shares at a point.
        const TRIPS: u64 = 5;
        /// Roots within every tier's vector file, and roots past the widest
        /// one, which AVX-512 and NEON share.
        const FEW: usize = 2;
        const WIDEST_FILE: usize = 32;
        const MANY: usize = WIDEST_FILE + 16;

        let check = |roots: usize| {
            let mut a = ExprArena::new();
            let (x, y) = (a.push_var(0), a.push_var(1));
            let b = Binder::from_slot(0).expect("slot 0 exists");
            let i = a.push_var(b.var());
            let terms: Vec<ExprId> = (0..roots)
                .map(|k| {
                    let c = a.push_const(1.0 + 0.5 * k as f32);
                    let xc = a.push_binary(OpKind::Mul, x, c);
                    let root = a.push_binary(OpKind::Add, xc, y);
                    a.push_binary(OpKind::Mul, root, i)
                })
                .collect();
            let body = terms[1..]
                .iter()
                .fold(terms[0], |acc, &t| a.push_binary(OpKind::Add, acc, t));
            let sum = a.push_reduce(
                Fold::new(Monoid::SUM, b),
                Bound::Lit(0),
                Bound::Lit(TRIPS),
                body,
            );
            let code = compile(&a, sum, POINT).expect("a fold over roots compiles");

            let (px, py) = (0.5f32, 1.5f32);
            let want: f32 = (0..TRIPS)
                .map(|i| {
                    (0..roots)
                        .map(|k| (px * (1.0 + 0.5 * k as f32) + py) * i as f32)
                        .sum::<f32>()
                })
                .sum();
            let got = eval_point(&code.code, px, py);
            assert!(
                (got - want).abs() <= want.abs() * 1e-5,
                "{roots} roots: {got} against {want}"
            );
        };

        check(FEW);
        check(MANY);
    }

    /// A fold inside a fold's body that does not depend on the outer binder
    /// is the outer scope's fold, run once, and read inside from its slot —
    /// not a loop per iteration. Both readings of it here: the outer body
    /// reads it under its own binder, and the root reads it again outside.
    ///
    /// `inner = Σ_{i<3} (X + i) = 3X + 3`; `outer = Σ_{j<2} (inner + j) =
    /// 2·inner + 1`; `root = outer + inner = 3·inner + 1 = 9X + 10`.
    #[test]
    fn an_invariant_reduce_inside_a_reduce_is_hoisted_and_shared() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let bi = Binder::from_slot(0).expect("slot 0 exists");
        let bj = Binder::from_slot(1).expect("slot 1 exists");
        let i = a.push_var(bi.var());
        let xi = a.push_binary(OpKind::Add, x, i);
        let inner = a.push_reduce(Fold::new(Monoid::SUM, bi), Bound::Lit(0), Bound::Lit(3), xi);
        let j = a.push_var(bj.var());
        let inner_j = a.push_binary(OpKind::Add, inner, j);
        let outer = a.push_reduce(
            Fold::new(Monoid::SUM, bj),
            Bound::Lit(0),
            Bound::Lit(2),
            inner_j,
        );
        let root = a.push_binary(OpKind::Add, outer, inner);

        let code = compile(&a, root, POINT).expect("a hoisted fold compiles");
        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&code.code, x, 0.0);
            let want = 9.0 * x + 10.0;
            assert_eq!(got, want, "at x={x}");
        }
    }

    /// The same hoist when the invariant fold *is* the outer body: the
    /// outer's schedule is empty, and its result is the value the enclosing
    /// scope's loop bound. `Σ_{j<2} Σ_{i<3} (X + i) = 2·(3X + 3) = 6X + 6`.
    #[test]
    fn an_invariant_reduce_as_a_folds_whole_body_is_hoisted() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let bi = Binder::from_slot(0).expect("slot 0 exists");
        let bj = Binder::from_slot(1).expect("slot 1 exists");
        let i = a.push_var(bi.var());
        let xi = a.push_binary(OpKind::Add, x, i);
        let inner = a.push_reduce(Fold::new(Monoid::SUM, bi), Bound::Lit(0), Bound::Lit(3), xi);
        let root = a.push_reduce(
            Fold::new(Monoid::SUM, bj),
            Bound::Lit(0),
            Bound::Lit(2),
            inner,
        );

        let code = compile(&a, root, POINT).expect("a fold whose body is a hoisted fold compiles");
        for x in [0.0f32, 2.0, -1.5, 10.0] {
            let got = eval_point(&code.code, x, 0.0);
            let want = 6.0 * x + 6.0;
            assert_eq!(got, want, "at x={x}");
        }
    }

    /// `a_folds_spill_slots_do_not_alias_its_parents`, one level deeper: the
    /// outer fold's body holds `K` values live across the inner loop, and the
    /// inner loop holds `K` more, so both scopes go to slots and the inner
    /// fold's frame is based at the outer fold's top rather than at its
    /// parent's. The outer binder is read on both sides of the inner loop.
    ///
    /// `p_k = X + j + k` (in the outer body); `inner(j) = Σ_{i<R} Σ_k (i +
    /// p_k)`; `outer body = Σ_k (p_k + inner(j))`; `root = Σ_{j<J} outer`.
    #[test]
    fn a_nested_folds_spill_slots_do_not_alias_its_parents() {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        const K: usize = 20;
        const R: u64 = 3;
        const J: u64 = 2;

        fn tree_sum(a: &mut ExprArena, mut ids: alloc::vec::Vec<ExprId>) -> ExprId {
            while ids.len() > 1 {
                let mut next = alloc::vec::Vec::new();
                for pair in ids.chunks(2) {
                    next.push(match pair {
                        [l, r] => a.push_binary(OpKind::Add, *l, *r),
                        [only] => *only,
                        _ => unreachable!("chunks(2) yields 1 or 2"),
                    });
                }
                ids = next;
            }
            ids[0]
        }

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let bi = Binder::from_slot(0).expect("slot 0 exists");
        let bj = Binder::from_slot(1).expect("slot 1 exists");
        let i = a.push_var(bi.var());
        let j = a.push_var(bj.var());
        let xj = a.push_binary(OpKind::Add, x, j);
        // Live across the inner loop: defined in the outer body, consumed
        // only past the inner `Reduce`.
        let p: alloc::vec::Vec<ExprId> = (0..K)
            .map(|k| {
                let c = a.push_const(k as f32);
                a.push_binary(OpKind::Add, xj, c)
            })
            .collect();
        let q: alloc::vec::Vec<ExprId> = (0..K)
            .map(|k| a.push_binary(OpKind::Add, i, p[k]))
            .collect();
        let inner_body = tree_sum(&mut a, q);
        let inner = a.push_reduce(
            Fold::new(Monoid::SUM, bi),
            Bound::Lit(0),
            Bound::Lit(R),
            inner_body,
        );
        let joined: alloc::vec::Vec<ExprId> = p
            .iter()
            .map(|&pk| a.push_binary(OpKind::Add, pk, inner))
            .collect();
        let outer_body = tree_sum(&mut a, joined);
        let root = a.push_reduce(
            Fold::new(Monoid::SUM, bj),
            Bound::Lit(0),
            Bound::Lit(J),
            outer_body,
        );

        let code = compile(&a, root, POINT).expect("nested folds under register pressure compile");

        for xv in [0.0f32, 1.0, -2.5, 7.0] {
            let got = eval_point(&code.code, xv, 0.0);
            let want: f32 = (0..J)
                .map(|jv| {
                    let pv = |k: usize| xv + jv as f32 + k as f32;
                    let inner_v: f32 = (0..R)
                        .map(|iv| (0..K).map(|k| iv as f32 + pv(k)).sum::<f32>())
                        .sum();
                    (0..K).map(|k| pv(k) + inner_v).sum::<f32>()
                })
                .sum();
            let tol = want.abs() * 1e-4 + 1e-3;
            assert!(
                (got - want).abs() <= tol,
                "at x={xv}: got {got}, want {want}"
            );
        }
    }

    // =========================================================================
    // Cross-host emission: every backend, from whatever host runs the tests
    // =========================================================================

    /// Every backend emits from every host.
    ///
    /// This is the property the ISA files buy. Emission is a pure function of
    /// `(schedule, RegisterFile)` into a `Vec<u8>`, so an x86 box computes NEON
    /// instruction words and an arm box computes AVX-512 ones. Only running
    /// them needs the matching CPU.
    ///
    /// Before the backends stopped being `#[cfg]`-gated into existence, three
    /// of these four could not even be *named* here.
    ///
    /// The arena reads a uniform, so each backend's `Uniform` selection — not
    /// only the encoder behind it — is what emits here.
    #[test]
    fn every_backend_emits_from_this_host() {
        use pixelflow_ir::arena::{UniformDecl, UniformIdentity};
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let u = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(1.0),
        });
        let u = a.push_uniform(u);
        let scaled = a.push_binary(OpKind::Mul, y, u);
        let root = a.push_binary(OpKind::Add, a.clone().push_var(0).max(x).min(x), scaled);

        compile_for::<aarch64::Neon>(a.term(root), POINT).expect("NEON emit");
        compile_for::<avx2::Avx2>(a.term(root), POINT).expect("AVX2 emit");
        compile_for::<avx512::Avx512>(a.term(root), POINT).expect("AVX-512 emit");
    }

    /// Each word op is its one NEON instruction. The expected words are
    /// `llvm-mc --triple=aarch64 --show-encoding`'s for `v0, v1, v2`, with
    /// their register fields cleared: which registers the allocator picks is
    /// not this test's. NEON runs on no x86 host, so the encoding is what can
    /// be checked from one.
    #[test]
    fn a_word_op_is_its_neon_instruction() {
        /// `Rd`, `Rn` and `Rm`: bits 0..5, 5..10 and 16..21.
        const THREE_REGISTERS: u32 = 0x001F_03FF;
        /// `Rd` and `Rn`, beside an immediate where `Rm` would be.
        const TWO_REGISTERS: u32 = 0x0000_03FF;
        const COUNT: f32 = 6.0;

        let emits = |op: OpKind, encoding: u32, registers: u32| {
            let mut a = ExprArena::new();
            let [x, y] = [0, 1].map(|axis| a.push_var(axis));
            let [x, y] = [x, y].map(|real| a.push_unary(OpKind::Bits, real));
            let rhs = if op == OpKind::Sar {
                a.push_const(COUNT)
            } else {
                y
            };
            let root = a.push_binary(op, x, rhs);
            let compiled = compile_for::<aarch64::Neon>(a.term(root), POINT).expect("NEON emit");
            let (words, rest) = compiled.code.as_bytes().as_chunks::<4>();
            assert!(rest.is_empty(), "an instruction is four bytes");
            assert!(
                words
                    .iter()
                    .any(|word| u32::from_le_bytes(*word) & !registers == encoding & !registers),
                "{op:?} emitted no {encoding:#010x}"
            );
        };
        for (op, encoding) in [
            (OpKind::BitXor, 0x6e22_1c20),
            (OpKind::ISub, 0x6ea2_8420),
            (OpKind::IMul, 0x4ea2_9c20),
            (OpKind::IMin, 0x4ea2_6c20),
            (OpKind::IMax, 0x4ea2_6420),
            (OpKind::UAddSat, 0x6ea2_0c20),
            (OpKind::UMin, 0x6ea2_6c20),
        ] {
            emits(op, encoding, THREE_REGISTERS);
        }
        emits(OpKind::Sar, 0x4f3a_0420, TWO_REGISTERS);
    }

    /// NEON combines a saturating sum's accumulator with `uqadd` itself, and
    /// x86, which has none, with the word expansion: the fold compiles there.
    #[test]
    fn a_saturating_sum_loops_on_every_backend() {
        use pixelflow_ir::{Cost, Kernel};
        const THREE_REGISTERS: u32 = 0x001F_03FF;
        let sum = Cost::sum_over(0..1000, |i| Kernel::x().add(i).trunc_to_int().cost());
        let kernel = sum.bits().into_kernel();
        let compiled = compile_for::<aarch64::Neon>(kernel.term(), POINT).expect("NEON emit");
        let (words, _) = compiled.code.as_bytes().as_chunks::<4>();
        assert!(
            words
                .iter()
                .any(|word| u32::from_le_bytes(*word) & !THREE_REGISTERS == 0x6ea0_0c00)
        );
        compile_for::<avx2::Avx2>(kernel.term(), POINT).expect("AVX2 emit");
        compile_for::<avx512::Avx512>(kernel.term(), POINT).expect("AVX-512 emit");
    }

    /// A lookup and a bit count on NEON: `tbl` against one loaded row, and
    /// `cnt` with two pairwise sums. The words are llvm-mc's for
    /// `tbl v0.16b, {v1.16b}, v2.16b`, `cnt v0.16b, v1.16b`,
    /// `uaddlp v0.8h, v1.16b` and `uaddlp v0.4s, v1.8h`, the registers
    /// clear, since the allocator picks them.
    #[test]
    fn a_table_op_is_its_neon_instructions() {
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        use pixelflow_ir::{Bits, Kernel};
        const TWO_REGISTERS: u32 = 0x0000_03FF;
        const THREE_REGISTERS: u32 = 0x001F_03FF;

        let holds = |kernel: Kernel, encoding: u32, registers: u32| {
            let compiled = compile_for::<aarch64::Neon>(kernel.term(), POINT).expect("NEON emit");
            let (words, _) = compiled.code.as_bytes().as_chunks::<4>();
            assert!(
                words
                    .iter()
                    .any(|word| u32::from_le_bytes(*word) & !registers == encoding & !registers),
                "no {encoding:#010x}"
            );
        };
        let table = BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        };
        let x = Kernel::x().bits();
        let lookup = Bits::lookup(table, &Kernel::constant(1.0), &x).into_kernel();
        holds(lookup, 0x4e02_0020, THREE_REGISTERS);
        for encoding in [0x4e20_5820, 0x6e20_2820, 0x6e60_2820] {
            holds(x.popcount().bits().into_kernel(), encoding, TWO_REGISTERS);
        }
    }

    /// A lookup on each x86 tier is its row broadcast and one `vpshufb`, not
    /// the word expansion, whose sixteen entries are each spread by a
    /// `vpmulld`. The opcodes are matched with their registers clear: a VEX or
    /// EVEX prefix, the `0F38` map with `66`, the vector length, the opcode.
    #[test]
    fn a_lookup_is_its_x86_instructions() {
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        use pixelflow_ir::{Bits, Kernel};
        const VPSHUFB: u8 = 0x00;
        const BROADCAST_ROW: u8 = 0x5A;
        const VPMULLD: u8 = 0x40;

        /// `[c4, R X B 00010, W vvvv 1 01, opcode]`.
        fn vex(code: &[u8], opcode: u8) -> usize {
            let hit = |w: &&[u8]| {
                w[0] == 0xC4 && w[1] & 0x1F == 0x02 && w[2] & 0x07 == 0x05 && w[3] == opcode
            };
            code.windows(4).filter(hit).count()
        }
        /// `[62, R X B R' 0 010, W vvvv 1 01, z 10 b V' aaa, opcode]`.
        fn evex(code: &[u8], opcode: u8) -> usize {
            let hit = |w: &&[u8]| {
                w[0] == 0x62
                    && w[1] & 0x0F == 0x02
                    && w[2] & 0x07 == 0x05
                    && w[3] & 0x60 == 0x40
                    && w[4] == opcode
            };
            code.windows(5).filter(hit).count()
        }

        let table = BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        };
        let x = Kernel::x().bits();
        let lookup = Bits::lookup(table, &Kernel::constant(1.0), &x).into_kernel();
        let avx2 = compile_for::<avx2::Avx2>(lookup.term(), POINT).expect("AVX2 emit");
        let avx512 = compile_for::<avx512::Avx512>(lookup.term(), POINT).expect("AVX-512 emit");
        for (tier, code, count) in [
            ("AVX2", avx2.code.as_bytes(), vex as fn(&[u8], u8) -> usize),
            ("AVX-512", avx512.code.as_bytes(), evex),
        ] {
            assert_eq!(count(code, VPSHUFB), 1, "{tier}: one shuffle");
            assert_eq!(count(code, BROADCAST_ROW), 1, "{tier}: one row");
            assert_eq!(count(code, VPMULLD), 0, "{tier}: the word expansion");
        }
    }

    /// A fold whose bound is a value, on every backend from this host: the
    /// guard's arms around a loop whose counter starts at one lane and ends at
    /// another. Three shapes that reach what a literal fold never does: a
    /// seed that reads another loop's counter (`i + 0`, added where the fold
    /// is entered), a bound read by nothing in the body that must live across
    /// a wall of values, and a ragged row whose main and remainder column
    /// folds both open the loop.
    ///
    /// NEON cannot run here; selection, allocation and assembly can.
    #[test]
    fn every_backend_emits_a_fold_whose_bound_is_a_value() {
        use pixelflow_ir::fold::Monoid;
        use pixelflow_ir::{Kernel, Uniform};

        // More values live at once than any tier's vector file holds.
        const WALL: u32 = 48;

        let zero = Kernel::constant(0.0);
        let count = || Uniform::new(7.0).kernel();
        // `Σ_{i<8} Σ_{j∈[i,8)} (X + j)`, built on the arena: the builder
        // refuses an enclosing index as a bound (a user fold is rectangular),
        // and the IR still denotes one.
        let from_the_outer_index = {
            use pixelflow_ir::fold::{Binder, Bound, Fold};
            let (inner, outer) = (
                Binder::from_slot(0).expect("slot 0 exists"),
                Binder::from_slot(1).expect("slot 1 exists"),
            );
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let (i, j) = (a.push_var(outer.var()), a.push_var(inner.var()));
            let body = a.push_binary(OpKind::Add, x, j);
            let inner_fold = a.push_reduce(
                Fold::new(Monoid::SUM, inner),
                Bound::Value(i),
                Bound::Lit(8),
                body,
            );
            let root = a.push_reduce(
                Fold::new(Monoid::SUM, outer),
                Bound::Lit(0),
                Bound::Lit(8),
                inner_fold,
            );
            Kernel::from_parts(a, root)
        };
        let a_wall = Kernel::over_values(Monoid::SUM, &zero, &count(), |k| {
            let terms: Vec<Kernel> = (1..=WALL)
                .map(|m| Kernel::x().add(k).mul(&Kernel::constant(m as f32)))
                .collect();
            let up = terms[1..]
                .iter()
                .fold(terms[0].clone(), |acc, t| acc.add(t));
            let down = terms
                .iter()
                .rev()
                .skip(1)
                .fold(terms[WALL as usize - 1].clone(), |acc, t| acc.add(t));
            up.add(&down)
        });
        let ragged = Kernel::over_values(Monoid::SUM, &zero, &count(), |k| Kernel::x().add(k));

        for (kernel, shape) in [
            (from_the_outer_index, POINT),
            (a_wall, LatticeShape::new([8, 2])),
            (ragged, LatticeShape::new([37, 3])),
        ] {
            compile_for::<aarch64::Neon>(kernel.term(), shape).expect("NEON emit");
            compile_for::<avx2::Avx2>(kernel.term(), shape).expect("AVX2 emit");
            compile_for::<avx512::Avx512>(kernel.term(), shape).expect("AVX-512 emit");
        }
    }

    // =========================================================================
    // Arena compilation tests
    // =========================================================================

    #[test]
    fn arena_compile_simple() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let sum = arena.push_binary(OpKind::Add, x, y);

        let result = compile(&arena, sum, POINT).expect("arena DAG compile failed");
        assert_eq!(eval_point(&result.code, 3.0, 4.0), 7.0);
    }

    #[test]
    fn arena_compile_with_constant() {
        let mut arena = ExprArena::new();
        let x = arena.push_var(0);
        let two = arena.push_const(2.0);
        let y = arena.push_var(1);
        let prod = arena.push_binary(OpKind::Mul, x, two);
        let sum = arena.push_binary(OpKind::Add, prod, y);

        let result = compile(&arena, sum, POINT).expect("arena DAG compile failed");

        // 3*2 + 4 = 10
        assert_eq!(eval_point(&result.code, 3.0, 4.0), 10.0);
    }

    // =========================================================================
    // The shared driver's If short-circuit guard, on every backend that
    // has a JIT.
    //
    // These run wherever a backend exists, against the same expected
    // values, so no backend's guard can drift from another's.
    // =========================================================================
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    mod if_guard_driver {
        use super::*;

        /// `(X > 0) ? B³ : 3B` over a shared `B = X·Y`: each arm owns work of
        /// its own and the shared `B` belongs to neither, so both arms own work
        /// and each is a block.
        fn guarded_if(a: &mut ExprArena) -> ExprId {
            let x = a.push_var(0);
            let y = a.push_var(1);
            let zero = a.push_const(0.0);
            let base = a.push_binary(OpKind::Mul, x, y);
            let cond = a.push_binary(OpKind::Gt, x, zero);
            let bb = a.push_binary(OpKind::Mul, base, base);
            let bbb = a.push_binary(OpKind::Mul, bb, base);
            let b2 = a.push_binary(OpKind::Add, base, base);
            let b3 = a.push_binary(OpKind::Add, b2, base);
            let sel = a.push_ternary(OpKind::If, cond, bbb, b3);
            // Live ACROSS the `If` and read after it. Without something in
            // this role the `If` is the root, nothing downstream reads a
            // register, and a guard that clobbered a live one would still
            // produce the right answer — the test would be blind to exactly
            // the mistake it exists to catch.
            let carried = a.push_binary(OpKind::Sub, x, y);
            a.push_binary(OpKind::Add, sel, carried)
        }

        /// One gather feeds two nested subexpressions behind distinct
        /// masks. At a point between the regions neither consumer is live.
        #[test]
        fn a_shared_table_read_survives_nested_true_and_false_paths() {
            use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
            let mut a = ExprArena::new();
            let table = core::array::from_fn::<_, 128, _>(|i| 2.0 * i as f32 - 31.0);
            let slot = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: table.len() as u32,
                height: 1,
            });
            let base = a.push_buffer(slot);
            let x = a.push_var(0);
            let y = a.push_var(1);
            let offset = a.push_const(32.0);
            let index = a.push_binary(OpKind::Add, x, offset);
            let shared = a.push_binary(OpKind::RawGather, base, index);
            let zero = a.push_const(0.0);
            let two = a.push_const(2.0);
            let seven = a.push_const(7.0);
            let left = a.push_binary(OpKind::Lt, x, zero);
            let before_right = a.push_binary(OpKind::Lt, x, two);
            let upper = a.push_binary(OpKind::Gt, y, zero);
            let lower = a.push_binary(OpKind::Lt, y, zero);
            let x1 = a.push_binary(OpKind::Add, shared, seven);
            let x2 = a.push_binary(OpKind::Mul, shared, two);
            let x1 = a.push_ternary(OpKind::If, upper, x1, two);
            let x2 = a.push_ternary(OpKind::If, lower, x2, seven);
            let u = a.push_ternary(OpKind::If, left, x1, zero);
            let v = a.push_ternary(OpKind::If, before_right, zero, x2);
            let root = a.push_binary(OpKind::Add, u, v);
            for shape in [POINT, batch()] {
                let compiled = compile(&a, root, shape).expect("nested table readers");
                for x0 in [-24.0, -2.0, 0.0, 1.0, 8.0] {
                    for y in [-1.0, 0.0, 1.0] {
                        let out =
                            collapse_into(&compiled.code, &[table.as_ptr()], &[], [x0, y], shape);
                        for (lane, actual) in out.iter().enumerate() {
                            let x = x0 + lane as f32;
                            let value = table[(32.0 + x) as usize];
                            let expected = match (x < 0.0, x >= 2.0) {
                                (true, _) if y > 0.0 => value + 7.0,
                                (true, _) => 2.0,
                                (_, true) if y < 0.0 => value * 2.0,
                                (_, true) => 7.0,
                                _ => 0.0,
                            };
                            assert_eq!(actual.to_bits(), expected.to_bits(), "x={x} y={y}");
                        }
                    }
                }
            }
        }

        /// How many terms the filler below has.
        const FILLER: usize = 40;

        /// Coprime with [`FILLER`], so the pairing has no short cycle.
        fn pair(i: usize) -> usize {
            (i * 7 + 3) % FILLER
        }

        /// Filler that is live all at once whatever the evaluation order.
        ///
        /// [`FILLER`] terms off `seed`, multiplied in pairs by a permutation,
        /// so each is read twice with the others in between: no order keeps
        /// them all in registers, which is what makes the tests below about a
        /// *spilled* value rather than about an arithmetic identity. Defining
        /// them all before consuming any is not enough on its own —
        /// `program::lattice::collapse` rebuilds the arena from the root, and
        /// the order it hands the scheduler is its own.
        fn filler(a: &mut ExprArena, seed: ExprId) -> ExprId {
            let terms: alloc::vec::Vec<ExprId> = (0..FILLER)
                .map(|i| {
                    let c = a.push_const(i as f32 + 1.0);
                    a.push_binary(OpKind::Add, seed, c)
                })
                .collect();
            let mut sum = a.push_const(0.0);
            for i in 0..FILLER {
                let product = a.push_binary(OpKind::Mul, terms[i], terms[pair(i)]);
                sum = a.push_binary(OpKind::Add, sum, product);
            }
            sum
        }

        /// [`filler`], in scalar `f32`.
        fn filler_value(seed: f32) -> f32 {
            let term = |i: usize| seed + i as f32 + 1.0;
            (0..FILLER).map(|i| term(i) * term(pair(i))).sum()
        }

        /// An `If` whose true arm contains an `If`, with entries belonging
        /// to the root sitting inside both arms. Each level's arm owns the
        /// values only it reads, so each is a block of its own, and the root's
        /// entries belong to the region around both.
        ///
        /// Nesting is the case that can go wrong: an inner `If`'s arms lie
        /// inside an outer arm, so a batch that skips the outer arm must skip
        /// them too. The lane-by-lane values below are what would show it.
        ///
        /// The two "intruders" are read by the root, so they are shared with
        /// the world outside the arms and can never be skipped; they split the
        /// arms in schedule order.
        fn nested_guarded_ifs(a: &mut ExprArena) -> (ExprId, ExprId, ExprId) {
            let x = a.push_var(0);
            let y = a.push_var(1);
            let zero = a.push_const(0.0);
            let base = a.push_binary(OpKind::Mul, x, y);
            let outer_cond = a.push_binary(OpKind::Gt, x, zero);
            let inner_cond = a.push_binary(OpKind::Gt, y, zero);

            // Inner true arm, split around an entry the root reads.
            let t1 = a.push_binary(OpKind::Mul, base, base);
            let across_inner = a.push_binary(OpKind::Add, x, y);
            let t2 = a.push_binary(OpKind::Mul, t1, base);
            let one = a.push_const(1.0);
            let t3 = a.push_binary(OpKind::Add, t2, one);

            // Inner false arm.
            let f1 = a.push_binary(OpKind::Add, base, base);
            let two = a.push_const(2.0);
            let f2 = a.push_binary(OpKind::Add, f1, two);

            let inner = a.push_ternary(OpKind::If, inner_cond, t3, f2);

            // The rest of the outer true arm, split around a second one.
            let three = a.push_const(3.0);
            let o1 = a.push_binary(OpKind::Add, inner, three);
            let four = a.push_const(4.0);
            let across_outer = a.push_binary(OpKind::Mul, x, four);
            let five = a.push_const(5.0);
            let o2 = a.push_binary(OpKind::Mul, o1, five);

            // Outer false arm.
            let six = a.push_const(6.0);
            let p1 = a.push_binary(OpKind::Add, base, six);
            let seven = a.push_const(7.0);
            let p2 = a.push_binary(OpKind::Mul, p1, seven);

            let outer = a.push_ternary(OpKind::If, outer_cond, o2, p2);
            let carried = a.push_binary(OpKind::Add, across_inner, across_outer);
            let root = a.push_binary(OpKind::Add, outer, carried);
            (root, outer, inner)
        }

        /// What `nested_guarded_ifs` computes, in scalar `f32` and with no
        /// guard anywhere — every operation exact at the points below.
        fn nested_expected(x: f32, y: f32) -> f32 {
            let base = x * y;
            let inner = if y > 0.0 {
                base * base * base + 1.0
            } else {
                base + base + 2.0
            };
            let outer = if x > 0.0 {
                (inner + 3.0) * 5.0
            } else {
                (base + 6.0) * 7.0
            };
            outer + (x + y) + x * 4.0
        }

        /// Trip count of [`a_fold_owned_by_an_arm_is_guarded`]'s fold.
        const ARM_FOLD_TRIPS: u64 = 64;

        /// `(X > 0) ? Σ_{j<64} |X − j| : 0`, plus a value carried across: an
        /// arm that is a loop and nothing else. The arm owns the loop and is
        /// guarded — and the answer on the batch that skips the loop is the
        /// false arm's.
        #[test]
        fn a_fold_owned_by_an_arm_is_guarded() {
            use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let zero = a.push_const(0.0);
            let cond = a.push_binary(OpKind::Gt, x, zero);
            let binder = Binder::from_slot(0).expect("slot 0 exists");
            let j = a.push_var(binder.var());
            let diff = a.push_binary(OpKind::Sub, x, j);
            let term = a.push_unary(OpKind::Abs, diff);
            let fold = a.push_reduce(
                Fold::new(Monoid::SUM, binder),
                Bound::Lit(0),
                Bound::Lit(ARM_FOLD_TRIPS),
                term,
            );
            let sel = a.push_ternary(OpKind::If, cond, fold, zero);
            let carried = a.push_binary(OpKind::Sub, x, y);
            let root = a.push_binary(OpKind::Add, sel, carried);

            let point = compile(&a, root, POINT).expect("a guarded fold compiles");
            for &(px, py) in &[(3.0f32, 4.0f32), (-3.0, 4.0), (40.5, -2.0), (-0.5, 0.0)] {
                let arm = if px > 0.0 {
                    (0..ARM_FOLD_TRIPS).map(|j| (px - j as f32).abs()).sum()
                } else {
                    0.0
                };
                let want = arm + (px - py);
                let got = eval_point(&point.code, px, py);
                assert_eq!(got, want, "at ({px}, {py})");
            }
        }

        /// The laid-out kernel's answer, against the same expression
        /// evaluated in scalar `f32` with no guards: uniform masks (one arm
        /// skipped) and mixed lanes (both arms run, then the select), exactly
        /// equal — every operation here is exact at these points, so there is
        /// no tolerance to hide a wrong branch in.
        #[test]
        fn a_nested_guarded_if_agrees_lane_for_lane() {
            let mut a = ExprArena::new();
            let (root, _outer, _inner) = nested_guarded_ifs(&mut a);
            let point = compile(&a, root, POINT).expect("nested guarded If compile");

            // One point at a time: all four combinations of the two masks,
            // each of which takes a pair of branches.
            for &(x, y) in &[(3.0f32, 4.0f32), (3.0, -4.0), (-3.0, 4.0), (-3.0, -4.0)] {
                let got = eval_point(&point.code, x, y);
                assert_eq!(
                    got,
                    nested_expected(x, y),
                    "nested guarded If at ({x}, {y})"
                );
            }

            // Mixed lanes: the batch straddles `x = 0`, so the outer mask
            // varies by lane and both of its arms run before the select
            // produces every lane. `y` is the row, so the inner mask is
            // uniform over a batch and skips one of its arms — both kinds of
            // batch, in one call.
            let batch = compile(&a, root, batch()).expect("nested guarded If compile");
            let x0 = -(lanes() as f32) / 2.0;
            for y in [4.0f32, -4.0] {
                let got = eval_batch(&batch.code, &[], &[], x0, y);
                for (lane, got) in got.iter().enumerate() {
                    assert_eq!(
                        *got,
                        nested_expected(x0 + lane as f32, y),
                        "lane {lane} of a mixed-mask batch at y={y}"
                    );
                }
            }
        }

        /// A uniform mask skips one arm; a mixed mask runs both before the
        /// select. All three must agree with the arithmetic.
        #[test]
        fn a_guarded_if_takes_every_branch() {
            let mut a = ExprArena::new();
            let root = guarded_if(&mut a);

            let result = compile(&a, root, POINT).expect("guarded If compile");
            for &(x, y) in &[
                (3.0f32, 4.0f32), // all-true  -> B³
                (-2.0, 0.5),      // all-false -> 3B
                (0.5, -1.0),
                (-0.25, 2.0),
            ] {
                let b = x * y;
                let want = if x > 0.0 { b * b * b } else { 3.0 * b } + (x - y);
                let got = eval_point(&result.code, x, y);
                assert!(
                    (got - want).abs() <= 1e-3,
                    "guarded If at ({x}, {y}): got {got}, want {want}"
                );
            }
        }

        /// The same, under pressure on the mask.
        ///
        /// Eviction goes by distance, so the victim is whatever is read
        /// farthest out. The mask is read only at the `If`, and the [`filler`]
        /// between fills the pool — so the mask is the likeliest to go. The
        /// values are right on every kind of batch.
        #[test]
        fn a_guarded_if_survives_a_spilled_mask() {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let zero = a.push_const(0.0);

            // Read only at the very end: the farthest-out live value.
            let cond = a.push_binary(OpKind::Gt, x, zero);
            let mid = filler(&mut a, x);

            // Shared-base arms, as in `guarded_if`.
            let base = a.push_binary(OpKind::Mul, mid, y);
            let bb = a.push_binary(OpKind::Mul, base, base);
            let bbb = a.push_binary(OpKind::Mul, bb, base);
            let b2 = a.push_binary(OpKind::Add, base, base);
            let b3 = a.push_binary(OpKind::Add, b2, base);
            let sel = a.push_ternary(OpKind::If, cond, bbb, b3);
            let carried = a.push_binary(OpKind::Sub, x, y);
            let root = a.push_binary(OpKind::Add, sel, carried);

            let result = compile(&a, root, POINT).expect("a spilled mask compiles");

            for &(px, py) in &[(3.0f32, 2.0f32), (-2.0, 0.5), (0.5, -1.0)] {
                let b = filler_value(px) * py;
                let want = if px > 0.0 { b * b * b } else { 3.0 * b } + (px - py);
                let got = eval_point(&result.code, px, py);
                assert!(
                    (got - want).abs() <= 1e-2 * want.abs().max(1.0),
                    "spilled guarded If at ({px}, {py}): got {got}, want {want}"
                );
            }
        }

        /// A value under pressure before a guarded arm, read again inside it,
        /// and read once more after it.
        ///
        /// The arm is code a uniform mask skips, so a register a read inside it
        /// reloads is one the skipped path never loaded: the value read after
        /// the arm must still be the value. `split` seeds the [`filler`], so it
        /// is live across all of it and is the farthest-out live value where
        /// the pool fills.
        #[test]
        fn a_split_range_inside_a_guarded_arm_is_correct_when_the_arm_is_skipped() {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let zero = a.push_const(0.0);

            let cond = a.push_binary(OpKind::Gt, x, zero);
            let xy = a.push_binary(OpKind::Mul, x, y);
            let split = a.push_unary(OpKind::Abs, xy);
            let mid = filler(&mut a, split);

            // Shared-base arms, so neither arm's leaves land outside it and
            // the arms' own nodes stay adjacent (see `guarded_if`).
            let base = a.push_binary(OpKind::Mul, mid, y);
            // The true arm reads `split` twice: a reload inside the arm is
            // then read again, which is the case under test.
            let t1 = a.push_binary(OpKind::Mul, base, split);
            let t2 = a.push_binary(OpKind::Add, t1, split);
            let t3 = a.push_binary(OpKind::Mul, t2, base);
            let f1 = a.push_binary(OpKind::Add, base, base);
            let f2 = a.push_binary(OpKind::Add, f1, base);
            let sel = a.push_ternary(OpKind::If, cond, t3, f2);
            // Read after the arm: on the skipped path this must not name the
            // register the arm would have loaded.
            let after = a.push_binary(OpKind::Add, sel, split);
            let carried = a.push_binary(OpKind::Sub, x, y);
            let root = a.push_binary(OpKind::Add, after, carried);

            let result = compile(&a, root, POINT).expect("a split range compiles");
            // x < 0 is the all-false mask: the true arm — and the reload
            // inside it — never runs, and the read after it must still be the
            // value.
            for &(px, py) in &[(-2.0f32, 3.0f32), (-0.5, -4.0), (3.0, 2.0), (0.25, 1.5)] {
                let v = (px * py).abs();
                let b = filler_value(v) * py;
                let arm_value = if px > 0.0 {
                    (b * v + v) * b
                } else {
                    (b + b) + b
                };
                let want = arm_value + v + (px - py);
                let got = eval_point(&result.code, px, py);
                assert!(
                    (got - want).abs() <= 1e-2 * want.abs().max(1.0),
                    "split across a guarded arm at ({px}, {py}): got {got}, want {want}"
                );
            }
        }
    }

    /// Run an arena kernel at `(x, 0)`, on whichever tier this host selected.
    /// The builtin-parity tests below use it.
    fn run1(arena: &ExprArena, root: ExprId, x: f32) -> f32 {
        run_xy(arena, root, x, 0.0)
    }

    /// Eval at `(x, y)`.
    fn run_xy(arena: &ExprArena, root: ExprId, x: f32, y: f32) -> f32 {
        let r = compile(arena, root, POINT).expect("compile failed");
        eval_point(&r.code, x, y)
    }

    /// A `Dwrt`-carrying arena must JIT-compile end-to-end: the compile entry
    /// runs `legalize`, which lowers the `Dwrt`, so `D(√(x²+y²), x)` compiles
    /// to `x / √(x²+y²)` without the caller ever seeing the derivative
    /// machinery.
    #[test]
    fn dwrt_compiles_to_analytic_derivative() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let x2 = a.push_binary(OpKind::Mul, x, x);
        let y2 = a.push_binary(OpKind::Mul, y, y);
        let sum = a.push_binary(OpKind::Add, x2, y2);
        let dist = a.push_unary(OpKind::Sqrt, sum);
        let v0 = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, dist, v0);

        for (px, py) in [(3.0f32, 4.0f32), (1.0, 1.0), (-2.0, 5.0)] {
            let got = run_xy(&a, root, px, py);
            let want = px / (px * px + py * py).sqrt();
            assert!(
                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "d/dx dist at ({px},{py}): got {got}, want {want}"
            );
        }
    }

    /// A `Dwrt` of a discrete kernel's read, at a coordinate the read's index
    /// moves with, is refused by name: `legalize` lowers `Dwrt` before any
    /// target code runs, so the refusal is the same on every tier. It must
    /// never compile to a miscompile or reach the scheduler.
    #[test]
    fn dwrt_of_gather_refuses_to_compile() {
        use pixelflow_ir::arena::BufferDecl;
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(BufferDecl {
            id: pixelflow_ir::arena::BufferIdentity::mint(),
            width: 2,
            height: 1,
        });
        let bufleaf = a.push_buffer(buf);
        let x = a.push_var(0);
        let y = a.push_var(1);
        let g = a.push_ternary(OpKind::Gather, bufleaf, x, y);
        let v0 = a.push_const(0.0);
        let root = a.push_binary(OpKind::Dwrt, g, v0);
        match compile(&a, root, POINT) {
            Ok(_) => panic!("a Dwrt of a discrete kernel's read compiled; it must be refused"),
            Err(CompileError::Legalize(msg)) => assert!(
                msg.contains("cannot differentiate a bound-memory read"),
                "the refusal does not name the discrete read: {msg}"
            ),
            Err(other) => panic!("expected a Legalize refusal naming the read, got {other:?}"),
        }
    }

    /// A deep spill frame must compile and produce correct results: a frame
    /// dozens of slots deep, the glyph-scale-kernel case, is emitted and
    /// addressed correctly.
    ///
    /// Forty terms, **paired by a permutation** so that each is read twice,
    /// far apart: no evaluation order keeps them all in registers. Pushing
    /// them all before consuming any is no longer enough on its own, because
    /// `program::lattice::collapse` rebuilds the arena from the root and the
    /// order it hands the scheduler is its own.
    #[test]
    fn a_deep_spill_frame_compiles_correctly() {
        const TERMS: usize = 40;
        /// Coprime with `TERMS`, so `i -> PAIR(i)` is a permutation with no
        /// short cycle: a term's two readers are far apart in every order.
        fn pair(i: usize) -> usize {
            (i * 7 + 3) % TERMS
        }

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let terms: alloc::vec::Vec<ExprId> = (0..TERMS)
            .map(|i| {
                let c = a.push_const(i as f32 + 1.0);
                let xc = a.push_binary(OpKind::Add, x, c);
                a.push_binary(OpKind::Mul, xc, y)
            })
            .collect();
        let mut root = a.push_const(0.0);
        for i in 0..TERMS {
            let product = a.push_binary(OpKind::Mul, terms[i], terms[pair(i)]);
            root = a.push_binary(OpKind::Add, root, product);
        }

        for (px, py) in [(1.5f32, -2.0f32), (0.0, 0.0), (3.0, 4.0)] {
            let got = run_xy(&a, root, px, py);
            let term = |i: usize| (px + i as f32 + 1.0) * py;
            let want: f32 = (0..TERMS).map(|i| term(i) * term(pair(i))).sum();
            let tol = 1e-3 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tol,
                "at ({px},{py}): jit {got}, scalar {want}"
            );
        }
    }

    /// Reciprocal prices follow the instructions on the critical path.
    #[test]
    fn reciprocal_cost_uses_each_x86_tiers_divide_and_sqrt() {
        for tier in [Isa::Avx2, Isa::Avx512] {
            let prices = cost_vector(tier.guaranteed());
            let div = prices.op_cost(OpKind::Div);
            assert_eq!(prices.op_cost(OpKind::Recip), div);
            assert_eq!(
                prices.op_cost(OpKind::Rsqrt),
                div + prices.op_cost(OpKind::Sqrt)
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod reciprocal;

    /// Every x86-64 unary transcendental/round op must match its scalar
    /// reference across a range of inputs.
    #[test]
    fn x86_unary_builtins_match_scalar() {
        // Tolerances reflect the shared (with aarch64) minimax-polynomial
        // accuracy over a sensible input range; exact ops use tight bounds.
        // `rel_err = |jit - scalar| / (1 + |scalar|)`.
        type UnaryCase<'a> = (OpKind, fn(f32) -> f32, &'a [f32], f32);
        let unary: &[UnaryCase] = &[
            (
                OpKind::Sqrt,
                |x| x.sqrt(),
                &[0.25, 1.0, 2.0, 9.0, 100.0],
                1e-5,
            ),
            (OpKind::Abs, |x| x.abs(), &[-3.0, -0.5, 0.0, 2.5], 1e-6),
            (OpKind::Neg, |x| -x, &[-3.0, 0.5, 2.5], 1e-6),
            (
                OpKind::Floor,
                |x| x.floor(),
                &[-2.3, -0.1, 0.9, 1.5, 3.99],
                1e-6,
            ),
            (
                OpKind::Ceil,
                |x| x.ceil(),
                &[-2.3, -0.1, 0.9, 1.5, 3.01],
                1e-6,
            ),
            (
                OpKind::Round,
                |x| x.round_ties_even(),
                &[-2.4, -0.4, 0.4, 1.5, 2.6],
                1e-6,
            ),
            // sin/cos: 4-term Chebyshev — accurate well inside [-π, π].
            (
                OpKind::Sin,
                |x| x.sin(),
                &[-2.0, -1.0, -0.3, 0.0, 0.5, 1.5, 2.0],
                6e-3,
            ),
            (
                OpKind::Cos,
                |x| x.cos(),
                &[-1.0, -0.3, 0.0, 0.5, 1.0],
                1.5e-2,
            ),
            (
                OpKind::Tan,
                |x| x.tan(),
                &[-1.0, -0.3, 0.0, 0.3, 1.0],
                2.5e-2,
            ),
            (
                OpKind::Exp,
                |x| x.exp(),
                &[-2.0, -0.5, 0.0, 1.0, 2.0, 3.0],
                5e-3,
            ),
            (
                OpKind::Exp2,
                |x| x.exp2(),
                &[-3.0, -0.5, 0.0, 1.0, 4.0],
                5e-3,
            ),
            (OpKind::Ln, |x| x.ln(), &[0.25, 0.5, 1.0, 2.0, 10.0], 5e-3),
            (
                OpKind::Log2,
                |x| x.log2(),
                &[0.25, 0.5, 1.0, 2.0, 8.0],
                5e-3,
            ),
            (
                OpKind::Log10,
                |x| x.log10(),
                &[0.1, 0.5, 1.0, 10.0, 100.0],
                5e-3,
            ),
            (
                OpKind::Atan,
                |x| x.atan(),
                &[-5.0, -0.5, -0.2, 0.0, 0.2, 0.5, 5.0],
                8e-3,
            ),
            (
                OpKind::Asin,
                |x| x.asin(),
                &[-0.8, -0.5, 0.0, 0.5, 0.8],
                1e-2,
            ),
            (
                OpKind::Acos,
                |x| x.acos(),
                &[-0.8, -0.5, 0.0, 0.5, 0.8],
                1e-2,
            ),
        ];
        for &(op, scalar, inputs, tol) in unary {
            let mut arena = ExprArena::new();
            let x = arena.push_var(0);
            let root = arena.push_unary(op, x);
            for &xv in inputs {
                let got = run1(&arena, root, xv);
                let want = scalar(xv);
                let err = (got - want).abs() / (1.0 + want.abs());
                assert!(
                    err <= tol,
                    "{op:?}({xv}): jit={got} scalar={want} rel_err={err} > {tol}"
                );
            }
        }
    }

    /// Binary transcendentals + comparisons + ternaries, JIT vs scalar.
    #[test]
    fn x86_binary_ternary_builtins_match_scalar() {
        // Helper: compile f(X, Y) and eval at (x, y).
        fn run2(arena: &ExprArena, root: ExprId, x: f32, y: f32) -> f32 {
            run_xy(arena, root, x, y)
        }

        // atan2(y, x): arena Binary(Atan2, Y, X)  (op order: src1=y, src2=x)
        let pts = [
            (0.5, 2.0),
            (2.0, 0.5),
            (-0.5, 2.0),
            (0.5, -2.0),
            (-2.0, -0.5),
            (3.0, -0.5),
        ];
        {
            let mut a = ExprArena::new();
            let y = a.push_var(1);
            let x = a.push_var(0);
            let root = a.push_binary(OpKind::Atan2, y, x);
            for &(yv, xv) in &pts {
                let got = run2(&a, root, xv, yv);
                let want = yv.atan2(xv);
                assert!(
                    (got - want).abs() <= 1.5e-2,
                    "atan2({yv},{xv}): {got} vs {want}"
                );
            }
        }
        // pow(X, Y)
        {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let root = a.push_binary(OpKind::Pow, x, y);
            for &(xv, yv) in &[(2.0f32, 3.0f32), (9.0, 0.5), (4.0, -1.0), (1.5, 2.0)] {
                let got = run2(&a, root, xv, yv);
                let want = xv.powf(yv);
                let err = (got - want).abs() / (1.0 + want.abs());
                assert!(err <= 5e-3, "pow({xv},{yv}): {got} vs {want} err={err}");
            }
        }
        // hypot(X, Y) — the sqrt(x² + y²) composition it denotes.
        {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let xx = a.push_binary(OpKind::Mul, x, x);
            let yy = a.push_binary(OpKind::Mul, y, y);
            let sum = a.push_binary(OpKind::Add, xx, yy);
            let root = a.push_unary(OpKind::Sqrt, sum);
            for &(xv, yv) in &[(3.0f32, 4.0f32), (1.0, 1.0), (0.0, 2.0)] {
                let got = run2(&a, root, xv, yv);
                let want = xv.hypot(yv);
                assert!(
                    (got - want).abs() <= 1e-4,
                    "hypot({xv},{yv}): {got} vs {want}"
                );
            }
        }
        // Min / Max
        for (op, f) in [
            (OpKind::Min, f32::min as fn(f32, f32) -> f32),
            (OpKind::Max, f32::max as fn(f32, f32) -> f32),
        ] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let root = a.push_binary(op, x, y);
            for &(xv, yv) in &[(1.0f32, 2.0f32), (3.0, -1.0), (-2.0, -5.0)] {
                let got = run2(&a, root, xv, yv);
                assert!((got - f(xv, yv)).abs() <= 1e-6, "{op:?}({xv},{yv})");
            }
        }
        // clamp(X, 0.0, 1.0) — the min/max composition it denotes.
        {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let lo = a.push_const(0.0);
            let hi = a.push_const(1.0);
            let floored = a.push_binary(OpKind::Max, x, lo);
            let root = a.push_binary(OpKind::Min, floored, hi);
            for &xv in &[-0.5f32, 0.25, 0.9, 1.7] {
                let got = run1(&a, root, xv);
                assert!(
                    (got - xv.clamp(0.0, 1.0)).abs() <= 1e-6,
                    "clamp({xv})={got}"
                );
            }
        }
        // If(X >= 0, 1.0, -1.0) == signum-ish
        {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let zero = a.push_const(0.0);
            let cond = a.push_binary(OpKind::Ge, x, zero);
            let pos = a.push_const(1.0);
            let neg = a.push_const(-1.0);
            let root = a.push_ternary(OpKind::If, cond, pos, neg);
            for &xv in &[-2.0f32, -0.1, 0.1, 3.0] {
                let got = run1(&a, root, xv);
                let want = if xv >= 0.0 { 1.0 } else { -1.0 };
                assert!((got - want).abs() <= 1e-6, "select({xv})={got} want={want}");
            }
        }
    }

    // =========================================================================
    // Transcendental lowering, checked against `f32` on the host's tier.
    /// Transcendental lowering: sin/cos/tan JIT through the shared driver with
    /// no backend ever emitting a transcendental (they expand to arithmetic in
    /// `lowering`). Validated against `f32` on whichever tier this host
    /// selected.
    mod lowering_tests {
        use super::*;
        use pixelflow_ir::arena::ExprArena;

        // The degree-11 Chebyshev in `passes` measures 6e-7 across the whole
        // reduced interval, so this bound sits an order of magnitude above the
        // measured worst case: tight enough to test the polynomial, loose
        // enough not to test the last bit of the build's rounding. A bound in
        // the 1e-2 range would only be able to catch gross logic errors.
        const TRIG_TOL: f32 = 1e-5;

        #[test]
        fn sin_cos_tan_match_scalar() {
            // Range beyond [-π,π] to exercise the floor-based range reduction.
            let pts = [0.0f32, 0.3, 1.0, 2.0, 3.5, -1.7, 6.0, -4.2];
            for &xv in &pts {
                let mut a = ExprArena::new();
                let x = a.push_var(0);
                let s = a.push_unary(OpKind::Sin, x);
                assert!((run1(&a, s, xv) - xv.sin()).abs() <= TRIG_TOL, "sin({xv})");

                let mut a = ExprArena::new();
                let x = a.push_var(0);
                let c = a.push_unary(OpKind::Cos, x);
                assert!((run1(&a, c, xv) - xv.cos()).abs() <= TRIG_TOL, "cos({xv})");
            }
            // tan away from its poles (ratio of two ~3e-3 approximations).
            for &xv in &[0.0f32, 0.3, 0.7, -0.5, 1.0] {
                let mut a = ExprArena::new();
                let x = a.push_var(0);
                let t = a.push_unary(OpKind::Tan, x);
                // tan = sin/cos amplifies both errors by 1/cos²(x); from
                // 6e-7 apiece that is ~3e-6 at x=1.
                assert!((run1(&a, t, xv) - xv.tan()).abs() <= 1e-4, "tan({xv})");
            }
        }

        /// atan/atan2/asin/acos lower to arithmetic + If (atan2 is the core;
        /// the others derive from it). Value path only: atan2 uses If, and this
        /// test checks values, not derivatives. Validated vs `f32`.
        #[test]
        fn inverse_trig_match_scalar() {
            // The atan polynomial is minimax: 8.7e-5 across the interval.
            // Include the target-dependent accuracy of Recip as well.
            // NEON refines a hardware estimate, while x86 uses division.
            const ATAN_TOL: f32 = 1e-3;

            // atan over a wide range (exercises the |ratio|>1 swap branch).
            for &xv in &[0.0f32, 0.3, 1.0, 2.5, -0.7, -4.0] {
                let mut a = ExprArena::new();
                let x = a.push_var(0);
                let at = a.push_unary(OpKind::Atan, x);
                assert!(
                    (run1(&a, at, xv) - xv.atan()).abs() <= ATAN_TOL,
                    "atan({xv})"
                );
            }
            // asin/acos on [-1, 1].
            for &xv in &[-0.9f32, -0.4, 0.0, 0.4, 0.9] {
                let mut a = ExprArena::new();
                let x = a.push_var(0);
                let s = a.push_unary(OpKind::Asin, x);
                assert!(
                    (run1(&a, s, xv) - xv.asin()).abs() <= ATAN_TOL,
                    "asin({xv})"
                );

                let mut a = ExprArena::new();
                let x = a.push_var(0);
                let c = a.push_unary(OpKind::Acos, x);
                assert!(
                    (run1(&a, c, xv) - xv.acos()).abs() <= ATAN_TOL,
                    "acos({xv})"
                );
            }
            // atan2 across quadrants (y in var0, x in var1). The (1,1)/(-1,-1)…
            // cases sit at |ratio|=1, the polynomial's worst point.
            let pts = [
                (1.0f32, 1.0f32),
                (1.0, -1.0),
                (-1.0, -1.0),
                (-1.0, 1.0),
                (0.5, -2.0),
            ];
            for &(yv, xv) in &pts {
                let mut a = ExprArena::new();
                let y = a.push_var(0);
                let x = a.push_var(1);
                let r = a.push_binary(OpKind::Atan2, y, x);
                let got = run_xy(&a, r, yv, xv);
                assert!(
                    (got - yv.atan2(xv)).abs() <= ATAN_TOL,
                    "atan2({yv},{xv}) = {got}"
                );
            }
        }

        /// A transcendental composed inside arithmetic still works: sin(x)·x + 1.
        #[test]
        fn transcendental_in_expression() {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let s = a.push_unary(OpKind::Sin, x);
            let sx = a.push_binary(OpKind::Mul, s, x);
            let one = a.push_const(1.0);
            let root = a.push_binary(OpKind::Add, sx, one);
            for &xv in &[0.2f32, 0.9, 2.1, -1.3] {
                let want = xv.sin() * xv + 1.0;
                // sin's ~3e-3 error is scaled by |x|, so allow for that.
                let tol = 3e-3 * (1.0 + xv.abs());
                assert!(
                    (run1(&a, root, xv) - want).abs() <= tol,
                    "sin(x)·x+1 @ {xv}"
                );
            }
        }
    }

    // =========================================================================
    // Shared-pipeline path (schedule → regalloc → spill), on the host's tier.
    // =========================================================================
    mod sched {
        use super::*;

        /// One point of a kernel whose single argument is bound to `u` — the
        /// lattice-invariant third input.
        fn eval_point_with_arg(code: &executable::CompiledKernel, x: f32, y: f32, u: f32) -> f32 {
            collapse_into(code, &[], &[u], [x, y], POINT)[0]
        }

        /// Declare one argument in `a` and return its leaf.
        fn arg_leaf(a: &mut ExprArena, default: f32) -> ExprId {
            let slot = a.declare_uniform(pixelflow_ir::Uniform::new(default).decl());
            a.push_uniform(slot)
        }

        const PTS: &[(f32, f32, f32)] = &[
            (3.0, 4.0, 0.0),
            (1.0, 2.0, 3.0),
            (-2.0, 0.5, 1.5),
            (0.7, -1.3, 2.1),
        ];

        /// An expression that fits in registers compiles without spilling and
        /// computes the right answer.
        ///
        #[test]
        fn sched_no_spill_is_correct() {
            // f = sqrt(X*X + Y*Y) - Y*U, a non-commutative shape whose third
            // input is the kernel's argument rather than a third coordinate.
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let z = arg_leaf(&mut a, 0.0);
            let xx = a.push_binary(OpKind::Mul, x, x);
            let yy = a.push_binary(OpKind::Mul, y, y);
            let sum = a.push_binary(OpKind::Add, xx, yy);
            let dist = a.push_unary(OpKind::Sqrt, sum);
            let yz = a.push_binary(OpKind::Mul, y, z);
            let sub = a.push_binary(OpKind::Sub, dist, yz); // dist - Y*Z
            let root = sub;

            let sched = compile(&a, root, POINT).expect("compile");

            for &(px, py, pz) in PTS {
                let want = (px * px + py * py).sqrt() - py * pz;
                let got = eval_point_with_arg(&sched.code, px, py, pz);
                assert!((got - want).abs() <= 1e-4, "got {got} want {want}");
            }
        }
    }

    mod uniforms {
        use super::*;
        use pixelflow_ir::arena::{UniformDecl, UniformIdentity};

        fn decl(default: f32) -> UniformDecl {
            UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(default),
            }
        }

        /// `x + u₀ + 2·u₁`, compiled once and run under two blocks: the
        /// values come from the block at the call, not from the compile.
        #[test]
        fn a_block_is_read_at_the_call_not_at_compile() {
            let mut a = ExprArena::new();
            let u0 = a.declare_uniform(decl(0.0));
            let u1 = a.declare_uniform(decl(0.0));
            let x = a.push_var(0);
            let r0 = a.push_uniform(u0);
            let r1 = a.push_uniform(u1);
            let two = a.push_const(2.0);
            let scaled = a.push_binary(OpKind::Mul, r1, two);
            let sum = a.push_binary(OpKind::Add, x, r0);
            let root = a.push_binary(OpKind::Add, sum, scaled);
            let res = compile(&a, root, batch()).expect("compile");

            for block in [[1.0f32, 10.0], [-2.5, 0.25]] {
                let out = eval_batch(&res.code, &[], &block, 0.0, 0.0);
                for (i, got) in out.iter().enumerate() {
                    assert_eq!(
                        *got,
                        i as f32 + block[0] + 2.0 * block[1],
                        "lane {i} under {block:?}"
                    );
                }
            }
        }

        /// The block's pointer is the context entry after the buffer slots:
        /// a kernel over one buffer reads its block from `ctx[1]`.
        #[test]
        fn the_block_pointer_follows_the_buffer_slots() {
            use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
            let data = [10.0f32, 20.0, 30.0, 40.0];
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 4,
                height: 1,
            });
            let u = a.declare_uniform(decl(0.0));
            let x = a.push_var(0);
            let zero = a.push_const(0.0);
            let g = a.push_gather(buf, x, zero);
            let r = a.push_uniform(u);
            let root = a.push_binary(OpKind::Add, g, r);
            let res = compile(&a, root, batch()).expect("compile");

            let out = eval_batch(&res.code, &[data.as_ptr()], &[0.5f32], 0.0, 0.0);
            for (i, got) in out.iter().enumerate() {
                assert_eq!(*got, data[i.min(3)] + 0.5, "lane {i}");
            }
        }

        /// `select(u > 0, p(t[u]), 0) + (u + 1) + x`, `p` a polynomial, so the
        /// true arm owns real work: an `If` over per-call values. `u + 1` is
        /// read by the root, not the `If`, so it is shared with the world
        /// outside the arm. The arm reads the table through its `Context`
        /// pointer, which only the arm's broadcast reads, so the pointer is
        /// defined inside the arm and read there alone.
        #[test]
        fn a_per_call_if_reads_its_table_through_a_defined_pointer() {
            use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
            let data = [4.0f32, 1.5, -2.0, 0.5];
            let poly = |t: f32| ((t * t + t) * t + 3.0) * t * t + 1.0;
            let mut a = ExprArena::new();
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: data.len() as u32,
                height: 1,
            });
            let u = a.declare_uniform(decl(0.0));
            let x = a.push_var(0);
            let uu = a.push_uniform(u);
            let zero = a.push_const(0.0);
            let one = a.push_const(1.0);
            let three = a.push_const(3.0);
            let mask = a.push_binary(OpKind::Gt, uu, zero);
            let leaf = a.push_buffer(buf);
            let t = a.push_binary(OpKind::RawGather, leaf, uu);
            let tt = a.push_binary(OpKind::Mul, t, t);
            let p = a.push_binary(OpKind::Add, tt, t);
            let p = a.push_binary(OpKind::Mul, p, t);
            let p = a.push_binary(OpKind::Add, p, three);
            let p = a.push_binary(OpKind::Mul, p, t);
            let p = a.push_binary(OpKind::Mul, p, t);
            let p = a.push_binary(OpKind::Add, p, one);
            let sel = a.push_ternary(OpKind::If, mask, p, zero);
            let intruder = a.push_binary(OpKind::Add, uu, one);
            let lhs = a.push_binary(OpKind::Add, sel, intruder);
            let root = a.push_binary(OpKind::Add, lhs, x);

            let res = compile(&a, root, batch()).expect("compile");
            for block in [1.0f32, 2.0, 3.0, 0.0, -1.0] {
                let arm = if block > 0.0 {
                    poly(data[block as usize])
                } else {
                    0.0
                };
                let out = eval_batch(&res.code, &[data.as_ptr()], &[block], 0.0, 0.0);
                for (i, got) in out.iter().enumerate() {
                    assert_eq!(
                        *got,
                        arm + (block + 1.0) + i as f32,
                        "lane {i}, u = {block}"
                    );
                }
            }
        }
    }

    /// What an `If` arm may own when the values it reads are shared with the
    /// world outside it — through a block pointer the lowering mints.
    mod arm_ownership {
        use super::*;
        use pixelflow_ir::arena::{UniformDecl, UniformIdentity};

        fn decl(default: f32) -> UniformDecl {
            UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(default),
            }
        }

        /// `x > 0 ? rsqrt(x·u1 + 2) : -x`, plus `x·u2` outside the `If`: two
        /// arguments of one link block, the first read only inside the true
        /// arm and the second outside it.
        ///
        /// The block's base is a `Context` def made at the first `Uniform`
        /// read, which sits inside the arm's span — and is read again by the
        /// second uniform's load, outside it. An arm that owned the base
        /// would skip it on a batch with no true lane, and the second
        /// uniform's load would read a register nothing wrote. So the base
        /// belongs to the scope, the arm keeps its guard, and the kernel is
        /// right on a batch of all-true, all-false and mixed lanes.
        #[test]
        fn a_block_pointer_read_inside_an_arm_and_outside_it_is_the_scopes() {
            let mut a = ExprArena::new();
            let (u1, u2) = (a.declare_uniform(decl(3.0)), a.declare_uniform(decl(5.0)));
            let x = a.push_var(0);
            let zero = a.push_const(0.0);
            let two = a.push_const(2.0);
            let mask = a.push_binary(OpKind::Gt, x, zero);
            let first = a.push_uniform(u1);
            let scaled = a.push_binary(OpKind::Mul, x, first);
            let shifted = a.push_binary(OpKind::Add, scaled, two);
            let heavy = a.push_unary(OpKind::Rsqrt, shifted);
            let light = a.push_unary(OpKind::Neg, x);
            let sel = a.push_ternary(OpKind::If, mask, heavy, light);
            let second = a.push_uniform(u2);
            let tail = a.push_binary(OpKind::Mul, x, second);
            let root = a.push_binary(OpKind::Add, sel, tail);

            let shape = LatticeShape::new([lanes() as u32, 1]);
            let result = compile(&a, root, shape).expect("compiles");
            let expect = |x: f32| {
                let sel = if x > 0.0 {
                    1.0 / (x * 3.0 + 2.0).sqrt()
                } else {
                    -x
                };
                sel + x * 5.0
            };
            let width = lanes();
            for (label, start) in [
                ("all lanes true", 1.0),
                ("all lanes false", -(width as f32) - 1.0),
                ("mixed lanes", -(width as f32 / 2.0) + 0.5),
            ] {
                let out = collapse_into(&result.code, &[], &[3.0, 5.0], [start, 0.0], shape);
                for (lane, got) in out.iter().enumerate() {
                    let want = expect(start + lane as f32);
                    assert!(
                        (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "{label}, lane {lane}: {got} != {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn avx2_rereads_by_kind() {
        let (mut b, _) = build::Builder::<avx2::Avx2>::new();
        avx2::Avx2::enter(&mut b);
        let zero = avx2::Avx2::lane(&mut b, LaneOp::Const(Lit::Real(0.0))).expect("zero");
        let ones = avx2::Avx2::lane(&mut b, LaneOp::Const(Lit::Mask(true))).expect("ones");
        let pool = avx2::Avx2::lane(&mut b, LaneOp::Const(Lit::Real(1.5))).expect("pool const");
        let sum = avx2::Avx2::lane(&mut b, LaneOp::Binary(BinaryOp::Add, zero, pool)).expect("add");
        let _ = (ones, sum);
        avx2::Avx2::ret(&mut b);
        let f = b.finish();
        let insts = &f.blocks[0].insts;

        // insts: [0]=Enter, [1]=Zero, [2]=Ones, [3]=LoadConst, [4]=Add, [5]=Ret
        let zero = avx2::Avx2::reread(&insts[1].inst);
        let ones = avx2::Avx2::reread(&insts[2].inst);
        let pool = avx2::Avx2::reread(&insts[3].inst);
        let add = avx2::Avx2::reread(&insts[4].inst);
        assert_eq!(zero, Reread::Idiom);
        assert_eq!(ones, Reread::Idiom);
        assert_eq!(pool, Reread::Pool);
        assert_eq!(add, Reread::Slot);
    }

    #[test]
    fn avx512_rereads_by_kind() {
        let (mut b, _) = build::Builder::<avx512::Avx512>::new();
        avx512::Avx512::enter(&mut b);
        let zero = avx512::Avx512::lane(&mut b, LaneOp::Const(Lit::Real(0.0))).expect("zero");
        let ones = avx512::Avx512::lane(&mut b, LaneOp::Const(Lit::Mask(true))).expect("ones");
        let pool = avx512::Avx512::lane(&mut b, LaneOp::Const(Lit::Real(1.5))).expect("pool const");
        let sum =
            avx512::Avx512::lane(&mut b, LaneOp::Binary(BinaryOp::Add, zero, pool)).expect("add");
        let _ = (ones, sum);
        avx512::Avx512::ret(&mut b);
        let f = b.finish();
        let insts = &f.blocks[0].insts;

        let zero = avx512::Avx512::reread(&insts[1].inst);
        let ones = avx512::Avx512::reread(&insts[2].inst);
        let pool = avx512::Avx512::reread(&insts[3].inst);
        let add = avx512::Avx512::reread(&insts[4].inst);
        assert_eq!(zero, Reread::Idiom);
        assert_eq!(ones, Reread::Idiom);
        assert_eq!(pool, Reread::Pool);
        assert_eq!(add, Reread::Slot);
    }

    #[test]
    fn aarch64_rereads_by_kind() {
        let (mut b, _) = build::Builder::<aarch64::Neon>::new();
        aarch64::Neon::enter(&mut b);
        let zero = aarch64::Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.0))).expect("zero");
        let fmov = aarch64::Neon::lane(&mut b, LaneOp::Const(Lit::Real(1.0))).expect("fmov imm");
        let pool =
            aarch64::Neon::lane(&mut b, LaneOp::Const(Lit::Real(1.234_567))).expect("pool const");
        let sum =
            aarch64::Neon::lane(&mut b, LaneOp::Binary(BinaryOp::Add, zero, pool)).expect("add");
        let total =
            aarch64::Neon::lane(&mut b, LaneOp::Binary(BinaryOp::Add, sum, fmov)).expect("add2");
        let _ = total;
        aarch64::Neon::ret(&mut b);
        let f = b.finish();
        let insts = &f.blocks[0].insts;

        // insts: [0]=Enter, [1]=AdrpAdd, [2]=ModImm(0), [3]=LoadConst, [4]=Add, [5]=ModImm(1.0), [6]=Add, [7]=Ret
        let adrp = aarch64::Neon::reread(&insts[1].inst);
        let zero = aarch64::Neon::reread(&insts[2].inst);
        let pool = aarch64::Neon::reread(&insts[3].inst);
        let add = aarch64::Neon::reread(&insts[4].inst);
        let fmov = aarch64::Neon::reread(&insts[5].inst);
        assert_eq!(adrp, Reread::Slot);
        assert_eq!(zero, Reread::Idiom);
        assert_eq!(fmov, Reread::Idiom);
        assert_eq!(pool, Reread::Pool);
        assert_eq!(add, Reread::Slot);
    }

    /// Run [`regalloc::LinearScan`] over a hand-built [`Function`] and inspect
    /// the allocated instructions directly.
    fn allocate_and_inspect<B: IsaBackend>(
        function: Function<B>,
        inspect: impl FnOnce(&regalloc::Allocated<'_, B>, &Machine),
    ) {
        allocate_with_prices(function, model_for::<B>(), inspect);
    }

    fn allocate_with_prices<B: IsaBackend>(
        function: Function<B>,
        prices: &SearchModel,
        inspect: impl FnOnce(&regalloc::Allocated<'_, B>, &Machine),
    ) {
        allocate_with_file(function, B::FILE, prices, inspect);
    }

    fn allocate_with_file<B: IsaBackend>(
        mut function: Function<B>,
        file: register_file::RegisterFile,
        prices: &SearchModel,
        inspect: impl FnOnce(&regalloc::Allocated<'_, B>, &Machine),
    ) {
        if function.scheduled.is_empty() {
            function.scheduled.push(0);
        }
        let pool = regalloc::resource::Pool::<B>::with_file(file);
        let mut frame = regalloc::resource::Frame::empty(file.vector_bytes());
        let frame_bytes = FrameBytes::pending();
        let mut allocated = regalloc::LinearScan {
            pool: &pool,
            frame: &mut frame,
            frame_bytes: &frame_bytes,
            prices,
        }
        .run(function)
        .expect("allocate");
        let program = allocated.program();
        let asm = asm::assemble(&program, |emitted, out| B::encode(&emitted.inst, out));
        let traffic = EmitTraffic::of(&allocated, &asm);
        let machine = Machine {
            code: asm.code,
            writes: allocated.writes,
            spill_count: allocated.slots,
            frame_bytes: allocated.frame_bytes,
            hoisted_values: allocated.hoisted,
            traffic,
        };
        inspect(&allocated, &machine);
    }

    /// Helper: compile a [`pixelflow_ir::Term`] to raw [`Machine`] bytes on
    /// backend `B` (without requiring `B` to be the host ISA).
    fn machine_for<B: IsaBackend>(
        term: pixelflow_ir::Term<'_>,
        shape: LatticeShape,
    ) -> Result<Machine, CompileError> {
        let scoped = Nest.then(Own).then(Layout);
        let lowered = crate::schedule::legalization(shape, lanes_of::<B>(), B::NATIVE)
            .then(crate::schedule::Lower(crate::program::XorLayout::Rows))
            .run(term)
            .expect("legalize");
        compile_on::<B, _, _, _>(
            crate::emit::Lowering {
                front: |_| scoped,
                input: lowered,
            },
            model_for::<B>(),
            Link::Entry(Default::default()),
        )
    }

    /// Helper: check `LinearScan` FMA re-tying on any x86 tier (`Avx2` or
    /// `Avx512`) for four live-range shapes:
    /// - `a` dies, `b` and `c` live -> `FmaForm::R132`, zero copies
    /// - `b` dies, `a` and `c` live -> `FmaForm::R213`, zero copies
    /// - `x * x + c` where `x` dies and `c` lives -> `FmaForm::R132` with
    ///   `dst == src3`, zero copies, no double-remove from `held`
    /// - `x * y + x` where `y` dies and `x` lives -> `FmaForm::R213`, zero copies
    /// - `a * b + c` where all three live -> `FmaForm::R231` with one copy
    fn assert_x86_fma_retie<B: x86_64::X86>() {
        use x86_64::{FmaForm, Inst, Op};

        let make_inputs = |b: &mut build::Builder<B>, entry: Entry| {
            let a = B::lane(
                b,
                LaneOp::Uniform {
                    base: entry.ctx,
                    element: 0,
                },
            )
            .expect("a");
            let y = B::lane(
                b,
                LaneOp::Uniform {
                    base: entry.ctx,
                    element: 1,
                },
            )
            .expect("b");
            let c = B::lane(
                b,
                LaneOp::Uniform {
                    base: entry.ctx,
                    element: 2,
                },
            )
            .expect("c");
            (a, y, c)
        };

        // 1. `a` dies, `b` and `c` stay live -> re-tied to `vfmadd132ps` (0x98), zero copies.
        {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let (v_a, v_b, v_c) = make_inputs(&mut b, entry);
            let fma = B::lane(&mut b, LaneOp::MulAdd(v_a, v_b, v_c)).expect("fma");
            let keep_bc = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, v_b, v_c)).expect("b+c");
            let out = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, fma, keep_bc)).expect("sum");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let mut fma_forms = Vec::new();
                let mut copies = 0usize;
                for emitted in &alloc.blocks[0].insts {
                    if emitted.origin == regalloc::Origin::Copy {
                        copies += 1;
                    }
                    if let Op::Vector(Inst::Fma { form, .. }) = &emitted.inst {
                        fma_forms.push(*form);
                    }
                    assert!(
                        !matches!(emitted.inst, Op::Vector(Inst::Mov { .. })),
                        "unexpected vector vmovaps copy when a dies"
                    );
                }
                assert_eq!(fma_forms, alloc::vec![FmaForm::R132]);
                assert_eq!(copies, 0);
            });
        }

        // 2. `b` dies, `a` and `c` stay live -> re-tied to `vfmadd213ps` (0xA8), zero copies.
        {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let (v_a, v_b, v_c) = make_inputs(&mut b, entry);
            let fma = B::lane(&mut b, LaneOp::MulAdd(v_a, v_b, v_c)).expect("fma");
            let keep_ac = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, v_a, v_c)).expect("a+c");
            let out = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, fma, keep_ac)).expect("sum");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let mut fma_forms = Vec::new();
                let mut copies = 0usize;
                for emitted in &alloc.blocks[0].insts {
                    if emitted.origin == regalloc::Origin::Copy {
                        copies += 1;
                    }
                    if let Op::Vector(Inst::Fma { form, .. }) = &emitted.inst {
                        fma_forms.push(*form);
                    }
                    assert!(
                        !matches!(emitted.inst, Op::Vector(Inst::Mov { .. })),
                        "unexpected vector vmovaps copy when b dies"
                    );
                }
                assert_eq!(fma_forms, alloc::vec![FmaForm::R213]);
                assert_eq!(copies, 0);
            });
        }

        // 3. `x * x + c` where `x` dies and `c` stays live -> re-tied to `vfmadd132ps`
        //    with `dst == src3` (both reading `x`'s register), zero copies.
        {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let (v_x, _unused, v_c) = make_inputs(&mut b, entry);
            let fma = B::lane(&mut b, LaneOp::MulAdd(v_x, v_x, v_c)).expect("x*x+c");
            let out = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, fma, v_c)).expect("sum");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let mut seen = false;
                let mut copies = 0usize;
                for emitted in &alloc.blocks[0].insts {
                    if emitted.origin == regalloc::Origin::Copy {
                        copies += 1;
                    }
                    if let Op::Vector(Inst::Fma {
                        form,
                        dst,
                        src2,
                        src3,
                    }) = &emitted.inst
                    {
                        assert_eq!(*form, FmaForm::R132);
                        assert_eq!(
                            dst.number(),
                            src3.number(),
                            "x * x + c must read x in both dst and src3"
                        );
                        assert_ne!(
                            dst.number(),
                            src2.number(),
                            "c must remain intact in a separate register"
                        );
                        seen = true;
                    }
                    assert!(
                        !matches!(emitted.inst, Op::Vector(Inst::Mov { .. })),
                        "unexpected vector vmovaps copy for x * x + c"
                    );
                }
                assert!(seen, "expected an FMA instruction");
                assert_eq!(copies, 0);
            });
        }

        // 4. `x * y + x` where `y` dies and `x` stays live -> `vfmadd213ps`, zero copies.
        {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let (v_x, v_y, _unused) = make_inputs(&mut b, entry);
            let fma = B::lane(&mut b, LaneOp::MulAdd(v_x, v_y, v_x)).expect("x*y+x");
            let out = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, fma, v_x)).expect("sum");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let mut fma_forms = Vec::new();
                let mut copies = 0usize;
                for emitted in &alloc.blocks[0].insts {
                    if emitted.origin == regalloc::Origin::Copy {
                        copies += 1;
                    }
                    if let Op::Vector(Inst::Fma {
                        form,
                        dst,
                        src2,
                        src3,
                    }) = &emitted.inst
                    {
                        assert_eq!(*form, FmaForm::R213);
                        assert_eq!(src2.number(), src3.number());
                        assert_ne!(dst.number(), src2.number());
                        fma_forms.push(*form);
                    }
                    assert!(
                        !matches!(emitted.inst, Op::Vector(Inst::Mov { .. })),
                        "unexpected vector vmovaps copy for x * y + x"
                    );
                }
                assert_eq!(fma_forms, alloc::vec![FmaForm::R213]);
                assert_eq!(copies, 0);
            });
        }

        // 5. All three operands live after -> keeps `vfmadd231ps` and emits one copy.
        {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let (v_a, v_b, v_c) = make_inputs(&mut b, entry);
            let fma = B::lane(&mut b, LaneOp::MulAdd(v_a, v_b, v_c)).expect("fma");
            let ab = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, v_a, v_b)).expect("a+b");
            let abc = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, ab, v_c)).expect("a+b+c");
            let out = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, fma, abc)).expect("sum");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let mut fma_forms = Vec::new();
                let mut copies = 0usize;
                for emitted in &alloc.blocks[0].insts {
                    if emitted.origin == regalloc::Origin::Copy {
                        copies += 1;
                    }
                    if let Op::Vector(Inst::Fma { form, .. }) = &emitted.inst {
                        fma_forms.push(*form);
                    }
                }
                assert_eq!(fma_forms, alloc::vec![FmaForm::R231]);
                assert_eq!(copies, 1);
            });
        }
    }

    /// The same legal move wins only when the selected add is on port 1
    /// of the FMA's ordered reads (addend, first factor, second factor).
    #[test]
    fn local_operand_path_changes_the_allocated_fma() {
        use avx2::Avx2 as B;
        use x86_64::{Alu, FmaForm, Inst, Op};
        let run = |prices: &SearchModel, swap: bool| {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let [x, y] = [0, 1].map(|element| {
                B::lane(
                    &mut b,
                    LaneOp::Uniform {
                        base: entry.ctx,
                        element,
                    },
                )
                .expect("uniform")
            });
            let sum = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, x, y)).expect("sum");
            let (left, right) = if swap { (y, sum) } else { (sum, y) };
            let out = B::lane(&mut b, LaneOp::MulAdd(left, right, x)).expect("fma");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);
            let mut result = None;
            allocate_with_prices(b.finish(), prices, |allocated, _| {
                for emitted in &allocated.blocks[0].insts {
                    if let Op::Vector(Inst::Fma { form, .. }) = &emitted.inst {
                        assert!(result.replace(*form).is_none());
                    }
                }
            });
            result.expect("one FMA")
        };
        let stock = model_for::<B>();
        let focused = stock.clone().with_focus(|scope, probe| {
            if scope == "retie" && probe(&[1]) == Some(0x201_0000_0000 | Alu::Add as u64) {
                assert_eq!(probe(&[]), Some(0x205_0000_0000 | FmaForm::R231 as u64));
                assert_eq!(probe(&[1, 0]), probe(&[0]));
                assert!(probe(&[1, 1]).is_some());
                assert!(probe(&[1, 2]).is_none());
                assert!(probe(&[3]).is_none());
                return alloc::vec![(("allocation.retie", "reverse"), 8)];
            }
            Vec::new()
        });
        assert_eq!(run(stock, false), FmaForm::R231);
        assert_eq!(run(&focused, false), FmaForm::R213);
        assert_eq!(run(&focused, true), FmaForm::R231);
    }

    #[test]
    fn avx2_fma_reties_to_132_and_213_without_copy() {
        assert_x86_fma_retie::<avx2::Avx2>();
    }

    #[test]
    fn avx512_fma_reties_to_132_and_213_without_copy() {
        use x86_64::{FmaForm, Inst, Op};

        // `x * x + c` where `x` dies and `c` stays live on AVX-512 (`Lane::Vector`).
        let (mut b, entry) = build::Builder::<avx512::Avx512>::new();
        avx512::Avx512::enter(&mut b);
        let v_x = avx512::Avx512::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 0,
            },
        )
        .expect("x");
        let v_y = avx512::Avx512::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 1,
            },
        )
        .expect("y");
        let v_c = avx512::Avx512::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 2,
            },
        )
        .expect("c");
        // First FMA: `x * x + c` (`x` dies, `c` lives -> R132).
        let fma1 = avx512::Avx512::lane(&mut b, LaneOp::MulAdd(v_x, v_x, v_c)).expect("x*x+c");
        // Second FMA: `fma1 * y + c` (`y` dies, `fma1` and `c` live -> R213).
        let fma2 = avx512::Avx512::lane(&mut b, LaneOp::MulAdd(fma1, v_y, v_c)).expect("fma1*y+c");
        let sum1 =
            avx512::Avx512::lane(&mut b, LaneOp::Binary(BinaryOp::Add, fma1, fma2)).expect("sum1");
        let out =
            avx512::Avx512::lane(&mut b, LaneOp::Binary(BinaryOp::Add, sum1, v_c)).expect("out");
        let _ = avx512::Avx512::store(&mut b, entry.out, &[out], lanes_of::<avx512::Avx512>())
            .expect("store");
        avx512::Avx512::ret(&mut b);

        allocate_and_inspect(b.finish(), |alloc, _machine| {
            let mut fma_forms = Vec::new();
            let mut copies = 0usize;
            for emitted in &alloc.blocks[0].insts {
                if emitted.origin == regalloc::Origin::Copy {
                    copies += 1;
                }
                if let Op::Vector(Inst::Fma { form, .. }) = &emitted.inst {
                    fma_forms.push(*form);
                }
                assert!(
                    !matches!(emitted.inst, Op::Vector(Inst::Mov { .. })),
                    "unexpected EVEX vmovaps copy"
                );
            }
            assert_eq!(fma_forms, alloc::vec![FmaForm::R132, FmaForm::R213]);
            assert_eq!(copies, 0);
        });
    }

    /// Full-pipeline AVX2 codegen check for `x * x + c` where `x` dies and `c`
    /// stays live: emitted x86-64 machine code contains `vfmadd132ps` (0x98)
    /// and zero `vmovaps` (`C5 .. 28` / `C4 .. 28`) copies.
    #[test]
    fn avx2_end_to_end_x_squared_plus_c_emits_fma132_without_mov() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c3 = a.push_const(3.0);
        // `t = x + y` dies at `MulAdd(t, t, c)`, while `c = y * 3.0` stays live.
        let t = a.push_binary(OpKind::Add, x, y);
        let c = a.push_binary(OpKind::Mul, y, c3);
        let fma = a.push_ternary(OpKind::MulAdd, t, t, c);
        let root = a.push_binary(OpKind::Add, fma, c);

        let machine =
            machine_for::<avx2::Avx2>(a.term(root), LatticeShape::new([8, 1])).expect("AVX2 emit");
        let text_len: usize = machine
            .traffic
            .scopes
            .iter()
            .map(|s| s.bytes as usize)
            .sum();
        let text = &machine.code[..text_len];

        // Look for VEX 3-byte `C4 .. .. 98` (`vfmadd132ps`) and ensure no VEX `vmovaps` (`28`).
        let has_fma132 = text
            .windows(4)
            .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 2 && (w[2] & 0x03) == 1 && w[3] == 0x98);
        let has_vmovaps = text
            .windows(3)
            .any(|w| w[0] == 0xC5 && (w[1] & 0x03) == 0 && w[2] == 0x28)
            || text
                .windows(4)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 1 && (w[2] & 0x03) == 0 && w[3] == 0x28);
        assert!(
            has_fma132,
            "expected vfmadd132ps (0F38 66 98) in AVX2 text: {text:02x?}"
        );
        assert!(
            !has_vmovaps,
            "unexpected vmovaps copy in AVX2 text: {text:02x?}"
        );
    }

    /// Live AArch64/NEON allocator + JIT execution test: a mask reused across
    /// three blends exercises `BIT` (`if_false` dies), `BIF` (`if_true` dies),
    /// and `BSL` (`mask` dies) with zero vector `MOV` copies and bit-exact
    /// results across lanes.
    #[test]
    fn neon_select_reties_to_bit_and_bif_with_exact_jit_results() {
        // Build an IR DAG where `mask` and `shared` stay live across two blends,
        // and both dying arms depend on `X` so they live inside the column loop
        // rather than being hoisted to the row loop:
        //   mask   = X > 1.5
        //   shared = X + 10.0
        //   dead_f = (X + Y) * 3.0 (dies in b1 -> BIT!)
        //   dead_t = X * 5.0       (dies in b2 -> BIF!)
        //   b1     = select(mask, shared, dead_f)
        //   b2     = select(mask, dead_t, shared)
        //   b3     = select(mask, b1 + shared, b2 - shared)  (mask dies -> BSL!)
        //   root   = b3 * 7.0 + b1 * 2.0 + b2
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c_1_5 = a.push_const(1.5);
        let c_10 = a.push_const(10.0);
        let c_3 = a.push_const(3.0);
        let c_5 = a.push_const(5.0);
        let c_7 = a.push_const(7.0);
        let c_2 = a.push_const(2.0);

        let mask = a.push_binary(OpKind::Gt, x, c_1_5);
        let shared = a.push_binary(OpKind::Add, x, c_10);
        let xy = a.push_binary(OpKind::Add, x, y);
        let dead_f = a.push_binary(OpKind::Mul, xy, c_3);
        let dead_t = a.push_binary(OpKind::Mul, x, c_5);

        let b1 = a.push_ternary(OpKind::If, mask, shared, dead_f);
        let b2 = a.push_ternary(OpKind::If, mask, dead_t, shared);
        let b1_plus = a.push_binary(OpKind::Add, b1, shared);
        let b2_minus = a.push_binary(OpKind::Sub, b2, shared);
        let b3 = a.push_ternary(OpKind::If, mask, b1_plus, b2_minus);

        let t3 = a.push_binary(OpKind::Mul, b3, c_7);
        let t1 = a.push_binary(OpKind::Mul, b1, c_2);
        let s = a.push_binary(OpKind::Add, t3, t1);
        let root = a.push_binary(OpKind::Add, s, b2);

        let shape = LatticeShape::new([4, 1]);
        let machine = machine_for::<aarch64::Neon>(a.term(root), shape).expect("NEON emit");

        // Decode emitted AArch64 words in the text section and verify `BIT`,
        // `BIF`, and `BSL` all appear with ZERO vector `MOV` copies.
        let text_len: usize = machine
            .traffic
            .scopes
            .iter()
            .map(|s| s.bytes as usize)
            .sum();
        assert_eq!(text_len % 4, 0, "AArch64 text is 4-byte aligned");
        let words: Vec<u32> = machine.code[..text_len]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();

        const OP_MASK: u32 = 0xFFE0_FC00;
        let bsl_count = words
            .iter()
            .filter(|&&w| w & OP_MASK == 0x6E60_1C00)
            .count();
        let bit_count = words
            .iter()
            .filter(|&&w| w & OP_MASK == 0x6EA0_1C00)
            .count();
        let bif_count = words
            .iter()
            .filter(|&&w| w & OP_MASK == 0x6EE0_1C00)
            .count();
        let vec_mov_count = words
            .iter()
            .filter(|&&w| w & OP_MASK == 0x4EA0_1C00 && ((w >> 5) & 0x1F) == ((w >> 16) & 0x1F))
            .count();

        assert!(bit_count >= 1, "expected BIT in NEON code: {words:#010x?}");
        assert!(bif_count >= 1, "expected BIF in NEON code: {words:#010x?}");
        assert!(bsl_count >= 1, "expected BSL in NEON code: {words:#010x?}");
        assert_eq!(
            vec_mov_count, 0,
            "expected zero NEON vector MOV copies, found {vec_mov_count} in {words:#010x?}"
        );

        // Execute live on host (NEON on Apple Silicon, or host tier everywhere)
        // and verify bit-exact agreement across all-false, mixed, and all-true lanes.
        let compiled = compile(&a, root, batch()).expect("host JIT compile");
        let expected = |xv: f32, yv: f32| {
            let m = xv > 1.5;
            let sh = xv + 10.0;
            let b1 = if m { sh } else { (xv + yv) * 3.0 };
            let b2 = if m { xv * 5.0 } else { sh };
            let b3 = if m { b1 + sh } else { b2 - sh };
            b3 * 7.0 + b1 * 2.0 + b2
        };
        for (x0, y0) in [
            (-5.0f32, 2.25f32),
            (0.0, -3.5),
            (1.0, 4.0),
            (2.0, -1.75),
            (10.0, 0.5),
        ] {
            let got = eval_batch(&compiled.code, &[], &[], x0, y0);
            for (lane, &g) in got.iter().enumerate() {
                let want = expected(x0 + lane as f32, y0);
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "at x0={x0}, y0={y0}, lane={lane}: got {g} ({:#010x}), want {want} ({:#010x})",
                    g.to_bits(),
                    want.to_bits()
                );
            }
        }
    }

    /// NEON allocator-level check for `Select` re-tying, including the
    /// duplicate-arm edge case `select(mask, a, a)` where `a` dies and `mask`
    /// stays live.
    #[test]
    fn neon_select_retie_duplicate_arm_and_all_forms() {
        let (mut b, entry) = build::Builder::<aarch64::Neon>::new();
        aarch64::Neon::enter(&mut b);
        let mask = aarch64::Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 0,
            },
        )
        .expect("mask");
        let dup = aarch64::Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 1,
            },
        )
        .expect("dup");
        let keep = aarch64::Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 2,
            },
        )
        .expect("keep");
        let dead_f = aarch64::Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 3,
            },
        )
        .expect("dead_f");
        // `select(mask, dup, dup)`: `dup` dies, `mask` stays live -> `BIF` with `dst == src1`, 0 copies.
        let s1 = aarch64::Neon::lane(
            &mut b,
            LaneOp::Blend {
                cond: mask,
                if_true: dup,
                if_false: dup,
            },
        )
        .expect("s1");
        // `select(mask, keep, dead_f)`: `dead_f` dies, `mask` and `keep` live -> `BIT`, 0 copies.
        let s2 = aarch64::Neon::lane(
            &mut b,
            LaneOp::Blend {
                cond: mask,
                if_true: keep,
                if_false: dead_f,
            },
        )
        .expect("s2");
        // `select(mask, s1, s2)`: `mask` dies -> `BSL`, 0 copies.
        let s3 = aarch64::Neon::lane(
            &mut b,
            LaneOp::Blend {
                cond: mask,
                if_true: s1,
                if_false: s2,
            },
        )
        .expect("s3");
        let out =
            aarch64::Neon::lane(&mut b, LaneOp::Binary(BinaryOp::Add, s3, keep)).expect("out");
        let _ = aarch64::Neon::store(&mut b, entry.out, &[out], lanes_of::<aarch64::Neon>())
            .expect("store");
        aarch64::Neon::ret(&mut b);

        allocate_and_inspect(b.finish(), |alloc, _machine| {
            let mut forms = Vec::new();
            let mut copies = 0usize;
            for emitted in &alloc.blocks[0].insts {
                if emitted.origin == regalloc::Origin::Copy {
                    copies += 1;
                }
                if let aarch64::Inst::Select {
                    form,
                    dst,
                    src1,
                    src2,
                } = &emitted.inst
                {
                    if forms.is_empty() {
                        assert_eq!(
                            dst.number(),
                            src1.number(),
                            "duplicate arm select(mask, a, a) ties a to dst and reads a in src1"
                        );
                        assert_ne!(dst.number(), src2.number());
                    }
                    forms.push(*form);
                }
                assert!(
                    !matches!(emitted.inst, aarch64::Inst::Mov { .. }),
                    "unexpected NEON vector mov copy"
                );
            }
            assert_eq!(
                forms,
                alloc::vec![
                    aarch64::SelectForm::Bif,
                    aarch64::SelectForm::Bit,
                    aarch64::SelectForm::Bsl,
                ]
            );
            assert_eq!(copies, 0);
        });
    }

    #[test]
    fn x86_fnma_and_load_batch_indexed_encode_as_the_assembler_says() {
        use x86_64::{Evex, FmaForm, RegField, Vex};

        #[derive(Copy, Clone)]
        struct R(u8);
        impl RegField for R {
            fn field(self) -> u8 {
                self.0
            }
        }
        impl x86_64::ReadField for R {}
        impl x86_64::WriteField for R {}

        // VEX `vfnmadd{132,213,231}ps ymm0, ymm1, ymm2`
        assert_eq!(
            Vex::m0f38_66(FmaForm::R132.neg_opcode())
                .rrr(R(0), R(1), R(2))
                .as_bytes(),
            [0xc4, 0xe2, 0x75, 0x9c, 0xc2]
        );
        assert_eq!(
            Vex::m0f38_66(FmaForm::R213.neg_opcode())
                .rrr(R(0), R(1), R(2))
                .as_bytes(),
            [0xc4, 0xe2, 0x75, 0xac, 0xc2]
        );
        assert_eq!(
            Vex::m0f38_66(FmaForm::R231.neg_opcode())
                .rrr(R(0), R(1), R(2))
                .as_bytes(),
            [0xc4, 0xe2, 0x75, 0xbc, 0xc2]
        );
        // EVEX `vfnmadd{132,213,231}ps zmm17, zmm25, zmm9`
        assert_eq!(
            Evex::m0f38_66(FmaForm::R132.neg_opcode())
                .rrr(R(17), R(25), R(9))
                .as_bytes(),
            [0x62, 0xc2, 0x35, 0x40, 0x9c, 0xc9]
        );
        assert_eq!(
            Evex::m0f38_66(FmaForm::R213.neg_opcode())
                .rrr(R(17), R(25), R(9))
                .as_bytes(),
            [0x62, 0xc2, 0x35, 0x40, 0xac, 0xc9]
        );
        assert_eq!(
            Evex::m0f38_66(FmaForm::R231.neg_opcode())
                .rrr(R(17), R(25), R(9))
                .as_bytes(),
            [0x62, 0xc2, 0x35, 0x40, 0xbc, 0xc9]
        );
        // VEX `vmovups ymm0, [rax + rcx*4]` and EVEX `vmovups zmm17, [r9 + r10*4]`
        assert_eq!(
            Vex::m0f(0x10).rm_scaled4(R(0), R(0), R(1)).as_bytes(),
            [0xc5, 0xfc, 0x10, 0x04, 0x88]
        );
        assert_eq!(
            Evex::m0f(0x10).rm_scaled4(R(17), R(9), R(10)).as_bytes(),
            [0x62, 0x81, 0x7c, 0x48, 0x10, 0x0c, 0x91]
        );
    }

    #[test]
    fn avx2_and_avx512_fnma_retie_to_132_and_213_without_copy() {
        use x86_64::{FmaForm, Inst, Op};

        fn check<B: x86_64::X86>() {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let [v_x, v_y, v_c] = [0, 1, 2].map(|element| {
                B::lane(
                    &mut b,
                    LaneOp::Uniform {
                        base: entry.ctx,
                        element,
                    },
                )
                .expect("uniform")
            });
            // `c - x * x` (`x` dies, `c` stays live -> R132).
            let fnma1 = B::lane(&mut b, LaneOp::NegMulAdd(v_x, v_x, v_c)).expect("c-x*x");
            // `c - fnma1 * y` (`y` dies, `fnma1` and `c` stay live -> R213).
            let fnma2 = B::lane(&mut b, LaneOp::NegMulAdd(fnma1, v_y, v_c)).expect("c-fnma1*y");
            let sum1 = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, fnma1, fnma2)).expect("sum1");
            let out = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, sum1, v_c)).expect("out");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let mut forms = Vec::new();
                let mut copies = 0usize;
                for emitted in &alloc.blocks[0].insts {
                    if emitted.origin == regalloc::Origin::Copy {
                        copies += 1;
                    }
                    if let Op::Vector(Inst::Fnma { form, .. }) = &emitted.inst {
                        forms.push(*form);
                    }
                    assert!(
                        !matches!(emitted.inst, Op::Vector(Inst::Mov { .. })),
                        "unexpected vector vmovaps copy for NegMulAdd"
                    );
                }
                assert_eq!(forms, alloc::vec![FmaForm::R132, FmaForm::R213]);
                assert_eq!(copies, 0);
            });
        }

        check::<avx2::Avx2>();
        check::<avx512::Avx512>();
    }

    #[test]
    fn load_contiguous_emits_single_vector_load_on_all_native_isas_and_executes_exact() {
        use crate::pass::Pass;
        use crate::program::ScheduledOp;
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};

        // 1. Verify AVX2 and AVX-512 emit `Inst::LoadBatchIndexed` (and zero `Gather`).
        fn check_x86<B: x86_64::X86>() {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let idx = B::lane(&mut b, LaneOp::Lanes).expect("lanes");
            let loaded = B::lane(
                &mut b,
                LaneOp::LoadContiguous {
                    base: entry.ctx,
                    index: idx,
                },
            )
            .expect("load_contiguous");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[loaded], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let has_load = alloc.blocks[0].insts.iter().any(|e| {
                    matches!(
                        e.inst,
                        x86_64::Op::Vector(x86_64::Inst::LoadBatchIndexed { .. })
                    )
                });
                assert!(
                    has_load,
                    "expected Inst::LoadBatchIndexed for LoadContiguous"
                );
            });
        }
        check_x86::<avx2::Avx2>();
        check_x86::<avx512::Avx512>();

        // 2. Verify NEON emits `AddLsl2` + `LdrQ` (and zero scalar `LdrSIndexed`).
        {
            let (mut b, entry) = build::Builder::<aarch64::Neon>::new();
            aarch64::Neon::enter(&mut b);
            let idx = aarch64::Neon::lane(&mut b, LaneOp::Lanes).expect("lanes");
            let loaded = aarch64::Neon::lane(
                &mut b,
                LaneOp::LoadContiguous {
                    base: entry.ctx,
                    index: idx,
                },
            )
            .expect("load_contiguous");
            let _ = aarch64::Neon::store(&mut b, entry.out, &[loaded], lanes_of::<aarch64::Neon>())
                .expect("store");
            aarch64::Neon::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let insts = &alloc.blocks[0].insts;
                assert!(
                    insts
                        .iter()
                        .any(|e| matches!(e.inst, aarch64::Inst::AddLsl2 { .. }))
                );
                assert!(
                    insts
                        .iter()
                        .any(|e| matches!(e.inst, aarch64::Inst::LdrQ { .. }))
                );
                assert!(
                    !insts
                        .iter()
                        .any(|e| matches!(e.inst, aarch64::Inst::LdrSIndexed { .. }))
                );
            });
        }

        // 3. End-to-end host execution of a real 2D `OpKind::Gather(buf, X, Y)`
        //    compiled through the full `schedule_for_batches` pipeline with a
        //    grid-bound pixel-center origin `[0.5, 0.5]` over a `16 x 2` lattice.
        let target = crate::isa::target();
        let lanes = (vector_bytes(target.isa()) / core::mem::size_of::<f32>()) as u32;
        let extent = [16u32, 2];
        let table: alloc::vec::Vec<f32> = (0..32).map(|i| 100.0 + i as f32 * 0.25).collect();

        let mut arena = ExprArena::new();
        let buf_id = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: extent[0],
            height: extent[1],
        });
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let root = arena.push_gather(buf_id, x, y);

        let origin = [0.5f32, 0.5];
        let scoped = crate::schedule::schedule_for_batches(
            crate::program::half::Grid {
                shape: LatticeShape::new(extent),
                origin: Some(origin),
            },
            lanes,
            native_schedule(target),
            crate::program::Batches::Independent(target.search_model()),
        )
        .run(arena.term(root))
        .expect("schedule grid Gather");
        let has_contiguous = scoped
            .body
            .schedule
            .iter()
            .any(|d| matches!(d.op, ScheduledOp::LoadContiguous(..)))
            || scoped.folds.iter().any(|f| {
                f.schedule
                    .iter()
                    .any(|d| matches!(d.op, ScheduledOp::LoadContiguous(..)))
            });
        assert!(
            has_contiguous,
            "expected ScheduledOp::LoadContiguous in grid-scheduled Gather"
        );

        struct Ready;
        impl Pass for Ready {
            type Input = crate::program::ScopedSchedule<crate::program::Flow>;
            type Output = Self::Input;
            fn run(self, s: Self::Input) -> Result<Self::Output, CompileError> {
                Ok(s)
            }
        }

        let machine = machine(target, |_, _| Ready, scoped, target.search_model())
            .expect("emit LoadContiguous");
        let loaded = machine.load().expect("load executable");
        let mut out = alloc::vec![f32::NAN; 32];
        let tables = [table.as_ptr()];
        unsafe {
            loaded.code.call_tables(
                CallContext {
                    tables: tables.as_ptr(),
                    uniforms: core::ptr::null(),
                    origin: origin.as_ptr(),
                },
                out.as_mut_ptr(),
                16,
            );
        }
        for i in 0..32 {
            assert_eq!(
                out[i].to_bits(),
                table[i].to_bits(),
                "index {i}: got {}, want {}",
                out[i],
                table[i]
            );
        }
    }

    /// AVX-512 `vpternlogd` (`Extra::Blend`) re-ties across all three
    /// `BlendForm` truth tables (`0xCA` mask, `0xE2` if_true, `0xB8` if_false)
    /// without vector copies, including duplicate-arm `select(mask, a, a)` and
    /// the all-three-live fallback.
    #[test]
    fn avx512_vpternlogd_blend_reties_to_true_and_false_without_copy() {
        use avx512::{Avx512 as B, BlendForm, Extra};
        use x86_64::{Inst, Op};

        let make_inputs = |b: &mut build::Builder<B>, entry: Entry| {
            [0, 1, 2, 3].map(|element| {
                B::lane(
                    b,
                    LaneOp::Uniform {
                        base: entry.ctx,
                        element,
                    },
                )
                .expect("uniform")
            })
        };

        // 1. Duplicate arm `select(mask, dup, dup)` (`dup` dies -> True, dst == src3),
        //    `select(mask, keep, dead_f)` (`dead_f` dies -> False),
        //    `select(mask, s1, s2)` (`mask` dies -> Mask), all with 0 copies.
        {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let [mask, dup, keep, dead_f] = make_inputs(&mut b, entry);
            let s1 = B::lane(
                &mut b,
                LaneOp::Blend {
                    cond: mask,
                    if_true: dup,
                    if_false: dup,
                },
            )
            .expect("s1");
            let s2 = B::lane(
                &mut b,
                LaneOp::Blend {
                    cond: mask,
                    if_true: keep,
                    if_false: dead_f,
                },
            )
            .expect("s2");
            let s3 = B::lane(
                &mut b,
                LaneOp::Blend {
                    cond: mask,
                    if_true: s1,
                    if_false: s2,
                },
            )
            .expect("s3");
            let out = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, s3, keep)).expect("out");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let mut forms = Vec::new();
                let mut copies = 0usize;
                for emitted in &alloc.blocks[0].insts {
                    if emitted.origin == regalloc::Origin::Copy {
                        copies += 1;
                    }
                    if let Op::Vector(Inst::Extra(Extra::Blend {
                        form,
                        dst,
                        src2,
                        src3,
                    })) = &emitted.inst
                    {
                        if forms.is_empty() {
                            assert_eq!(
                                dst.number(),
                                src3.number(),
                                "duplicate arm select(mask, a, a) ties a to dst and reads a in src3"
                            );
                            assert_ne!(dst.number(), src2.number());
                        }
                        forms.push(*form);
                    }
                    assert!(
                        !matches!(emitted.inst, Op::Vector(Inst::Mov { .. })),
                        "unexpected EVEX vmovaps copy on vpternlogd blend"
                    );
                }
                assert_eq!(
                    forms,
                    alloc::vec![BlendForm::True, BlendForm::False, BlendForm::Mask]
                );
                assert_eq!(copies, 0);
            });
        }

        // 2. All three operands live after -> keeps `BlendForm::Mask` with 1 copy.
        {
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let [mask, t, f, _] = make_inputs(&mut b, entry);
            let s = B::lane(
                &mut b,
                LaneOp::Blend {
                    cond: mask,
                    if_true: t,
                    if_false: f,
                },
            )
            .expect("s");
            let mt = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, mask, t)).expect("m+t");
            let mtf = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, mt, f)).expect("m+t+f");
            let out = B::lane(&mut b, LaneOp::Binary(BinaryOp::Add, s, mtf)).expect("out");
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[out], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);

            allocate_and_inspect(b.finish(), |alloc, _machine| {
                let mut forms = Vec::new();
                let mut copies = 0usize;
                for emitted in &alloc.blocks[0].insts {
                    if emitted.origin == regalloc::Origin::Copy {
                        copies += 1;
                    }
                    if let Op::Vector(Inst::Extra(Extra::Blend { form, .. })) = &emitted.inst {
                        forms.push(*form);
                    }
                }
                assert_eq!(forms, alloc::vec![BlendForm::Mask]);
                assert_eq!(copies, 1);
            });
        }
    }

    /// Commutative x86-64 `Gp::Add` and `Gp::Imul` re-tie to `src` when `dst`
    /// stays live and `src` dies, eliminating `mov` copies across both x86
    /// tiers (`Avx2` and `Avx512`).
    #[test]
    fn x86_gp_add_and_imul_retie_to_dying_src_without_copy() {
        fn check_tier<B: x86_64::X86>() {
            use x86_64::{Gp, Op};

            // 1. `Imul(row, pitch)` where `row` stays live and `pitch` dies,
            //    followed by `Add(row, prod)` where `row` stays live and `prod`
            //    dies -> both re-tie to their dying `src`, 0 `Gp::MovInt` copies!
            {
                let (mut b, entry) = build::Builder::<B>::new();
                B::enter(&mut b);
                let row = B::index(&mut b, 7);
                let (t_imul, f1) = (b.tie(row), b.def());
                let prod = t_imul.write();
                b.push(Op::General(Gp::Imul {
                    dst: t_imul,
                    src: entry.pitch,
                    flags: f1,
                }));
                let (t_add, f2) = (b.tie(row), b.def());
                let sum = t_add.write();
                b.push(Op::General(Gp::Add {
                    dst: t_add,
                    src: prod,
                    flags: f2,
                }));
                // Keep `row` live past both `Imul` and `Add`.
                let (t_final, f3) = (b.tie(sum), b.def());
                let final_idx = t_final.write();
                b.push(Op::General(Gp::Add {
                    dst: t_final,
                    src: row,
                    flags: f3,
                }));
                let coord = B::coordinate(&mut b, final_idx);
                let _ = <B as IsaBackend>::store(&mut b, entry.out, &[coord], lanes_of::<B>())
                    .expect("store");
                B::ret(&mut b);

                allocate_and_inspect(b.finish(), |alloc, _machine| {
                    let mut copies = 0usize;
                    let mut imuls = 0usize;
                    let mut adds = 0usize;
                    for emitted in &alloc.blocks[0].insts {
                        if emitted.origin == regalloc::Origin::Copy {
                            copies += 1;
                        }
                        match &emitted.inst {
                            Op::General(Gp::Imul { .. }) => imuls += 1,
                            Op::General(Gp::Add { .. }) => adds += 1,
                            Op::General(Gp::MovInt { .. }) => {
                                panic!("unexpected Gp::MovInt copy when src dies")
                            }
                            _ => {}
                        }
                    }
                    assert_eq!(imuls, 1);
                    assert_eq!(adds, 2);
                    assert_eq!(copies, 0);
                });
            }

            // 2. Both operands live after `Imul(row, pitch)` -> 1 copy.
            {
                let (mut b, entry) = build::Builder::<B>::new();
                B::enter(&mut b);
                let row = B::index(&mut b, 7);
                let (t_imul, f1) = (b.tie(row), b.def());
                let prod = t_imul.write();
                b.push(Op::General(Gp::Imul {
                    dst: t_imul,
                    src: entry.pitch,
                    flags: f1,
                }));
                let (t_a1, f2) = (b.tie(prod), b.def());
                let s1 = t_a1.write();
                b.push(Op::General(Gp::Add {
                    dst: t_a1,
                    src: row,
                    flags: f2,
                }));
                let (t_a2, f3) = (b.tie(s1), b.def());
                let s2 = t_a2.write();
                b.push(Op::General(Gp::Add {
                    dst: t_a2,
                    src: entry.pitch,
                    flags: f3,
                }));
                let coord = B::coordinate(&mut b, s2);
                let _ = <B as IsaBackend>::store(&mut b, entry.out, &[coord], lanes_of::<B>())
                    .expect("store");
                B::ret(&mut b);

                allocate_and_inspect(b.finish(), |alloc, _machine| {
                    let copies = alloc.blocks[0]
                        .insts
                        .iter()
                        .filter(|e| e.origin == regalloc::Origin::Copy)
                        .count();
                    assert_eq!(copies, 1);
                });
            }
        }

        check_tier::<avx2::Avx2>();
        check_tier::<avx512::Avx512>();
    }

    /// Standalone NEON (`Neon::STANDALONE_FILE`) prefers volatile registers
    /// `v0..v7, v16..v31` first, paying zero `STP D`/`STR D`/`LDP D`/`LDR D`
    /// overhead at `<= 24` simultaneous vectors, then lazily saves and restores
    /// ONLY the exact touched subset of `d8..d15` across odd, paired, and full
    /// counts (`25`, `26`, `27`, `32`) with zero vector spills, while
    /// `Neon::FILE` (`Link::Definition`) remains strictly volatile-only.
    #[test]
    fn neon_standalone_lazily_saves_only_touched_d8_through_d15() {
        use aarch64::Neon;

        let build_live_vectors = |n: usize| {
            let (mut b, entry) = build::Builder::<Neon>::new();
            Neon::enter(&mut b);
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                vals.push(
                    Neon::lane(
                        &mut b,
                        LaneOp::Uniform {
                            base: entry.ctx,
                            element: i as u64,
                        },
                    )
                    .expect("uniform"),
                );
            }
            // Fold all `n` values so all `n` are live simultaneously before the
            // first reduction step.
            let mut acc = vals[0];
            for &v in &vals[1..] {
                acc = Neon::lane(&mut b, LaneOp::Binary(BinaryOp::Add, acc, v)).expect("add");
            }
            let _ = Neon::store(&mut b, entry.out, &[acc], lanes_of::<Neon>()).expect("store");
            Neon::ret(&mut b);
            b.finish()
        };

        let text_words = |machine: &Machine| -> Vec<u32> {
            let text_len: usize = machine
                .traffic
                .scopes
                .iter()
                .map(|s| s.bytes as usize)
                .sum();
            machine.code[..text_len]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect()
        };

        let is_d_save =
            |w: u32| (w & 0xFFC0_03E0) == 0x6D00_03E0 || (w & 0xFFC0_03E0) == 0xFD00_03E0;
        let is_d_restore =
            |w: u32| (w & 0xFFC0_03E0) == 0x6D40_03E0 || (w & 0xFFC0_03E0) == 0xFD40_03E0;

        // 24 simultaneous vectors: fits entirely in volatile v0..v7, v16..v31.
        allocate_with_file(
            build_live_vectors(24),
            Neon::STANDALONE_FILE,
            model_for::<Neon>(),
            |alloc, machine| {
                assert_eq!(alloc.writes[FileId::Vector as usize] & 0xFF00, 0);
                assert_eq!(machine.traffic.body().stores, 0);
                assert_eq!(machine.traffic.body().loads, 0);
                let words = text_words(machine);
                assert!(!words.iter().any(|&w| is_d_save(w) || is_d_restore(w)));
            },
        );

        // 25 simultaneous vectors: touches ONLY v8 -> `str d8, [sp]` / `ldr d8, [sp]`.
        allocate_with_file(
            build_live_vectors(25),
            Neon::STANDALONE_FILE,
            model_for::<Neon>(),
            |alloc, machine| {
                assert_eq!(alloc.writes[FileId::Vector as usize] & 0xFF00, 1 << 8);
                assert_eq!(machine.traffic.body().stores, 0);
                assert_eq!(machine.traffic.body().loads, 0);
                let words = text_words(machine);
                let saves: Vec<u32> = words.iter().copied().filter(|&w| is_d_save(w)).collect();
                let restores: Vec<u32> =
                    words.iter().copied().filter(|&w| is_d_restore(w)).collect();
                assert_eq!(saves, alloc::vec![0xfd00_03e8]);
                assert_eq!(restores, alloc::vec![0xfd40_03e8]);
            },
        );

        // 26 simultaneous vectors: touches v8, v9 -> `stp d8, d9, [sp]` / `ldp d8, d9, [sp]`.
        allocate_with_file(
            build_live_vectors(26),
            Neon::STANDALONE_FILE,
            model_for::<Neon>(),
            |alloc, machine| {
                assert_eq!(
                    alloc.writes[FileId::Vector as usize] & 0xFF00,
                    (1 << 8) | (1 << 9)
                );
                assert_eq!(machine.traffic.body().stores, 0);
                assert_eq!(machine.traffic.body().loads, 0);
                let words = text_words(machine);
                let saves: Vec<u32> = words.iter().copied().filter(|&w| is_d_save(w)).collect();
                let restores: Vec<u32> =
                    words.iter().copied().filter(|&w| is_d_restore(w)).collect();
                assert_eq!(saves, alloc::vec![0x6d00_27e8]);
                assert_eq!(restores, alloc::vec![0x6d40_27e8]);
            },
        );

        // 27 simultaneous vectors: touches v8, v9, v10 -> `stp d8, d9` + `str d10, [sp, #16]`.
        allocate_with_file(
            build_live_vectors(27),
            Neon::STANDALONE_FILE,
            model_for::<Neon>(),
            |alloc, machine| {
                assert_eq!(
                    alloc.writes[FileId::Vector as usize] & 0xFF00,
                    (1 << 8) | (1 << 9) | (1 << 10)
                );
                assert_eq!(machine.traffic.body().stores, 0);
                assert_eq!(machine.traffic.body().loads, 0);
                let words = text_words(machine);
                let saves: Vec<u32> = words.iter().copied().filter(|&w| is_d_save(w)).collect();
                let restores: Vec<u32> =
                    words.iter().copied().filter(|&w| is_d_restore(w)).collect();
                assert_eq!(saves, alloc::vec![0x6d00_27e8, 0xfd00_0bea]);
                assert_eq!(restores, alloc::vec![0x6d40_27e8, 0xfd40_0bea]);
            },
        );

        // 32 simultaneous vectors: touches all v8..v15 -> 4 paired `stp d`/`ldp d`, 0 spills.
        allocate_with_file(
            build_live_vectors(32),
            Neon::STANDALONE_FILE,
            model_for::<Neon>(),
            |alloc, machine| {
                assert_eq!(alloc.writes[FileId::Vector as usize] & 0xFF00, 0xFF00);
                assert_eq!(machine.traffic.body().stores, 0);
                assert_eq!(machine.traffic.body().loads, 0);
                let words = text_words(machine);
                let saves: Vec<u32> = words.iter().copied().filter(|&w| is_d_save(w)).collect();
                let restores: Vec<u32> =
                    words.iter().copied().filter(|&w| is_d_restore(w)).collect();
                assert_eq!(
                    saves,
                    alloc::vec![0x6d00_27e8, 0x6d01_2fea, 0x6d02_37ec, 0x6d03_3fee]
                );
                assert_eq!(
                    restores,
                    alloc::vec![0x6d40_27e8, 0x6d41_2fea, 0x6d42_37ec, 0x6d43_3fee]
                );
            },
        );

        // Leaf `Neon::FILE` (`Link::Definition`) at 26 vectors stays strictly volatile-only.
        allocate_with_file(
            build_live_vectors(26),
            Neon::FILE,
            model_for::<Neon>(),
            |alloc, machine| {
                assert_eq!(alloc.writes[FileId::Vector as usize] & 0xFF00, 0);
                assert!(
                    machine.traffic.body().stores > 0,
                    "volatile-only leaf must spill past 24 regs"
                );
                let words = text_words(machine);
                assert!(!words.iter().any(|&w| is_d_save(w) || is_d_restore(w)));
            },
        );
    }

    #[test]
    fn six_siblings_fuse_to_one_loop_on_every_native_tier() {
        use pixelflow_ir::Kernel;
        use pixelflow_ir::fold::Monoid;

        let lo = Kernel::constant(0.0);
        let hi = Kernel::constant(8.0);
        let x = Kernel::x();
        let y = Kernel::y();
        let mut kernel: Option<Kernel> = None;
        for i in 0..6 {
            let scale = Kernel::constant((i + 1) as f32);
            let offset = Kernel::constant((i as f32) * 0.37);
            let red = Kernel::over_values(Monoid::SUM, &lo, &hi, |k| {
                k.mul(&scale).add(&x).add(&y).add(&offset).sin()
            });
            kernel = Some(match kernel {
                Some(acc) => acc.add(&red),
                None => red,
            });
        }
        let kernel = kernel.unwrap();
        let shape = LatticeShape::new([16, 16]);
        let mut search = pixelflow_search::runtime::RowSearch::for_kernel(&kernel, shape)
            .with_oracle(crate::linker::LinkRegistry::global());

        for isa in Isa::ALL {
            let (machine, _) = crate::pipeline::rows_machine(
                isa.guaranteed(),
                &mut search,
                &kernel.link_signature().expanded,
            )
            .unwrap_or_else(|e| panic!("rows_machine failed on {}: {e:?}", isa.name()));
            // 3 lattice scaffold scopes (body, row fold, column fold) + 1 fused reduction loop.
            let reduction_loops = machine.traffic.scopes.len().saturating_sub(3);
            assert_eq!(
                reduction_loops,
                1,
                "6 co-ranging siblings on {} must emit 1 native reduction loop, got {reduction_loops}",
                isa.name()
            );
        }
    }

    /// Instruction selection for x86-64 `coordinate` must emit `Inst::Zero`
    /// and wire it into `Inst::IndexScalar.merge`, so `LinearScan` places
    /// full-width `vxorps` immediately before `vcvtsi2ss` on both `Avx2` and
    /// `Avx512` (including in a real 2D sweep loop), breaking the false
    /// register dependency without requiring AVX-512VL.
    #[test]
    fn x86_coordinate_zeroes_merge_operand_in_instruction_selection() {
        use crate::emit::x86_64::{Inst, Op, X86};
        use crate::program::{Layout, Nest, Own};
        use pixelflow_ir::{Kernel, LatticeShape};

        fn check_backend<B: X86>() {
            // 1. Direct instruction selection check: `B::coordinate` itself
            // emits `Inst::Zero` feeding `Inst::IndexScalar.merge`.
            let (mut b, entry) = build::Builder::<B>::new();
            B::enter(&mut b);
            let idx = B::index(&mut b, 7);
            let coord = B::coordinate(&mut b, idx);
            let _ = <B as IsaBackend>::store(&mut b, entry.out, &[coord], lanes_of::<B>())
                .expect("store");
            B::ret(&mut b);
            let function = b.finish();

            let selected_insts = &function.blocks[0].insts;
            let zero_idx = selected_insts
                .iter()
                .position(|p| matches!(p.inst, Op::Vector(Inst::Zero { .. })))
                .expect("instruction selection must emit Inst::Zero for coordinate");
            let index_idx = selected_insts
                .iter()
                .position(|p| matches!(p.inst, Op::Vector(Inst::IndexScalar { .. })))
                .expect("instruction selection must emit Inst::IndexScalar for coordinate");
            assert_eq!(
                index_idx,
                zero_idx + 1,
                "Inst::Zero must immediately precede Inst::IndexScalar in selected IR"
            );
            let zero_val = match &selected_insts[zero_idx].inst {
                Op::Vector(Inst::Zero { dst }) => dst.value(),
                _ => unreachable!(),
            };
            let merge_val = match &selected_insts[index_idx].inst {
                Op::Vector(Inst::IndexScalar { merge, .. }) => *merge,
                _ => unreachable!(),
            };
            assert_eq!(
                merge_val.name(),
                zero_val.name(),
                "Inst::IndexScalar.merge must read the Inst::Zero value"
            );

            // 2. Register allocation + assembly check on the direct function.
            allocate_and_inspect(function, |alloc, _machine| {
                let mut seen = 0usize;
                for block in &alloc.blocks {
                    for pair in block.insts.windows(2) {
                        if let Op::Vector(Inst::IndexScalar { merge, .. }) = &pair[1].inst {
                            seen += 1;
                            let Op::Vector(Inst::Zero { dst: zero_dst }) = &pair[0].inst else {
                                panic!("expected Inst::Zero immediately before Inst::IndexScalar");
                            };
                            assert_eq!(
                                zero_dst.number(),
                                merge.number(),
                                "vxorps must zero the exact merge register read by vcvtsi2ss"
                            );
                        }
                    }
                }
                assert_eq!(seen, 1);
            });

            // 3. End-to-end 2D sweep loop check: every `IndexScalar` in the
            // compiled kernel (including inside the inner column loop) must be
            // immediately preceded by `Inst::Zero` targeting its `merge` reg.
            let kernel = Kernel::x().add(&Kernel::y());
            let shape = LatticeShape::new([64, 8]);
            let lowered = crate::schedule::legalization(shape, lanes_of::<B>(), B::NATIVE)
                .then(crate::schedule::Lower(crate::program::XorLayout::Rows))
                .run(kernel.term())
                .expect("legalize");
            let selected = Nest
                .then(Own)
                .then(Layout)
                .then(crate::selection::Select(select::Native::<B, _>::new(
                    model_for::<B>(),
                )))
                .run(lowered)
                .expect("select");
            allocate_and_inspect(selected, |alloc, _machine| {
                let mut seen = 0usize;
                for block in &alloc.blocks {
                    for (i, emitted) in block.insts.iter().enumerate() {
                        if let Op::Vector(Inst::IndexScalar { merge, .. }) = &emitted.inst {
                            seen += 1;
                            assert!(i > 0, "Inst::IndexScalar cannot be first in block");
                            let Op::Vector(Inst::Zero { dst: zero_dst }) = &block.insts[i - 1].inst
                            else {
                                panic!(
                                    "expected Inst::Zero immediately before Inst::IndexScalar in sweep kernel"
                                );
                            };
                            assert_eq!(
                                zero_dst.number(),
                                merge.number(),
                                "vxorps must zero the exact merge register read by vcvtsi2ss"
                            );
                        }
                    }
                }
                assert!(
                    seen >= 2,
                    "expected both X and Y coordinates to emit IndexScalar, saw {seen}"
                );
            });
        }

        check_backend::<avx2::Avx2>();
        check_backend::<avx512::Avx512>();
    }
}
