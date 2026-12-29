//! ARM64/NEON instruction encoding.
//!
//! [`Inst`] is one arm per instruction, with named operand fields; the free
//! functions here are the small fixed sequences compound operations are built
//! from.
//!
//! [`Neon`] is the machine the compiler targets: it selects [`Inst`]s over
//! values and leaves the registers to the allocator.

pub(super) mod projections;
use super::asm::Encoding;
use super::build::{Builder, Def, Spiller};
use super::regalloc::resource::{FrameBytes, FrameSlot, Reg};
use super::register_file::{EntryRegisters, Members, RegisterFile};
use super::{
    Bound, Cell, Class, ClassId, Edges, Entry, File, FrameSize, GeneralFile, IfArm, Integer,
    IsaBackend, Label, LaneOp, Operand, Patch, Pointer, Rebind, Reread, STACK_PAGE, Selected,
    Stage, Target, Test, Value, ValueName, Vector, frame_bytes, slot_disp,
};
use crate::error::CompileError;
use crate::program::{BinaryOp, CompareOp, ShiftOp, UnaryOp, UseKind};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use pixelflow_ir::kind::{OpKind, OpSet};

mod table;
pub(super) use table::SelectForm;
use table::*;

// =============================================================================
// Instruction Encoding Helpers
// =============================================================================

/// An A64 instruction is one 32-bit word, and a branch displacement counts
/// them.
const WORD_BYTES: usize = 4;

/// `Rd`: the destination field, at bit 0. This and the three below take the
/// token an operand borrows from the allocator's lease (an `In`, `Out` or
/// `InOut`, which is the register it derefs to), and are where a register
/// number becomes bits: the only readers of one in this file.
fn rd<B: IsaBackend, F: File>(reg: &Reg<B, F>) -> u32 {
    u32::from(reg.number()) & 0x1F
}

/// `Rn`: the first source or base field, at bit 5.
fn rn<B: IsaBackend, F: File>(reg: &Reg<B, F>) -> u32 {
    rd(reg) << 5
}

/// `Rm`: the second source field, at bit 16.
fn rm<B: IsaBackend, F: File>(reg: &Reg<B, F>) -> u32 {
    rd(reg) << 16
}

/// `Ra`/`Rt2`: the third register field, at bit 10 (the addend of `madd` or
/// the second register of `stp`/`ldp`).
fn ra<B: IsaBackend, F: File>(reg: &Reg<B, F>) -> u32 {
    rd(reg) << 10
}

/// Register 31 in `Rn`, as `sp`: the stack pointer is the frame's and in no
/// file, and it reaches a word as this field alone, in the frame transfers
/// (`SpillQ`, `ReloadQ`, `SpillPtr`, ...), [`Inst::AddSpHi`], the probe's store
/// and the entry's and exit's `sub`/`add`.
const SP_RN: u32 = 31 << 5;
/// Register 31 in `Rd`, as `sp`: the destination of `add`/`sub sp, sp, #imm`.
const SP_RD: u32 = 31;
/// Register 31 in `Rn`, as `xzr`: the zero register that makes `orr` a `mov`
/// and `orn` a `mvn`. It shares its number with `sp`; which one a field means
/// is the instruction's.
const XZR_RN: u32 = 31 << 5;
/// Register 31 in `Rt`, as `xzr`: the zero the probe stores.
const XZR_RT: u32 = 31;

/// The `imm5` of a 32-bit lane: the lane number above a `100` size marker.
///
/// # Panics
///
/// If `lane` is not one of a 128-bit register's four. A lane of 4 carries out
/// of `imm5` into bit 21 and encodes a different instruction. Emission is
/// compile time, so the check costs no render.
fn imm5_lane(lane: u8) -> u32 {
    assert!(
        lane < 4,
        "Vn.S[{lane}]: a 128-bit register has four 32-bit lanes"
    );
    ((lane as u32) << 3) | 0b100
}

// =============================================================================
// First-Class AArch64 Instructions
// =============================================================================

/// A concrete ARM64 instruction.
///
/// Generic over what its operands are ([`Stage`]); a field is declared by the
/// class of what it holds and by what the instruction does to it, so
/// `ldr s`'s index is an `Integer` and its base a `Pointer`. Every
/// instruction is one 32-bit word, except [`Inst::Index`] (one or two),
/// [`Inst::Repeat`] (three), [`Inst::Coordinate`], [`Inst::CbzFar`],
/// [`Inst::AdrpAdd`] and [`Inst::ProbePage`], which are two, and the frame's
/// [`Inst::Enter`] (a [`Inst::ProbePage`] per page past the first, then at most
/// one sub) and [`Inst::Ret`] (at most two adds, then `ret`). A displacement
/// past the scaled immediate is added into a value the allocator places,
/// before the instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Inst<S: Stage> {
    /// The scan supplies the live-through set after binding the result.
    Call {
        live: Option<super::RegisterMask>,
        dst: S::Write<Vector>,
        ctx: S::Read<Pointer>,
        x: S::Read<Vector>,
        y: S::Read<Vector>,
        symbol: u64,
    },
    Argument {
        dst: S::Write<Vector>,
        base: S::Read<Pointer>,
        axis: u8,
    },
    /// `op dst.4s, a.4s, b.4s`
    Alu {
        op: Alu,
        dst: S::Write<Vector>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `fmla acc.4s, a.4s, b.4s`: `acc += a·b`, one rounding.
    Fmla {
        acc: S::Tie<Vector>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `fmls acc.4s, a.4s, b.4s`: `acc -= a·b`, one rounding.
    Fmls {
        acc: S::Tie<Vector>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `sdot acc.4s, a.16b, b.16b`: signed 4-byte dot product accumulate (`FEAT_DotProd`).
    Sdot {
        acc: S::Tie<Vector>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `udot acc.4s, a.16b, b.16b`: unsigned 4-byte dot product accumulate (`FEAT_DotProd`).
    Udot {
        acc: S::Tie<Vector>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `fmul dst.4s, a.4s, table.s[lane]`: multiply by one lane of a packed
    /// 4-scalar constant vector.
    FmulElem {
        dst: S::Write<Vector>,
        a: S::Read<Vector>,
        table: S::Read<Vector>,
        lane: ElemLane,
    },
    /// `fmla acc.4s, a.4s, table.s[lane]`: `acc += a * table.s[lane]`, one
    /// rounding.
    FmlaElem {
        acc: S::Tie<Vector>,
        a: S::Read<Vector>,
        table: S::Read<Vector>,
        lane: ElemLane,
    },
    /// `fmls acc.4s, a.4s, table.s[lane]`: `acc -= a * table.s[lane]`, one
    /// rounding.
    FmlsElem {
        acc: S::Tie<Vector>,
        a: S::Read<Vector>,
        table: S::Read<Vector>,
        lane: ElemLane,
    },
    /// `op dst.4s, src.4s`
    Unary {
        op: Lanewise,
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `bsl`/`bit`/`bif dst.16b, src1.16b, src2.16b`: bitwise select
    /// `(mask & if_true) | (!mask & if_false)`. `dst` is tied; which operand
    /// it holds is [`SelectForm`]'s.
    Select {
        form: SelectForm,
        dst: S::Tie<Vector>,
        src1: S::Read<Vector>,
        src2: S::Read<Vector>,
    },
    /// `shl dst.4s, src.4s, #amount`
    Shl {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
        amount: u8,
    },
    /// `ushr dst.4s, src.4s, #amount`: logical, 1 to 32.
    Ushr {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
        amount: u8,
    },
    /// Convert a real to a fixed-point word with an exact binary scale.
    FcvtzsScaled {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
        amount: u8,
    },
    /// Narrow after shifting the full product. The second write keeps the low lanes.
    Shrn {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
        amount: u8,
    },
    Shrn2 {
        dst: S::Tie<Vector>,
        src: S::Read<Vector>,
        amount: u8,
    },
    /// `sshr dst.4s, src.4s, #amount`: arithmetic, 1 to 32.
    Sshr {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
        amount: u8,
    },
    /// `mov dst.16b, src.16b`: nothing when they are the same register.
    Mov {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `dup dst.4s, src.s[0]`
    DupLane0 {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `umov dst.w, src.s[lane]`
    UmovW {
        dst: S::Write<Integer>,
        src: S::Read<Vector>,
        lane: u8,
    },
    /// `mvn w, w`: the register inverted in place.
    MvnW { dst: S::Tie<Integer> },
    /// `movi`/`mvni`/`fmov dst.4s, #imm`: one zero-memory modified immediate.
    ModImm { dst: S::Write<Vector>, imm: ModImm },
    /// Materialize an unsigned lattice bound with MOVZ and an optional MOVK.
    Index { dst: S::Write<Integer>, value: u32 },
    Advance {
        dst: S::Write<Integer>,
        src: S::Read<Integer>,
        stride: Imm12,
    },
    /// DUP the exact index, then UCVTF for a coordinate read.
    Coordinate {
        dst: S::Write<Vector>,
        src: S::Read<Integer>,
    },
    /// CMP and B.EQ over a full-reach B. No flags escape this instruction.
    Repeat {
        index: S::Read<Integer>,
        end: S::Read<Integer>,
        taken: S::Target,
        next: S::Target,
    },
    /// `madd dst.x, a.x, b.x, addend.x`: `dst = a·b + addend`.
    Madd {
        dst: S::Write<Integer>,
        a: S::Read<Integer>,
        b: S::Read<Integer>,
        addend: S::Read<Integer>,
    },
    /// `add dst.x, base.x, index.x, lsl 2`: the address of an `f32` element.
    AddLsl2 {
        dst: S::Write<Pointer>,
        base: S::Read<Pointer>,
        index: S::Read<Integer>,
    },
    /// `str q, [base], #bytes`: commit one vector and advance past it.
    StoreBatch {
        base: S::Tie<Pointer>,
        src: S::Read<Vector>,
        bytes: u8,
    },
    /// `stp first, second, [base], #advance*16`: commit the first two vectors
    /// and advance past the whole column group in one instruction.
    StorePairBatch {
        base: S::Tie<Pointer>,
        first: S::Read<Vector>,
        second: S::Read<Vector>,
        advance: StpImm7,
    },
    /// `stp first, second, [base, #offset]`: store an aligned pair of vectors
    /// at a positive 16-byte-scaled offset (`offset <= 1008`).
    StpQ {
        first: S::Read<Vector>,
        second: S::Read<Vector>,
        addr: Mem<S>,
    },
    /// `st1 {src.s}[lane], [base], #4`: one lane stored, the address moving
    /// past it.
    St1Lane {
        base: S::Tie<Pointer>,
        src: S::Read<Vector>,
        lane: u8,
    },
    /// `fcvtzs dst.x, src.s`: lane 0, truncated to a 64-bit integer. How a
    /// broadcast load's index becomes an address.
    FcvtzsX {
        dst: S::Write<Integer>,
        src: S::Read<Vector>,
    },
    /// `fmov dst.w, src.s`: lane 0 to a general register, the guard's test.
    FmovToGp {
        dst: S::Write<Integer>,
        src: S::Read<Vector>,
    },
    /// `mov dst.x, src.x`: an address between pointer registers.
    MovX {
        dst: S::Write<Pointer>,
        src: S::Read<Pointer>,
    },
    /// `mov dst.x, src.x`: an integer between registers. [`Inst::MovX`]'s
    /// word, and not the same instruction, because an address and an integer
    /// are different classes.
    MovInt {
        dst: S::Write<Integer>,
        src: S::Read<Integer>,
    },
    /// `add dst.x, src.x, #imm, lsl 12`: the high part of an address too far
    /// for a transfer's scaled immediate, which carries the low part.
    AddImmHi {
        dst: S::Write<Pointer>,
        src: S::Read<Pointer>,
        imm: Imm12,
    },
    /// `add dst.x, sp, #imm, lsl 12`: [`Inst::AddImmHi`] of a frame slot.
    AddSpHi { dst: S::Write<Pointer>, imm: Imm12 },
    /// `ldr q<dst>, [base, #offset]`
    LdrQ { dst: S::Write<Vector>, addr: Mem<S> },
    /// `str q<src>, [base, #offset]`
    StrQ { src: S::Read<Vector>, addr: Mem<S> },
    /// `ldr q<dst>, [pool base, #offset]`: one pool entry. [`Inst::LdrQ`]'s
    /// word, and the instruction the allocator places again where a read needs
    /// the constant.
    LoadConst { dst: S::Write<Vector>, addr: Mem<S> },
    /// `str q<src>, [sp, #slot]`: the allocator's spill of a vector.
    SpillQ { src: S::Read<Vector>, slot: S::Slot },
    /// `ldr q<dst>, [sp, #slot]`: the allocator's reload of a vector.
    ReloadQ {
        dst: S::Write<Vector>,
        slot: S::Slot,
    },
    /// `str x<src>, [sp, #slot]`: the allocator's spill of an address.
    SpillPtr {
        src: S::Read<Pointer>,
        slot: S::Slot,
    },
    /// `ldr x<dst>, [sp, #slot]`: the allocator's reload of an address.
    ReloadPtr {
        dst: S::Write<Pointer>,
        slot: S::Slot,
    },
    /// `str x<src>, [sp, #slot]`: the allocator's spill of an integer.
    SpillInt {
        src: S::Read<Integer>,
        slot: S::Slot,
    },
    /// `ldr x<dst>, [sp, #slot]`: the allocator's reload of an integer.
    ReloadInt {
        dst: S::Write<Integer>,
        slot: S::Slot,
    },
    /// `ldr x<dst>, [base, #offset]`
    LdrX {
        dst: S::Write<Pointer>,
        addr: Mem<S>,
    },
    /// `ldr s<dst>, [base, #offset]`
    LdrS { dst: S::Write<Vector>, addr: Mem<S> },
    /// `ld1r {dst.4s}, [base]`: load one 32-bit element and replicate to all
    /// four lanes.
    Ld1rS {
        dst: S::Write<Vector>,
        base: S::Read<Pointer>,
    },
    /// `ldr s<dst>, [base, w<index>, uxtw #2]`: one element of a plane of
    /// `f32`s straight into lane 0, where a `zip1` tree gathers four of them.
    LdrSIndexed {
        dst: S::Write<Vector>,
        addr: MemIndexed<S>,
    },
    /// `b to`: ±128 MiB.
    B { to: S::Target },
    /// `cbnz test.w, .+8; b taken`: branch to `taken` when `test` is zero,
    /// from anywhere within `B`'s ±128 MiB.
    ///
    /// **Two instructions, because `CBZ` does not reach.** It spends 19 bits on
    /// a word displacement, ±1 MiB, and an arm is as long as the code it owns,
    /// a bound nothing here puts under 1 MiB: a text run's glyph kernels under
    /// one guard are megabytes of NEON. `CBNZ` steps over the `B` when the
    /// mask says the arm is live, and falls into the `B` when it says the arm
    /// is dead, so this is exactly `cbz test, taken` at `B`'s reach.
    ///
    /// **Always both, never the one-word `CBZ` where it would reach.** Which
    /// form fits depends on the arm's length, which depends on where every
    /// instruction inside it landed, and this instruction's own size is one of
    /// those, so choosing the short form is branch relaxation: layout iterated
    /// to a fixed point to save four bytes per guard. The pair's size is fixed
    /// before a single byte is laid out, like `AdrpAdd`'s, and there is nothing
    /// to relax.
    ///
    /// `next` is the position laid out right after the pair, where the branch
    /// falls through to: it encodes to nothing.
    CbzFar {
        test: S::Read<Integer>,
        taken: S::Target,
        next: S::Target,
    },
    /// `adrp dst, to; add dst, dst, :lo12:to`, sharing one label: materialize
    /// the constant pool's address in `dst`.
    ///
    /// **Two instructions, because A64 is fixed 32-bit** — no single
    /// instruction holds a 64-bit address. `ADR` reaches ±1 MiB by spending a
    /// 21-bit *byte* displacement; `ADRP` spends the same 21 bits on 4 KiB
    /// *pages* instead — `(PC & !0xFFF) + (imm21 << 12)`, ±4 GiB — and hands
    /// back the base of the target's page, not the target itself. The `ADD`'s
    /// 12-bit immediate is exactly one page wide, so it recovers the low bits
    /// `ADRP` had to discard.
    ///
    /// **Always both, never the one-instruction `ADR`.** Which one is
    /// reachable depends on the distance to the pool; the pool's position
    /// depends on where every instruction ahead of it landed; and this
    /// instruction's own size is one of those — so choosing the short form is
    /// branch relaxation, and resolving it needs layout iterated to a fixed
    /// point to save four bytes once per compiled function. `AdrpAdd`'s size is
    /// fixed before a single byte is laid out, like every other instruction
    /// here.
    ///
    /// # Alignment invariant
    ///
    /// [`patch_adrp_add`] computes pages by masking *buffer offsets* —
    /// positions within the `Vec<u8>` this crate is building, not runtime
    /// addresses. That is correct only because the executable mapping this
    /// buffer is copied into starts on a 4 KiB boundary: `(map + pos) &
    /// !0xFFF == map + (pos & !0xFFF)` for every `pos` exactly when `map` is a
    /// multiple of 4 KiB, which is what lets a page found by masking an offset
    /// stand in for the page a masked address would find. Copy these bytes to
    /// an address that is not 4 KiB-aligned and every `ADRP` here is off by a
    /// page.
    ///
    /// Two things hold it up, and both are checked rather than assumed:
    /// `CodePage::from_code` writes the buffer at offset 0 of a mapping whose
    /// size — and therefore whose base — is a whole number of pages, pinned by
    /// `page_size_is_a_sane_power_of_two`; and an `asm::AsmProgram`
    /// position is an offset into the *whole* kernel rather than into the
    /// scope that emitted it, because one kernel is one program, so there is
    /// no base to subtract. A displacement cannot tell those two apart. A page
    /// can.
    AdrpAdd { dst: S::Write<Pointer>, to: Label },
    /// `sub sp, sp, #1, lsl 12; str xzr, [sp]`: one page of the frame, taken
    /// and touched. A frame past a page is entered by this, once per page,
    /// then a `sub` for the rest: a thread's stack ends in one guard page, and
    /// a single `sub` past it lands in whatever is mapped beyond without
    /// touching it. It names no register, because `sp` is the frame's and
    /// `xzr` is not in any class.
    ProbePage,
    /// `sub sp, sp, #frame`: the function's entry, a page at a time past one
    /// page ([`Inst::ProbePage`]).
    Enter { size: S::FrameSize },
    /// `add sp, sp, #frame; ret`: the function's one exit.
    Ret { size: S::FrameSize },
    /// Go to the position laid out right after this instruction: encodes to
    /// nothing, and is what a transfer to the next block is.
    Fallthrough { to: S::Target },
}

impl Inst<Selected> {
    /// Rebuild at stage `T`, visiting each operand once, in field order.
    fn walk<T: Stage>(&self, f: &mut impl Rebind<T>) -> Inst<T> {
        match self {
            Inst::Alu { op, dst, a, b } => Inst::Alu {
                op: *op,
                dst: f.write(dst),
                a: f.read(*a),
                b: f.read(*b),
            },
            Inst::Fmla { acc, a, b } => Inst::Fmla {
                acc: f.tie(acc),
                a: f.read(*a),
                b: f.read(*b),
            },
            Inst::Fmls { acc, a, b } => Inst::Fmls {
                acc: f.tie(acc),
                a: f.read(*a),
                b: f.read(*b),
            },
            Inst::Sdot { acc, a, b } => Inst::Sdot {
                acc: f.tie(acc),
                a: f.read(*a),
                b: f.read(*b),
            },
            Inst::Udot { acc, a, b } => Inst::Udot {
                acc: f.tie(acc),
                a: f.read(*a),
                b: f.read(*b),
            },
            Inst::FmulElem {
                dst,
                a,
                table,
                lane,
            } => Inst::FmulElem {
                dst: f.write(dst),
                a: f.read(*a),
                table: f.read(*table),
                lane: *lane,
            },
            Inst::FmlaElem {
                acc,
                a,
                table,
                lane,
            } => Inst::FmlaElem {
                acc: f.tie(acc),
                a: f.read(*a),
                table: f.read(*table),
                lane: *lane,
            },
            Inst::FmlsElem {
                acc,
                a,
                table,
                lane,
            } => Inst::FmlsElem {
                acc: f.tie(acc),
                a: f.read(*a),
                table: f.read(*table),
                lane: *lane,
            },
            Inst::Unary { op, dst, src } => Inst::Unary {
                op: *op,
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::Select {
                form,
                dst,
                src1,
                src2,
            } => Inst::Select {
                form: *form,
                dst: f.tie(dst),
                src1: f.read(*src1),
                src2: f.read(*src2),
            },
            Inst::Shl { dst, src, amount } => Inst::Shl {
                dst: f.write(dst),
                src: f.read(*src),
                amount: *amount,
            },
            Inst::Ushr { dst, src, amount } => Inst::Ushr {
                dst: f.write(dst),
                src: f.read(*src),
                amount: *amount,
            },
            Inst::FcvtzsScaled { dst, src, amount } => Inst::FcvtzsScaled {
                dst: f.write(dst),
                src: f.read(*src),
                amount: *amount,
            },
            Inst::Shrn { dst, src, amount } => Inst::Shrn {
                dst: f.write(dst),
                src: f.read(*src),
                amount: *amount,
            },
            Inst::Shrn2 { dst, src, amount } => Inst::Shrn2 {
                dst: f.tie(dst),
                src: f.read(*src),
                amount: *amount,
            },
            Inst::Sshr { dst, src, amount } => Inst::Sshr {
                dst: f.write(dst),
                src: f.read(*src),
                amount: *amount,
            },
            Inst::Mov { dst, src } => Inst::Mov {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::DupLane0 { dst, src } => Inst::DupLane0 {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::UmovW { dst, src, lane } => Inst::UmovW {
                dst: f.write(dst),
                src: f.read(*src),
                lane: *lane,
            },
            Inst::MvnW { dst } => Inst::MvnW { dst: f.tie(dst) },
            Inst::ModImm { dst, imm } => Inst::ModImm {
                dst: f.write(dst),
                imm: *imm,
            },
            Inst::Madd { dst, a, b, addend } => Inst::Madd {
                dst: f.write(dst),
                a: f.read(*a),
                b: f.read(*b),
                addend: f.read(*addend),
            },
            Inst::AddLsl2 { dst, base, index } => Inst::AddLsl2 {
                dst: f.write(dst),
                base: f.read(*base),
                index: f.read(*index),
            },
            Inst::StoreBatch { base, src, bytes } => Inst::StoreBatch {
                base: f.tie(base),
                src: f.read(*src),
                bytes: *bytes,
            },
            Inst::StorePairBatch {
                base,
                first,
                second,
                advance,
            } => Inst::StorePairBatch {
                base: f.tie(base),
                first: f.read(*first),
                second: f.read(*second),
                advance: *advance,
            },
            Inst::StpQ {
                first,
                second,
                addr,
            } => Inst::StpQ {
                first: f.read(*first),
                second: f.read(*second),
                addr: addr.walk(f),
            },
            Inst::St1Lane { base, src, lane } => Inst::St1Lane {
                base: f.tie(base),
                src: f.read(*src),
                lane: *lane,
            },
            Inst::Index { dst, value } => Inst::Index {
                dst: f.write(dst),
                value: *value,
            },
            Inst::Advance { dst, src, stride } => Inst::Advance {
                dst: f.write(dst),
                src: f.read(*src),
                stride: *stride,
            },
            Inst::Call {
                live,
                dst,
                ctx,
                x,
                y,
                symbol,
            } => Inst::Call {
                live: *live,
                dst: f.write(dst),
                ctx: f.read(*ctx),
                x: f.read(*x),
                y: f.read(*y),
                symbol: *symbol,
            },
            Inst::Argument { dst, base, axis } => Inst::Argument {
                dst: f.write(dst),
                base: f.read(*base),
                axis: *axis,
            },
            Inst::Coordinate { dst, src } => Inst::Coordinate {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::Repeat {
                index,
                end,
                taken,
                next,
            } => Inst::Repeat {
                index: f.read(*index),
                end: f.read(*end),
                taken: f.target(taken),
                next: f.target(next),
            },
            Inst::FcvtzsX { dst, src } => Inst::FcvtzsX {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::FmovToGp { dst, src } => Inst::FmovToGp {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::MovX { dst, src } => Inst::MovX {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::MovInt { dst, src } => Inst::MovInt {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::AddImmHi { dst, src, imm } => Inst::AddImmHi {
                dst: f.write(dst),
                src: f.read(*src),
                imm: *imm,
            },
            Inst::AddSpHi { dst, imm } => Inst::AddSpHi {
                dst: f.write(dst),
                imm: *imm,
            },
            Inst::LdrQ { dst, addr } => Inst::LdrQ {
                dst: f.write(dst),
                addr: addr.walk(f),
            },
            Inst::StrQ { src, addr } => Inst::StrQ {
                src: f.read(*src),
                addr: addr.walk(f),
            },
            Inst::LoadConst { dst, addr } => Inst::LoadConst {
                dst: f.write(dst),
                addr: addr.walk(f),
            },
            Inst::SpillQ { src, slot } => Inst::SpillQ {
                src: f.read(*src),
                slot: f.slot(*slot),
            },
            Inst::ReloadQ { dst, slot } => Inst::ReloadQ {
                dst: f.write(dst),
                slot: f.slot(*slot),
            },
            Inst::SpillPtr { src, slot } => Inst::SpillPtr {
                src: f.read(*src),
                slot: f.slot(*slot),
            },
            Inst::ReloadPtr { dst, slot } => Inst::ReloadPtr {
                dst: f.write(dst),
                slot: f.slot(*slot),
            },
            Inst::SpillInt { src, slot } => Inst::SpillInt {
                src: f.read(*src),
                slot: f.slot(*slot),
            },
            Inst::ReloadInt { dst, slot } => Inst::ReloadInt {
                dst: f.write(dst),
                slot: f.slot(*slot),
            },
            Inst::LdrX { dst, addr } => Inst::LdrX {
                dst: f.write(dst),
                addr: addr.walk(f),
            },
            Inst::LdrS { dst, addr } => Inst::LdrS {
                dst: f.write(dst),
                addr: addr.walk(f),
            },
            Inst::Ld1rS { dst, base } => Inst::Ld1rS {
                dst: f.write(dst),
                base: f.read(*base),
            },
            Inst::LdrSIndexed { dst, addr } => Inst::LdrSIndexed {
                dst: f.write(dst),
                addr: addr.walk(f),
            },
            Inst::B { to } => Inst::B { to: f.target(to) },
            Inst::CbzFar { test, taken, next } => Inst::CbzFar {
                test: f.read(*test),
                taken: f.target(taken),
                next: f.target(next),
            },
            Inst::AdrpAdd { dst, to } => Inst::AdrpAdd {
                dst: f.write(dst),
                to: *to,
            },
            Inst::ProbePage => Inst::ProbePage,
            Inst::Enter { .. } => Inst::Enter {
                size: f.frame_size(),
            },
            Inst::Ret { .. } => Inst::Ret {
                size: f.frame_size(),
            },
            Inst::Fallthrough { to } => Inst::Fallthrough { to: f.target(to) },
        }
    }
}

impl<'m, B: IsaBackend> Inst<Bound<'m, B>> {
    /// The instruction's word; for a sequence, [`Inst::words`] has the rest.
    ///
    /// # Panics
    ///
    /// If an immediate or a lane does not fit its field: those are the
    /// encoding's limits, and a wrapped one would be some other instruction.
    #[must_use]
    fn encode(&self) -> u32 {
        // `opcode | imm12 | Rn | Rt`: the scaled-immediate transfers, `rt`
        // already placed in its field.
        let transfer = |opcode: u32, rt: u32, addr: &Mem<Bound<'m, B>>, access: u32| {
            let imm12 = addr.scaled(access);
            assert!(
                imm12 <= MAX_IMM12,
                "offset {} exceeds the 12-bit scaled immediate",
                addr.offset
            );
            opcode | (imm12 << 10) | rn(&addr.base) | rt
        };
        // The same, from the stack pointer, at the slot's offset.
        let frame = |opcode: u32, rt: u32, slot: FrameSlot, access: u32| {
            let offset = u32::try_from(slot_disp(slot)).expect("a slot is above the stack pointer");
            let imm12 = scaled(offset, access);
            assert!(
                imm12 <= MAX_IMM12,
                "slot {offset} exceeds the 12-bit scaled immediate"
            );
            opcode | (imm12 << 10) | SP_RN | rt
        };
        match self {
            Inst::Alu { op, dst, a, b } => *op as u32 | rd(dst) | rn(a) | rm(b),
            Inst::Fmla { acc, a, b } => 0x4E20_CC00 | rd(acc) | rn(a) | rm(b),
            Inst::Fmls { acc, a, b } => 0x4EA0_CC00 | rd(acc) | rn(a) | rm(b),
            Inst::Sdot { acc, a, b } => Alu::Sdot as u32 | rd(acc) | rn(a) | rm(b),
            Inst::Udot { acc, a, b } => Alu::Udot as u32 | rd(acc) | rn(a) | rm(b),
            Inst::FmulElem {
                dst,
                a,
                table,
                lane,
            } => FMUL_ELEM_4S | lane.field() | rm(table) | rn(a) | rd(dst),
            Inst::FmlaElem {
                acc,
                a,
                table,
                lane,
            } => FMLA_ELEM_4S | lane.field() | rm(table) | rn(a) | rd(acc),
            Inst::FmlsElem {
                acc,
                a,
                table,
                lane,
            } => FMLS_ELEM_4S | lane.field() | rm(table) | rn(a) | rd(acc),
            Inst::Unary { op, dst, src } => *op as u32 | rd(dst) | rn(src),
            Inst::Select {
                form,
                dst,
                src1,
                src2,
            } => *form as u32 | rd(dst) | rn(src1) | rm(src2),
            // `immh:immb` is `32 + amount` for `.4S`. At amount >= 32 that
            // carries into `immh`, making it 1xxx, which the ARM ARM decodes
            // as `.2D`: a 64-bit element shift that leaks bits across the
            // 32-bit lane boundary. Refuse loudly rather than emit a silently
            // different instruction.
            Inst::Shl { dst, src, amount } => {
                assert!(
                    *amount < 32,
                    "aarch64 SHL .4S: shift {amount} is out of range for a 32-bit lane — \
                     the immediate would encode .2D and cross lane boundaries"
                );
                0x4F00_5400 | rd(dst) | rn(src) | ((u32::from(*amount) + 32) << 16)
            }
            // `USHR` and `SSHR`: one word but for the `U` bit.
            Inst::Ushr { dst, src, amount } => {
                0x6F00_0400 | rd(dst) | rn(src) | right_shift_immediate(*amount)
            }
            Inst::FcvtzsScaled { dst, src, amount } => {
                0x4f00_fc00 | rd(dst) | rn(src) | right_shift_immediate(*amount)
            }
            Inst::Shrn { dst, src, amount } => {
                0x0f00_8400 | rd(dst) | rn(src) | half_shift(*amount)
            }
            Inst::Shrn2 { dst, src, amount } => {
                0x4f00_8400 | rd(dst) | rn(src) | half_shift(*amount)
            }
            Inst::Sshr { dst, src, amount } => {
                0x4F00_0400 | rd(dst) | rn(src) | right_shift_immediate(*amount)
            }
            Inst::Mov { dst, src } => Alu::Orr as u32 | rd(dst) | rn(src) | rm(src),
            Inst::DupLane0 { dst, src } => 0x4E04_0400 | rd(dst) | rn(src),
            Inst::UmovW { dst, src, lane } => {
                0x0E00_3C00 | (imm5_lane(*lane) << 16) | rn(src) | rd(dst)
            }
            Inst::MvnW { dst } => MVN_W | XZR_RN | rm(dst) | rd(dst),
            Inst::ModImm { dst, imm } => imm.word() | rd(dst),
            Inst::Madd { dst, a, b, addend } => 0x9B00_0000 | rm(b) | ra(addend) | rn(a) | rd(dst),
            Inst::AddLsl2 { dst, base, index } => {
                0x8B00_0000 | rm(index) | (2 << 10) | rn(base) | rd(dst)
            }
            // The lane is `Q:S`, the high bit in the instruction's `Q` and the
            // low bit in `S`.
            Inst::StoreBatch { base, src, bytes } => {
                0x3c80_0400 | (u32::from(*bytes) << 12) | rn(base) | rd(src)
            }
            Inst::StorePairBatch {
                base,
                first,
                second,
                advance,
            } => STP_Q_POST | advance.field() | ra(second) | rn(base) | rd(first),
            Inst::StpQ {
                first,
                second,
                addr,
            } => {
                let imm7 = StpImm7::new(addr.scaled(Q_BYTES));
                STP_Q_OFFSET | imm7.field() | ra(second) | rn(&addr.base) | rd(first)
            }
            Inst::St1Lane { base, src, lane } => {
                assert!(
                    *lane < 4,
                    "ST1 {{Vt.S}}[{lane}]: a 128-bit register has four 32-bit lanes"
                );
                let (q, s) = (u32::from(lane >> 1), u32::from(lane & 1));
                0x0D9F_8000 | (q << 30) | (s << 12) | rn(base) | rd(src)
            }
            Inst::Index { dst, value } => 0x5280_0000 | ((value & 0xffff) << 5) | rd(dst),
            Inst::Advance { dst, src, stride } => {
                0x1100_0000 | (stride.bits() << 10) | rn(src) | rd(dst)
            }
            Inst::Call { .. } => unreachable!("call requires a linked entry"),
            Inst::Argument { dst, base, axis } => {
                assert!(*axis < 2);
                0x3dc0_0000 | u32::from(*axis) << 10 | rn(base) | rd(dst)
            }
            Inst::Coordinate { dst, src } => 0x4e04_0c00 | rn(src) | rd(dst),
            Inst::Repeat { index, end, .. } => 0x6b00_001f | rn(index) | rm(end),
            Inst::FcvtzsX { dst, src } => 0x9E38_0000 | rn(src) | rd(dst),
            Inst::FmovToGp { dst, src } => 0x1E26_0000 | rn(src) | rd(dst),
            Inst::MovX { dst, src } => mov_x(dst, src),
            Inst::MovInt { dst, src } => mov_x(dst, src),
            Inst::AddImmHi { dst, src, imm } => {
                0x9140_0000 | (imm.bits() << 10) | rn(src) | rd(dst)
            }
            Inst::AddSpHi { dst, imm } => 0x9140_0000 | (imm.bits() << 10) | SP_RN | rd(dst),
            Inst::LdrQ { dst, addr } | Inst::LoadConst { dst, addr } => {
                transfer(0x3DC0_0000, rd(dst), addr, Q_BYTES)
            }
            Inst::StrQ { src, addr } => transfer(0x3D80_0000, rd(src), addr, Q_BYTES),
            Inst::SpillQ { src, slot } => frame(0x3D80_0000, rd(src), *slot, Q_BYTES),
            Inst::ReloadQ { dst, slot } => frame(0x3DC0_0000, rd(dst), *slot, Q_BYTES),
            Inst::SpillPtr { src, slot } => frame(0xF900_0000, rd(src), *slot, X_BYTES),
            Inst::ReloadPtr { dst, slot } => frame(0xF940_0000, rd(dst), *slot, X_BYTES),
            Inst::SpillInt { src, slot } => frame(0xF900_0000, rd(src), *slot, X_BYTES),
            Inst::ReloadInt { dst, slot } => frame(0xF940_0000, rd(dst), *slot, X_BYTES),
            Inst::LdrX { dst, addr } => transfer(0xF940_0000, rd(dst), addr, X_BYTES),
            Inst::LdrS { dst, addr } => transfer(0xBD40_0000, rd(dst), addr, S_BYTES),
            Inst::Ld1rS { dst, base } => LD1R_4S | rn(base) | rd(dst),
            Inst::LdrSIndexed { dst, addr } => {
                0xBC60_5800 | rm(&addr.index) | rn(&addr.base) | rd(dst)
            }
            Inst::B { .. } => B_OPCODE,
            Inst::CbzFar { test, .. } => {
                CBZ_W_OPCODE | CB_OP_NONZERO | (CBNZ_SKIPS_B << DispField::IMM19.shift) | rd(test)
            }
            Inst::AdrpAdd { dst, .. } => 0x9000_0000 | rd(dst),
            Inst::ProbePage => SUB_SP_PAGE,
            Inst::Enter { .. } | Inst::Ret { .. } | Inst::Fallthrough { .. } => {
                unreachable!("this instruction is a run of words, not a word")
            }
        }
    }

    /// The instruction's words, in order. A sequence is more than one, and a
    /// fall-through is none.
    fn words(&self, put: &mut impl FnMut(u32)) {
        match self {
            Inst::Fallthrough { .. } => {}
            Inst::Index { dst, value } => {
                put(self.encode());
                if value >> 16 != 0 {
                    put(0x72a0_0000 | ((value >> 16) << 5) | rd(dst));
                }
            }
            Inst::Coordinate { dst, .. } => {
                put(self.encode());
                put(0x6e21_d800 | rn(dst) | rd(dst));
            }
            Inst::Repeat { .. } => {
                put(self.encode());
                put(0x5400_0040); // b.eq +8
                put(B_OPCODE);
            }
            Inst::CbzFar { .. } => {
                put(self.encode());
                put(B_OPCODE);
            }
            // `add dst, dst, #0`, whose immediate `patch_adrp_add` fills in.
            Inst::AdrpAdd { dst, .. } => {
                put(self.encode());
                put(0x9100_0000 | rn(dst) | rd(dst));
            }
            Inst::ProbePage => {
                put(SUB_SP_PAGE);
                put(STR_XZR_SP);
            }
            Inst::Enter { size } => {
                saved_d(size, Transfer::Save, put);
                let mut left = frame_bytes(size);
                while left > STACK_PAGE {
                    Self::ProbePage.words(put);
                    left -= STACK_PAGE;
                }
                step_sp(SUB_SP, left, put);
            }
            Inst::Ret { size } => {
                step_sp(ADD_SP, frame_bytes(size), put);
                saved_d(size, Transfer::Restore, put);
                put(RET);
            }
            _ => put(self.encode()),
        }
    }

    /// Where the instruction's label field is, in bytes from its start, and
    /// how it is filled.
    fn label_field(&self) -> Option<(usize, Label, Patch)> {
        match self {
            Inst::B { to } => Some((0, *to, patch_imm26)),
            // The `CBNZ` is the first word; the `B` it steps over sits one
            // word later, and a displacement is measured from the branch's
            // own address.
            Inst::Repeat { taken, .. } => Some((2 * WORD_BYTES, *taken, patch_imm26)),
            Inst::CbzFar { taken, .. } => Some((WORD_BYTES, *taken, patch_imm26)),
            Inst::AdrpAdd { to, .. } => Some((0, *to, patch_adrp_add)),
            _ => None,
        }
    }

    /// The instruction's bytes, and the label fields in them.
    fn assemble(&self, out: &mut Encoding<'_>) {
        self.words(&mut |word| out.bytes(&word.to_le_bytes()));
        if let Some((at, label, patch)) = self.label_field() {
            out.field(at, label, patch);
        }
        match self {
            Inst::Repeat { next, .. } | Inst::CbzFar { next, .. } => out.falls_through(*next),
            Inst::Fallthrough { to } => out.falls_through(*to),
            _ => {}
        }
    }
}

fn word(out: &mut Encoding<'_>, value: u32) {
    out.bytes(&value.to_le_bytes());
}

/// Transfer the physical members of a mask once, in hardware order.
/// An unpaired register has a single transfer, never a dummy register.
#[derive(Clone, Copy, PartialEq)]
enum Transfer {
    Save,
    Restore,
}
enum Spill {
    General {
        mask: u32,
        offset: u32,
    },
    Vector {
        mask: u32,
        offset: u32,
    },
    /// 64-bit `D` registers (`d8..d15`): AAPCS64 callee-saved vector low halves.
    Double {
        mask: u32,
        offset: u32,
    },
}

fn transfer_words(direction: Transfer, spill: Spill, put: &mut impl FnMut(u32)) {
    let (mut mask, offset, pair, single, unit) = match (direction, spill) {
        (Transfer::Save, Spill::Vector { mask, offset }) => {
            (mask, offset, PairOp::StpQ, SingleOp::StrQ, Q_BYTES)
        }
        (Transfer::Restore, Spill::Vector { mask, offset }) => {
            (mask, offset, PairOp::LdpQ, SingleOp::LdrQ, Q_BYTES)
        }
        (Transfer::Save, Spill::General { mask, offset }) => {
            (mask, offset, PairOp::StpX, SingleOp::StrX, X_BYTES)
        }
        (Transfer::Restore, Spill::General { mask, offset }) => {
            (mask, offset, PairOp::LdpX, SingleOp::LdrX, X_BYTES)
        }
        (Transfer::Save, Spill::Double { mask, offset }) => {
            (mask, offset, PairOp::StpD, SingleOp::StrD, X_BYTES)
        }
        (Transfer::Restore, Spill::Double { mask, offset }) => {
            (mask, offset, PairOp::LdpD, SingleOp::LdrD, X_BYTES)
        }
    };
    assert_eq!(offset % unit, 0);
    let mut slot = offset / unit;
    while mask != 0 {
        let a = mask.trailing_zeros();
        mask &= mask - 1;
        if mask == 0 {
            put(encode_single(
                single,
                a,
                SingleBase {
                    rn: SP_RN,
                    slot: Imm12::new(slot),
                },
            ));
        } else {
            let b = mask.trailing_zeros();
            mask &= mask - 1;
            put(encode_pair(pair, [a, b], PairBase { rn: SP_RN, slot }));
        }
        slot += 2;
    }
}

fn transfer(out: &mut Encoding<'_>, direction: Transfer, spill: Spill) {
    transfer_words(direction, spill, &mut |w| word(out, w));
}

/// Lazily save or restore the low 64 bits (`d8..d15`) of any AAPCS64
/// callee-saved vector registers actually written by a standalone kernel.
fn saved_d(size: &FrameBytes, direction: Transfer, put: &mut impl FnMut(u32)) {
    let [v, g, o, f] = size.saved();
    assert_eq!(
        (g, o, f),
        (0, 0, 0),
        "NEON standalone lazy save covers callee-saved vector registers only"
    );
    assert_eq!(
        v & !u64::from(OUTER_SIMD),
        0,
        "NEON lazy save mask {v:#x} names a non-callee-saved vector register"
    );
    let mask = v as u32;
    if mask == 0 {
        return;
    }
    let bytes = (8 * mask.count_ones()).next_multiple_of(16);
    if direction == Transfer::Save {
        step_sp(SUB_SP, bytes, put);
    }
    transfer_words(direction, Spill::Double { mask, offset: 0 }, put);
    if direction == Transfer::Restore {
        step_sp(ADD_SP, bytes, put);
    }
}

// One save/restore at the entry called from Rust. x18 and x29 are
// never minted. Internal leaf definitions have no access to these banks.
const OUTER_GPR: u32 = (0x3ff << 19) | (1 << 30);
const OUTER_SIMD: u32 = 0xff << 8;
const OUTER_FRAME: u32 = 96 + 128;

fn outer(out: &mut Encoding<'_>, direction: Transfer) {
    if direction == Transfer::Save {
        word(out, SUB_SP | OUTER_FRAME << 10);
    }
    transfer(
        out,
        direction,
        Spill::General {
            mask: OUTER_GPR,
            offset: 0,
        },
    );
    transfer(
        out,
        direction,
        Spill::Vector {
            mask: OUTER_SIMD,
            offset: 96,
        },
    );
    if direction == Transfer::Restore {
        word(out, ADD_SP | OUTER_FRAME << 10);
    }
}

/// Physical operands fixed by register allocation at the call site.
struct CallSite {
    symbol: u64,
    dst: u32,
    ctx: u32,
    point: [u32; 2],
    live: super::RegisterMask,
}

/// A leaf takes two vectors at x1 and returns one there. Its register
/// writes come from the leases used to build this exact machine image.
fn batch_call(
    out: &mut Encoding<'_>,
    CallSite {
        symbol,
        dst,
        ctx,
        point: [x, y],
        live,
    }: CallSite,
    writes: super::RegisterMask,
) {
    let [lv, lg, 0, 0] = live else {
        panic!("unknown NEON live file")
    };
    let [wv, wg, 0, 0] = writes else {
        panic!("unknown NEON clobber file")
    };
    assert_eq!(wg & !0x3ffff, 0);
    assert_eq!(wv & !0xffff00ff, 0);
    assert_eq!(
        lv & (1 << dst),
        0,
        "saving a call result as an incoming value"
    );
    // The argument moves also clobber x0..x2. x30 belongs to the entry.
    let g = (lg & (wg | 7)) as u32;
    let v = (lv & wv) as u32;
    let vectors = (32 + 8 * g.count_ones()).next_multiple_of(16);
    let frame = vectors + 16 * v.count_ones();
    word(out, SUB_SP | frame << 10);
    word(out, 0xad00_0000 | y << 10 | SP_RN | x);
    transfer(
        out,
        Transfer::Save,
        Spill::General {
            mask: g,
            offset: 32,
        },
    );
    transfer(
        out,
        Transfer::Save,
        Spill::Vector {
            mask: v,
            offset: vectors,
        },
    );
    word(out, 0xaa00_03e0 | ctx << 16);
    word(out, 0x9100_03e1);
    word(out, 0xd280_0082);
    out.call(symbol, patch_imm26);
    word(out, 0x9400_0000);
    transfer(
        out,
        Transfer::Restore,
        Spill::General {
            mask: g,
            offset: 32,
        },
    );
    transfer(
        out,
        Transfer::Restore,
        Spill::Vector {
            mask: v,
            offset: vectors,
        },
    );
    word(out, 0x3dc0_0000 | SP_RN | dst);
    word(out, ADD_SP | frame << 10);
}

/// `b`'s word with the displacement clear.
const B_OPCODE: u32 = 0x1400_0000;
/// `sub sp, sp, #bytes`'s word with the immediate clear.
const SUB_SP: u32 = 0xD100_0000 | SP_RN | SP_RD;
/// `add sp, sp, #bytes`'s word with the immediate clear.
const ADD_SP: u32 = 0x9100_0000 | SP_RN | SP_RD;
/// `ret`: `RET {Xn}` with `Rn = x30`, the link register the caller's `bl`
/// filled. The register is the word's: a kernel returns through `x30` and
/// nothing else.
const RET: u32 = 0xD65F_0000 | (30 << 5);
/// `mov xd, xm`, which is `orr xd, xzr, xm`: the word with the registers clear.
const ORR_X: u32 = 0xAA00_0000;
/// `mvn wd, wm`, which is `orn wd, wzr, wm`: the word with the registers clear.
const MVN_W: u32 = 0x2A20_0000;

/// `mov dst, src` between 64-bit registers.
fn mov_x<B: IsaBackend>(dst: &Reg<B, GeneralFile>, src: &Reg<B, GeneralFile>) -> u32 {
    ORR_X | XZR_RN | rm(src) | rd(dst)
}

/// The `sh` bit of `add`/`sub` (immediate): the immediate is shifted left 12.
const SHIFT_12: u32 = 1 << 22;

/// `sp` moved by `bytes`: whole pages in the shifted immediate, then the rest,
/// so a frame is at most two words. That holds because `MAX_FRAME` keeps the pages
/// within the 12-bit immediate. `bytes` is a multiple of 16, as every frame is,
/// so `sp` stays aligned.
fn step_sp(opcode: u32, bytes: u32, put: &mut impl FnMut(u32)) {
    let (pages, rest) = (bytes / STACK_PAGE, bytes % STACK_PAGE);
    if pages > 0 {
        put(opcode | SHIFT_12 | (Imm12::new(pages).bits() << 10));
    }
    if rest > 0 {
        put(opcode | (Imm12::new(rest).bits() << 10));
    }
}

/// Fill a `B`'s `imm26` so it reaches `target`.
fn patch_imm26(code: &mut [u8], at: usize, target: usize) {
    DispField::IMM26.write(code, at, target);
}

/// Fill an `ADRP`+`ADD` pair, the `ADRP` at `at` and the `ADD` right after
/// it, so the pair materializes `target`. Both words already carry their
/// opcode and register fields, so this only ORs the immediates in.
fn patch_adrp_add(code: &mut [u8], at: usize, target: usize) {
    let page = |pos: usize| (pos as i64) & !0xFFF;
    let pages = (page(target) - page(at)) >> 12;
    assert!(
        (-(1i64 << 20)..(1i64 << 20)).contains(&pages),
        "ADRP page offset {pages} out of range (±4GiB)"
    );
    let imm = (pages as u32) & 0x1F_FFFF;
    let immlo = imm & 0x3;
    let immhi = (imm >> 2) & 0x7_FFFF;
    let adrp = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    code[at..at + 4].copy_from_slice(&(adrp | (immlo << 29) | (immhi << 5)).to_le_bytes());

    let within_page = (target as u32) & 0xFFF;
    let add = u32::from_le_bytes(code[at + 4..at + 8].try_into().unwrap());
    code[at + 4..at + 8].copy_from_slice(&(add | (within_page << 10)).to_le_bytes());
}

// =============================================================================
// Constant Pool Support
// =============================================================================

/// One constant pool entry: the four words of a 128-bit NEON register, lane
/// 0 first. A splat is the common one; the lattice's iota is the other.
type PoolEntry = [u32; 4];

/// Emit a constant pool entry — 16 bytes, lane 0 first.
fn emit_pool_entry(code: &mut Vec<u8>, entry: PoolEntry) {
    for word in entry {
        code.extend_from_slice(&word.to_le_bytes());
    }
}

/// The iota `[0, 1, 2, 3]`, as a pool entry.
const IOTA: PoolEntry = [
    0.0f32.to_bits(),
    1.0f32.to_bits(),
    2.0f32.to_bits(),
    3.0f32.to_bits(),
];

// =============================================================================
// Operation forms
// =============================================================================

/// The instruction a comparison is: `Lt` and `Le` are `Fcmgt` and `Fcmge`
/// with the operands swapped, and `Ne` is `Fcmeq` inverted.
struct CompareForm {
    op: Alu,
    swapped: bool,
    inverted: bool,
}

fn compare_form(op: CompareOp) -> CompareForm {
    let plain = |op| CompareForm {
        op,
        swapped: false,
        inverted: false,
    };
    match op {
        CompareOp::Gt => plain(Alu::Fcmgt),
        CompareOp::Ge => plain(Alu::Fcmge),
        CompareOp::Eq => plain(Alu::Fcmeq),
        CompareOp::Lt => CompareForm {
            swapped: true,
            ..plain(Alu::Fcmgt)
        },
        CompareOp::Le => CompareForm {
            swapped: true,
            ..plain(Alu::Fcmge)
        },
        CompareOp::Ne => CompareForm {
            inverted: true,
            ..plain(Alu::Fcmeq)
        },
    }
}

/// The `immh:immb` field of a right shift of a `.4S` lane: `64 - amount`.
///
/// # Panics
///
/// If `amount` is outside `1..=32`. Only those keep the field inside `01xx`;
/// anything else silently encodes a different element size and crosses lane
/// boundaries.
fn right_shift_immediate(amount: u8) -> u32 {
    assert!(
        (1..=32).contains(&amount),
        "aarch64 right shift .4S: shift {amount} is outside 1..=32 — the immediate would \
         encode a different element size, not a 32-bit lane shift"
    );
    (64 - u32::from(amount)) << 16
}

fn arithmetic_alu(op: BinaryOp) -> Alu {
    match op {
        BinaryOp::Add => Alu::Fadd,
        BinaryOp::Sub => Alu::Fsub,
        BinaryOp::Mul => Alu::Fmul,
        BinaryOp::Div => Alu::Fdiv,
        BinaryOp::Min => Alu::Fmin,
        BinaryOp::Max => Alu::Fmax,
        BinaryOp::IAdd => Alu::AddI32,
        BinaryOp::BitAnd => Alu::And,
        BinaryOp::BitOr => Alu::Orr,
        BinaryOp::ISub => Alu::SubI32,
        BinaryOp::IMul => Alu::MulI32,
        BinaryOp::IMin => Alu::Smin,
        BinaryOp::IMax => Alu::Smax,
        BinaryOp::UMin => Alu::Umin,
        BinaryOp::BitXor => Alu::Eor,
    }
}

/// A unary op: one instruction, or for the reciprocals the estimate and its
/// Newton step.
fn unary(b: &mut Builder<Neon>, op: UnaryOp, src: Value<Vector>) -> Value<Vector> {
    let single = match op {
        UnaryOp::Neg => Lanewise::Fneg,
        UnaryOp::Abs => Lanewise::Fabs,
        UnaryOp::Sqrt => Lanewise::Fsqrt,
        UnaryOp::Floor => Lanewise::Frintm,
        UnaryOp::Ceil => Lanewise::Frintp,
        UnaryOp::Round => Lanewise::Frintn,
        UnaryOp::TruncToInt => Lanewise::Fcvtzs,
        UnaryOp::IntToFloat => Lanewise::Scvtf,
        UnaryOp::Rsqrt => {
            let estimate = lanewise(b, Lanewise::Frsqrte, src);
            let squared = alu(b, Alu::Fmul, estimate, estimate);
            let step = alu(b, Alu::Frsqrts, src, squared);
            return alu(b, Alu::Fmul, estimate, step);
        }
        UnaryOp::Recip => {
            let estimate = lanewise(b, Lanewise::Frecpe, src);
            let step = alu(b, Alu::Frecps, src, estimate);
            return alu(b, Alu::Fmul, estimate, step);
        }
    };
    lanewise(b, single, src)
}

// =============================================================================
// Selection
// =============================================================================

/// The NEON machine, as the selection pipeline sees it.
pub(in crate::emit) enum Neon {}

/// One IR lane value during single-pass NEON instruction selection.
///
/// Pure constant leaves (`Zero`, `ScalarConst`) emit nothing until consumed,
/// enabling `#0.0` compares and 4-scalar `ConstPack` indexed-element
/// `FMUL`/`FMLA`/`FMLS` without a second pass. `PendingAbs` and `PendingSub`
/// are deferred ONLY when `use_kind == UseKind::SingleLocal` (guaranteed one
/// consumer in the exact same flat block segment), enabling `FABD` and
/// `FACGT`/`FACGE` with zero duplication or cross-block leakage.
#[derive(Copy, Clone, Debug)]
pub(super) enum NeonLane {
    /// Already materialized in a vector register value.
    Reg(Value<Vector>),
    /// Deferred exact `+0.0f` / `0u32` (`0x0000_0000`).
    Zero,
    /// Deferred non-zero 32-bit scalar constant.
    ScalarConst(u32),
    /// Deferred `fabs(x)`, valid only for `UseKind::SingleLocal`.
    PendingAbs(Value<Vector>),
    /// Deferred `fsub(a, b)`, valid only for `UseKind::SingleLocal`.
    PendingSub(Value<Vector>, Value<Vector>),
}

/// One 4-scalar constant pool entry packed for indexed-element `FMUL.S[i]`,
/// `FMLA.S[i]`, and `FMLS.S[i]`. Its `LoadConst` lives in the entry block
/// (`blocks[0]`), so it dominates every block and `plan_carries` can keep 4
/// constants in one vector register across loops.
struct ConstPack {
    pool_index: usize,
    value: Value<Vector>,
    lanes: PoolEntry,
    len: u8,
}

/// Per-function state kept by NEON selection across the single `Select` walk.
#[derive(Default)]
pub(super) struct NeonAnchors {
    /// The constant pool's base address (`AdrpAdd`), defined by `Neon::enter`.
    pool_base: Option<Value<Pointer>>,
    /// Deduplicated full-vector constants (`ModImm` or `[bits; 4]` `LoadConst`),
    /// each hoisted into the entry block (`blocks[0]`).
    splats: BTreeMap<u32, Value<Vector>>,
    /// 4-scalar constant packs for indexed-element `FMUL`/`FMLA`/`FMLS`.
    packs: Vec<ConstPack>,
    /// Lookup from non-ModImm scalar constant bits to its `(pack_vector, lane)`.
    packed: BTreeMap<u32, (Value<Vector>, ElemLane)>,
}

/// Define a value of class `C` with `make`, which builds the instruction that
/// writes it.
fn define<C: Class>(
    b: &mut Builder<Neon>,
    make: impl FnOnce(Def<C>) -> Inst<Selected>,
) -> Value<C> {
    let dst = b.def();
    let value = dst.value();
    b.push(make(dst));
    value
}

/// Define a rematerializable value of class `C` in the entry block (`blocks[0]`).
fn define_entry<C: Class>(
    b: &mut Builder<Neon>,
    make: impl FnOnce(Def<C>) -> Inst<Selected>,
) -> Value<C> {
    let dst = b.def();
    let value = dst.value();
    b.push_entry(make(dst));
    value
}

fn alu(b: &mut Builder<Neon>, op: Alu, a: Value<Vector>, c: Value<Vector>) -> Value<Vector> {
    define(b, |dst| Inst::Alu { op, dst, a, b: c })
}

fn lanewise(b: &mut Builder<Neon>, op: Lanewise, src: Value<Vector>) -> Value<Vector> {
    define(b, |dst| Inst::Unary { op, dst, src })
}

/// `entry` of the constant pool as a register: one load through the pool's
/// base.
fn pooled(b: &mut Builder<Neon>, entry: PoolEntry) -> Result<Value<Vector>, CompileError> {
    let base = b
        .anchors()
        .pool_base
        .expect("enter defines the pool's base");
    let at = b.constant(entry)?;
    let addr = Mem {
        base,
        offset: u32::try_from(at.offset).expect("POOL_REACH bounds a pool offset"),
    };
    Ok(define(b, |dst| Inst::LoadConst { dst, addr }))
}

/// `bits` in every lane: a modified immediate (`movi`, `mvni`, or `fmov`),
/// or a pool entry, emitted into the current block.
fn splat(b: &mut Builder<Neon>, bits: u32) -> Result<Value<Vector>, CompileError> {
    match ModImm::from_u32(bits) {
        Some(imm) => Ok(define(b, |dst| Inst::ModImm { dst, imm })),
        None => pooled(b, [bits; 4]),
    }
}

/// `bits` in every lane, deduplicated per function and emitted into the entry
/// block (`blocks[0]`) so `plan_carries` can carry it across loops.
fn splat_entry(b: &mut Builder<Neon>, bits: u32) -> Result<Value<Vector>, CompileError> {
    if let Some(&cached) = b.anchors().splats.get(&bits) {
        return Ok(cached);
    }
    let value = match ModImm::from_u32(bits) {
        Some(imm) => define_entry(b, |dst| Inst::ModImm { dst, imm }),
        None => {
            let base = b
                .anchors()
                .pool_base
                .expect("enter defines the pool's base");
            let at = b.constant([bits; 4])?;
            let addr = Mem {
                base,
                offset: u32::try_from(at.offset).expect("POOL_REACH bounds a pool offset"),
            };
            define_entry(b, |dst| Inst::LoadConst { dst, addr })
        }
    };
    b.anchors().splats.insert(bits, value);
    Ok(value)
}

/// Place non-ModImm scalar constant `bits` in a 4-scalar `ConstPack` (reusing
/// an existing lane if already packed, or filling/opening a pack in Block 0).
fn pack_scalar(
    b: &mut Builder<Neon>,
    bits: u32,
) -> Result<(Value<Vector>, ElemLane), CompileError> {
    if let Some(&hit) = b.anchors().packed.get(&bits) {
        return Ok(hit);
    }
    if let Some(pack) = b.anchors().packs.last_mut()
        && pack.len < 4
    {
        let idx = pack.len;
        let lane = ElemLane::from_index(idx);
        pack.lanes[usize::from(idx)] = bits;
        pack.len += 1;
        let pool_index = pack.pool_index;
        let updated = pack.lanes;
        let value = pack.value;
        b.anchors().packed.insert(bits, (value, lane));
        b.patch_constant(pool_index, updated);
        return Ok((value, lane));
    }
    let base = b
        .anchors()
        .pool_base
        .expect("enter defines the pool's base");
    let lanes = [bits, 0, 0, 0];
    let (pool_index, at) = b.reserve_constant(lanes)?;
    let addr = Mem {
        base,
        offset: u32::try_from(at.offset).expect("POOL_REACH bounds a pool offset"),
    };
    let value = define_entry(b, |dst| Inst::LoadConst { dst, addr });
    let lane = ElemLane::S0;
    b.anchors().packs.push(ConstPack {
        pool_index,
        value,
        lanes,
        len: 1,
    });
    b.anchors().packed.insert(bits, (value, lane));
    Ok((value, lane))
}

/// Force a possibly deferred [`NeonLane`] into a concrete vector register value.
fn materialize(b: &mut Builder<Neon>, lane: NeonLane) -> Result<Value<Vector>, CompileError> {
    match lane {
        NeonLane::Reg(v) => Ok(v),
        NeonLane::Zero => splat_entry(b, 0),
        NeonLane::ScalarConst(bits) => splat_entry(b, bits),
        NeonLane::PendingAbs(src) => Ok(lanewise(b, Lanewise::Fabs, src)),
        NeonLane::PendingSub(a, c) => Ok(alu(b, Alu::Fsub, a, c)),
    }
}

/// Return `Some(bits)` when `lane` is a scalar constant eligible for 4-scalar
/// `ConstPack` packing (non-zero, non-`ModImm`, and not already materialized
/// as a full-vector splat).
fn packable_const(b: &mut Builder<Neon>, lane: NeonLane) -> Option<u32> {
    let NeonLane::ScalarConst(bits) = lane else {
        return None;
    };
    if ModImm::from_u32(bits).is_some() || b.anchors().splats.contains_key(&bits) {
        return None;
    }
    Some(bits)
}

/// If either factor of a commutative multiply is a packable scalar constant,
/// return `(other_factor, const_bits)`.
fn split_packable_mul(b: &mut Builder<Neon>, factors: [NeonLane; 2]) -> Option<(NeonLane, u32)> {
    let [a, c] = factors;
    if let Some(bits) = packable_const(b, c) {
        return Some((a, bits));
    }
    if let Some(bits) = packable_const(b, a) {
        return Some((c, bits));
    }
    None
}

fn select_mul(b: &mut Builder<Neon>, factors: [NeonLane; 2]) -> Result<NeonLane, CompileError> {
    if let Some((vec_op, bits)) = split_packable_mul(b, factors) {
        let lhs = materialize(b, vec_op)?;
        if let Some(&splat_val) = b.anchors().splats.get(&bits) {
            return Ok(NeonLane::Reg(alu(b, Alu::Fmul, lhs, splat_val)));
        }
        let (table, lane) = pack_scalar(b, bits)?;
        return Ok(NeonLane::Reg(define(b, |dst| Inst::FmulElem {
            dst,
            a: lhs,
            table,
            lane,
        })));
    }
    let lhs = materialize(b, factors[0])?;
    let rhs = materialize(b, factors[1])?;
    Ok(NeonLane::Reg(alu(b, Alu::Fmul, lhs, rhs)))
}

#[derive(Copy, Clone)]
enum FmaKind {
    Add,
    Sub,
}

impl FmaKind {
    fn select(
        self,
        b: &mut Builder<Neon>,
        factors: [NeonLane; 2],
        addend: NeonLane,
    ) -> Result<NeonLane, CompileError> {
        let acc_val = materialize(b, addend)?;
        let emit_reg = |b: &mut Builder<Neon>, a: Value<Vector>, rhs: Value<Vector>| {
            let acc = b.tie(acc_val);
            let result = acc.write();
            b.push(match self {
                Self::Add => Inst::Fmla { acc, a, b: rhs },
                Self::Sub => Inst::Fmls { acc, a, b: rhs },
            });
            NeonLane::Reg(result)
        };
        if let Some((vec_op, bits)) = split_packable_mul(b, factors) {
            let lhs = materialize(b, vec_op)?;
            if let Some(&splat_val) = b.anchors().splats.get(&bits) {
                return Ok(emit_reg(b, lhs, splat_val));
            }
            let (table, lane) = pack_scalar(b, bits)?;
            let acc = b.tie(acc_val);
            let result = acc.write();
            b.push(match self {
                Self::Add => Inst::FmlaElem {
                    acc,
                    a: lhs,
                    table,
                    lane,
                },
                Self::Sub => Inst::FmlsElem {
                    acc,
                    a: lhs,
                    table,
                    lane,
                },
            });
            return Ok(NeonLane::Reg(result));
        }
        let lhs = materialize(b, factors[0])?;
        let rhs = materialize(b, factors[1])?;
        Ok(emit_reg(b, lhs, rhs))
    }
}

fn flip_compare(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Lt => CompareOp::Gt,
        CompareOp::Le => CompareOp::Ge,
        CompareOp::Gt => CompareOp::Lt,
        CompareOp::Ge => CompareOp::Le,
        CompareOp::Eq => CompareOp::Eq,
        CompareOp::Ne => CompareOp::Ne,
    }
}

fn compare_zero(b: &mut Builder<Neon>, op: CompareOp, src: Value<Vector>) -> Value<Vector> {
    let (lanewise_op, inverted) = match op {
        CompareOp::Gt => (Lanewise::FcmgtZero, false),
        CompareOp::Ge => (Lanewise::FcmgeZero, false),
        CompareOp::Eq => (Lanewise::FcmeqZero, false),
        CompareOp::Le => (Lanewise::FcmleZero, false),
        CompareOp::Lt => (Lanewise::FcmltZero, false),
        CompareOp::Ne => (Lanewise::FcmeqZero, true),
    };
    let result = lanewise(b, lanewise_op, src);
    if inverted {
        lanewise(b, Lanewise::Not, result)
    } else {
        result
    }
}

/// True iff `bits` is an IEEE-754 `f32` in `[+0.0, +Inf]` (non-negative and
/// not NaN), so `|f32::from_bits(bits)| == f32::from_bits(bits)`.
fn is_non_negative_non_nan(bits: u32) -> bool {
    bits <= 0x7F80_0000
}

fn compare_abs(b: &mut Builder<Neon>, op: CompareOp, pair: [Value<Vector>; 2]) -> Value<Vector> {
    let [a, c] = pair;
    match op {
        CompareOp::Gt => alu(b, Alu::Facgt, a, c),
        CompareOp::Ge => alu(b, Alu::Facge, a, c),
        CompareOp::Lt => alu(b, Alu::Facgt, c, a),
        CompareOp::Le => alu(b, Alu::Facge, c, a),
        CompareOp::Eq | CompareOp::Ne => unreachable!("FAC* handles ordered inequalities only"),
    }
}

fn select_compare(
    b: &mut Builder<Neon>,
    op: CompareOp,
    pair: [NeonLane; 2],
) -> Result<NeonLane, CompileError> {
    let [a, c] = pair;
    match (a, c) {
        (lhs, NeonLane::Zero) => {
            let src = materialize(b, lhs)?;
            return Ok(NeonLane::Reg(compare_zero(b, op, src)));
        }
        (NeonLane::Zero, rhs) => {
            let src = materialize(b, rhs)?;
            return Ok(NeonLane::Reg(compare_zero(b, flip_compare(op), src)));
        }
        _ => {}
    }
    if matches!(
        op,
        CompareOp::Gt | CompareOp::Ge | CompareOp::Lt | CompareOp::Le
    ) {
        match (a, c) {
            (NeonLane::PendingAbs(x), NeonLane::PendingAbs(y)) => {
                return Ok(NeonLane::Reg(compare_abs(b, op, [x, y])));
            }
            (NeonLane::PendingAbs(x), NeonLane::ScalarConst(bits))
                if is_non_negative_non_nan(bits) =>
            {
                let rhs = splat_entry(b, bits)?;
                return Ok(NeonLane::Reg(compare_abs(b, op, [x, rhs])));
            }
            (NeonLane::ScalarConst(bits), NeonLane::PendingAbs(y))
                if is_non_negative_non_nan(bits) =>
            {
                let lhs = splat_entry(b, bits)?;
                return Ok(NeonLane::Reg(compare_abs(b, op, [lhs, y])));
            }
            _ => {}
        }
    }
    let a = materialize(b, a)?;
    let c = materialize(b, c)?;
    let CompareForm {
        op,
        swapped,
        inverted,
    } = compare_form(op);
    let (a, c) = match swapped {
        true => (c, a),
        false => (a, c),
    };
    let result = alu(b, op, a, c);
    Ok(NeonLane::Reg(match inverted {
        true => lanewise(b, Lanewise::Not, result),
        false => result,
    }))
}

/// The [`Alu::Tbl`] index that picks no byte: the result is zero.
const NO_BYTE: u8 = crate::packed::register_map::ZERO_BYTE;
/// The low half of every byte of a word.
const NIBBLES: u32 = 0x0f0f_0f0f;
/// Bits in half a byte.
const NIBBLE_BITS: u8 = 4;

/// The 16-byte [`Alu::Tbl`] selector placing byte `col` of a four-column word
/// in the eight nibble entries whose bit `col` is set, and zero in the rest.
const fn column_selector(col: u8) -> PoolEntry {
    let bit = 1u8 << col;
    let mut bytes = [NO_BYTE; 16];
    let mut n = 0;
    while n < 16 {
        if (n as u8) & bit != 0 {
            bytes[n] = col;
        }
        n += 1;
    }
    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ]
}

fn nibble_alu(join: crate::program::NibbleJoin) -> Alu {
    match join {
        crate::program::NibbleJoin::Or => Alu::Orr,
        crate::program::NibbleJoin::Xor => Alu::Eor,
    }
}

/// Four columns of a bit matrix as a 16-byte table for [`Alu::Tbl`]: entry `n`
/// is the OR or XOR of the columns selected by `n`. `word` is the same in every lane.
fn nibble_table(
    join: crate::program::NibbleJoin,
    b: &mut Builder<Neon>,
    word: Value<Vector>,
) -> Result<Value<Vector>, CompileError> {
    let entries = pooled(b, column_selector(0))?;
    let mut table = alu(b, Alu::Tbl, word, entries);
    for col in 1..4u8 {
        let entries = pooled(b, column_selector(col))?;
        let bytes = alu(b, Alu::Tbl, word, entries);
        table = alu(b, nibble_alu(join), table, bytes);
    }
    Ok(table)
}

impl crate::program::NibbleJoin {
    /// Each byte of `x` by the matrix whose low and high columns are the
    /// [`nibble_table`]s `low` and `high`: the entry of each half of the byte,
    /// joined as in table construction.
    fn nibble_product(
        self,
        b: &mut Builder<Neon>,
        [low, high]: [Value<Vector>; 2],
        x: Value<Vector>,
    ) -> Result<Value<Vector>, CompileError> {
        let nibbles = splat(b, NIBBLES)?;
        let shifted = define(b, |dst| Inst::Ushr {
            dst,
            src: x,
            amount: NIBBLE_BITS,
        });
        let [low, high] = [(low, x), (high, shifted)].map(|(table, bits)| {
            let nibble = alu(b, Alu::And, bits, nibbles);
            alu(b, Alu::Tbl, table, nibble)
        });
        Ok(alu(b, nibble_alu(self), low, high))
    }
}

/// Element `index` of an array of `access`-byte elements at `base`, as an
/// address a transfer takes: the offset itself when the scaled immediate holds
/// it, otherwise the high part added first (`add t, base, #hi, lsl 12`) and
/// the low part the transfer's.
///
/// # Errors
///
/// [`CompileError::BudgetExceeded`] past the 16 MiB that reaches.
fn reach(
    b: &mut Builder<Neon>,
    base: Value<Pointer>,
    index: u64,
    access: u32,
) -> Result<Mem<Selected>, CompileError> {
    let bytes = index.saturating_mul(u64::from(access));
    if bytes <= u64::from(MAX_IMM12 * access) {
        return Ok(Mem {
            base,
            offset: bytes as u32,
        });
    }
    let hi = bytes >> 12;
    if hi > u64::from(MAX_IMM12) {
        return Err(CompileError::BudgetExceeded(
            "an address past the 16 MiB an add of a shifted imm12 reaches",
        ));
    }
    let base = define(b, |dst| Inst::AddImmHi {
        dst,
        src: base,
        imm: Imm12::new(hi as u32),
    });
    Ok(Mem {
        base,
        offset: (bytes & 0xFFF) as u32,
    })
}

/// A vector slot's address when `offset` is past what `str q` and `ldr q`
/// reach: `add t, sp, #hi, lsl 12`, with the low part the transfer's. A frame
/// is refused past `MAX_FRAME` (2 MiB) when a slot is leased, so `hi` is far
/// inside the `imm12` and there is nothing to refuse here.
fn deep(b: &mut Spiller<'_, Neon>, offset: u64) -> Mem<Selected> {
    let t = b.def::<Pointer>();
    let base = t.value();
    b.push(Inst::AddSpHi {
        dst: t,
        imm: Imm12::new((offset >> 12) as u32),
    });
    Mem {
        base,
        offset: (offset & 0xFFF) as u32,
    }
}

/// Whether a vector slot at `offset` is one a transfer reaches from `sp`.
fn reaches(offset: u64) -> bool {
    offset <= u64::from(MAX_IMM12 * Q_BYTES)
}

/// Fixed-shape platform cost vector for aarch64 NEON (Apple Silicon).
///
/// Anchored to the measured M2 Max NEON latency prior, with native instruction
/// prices for `Lookup` (`TBL`), `Popcount` (`CNT` + pairwise adds), `UAddSat`
/// (`UQADD`), nibble-table `BitMatOr` and `BitMatXor` (`TBL`), and single-instruction `IMul`
/// (`MUL .4S`), with word expansion for lane-varying matrices.
pub(super) const COST_VECTOR: pixelflow_ir::PlatformCostVector =
    pixelflow_ir::PlatformCostVector::NEUTRAL
        // Keep the neutral 2:1 carry ratio. Stack and pool reloads both use
        // ldr q, but the stack copy also needs a store.
        .with_op(pixelflow_ir::OpKind::IMul, 3)
        .with_op(pixelflow_ir::OpKind::Lookup, 4)
        .with_op(pixelflow_ir::OpKind::RawLookup, 4)
        .with_op(pixelflow_ir::OpKind::Popcount, 4)
        .with_op(pixelflow_ir::OpKind::UAddSat, 1)
        .with_op(pixelflow_ir::OpKind::BitMatXor, 10)
        .with_op(pixelflow_ir::OpKind::BitMatOr, 10)
        .with_branch_cycles(16)
        .with_guard_edge_min_work(0);

/// Only an unchanged projection of an exact integer round-trips.
/// Other samples, including a transformed index, truncate as before.
fn scalar_index(b: &mut Builder<Neon>, index: Value<Vector>) -> Value<Integer> {
    b.exact_index(index.name())
        .unwrap_or_else(|| define(b, |dst| Inst::FcvtzsX { dst, src: index }))
}

fn half_shift(amount: u8) -> u32 {
    assert!((1..=16).contains(&amount));
    (32 - u32::from(amount)) << 16
}

impl IsaBackend for Neon {
    // A deep vector spill forms its address in a separate register.
    const VECTOR_SPILL_GPRS: usize = 1;
    type Inst<S: Stage> = Inst<S>;
    fn opcode_token(inst: &Inst<Selected>) -> u64 {
        match inst {
            Inst::Call { .. } => 0x101_0000_0000,
            Inst::Argument { .. } => 0x102_0000_0000,
            Inst::Alu { op, .. } => 0x103_0000_0000 | *op as u64,
            Inst::Fmla { .. } => 0x104_0000_0000,
            Inst::Unary { op, .. } => 0x105_0000_0000 | *op as u64,
            Inst::Select { form, .. } => 0x106_0000_0000 | *form as u64,
            Inst::Shl { .. } => 0x107_0000_0000,
            Inst::Ushr { .. } => 0x108_0000_0000,
            Inst::Sshr { .. } => 0x109_0000_0000,
            Inst::Mov { .. } => 0x10a_0000_0000,
            Inst::DupLane0 { .. } => 0x10b_0000_0000,
            Inst::UmovW { .. } => 0x10c_0000_0000,
            Inst::MvnW { .. } => 0x10f_0000_0000,
            Inst::ModImm { imm, .. } => 0x110_0000_0000 | imm.form() as u64,
            Inst::Index { .. } => 0x112_0000_0000,
            Inst::Advance { .. } => 0x113_0000_0000,
            Inst::Coordinate { .. } => 0x114_0000_0000,
            Inst::Repeat { .. } => 0x115_0000_0000,
            Inst::Madd { .. } => 0x116_0000_0000,
            Inst::AddLsl2 { .. } => 0x117_0000_0000,
            Inst::StoreBatch { .. } => 0x118_0000_0000,
            Inst::St1Lane { .. } => 0x119_0000_0000,
            Inst::FcvtzsX { .. } => 0x11a_0000_0000,
            Inst::FmovToGp { .. } => 0x11b_0000_0000,
            Inst::MovX { .. } => 0x11c_0000_0000,
            Inst::MovInt { .. } => 0x11d_0000_0000,
            Inst::AddImmHi { .. } => 0x11e_0000_0000,
            Inst::AddSpHi { .. } => 0x11f_0000_0000,
            Inst::LdrQ { .. } => 0x120_0000_0000,
            Inst::StrQ { .. } => 0x121_0000_0000,
            Inst::LoadConst { .. } => 0x122_0000_0000,
            Inst::SpillQ { .. } => 0x123_0000_0000,
            Inst::ReloadQ { .. } => 0x124_0000_0000,
            Inst::SpillPtr { .. } => 0x125_0000_0000,
            Inst::ReloadPtr { .. } => 0x126_0000_0000,
            Inst::SpillInt { .. } => 0x127_0000_0000,
            Inst::ReloadInt { .. } => 0x128_0000_0000,
            Inst::LdrX { .. } => 0x129_0000_0000,
            Inst::LdrS { .. } => 0x12a_0000_0000,
            Inst::LdrSIndexed { .. } => 0x12c_0000_0000,
            Inst::B { .. } => 0x12d_0000_0000,
            Inst::CbzFar { .. } => 0x12e_0000_0000,
            Inst::AdrpAdd { .. } => 0x12f_0000_0000,
            Inst::ProbePage => 0x130_0000_0000,
            Inst::Enter { .. } => 0x131_0000_0000,
            Inst::Ret { .. } => 0x132_0000_0000,
            Inst::Fallthrough { .. } => 0x133_0000_0000,
            Inst::FcvtzsScaled { .. } => 0x134_0000_0000,
            Inst::Shrn { .. } => 0x135_0000_0000,
            Inst::Shrn2 { .. } => 0x136_0000_0000,
            Inst::StpQ { .. } => 0x137_0000_0000,
            Inst::StorePairBatch { .. } => 0x138_0000_0000,
            Inst::Ld1rS { .. } => 0x139_0000_0000,
            Inst::Fmls { .. } => 0x13a_0000_0000,
            Inst::Sdot { .. } => 0x13f_0000_0000,
            Inst::Udot { .. } => 0x140_0000_0000,
            Inst::FmulElem { .. } => 0x13b_0000_0000,
            Inst::FmlaElem { .. } => 0x13c_0000_0000,
            Inst::FmlsElem { .. } => 0x13d_0000_0000,
        }
    }
    type Constant = PoolEntry;
    /// Pool base, entry-hoisted constant splat cache, and 4-scalar `ConstPack`s.
    type Anchors = NeonAnchors;
    type Lane = NeonLane;
    /// `TBL` against a row one `ldr q` hoisted: a lookup. `CNT` and two
    /// pairwise sums: a bit count. `UQADD`: a saturating add. Two `TBL`s over
    /// nibble tables of column ORs or XORs.
    const NATIVE: OpSet = OpSet::EMPTY
        .with(OpKind::Lookup)
        .with(OpKind::Popcount)
        .with(OpKind::UAddSat)
        .with(OpKind::BitMatXor)
        .with(OpKind::BitMatOr);

    // AAPCS64 callee-saves the low 64 bits of v8-v15, and a kernel has no
    // prologue that preserves them. The general file is every caller-saved
    // register but the platform's x18: a leaf kernel makes no call, so no
    // veneer uses IP0 and IP1, and the allocator may.
    const FILE: RegisterFile = RegisterFile::new(
        Members {
            vector: &[
                0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31,
            ],
            general: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            opmask: &[],
            flags: &[],
        },
        // AAPCS64: the arguments arrive in `x0`, `x1` and `x2`.
        EntryRegisters {
            ctx: 0,
            out: 1,
            pitch: 2,
        },
        16,
    );
    // Standalone C-ABI kernels have access to all 32 vector registers, with
    // `v8..v15` marked callee-saved so the allocator prefers volatile
    // `v0..v7, v16..v31` first and `Enter`/`Ret` lazily emit `STP D`/`LDP D`
    // (or `STR D`/`LDR D`) only for registers actually written.
    const STANDALONE_FILE: RegisterFile = RegisterFile::new(
        Members {
            vector: &[
                0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31, 8, 9, 10, 11, 12, 13, 14, 15,
            ],
            general: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            opmask: &[],
            flags: &[],
        },
        EntryRegisters {
            ctx: 0,
            out: 1,
            pitch: 2,
        },
        16,
    )
    .with_callee_saved(Members {
        vector: &[8, 9, 10, 11, 12, 13, 14, 15],
        ..Members::EMPTY
    });
    const CALLER_FILE: RegisterFile = RegisterFile::new(
        Members {
            vector: &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31,
            ],
            general: &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28,
            ],
            opmask: &[],
            flags: &[],
        },
        EntryRegisters {
            ctx: 0,
            out: 1,
            pitch: 2,
        },
        16,
    );
    const POOL_REACH: u64 = 4096;
    // The NEON store advances one cursor over these complete groups.
    const COLUMN_FACTORS: &'static [u32] = &[1, 2, 4];

    fn call(
        b: &mut Builder<Self>,
        super::Callee { ctx, symbol }: super::Callee,
        [x, y]: [Self::Lane; 2],
    ) -> Result<Self::Lane, CompileError> {
        let x = materialize(b, x)?;
        let y = materialize(b, y)?;
        Ok(NeonLane::Reg(define(b, |dst| Inst::Call {
            live: None,
            dst,
            ctx,
            x,
            y,
            symbol,
        })))
    }

    fn argument(b: &mut Builder<Self>, base: Value<Pointer>, axis: u8) -> Self::Lane {
        NeonLane::Reg(define(b, |dst| Inst::Argument { dst, base, axis }))
    }

    fn byte_indices(
        b: &mut Builder<Self>,
        bytes: crate::packed::register_map::Mask,
    ) -> Result<NeonLane, CompileError> {
        Ok(NeonLane::Reg(pooled(
            b,
            core::array::from_fn(|i| {
                u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("word"))
            }),
        )?))
    }
    fn half(
        b: &mut Builder<Self>,
        op: crate::program::HalfOp,
        operands: [NeonLane; 2],
    ) -> Result<NeonLane, CompileError> {
        use crate::program::HalfOp as Op;
        let [lx, ly] = operands;
        // Unary `HalfOp`s pass `(x, x)`; materialize `y` only in binary arms
        // so a single-use deferred lane is never materialized twice.
        let x = materialize(b, lx)?;
        Ok(NeonLane::Reg(match op {
            Op::Tables(_) => unreachable!("matrix lookups use the common shuffle selector"),
            Op::ZipLow => {
                let y = materialize(b, ly)?;
                alu(b, Alu::ZipLow, x, y)
            }
            Op::ZipHigh => {
                let y = materialize(b, ly)?;
                alu(b, Alu::ZipHigh, x, y)
            }
            Op::Gather => {
                let y = materialize(b, ly)?;
                alu(b, Alu::UzpH, x, y)
            }
            Op::Transpose => {
                let y = materialize(b, ly)?;
                alu(b, Alu::TrnH, x, y)
            }
            Op::Lower => lanewise(b, Lanewise::Extend, x),
            Op::Upper => lanewise(b, Lanewise::Extend2, x),
            Op::Even => {
                let mask = splat(b, u32::from(u16::MAX))?;
                alu(b, Alu::And, x, mask)
            }
            Op::Odd => define(b, |dst| Inst::Ushr {
                dst,
                src: x,
                amount: 16,
            }),
            Op::Broadcast => lanewise(b, Lanewise::DupH, x),
            Op::Add => {
                let y = materialize(b, ly)?;
                alu(b, Alu::AddH, x, y)
            }
            Op::Sub => {
                let y = materialize(b, ly)?;
                alu(b, Alu::SubH, x, y)
            }
            Op::Min => {
                let y = materialize(b, ly)?;
                alu(b, Alu::MinH, x, y)
            }
            Op::Max => {
                let y = materialize(b, ly)?;
                alu(b, Alu::MaxH, x, y)
            }
            Op::High => {
                let y = materialize(b, ly)?;
                alu(b, Alu::Sqdmulh, x, y)
            }
            Op::Copy => x,
            Op::Quantize(amount) => define(b, |dst| Inst::FcvtzsScaled {
                dst,
                src: x,
                amount,
            }),
            Op::Product(amount) => {
                let y = materialize(b, ly)?;
                let lo = alu(b, Alu::Umull, x, y);
                let hi = alu(b, Alu::Umull2, x, y);
                let low = define(b, |dst| Inst::Shrn {
                    dst,
                    src: lo,
                    amount,
                });
                let dst = b.tie(low);
                let result = dst.write();
                b.push(Inst::Shrn2 {
                    dst,
                    src: hi,
                    amount,
                });
                result
            }
        }))
    }
    fn lane(b: &mut Builder<Self>, op: LaneOp<NeonLane>) -> Result<NeonLane, CompileError> {
        Self::lane_with_use(b, op, UseKind::Shared)
    }

    fn lane_with_use(
        b: &mut Builder<Self>,
        op: LaneOp<NeonLane>,
        use_kind: UseKind,
    ) -> Result<NeonLane, CompileError> {
        Ok(match op {
            LaneOp::Const(value) => {
                let bits = value.bits();
                if bits == 0 {
                    NeonLane::Zero
                } else {
                    NeonLane::ScalarConst(bits)
                }
            }
            LaneOp::Lanes => NeonLane::Reg(pooled(b, IOTA)?),
            LaneOp::Unary(UnaryOp::Abs, NeonLane::PendingSub(a, c)) => {
                NeonLane::Reg(alu(b, Alu::Fabd, a, c))
            }
            LaneOp::Unary(UnaryOp::Abs, NeonLane::PendingAbs(src)) => match use_kind {
                UseKind::SingleLocal => NeonLane::PendingAbs(src),
                UseKind::Shared => NeonLane::Reg(lanewise(b, Lanewise::Fabs, src)),
            },
            LaneOp::Unary(UnaryOp::Abs, src) => {
                let src = materialize(b, src)?;
                match use_kind {
                    UseKind::SingleLocal => NeonLane::PendingAbs(src),
                    UseKind::Shared => NeonLane::Reg(lanewise(b, Lanewise::Fabs, src)),
                }
            }
            LaneOp::Unary(op, src) => {
                let src = materialize(b, src)?;
                NeonLane::Reg(unary(b, op, src))
            }
            LaneOp::Binary(BinaryOp::Sub, a, c) if use_kind == UseKind::SingleLocal => {
                let a = materialize(b, a)?;
                let c = materialize(b, c)?;
                NeonLane::PendingSub(a, c)
            }
            LaneOp::Binary(BinaryOp::Mul, a, c) => select_mul(b, [a, c])?,
            LaneOp::Binary(op, a, c) => {
                let a = materialize(b, a)?;
                let c = materialize(b, c)?;
                NeonLane::Reg(alu(b, arithmetic_alu(op), a, c))
            }
            LaneOp::Compare(op, a, c) => select_compare(b, op, [a, c])?,
            LaneOp::MulAdd(x, y, addend) => FmaKind::Add.select(b, [x, y], addend)?,
            LaneOp::NegMulAdd(x, y, addend) => FmaKind::Sub.select(b, [x, y], addend)?,
            LaneOp::BitAndNot(a, c) => {
                let a = materialize(b, a)?;
                let c = materialize(b, c)?;
                NeonLane::Reg(alu(b, Alu::Bic, a, c))
            }
            LaneOp::BitOrNot(a, c) => {
                let a = materialize(b, a)?;
                let c = materialize(b, c)?;
                NeonLane::Reg(alu(b, Alu::Orn, a, c))
            }
            // `cond ? if_true : if_false`, bit by bit: starts as `bsl` (`cond`
            // tied), and the allocator may re-tie to `bit` (`if_false`) or
            // `bif` (`if_true`) when `cond` stays live and an arm dies.
            LaneOp::Blend {
                cond,
                if_true,
                if_false,
            } => {
                let cond = materialize(b, cond)?;
                let if_true = materialize(b, if_true)?;
                let if_false = materialize(b, if_false)?;
                let dst = b.tie(cond);
                let result = dst.write();
                b.push(Inst::Select {
                    form: SelectForm::Bsl,
                    dst,
                    src1: if_true,
                    src2: if_false,
                });
                NeonLane::Reg(result)
            }
            // Neither right shift can say 0, which is the identity.
            LaneOp::Shift(ShiftOp::Shr | ShiftOp::Sar, src, 0) => {
                NeonLane::Reg(materialize(b, src)?)
            }
            LaneOp::Shift(ShiftOp::Shl, src, amount) => {
                let src = materialize(b, src)?;
                NeonLane::Reg(define(b, |dst| Inst::Shl { dst, src, amount }))
            }
            LaneOp::Shift(ShiftOp::Shr, src, amount) => {
                let src = materialize(b, src)?;
                NeonLane::Reg(define(b, |dst| Inst::Ushr { dst, src, amount }))
            }
            LaneOp::Shift(ShiftOp::Sar, src, amount) => {
                let src = materialize(b, src)?;
                NeonLane::Reg(define(b, |dst| Inst::Sshr { dst, src, amount }))
            }
            // At zero displacement, `ld1r` loads and replicates in one
            // instruction; otherwise `ldr s, [block, #4·element]` then `dup`.
            LaneOp::Uniform { base, element } => {
                let addr = reach(b, base, element, S_BYTES)?;
                if addr.offset == 0 {
                    return Ok(NeonLane::Reg(define(b, |dst| Inst::Ld1rS {
                        dst,
                        base: addr.base,
                    })));
                }
                let loaded = define(b, |dst| Inst::LdrS { dst, addr });
                NeonLane::Reg(define(b, |dst| Inst::DupLane0 { dst, src: loaded }))
            }
            // Four scalar loads straight into vector `s` registers, combined in
            // a `zip1` tree so loaded values never cross through GP registers.
            LaneOp::Gather { base, index } => {
                let index = materialize(b, index)?;
                let indices = lanewise(b, Lanewise::Fcvtzs, index);
                let load_lane = |b: &mut Builder<Neon>, lane| {
                    let at = define(b, |dst| Inst::UmovW {
                        dst,
                        src: indices,
                        lane,
                    });
                    let addr = MemIndexed { base, index: at };
                    define(b, |dst| Inst::LdrSIndexed { dst, addr })
                };
                let s0 = load_lane(b, 0);
                let s1 = load_lane(b, 1);
                let lo = alu(b, Alu::Zip1S, s0, s1);
                let s2 = load_lane(b, 2);
                let s3 = load_lane(b, 3);
                let hi = alu(b, Alu::Zip1S, s2, s3);
                NeonLane::Reg(alu(b, Alu::Zip1D, lo, hi))
            }
            // One element, the same in every lane: the index is lane 0,
            // truncated, added scaled into an element address and replicated by
            // `ld1r`.
            LaneOp::Broadcast { base, index } => {
                let index = materialize(b, index)?;
                let index = scalar_index(b, index);
                let base = define(b, |dst| Inst::AddLsl2 { dst, base, index });
                NeonLane::Reg(define(b, |dst| Inst::Ld1rS { dst, base }))
            }
            // The row's sixteen bytes, or a provably contiguous 4-lane vector
            // load, from the word lane 0 of the index names.
            LaneOp::TableRow { base, index } | LaneOp::LoadContiguous { base, index } => {
                let index = materialize(b, index)?;
                let index = scalar_index(b, index);
                let base = define(b, |dst| Inst::AddLsl2 { dst, base, index });
                let addr = Mem { base, offset: 0 };
                NeonLane::Reg(define(b, |dst| Inst::LdrQ { dst, addr }))
            }
            LaneOp::SaturatingAdd(x, y) => {
                let x = materialize(b, x)?;
                let y = materialize(b, y)?;
                NeonLane::Reg(alu(b, Alu::Uqadd, x, y))
            }
            LaneOp::UnaryTranscendental(..) | LaneOp::BinaryTranscendental(..) => {
                crate::selection::not_native("a native transcendental")
            }
            LaneOp::Gather2D { .. } => crate::selection::not_native("a 2D gather"),
            LaneOp::MatrixRows { .. }
            | LaneOp::MatrixProduct { .. }
            | LaneOp::LanewiseMatrixProduct { .. } => {
                crate::selection::not_native("a bit matrix product")
            }
            LaneOp::NibbleColumns(join, word) => {
                let word = materialize(b, word)?;
                NeonLane::Reg(nibble_table(join, b, word)?)
            }
            LaneOp::NibbleProduct { join, low, high, x } => {
                let low = materialize(b, low)?;
                let high = materialize(b, high)?;
                let x = materialize(b, x)?;
                NeonLane::Reg(join.nibble_product(b, [low, high], x)?)
            }
            LaneOp::Shuffle { table, x } => {
                let table = materialize(b, table)?;
                let x = materialize(b, x)?;
                NeonLane::Reg(alu(b, Alu::Tbl, table, x))
            }
            LaneOp::Popcount(x) => {
                let x = materialize(b, x)?;
                let bytes = lanewise(b, Lanewise::Cnt, x);
                let halves = lanewise(b, Lanewise::UaddlpBytes, bytes);
                NeonLane::Reg(lanewise(b, Lanewise::UaddlpHalves, halves))
            }
            LaneOp::Dot(kind, acc_op, a_op, b_op) => {
                let (acc_v, a_v, b_v) = (
                    materialize(b, acc_op)?,
                    materialize(b, a_op)?,
                    materialize(b, b_op)?,
                );
                match kind {
                    crate::program::DotKind::Signed => {
                        let acc = b.tie(acc_v);
                        let out = acc.write();
                        b.push(Inst::Sdot {
                            acc,
                            a: a_v,
                            b: b_v,
                        });
                        NeonLane::Reg(out)
                    }
                    crate::program::DotKind::Unsigned => {
                        let acc = b.tie(acc_v);
                        let out = acc.write();
                        b.push(Inst::Udot {
                            acc,
                            a: a_v,
                            b: b_v,
                        });
                        NeonLane::Reg(out)
                    }
                    // `u8 × i8` via `SDOT`:
                    //   a_k = (a_k ^ 0x80)_i8 + 128
                    //   UIDot(acc, a, b) = SDOT(acc, a ^ 0x8080_8080, b)
                    //                    + (SDOT(0, 0x0101_0101, b) << 7)
                    crate::program::DotKind::UnsignedSigned => {
                        let bias = materialize(b, NeonLane::ScalarConst(0x8080_8080))?;
                        let ones = materialize(b, NeonLane::ScalarConst(0x0101_0101))?;
                        let zero = materialize(b, NeonLane::Zero)?;
                        let a_signed = alu(b, Alu::Eor, a_v, bias);
                        let acc = b.tie(acc_v);
                        let t0 = acc.write();
                        b.push(Inst::Sdot {
                            acc,
                            a: a_signed,
                            b: b_v,
                        });
                        let z_tie = b.tie(zero);
                        let sum_b = z_tie.write();
                        b.push(Inst::Sdot {
                            acc: z_tie,
                            a: ones,
                            b: b_v,
                        });
                        let corr = define(b, |dst| Inst::Shl {
                            dst,
                            src: sum_b,
                            amount: 7,
                        });
                        NeonLane::Reg(alu(b, Alu::AddI32, t0, corr))
                    }
                }
            }
        })
    }

    fn constant_is_rematerializable(_b: &Builder<Self>) -> bool {
        // Every NEON constant is deferred until consumed, and if materialized
        // becomes a rematerializable `ModImm` or `LoadConst`.
        true
    }

    fn materialize(b: &mut Builder<Self>, lane: NeonLane) -> Result<ValueName, CompileError> {
        Ok(materialize(b, lane)?.name())
    }

    fn param_lane(param: ValueName) -> NeonLane {
        NeonLane::Reg(param.typed())
    }

    fn context(
        b: &mut Builder<Self>,
        ctx: Value<Pointer>,
        slot: u64,
    ) -> Result<Value<Pointer>, CompileError> {
        let addr = reach(b, ctx, slot, X_BYTES)?;
        Ok(define(b, |dst| Inst::LdrX { dst, addr }))
    }

    fn index(b: &mut Builder<Self>, value: u32) -> Value<Integer> {
        define(b, |dst| Inst::Index { dst, value })
    }

    fn coordinate(b: &mut Builder<Self>, src: Value<Integer>) -> Self::Lane {
        NeonLane::Reg(define(b, |dst| Inst::Coordinate { dst, src }))
    }

    fn advance(b: &mut Builder<Self>, src: Value<Integer>, stride: u32) -> Value<Integer> {
        define(b, |dst| Inst::Advance {
            dst,
            src,
            stride: Imm12::new(stride),
        })
    }

    fn repeat(b: &mut Builder<Self>, index: Value<Integer>, end: Value<Integer>, edges: Edges) {
        let next = Target {
            label: edges.next,
            args: Vec::new(),
        };
        b.push(Inst::Repeat {
            index,
            end,
            taken: edges.taken,
            next,
        });
    }

    fn address(b: &mut Builder<Self>, entry: Entry, cell: Cell) -> Value<Pointer> {
        let index = define(b, |dst| Inst::Madd {
            dst,
            a: cell.row,
            b: entry.pitch,
            addend: cell.col,
        });
        define(b, |dst| Inst::AddLsl2 {
            dst,
            base: entry.out,
            index,
        })
    }

    fn store(
        b: &mut Builder<Self>,
        base: Value<Pointer>,
        values: &[Self::Lane],
        lanes: u32,
    ) -> Result<Value<Pointer>, CompileError> {
        let materialized: Vec<Value<Vector>> = values
            .iter()
            .map(|&lane| materialize(b, lane))
            .collect::<Result<_, _>>()?;
        let (&first, rest) = materialized
            .split_first()
            .expect("a column writes at least one vector");
        if u64::from(lanes) == Self::FILE.vector_bytes() / u64::from(S_BYTES) {
            let Some((&second, tail)) = rest.split_first() else {
                let base = b.tie(base);
                let next = base.write();
                b.push(Inst::StoreBatch {
                    base,
                    src: first,
                    bytes: Q_BYTES as u8,
                });
                return Ok(next);
            };
            let advance =
                StpImm7::new(u32::try_from(materialized.len()).expect("batch count fits u32"));
            // All stores are disjoint. Address later vectors by displacement,
            // pairing adjacent ones into `stp`, so only one instruction reads
            // and updates the loop cursor. Since `advance` fits `StpImm7`
            // (<= 63 vectors), every pair offset fits `StpImm7` as well.
            let (pairs, remainder) = tail.as_chunks::<2>();
            let mut offset = 2 * Q_BYTES;
            for &[a, c] in pairs {
                b.push(Inst::StpQ {
                    first: a,
                    second: c,
                    addr: Mem { base, offset },
                });
                offset += 2 * Q_BYTES;
            }
            if let &[last] = remainder {
                b.push(Inst::StrQ {
                    src: last,
                    addr: Mem { base, offset },
                });
            }
            let base = b.tie(base);
            let next = base.write();
            b.push(Inst::StorePairBatch {
                base,
                first,
                second,
                advance,
            });
            return Ok(next);
        }
        assert!(rest.is_empty(), "a partial vector must be the only store");
        let mut next = base;
        for lane in 0..lanes as u8 {
            let base = b.tie(next);
            next = base.write();
            b.push(Inst::St1Lane {
                base,
                src: first,
                lane,
            });
        }
        Ok(next)
    }

    /// `umaxv` (a dead `True` arm: no lane is set) or `uminv` then `mvn` (a
    /// dead `False` arm: every lane is), `fmov` to a general register, and
    /// `cbz` on it.
    fn branch(b: &mut Builder<Self>, test: Test<Self>, edges: Edges) -> Result<(), CompileError> {
        let cond = materialize(b, test.cond)?;
        let reduce = match test.dead {
            IfArm::True => Lanewise::Umaxv,
            IfArm::False => Lanewise::Uminv,
        };
        let reduced = lanewise(b, reduce, cond);
        let bits = define(b, |dst| Inst::FmovToGp { dst, src: reduced });
        let bits = match test.dead {
            IfArm::True => bits,
            IfArm::False => {
                let inverted = b.tie(bits);
                let result = inverted.write();
                b.push(Inst::MvnW { dst: inverted });
                result
            }
        };
        let next = Target {
            label: edges.next,
            args: Vec::new(),
        };
        b.push(Inst::CbzFar {
            test: bits,
            taken: edges.taken,
            next,
        });
        Ok(())
    }

    fn jump(b: &mut Builder<Self>, to: Target, next: Label) {
        b.push(if to.label == next {
            Inst::Fallthrough { to }
        } else {
            Inst::B { to }
        });
    }

    /// The frame, and the pool's base: a rematerializable address, so it is
    /// placed where a constant is read and nowhere else.
    fn enter(b: &mut Builder<Self>) {
        b.push(Inst::Enter { size: FrameSize });
        let to = b.pool();
        let pool = define(b, |dst| Inst::AdrpAdd { dst, to });
        b.anchors().pool_base = Some(pool);
    }

    fn ret(b: &mut Builder<Self>) {
        b.push(Inst::Ret { size: FrameSize });
    }

    fn copy(b: &mut Spiller<'_, Self>, src: ValueName) -> ValueName {
        match src.class {
            ClassId::Vector => b.define::<Vector>(|dst| Inst::Mov {
                dst,
                src: src.typed(),
            }),
            ClassId::Pointer => b.define::<Pointer>(|dst| Inst::MovX {
                dst,
                src: src.typed(),
            }),
            ClassId::Integer => b.define::<Integer>(|dst| Inst::MovInt {
                dst,
                src: src.typed(),
            }),
            ClassId::Opmask | ClassId::Flags => {
                unreachable!("NEON has no {:?} to copy", src.class)
            }
        }
    }

    fn spill(b: &mut Spiller<'_, Self>, src: ValueName, slot: FrameSlot) {
        let name = slot.name();
        match src.class {
            ClassId::Vector if reaches(slot.offset()) => b.push(Inst::SpillQ {
                src: src.typed(),
                slot: name,
            }),
            ClassId::Vector => {
                let addr = deep(b, slot.offset());
                b.push(Inst::StrQ {
                    src: src.typed(),
                    addr,
                });
            }
            ClassId::Pointer => b.push(Inst::SpillPtr {
                src: src.typed(),
                slot: name,
            }),
            ClassId::Integer => b.push(Inst::SpillInt {
                src: src.typed(),
                slot: name,
            }),
            ClassId::Opmask | ClassId::Flags => {
                unreachable!("NEON has no {:?} to spill", src.class)
            }
        }
    }

    fn reload(b: &mut Spiller<'_, Self>, class: ClassId, slot: FrameSlot) -> ValueName {
        let name = slot.name();
        match class {
            ClassId::Vector if reaches(slot.offset()) => {
                b.define::<Vector>(|dst| Inst::ReloadQ { dst, slot: name })
            }
            ClassId::Vector => {
                let addr = deep(b, slot.offset());
                b.define::<Vector>(|dst| Inst::LdrQ { dst, addr })
            }
            ClassId::Pointer => b.define::<Pointer>(|dst| Inst::ReloadPtr { dst, slot: name }),
            ClassId::Integer => b.define::<Integer>(|dst| Inst::ReloadInt { dst, slot: name }),
            ClassId::Opmask | ClassId::Flags => unreachable!("NEON has no {class:?} to reload"),
        }
    }

    fn rematerializable(inst: &Inst<Selected>) -> bool {
        matches!(
            inst,
            Inst::ModImm { .. } | Inst::LoadConst { .. } | Inst::AdrpAdd { .. }
        )
    }

    fn reads_pool<S: Stage>(inst: &Inst<S>) -> bool {
        matches!(inst, Inst::LoadConst { .. })
    }

    fn reread(inst: &Inst<Selected>) -> Reread {
        match inst {
            Inst::ModImm { .. } => Reread::Idiom,
            Inst::LoadConst { .. } => Reread::Pool,
            // Recomputable, and priced as a reload all the same: every pool
            // load reads the pool's base, so it stays carried across loops.
            Inst::AdrpAdd { .. } => Reread::Slot,
            _ => Reread::Slot,
        }
    }

    fn retie_to_read(
        inst: &Inst<Selected>,
        _operands: &[Operand],
        new_tied_read: usize,
    ) -> Option<Inst<Selected>> {
        let Inst::Select {
            form,
            dst,
            src1,
            src2,
        } = inst
        else {
            return None;
        };
        // Walk order of `Inst::Select` is:
        //   [0] dst.read() (Read), [1] dst.write() (Tied { read: 0 }),
        //   [2] src1 (Read), [3] src2 (Read).
        // Decompose into canonical `(mask, if_true, if_false)` representing
        // `(mask & if_true) | (!mask & if_false)`.
        let d = dst.read();
        let (mask, if_true, if_false, new_form) = match (form, new_tied_read) {
            (SelectForm::Bsl, 2) => (d, *src1, *src2, SelectForm::Bif),
            (SelectForm::Bsl, 3) => (d, *src1, *src2, SelectForm::Bit),
            (SelectForm::Bit, 2) => (*src2, *src1, d, SelectForm::Bif),
            (SelectForm::Bit, 3) => (*src2, *src1, d, SelectForm::Bsl),
            (SelectForm::Bif, 2) => (*src2, d, *src1, SelectForm::Bit),
            (SelectForm::Bif, 3) => (*src2, d, *src1, SelectForm::Bsl),
            _ => return None,
        };
        let (new_read, new_src1, new_src2) = match new_form {
            SelectForm::Bsl => (mask, if_true, if_false),
            SelectForm::Bit => (if_false, if_true, mask),
            SelectForm::Bif => (if_true, if_false, mask),
        };
        Some(Inst::Select {
            form: new_form,
            dst: dst.retie(new_read),
            src1: new_src1,
            src2: new_src2,
        })
    }

    fn walk<T: Stage>(inst: &Inst<Selected>, f: &mut impl Rebind<T>) -> Inst<T> {
        inst.walk(f)
    }

    fn call_live<'a, 'm>(
        inst: &'a mut Inst<Bound<'m, Self>>,
    ) -> Option<&'a mut Option<super::RegisterMask>> {
        match inst {
            Inst::Call { live, .. } => Some(live),
            _ => None,
        }
    }

    fn encode_caller(
        inst: &Inst<Bound<'_, Self>>,
        out: &mut Encoding<'_>,
        defs: &super::Definitions,
    ) {
        match inst {
            Inst::Enter { size } => {
                debug_assert_eq!(
                    size.saved(),
                    [0; 4],
                    "CALLER_FILE preserves q8..q15 unconditionally in outer()"
                );
                outer(out, Transfer::Save);
                inst.assemble(out);
            }
            Inst::Ret { size } => {
                debug_assert_eq!(
                    size.saved(),
                    [0; 4],
                    "CALLER_FILE preserves q8..q15 unconditionally in outer()"
                );
                step_sp(ADD_SP, frame_bytes(size), &mut |w| word(out, w));
                outer(out, Transfer::Restore);
                word(out, RET);
            }
            Inst::Call {
                dst,
                ctx,
                x,
                y,
                symbol,
                live,
            } => {
                batch_call(
                    out,
                    CallSite {
                        symbol: *symbol,
                        dst: rd(dst),
                        ctx: rd(ctx),
                        point: [rd(x), rd(y)],
                        live: live.expect("unbound call liveness"),
                    },
                    defs[symbol].writes,
                );
            }
            _ => inst.assemble(out),
        }
    }

    fn encode(inst: &Inst<Bound<'_, Self>>, out: &mut Encoding<'_>) {
        inst.assemble(out);
    }

    fn constant_bytes(constant: PoolEntry) -> Vec<u8> {
        let mut bytes = Vec::new();
        emit_pool_entry(&mut bytes, constant);
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmov_imm8_common_values() {
        // Encodable values — imm8 derived from ARM ARM bit layout:
        //   f32 = [a][NOT(b)][bbbbb][cdefgh][19 zeros]
        //   imm8 = a:b:c:d:e:f:g:h
        let encode = |v: f32| try_encode_fmov_imm8(v.to_bits());
        assert_eq!(encode(2.0), Some(0x00)); // 0x40000000
        assert_eq!(encode(0.5), Some(0x60)); // 0x3F000000
        assert_eq!(encode(1.0), Some(0x70)); // 0x3F800000
        assert_eq!(encode(1.5), Some(0x78)); // 0x3FC00000
        assert_eq!(encode(-1.0), Some(0xF0)); // 0xBF800000
        assert_eq!(encode(-0.5), Some(0xE0)); // 0xBF000000
        assert_eq!(encode(-2.0), Some(0x80)); // 0xC0000000
        assert_eq!(encode(4.0), Some(0x10)); // 0x40800000

        // More encodable values
        assert_eq!(encode(3.0), Some(0x08)); // 0x40400000
        assert_eq!(encode(0.25), Some(0x50)); // 0x3E800000
        assert_eq!(encode(0.125), Some(0x40)); // 0x3E000000

        // Non-encodable values
        assert_eq!(encode(0.0), None);
        assert_eq!(encode(-0.0), None);
        assert_eq!(encode(0.1), None);
        assert_eq!(encode(f32::NAN), None);
        assert_eq!(encode(f32::INFINITY), None);
        assert_eq!(encode(100.0), None);
    }

    #[test]
    fn fmov_imm8_roundtrip() {
        // Every valid imm8 should encode a value that round-trips
        for imm8 in 0..=255u8 {
            let a = (imm8 >> 7) & 1;
            let b = (imm8 >> 6) & 1;
            let not_b = b ^ 1;
            let cdefgh = imm8 & 0x3F;

            let mut bits: u32 = 0;
            bits |= (a as u32) << 31;
            bits |= (not_b as u32) << 30;
            // bits[29:25] = bbbbb
            let rep5 = if b == 1 { 0x1F_u32 } else { 0x00 };
            bits |= rep5 << 25;
            bits |= (cdefgh as u32) << 19;
            // bits[18:0] = 0

            let val = f32::from_bits(bits);
            let result = try_encode_fmov_imm8(bits);
            assert_eq!(
                result,
                Some(imm8),
                "imm8={imm8:#04x} -> f32={val} ({bits:#010x}) did not roundtrip"
            );
        }
    }

    /// `bsl`/`bit`/`bif Vd.16B, Vn.16B, Vm.16B` on low and high registers,
    /// verified against `clang -target aarch64` + `objdump -d`.
    #[test]
    fn select_forms_encode_as_the_assembler_says() {
        let encode = |form: SelectForm, d: u32, n: u32, m: u32| {
            form as u32 | (d & 0x1F) | ((n & 0x1F) << 5) | ((m & 0x1F) << 16)
        };
        assert_eq!(encode(SelectForm::Bsl, 0, 1, 2), 0x6e62_1c20);
        assert_eq!(encode(SelectForm::Bit, 0, 1, 2), 0x6ea2_1c20);
        assert_eq!(encode(SelectForm::Bif, 0, 1, 2), 0x6ee2_1c20);
        assert_eq!(encode(SelectForm::Bsl, 17, 25, 9), 0x6e69_1f31);
        assert_eq!(encode(SelectForm::Bit, 17, 25, 9), 0x6ea9_1f31);
        assert_eq!(encode(SelectForm::Bif, 17, 25, 9), 0x6ee9_1f31);
    }

    /// Every `MOVI`/`MVNI` modified-immediate form verified against
    /// `clang -target arm64-apple-darwin` + `objdump -d`.
    #[test]
    fn mod_imm_forms_encode_as_the_assembler_says() {
        let cases: &[(u32, u32, u32)] = &[
            // (lane_bits, rd, expected_word)
            (0x0000_0000, 0, 0x4f00_0400),  // movi.4s v0, #0x0
            (0x0000_007F, 0, 0x4f03_07e0),  // movi.4s v0, #0x7f
            (0x0000_AB00, 3, 0x4f05_2563),  // movi.4s v3, #0xab, lsl #8
            (0x00CD_0000, 17, 0x4f06_45b1), // movi.4s v17, #0xcd, lsl #16
            (0xFF00_0000, 31, 0x4f07_67ff), // movi.4s v31, #0xff, lsl #24
            (0x0000_FEFF, 5, 0x4f07_c7c5),  // movi.4s v5, #0xfe, msl #8
            (0x007F_FFFF, 7, 0x4f03_d7e7),  // movi.4s v7, #0x7f, msl #16
            (0xFFFF_FFFF, 0, 0x6f00_0400),  // mvni.4s v0, #0x0
            (0x7FFF_FFFF, 2, 0x6f04_6402),  // mvni.4s v2, #0x80, lsl #24
            (0xFFFF_EDFF, 4, 0x6f00_2644),  // mvni.4s v4, #0x12, lsl #8
            (0xFFCB_FFFF, 6, 0x6f01_4686),  // mvni.4s v6, #0x34, lsl #16
            (0xFFFF_0000, 8, 0x6f07_c7e8),  // mvni.4s v8, #0xff, msl #8
            (0xFF80_0000, 9, 0x6f03_d7e9),  // mvni.4s v9, #0x7f, msl #16
            (0x0F0F_0F0F, 10, 0x4f00_e5ea), // movi.16b v10, #0x0f
            (0x00AA_00AA, 11, 0x4f05_854b), // movi.8h v11, #0xaa
            (0xBB00_BB00, 12, 0x4f05_a76c), // movi.8h v12, #0xbb, lsl #8
            (0xFF55_FF55, 13, 0x6f05_854d), // mvni.8h v13, #0xaa
            (0x44FF_44FF, 14, 0x6f05_a76e), // mvni.8h v14, #0xbb, lsl #8
            (0xFF00_00FF, 15, 0x6f04_e72f), // movi.2d v15, #0xff0000ffff0000ff
            (0x00FF_FF00, 16, 0x6f03_e4d0), // movi.2d v16, #0x00ffff0000ffff00
        ];
        for &(bits, reg, expected) in cases {
            let imm = ModImm::from_u32(bits)
                .unwrap_or_else(|| panic!("{bits:#010x} should encode as ModImm"));
            assert_eq!(imm.lane_bits(), bits, "{bits:#010x} decoded mismatch");
            assert_eq!(
                imm.word() | reg,
                expected,
                "bits={bits:#010x} rd={reg} form={:?}",
                imm.form()
            );
        }
        // Non-encodable patterns must fall back to the constant pool.
        for bits in [
            0x1234_5678,
            1.234_567_f32.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NAN.to_bits(),
            0x0102_0304,
        ] {
            assert_eq!(
                ModImm::from_u32(bits),
                None,
                "{bits:#010x} should require constant pool"
            );
        }
    }

    /// Exhaustive roundtrip law: every valid `(ModImmForm, imm8)` pair decodes
    /// to a 32-bit lane value that `ModImm::from_u32` re-encodes to an
    /// equivalent `ModImm` with the exact same `lane_bits()`.
    #[test]
    fn mod_imm_exhaustive_roundtrip() {
        const ALL_FORMS: [ModImmForm; 18] = [
            ModImmForm::MoviLsl0,
            ModImmForm::MoviLsl8,
            ModImmForm::MoviLsl16,
            ModImmForm::MoviLsl24,
            ModImmForm::MoviH0,
            ModImmForm::MoviH8,
            ModImmForm::MoviMsl8,
            ModImmForm::MoviMsl16,
            ModImmForm::MoviByte,
            ModImmForm::Fmov,
            ModImmForm::MvniLsl0,
            ModImmForm::MvniLsl8,
            ModImmForm::MvniLsl16,
            ModImmForm::MvniLsl24,
            ModImmForm::MvniH0,
            ModImmForm::MvniH8,
            ModImmForm::MvniMsl8,
            ModImmForm::MvniMsl16,
        ];
        for form in ALL_FORMS {
            for imm8 in 0..=255u8 {
                let original = ModImm::from_parts(form, imm8);
                let bits = original.lane_bits();
                let reencoded = ModImm::from_u32(bits).unwrap_or_else(|| {
                    panic!("{form:?} imm8={imm8:#04x} -> {bits:#010x} failed to re-encode")
                });
                assert_eq!(
                    reencoded.lane_bits(),
                    bits,
                    "{form:?} imm8={imm8:#04x} -> {bits:#010x} re-encoded to {reencoded:?}"
                );
            }
        }
        for nibble in 0..16u8 {
            let imm8 = nibble | (nibble << 4);
            let original = ModImm::from_parts(ModImmForm::MoviMask64, imm8);
            let bits = original.lane_bits();
            let reencoded = ModImm::from_u32(bits)
                .unwrap_or_else(|| panic!("MoviMask64 imm8={imm8:#04x} failed to re-encode"));
            assert_eq!(reencoded.lane_bits(), bits);
        }
    }

    /// `STP Q` (post-index and signed-offset), `LD1R {Vt.4S}, [Xn]`, and
    /// `ZIP1 .4S`/`.2D` verified against `clang -target arm64-apple-darwin` +
    /// `objdump -d` on both low and high registers.
    #[test]
    fn stp_ld1r_and_zip1_encode_as_the_assembler_says() {
        let stp_post = |t1: u32, t2: u32, n: u32, vectors: u32| {
            STP_Q_POST | StpImm7::new(vectors).field() | (t2 << 10) | (n << 5) | t1
        };
        let stp_off = |t1: u32, t2: u32, n: u32, offset: u32| {
            let imm7 = StpImm7::new(scaled(offset, Q_BYTES));
            STP_Q_OFFSET | imm7.field() | (t2 << 10) | (n << 5) | t1
        };
        assert_eq!(stp_post(0, 1, 0, 2), 0xac81_0400); // stp q0, q1, [x0], #32
        assert_eq!(stp_post(17, 25, 9, 4), 0xac82_6531); // stp q17, q25, [x9], #64
        assert_eq!(stp_post(2, 3, 1, 2), 0xac81_0c22); // stp q2, q3, [x1], #32
        assert_eq!(stp_off(2, 3, 1, 32), 0xad01_0c22); // stp q2, q3, [x1, #32]
        assert_eq!(stp_off(2, 3, 1, 1008), 0xad1f_8c22); // stp q2, q3, [x1, #1008]

        let ld1r = |t: u32, n: u32| LD1R_4S | (n << 5) | t;
        assert_eq!(ld1r(0, 0), 0x4d40_c800); // ld1r {v0.4s}, [x0]
        assert_eq!(ld1r(17, 9), 0x4d40_c931); // ld1r {v17.4s}, [x9]
        assert_eq!(ld1r(31, 17), 0x4d40_ca3f); // ld1r {v31.4s}, [x17]

        let alu_word = |op: Alu, d: u32, n: u32, m: u32| op as u32 | d | (n << 5) | (m << 16);
        assert_eq!(alu_word(Alu::Zip1S, 0, 1, 2), 0x4e82_3820);
        assert_eq!(alu_word(Alu::Zip1S, 17, 25, 9), 0x4e89_3b31);
        assert_eq!(alu_word(Alu::Zip1D, 0, 1, 2), 0x4ec2_3820);
        assert_eq!(alu_word(Alu::Zip1D, 17, 25, 9), 0x4ec9_3b31);
    }

    #[test]
    #[should_panic(expected = "an STP positive imm7 holds at most 63 vectors")]
    fn stp_imm7_refuses_overflow_into_sign_bit() {
        let _ = StpImm7::new(64);
    }

    /// `splat()` materializes bit/int immediates via `Inst::ModImm` with zero
    /// pool entries, `rematerializable == true`, `reads_pool == false`, and
    /// `reread == Reread::Idiom`.
    #[test]
    fn splat_movi_mvni_constants_are_zero_memory_rematerializable_idioms() {
        let (mut b, _) = Builder::<Neon>::new();
        Neon::enter(&mut b);
        let immediate_bits = [
            0x0000_0000u32,
            0xFFFF_FFFF,
            127,
            0x007F_FFFF,
            0xFF00_0000,
            0x8000_0000,
            0x7FFF_FFFF,
            0x0000_FFFF,
            0x0F0F_0F0F,
            0xFFFF_0000,
            0xFF80_0000,
            0xFF00_00FF,
            0x00FF_FF00,
        ];
        for bits in immediate_bits {
            let _ = splat(&mut b, bits).expect("splat");
            assert!(
                b.ends_rematerializable(),
                "{bits:#010x} must be rematerializable"
            );
        }
        Neon::ret(&mut b);
        let f = b.finish();
        assert!(
            f.constants.entries.is_empty(),
            "MOVI/MVNI immediates must not allocate constant pool entries"
        );
        let insts = &f.blocks[0].insts;
        // [0]=Enter, [1]=AdrpAdd, [2..2+N]=ModImm, last=Ret
        for (i, &bits) in immediate_bits.iter().enumerate() {
            let inst = &insts[2 + i].inst;
            assert!(
                matches!(inst, Inst::ModImm { imm, .. } if imm.lane_bits() == bits),
                "expected ModImm for {bits:#010x}"
            );
            assert!(Neon::rematerializable(inst));
            assert!(!Neon::reads_pool(inst));
            assert_eq!(Neon::reread(inst), Reread::Idiom);
        }
    }

    /// `Neon::store` emits `StoreBatch` for 1 vector, post-indexed `STP` for 2,
    /// `StrQ` + post-indexed `STP` for 3, and paired `StpQ` + post-indexed
    /// `STP` for 4 and 5.
    #[test]
    fn store_pairs_full_vector_batches_cleanly() {
        let build_store = |count: usize| {
            let (mut b, entry) = Builder::<Neon>::new();
            Neon::enter(&mut b);
            let mut vals = Vec::new();
            for i in 0..count {
                vals.push(NeonLane::Reg(splat(&mut b, i as u32).expect("const")));
            }
            let _ = Neon::store(&mut b, entry.out, &vals, 4).expect("store");
            Neon::ret(&mut b);
            b.finish()
        };

        let f1 = build_store(1);
        let s1 = &f1.blocks[0].insts[3..f1.blocks[0].insts.len() - 1];
        assert_eq!(s1.len(), 1);
        assert!(matches!(s1[0].inst, Inst::StoreBatch { bytes: 16, .. }));

        let f2 = build_store(2);
        let s2 = &f2.blocks[0].insts[4..f2.blocks[0].insts.len() - 1];
        assert_eq!(s2.len(), 1);
        assert!(matches!(
            s2[0].inst,
            Inst::StorePairBatch { advance, .. } if advance == StpImm7::new(2)
        ));

        let f3 = build_store(3);
        let s3 = &f3.blocks[0].insts[5..f3.blocks[0].insts.len() - 1];
        assert_eq!(s3.len(), 2);
        assert!(matches!(
            s3[0].inst,
            Inst::StrQ {
                addr: Mem { offset: 32, .. },
                ..
            }
        ));
        assert!(matches!(
            s3[1].inst,
            Inst::StorePairBatch { advance, .. } if advance == StpImm7::new(3)
        ));

        let f4 = build_store(4);
        let s4 = &f4.blocks[0].insts[6..f4.blocks[0].insts.len() - 1];
        assert_eq!(s4.len(), 2);
        assert!(matches!(
            s4[0].inst,
            Inst::StpQ {
                addr: Mem { offset: 32, .. },
                ..
            }
        ));
        assert!(matches!(
            s4[1].inst,
            Inst::StorePairBatch { advance, .. } if advance == StpImm7::new(4)
        ));

        let f5 = build_store(5);
        let s5 = &f5.blocks[0].insts[7..f5.blocks[0].insts.len() - 1];
        assert_eq!(s5.len(), 3);
        assert!(matches!(
            s5[0].inst,
            Inst::StpQ {
                addr: Mem { offset: 32, .. },
                ..
            }
        ));
        assert!(matches!(
            s5[1].inst,
            Inst::StrQ {
                addr: Mem { offset: 64, .. },
                ..
            }
        ));
        assert!(matches!(
            s5[2].inst,
            Inst::StorePairBatch { advance, .. } if advance == StpImm7::new(5)
        ));
    }

    /// `LaneOp::Uniform` emits `Ld1rS` whenever `addr.offset == 0` (element 0
    /// and page-aligned offsets past `MAX_IMM12`), and `LdrS` + `DupLane0`
    /// otherwise; `LaneOp::Broadcast` emits `AddLsl2` + `Ld1rS`; `LaneOp::Gather`
    /// loads directly into vector `S` regs and combines via a `Zip1S`/`Zip1D` tree.
    #[test]
    fn uniform_broadcast_and_gather_select_expected_neon_sequences() {
        let build_op = |make: fn(&mut Builder<Neon>, Entry)| {
            let (mut b, entry) = Builder::<Neon>::new();
            Neon::enter(&mut b);
            make(&mut b, entry);
            Neon::ret(&mut b);
            b.finish()
        };

        let fu0 = build_op(|b, entry| {
            let _ = Neon::lane(
                b,
                LaneOp::Uniform {
                    base: entry.ctx,
                    element: 0,
                },
            )
            .expect("u0");
        });
        let u0 = &fu0.blocks[0].insts[2..fu0.blocks[0].insts.len() - 1];
        assert_eq!(u0.len(), 1);
        assert!(matches!(u0[0].inst, Inst::Ld1rS { .. }));

        let fu1 = build_op(|b, entry| {
            let _ = Neon::lane(
                b,
                LaneOp::Uniform {
                    base: entry.ctx,
                    element: 1,
                },
            )
            .expect("u1");
        });
        let u1 = &fu1.blocks[0].insts[2..fu1.blocks[0].insts.len() - 1];
        assert_eq!(u1.len(), 2);
        assert!(matches!(
            u1[0].inst,
            Inst::LdrS {
                addr: Mem { offset: 4, .. },
                ..
            }
        ));
        assert!(matches!(u1[1].inst, Inst::DupLane0 { .. }));

        let fu4096 = build_op(|b, entry| {
            let _ = Neon::lane(
                b,
                LaneOp::Uniform {
                    base: entry.ctx,
                    element: 4096,
                },
            )
            .expect("u4096");
        });
        let u4096 = &fu4096.blocks[0].insts[2..fu4096.blocks[0].insts.len() - 1];
        assert_eq!(u4096.len(), 2);
        assert!(matches!(u4096[0].inst, Inst::AddImmHi { .. }));
        assert!(matches!(u4096[1].inst, Inst::Ld1rS { .. }));

        let fbcast = build_op(|b, entry| {
            let idx = NeonLane::Reg(splat(b, 0).expect("idx"));
            let _ = Neon::lane(
                b,
                LaneOp::Broadcast {
                    base: entry.ctx,
                    index: idx,
                },
            )
            .expect("bcast");
        });
        let bcast = &fbcast.blocks[0].insts[2..fbcast.blocks[0].insts.len() - 1];
        // [0]=ModImm(0), [1]=FcvtzsX, [2]=AddLsl2, [3]=Ld1rS
        assert_eq!(bcast.len(), 4);
        assert!(matches!(bcast[1].inst, Inst::FcvtzsX { .. }));
        assert!(matches!(bcast[2].inst, Inst::AddLsl2 { .. }));
        assert!(matches!(bcast[3].inst, Inst::Ld1rS { .. }));

        let fgather = build_op(|b, entry| {
            let idx = NeonLane::Reg(splat(b, 0).expect("idx"));
            let _ = Neon::lane(
                b,
                LaneOp::Gather {
                    base: entry.ctx,
                    index: idx,
                },
            )
            .expect("gather");
        });
        let gather = &fgather.blocks[0].insts[2..fgather.blocks[0].insts.len() - 1];
        // [0]=ModImm(0), [1]=Fcvtzs, then 4*(UmovW+LdrSIndexed) + 2*Zip1S + Zip1D = 12 gather insts
        assert_eq!(gather.len(), 13);
        let ldr_s_indexed = gather
            .iter()
            .filter(|p| matches!(p.inst, Inst::LdrSIndexed { .. }))
            .count();
        let zip1_s = gather
            .iter()
            .filter(|p| matches!(p.inst, Inst::Alu { op: Alu::Zip1S, .. }))
            .count();
        let zip1_d = gather
            .iter()
            .filter(|p| matches!(p.inst, Inst::Alu { op: Alu::Zip1D, .. }))
            .count();
        assert_eq!(ldr_s_indexed, 4);
        assert_eq!(zip1_s, 2);
        assert_eq!(zip1_d, 1);
    }

    /// Run `LinearScan` + `asm::assemble` on a hand-built `Function<Neon>` that
    /// exercises `ModImm`, `Ld1rS`, `AddLsl2` + `Ld1rS`, `Gather` (`LdrSIndexed`
    /// with `Zip1S` and `Zip1D`), `StpQ` (signed offset), and `StorePairBatch`
    /// (post-index), and verify the actual assembled 32-bit machine words
    /// emitted by `Inst::encode` (not just the bitfield helpers).
    #[test]
    fn assembled_machine_words_match_arm64_encodings() {
        use crate::emit::{asm, regalloc};
        use crate::pass::Pass;
        use pixelflow_search::egraph::decision::SearchModel;

        let (mut b, entry) = Builder::<Neon>::new();
        Neon::enter(&mut b);
        let mask = NeonLane::Reg(splat(&mut b, 0x007F_FFFF).expect("msl16"));
        let ones = NeonLane::Reg(splat(&mut b, 0xFFFF_FFFF).expect("mvni0"));
        let u0 = Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 0,
            },
        )
        .expect("u0");
        let bcast = Neon::lane(
            &mut b,
            LaneOp::Broadcast {
                base: entry.ctx,
                index: mask,
            },
        )
        .expect("bcast");
        let gath = Neon::lane(
            &mut b,
            LaneOp::Gather {
                base: entry.ctx,
                index: ones,
            },
        )
        .expect("gather");
        let sum = Neon::lane(&mut b, LaneOp::Binary(BinaryOp::Add, u0, bcast)).expect("sum");
        // Store 4 vectors so both `StpQ` (+32) and `StorePairBatch` (+64) emit.
        let _ = Neon::store(&mut b, entry.out, &[u0, bcast, gath, sum], 4).expect("store");
        Neon::ret(&mut b);

        let mut function = b.finish();
        function.scheduled.push(0);
        let pool = regalloc::resource::Pool::<Neon>::mint();
        let mut frame = regalloc::resource::Frame::empty(Neon::FILE.vector_bytes());
        let frame_bytes = regalloc::resource::FrameBytes::pending();
        let prices = SearchModel::default();
        let mut allocated = regalloc::LinearScan {
            pool: &pool,
            frame: &mut frame,
            frame_bytes: &frame_bytes,
            prices: &prices,
        }
        .run(function)
        .expect("allocate");
        let program = allocated.program();
        let assembled = asm::assemble(&program, |emitted, out| Neon::encode(&emitted.inst, out));

        let (chunks, rest) = assembled.code.as_chunks::<4>();
        assert!(rest.is_empty(), "AArch64 instructions are 4-byte aligned");
        let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();

        const RD_MASK: u32 = 0x1F;
        const TWO_REG_MASK: u32 = 0x03FF;
        const THREE_REG_MASK: u32 = 0x001F_03FF;
        const STP_REG_MASK: u32 = 0x0000_7FFF;

        // `movi.4s v, #0x7f, msl #16` and `mvni.4s v, #0`
        assert!(words.iter().any(|&w| (w & !RD_MASK) == 0x4f03_d7e0));
        assert!(words.iter().any(|&w| (w & !RD_MASK) == 0x6f00_0400));
        // `ld1r.4s {v}, [x]` (both Uniform offset 0 and Broadcast)
        assert_eq!(
            words
                .iter()
                .filter(|&&w| (w & !TWO_REG_MASK) == LD1R_4S)
                .count(),
            2
        );
        // `ldr s, [x, w, uxtw #2]`, `zip1.4s`, `zip1.2d`
        assert_eq!(
            words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == 0xBC60_5800)
                .count(),
            4
        );
        assert_eq!(
            words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == Alu::Zip1S as u32)
                .count(),
            2
        );
        assert_eq!(
            words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == Alu::Zip1D as u32)
                .count(),
            1
        );
        // `stp q, q, [x, #32]` (imm7 = 2 -> 0xad01_0000) and
        // `stp q, q, [x], #64` (imm7 = 4 -> 0xac82_0000)
        assert!(
            words
                .iter()
                .any(|&w| (w & !STP_REG_MASK) == (STP_Q_OFFSET | StpImm7::new(2).field())),
            "expected stp q, q, [x, #32] in {words:#010x?}"
        );
        assert!(
            words
                .iter()
                .any(|&w| (w & !STP_REG_MASK) == (STP_Q_POST | StpImm7::new(4).field())),
            "expected stp q, q, [x], #64 in {words:#010x?}"
        );
    }

    /// `fmls Vd.4S, Vn.4S, Vm.4S` and `bic`/`orn Vd.16B, Vn.16B, Vm.16B`
    /// assembled through `Neon::lane` -> `LinearScan` -> `Neon::encode`
    /// (exercising `Inst::Fmls` and `Inst::Alu` directly, not duplicated opcode
    /// literals), verified against `clang -target arm64-apple-darwin` + `objdump -d`.
    #[test]
    fn fmls_bic_and_orn_encode_as_the_assembler_says() {
        use crate::emit::{asm, regalloc};
        use crate::pass::Pass;
        use pixelflow_search::egraph::decision::SearchModel;

        // First verify the register-bitfield reference encodings from clang on
        // low (`v0, v1, v2`) and high (`v17, v25, v9`) registers.
        let expected_word = |base: u32, d: u32, n: u32, m: u32| {
            base | (d & 0x1F) | ((n & 0x1F) << 5) | ((m & 0x1F) << 16)
        };
        assert_eq!(expected_word(0x4EA0_CC00, 0, 1, 2), 0x4ea2_cc20);
        assert_eq!(expected_word(0x4EA0_CC00, 17, 25, 9), 0x4ea9_cf31);
        assert_eq!(expected_word(Alu::Bic as u32, 0, 1, 2), 0x4e62_1c20);
        assert_eq!(expected_word(Alu::Bic as u32, 17, 25, 9), 0x4e69_1f31);
        assert_eq!(expected_word(Alu::Orn as u32, 0, 1, 2), 0x4ee2_1c20);
        assert_eq!(expected_word(Alu::Orn as u32, 17, 25, 9), 0x4ee9_1f31);

        // Now assemble real `Inst::Fmls`, `Inst::Alu(Alu::Bic)`, and
        // `Inst::Alu(Alu::Orn)` through `Neon::encode` and verify the exact
        // 32-bit machine words produced for the allocator-assigned registers.
        let (mut b, entry) = Builder::<Neon>::new();
        Neon::enter(&mut b);
        let a = Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 0,
            },
        )
        .expect("a");
        let x = Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 1,
            },
        )
        .expect("x");
        let acc = Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 2,
            },
        )
        .expect("acc");
        let fmls = Neon::lane(&mut b, LaneOp::NegMulAdd(a, x, acc)).expect("fmls");
        let bic = Neon::lane(&mut b, LaneOp::BitAndNot(fmls, a)).expect("bic");
        let orn = Neon::lane(&mut b, LaneOp::BitOrNot(bic, x)).expect("orn");
        let _ = Neon::store(&mut b, entry.out, &[orn], 4).expect("store");
        Neon::ret(&mut b);

        let mut function = b.finish();
        function.scheduled.push(0);
        let pool = regalloc::resource::Pool::<Neon>::mint();
        let mut frame = regalloc::resource::Frame::empty(Neon::FILE.vector_bytes());
        let frame_bytes = regalloc::resource::FrameBytes::pending();
        let prices = SearchModel::default();
        let mut allocated = regalloc::LinearScan {
            pool: &pool,
            frame: &mut frame,
            frame_bytes: &frame_bytes,
            prices: &prices,
        }
        .run(function)
        .expect("allocate");
        let program = allocated.program();
        let assembled = asm::assemble(&program, |emitted, out| Neon::encode(&emitted.inst, out));
        let (chunks, rest) = assembled.code.as_chunks::<4>();
        assert!(rest.is_empty(), "AArch64 instructions are 4-byte aligned");
        let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();

        let (mut saw_fmls, mut saw_bic, mut saw_orn) = (false, false, false);
        for item in &program.text {
            let asm::Item::Inst(emitted) = item else {
                continue;
            };
            match &emitted.inst {
                Inst::Fmls { acc, a, b } => {
                    let want = expected_word(
                        0x4EA0_CC00,
                        u32::from(acc.number()),
                        u32::from(a.number()),
                        u32::from(b.number()),
                    );
                    assert_eq!(emitted.inst.encode(), want);
                    assert!(words.contains(&want), "missing fmls word {want:#010x}");
                    saw_fmls = true;
                }
                Inst::Alu {
                    op: Alu::Bic,
                    dst,
                    a,
                    b,
                } => {
                    let want = expected_word(
                        0x4E60_1C00,
                        u32::from(dst.number()),
                        u32::from(a.number()),
                        u32::from(b.number()),
                    );
                    assert_eq!(emitted.inst.encode(), want);
                    assert!(words.contains(&want), "missing bic word {want:#010x}");
                    saw_bic = true;
                }
                Inst::Alu {
                    op: Alu::Orn,
                    dst,
                    a,
                    b,
                } => {
                    let want = expected_word(
                        0x4EE0_1C00,
                        u32::from(dst.number()),
                        u32::from(a.number()),
                        u32::from(b.number()),
                    );
                    assert_eq!(emitted.inst.encode(), want);
                    assert!(words.contains(&want), "missing orn word {want:#010x}");
                    saw_orn = true;
                }
                _ => {}
            }
        }
        assert!(saw_fmls && saw_bic && saw_orn);
    }

    /// Every new NEON fusion encoding (`FMUL`/`FMLA`/`FMLS` by-element across
    /// lanes `0..4` and high registers `v16..v31`, all 5 `#0.0` compares,
    /// `FABD`, `FACGT`, `FACGE`) verified bit-for-bit against
    /// `clang -target arm64-apple-darwin` + `objdump -d`.
    #[test]
    fn neon_fuse_encodings_match_clang_objdump() {
        let elem = |base: u32, d: u32, n: u32, m: u32, lane: ElemLane| {
            base | lane.field() | ((m & 0x1F) << 16) | ((n & 0x1F) << 5) | (d & 0x1F)
        };
        // FMUL Vd.4S, Vn.4S, Vm.S[i] — low regs + high regs including vm >= 16!
        assert_eq!(elem(FMUL_ELEM_4S, 0, 1, 2, ElemLane::S0), 0x4f82_9020);
        assert_eq!(elem(FMUL_ELEM_4S, 0, 1, 2, ElemLane::S1), 0x4fa2_9020);
        assert_eq!(elem(FMUL_ELEM_4S, 0, 1, 2, ElemLane::S2), 0x4f82_9820);
        assert_eq!(elem(FMUL_ELEM_4S, 0, 1, 2, ElemLane::S3), 0x4fa2_9820);
        assert_eq!(elem(FMUL_ELEM_4S, 17, 25, 16, ElemLane::S0), 0x4f90_9331);
        assert_eq!(elem(FMUL_ELEM_4S, 17, 25, 31, ElemLane::S1), 0x4fbf_9331);
        assert_eq!(elem(FMUL_ELEM_4S, 31, 0, 20, ElemLane::S2), 0x4f94_981f);
        assert_eq!(elem(FMUL_ELEM_4S, 5, 18, 29, ElemLane::S3), 0x4fbd_9a45);

        // FMLA Vd.4S, Vn.4S, Vm.S[i] — low regs + high regs including vm >= 16!
        assert_eq!(elem(FMLA_ELEM_4S, 0, 1, 2, ElemLane::S0), 0x4f82_1020);
        assert_eq!(elem(FMLA_ELEM_4S, 0, 1, 2, ElemLane::S1), 0x4fa2_1020);
        assert_eq!(elem(FMLA_ELEM_4S, 0, 1, 2, ElemLane::S2), 0x4f82_1820);
        assert_eq!(elem(FMLA_ELEM_4S, 0, 1, 2, ElemLane::S3), 0x4fa2_1820);
        assert_eq!(elem(FMLA_ELEM_4S, 17, 25, 16, ElemLane::S0), 0x4f90_1331);
        assert_eq!(elem(FMLA_ELEM_4S, 17, 25, 31, ElemLane::S1), 0x4fbf_1331);
        assert_eq!(elem(FMLA_ELEM_4S, 31, 0, 20, ElemLane::S2), 0x4f94_181f);
        assert_eq!(elem(FMLA_ELEM_4S, 5, 18, 29, ElemLane::S3), 0x4fbd_1a45);

        // FMLS Vd.4S, Vn.4S, Vm.S[i] — low regs + high regs including vm >= 16!
        assert_eq!(elem(FMLS_ELEM_4S, 0, 1, 2, ElemLane::S0), 0x4f82_5020);
        assert_eq!(elem(FMLS_ELEM_4S, 0, 1, 2, ElemLane::S1), 0x4fa2_5020);
        assert_eq!(elem(FMLS_ELEM_4S, 0, 1, 2, ElemLane::S2), 0x4f82_5820);
        assert_eq!(elem(FMLS_ELEM_4S, 0, 1, 2, ElemLane::S3), 0x4fa2_5820);
        assert_eq!(elem(FMLS_ELEM_4S, 17, 25, 16, ElemLane::S0), 0x4f90_5331);
        assert_eq!(elem(FMLS_ELEM_4S, 17, 25, 31, ElemLane::S1), 0x4fbf_5331);
        assert_eq!(elem(FMLS_ELEM_4S, 31, 0, 20, ElemLane::S2), 0x4f94_581f);
        assert_eq!(elem(FMLS_ELEM_4S, 5, 18, 29, ElemLane::S3), 0x4fbd_5a45);

        // Compare against `#0.0` — low and high registers.
        let un = |op: Lanewise, d: u32, n: u32| op as u32 | ((n & 0x1F) << 5) | (d & 0x1F);
        assert_eq!(un(Lanewise::FcmgtZero, 0, 1), 0x4ea0_c820);
        assert_eq!(un(Lanewise::FcmgeZero, 0, 1), 0x6ea0_c820);
        assert_eq!(un(Lanewise::FcmeqZero, 0, 1), 0x4ea0_d820);
        assert_eq!(un(Lanewise::FcmleZero, 0, 1), 0x6ea0_d820);
        assert_eq!(un(Lanewise::FcmltZero, 0, 1), 0x4ea0_e820);
        assert_eq!(un(Lanewise::FcmgtZero, 17, 25), 0x4ea0_cb31);
        assert_eq!(un(Lanewise::FcmgeZero, 17, 25), 0x6ea0_cb31);
        assert_eq!(un(Lanewise::FcmeqZero, 17, 25), 0x4ea0_db31);
        assert_eq!(un(Lanewise::FcmleZero, 17, 25), 0x6ea0_db31);
        assert_eq!(un(Lanewise::FcmltZero, 17, 25), 0x4ea0_eb31);

        // FABD, FACGT, FACGE — low and high registers.
        let bin = |op: Alu, d: u32, n: u32, m: u32| {
            op as u32 | ((m & 0x1F) << 16) | ((n & 0x1F) << 5) | d
        };
        assert_eq!(bin(Alu::Fabd, 0, 1, 2), 0x6ea2_d420);
        assert_eq!(bin(Alu::Fabd, 17, 25, 31), 0x6ebf_d731);
        assert_eq!(bin(Alu::Facgt, 0, 1, 2), 0x6ea2_ec20);
        assert_eq!(bin(Alu::Facge, 0, 1, 2), 0x6e22_ec20);
        assert_eq!(bin(Alu::Facgt, 17, 25, 31), 0x6ebf_ef31);
        assert_eq!(bin(Alu::Facge, 17, 25, 31), 0x6e3f_ef31);

        // Assemble real `FmulElem`, `FmlaElem`, `FmlsElem`, `Fabd`, `Facgt`,
        // `Facge`, and `#0.0` compares through `LinearScan` -> `Neon::encode`
        // so `Inst::encode` itself is verified on every host ISA.
        use crate::emit::{asm, regalloc};
        use crate::pass::Pass;
        use pixelflow_ir::Lit;
        use pixelflow_search::egraph::decision::SearchModel;

        let (mut b, entry) = Builder::<Neon>::new();
        Neon::enter(&mut b);
        let x = Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 0,
            },
        )
        .expect("x");
        let y = Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 1,
            },
        )
        .expect("y");
        let c0 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.13579))).expect("c0");
        let c1 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.24681))).expect("c1");
        let c2 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.35791))).expect("c2");
        let zero = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.0))).expect("0");
        let m0 = Neon::lane(&mut b, LaneOp::Binary(BinaryOp::Mul, x, c0)).expect("fmul_elem");
        let m1 = Neon::lane(&mut b, LaneOp::MulAdd(y, c1, m0)).expect("fmla_elem");
        let m2 = Neon::lane(&mut b, LaneOp::NegMulAdd(x, c2, m1)).expect("fmls_elem");
        let d = Neon::lane_with_use(
            &mut b,
            LaneOp::Binary(BinaryOp::Sub, m2, y),
            UseKind::SingleLocal,
        )
        .expect("sub");
        let abd = Neon::lane(&mut b, LaneOp::Unary(UnaryOp::Abs, d)).expect("fabd");
        let ax = Neon::lane_with_use(&mut b, LaneOp::Unary(UnaryOp::Abs, x), UseKind::SingleLocal)
            .expect("ax");
        let ay = Neon::lane_with_use(&mut b, LaneOp::Unary(UnaryOp::Abs, y), UseKind::SingleLocal)
            .expect("ay");
        let acgt = Neon::lane(&mut b, LaneOp::Compare(CompareOp::Gt, ax, ay)).expect("facgt");
        let ax2 = Neon::lane_with_use(&mut b, LaneOp::Unary(UnaryOp::Abs, x), UseKind::SingleLocal)
            .expect("ax2");
        let ay2 = Neon::lane_with_use(&mut b, LaneOp::Unary(UnaryOp::Abs, y), UseKind::SingleLocal)
            .expect("ay2");
        let acge = Neon::lane(&mut b, LaneOp::Compare(CompareOp::Ge, ax2, ay2)).expect("facge");
        let gt0 = Neon::lane(&mut b, LaneOp::Compare(CompareOp::Gt, abd, zero)).expect("gt0");
        let combined = Neon::lane(&mut b, LaneOp::Binary(BinaryOp::BitOr, acgt, acge)).expect("or");
        let out = Neon::lane(&mut b, LaneOp::Binary(BinaryOp::BitOr, combined, gt0)).expect("out");
        let _ = Neon::store(&mut b, entry.out, &[out], 4).expect("store");
        Neon::ret(&mut b);

        let mut function = b.finish();
        function.scheduled.push(0);
        let pool = regalloc::resource::Pool::<Neon>::mint();
        let mut frame = regalloc::resource::Frame::empty(Neon::FILE.vector_bytes());
        let frame_bytes = regalloc::resource::FrameBytes::pending();
        let prices = SearchModel::default();
        let mut allocated = regalloc::LinearScan {
            pool: &pool,
            frame: &mut frame,
            frame_bytes: &frame_bytes,
            prices: &prices,
        }
        .run(function)
        .expect("allocate");
        let program = allocated.program();
        let assembled = asm::assemble(&program, |emitted, out| Neon::encode(&emitted.inst, out));
        let (chunks, rest) = assembled.code.as_chunks::<4>();
        assert!(rest.is_empty());
        let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();

        let (mut saw_fmul, mut saw_fmla, mut saw_fmls) = (false, false, false);
        let (mut saw_fabd, mut saw_facgt, mut saw_facge, mut saw_gt0) =
            (false, false, false, false);
        for item in &program.text {
            let asm::Item::Inst(emitted) = item else {
                continue;
            };
            match &emitted.inst {
                Inst::FmulElem {
                    dst,
                    a,
                    table,
                    lane,
                } => {
                    let want = elem(
                        FMUL_ELEM_4S,
                        u32::from(dst.number()),
                        u32::from(a.number()),
                        u32::from(table.number()),
                        *lane,
                    );
                    assert_eq!(emitted.inst.encode(), want);
                    assert!(words.contains(&want));
                    saw_fmul = true;
                }
                Inst::FmlaElem {
                    acc,
                    a,
                    table,
                    lane,
                } => {
                    let want = elem(
                        FMLA_ELEM_4S,
                        u32::from(acc.number()),
                        u32::from(a.number()),
                        u32::from(table.number()),
                        *lane,
                    );
                    assert_eq!(emitted.inst.encode(), want);
                    assert!(words.contains(&want));
                    saw_fmla = true;
                }
                Inst::FmlsElem {
                    acc,
                    a,
                    table,
                    lane,
                } => {
                    let want = elem(
                        FMLS_ELEM_4S,
                        u32::from(acc.number()),
                        u32::from(a.number()),
                        u32::from(table.number()),
                        *lane,
                    );
                    assert_eq!(emitted.inst.encode(), want);
                    assert!(words.contains(&want));
                    saw_fmls = true;
                }
                Inst::Alu {
                    op: op @ (Alu::Fabd | Alu::Facgt | Alu::Facge),
                    dst,
                    a,
                    b,
                } => {
                    let want = bin(
                        *op,
                        u32::from(dst.number()),
                        u32::from(a.number()),
                        u32::from(b.number()),
                    );
                    assert_eq!(emitted.inst.encode(), want);
                    assert!(words.contains(&want));
                    match op {
                        Alu::Fabd => saw_fabd = true,
                        Alu::Facgt => saw_facgt = true,
                        Alu::Facge => saw_facge = true,
                        _ => {}
                    }
                }
                Inst::Unary {
                    op: Lanewise::FcmgtZero,
                    dst,
                    src,
                } => {
                    let want = un(
                        Lanewise::FcmgtZero,
                        u32::from(dst.number()),
                        u32::from(src.number()),
                    );
                    assert_eq!(emitted.inst.encode(), want);
                    assert!(words.contains(&want));
                    saw_gt0 = true;
                }
                _ => {}
            }
        }
        assert!(
            saw_fmul && saw_fmla && saw_fmls && saw_fabd && saw_facgt && saw_facge && saw_gt0,
            "missing assembled NEON fusion insts: \
             fmul={saw_fmul} fmla={saw_fmla} fmls={saw_fmls} \
             fabd={saw_fabd} facgt={saw_facgt} facge={saw_facge} gt0={saw_gt0}"
        );
    }

    /// Single-pass `Neon::lane_with_use` selects `FmulElem`/`FmlaElem`/
    /// `FmlsElem` with 4-scalar `ConstPack` packing + dedup (excluding
    /// `ModImm`), `#0.0` compares in both operand orders, `FABD`, and
    /// `FACGT`/`FACGE` (while refusing negative constants and never
    /// duplicating `Shared` defs).
    #[test]
    fn single_pass_neon_selector_fuses_packs_fabd_fac_and_zero_compares() {
        use pixelflow_ir::Lit;

        let (mut b, entry) = Builder::<Neon>::new();
        Neon::enter(&mut b);
        let x = Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 0,
            },
        )
        .expect("x");
        let y = Neon::lane(
            &mut b,
            LaneOp::Uniform {
                base: entry.ctx,
                element: 1,
            },
        )
        .expect("y");

        // 6 distinct non-ModImm constants + duplicates + 1 ModImm (2.0).
        let c0 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.111_111))).expect("c0");
        let c1 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.222_222))).expect("c1");
        let c2 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.333_333))).expect("c2");
        let c3 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.444_444))).expect("c3");
        let c4 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.555_555))).expect("c4");
        let c5 = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.666_666))).expect("c5");
        let two = Neon::lane(&mut b, LaneOp::Const(Lit::Real(2.0))).expect("2.0");
        let zero = Neon::lane(&mut b, LaneOp::Const(Lit::Real(0.0))).expect("0.0");
        let neg_one = Neon::lane(&mut b, LaneOp::Const(Lit::Real(-1.0))).expect("-1.0");

        let p0 = Neon::lane(&mut b, LaneOp::Binary(BinaryOp::Mul, x, c0)).expect("p0");
        let p1 = Neon::lane(&mut b, LaneOp::MulAdd(c1, x, p0)).expect("p1");
        let p2 = Neon::lane(&mut b, LaneOp::MulAdd(x, c2, p1)).expect("p2");
        let p3 = Neon::lane(&mut b, LaneOp::MulAdd(c3, x, p2)).expect("p3");
        let p4 = Neon::lane(&mut b, LaneOp::MulAdd(x, c0, p3)).expect("p4 dedup");
        let p5 = Neon::lane(&mut b, LaneOp::MulAdd(x, c4, p4)).expect("p5 pack2");
        let p6 = Neon::lane(&mut b, LaneOp::NegMulAdd(c5, x, p5)).expect("p6 fmls pack2");
        let p7 = Neon::lane(&mut b, LaneOp::NegMulAdd(x, c1, p6)).expect("p7 fmls dedup");
        let p8 = Neon::lane(&mut b, LaneOp::NegMulAdd(x, two, p7)).expect("p8 fmls modimm");
        let p9 = Neon::lane(&mut b, LaneOp::Binary(BinaryOp::Mul, p8, two)).expect("p9 modimm");

        // FABD: SingleLocal Sub -> Abs.
        let sub_local = Neon::lane_with_use(
            &mut b,
            LaneOp::Binary(BinaryOp::Sub, x, y),
            UseKind::SingleLocal,
        )
        .expect("sub_local");
        let abd = Neon::lane(&mut b, LaneOp::Unary(UnaryOp::Abs, sub_local)).expect("abd");

        // Shared Sub must emit FSUB eagerly, NOT FABD.
        let sub_shared =
            Neon::lane_with_use(&mut b, LaneOp::Binary(BinaryOp::Sub, x, y), UseKind::Shared)
                .expect("sub_shared");
        let abs_shared =
            Neon::lane(&mut b, LaneOp::Unary(UnaryOp::Abs, sub_shared)).expect("abs_shared");

        // FACGT / FACGE on two PendingAbs, and PendingAbs vs positive ModImm,
        // vs negative constant (must NOT fuse to FAC*).
        let ax1 = Neon::lane_with_use(&mut b, LaneOp::Unary(UnaryOp::Abs, x), UseKind::SingleLocal)
            .expect("ax1");
        let ay1 = Neon::lane_with_use(&mut b, LaneOp::Unary(UnaryOp::Abs, y), UseKind::SingleLocal)
            .expect("ay1");
        let acgt = Neon::lane(&mut b, LaneOp::Compare(CompareOp::Gt, ax1, ay1)).expect("acgt");
        let ax2 = Neon::lane_with_use(&mut b, LaneOp::Unary(UnaryOp::Abs, x), UseKind::SingleLocal)
            .expect("ax2");
        let acle_pos = Neon::lane(&mut b, LaneOp::Compare(CompareOp::Le, ax2, two)).expect("acle");
        let ax3 = Neon::lane_with_use(&mut b, LaneOp::Unary(UnaryOp::Abs, x), UseKind::SingleLocal)
            .expect("ax3");
        let cmp_neg =
            Neon::lane(&mut b, LaneOp::Compare(CompareOp::Gt, ax3, neg_one)).expect("cmp_neg");

        // Compare against `#0.0` in both operand orders (Zero never materialized!).
        let gt_z = Neon::lane(&mut b, LaneOp::Compare(CompareOp::Gt, x, zero)).expect("x > 0");
        let z_lt = Neon::lane(&mut b, LaneOp::Compare(CompareOp::Lt, zero, y)).expect("0 < y");
        let ne_z = Neon::lane(&mut b, LaneOp::Compare(CompareOp::Ne, x, zero)).expect("x != 0");

        let _ = (
            p9, abd, abs_shared, acgt, acle_pos, cmp_neg, gt_z, z_lt, ne_z,
        );
        Neon::ret(&mut b);
        let f = b.finish();
        let insts = &f.blocks[0].insts;

        // Exactly 2 packed pool entries: [c0, c1, c2, c3] and [c4, c5, 0, 0].
        assert_eq!(f.constants.entries.len(), 2);
        assert_eq!(
            f.constants.entries[0].1,
            [
                0.111_111_f32.to_bits(),
                0.222_222_f32.to_bits(),
                0.333_333_f32.to_bits(),
                0.444_444_f32.to_bits(),
            ]
        );
        assert_eq!(
            f.constants.entries[1].1,
            [0.555_555_f32.to_bits(), 0.666_666_f32.to_bits(), 0, 0]
        );

        let fmul_elem = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::FmulElem { .. }))
            .count();
        let fmla_elem = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::FmlaElem { .. }))
            .count();
        let fmls_elem = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::FmlsElem { .. }))
            .count();
        let fmls_plain = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::Fmls { .. }))
            .count();
        let fmul_plain = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::Alu { op: Alu::Fmul, .. }))
            .count();
        let fabd = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::Alu { op: Alu::Fabd, .. }))
            .count();
        let fsub = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::Alu { op: Alu::Fsub, .. }))
            .count();
        let facgt = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::Alu { op: Alu::Facgt, .. }))
            .count();
        let facge = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::Alu { op: Alu::Facge, .. }))
            .count();
        let fcmgt_zero = insts
            .iter()
            .filter(|p| {
                matches!(
                    p.inst,
                    Inst::Unary {
                        op: Lanewise::FcmgtZero,
                        ..
                    }
                )
            })
            .count();
        let fcmeq_zero = insts
            .iter()
            .filter(|p| {
                matches!(
                    p.inst,
                    Inst::Unary {
                        op: Lanewise::FcmeqZero,
                        ..
                    }
                )
            })
            .count();
        let zero_modimm = insts
            .iter()
            .filter(|p| matches!(p.inst, Inst::ModImm { imm, .. } if imm.lane_bits() == 0))
            .count();
        let fabs_count = insts
            .iter()
            .filter(|p| {
                matches!(
                    p.inst,
                    Inst::Unary {
                        op: Lanewise::Fabs,
                        ..
                    }
                )
            })
            .count();

        assert_eq!(fmul_elem, 1);
        assert_eq!(fmla_elem, 5); // c1, c2, c3, dedup c0, c4
        assert_eq!(fmls_elem, 2); // c5 (pack2 lane 1) + dedup c1 (pack1 lane 1)
        assert_eq!(fmls_plain, 1); // ModImm 2.0 stayed plain Fmls
        assert_eq!(fmul_plain, 1); // ModImm 2.0 stayed plain Fmul
        assert_eq!(fabd, 1);
        assert_eq!(fsub, 1); // only sub_shared
        assert_eq!(facgt, 1); // |x| > |y|
        assert_eq!(facge, 1); // |x| <= 2.0 -> FACGE(2.0, x)
        assert_eq!(fcmgt_zero, 2); // x > 0 AND 0 < y
        assert_eq!(fcmeq_zero, 1); // x != 0 -> FCMEQ #0.0 + NOT
        assert_eq!(
            zero_modimm, 0,
            "Zero must never be materialized for #0.0 compares"
        );
        assert_eq!(
            fabs_count, 2,
            "expected FABS only for abs_shared and cmp_neg (|x| > -1.0)"
        );
    }

    /// `STP D`/`LDP D`/`STR D`/`LDR D` words emitted by `transfer_words` for
    /// `Spill::Double`, verified against `clang -target arm64-apple-darwin` +
    /// `objdump -d` across even, odd, and full `d8..d15` masks.
    #[test]
    fn callee_saved_double_transfers_encode_as_the_assembler_says() {
        let emit = |direction: Transfer, mask: u32| {
            let mut words = Vec::new();
            transfer_words(direction, Spill::Double { mask, offset: 0 }, &mut |w| {
                words.push(w)
            });
            words
        };
        // Full 8-register mask (`d8..d15`): four paired `stp`/`ldp d`.
        assert_eq!(
            emit(Transfer::Save, 0xFF << 8),
            alloc::vec![0x6d00_27e8, 0x6d01_2fea, 0x6d02_37ec, 0x6d03_3fee]
        );
        assert_eq!(
            emit(Transfer::Restore, 0xFF << 8),
            alloc::vec![0x6d40_27e8, 0x6d41_2fea, 0x6d42_37ec, 0x6d43_3fee]
        );
        // Single register (`d8`): `str d8, [sp]` / `ldr d8, [sp]`.
        assert_eq!(emit(Transfer::Save, 1 << 8), alloc::vec![0xfd00_03e8]);
        assert_eq!(emit(Transfer::Restore, 1 << 8), alloc::vec![0xfd40_03e8]);
        // Odd 3-register mask (`d8, d9, d10`): `stp d8, d9, [sp]; str d10, [sp, #16]`.
        assert_eq!(
            emit(Transfer::Save, (1 << 8) | (1 << 9) | (1 << 10)),
            alloc::vec![0x6d00_27e8, 0xfd00_0bea]
        );
        assert_eq!(
            emit(Transfer::Restore, (1 << 8) | (1 << 9) | (1 << 10)),
            alloc::vec![0x6d40_27e8, 0xfd40_0bea]
        );
        // Odd 7-register mask (`d8..d13, d15`): 3 pairs + `str d15, [sp, #48]`.
        assert_eq!(
            emit(Transfer::Save, (0x3F << 8) | (1 << 15)),
            alloc::vec![0x6d00_27e8, 0x6d01_2fea, 0x6d02_37ec, 0xfd00_1bef]
        );
        assert_eq!(
            emit(Transfer::Restore, (0x3F << 8) | (1 << 15)),
            alloc::vec![0x6d40_27e8, 0x6d41_2fea, 0x6d42_37ec, 0xfd40_1bef]
        );
    }

    #[test]
    fn vector_pair_transfers_encode_through_table_ops() {
        let emit = |direction, mask, offset| {
            let mut words = Vec::new();
            transfer_words(direction, Spill::Vector { mask, offset }, &mut |w| {
                words.push(w)
            });
            words
        };
        // `stp q0, q1, [sp, #32]` / `ldp q0, q1, [sp, #32]`
        assert_eq!(emit(Transfer::Save, 0b11, 32), alloc::vec![0xad01_07e0]);
        assert_eq!(emit(Transfer::Restore, 0b11, 32), alloc::vec![0xad41_07e0]);
        // Odd 3-register spill: `stp q0, q1, [sp]; str q2, [sp, #32]`.
        assert_eq!(
            emit(Transfer::Save, 0b111, 0),
            alloc::vec![0xad00_07e0, 0x3d80_0be2]
        );
        assert_eq!(
            emit(Transfer::Restore, 0b111, 0),
            alloc::vec![0xad40_07e0, 0x3dc0_0be2]
        );
    }
}

// =============================================================================
// Branches as program items
// =============================================================================

/// Where a branch keeps its displacement, and how far it reaches.
///
/// A64 has no single `rel32`: `B` carries a 26-bit word displacement in the low
/// bits, and `B.cond`/`CBZ`/`CBNZ` carry a 19-bit one starting at bit 5. Two
/// fields, two ranges — so which one a branch uses is part of what the branch
/// *is*, and a branch whose reach must not depend on what it spans is a `B`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct DispField {
    /// Bit position of the field's low end.
    shift: u32,
    /// Field width in bits.
    bits: u32,
}

impl DispField {
    /// `B`'s imm26, at bit 0 — ±128 MiB.
    const IMM26: Self = Self { shift: 0, bits: 26 };
    /// `B.cond`'s and `CBZ`/`CBNZ`'s imm19, at bit 5 — ±1 MiB.
    const IMM19: Self = Self { shift: 5, bits: 19 };

    /// Overwrite this field of the instruction word at `at` so the branch
    /// reaches `target`, leaving every other bit — opcode, condition, register
    /// — exactly as placed.
    ///
    /// # Panics
    ///
    /// If the displacement is not a whole number of instructions, or does not
    /// fit. The first is a bug in this crate; the second is a real limit of the
    /// encoding. A guard does not meet it: [`Inst::CbzFar`] jumps with a `B`,
    /// ±128 MiB, and no emitter verb branches with a `B.cond`.
    fn write(self, code: &mut [u8], at: usize, target: usize) {
        let bytes = target as i64 - at as i64;
        assert!(
            bytes % 4 == 0,
            "aarch64 branch displacement is not a whole number of instructions"
        );
        let words = bytes / 4;
        let limit = 1i64 << (self.bits - 1);
        assert!(
            (-limit..limit).contains(&words),
            "branch displacement {words} does not fit {} bits",
            self.bits
        );
        let mask = ((1u32 << self.bits) - 1) << self.shift;
        let field = ((words as u32) << self.shift) & mask;
        let existing = u32::from_le_bytes([code[at], code[at + 1], code[at + 2], code[at + 3]]);
        code[at..at + 4].copy_from_slice(&((existing & !mask) | field).to_le_bytes());
    }
}

/// `sub sp, sp, #1, lsl 12`: `SUB (immediate)` with `sh = 1` and `imm12 = 1`,
/// 4096 bytes, `Rn = Rd = sp`.
const SUB_SP_PAGE: u32 = SUB_SP | SHIFT_12 | (1 << 10);

/// `str xzr, [sp]`: `STR Xt, [Xn]` with `Rt = xzr` and `Rn = sp`.
const STR_XZR_SP: u32 = 0xF900_0000 | SP_RN | XZR_RT;

/// `CBZ Wt`'s opcode with the register and displacement fields clear:
/// `sf = 0` (a W register) and `011010`, then `op` in bit 24.
const CBZ_W_OPCODE: u32 = 0x3400_0000;
/// `op`, bit 24 of `CBZ`/`CBNZ`: clear branches on zero, set on non-zero. The
/// whole difference between the two instructions.
const CB_OP_NONZERO: u32 = 1 << 24;

/// How far the `CBNZ` of a [`Inst::CbzFar`] jumps, in words: over the `B`
/// that follows it, to the instruction after the pair.
const CBNZ_SKIPS_B: u32 = 2;

/// Encode `ext Vd.16B, Vn.16B, Vm.16B, #imm4`.
///
/// # Panics
///
/// If `imm4` is 16 or greater (the 4-bit immediate field would spill into
/// adjacent encoding bits).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "assembler-only primitive, not yet selected by upstream"
    )
)]
fn encode_ext_16b(dst: u32, [a, b]: [u32; 2], imm4: u8) -> u32 {
    assert!(dst < 32 && a < 32 && b < 32, "NEON register out of range");
    assert!(imm4 < 16, "ext imm4 must be in 0..16, got {imm4}");
    0x6E00_0000 | (u32::from(imm4) << 11) | (b << 16) | (a << 5) | dst
}

#[cfg(test)]
mod disp_field_tests {
    use super::*;

    #[test]
    #[should_panic(expected = "does not fit 19 bits")]
    fn a_conditional_refuses_what_it_cannot_reach() {
        let mut code = alloc::vec![0u8; 4];
        DispField::IMM19.write(&mut code, 0, 1 << 20);
    }

    /// A64 is fixed-width, so a displacement that is not a whole number of
    /// instructions means this crate laid something out unaligned.
    #[test]
    #[should_panic(expected = "not a whole number of instructions")]
    fn an_unaligned_displacement_is_a_bug() {
        let mut code = alloc::vec![0u8; 4];
        DispField::IMM26.write(&mut code, 0, 2);
    }

    /// `tbx`, `ext`, `rev32`/`rev64`, `frintn`, `sdot`, and `udot` verified
    /// against `clang -target aarch64-unknown-linux-gnu -march=armv8.2-a+dotprod`
    /// + `objdump -d`.
    #[test]
    fn neon_extended_primitives_encode_as_the_assembler_says() {
        let rrr = |op: Alu, d: u32, n: u32, m: u32| {
            op as u32 | (d & 0x1F) | ((n & 0x1F) << 5) | ((m & 0x1F) << 16)
        };
        let rr = |op: Lanewise, d: u32, n: u32| op as u32 | (d & 0x1F) | ((n & 0x1F) << 5);

        assert_eq!(rrr(Alu::Tbx, 0, 1, 2), 0x4e02_1020);
        assert_eq!(rrr(Alu::Tbx, 17, 25, 9), 0x4e09_1331);
        assert_eq!(encode_ext_16b(0, [1, 2], 7), 0x6e02_3820);
        assert_eq!(encode_ext_16b(17, [25, 9], 15), 0x6e09_7b31);
        assert_eq!(rr(Lanewise::Rev32B, 0, 2), 0x6e20_0840);
        assert_eq!(rr(Lanewise::Rev64B, 0, 2), 0x4e20_0840);
        assert_eq!(rr(Lanewise::Rev64S, 0, 2), 0x4ea0_0840);
        assert_eq!(rr(Lanewise::Frintn, 0, 2), 0x4e21_8840);
        assert_eq!(rrr(Alu::Sdot, 0, 1, 2), 0x4e82_9420);
        assert_eq!(rrr(Alu::Udot, 0, 1, 2), 0x6e82_9420);
        assert_eq!(rrr(Alu::Sdot, 17, 25, 9), 0x4e89_9731);
        assert_eq!(rrr(Alu::Udot, 17, 25, 9), 0x6e89_9731);
    }
}
