//! x86-64 leaf encoders: what the AVX2 and AVX-512 tiers share.
//!
//! What is here is the *architecture's*: [`Gp`], the general-register
//! instructions the loop nest and the store's address arithmetic are made
//! of (branches, the pointer class's loads and stores and the frame among
//! them), the memory-operand tail (`Mem`, `Disp`), and the vector encoder
//! ([`Opcode`]) both tiers are written with: VEX and EVEX are two prefixes
//! ([`Scheme`]) on one instruction set, so the instructions and their operand
//! forms are named here once. So are the selection rules the tiers agree on
//! (`impl IsaBackend for` every [`X86`]): a tier chooses a prefix, the
//! instructions only it has, and the few hooks where it selects differently;
//! the vector width is the tier's, not this file's.

use super::asm::Encoding;
use super::build::{Builder, Def, Spiller};
use super::regalloc::resource::{FrameSlot, In, InOut, Out};
use super::register_file::{EntryRegisters, Members, RegisterFile};
use super::{
    Bound, Cell, Class, ClassId, Edges, EncodedInst, Flags, FrameSize, Integer, IsaBackend, Label,
    LaneOp, Operand, Pointer, Rebind, Reread, STACK_PAGE, Selected, Stage, Target, Test, Value,
    ValueName, Vector, frame_bytes, slot_disp,
};
use crate::codegen::error::CompileError;
use crate::codegen::program::{
    BinaryOp, CompareOp, Comparison, LanePair, Relation, ShiftOp, UnaryOp,
};
use crate::ir::kind::{OpKind, OpSet};
use alloc::vec::Vec;

// =============================================================================
// The pointer class: an address between a general register and memory
// =============================================================================

/// Bytes per pointer in the context array.
pub(super) const PTR_BYTES: i32 = 8;

// =============================================================================
// General-purpose registers
// =============================================================================

/// An x86-64 general-register instruction.
///
/// Generic over what its operands are ([`Stage`]); a field is declared by the
/// class of what it holds, so `lea`'s base is a `Pointer` and its index an
/// `Integer`, and `imul` cannot be handed an address. An instruction that
/// writes `EFLAGS` says so with a `flags` field.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Gp<S: Stage> {
    /// `mov dst, src`
    Mov {
        dst: S::Write<Pointer>,
        src: S::Read<Pointer>,
    },
    /// `mov dst, src`, an integer between registers: the same bytes as
    /// [`Gp::Mov`], and not the same instruction, because an address and an
    /// integer are different classes.
    MovInt {
        dst: S::Write<Integer>,
        src: S::Read<Integer>,
    },
    /// `mov r32, imm32`: zero-extended into the 64-bit register.
    MovImm32 { dst: S::Write<Integer>, imm: u32 },
    /// `movabs dst, imm64`
    Movabs { dst: S::Write<Integer>, imm: u64 },
    /// `imul dst, src`: the two-operand 64-bit multiply.
    Imul {
        dst: S::Tie<Integer>,
        src: S::Read<Integer>,
        flags: S::Write<Flags>,
    },
    /// `add dst, src`
    Add {
        dst: S::Tie<Integer>,
        src: S::Read<Integer>,
        flags: S::Write<Flags>,
    },
    /// `lea dst, [base + index*4]`: the element address of a plane of `f32`s.
    Lea4 {
        dst: S::Write<Pointer>,
        base: S::Read<Pointer>,
        index: S::Read<Integer>,
    },
    /// `mov dst, [base + disp32]`: a pointer from the context array or a
    /// frame slot.
    MovLoad {
        dst: S::Write<Pointer>,
        src: Mem<S, Imm32>,
    },
    /// `mov [rsp + slot], src`: the allocator's spill of an address.
    SpillPtr {
        src: S::Read<Pointer>,
        slot: S::Slot,
    },
    /// `mov dst, [rsp + slot]`: the allocator's reload of an address.
    ReloadPtr {
        dst: S::Write<Pointer>,
        slot: S::Slot,
    },
    /// `mov [rsp + slot], src`: the allocator's spill of an integer.
    SpillInt {
        src: S::Read<Integer>,
        slot: S::Slot,
    },
    /// `mov dst, [rsp + slot]`: the allocator's reload of an integer.
    ReloadInt {
        dst: S::Write<Integer>,
        slot: S::Slot,
    },
    Bump {
        dst: S::Tie<Pointer>,
        bytes: u8,
        flags: S::Write<Flags>,
    },
    Advance {
        dst: S::Tie<Integer>,
        stride: u8,
        flags: S::Write<Flags>,
    },
    CompareIndex {
        index: S::Read<Integer>,
        end: S::Read<Integer>,
        flags: S::Write<Flags>,
    },
    /// `test src32, src32`: ZF iff the low half is zero.
    Test {
        flags: S::Write<Flags>,
        src: S::Read<Integer>,
    },
    /// `cmp src8, imm8`: ZF iff the low byte is `imm`. Unlike `cmp src32,
    /// imm8` (sign-extending `83 /7`), it compares the raw byte, which is what
    /// an 8-lane all-true check (`movmskps`'s `0xFF`) needs: the extension
    /// would compare against `0xFFFFFFFF`, which a zero-extended mask can
    /// never equal.
    CmpByte {
        flags: S::Write<Flags>,
        src: S::Read<Integer>,
        imm: u8,
    },
    /// `jcc rel32`. `next` is the position laid out right after it, where the
    /// branch falls through to: it encodes to nothing.
    Jcc {
        cond: Cond,
        flags: S::Read<Flags>,
        taken: S::Target,
        next: S::Target,
    },
    /// `jmp rel32`.
    Jmp { to: S::Target },
    /// Go to the position laid out right after this instruction: encodes to
    /// nothing, and is what a transfer to the next block is.
    Fallthrough { to: S::Target },
    /// `sub rsp, imm32`: the function's frame, a page at a time past one page
    /// ([`enter_probing`]).
    Enter {
        size: S::FrameSize,
        flags: S::Write<Flags>,
    },
    /// `add rsp, imm32; vzeroupper; ret`: the function's one exit.
    ///
    /// The caller is Rust built for baseline x86-64, so its floating point is
    /// legacy SSE, and Intel cores charge legacy-SSE code for vector registers
    /// whose upper halves a VEX or EVEX instruction left dirty — a state
    /// transition on older cores, a false dependency and a merge per
    /// instruction on Skylake and later — until something clears them, which
    /// nothing in a Rust caller does. So the kernel clears them on the way
    /// out. Nothing is lost: the collapse ABI returns nothing in a vector
    /// register, and every result is already stored.
    ///
    /// Measured on an AVX-512 Xeon, with a 1×1 kernel whose Rust caller runs
    /// a 256-term scalar sum after each call: the call cost 190 ns over the
    /// sum on the AVX-512 tier and 88 ns on AVX2 without this, and 32 and 15
    /// ns with it. The charge is not the call's: the same sum, run after one
    /// call and never calling again, took 482 ns rather than 266.
    Ret {
        size: S::FrameSize,
        flags: S::Write<Flags>,
    },
}

impl Gp<Selected> {
    /// Rebuild at stage `T`, visiting each operand once, in field order.
    pub(super) fn walk<T: Stage>(&self, f: &mut impl Rebind<T>) -> Gp<T> {
        match self {
            Gp::Mov { dst, src } => Gp::Mov {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Gp::MovInt { dst, src } => Gp::MovInt {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Gp::MovImm32 { dst, imm } => Gp::MovImm32 {
                dst: f.write(dst),
                imm: *imm,
            },
            Gp::Movabs { dst, imm } => Gp::Movabs {
                dst: f.write(dst),
                imm: *imm,
            },
            Gp::Imul { dst, src, flags } => Gp::Imul {
                dst: f.tie(dst),
                src: f.read(*src),
                flags: f.write(flags),
            },
            Gp::Add { dst, src, flags } => Gp::Add {
                dst: f.tie(dst),
                src: f.read(*src),
                flags: f.write(flags),
            },
            Gp::Lea4 { dst, base, index } => Gp::Lea4 {
                dst: f.write(dst),
                base: f.read(*base),
                index: f.read(*index),
            },
            Gp::MovLoad { dst, src } => Gp::MovLoad {
                dst: f.write(dst),
                src: src.walk(f),
            },
            Gp::SpillPtr { src, slot } => Gp::SpillPtr {
                src: f.read(*src),
                slot: f.slot(*slot),
            },
            Gp::ReloadPtr { dst, slot } => Gp::ReloadPtr {
                dst: f.write(dst),
                slot: f.slot(*slot),
            },
            Gp::SpillInt { src, slot } => Gp::SpillInt {
                src: f.read(*src),
                slot: f.slot(*slot),
            },
            Gp::ReloadInt { dst, slot } => Gp::ReloadInt {
                dst: f.write(dst),
                slot: f.slot(*slot),
            },
            Gp::Bump { dst, bytes, flags } => Gp::Bump {
                dst: f.tie(dst),
                bytes: *bytes,
                flags: f.write(flags),
            },
            Gp::Advance { dst, stride, flags } => Gp::Advance {
                dst: f.tie(dst),
                stride: *stride,
                flags: f.write(flags),
            },
            Gp::CompareIndex { index, end, flags } => Gp::CompareIndex {
                index: f.read(*index),
                end: f.read(*end),
                flags: f.write(flags),
            },
            Gp::Test { flags, src } => Gp::Test {
                flags: f.write(flags),
                src: f.read(*src),
            },
            Gp::CmpByte { flags, src, imm } => Gp::CmpByte {
                flags: f.write(flags),
                src: f.read(*src),
                imm: *imm,
            },
            Gp::Jcc {
                cond,
                flags,
                taken,
                next,
            } => Gp::Jcc {
                cond: *cond,
                flags: f.read(*flags),
                taken: f.target(taken),
                next: f.target(next),
            },
            Gp::Jmp { to } => Gp::Jmp { to: f.target(to) },
            Gp::Fallthrough { to } => Gp::Fallthrough { to: f.target(to) },
            Gp::Enter { size: _, flags } => Gp::Enter {
                size: f.frame_size(),
                flags: f.write(flags),
            },
            Gp::Ret { size: _, flags } => Gp::Ret {
                size: f.frame_size(),
                flags: f.write(flags),
            },
        }
    }
}

impl<'m, B: IsaBackend> Gp<Bound<'m, B>> {
    fn encode(&self) -> EncodedInst {
        let mut inst = EncodedInst::new();
        match self {
            Gp::Mov { dst, src } => {
                inst.extend(&rr(0x89, dst, src));
            }
            Gp::MovInt { dst, src } => {
                inst.extend(&rr(0x89, dst, src));
            }
            Gp::MovImm32 { dst, imm } => {
                if bit(dst, 3) == 1 {
                    inst.push(0x41);
                }
                inst.push(0xB8 | low3(dst));
                inst.extend(&imm.to_le_bytes());
            }
            Gp::Movabs { dst, imm } => {
                inst.push(0x48 | bit(dst, 3));
                inst.push(0xB8 | low3(dst));
                inst.extend(&imm.to_le_bytes());
            }
            Gp::Imul { dst, src, .. } => {
                inst.extend(&[rex_w(dst, src), 0x0F, 0xAF, modrm_rr(dst, src)]);
            }
            Gp::Add { dst, src, .. } => {
                inst.extend(&rr(0x01, dst, src));
            }
            Gp::Lea4 { dst, base, index } => {
                debug_assert!(low3(index) != RM_SIB, "rsp/r12 cannot index a SIB");
                inst.push(0x48 | (bit(dst, 3) << 2) | (bit(index, 3) << 1) | bit(base, 3));
                inst.push(0x8D);
                scaled4_operand_into(&mut inst, dst, base, index);
            }
            Gp::MovLoad { dst, src } => {
                inst.push(rex_w(dst, &src.base));
                inst.push(0x8B);
                mem_operand_into(&mut inst, dst, &src.base, src.disp);
            }
            Gp::SpillPtr { src, slot } => {
                spill_into(&mut inst, src, *slot);
            }
            Gp::SpillInt { src, slot } => {
                spill_into(&mut inst, src, *slot);
            }
            Gp::ReloadPtr { dst, slot } => {
                reload_into(&mut inst, dst, *slot);
            }
            Gp::ReloadInt { dst, slot } => {
                reload_into(&mut inst, dst, *slot);
            }
            Gp::Bump { dst, bytes, .. } => {
                inst.extend(&[0x48 | bit(dst, 3), 0x83, modrm_rr(Digit::ADD, dst), *bytes]);
            }
            Gp::Advance { dst, stride, .. } => {
                inst.extend(&[0x48 | bit(dst, 3), 0x83, modrm_rr(Digit::ADD, dst), *stride]);
            }
            Gp::CompareIndex { index, end, .. } => inst.extend(&rr(0x39, index, end)),
            Gp::Test { src, .. } => {
                if bit(src, 3) == 1 {
                    inst.push(0x45);
                }
                inst.push(0x85);
                inst.push(modrm_rr(src, src));
            }
            Gp::CmpByte { src, imm, .. } => {
                match (bit(src, 3), low3(src)) {
                    // The accumulator has a short form.
                    (0, 0) => inst.push(0x3C),
                    (high, low) => {
                        // Without a REX prefix 4-7 name `ah`..`bh`, not `spl`..`dil`.
                        if high == 1 || low >= 4 {
                            inst.push(0x40 | high);
                        }
                        inst.push(0x80);
                        inst.push(modrm_rr(Digit::CMP, src));
                    }
                }
                inst.push(*imm);
            }
            Gp::Jcc { cond, .. } => inst.extend(&[0x0F, 0x80 | *cond as u8, 0, 0, 0, 0]),
            Gp::Jmp { .. } => inst.extend(&[0xE9, 0, 0, 0, 0]),
            Gp::Fallthrough { .. } => {}
            Gp::Enter { size, .. } => {
                debug_assert_eq!(size.saved(), [0; 4], "x86-64 has no lazy callee-saved regs");
                inst = sub_rsp(frame_bytes(size));
            }
            Gp::Ret { size, .. } => {
                debug_assert_eq!(size.saved(), [0; 4], "x86-64 has no lazy callee-saved regs");
                inst = add_rsp(frame_bytes(size));
                // `vzeroupper`: `VEX.128.0F.WIG 77`, zeroing bits 128 and up of
                // vector registers 0–15, the sixteen a legacy-SSE instruction
                // can name. VEX on every tier.
                inst.extend(Vex::m0f(0x77).xmm().bare().as_bytes());
                inst.push(0xC3);
            }
        }
        inst
    }

    /// The label field the instruction carries: its offset in the bytes, and
    /// the target it reaches. The one statement of which instructions have one.
    fn label_field(&self) -> Option<(usize, Label)> {
        match self {
            Gp::Jmp { to } => Some((JMP_DISP, *to)),
            Gp::Jcc { taken, .. } => Some((JCC_DISP, *taken)),
            _ => None,
        }
    }

    /// The instruction's bytes, and the label fields in them.
    pub(super) fn assemble(&self, out: &mut Encoding<'_>) {
        if let Gp::Enter { size, .. } = self {
            debug_assert_eq!(size.saved(), [0; 4], "x86-64 has no lazy callee-saved regs");
            return enter_probing(frame_bytes(size), out);
        }
        out.bytes(self.encode().as_bytes());
        if let Some((at, to)) = self.label_field() {
            out.field(at, to, patch_rel32);
        }
        match self {
            Gp::Jcc { next, .. } => out.falls_through(*next),
            Gp::Fallthrough { to } => out.falls_through(*to),
            _ => {}
        }
    }
}

// =============================================================================
// Selection: the general-register half both tiers share
// =============================================================================

/// The caller-saved general registers, by hardware number: `rax`, `rcx`,
/// `rdx`, `rsi`, `rdi` and `r8`-`r11`. A callee-saved register would cost a
/// prologue, and `rsp` is the frame's.
pub(super) const GENERAL: &[u8] = &[0, 1, 2, 6, 7, 8, 9, 10, 11];

/// An x86 tier: its instructions are [`Op`], the shared vector ones
/// ([`Inst`]) and the general-register ones ([`Gp`]), and every [`IsaBackend`]
/// rule the two tiers agree on is written once, below, over the hooks here.
///
/// What a tier says is what the two differ in: the prefix its vector
/// instructions carry, the instructions only it has, how it spells all-ones
/// and a sign mask, how it holds a comparison, and what it does with a lane
/// where the other does not. A tier cannot select the other's instruction
/// because it is not a variant of its [`X86::Extra`].
pub(super) trait X86: Sized + 'static {
    /// The prefix scheme of its vector instructions.
    type Prefix: Scheme;
    /// The vector instructions only this tier has.
    type Extra<S: Stage>;
    fn extra_token(inst: &Self::Extra<Selected>) -> u64;
    /// One IR lane value as this tier holds it ([`IsaBackend::Lane`]).
    type Held: Copy;
    /// The allocatable vector registers, by number.
    const VECTORS: &'static [u8];
    /// The allocatable opmask registers, by number: none unless the tier has a
    /// mask file.
    const OPMASKS: &'static [u8] = &[];
    /// Bytes per vector register and per vector frame slot.
    const VECTOR_BYTES: u64;

    /// All-ones in register `dst`, whatever it held.
    fn ones(dst: impl WriteField) -> EncodedInst;
    /// The mask `Neg` xors and `Abs` ands: the sign bit, or all that is below
    /// it.
    fn sign_mask(b: &mut Builder<Self>, sign: Sign) -> Result<Value<Vector>, CompileError>;
    /// [`Inst::walk`] for an instruction only this tier has.
    fn walk_extra<To: Stage>(
        extra: &Self::Extra<Selected>,
        f: &mut impl Rebind<To>,
    ) -> Self::Extra<To>;
    /// [`Inst::encode`] for an instruction only this tier has.
    fn encode_extra(extra: &Self::Extra<Bound<'_, Self>>) -> EncodedInst;
    /// Whether the allocator may place `extra` again where a read needs it:
    /// an idiom of this tier that has no effect and reads nothing.
    fn rematerializable_extra(_extra: &Self::Extra<Selected>) -> bool {
        false
    }
    /// [`IsaBackend::retie_to_read`] for an instruction only this tier has.
    fn retie_extra(
        _extra: &Self::Extra<Selected>,
        _operands: &[Operand],
        _new_tied_read: usize,
    ) -> Option<Self::Extra<Selected>> {
        None
    }

    /// [`IsaBackend::lane`].
    fn lane(b: &mut Builder<Self>, op: LaneOp<Self::Held>) -> Result<Self::Held, CompileError>;
    /// [`IsaBackend::materialize`].
    fn lane_name(lane: Self::Held) -> ValueName;
    /// Convert a held lane (including an AVX-512 opmask) into a vector value.
    fn as_vector(b: &mut Builder<Self>, lane: Self::Held) -> Value<Vector>;
    /// [`IsaBackend::param_lane`].
    fn param_lane(param: ValueName) -> Self::Held;
    /// [`IsaBackend::branch`].
    fn branch(b: &mut Builder<Self>, test: Test<Self>, edges: Edges);
    /// [`IsaBackend::copy`] of a class neither the general nor the vector file
    /// holds: a tier with no such file refuses it.
    fn copy_other(_b: &mut Spiller<'_, Self>, src: ValueName) -> ValueName {
        unreachable!("this tier has no {:?} to copy", src.class)
    }
    /// [`IsaBackend::spill`] of such a class.
    fn spill_other(_b: &mut Spiller<'_, Self>, src: ValueName, _slot: FrameSlot) {
        unreachable!("this tier has no {:?} to spill", src.class)
    }
    /// [`IsaBackend::reload`] of such a class.
    fn reload_other(_b: &mut Spiller<'_, Self>, class: ClassId, _slot: FrameSlot) -> ValueName {
        unreachable!("this tier has no {class:?} to reload")
    }
}

/// Every x86 tier is a backend: the rules are the architecture's, and the
/// tier supplies the hooks.
impl<B: X86> IsaBackend for B {
    type Inst<S: Stage> = Op<S, B>;
    fn opcode_token(inst: &Op<Selected, B>) -> u64 {
        match inst {
            Op::General(gp) => match gp {
                Gp::Mov { .. } => 0x301_0000_0000,
                Gp::MovInt { .. } => 0x302_0000_0000,
                Gp::MovImm32 { .. } => 0x303_0000_0000,
                Gp::Movabs { .. } => 0x304_0000_0000,
                Gp::Imul { .. } => 0x305_0000_0000,
                Gp::Add { .. } => 0x306_0000_0000,
                Gp::Lea4 { .. } => 0x307_0000_0000,
                Gp::MovLoad { .. } => 0x308_0000_0000,
                Gp::SpillPtr { .. } => 0x309_0000_0000,
                Gp::ReloadPtr { .. } => 0x30a_0000_0000,
                Gp::SpillInt { .. } => 0x30b_0000_0000,
                Gp::ReloadInt { .. } => 0x30c_0000_0000,
                Gp::Bump { .. } => 0x30d_0000_0000,
                Gp::Advance { .. } => 0x30e_0000_0000,
                Gp::CompareIndex { .. } => 0x30f_0000_0000,
                Gp::Test { .. } => 0x310_0000_0000,
                Gp::CmpByte { .. } => 0x311_0000_0000,
                Gp::Jcc { .. } => 0x312_0000_0000,
                Gp::Jmp { .. } => 0x313_0000_0000,
                Gp::Fallthrough { .. } => 0x314_0000_0000,
                Gp::Enter { .. } => 0x315_0000_0000,
                Gp::Ret { .. } => 0x316_0000_0000,
            },
            Op::Vector(vector) => match vector {
                Inst::Alu { op, .. } => 0x201_0000_0000 | *op as u64,
                Inst::Unary { op, .. } => 0x202_0000_0000 | *op as u64,
                Inst::Round { mode, .. } => 0x203_0000_0000 | *mode as u64,
                Inst::Shift { direction, .. } => 0x204_0000_0000 | *direction as u64,
                Inst::Fma { form, .. } => 0x205_0000_0000 | *form as u64,
                Inst::Ones { .. } => 0x206_0000_0000,
                Inst::Zero { .. } => 0x207_0000_0000,
                Inst::Mov { .. } => 0x208_0000_0000,
                Inst::LoadConst { .. } => 0x209_0000_0000,
                Inst::SpillVector { .. } => 0x20a_0000_0000,
                Inst::ReloadVector { .. } => 0x20b_0000_0000,
                Inst::IndexScalar { .. } => 0x20c_0000_0000,
                Inst::SplatScalar { .. } => 0x20d_0000_0000,
                Inst::Cvtt { .. } => 0x20e_0000_0000,
                Inst::Movq { .. } => 0x20f_0000_0000,
                Inst::StoreBatch { .. } => 0x210_0000_0000,
                Inst::Broadcast { .. } => 0x211_0000_0000,
                Inst::BroadcastIndexed { .. } => 0x212_0000_0000,
                Inst::BroadcastRow { .. } => 0x213_0000_0000,
                Inst::Fnma { form, .. } => 0x214_0000_0000 | *form as u64,
                Inst::LoadBatchIndexed { .. } => 0x215_0000_0000,
                Inst::Call { .. } => 0x216_0000_0000,
                Inst::Argument { .. } => 0x217_0000_0000,
                Inst::Extra(extra) => B::extra_token(extra),
            },
        }
    }
    type Constant = u32;
    type Anchors = ();
    type Lane = B::Held;
    /// `vpshufb` against a table held in a register: a lookup, whose row
    /// `vbroadcasti128` loads, and the or-of-ANDs bit matrix product
    /// ([`union_table`]). The XOR one is GFNI's and a bit count VPOPCNTDQ's
    /// ([`feature_ops`](super::feature_ops)); without them each is word
    /// arithmetic, and so always is a saturating add, which x86 has for bytes
    /// and halfwords only.
    const NATIVE: OpSet = OpSet::EMPTY.with(OpKind::Lookup).with(OpKind::BitMatOr);

    // SysV has no callee-saved vector registers and the collapse ABI passes
    // no vector, so every vector register is the allocator's. The arguments
    // arrive in `rdi` and `rsi`.
    const FILE: RegisterFile = RegisterFile::new(
        Members {
            vector: B::VECTORS,
            general: GENERAL,
            opmask: B::OPMASKS,
            flags: &[0],
        },
        EntryRegisters { ctx: 7, out: 6 },
        B::VECTOR_BYTES,
    );
    const POOL_REACH: u64 = i32::MAX as u64 / 4;

    fn load_batch(b: &mut Builder<Self>, base: Value<Pointer>, index: Value<Integer>) -> B::Held {
        B::param_lane(load_indexed(b, base, index).name())
    }

    fn lane(b: &mut Builder<Self>, op: LaneOp<B::Held>) -> Result<B::Held, CompileError> {
        B::lane(b, op)
    }

    fn materialize(_b: &mut Builder<Self>, lane: B::Held) -> Result<ValueName, CompileError> {
        Ok(B::lane_name(lane))
    }

    fn param_lane(param: ValueName) -> B::Held {
        B::param_lane(param)
    }

    fn call(
        b: &mut Builder<Self>,
        super::Callee { ctx, symbol }: super::Callee,
        [x, y]: [Self::Lane; 2],
    ) -> Result<Self::Lane, CompileError> {
        let x = B::as_vector(b, x);
        let y = B::as_vector(b, y);
        let flags = b.def();
        let dst = emit(b, |dst| Inst::Call {
            live: None,
            dst,
            ctx,
            x,
            y,
            flags,
            symbol,
        });
        Ok(B::param_lane(dst.name()))
    }

    fn argument(b: &mut Builder<Self>, base: Value<Pointer>, axis: u8) -> Self::Lane {
        let dst = emit(b, |dst| Inst::Argument { dst, base, axis });
        B::param_lane(dst.name())
    }

    fn call_live<'a, 'm>(
        inst: &'a mut Op<Bound<'m, Self>, Self>,
    ) -> Option<&'a mut Option<super::RegisterMask>> {
        match inst {
            Op::Vector(Inst::Call { live, .. }) => Some(live),
            _ => None,
        }
    }

    fn call_symbol(inst: &Op<Bound<'_, Self>, Self>) -> Option<u64> {
        match inst {
            Op::Vector(Inst::Call { symbol, .. }) => Some(*symbol),
            _ => None,
        }
    }

    const CALL_CLOBBERS: super::RegisterMask = [0xFFFF, (1 << 7) | (1 << 6) | (1 << 2), 0, 0];

    fn encode_caller(
        inst: &Op<Bound<'_, Self>, Self>,
        out: &mut Encoding<'_>,
        defs: &super::Definitions,
    ) {
        match inst {
            Op::Vector(Inst::Call {
                dst,
                ctx,
                x,
                y,
                symbol,
                live,
                ..
            }) => {
                batch_call::<Self>(
                    out,
                    CallSite {
                        symbol: *symbol,
                        dst: dst.field(),
                        ctx: ctx.field(),
                        point: [x.field(), y.field()],
                        live: live.expect("unbound call liveness"),
                    },
                    defs[symbol].writes,
                );
            }
            _ => inst.assemble(out),
        }
    }

    /// `mov p, [ctx + 8·slot]`.
    fn context(
        b: &mut Builder<Self>,
        ctx: Value<Pointer>,
        slot: u64,
    ) -> Result<Value<Pointer>, CompileError> {
        let disp = displacement(slot, PTR_BYTES as u64)?;
        Ok(define(b, |dst| Gp::MovLoad {
            dst,
            src: Mem { base: ctx, disp },
        }))
    }

    fn index(b: &mut Builder<Self>, imm: u32) -> Value<Integer> {
        define(b, |dst| Gp::MovImm32 { dst, imm })
    }

    fn coordinate(b: &mut Builder<Self>, src: Value<Integer>) -> Self::Lane {
        let zero = emit(b, |dst| Inst::Zero { dst });
        let scalar = emit(b, |dst| Inst::IndexScalar {
            dst,
            merge: zero,
            src,
        });
        let vector: Value<Vector> = emit(b, |dst| Inst::SplatScalar { dst, src: scalar });
        B::param_lane(vector.name())
    }

    fn advance(b: &mut Builder<Self>, index: Value<Integer>, stride: u32) -> Value<Integer> {
        let dst = b.tie(index);
        let result = dst.write();
        let flags = b.def();
        let stride = i8::try_from(stride).expect("lattice stride fits imm8") as u8;
        b.push(Op::General(Gp::Advance { dst, stride, flags }));
        result
    }

    fn repeat(b: &mut Builder<Self>, index: Value<Integer>, end: Value<Integer>, edges: Edges) {
        let flags = b.def();
        let condition = flags.value();
        b.push(Op::General(Gp::CompareIndex { index, end, flags }));
        branch(b, Cond::B, condition, edges);
    }

    fn address(b: &mut Builder<Self>, out: Value<Pointer>, cell: Cell) -> Value<Pointer> {
        element_address(b, out, cell)
    }

    fn store(
        b: &mut Builder<Self>,
        mut base: Value<Pointer>,
        values: &[Self::Lane],
    ) -> Result<Value<Pointer>, CompileError> {
        let bytes = i8::try_from(B::VECTOR_BYTES).expect("a vector fits a signed imm8") as u8;
        for &value in values {
            let src = B::as_vector(b, value);
            b.push(Op::Vector(Inst::StoreBatch {
                dst: Mem { base, disp: NoDisp },
                src,
            }));
            let dst = b.tie(base);
            let next = dst.write();
            let flags = b.def();
            b.push(Op::General(Gp::Bump { dst, bytes, flags }));
            base = next;
        }
        Ok(base)
    }

    fn branch(b: &mut Builder<Self>, test: Test<Self>, edges: Edges) -> Result<(), CompileError> {
        B::branch(b, test, edges);
        Ok(())
    }

    /// `jmp` to `to`, or nothing when `to` is the next block.
    fn jump(b: &mut Builder<Self>, to: Target, next: Label) {
        b.push(Op::General(if to.label == next {
            Gp::Fallthrough { to }
        } else {
            Gp::Jmp { to }
        }));
    }

    /// `sub rsp, frame`: the function's entry.
    fn enter(b: &mut Builder<Self>) {
        let flags = b.def();
        b.push(Op::General(Gp::Enter {
            size: FrameSize,
            flags,
        }));
    }

    /// `add rsp, frame; vzeroupper; ret`: the function's one exit.
    fn ret(b: &mut Builder<Self>) {
        let flags = b.def();
        b.push(Op::General(Gp::Ret {
            size: FrameSize,
            flags,
        }));
    }

    fn copy(b: &mut Spiller<'_, Self>, src: ValueName) -> ValueName {
        match src.class {
            ClassId::Vector => b.define::<Vector>(|dst| {
                Op::Vector(Inst::Mov {
                    dst,
                    src: src.typed(),
                })
            }),
            ClassId::Pointer | ClassId::Integer => copy_general(b, src),
            ClassId::Opmask | ClassId::Flags => B::copy_other(b, src),
        }
    }

    fn spill(b: &mut Spiller<'_, Self>, src: ValueName, slot: FrameSlot) {
        match src.class {
            ClassId::Vector => b.push(Op::Vector(Inst::SpillVector {
                src: src.typed(),
                slot: slot.name(),
            })),
            ClassId::Pointer | ClassId::Integer => spill_general(b, src, slot),
            ClassId::Opmask | ClassId::Flags => B::spill_other(b, src, slot),
        }
    }

    fn reload(b: &mut Spiller<'_, Self>, class: ClassId, slot: FrameSlot) -> ValueName {
        match class {
            ClassId::Vector => b.define::<Vector>(|dst| {
                Op::Vector(Inst::ReloadVector {
                    dst,
                    slot: slot.name(),
                })
            }),
            ClassId::Pointer | ClassId::Integer => reload_general(b, class, slot),
            ClassId::Opmask | ClassId::Flags => B::reload_other(b, class, slot),
        }
    }

    fn rematerializable(inst: &Op<Selected, B>) -> bool {
        match inst {
            Op::Vector(Inst::LoadConst { .. } | Inst::Zero { .. } | Inst::Ones { .. }) => true,
            Op::Vector(Inst::Extra(extra)) => B::rematerializable_extra(extra),
            _ => false,
        }
    }

    fn reads_pool<S: Stage>(inst: &Op<S, B>) -> bool {
        matches!(inst, Op::Vector(Inst::LoadConst { .. }))
    }

    fn reread(inst: &Op<Selected, B>) -> Reread {
        match inst {
            Op::Vector(Inst::LoadConst { .. }) => Reread::Pool,
            Op::Vector(Inst::Zero { .. } | Inst::Ones { .. }) => Reread::Idiom,
            Op::Vector(Inst::Extra(extra)) if B::rematerializable_extra(extra) => Reread::Idiom,
            _ => Reread::Slot,
        }
    }

    fn retie_to_read(
        inst: &Op<Selected, B>,
        operands: &[Operand],
        new_tied_read: usize,
    ) -> Option<Op<Selected, B>> {
        match inst {
            Op::Vector(Inst::Fma {
                form,
                dst,
                src2,
                src3,
            })
            | Op::Vector(Inst::Fnma {
                form,
                dst,
                src2,
                src3,
            }) => {
                let negated = matches!(inst, Op::Vector(Inst::Fnma { .. }));
                // Walk order of `Inst::Fma` / `Inst::Fnma` is:
                //   [0] dst.read() (Read), [1] dst.write() (Tied { read: 0 }),
                //   [2] src2 (Read), [3] src3 (Read).
                // Decompose into canonical `(a, b, c)` representing `±(a * b) + c`.
                let d = dst.read();
                let (a, b, c, new_form) = match (form, new_tied_read) {
                    (FmaForm::R231, 2) => (*src2, *src3, d, FmaForm::R132),
                    (FmaForm::R231, 3) => (*src2, *src3, d, FmaForm::R213),
                    (FmaForm::R132, 2) => (d, *src3, *src2, FmaForm::R231),
                    (FmaForm::R132, 3) => (d, *src3, *src2, FmaForm::R213),
                    (FmaForm::R213, 2) => (*src2, d, *src3, FmaForm::R132),
                    (FmaForm::R213, 3) => (*src2, d, *src3, FmaForm::R231),
                    _ => return None,
                };
                let (new_read, new_src2, new_src3) = match new_form {
                    FmaForm::R132 => (a, c, b),
                    FmaForm::R213 => (b, a, c),
                    FmaForm::R231 => (c, a, b),
                };
                Some(Op::Vector(if negated {
                    Inst::Fnma {
                        form: new_form,
                        dst: dst.retie(new_read),
                        src2: new_src2,
                        src3: new_src3,
                    }
                } else {
                    Inst::Fma {
                        form: new_form,
                        dst: dst.retie(new_read),
                        src2: new_src2,
                        src3: new_src3,
                    }
                }))
            }
            Op::Vector(Inst::Extra(extra)) => {
                B::retie_extra(extra, operands, new_tied_read).map(|e| Op::Vector(Inst::Extra(e)))
            }
            // Walk order of `Gp::Add` and `Gp::Imul` is:
            //   [0] dst.read() (Read), [1] dst.write() (Tied { read: 0 }),
            //   [2] src (Read), [3] flags (Write).
            // Both operations and their flags are symmetric in their two
            // register operands, so tying to `src` avoids a copy when `dst`
            // stays live and `src` dies.
            Op::General(Gp::Add { dst, src, flags }) if new_tied_read == 2 => {
                Some(Op::General(Gp::Add {
                    dst: dst.retie(*src),
                    src: dst.read(),
                    flags: flags.keep(),
                }))
            }
            Op::General(Gp::Imul { dst, src, flags }) if new_tied_read == 2 => {
                Some(Op::General(Gp::Imul {
                    dst: dst.retie(*src),
                    src: dst.read(),
                    flags: flags.keep(),
                }))
            }
            _ => None,
        }
    }

    fn walk<T: Stage>(inst: &Op<Selected, B>, f: &mut impl Rebind<T>) -> Op<T, B> {
        inst.walk(f)
    }

    fn encode(inst: &Op<Bound<'_, B>, B>, out: &mut Encoding<'_>) {
        inst.assemble(out);
    }

    fn constant_bytes(constant: u32) -> Vec<u8> {
        constant.to_le_bytes().to_vec()
    }
}

/// The sign bit and its complement: the constants `Neg` xors and `Abs` ands.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Sign {
    /// `0x8000_0000`
    Negate,
    /// `0x7FFF_FFFF`
    Magnitude,
}

/// Define a value of class `C` with `make`, which builds the
/// general-register instruction that writes it.
pub(super) fn define<B: X86, C: Class>(
    b: &mut Builder<B>,
    make: impl FnOnce(Def<C>) -> Gp<Selected>,
) -> Value<C> {
    let dst = b.def();
    let value = dst.value();
    b.push(Op::General(make(dst)));
    value
}

/// `out + 4·(row·width + col)`: where the lattice's store writes.
pub(super) fn element_address<B: X86>(
    b: &mut Builder<B>,
    out: Value<Pointer>,
    cell: Cell,
) -> Value<Pointer> {
    let stride = B::index(b, cell.width);
    let (scaled, flags) = (b.tie(cell.row), b.def());
    let row_pitch = scaled.write();
    b.push(Op::General(Gp::Imul {
        dst: scaled,
        src: stride,
        flags,
    }));
    let (summed, flags) = (b.tie(row_pitch), b.def());
    let index = summed.write();
    b.push(Op::General(Gp::Add {
        dst: summed,
        src: cell.col,
        flags,
    }));
    define(b, |dst| Gp::Lea4 {
        dst,
        base: out,
        index,
    })
}

// =============================================================================
// Selection: the vector rules both tiers share
// =============================================================================

/// Define a value of class `C` with `make`, which builds the vector
/// instruction that writes it.
pub(super) fn emit<B: X86, C: Class>(
    b: &mut Builder<B>,
    make: impl FnOnce(Def<C>) -> Inst<Selected, B>,
) -> Value<C> {
    let dst = b.def();
    let value = dst.value();
    b.push(Op::Vector(make(dst)));
    value
}

/// The lane `bits` splatted: the zero and all-ones idioms, else one pool entry.
pub(super) fn constant<B: X86>(
    b: &mut Builder<B>,
    bits: u32,
) -> Result<Value<Vector>, CompileError> {
    Ok(match bits {
        0 => emit(b, |dst| Inst::Zero { dst }),
        u32::MAX => emit(b, |dst| Inst::Ones { dst }),
        bits => {
            let at = b.constant(bits)?.label;
            emit(b, |dst| Inst::LoadConst { dst, at })
        }
    })
}

/// The bytes in `packed`'s low lanes, widened to dwords and converted: the
/// iota.
pub(super) fn iota<B: X86>(b: &mut Builder<B>, packed: Value<Vector>) -> Value<Vector> {
    let widened = emit(b, |dst| Inst::Unary {
        op: Lanewise::WidenBytes,
        dst,
        src: packed,
    });
    emit(b, |dst| Inst::Unary {
        op: Lanewise::FromInt,
        dst,
        src: widened,
    })
}

/// Price the dependent arithmetic emitted for a reciprocal. The shared
/// numerator comes from the ordinary constant pool.
pub(super) const fn with_reciprocals(
    costs: crate::ir::PlatformCostVector,
) -> crate::ir::PlatformCostVector {
    use crate::ir::OpKind;
    let div = costs.op_cost(OpKind::Div);
    let sqrt = costs.op_cost(OpKind::Sqrt);
    costs
        .with_op(OpKind::Recip, div)
        .with_op(OpKind::Rsqrt, div + sqrt)
}

/// Lower each unary op at the tier's native vector width.
pub(super) fn unary<B: X86>(
    b: &mut Builder<B>,
    op: UnaryOp,
    src: Value<Vector>,
) -> Result<Value<Vector>, CompileError> {
    let lanewise = match op {
        UnaryOp::Neg => return signed(b, Sign::Negate, src),
        UnaryOp::Abs => return signed(b, Sign::Magnitude, src),
        UnaryOp::Floor => return Ok(round(b, Rounding::Floor, src)),
        UnaryOp::Ceil => return Ok(round(b, Rounding::Ceil, src)),
        UnaryOp::Round => return Ok(round(b, Rounding::Nearest, src)),
        UnaryOp::Sqrt => Lanewise::Sqrt,
        // Extraction can share a reciprocal across several divisions.
        // A raw estimate loses even exact powers of two on AVX2. Use the
        // hardware quotient, including its signed zeros and infinities.
        UnaryOp::Rsqrt | UnaryOp::Recip => {
            let denominator = if matches!(op, UnaryOp::Rsqrt) {
                emit(b, |dst| Inst::Unary {
                    op: Lanewise::Sqrt,
                    dst,
                    src,
                })
            } else {
                src
            };
            let one = constant(b, 1.0_f32.to_bits())?;
            return arithmetic(b, BinaryOp::Div, one, denominator);
        }
        // Int/float domain crossings, exactly the hardware's cvttps2dq /
        // cvtdq2ps — the primitives exp/log lower to.
        UnaryOp::TruncToInt => Lanewise::ToInt,
        UnaryOp::IntToFloat => Lanewise::FromInt,
    };
    Ok(emit(b, |dst| Inst::Unary {
        op: lanewise,
        dst,
        src,
    }))
}

fn round<B: X86>(b: &mut Builder<B>, mode: Rounding, src: Value<Vector>) -> Value<Vector> {
    emit(b, |dst| Inst::Round { mode, dst, src })
}

/// `Neg` and `Abs`: xor or and the sign bit, which is a constant to hold in a
/// register first.
fn signed<B: X86>(
    b: &mut Builder<B>,
    sign: Sign,
    src: Value<Vector>,
) -> Result<Value<Vector>, CompileError> {
    let mask = B::sign_mask(b, sign)?;
    let op = match sign {
        Sign::Negate => Alu::Xor,
        Sign::Magnitude => Alu::And,
    };
    Ok(emit(b, |dst| Inst::Alu {
        op,
        dst,
        a: src,
        b: mask,
    }))
}

impl From<Relation> for Pred {
    /// The `vcmpps` predicate of a relation.
    fn from(relation: Relation) -> Self {
        match relation {
            Relation::Eq => Pred::Eq,
            Relation::Ne => Pred::Ne,
            Relation::Lt => Pred::Lt,
            Relation::Le => Pred::Le,
            Relation::Gt => Pred::Nle,
            Relation::Ge => Pred::Ge,
        }
    }
}

/// The `vcmpps` predicate of a comparison and the two operands it reads.
///
/// x86 has no comparison of magnitudes, so one is its meaning: each
/// operand's absolute value, then the same predicate the relation has on
/// values (so `AbsGt`/`AbsGe` are unordered here exactly as `Gt`/`Ge` are).
pub(super) fn comparison<B: X86>(
    b: &mut Builder<B>,
    op: CompareOp,
    [a, c]: [Value<Vector>; 2],
) -> Result<(Pred, [Value<Vector>; 2]), CompileError> {
    Ok(match op.comparison() {
        Comparison::Values(relation) => (relation.into(), [a, c]),
        Comparison::Magnitudes(inequality) => {
            let magnitudes = [
                signed(b, Sign::Magnitude, a)?,
                signed(b, Sign::Magnitude, c)?,
            ];
            (Relation::from(inequality).into(), magnitudes)
        }
    })
}

/// The vector ALU instruction of a binary op. `AbsDiff` has none on x86 and
/// is its meaning: the difference, then its magnitude.
pub(super) fn arithmetic<B: X86>(
    b: &mut Builder<B>,
    op: BinaryOp,
    a: Value<Vector>,
    c: Value<Vector>,
) -> Result<Value<Vector>, CompileError> {
    let op = match op {
        BinaryOp::AbsDiff => {
            let difference = arithmetic(b, BinaryOp::Sub, a, c)?;
            return signed(b, Sign::Magnitude, difference);
        }
        BinaryOp::Add => Alu::Add,
        BinaryOp::Sub => Alu::Sub,
        BinaryOp::Mul => Alu::Mul,
        BinaryOp::Div => Alu::Div,
        BinaryOp::Min => Alu::Min,
        BinaryOp::Max => Alu::Max,
        BinaryOp::BitAnd => Alu::And,
        BinaryOp::BitOr => Alu::Or,
        BinaryOp::IAdd => Alu::IAdd,
        BinaryOp::ISub => Alu::ISub,
        BinaryOp::IMul => Alu::IMul,
        BinaryOp::IMin => Alu::IMin,
        BinaryOp::IMax => Alu::IMax,
        BinaryOp::BitXor => Alu::Xor,
        BinaryOp::UMin => Alu::UMin,
    };
    Ok(emit(b, |dst| Inst::Alu { op, dst, a, b: c }))
}

/// `a·b + c`, one rounding: starts as `vfmadd231ps` (`c` tied), and the
/// allocator may re-tie to `vfmadd132ps` (`a`) or `vfmadd213ps` (`b`) when
/// `c` stays live and another operand dies.
pub(super) fn mul_add<B: X86>(
    b: &mut Builder<B>,
    x: Value<Vector>,
    y: Value<Vector>,
    addend: Value<Vector>,
) -> Value<Vector> {
    let dst = b.tie(addend);
    let result = dst.write();
    b.push(Op::Vector(Inst::Fma {
        form: FmaForm::R231,
        dst,
        src2: x,
        src3: y,
    }));
    result
}

/// `c − a·b`, one rounding: starts as `vfnmadd231ps` (`c` tied), and the
/// allocator may re-tie to `vfnmadd132ps` (`a`) or `vfnmadd213ps` (`b`) when
/// `c` stays live and another operand dies.
pub(super) fn neg_mul_add<B: X86>(
    b: &mut Builder<B>,
    [x, y]: [Value<Vector>; 2],
    addend: Value<Vector>,
) -> Value<Vector> {
    let dst = b.tie(addend);
    let result = dst.write();
    b.push(Op::Vector(Inst::Fnma {
        form: FmaForm::R231,
        dst,
        src2: x,
        src3: y,
    }));
    result
}

/// `src` shifted by an immediate.
pub(super) fn shift<B: X86>(
    b: &mut Builder<B>,
    op: ShiftOp,
    src: Value<Vector>,
    amount: u8,
) -> Value<Vector> {
    let direction = match op {
        ShiftOp::Shl => Direction::Left,
        ShiftOp::Shr => Direction::Right,
        ShiftOp::Sar => Direction::SignedRight,
    };
    emit(b, |dst| Inst::Shift {
        direction,
        dst,
        src,
        amount,
    })
}

/// `vbroadcastss dst, [block + 4·element]`.
pub(super) fn uniform<B: X86>(
    b: &mut Builder<B>,
    base: Value<Pointer>,
    element: u64,
) -> Result<Value<Vector>, CompileError> {
    let disp = displacement(element, F32_BYTES)?;
    Ok(emit(b, |dst| Inst::Broadcast {
        dst,
        src: Mem { base, disp },
    }))
}

/// One element, the same in every lane: the index is lane 0, truncated.
pub(super) fn broadcast<B: X86>(
    b: &mut Builder<B>,
    base: Value<Pointer>,
    index: Value<Vector>,
) -> Value<Vector> {
    let index = emit(b, |dst| Inst::Cvtt { dst, src: index });
    emit(b, |dst| Inst::BroadcastIndexed { dst, base, index })
}

/// A lookup table's row, the sixteen bytes from word `index` (lane 0,
/// truncated), in every 128-bit lane.
pub(super) fn table_row<B: X86>(
    b: &mut Builder<B>,
    base: Value<Pointer>,
    index: Value<Vector>,
) -> Value<Vector> {
    let index = emit(b, |dst| Inst::Cvtt { dst, src: index });
    emit(b, |dst| Inst::BroadcastRow { dst, base, index })
}

/// A full contiguous SIMD batch loaded from `[base + trunc(index[0])*4]`.
pub(super) fn load_contiguous<B: X86>(
    b: &mut Builder<B>,
    base: Value<Pointer>,
    index: Value<Vector>,
) -> Value<Vector> {
    let index = emit(b, |dst| Inst::Cvtt { dst, src: index });
    load_indexed(b, base, index)
}

fn load_indexed<B: X86>(
    b: &mut Builder<B>,
    base: Value<Pointer>,
    index: Value<Integer>,
) -> Value<Vector> {
    emit(b, |dst| Inst::LoadBatchIndexed { dst, base, index })
}

/// Each byte of `x` replaced by that entry of `table`, a [`table_row`].
pub(super) fn shuffle<B: X86>(
    b: &mut Builder<B>,
    table: Value<Vector>,
    x: Value<Vector>,
) -> Value<Vector> {
    alu(b, Alu::Shuffle, table, x)
}

/// `op a, c` into a fresh register.
pub(super) fn alu<B: X86>(
    b: &mut Builder<B>,
    op: Alu,
    a: Value<Vector>,
    c: Value<Vector>,
) -> Value<Vector> {
    emit(b, |dst| Inst::Alu { op, dst, a, b: c })
}

/// `pair[0]` in the even lanes and `pair[1]` in the odd ones, from the pool.
fn lane_pairs<B: X86>(
    b: &mut Builder<B>,
    [even, odd]: [u32; 2],
) -> Result<Value<Vector>, CompileError> {
    let (even, odd) = (constant(b, even)?, constant(b, odd)?);
    Ok(alu(b, Alu::UnpackLow, even, odd))
}

/// Byte `k` is `1 << (7 - k)`, as two words.
const DESCENDING_BITS: [u32; 2] = [0x1020_4080, 0x0102_0408];
/// The [`Alu::Affine`] matrix that reverses the bits of a byte: byte `j` is
/// `1 << j`, so bit `i` of the result is bit `7 - i` of the operand.
const REVERSE_BITS: [u32; 2] = [0x0804_0201, 0x8040_2010];

/// The matrices `(m0, m1)` of two lanes of each four, a quadword each, as
/// [`Alu::Affine`] reads one.
///
/// The IR's matrix `M` is its columns: bit `r` of byte `c` is the entry at row
/// `r`, column `c`. The instruction's `W` is its rows, the last first: bit `i`
/// of the product is the parity of `x` and byte `7 - i`, so bit `c` of byte
/// `7 - i` must be bit `i` of `M`'s byte `c`. That is a transpose, and the
/// instruction makes it:
///
/// - with `M` for the matrix and byte `k` of the operand `1 << (7 - k)`, bit
///   `i` of byte `k` is bit `7 - k` of `M`'s byte `7 - i`;
/// - reversing each byte's bits puts there bit `7 - k` of `M`'s byte `i`,
///   which with `k = 7 - i` and `i = c` is `W`.
pub(super) fn matrix_rows<B: X86>(
    b: &mut Builder<B>,
    pair: LanePair,
    [m0, m1]: [Value<Vector>; 2],
) -> Result<Value<Vector>, CompileError> {
    let unpack = match pair {
        LanePair::Low => Alu::UnpackLow,
        LanePair::High => Alu::UnpackHigh,
    };
    let columns = alu(b, unpack, m0, m1);
    let picks = lane_pairs(b, DESCENDING_BITS)?;
    let reversed = alu(b, Alu::Affine, picks, columns);
    let reverse = lane_pairs(b, REVERSE_BITS)?;
    Ok(alu(b, Alu::Affine, reversed, reverse))
}

/// Each lane of `x` by its own matrix: `rows` are the [`matrix_rows`] of the
/// low and of the high pair. A quadword holds one matrix, so each lane of `x`
/// is given a whole one, and one of its two equal products is kept.
pub(super) fn lanewise_matrix_product<B: X86>(
    b: &mut Builder<B>,
    [low, high]: [Value<Vector>; 2],
    x: Value<Vector>,
) -> Value<Vector> {
    let [low, high] = [(Alu::UnpackLow, low), (Alu::UnpackHigh, high)].map(|(unpack, rows)| {
        let twice = alu(b, unpack, x, x);
        alu(b, Alu::Affine, twice, rows)
    });
    alu(b, Alu::EvenLanes, low, high)
}

/// The [`Alu::Shuffle`] index that picks no byte: the result is zero.
const NO_BYTE: u8 = 0x80;

/// Four columns of a bit matrix as a table for [`Alu::Shuffle`], sixteen bytes
/// in every 128-bit lane: entry `n` is the or of the bytes `c` of `word` with
/// bit `c` of `n` set, the columns' or of ANDs with the nibble `n`. `word` is
/// the same in every lane.
///
/// One shuffle a byte puts it in the eight entries that have it and zero in
/// the rest, and their or is the table. A byte's entries alternate in runs of
/// `1 << c`, so the indices of the first two repeat every four entries, and
/// those of the last two are runs of whole words.
pub(super) fn union_table<B: X86>(
    b: &mut Builder<B>,
    word: Value<Vector>,
) -> Result<Value<Vector>, CompileError> {
    const NONE: u8 = NO_BYTE;
    let ones = constant(b, u32::from_le_bytes([NONE, 0, NONE, 0]))?;
    let twos = constant(b, u32::from_le_bytes([NONE, NONE, 1, 1]))?;
    let run = |byte: u8| u32::from_le_bytes([byte; 4]);
    let fours = lane_pairs(b, [run(NONE), run(2)])?;
    let alternating = lane_pairs(b, [run(NONE), run(3)])?;
    let eights = alu(b, Alu::UnpackLow, alternating, alternating);
    let [first, rest @ ..] = [ones, twos, fours, eights].map(|entries| shuffle(b, word, entries));
    Ok(rest
        .into_iter()
        .fold(first, |table, bytes| alu(b, Alu::Or, table, bytes)))
}

/// The low half of every byte of a word.
const NIBBLES: u32 = 0x0f0f_0f0f;
/// Bits in half a byte.
const NIBBLE_BITS: u8 = 4;

/// Each byte of `x` by the matrix whose low and high columns are the
/// [`union_table`]s `low` and `high`: the entry of each half of the byte,
/// joined by or.
pub(super) fn union_product<B: X86>(
    b: &mut Builder<B>,
    [low, high]: [Value<Vector>; 2],
    x: Value<Vector>,
) -> Result<Value<Vector>, CompileError> {
    let nibbles = constant(b, NIBBLES)?;
    let shifted = shift(b, ShiftOp::Shr, x, NIBBLE_BITS);
    let [low, high] = [(low, x), (high, shifted)].map(|(table, bits)| {
        let nibble = alu(b, Alu::And, bits, nibbles);
        shuffle(b, table, nibble)
    });
    Ok(alu(b, Alu::Or, low, high))
}

/// End the block: `jcc` to `edges.taken` when `flags` meet `cond`, else fall
/// through to `edges.next`.
pub(super) fn branch<B: X86>(b: &mut Builder<B>, cond: Cond, flags: Value<Flags>, edges: Edges) {
    let next = Target {
        label: edges.next,
        args: Vec::new(),
    };
    b.push(Op::General(Gp::Jcc {
        cond,
        flags,
        taken: edges.taken,
        next,
    }));
}

/// `mov` of an address or an integer between general registers.
pub(super) fn copy_general<B: X86>(b: &mut Spiller<'_, B>, src: ValueName) -> ValueName {
    match src.class {
        ClassId::Pointer => b.define::<Pointer>(|dst| {
            Op::General(Gp::Mov {
                dst,
                src: src.typed(),
            })
        }),
        ClassId::Integer => b.define::<Integer>(|dst| {
            Op::General(Gp::MovInt {
                dst,
                src: src.typed(),
            })
        }),
        class => unreachable!("{class:?} is not held in a general register"),
    }
}

/// `mov [rsp + slot], src` of an address or an integer.
pub(super) fn spill_general<B: X86>(b: &mut Spiller<'_, B>, src: ValueName, slot: FrameSlot) {
    let slot = slot.name();
    b.push(Op::General(match src.class {
        ClassId::Pointer => Gp::SpillPtr {
            src: src.typed(),
            slot,
        },
        ClassId::Integer => Gp::SpillInt {
            src: src.typed(),
            slot,
        },
        class => unreachable!("{class:?} is not held in a general register"),
    }));
}

/// `mov dst, [rsp + slot]` of an address or an integer.
pub(super) fn reload_general<B: X86>(
    b: &mut Spiller<'_, B>,
    class: ClassId,
    slot: FrameSlot,
) -> ValueName {
    let slot = slot.name();
    match class {
        ClassId::Pointer => b.define::<Pointer>(|dst| Op::General(Gp::ReloadPtr { dst, slot })),
        ClassId::Integer => b.define::<Integer>(|dst| Op::General(Gp::ReloadInt { dst, slot })),
        class => unreachable!("{class:?} is not held in a general register"),
    }
}

/// A sign-extended 8-bit immediate.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "used by x86_64 tests"))]
pub(super) struct Imm8(pub(super) i8);

/// A 32-bit immediate: a displacement's width in the `mod = 10` form.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Imm32(pub(super) i32);

/// An opcode extension: the `/digit` an instruction carries in ModRM.reg where
/// another form of it names a register. Not a register's token, so
/// `modrm_rr(5, rsp)` is not a thing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Digit(u8);

impl Digit {
    /// `81 /0`: `add r/m64, imm32`.
    const ADD: Self = Self(0);
    /// `81 /5`: `sub r/m64, imm32`.
    const SUB: Self = Self(5);
    /// `80 /7`: `cmp r/m8, imm8`.
    const CMP: Self = Self(7);
}

/// What a register field holds: a register, as the token an operand borrows
/// from the allocator's lease, or in ModRM.reg the opcode's [`Digit`]. The one
/// place a backend turns a token into the bits it assembles, so the helpers
/// below (`bit`, `low3`, `nibble`) are the only readers of a number.
pub(super) trait RegField: Copy {
    fn field(self) -> u8;
}

impl<B: IsaBackend, C: Class> RegField for &In<'_, B, C> {
    fn field(self) -> u8 {
        self.number()
    }
}

impl<B: IsaBackend, C: Class> RegField for &Out<'_, B, C> {
    fn field(self) -> u8 {
        self.number()
    }
}

impl<B: IsaBackend, C: Class> RegField for &InOut<'_, B, C> {
    fn field(self) -> u8 {
        self.number()
    }
}

impl RegField for Digit {
    fn field(self) -> u8 {
        self.0
    }
}

/// A register field whose value the instruction reads: an explicit [`In`]
/// read, a tied [`InOut`] operand, or an unwritten architectural constant
/// (such as AVX-512's `k0`). Never a write-only [`Out`], so an instruction
/// cannot encode a source or merged-from register it did not declare as a
/// read to the allocator.
pub(super) trait ReadField: RegField {}

/// A register field the instruction writes: an explicit [`Out`] or a tied
/// [`InOut`] operand.
pub(super) trait WriteField: RegField {}

impl<B: IsaBackend, C: Class> ReadField for &In<'_, B, C> {}
impl<B: IsaBackend, C: Class> ReadField for &InOut<'_, B, C> {}

impl<B: IsaBackend, C: Class> WriteField for &Out<'_, B, C> {}
impl<B: IsaBackend, C: Class> WriteField for &InOut<'_, B, C> {}

/// One bit of a register number, as 0 or 1.
fn bit(register: impl RegField, at: u8) -> u8 {
    (register.field() >> at) & 1
}

/// The low three bits of a register number: the part ModRM and SIB hold.
fn low3(register: impl RegField) -> u8 {
    register.field() & 7
}

/// The low four bits of a register number: what VEX's and EVEX's `vvvv` hold.
fn nibble(register: impl RegField) -> u8 {
    register.field() & 0xF
}

/// `REX.W` with no extension bit set.
const REX_W: u8 = 0x48;

/// `REX.W` plus the extension bits for a two-register form.
///
/// `R` extends the ModRM.reg field (the source here), `B` extends ModRM.rm
/// (the destination).
#[inline(always)]
fn rex_w(reg: impl RegField, rm: impl RegField) -> u8 {
    REX_W | (bit(reg, 3) << 2) | bit(rm, 3)
}

/// `REX.W` plus `R` for the frame form, whose base needs no `B`: `rsp` is
/// below 8.
#[inline(always)]
fn rex_w_frame(reg: impl RegField) -> u8 {
    REX_W | (bit(reg, 3) << 2)
}

/// `rsp` in a register-direct ModRM: `mod = 11`, `rm = 100`. The stack pointer
/// is the frame's, in no file, and this is the one word that names it as a
/// register operand, `add`/`sub rsp, imm32`.
const MODRM_RSP: u8 = 0xC0 | RM_SIB;

/// `rsp` moved by `bytes`: `81 /digit id`, whose `/digit` says add or sub.
fn rsp_imm32(digit: Digit, bytes: u32) -> EncodedInst {
    let mut inst = EncodedInst::new();
    inst.extend(&[REX_W, 0x81, MODRM_RSP | (low3(digit) << 3)]);
    inst.extend(&bytes.to_le_bytes());
    inst
}

/// `add rsp, imm32`.
fn add_rsp(bytes: u32) -> EncodedInst {
    rsp_imm32(Digit::ADD, bytes)
}

/// `sub rsp, imm32`.
fn sub_rsp(bytes: u32) -> EncodedInst {
    rsp_imm32(Digit::SUB, bytes)
}

/// `mov dword [rsp], 0`: `C7 /0 id` at the SIB form `rsp` always takes.
const PROBE: [u8; 7] = [0xC7, RM_SIB, SIB_BASE_ONLY, 0, 0, 0, 0];

/// `sub rsp, size`, entered a page at a time while more than a page remains,
/// each page touched before the next is taken.
///
/// A thread's stack ends in one guard page, and a single `sub` past it lands
/// in whatever is mapped beyond without touching the guard. The probe is a
/// store, so it needs no register and no flags, and it is the instruction's own
/// bytes: `MAX_FRAME` bounds the sequence at 511 pairs.
fn enter_probing(size: u32, out: &mut Encoding<'_>) {
    let mut left = size;
    while left > STACK_PAGE {
        out.bytes(sub_rsp(STACK_PAGE).as_bytes());
        out.bytes(&PROBE);
        left -= STACK_PAGE;
    }
    out.bytes(sub_rsp(left).as_bytes());
}

/// ModRM for the register-direct form: `mod = 11`.
#[inline(always)]
fn modrm_rr(reg: impl RegField, rm: impl RegField) -> u8 {
    0xC0 | (low3(reg) << 3) | low3(rm)
}

/// `REX.W opcode /r` with both operands in registers.
#[inline(always)]
fn rr(opcode: u8, dst: impl RegField, src: impl RegField) -> [u8; 3] {
    [rex_w(src, dst), opcode, modrm_rr(src, dst)]
}

/// `mov [rsp + slot], src`.
fn spill_into(inst: &mut EncodedInst, src: impl RegField, slot: FrameSlot) {
    inst.push(rex_w_frame(src));
    inst.push(0x89);
    frame_operand_into(inst, src, slot);
}

/// `mov dst, [rsp + slot]`.
fn reload_into(inst: &mut EncodedInst, dst: impl RegField, slot: FrameSlot) {
    inst.push(rex_w_frame(dst));
    inst.push(0x8B);
    frame_operand_into(inst, dst, slot);
}

/// The 4-bit condition an x86 `jcc` tests: the conditions the emitter
/// branches on.
///
/// `0F 8x rel32` is one instruction whose low opcode nibble *is* this value, so
/// the assembler encodes it by casting rather than by dispatching to one
/// hand-written mnemonic per condition. Named by the ISA's own mnemonics, with
/// their aliases, because that is what a reader checks against the manual.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Cond {
    /// `jb` / `jc` / `jnae` — CF set; unsigned `<`.
    B = 0x2,
    /// `je` / `jz` — ZF set.
    E = 0x4,
}

/// Bytes from a `jmp`'s start to its displacement field: one opcode byte.
const JMP_DISP: usize = 1;
/// Bytes from a `jcc`'s start to its displacement field: `0F` plus the
/// condition byte.
const JCC_DISP: usize = 2;

/// Write a `rel32` at `pos` so the instruction it belongs to reaches `target`.
///
/// `rel32` is measured from the *end* of the instruction, which is the end of
/// the displacement field itself.
pub(super) fn patch_rel32(code: &mut [u8], pos: usize, target: usize) {
    let rel = (target as i64) - (pos as i64 + 4);
    let rel = i32::try_from(rel).expect("an x86 rel32 spans \u{00b1}2 GiB");
    code[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
}

/// A hardware register number used directly during call-site marshaling.
#[derive(Copy, Clone)]
struct Phys(u8);

impl RegField for Phys {
    fn field(self) -> u8 {
        self.0
    }
}

/// Physical operands fixed by register allocation at an x86-64 batch call site.
struct CallSite {
    symbol: u64,
    dst: u8,
    ctx: u8,
    point: [u8; 2],
    live: super::RegisterMask,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Transfer {
    Save,
    Restore,
}

/// Layout of the temporary stack frame around a single batch call.
#[derive(Copy, Clone)]
struct CallFrame {
    gprs: u64,
    masks: u64,
    vectors: u64,
    gprs_offset: i32,
    masks_offset: i32,
    vectors_offset: i32,
}

fn transfer_call_frame<T: X86>(out: &mut Encoding<'_>, layout: CallFrame, direction: Transfer) {
    let gpr_op = match direction {
        Transfer::Save => 0x89,
        Transfer::Restore => 0x8B,
    };
    let mask_op = match direction {
        Transfer::Save => 0x91,
        Transfer::Restore => 0x90,
    };
    let vec_op = match direction {
        Transfer::Save => 0x11,
        Transfer::Restore => 0x10,
    };
    let mut disp = layout.gprs_offset;
    let mut g = layout.gprs;
    while g != 0 {
        let reg = Phys(g.trailing_zeros() as u8);
        let mut inst = EncodedInst::new();
        inst.push(rex_w_frame(reg));
        inst.push(gpr_op);
        frame_operand_with(&mut inst, reg, Imm32(disp));
        out.bytes(inst.as_bytes());
        disp += 8;
        g &= g - 1;
    }
    let mut disp = layout.masks_offset;
    let mut m = layout.masks;
    while m != 0 {
        let k = Phys(m.trailing_zeros() as u8);
        let inst = Vex::m0f(mask_op).xmm().encode(Ext::reg(k), |inst| {
            frame_operand_with(inst, k, Imm32(disp));
        });
        out.bytes(inst.as_bytes());
        disp += 8;
        m &= m - 1;
    }
    let vec_bytes = i32::try_from(T::VECTOR_BYTES).expect("vector bytes");
    let mut disp = layout.vectors_offset;
    let mut v = layout.vectors;
    while v != 0 {
        let reg = Phys(v.trailing_zeros() as u8);
        let inst = Code::<T>::m0f(vec_op).encode(Ext::reg(reg), |inst| {
            frame_operand_with(inst, reg, Imm32(disp));
        });
        out.bytes(inst.as_bytes());
        disp += vec_bytes;
        v &= v - 1;
    }
}

/// Emit an x86-64 batch call: store `[x, y]` at `[rsp]`, save live clobbered
/// registers, invoke the linked callee with `(ctx, rsp, lanes)`, restore live
/// registers, and load the result vector from `[rsp]`.
fn batch_call<T: X86>(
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
    let [lv, lg, lm, lf] = live;
    let [wv, wg, wm, _] = writes;
    assert_eq!(lf, 0, "flags live across x86-64 batch call");
    assert_eq!(
        lv & (1 << dst),
        0,
        "saving a call result as an incoming value"
    );
    // Argument setup clobbers rdi (7), rsi (6), and rdx (2).
    const ARG_GPRS: u64 = (1 << 7) | (1 << 6) | (1 << 2);
    // Callee `Ret` runs `vzeroupper`, zeroing bits 128+ of vector regs 0..15.
    let gprs = lg & (wg | ARG_GPRS);
    let masks = lm & wm;
    let vectors = lv & (wv | 0xFFFF);
    let vec_bytes = u32::try_from(T::VECTOR_BYTES).expect("vector bytes");
    let gprs_offset = 2 * vec_bytes;
    let masks_offset = gprs_offset + 8 * gprs.count_ones();
    let vectors_offset = (masks_offset + 8 * masks.count_ones()).next_multiple_of(16);
    // Caller enters with rsp % 16 == 8; add 8 so rsp % 16 == 0 before `call`.
    let call_frame = vectors_offset + vec_bytes * vectors.count_ones() + 8;
    let layout = CallFrame {
        gprs,
        masks,
        vectors,
        gprs_offset: i32::try_from(gprs_offset).expect("call frame offset"),
        masks_offset: i32::try_from(masks_offset).expect("call frame offset"),
        vectors_offset: i32::try_from(vectors_offset).expect("call frame offset"),
    };
    out.bytes(sub_rsp(call_frame).as_bytes());
    let store_x = Code::<T>::m0f(0x11).encode(Ext::reg(Phys(x)), |inst| {
        frame_operand_with(inst, Phys(x), Imm32(0));
    });
    let store_y = Code::<T>::m0f(0x11).encode(Ext::reg(Phys(y)), |inst| {
        frame_operand_with(
            inst,
            Phys(y),
            Imm32(i32::try_from(vec_bytes).expect("vector bytes")),
        );
    });
    out.bytes(store_x.as_bytes());
    out.bytes(store_y.as_bytes());
    transfer_call_frame::<T>(out, layout, Transfer::Save);
    // Move `ctx` to `rdi` before overwriting `rsi` and `rdx` in case `ctx` lives in one of them.
    out.bytes(&rr(0x89, Phys(7), Phys(ctx)));
    out.bytes(&rr(0x89, Phys(6), Phys(4)));
    let lanes = (T::VECTOR_BYTES / F32_BYTES) as u32;
    out.bytes(&[0xBA]);
    out.bytes(&lanes.to_le_bytes());
    out.bytes(&[0xE8]);
    out.call(symbol, patch_rel32);
    out.bytes(&[0, 0, 0, 0]);
    transfer_call_frame::<T>(out, layout, Transfer::Restore);
    let load_dst = Code::<T>::m0f(0x10).encode(Ext::reg(Phys(dst)), |inst| {
        frame_operand_with(inst, Phys(dst), Imm32(0));
    });
    out.bytes(load_dst.as_bytes());
    out.bytes(add_rsp(call_frame).as_bytes());
}

// =============================================================================
// The vector operations both tiers encode
// =============================================================================

// What an operation *is* is the architecture's, and so is the opcode that says
// it ([`Opcode::alu`], [`Opcode::lanewise`]); a tier only picks the prefix.

/// A three-operand arithmetic or bitwise instruction: `op dst, a, b`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Alu {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    And,
    /// `!a & b`
    AndNot,
    Or,
    Xor,
    /// `vpaddd`: the integer-domain add.
    IAdd,
    /// `vpsubd`
    ISub,
    /// `vpmulld`: the low half of the product.
    IMul,
    /// `vpminsd`
    IMin,
    /// `vpmaxsd`
    IMax,
    /// `vpminud`
    UMin,
    /// `vpshufb`: each byte of `b` picks a byte of `a` within its 128-bit
    /// lane by its low four bits, or zero where its top bit is set. Every byte
    /// of `b` is below sixteen or is [`NO_BYTE`] where selection emits it.
    Shuffle,
    /// `vpunpckldq`: `a0 b0 a1 b1` in each 128-bit lane.
    UnpackLow,
    /// `vpunpckhdq`: `a2 b2 a3 b3`.
    UnpackHigh,
    /// `vshufps` keeping dwords 0 and 2 of each: `a0 a2 b0 b2`.
    EvenLanes,
    /// `vgf2p8affineqb dst, a, b, 0`: each byte of `a` by the 8x8 bit matrix
    /// in the same quadword of `b`, over GF(2). Bit `i` of a result byte is
    /// the parity of the byte and the quadword's byte `7 - i` (SDM, the
    /// `affine_byte` pseudocode). Only on a target with GFNI
    /// ([`feature_ops`](super::feature_ops)).
    Affine,
}

/// A one-source instruction: `op dst, src`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Lanewise {
    Sqrt,
    /// `vcvttps2dq`
    ToInt,
    /// `vcvtdq2ps`
    FromInt,
    /// `vpmovzxbd`: bytes widened to dword lanes.
    WidenBytes,
}

/// The predicate of a `vcmpps`: its imm8.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Pred {
    Eq = 0,
    Lt = 1,
    Le = 2,
    Ne = 4,
    Ge = 5,
    /// `>`: the unordered-safe "not less-or-equal".
    Nle = 6,
}

/// The rounding mode of a `vroundps` or `vrndscaleps`: its imm8.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Rounding {
    Nearest = 0,
    Floor = 1,
    Ceil = 2,
}

/// The three x86-64 FMA3 packed-single forms (`0F38`, `66`, `W=0`): all
/// compute `a·b + c` with one rounding, differing only in which operand is
/// tied to the destination register `dst` (`ModRM.reg`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum FmaForm {
    /// `vfmadd132ps dst(a), src2(c), src3(b)`: `dst = dst * src3 + src2`.
    R132,
    /// `vfmadd213ps dst(b), src2(a), src3(c)`: `dst = src2 * dst + src3`.
    R213,
    /// `vfmadd231ps dst(c), src2(a), src3(b)`: `dst = src2 * src3 + dst`.
    R231,
}

impl FmaForm {
    pub(super) const fn opcode(self) -> u8 {
        match self {
            FmaForm::R132 => 0x98,
            FmaForm::R213 => 0xA8,
            FmaForm::R231 => 0xB8,
        }
    }

    pub(super) const fn neg_opcode(self) -> u8 {
        match self {
            FmaForm::R132 => 0x9C,
            FmaForm::R213 => 0xAC,
            FmaForm::R231 => 0xBC,
        }
    }
}

/// The direction of an integer shift by an immediate, which is the `/digit` of
/// its opcode ([`Direction::digit`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Direction {
    Left,
    Right,
    /// The sign bit shifted in.
    SignedRight,
}

impl Direction {
    /// `0F 72 /6` is `pslld`, `/2` is `psrld`, `/4` is `psrad`.
    const fn digit(self) -> Digit {
        match self {
            Direction::Left => Digit(6),
            Direction::Right => Digit(2),
            Direction::SignedRight => Digit(4),
        }
    }
}

// =============================================================================
// The vector encoder: one instruction set, two prefixes
// =============================================================================

// VEX and EVEX are two prefixes on the same instructions. The opcode map, the
// implied legacy prefix, `W`, the opcode byte and the ModRM/SIB tail are the
// instruction's and are written once, by [`Opcode`]; what the prefix adds is
// where the registers' high bits go, which is [`Scheme`]'s alone.

/// The opcode map an instruction lives in: the field Intel calls `mmmmm` (VEX)
/// or `mm` (EVEX), a map *selector*, nothing more.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Map {
    /// `0F`
    M0F = 1,
    /// `0F38`
    M0F38 = 2,
    /// `0F3A`
    M0F3A = 3,
}

/// The legacy prefix the instruction implies (`pp`).
#[derive(Clone, Copy)]
pub(super) enum Pp {
    /// No implied prefix.
    None = 0,
    /// `66`
    P66 = 1,
    /// `F3`
    F3 = 2,
}

/// The register bits one instruction's prefix carries, uninverted: what a
/// [`Scheme`] folds into its prefix.
#[derive(Clone, Copy, Default)]
pub(super) struct Ext {
    /// `R`: bit 3 of ModRM.reg (or of the `/digit`).
    r: u8,
    /// EVEX's `R'`: bit 4 of ModRM.reg.
    r4: u8,
    /// `X`: bit 3 of the SIB index, or, where `rm` is a register, bit 4 of it,
    /// which only EVEX has the room to say.
    x: u8,
    /// `B`: bit 3 of ModRM.rm, or of the base.
    b: u8,
    /// `vvvv`: the low four bits of the second source, or `None` where the
    /// instruction has none and the field must read `1111`.
    vvvv: Option<u8>,
    /// EVEX's `V'`: bit 4 of the `vvvv` source, or of a VSIB index.
    v: u8,
}

impl Ext {
    /// The bits ModRM.reg contributes.
    fn reg(reg: impl RegField) -> Self {
        Self {
            r: bit(reg, 3),
            r4: bit(reg, 4),
            ..Self::default()
        }
    }

    /// With `source` as the `vvvv` operand.
    fn vvvv(self, source: impl RegField) -> Self {
        Self {
            vvvv: Some(nibble(source)),
            v: bit(source, 4),
            ..self
        }
    }
}

/// A prefix encoding for the vector instructions: [`VexPrefix`] or
/// [`EvexPrefix`].
pub(super) trait Scheme: Copy {
    /// The prefix at the tier's full vector width.
    const FULL: Self;
    /// The 128-bit form: for the few `xmm`-only instructions (`vmovq`,
    /// `vextractps`, the `k` family), which `#UD` at the wider length.
    fn xmm(self) -> Self;
    /// Write the ModRM, SIB and displacement of `[rsp + slot]` for a move of
    /// one whole vector of this prefix's length. EVEX compresses a
    /// displacement that is a multiple of that length into one byte.
    fn write_vector_frame(self, inst: &mut EncodedInst, reg: impl RegField, slot: FrameSlot) {
        frame_operand_into(inst, reg, slot);
    }
    /// Write the prefix and the opcode byte.
    fn write(op: &Opcode<Self>, ext: Ext, inst: &mut EncodedInst);
}

/// A prefix stores the register-extension bits inverted.
const fn inverted(bit: u8) -> u8 {
    bit ^ 1
}

/// VEX: sixteen registers, 128 or 256 bits wide.
#[derive(Clone, Copy)]
pub(super) struct VexPrefix {
    /// `VEX.L`.
    l256: bool,
}

impl Scheme for VexPrefix {
    const FULL: Self = Self { l256: true };

    fn xmm(self) -> Self {
        Self { l256: false }
    }

    /// The two-byte form where it can say everything (map `0F`, `W0`, no `X`
    /// or `B`), else the three-byte one.
    fn write(op: &Opcode<Self>, e: Ext, inst: &mut EncodedInst) {
        let rest =
            ((!e.vvvv.unwrap_or(0) & 0xF) << 3) | ((op.scheme.l256 as u8) << 2) | op.pp as u8;
        let r = inverted(e.r) << 7;
        if op.map == Map::M0F && !op.w && e.x | e.b == 0 {
            inst.extend(&[0xC5, r | rest]);
        } else {
            inst.extend(&[
                0xC4,
                r | (inverted(e.x) << 6) | (inverted(e.b) << 5) | op.map as u8,
                ((op.w as u8) << 7) | rest,
            ]);
        }
        inst.push(op.byte);
    }
}

/// EVEX: thirty-two registers, 128 to 512 bits wide, and a writemask.
#[derive(Clone, Copy)]
pub(super) struct EvexPrefix {
    /// `EVEX.L'L`: `10` for the `zmm` form, `00` for `xmm`.
    ll: u8,
    /// `EVEX.aaa`: the writemask register's number, or none (`aaa = 0`, a
    /// field the encoding fixes: `k0` is in no file). Merge-masking (`z = 0`),
    /// which for a store means the masked-off lanes are left in memory
    /// untouched.
    aaa: Option<u8>,
}

impl EvexPrefix {
    /// Bytes in one vector of this length: 16 for `xmm`, 64 for `zmm`.
    const fn vector_bytes(self) -> i32 {
        16 << self.ll
    }

    /// The ModRM, SIB and displacement of `[rsp + disp]` for a move of one
    /// whole vector of this length: one displacement byte where `disp` is a
    /// whole number of vectors within a byte's reach, else `disp32`.
    fn vector_at(self, inst: &mut EncodedInst, reg: impl RegField, disp: i32) {
        match Disp8N::of_whole_vectors(disp, self) {
            Some(compressed) => frame_operand_with(inst, reg, compressed),
            None => frame_operand_with(inst, reg, Imm32(disp)),
        }
    }
}

impl Scheme for EvexPrefix {
    const FULL: Self = Self {
        ll: 0b10,
        aaa: None,
    };

    fn xmm(self) -> Self {
        Self { ll: 0, ..self }
    }

    fn write_vector_frame(self, inst: &mut EncodedInst, reg: impl RegField, slot: FrameSlot) {
        self.vector_at(inst, reg, slot_disp(slot));
    }

    fn write(op: &Opcode<Self>, e: Ext, inst: &mut EncodedInst) {
        let vvvv = !e.vvvv.unwrap_or(0) & 0xF;
        let aaa = op.scheme.aaa.unwrap_or(0);
        inst.extend(&[
            0x62,
            (inverted(e.r) << 7)
                | (inverted(e.x) << 6)
                | (inverted(e.b) << 5)
                | (inverted(e.r4) << 4)
                | op.map as u8,
            ((op.w as u8) << 7) | (vvvv << 3) | (1 << 2) | op.pp as u8,
            // z = 0 (merge), L'L, b(roadcast) = 0, V', aaa.
            (op.scheme.ll << 5) | (inverted(e.v) << 3) | aaa,
            op.byte,
        ]);
    }
}

/// An EVEX compressed displacement: one byte the processor multiplies by the
/// instruction's memory operand size.
///
/// That size is a property of the instruction, so the one constructor takes
/// the prefix that will encode it and nothing else can name a scale: a
/// displacement compressed for one vector length cannot be attached to an
/// instruction of another by a caller picking a number. It is for a move of
/// one whole vector (the full-vector-memory tuple), which is all this module
/// addresses the frame with.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Disp8N(i8);

impl Disp8N {
    /// `offset` as a count of `prefix`'s vectors, or `None` where it is not a
    /// whole number of them or the count does not fit a byte: the caller then
    /// writes the full `disp32`.
    fn of_whole_vectors(offset: i32, prefix: EvexPrefix) -> Option<Self> {
        let unit = prefix.vector_bytes();
        if offset % unit != 0 {
            return None;
        }
        i8::try_from(offset / unit).ok().map(Self)
    }
}

impl Disp for Disp8N {
    const MOD: u8 = 0x40;
    #[inline(always)]
    fn emit_inst(self, inst: &mut EncodedInst) {
        inst.push(self.0 as u8);
    }
}

/// A displacement the prefix scheme `S` reads as written. EVEX scales an
/// 8-bit one by the operand size (`disp8*N`), so [`Imm8`] is not one of its
/// displacements: it would encode a different address than it names.
pub(super) trait DispIn<S>: Disp {}

impl<S> DispIn<S> for NoDisp {}
impl<S> DispIn<S> for Imm32 {}
impl DispIn<VexPrefix> for Imm8 {}
impl DispIn<EvexPrefix> for Disp8N {}

/// The identity of one vector instruction: opcode map, implied legacy prefix,
/// `W` bit, opcode byte, and the vector length and (EVEX) writemask the prefix
/// scheme carries. This is *which instruction* — constant per mnemonic, so each
/// mnemonic states it once and the operand form (`rrr`, `rm`, ...) supplies the
/// per-call registers.
#[derive(Clone, Copy)]
pub(super) struct Opcode<S> {
    map: Map,
    pp: Pp,
    w: bool,
    byte: u8,
    /// The imm8 that follows the operands: a `vcmpps` predicate, a rounding
    /// mode, a shift count, a lane index, a `vpternlogd` truth table.
    imm: Option<u8>,
    scheme: S,
}

/// A VEX-encoded instruction.
pub(super) type Vex = Opcode<VexPrefix>;
/// An EVEX-encoded instruction.
pub(super) type Evex = Opcode<EvexPrefix>;

impl<S: Scheme> Opcode<S> {
    const fn new(map: Map, pp: Pp, byte: u8) -> Self {
        Self {
            map,
            pp,
            w: false,
            byte,
            imm: None,
            scheme: S::FULL,
        }
    }
    /// Map `0F`, no prefix — the packed-single family.
    pub(super) const fn m0f(byte: u8) -> Self {
        Self::new(Map::M0F, Pp::None, byte)
    }
    /// Map `0F`, `66` — the integer-domain family.
    pub(super) const fn m0f_66(byte: u8) -> Self {
        Self::new(Map::M0F, Pp::P66, byte)
    }
    /// Map `0F`, `F3`.
    pub(super) const fn m0f_f3(byte: u8) -> Self {
        Self::new(Map::M0F, Pp::F3, byte)
    }
    /// Map `0F38`, `66`.
    pub(super) const fn m0f38_66(byte: u8) -> Self {
        Self::new(Map::M0F38, Pp::P66, byte)
    }
    /// Map `0F38`, `F3` — the mask-to-vector widening family.
    pub(super) const fn m0f38_f3(byte: u8) -> Self {
        Self::new(Map::M0F38, Pp::F3, byte)
    }
    /// Map `0F3A`, `66` — the imm8 family (round, insert/extract, ternlog).
    pub(super) const fn m0f3a_66(byte: u8) -> Self {
        Self::new(Map::M0F3A, Pp::P66, byte)
    }

    /// The 64-bit-operand (`W = 1`) form of this instruction.
    pub(super) const fn w1(self) -> Self {
        Self { w: true, ..self }
    }
    /// The 128-bit form of this instruction.
    pub(super) fn xmm(self) -> Self {
        Self {
            scheme: self.scheme.xmm(),
            ..self
        }
    }
    /// This instruction with its imm8, which every operand form emits last.
    pub(super) const fn imm(self, imm: u8) -> Self {
        Self {
            imm: Some(imm),
            ..self
        }
    }

    /// The instruction a three-operand [`Alu`] op is.
    pub(super) const fn alu(op: Alu) -> Self {
        match op {
            Alu::Add => Self::m0f(0x58),
            Alu::Sub => Self::m0f(0x5C),
            Alu::Mul => Self::m0f(0x59),
            Alu::Div => Self::m0f(0x5E),
            Alu::Min => Self::m0f(0x5D),
            Alu::Max => Self::m0f(0x5F),
            Alu::And => Self::m0f(0x54),
            Alu::AndNot => Self::m0f(0x55),
            Alu::Or => Self::m0f(0x56),
            Alu::Xor => Self::m0f(0x57),
            Alu::IAdd => Self::m0f_66(0xFE),
            Alu::ISub => Self::m0f_66(0xFA),
            Alu::IMul => Self::m0f38_66(0x40),
            Alu::IMin => Self::m0f38_66(0x39),
            Alu::IMax => Self::m0f38_66(0x3D),
            Alu::UMin => Self::m0f38_66(0x3B),
            Alu::Shuffle => Self::m0f38_66(0x00),
            Alu::UnpackLow => Self::m0f_66(0x62),
            Alu::UnpackHigh => Self::m0f_66(0x6A),
            Alu::EvenLanes => Self::m0f(0xC6).imm(0x88),
            Alu::Affine => Self::m0f3a_66(0xCE).w1().imm(0),
        }
    }

    /// The instruction a one-source [`Lanewise`] op is.
    pub(super) const fn lanewise(op: Lanewise) -> Self {
        match op {
            Lanewise::Sqrt => Self::m0f(0x51),
            Lanewise::ToInt => Self::m0f_f3(0x5B),
            Lanewise::FromInt => Self::m0f(0x5B),
            Lanewise::WidenBytes => Self::m0f38_66(0x31),
        }
    }

    /// The prefix and opcode, then `tail` (ModRM and what follows it), then the
    /// imm8.
    fn encode(self, ext: Ext, tail: impl FnOnce(&mut EncodedInst)) -> EncodedInst {
        let mut inst = EncodedInst::new();
        S::write(&self, ext, &mut inst);
        tail(&mut inst);
        if let Some(imm) = self.imm {
            inst.push(imm);
        }
        inst
    }

    /// `op reg, vvvv, rm` with `rm` a register: the three-operand form.
    ///
    /// Both `vvvv` and `rm` must be [`ReadField`]s (declared reads or tied
    /// operands), so a write-only [`Out`] cannot be encoded as a source or
    /// merged-from register.
    pub(super) fn rrr(
        self,
        reg: impl WriteField,
        vvvv: impl ReadField,
        rm: impl ReadField,
    ) -> EncodedInst {
        self.registers(Ext::reg(reg).vvvv(vvvv), reg, rm)
    }

    /// `op dst, dst, dst`: a dependency-breaking or constant-producing idiom
    /// (`vxorps`, `vpcmpeqd`, `vpternlogd 0xFF`) whose output does not depend
    /// on `dst`'s prior contents. Taking a single register prevents misuse
    /// with a separate source operand (such as merging scalar conversions).
    pub(super) fn idiom(self, dst: impl WriteField) -> EncodedInst {
        self.registers(Ext::reg(dst).vvvv(dst), dst, dst)
    }

    /// `op /digit dst(vvvv), src(rm)`: the opcode-extension form (`vpslld`,
    /// `vpsrld`, `vpsrad`) where `ModRM.reg` holds `/digit` and `vvvv` is the
    /// destination.
    pub(super) fn vrr(
        self,
        digit: Digit,
        dst: impl WriteField,
        src: impl ReadField,
    ) -> EncodedInst {
        self.registers(Ext::reg(digit).vvvv(dst), digit, src)
    }

    /// `op reg, rm` with no `vvvv` source.
    pub(super) fn rr(self, reg: impl RegField, rm: impl RegField) -> EncodedInst {
        self.registers(Ext::reg(reg), reg, rm)
    }

    fn registers(self, ext: Ext, reg: impl RegField, rm: impl RegField) -> EncodedInst {
        let ext = Ext {
            x: bit(rm, 4),
            b: bit(rm, 3),
            ..ext
        };
        self.encode(ext, |inst| inst.push(modrm_rr(reg, rm)))
    }

    /// An instruction with no operands.
    pub(super) fn bare(self) -> EncodedInst {
        self.encode(Ext::default(), |_| {})
    }

    /// `op reg, [base + disp]`: the memory-operand form, for any base and any
    /// displacement the scheme reads as written.
    pub(super) fn rm<D: DispIn<S>>(
        self,
        reg: impl RegField,
        base: impl RegField,
        disp: D,
    ) -> EncodedInst {
        let ext = Ext {
            b: bit(base, 3),
            ..Ext::reg(reg)
        };
        self.encode(ext, |inst| mem_operand_into(inst, reg, base, disp))
    }

    /// `op reg, [rsp + slot]`: the frame form ([`frame_operand_into`]). The
    /// stack pointer is no operand, so there is no `B` to extend.
    pub(super) fn frame(self, reg: impl RegField, slot: FrameSlot) -> EncodedInst {
        self.encode(Ext::reg(reg), |inst| frame_operand_into(inst, reg, slot))
    }

    /// `op reg, [rsp + slot]` for a move of one whole vector of this opcode's
    /// length (`vmovups`). On EVEX the displacement is one byte where the slot
    /// is a whole number of vectors within a byte's reach, else `disp32`.
    pub(super) fn frame_vector(self, reg: impl RegField, slot: FrameSlot) -> EncodedInst {
        let scheme = self.scheme;
        self.encode(Ext::reg(reg), |inst| {
            scheme.write_vector_frame(inst, reg, slot);
        })
    }

    /// `op reg, [rip + disp32]`: the displacement is the last four bytes, a
    /// label field.
    pub(super) fn rip(self, reg: impl RegField) -> EncodedInst {
        debug_assert!(self.imm.is_none(), "an imm8 would follow the label field");
        self.encode(Ext::reg(reg), |inst| rip_operand_into(inst, reg))
    }

    /// `op reg, [base + index*4]` — the SIB form with a scaled index, which a
    /// broadcast load reads one element of a plane through.
    pub(super) fn rm_scaled4(
        self,
        reg: impl RegField,
        base: impl RegField,
        index: impl RegField,
    ) -> EncodedInst {
        debug_assert!(low3(index) != RM_SIB, "rsp/r12 cannot index a SIB");
        let ext = Ext {
            x: bit(index, 3),
            b: bit(base, 3),
            ..Ext::reg(reg)
        };
        self.encode(ext, |inst| scaled4_operand_into(inst, reg, base, index))
    }

    /// `op reg, [base + vecINDEX*4]` — the VSIB form, whose index is a
    /// *vector* register: one address per lane, scale 4, no displacement. The
    /// SIB bytes are a GPR index's, but as a vector number `100` is
    /// `ymm4`/`ymm12`, which a gather may perfectly well be indexed by. The
    /// EVEX gather's mask is in `aaa`, and `vvvv` reads `1111`.
    pub(super) fn vsib_scaled4(
        self,
        reg: impl RegField,
        base: impl RegField,
        index: impl RegField,
    ) -> EncodedInst {
        self.vsib(Ext::reg(reg), reg, base, index)
    }

    /// [`Opcode::vsib_scaled4`] with `vvvv`, which is the VEX gather's mask.
    pub(super) fn vsib_scaled4_masked(
        self,
        reg: impl WriteField,
        mask: impl ReadField,
        base: impl ReadField,
        index: impl ReadField,
    ) -> EncodedInst {
        self.vsib(Ext::reg(reg).vvvv(mask), reg, base, index)
    }

    fn vsib(
        self,
        ext: Ext,
        reg: impl RegField,
        base: impl RegField,
        index: impl RegField,
    ) -> EncodedInst {
        let ext = Ext {
            x: bit(index, 3),
            b: bit(base, 3),
            v: bit(index, 4),
            ..ext
        };
        self.encode(ext, |inst| scaled4_operand_into(inst, reg, base, index))
    }
}

impl Vex {
    /// `op reg, vvvv, rm, is4` with four registers: the fourth sits in bits
    /// `7..4` of the trailing immediate (`imm8[7:4]`), as `vblendvps` takes its
    /// mask.
    pub(super) fn rrrr(
        self,
        reg: impl WriteField,
        vvvv: impl ReadField,
        rm: impl ReadField,
        is4: impl ReadField,
    ) -> EncodedInst {
        debug_assert!(self.imm.is_none(), "is4 occupies the imm8 byte");
        self.imm(nibble(is4) << 4).rrr(reg, vvvv, rm)
    }
}

impl Evex {
    /// This instruction under the writemask register `k`.
    pub(super) fn masked(self, k: impl ReadField) -> Self {
        Self {
            scheme: EvexPrefix {
                aaa: Some(k.field()),
                ..self.scheme
            },
            ..self
        }
    }
}

// =============================================================================
// The vector instructions both tiers share
// =============================================================================

/// The opcode of tier `T`'s prefix scheme.
type Code<T> = Opcode<<T as X86>::Prefix>;

/// An x86 vector instruction, generic over what its operands are ([`Stage`]),
/// like [`Gp`], and over the tier that selects it. VEX and EVEX are both
/// three-operand and non-destructive, so no destination is tied to a source
/// unless it says so with a `Tie`, and an operand may be the register the
/// result is written to.
///
/// The variants are the instructions both tiers have; an instruction only one
/// has is a variant of that tier's [`X86::Extra`], which the other tier's
/// type does not contain.
pub(super) enum Inst<S: Stage, T: X86> {
    /// `op dst, a, b`
    Alu {
        op: Alu,
        dst: S::Write<Vector>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `op dst, src`
    Unary {
        op: Lanewise,
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `vroundps`/`vrndscaleps dst, src, mode`: scale 0, so an integer.
    /// (Opcode `08` is packed-single; `09` is packed-double and needs `W1`.)
    Round {
        mode: Rounding,
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `vpslld`/`vpsrld dst, src, amount`
    Shift {
        direction: Direction,
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
        amount: u8,
    },
    /// `vfmadd{132,213,231}ps dst, src2, src3`: fused multiply-add, one
    /// rounding. `dst` is tied; which of `(a, b, c)` it holds is [`FmaForm`]'s.
    /// FMA3 is not implied by AVX2 in CPUID, which is why `crate::codegen::isa`'s
    /// x86-64 probe asks for both before either tier can be selected.
    Fma {
        form: FmaForm,
        dst: S::Tie<Vector>,
        src2: S::Read<Vector>,
        src3: S::Read<Vector>,
    },
    /// `vfnmadd{132,213,231}ps dst, src2, src3`: fused negative multiply-add
    /// (`c - a * b`), one rounding. `dst` is tied; which of `(a, b, c)` it
    /// holds is [`FmaForm`]'s.
    Fnma {
        form: FmaForm,
        dst: S::Tie<Vector>,
        src2: S::Read<Vector>,
        src3: S::Read<Vector>,
    },
    /// All-ones, whatever `dst` held ([`X86::ones`]). Its reads are not
    /// operands, because the result does not depend on them.
    Ones { dst: S::Write<Vector> },
    /// `vxorps dst, dst, dst`: zero, whatever `dst` held. Its reads are not
    /// operands, because the result does not depend on them.
    Zero { dst: S::Write<Vector> },
    /// `vmovaps dst, src`
    Mov {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `vbroadcastss dst, [rip + at]`: one pool entry, whose label the
    /// kernel's constants bind.
    LoadConst { dst: S::Write<Vector>, at: Label },
    /// `vmovups [rsp + slot], src`: the allocator's spill.
    SpillVector { src: S::Read<Vector>, slot: S::Slot },
    /// `vmovups dst, [rsp + slot]`: the allocator's reload.
    ReloadVector {
        dst: S::Write<Vector>,
        slot: S::Slot,
    },
    /// `vcvtsi2ss dst, merge, src`: convert the zero-extended lattice index as
    /// a signed `i64` into lane 0 of `dst`, merging lanes 1..3 from `merge`.
    /// Instruction selection passes a fresh [`Inst::Zero`] for `merge` so
    /// full-width `vxorps` breaks the false dependency on stale register
    /// contents without requiring AVX-512VL.
    IndexScalar {
        dst: S::Write<Vector>,
        merge: S::Read<Vector>,
        src: S::Read<Integer>,
    },
    SplatScalar {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `vcvttss2si dst, src`: lane 0, truncated to a 64-bit integer. EVEX
    /// where the tier is AVX-512, so the source may be `zmm16..31`.
    Cvtt {
        dst: S::Write<Integer>,
        src: S::Read<Vector>,
    },
    /// `vmovq dst, src`: eight bytes into the low lanes, the rest zeroed.
    Movq {
        dst: S::Write<Vector>,
        src: S::Read<Integer>,
    },
    /// `vmovups [dst], src` with no displacement: a whole batch to the
    /// address the store's arithmetic computed.
    StoreBatch {
        dst: Mem<S, NoDisp>,
        src: S::Read<Vector>,
    },
    /// `vbroadcastss dst, [src]`: one `f32`, a pool entry or a uniform, into
    /// every lane. A full `disp32`, never EVEX's compressed `disp8`, which
    /// scales the byte by the tuple's element size.
    Broadcast {
        dst: S::Write<Vector>,
        src: Mem<S, Imm32>,
    },
    /// `vbroadcastss dst, [base + index*4]`: one element of a plane.
    BroadcastIndexed {
        dst: S::Write<Vector>,
        base: S::Read<Pointer>,
        index: S::Read<Integer>,
    },
    /// `vbroadcasti128` (`vbroadcasti32x4` under EVEX) `dst, [base +
    /// index*4]`: sixteen bytes of a plane into every 128-bit lane.
    BroadcastRow {
        dst: S::Write<Vector>,
        base: S::Read<Pointer>,
        index: S::Read<Integer>,
    },
    /// `vmovups dst, [base + index*4]`: one full SIMD vector loaded from a
    /// provably contiguous in-bounds span starting at `index`.
    LoadBatchIndexed {
        dst: S::Write<Vector>,
        base: S::Read<Pointer>,
        index: S::Read<Integer>,
    },
    /// Direct call to an outlined batch callee.
    Call {
        live: Option<super::RegisterMask>,
        dst: S::Write<Vector>,
        ctx: S::Read<Pointer>,
        x: S::Read<Vector>,
        y: S::Read<Vector>,
        flags: S::Write<Flags>,
        symbol: u64,
    },
    /// One vector input of a batch callee: `vmovups dst, [base + axis*VECTOR_BYTES]`.
    Argument {
        dst: S::Write<Vector>,
        base: S::Read<Pointer>,
        axis: u8,
    },
    /// An instruction only tier `T` has.
    Extra(T::Extra<S>),
}

impl<T: X86> Inst<Selected, T> {
    /// Rebuild at stage `To`, visiting each operand once, in field order.
    fn walk<To: Stage>(&self, f: &mut impl Rebind<To>) -> Inst<To, T> {
        match self {
            Inst::Alu { op, dst, a, b } => Inst::Alu {
                op: *op,
                dst: f.write(dst),
                a: f.read(*a),
                b: f.read(*b),
            },
            Inst::Unary { op, dst, src } => Inst::Unary {
                op: *op,
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::Round { mode, dst, src } => Inst::Round {
                mode: *mode,
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::Shift {
                direction,
                dst,
                src,
                amount,
            } => Inst::Shift {
                direction: *direction,
                dst: f.write(dst),
                src: f.read(*src),
                amount: *amount,
            },
            Inst::Fma {
                form,
                dst,
                src2,
                src3,
            } => Inst::Fma {
                form: *form,
                dst: f.tie(dst),
                src2: f.read(*src2),
                src3: f.read(*src3),
            },
            Inst::Fnma {
                form,
                dst,
                src2,
                src3,
            } => Inst::Fnma {
                form: *form,
                dst: f.tie(dst),
                src2: f.read(*src2),
                src3: f.read(*src3),
            },
            Inst::Ones { dst } => Inst::Ones { dst: f.write(dst) },
            Inst::Zero { dst } => Inst::Zero { dst: f.write(dst) },
            Inst::Mov { dst, src } => Inst::Mov {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::LoadConst { dst, at } => Inst::LoadConst {
                dst: f.write(dst),
                at: *at,
            },
            Inst::SpillVector { src, slot } => Inst::SpillVector {
                src: f.read(*src),
                slot: f.slot(*slot),
            },
            Inst::ReloadVector { dst, slot } => Inst::ReloadVector {
                dst: f.write(dst),
                slot: f.slot(*slot),
            },
            Inst::IndexScalar { dst, merge, src } => Inst::IndexScalar {
                dst: f.write(dst),
                merge: f.read(*merge),
                src: f.read(*src),
            },
            Inst::SplatScalar { dst, src } => Inst::SplatScalar {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::Cvtt { dst, src } => Inst::Cvtt {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::Movq { dst, src } => Inst::Movq {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Inst::StoreBatch { dst, src } => Inst::StoreBatch {
                dst: dst.walk(f),
                src: f.read(*src),
            },
            Inst::Broadcast { dst, src } => Inst::Broadcast {
                dst: f.write(dst),
                src: src.walk(f),
            },
            Inst::BroadcastIndexed { dst, base, index } => Inst::BroadcastIndexed {
                dst: f.write(dst),
                base: f.read(*base),
                index: f.read(*index),
            },
            Inst::BroadcastRow { dst, base, index } => Inst::BroadcastRow {
                dst: f.write(dst),
                base: f.read(*base),
                index: f.read(*index),
            },
            Inst::LoadBatchIndexed { dst, base, index } => Inst::LoadBatchIndexed {
                dst: f.write(dst),
                base: f.read(*base),
                index: f.read(*index),
            },
            Inst::Call {
                live,
                dst,
                ctx,
                x,
                y,
                flags,
                symbol,
            } => Inst::Call {
                live: *live,
                dst: f.write(dst),
                ctx: f.read(*ctx),
                x: f.read(*x),
                y: f.read(*y),
                flags: f.write(flags),
                symbol: *symbol,
            },
            Inst::Argument { dst, base, axis } => Inst::Argument {
                dst: f.write(dst),
                base: f.read(*base),
                axis: *axis,
            },
            Inst::Extra(extra) => Inst::Extra(T::walk_extra(extra, f)),
        }
    }
}

impl<'m, T: X86> Inst<Bound<'m, T>, T> {
    fn encode(&self) -> EncodedInst {
        match self {
            Inst::Alu { op, dst, a, b } => Code::<T>::alu(*op).rrr(dst, a, b),
            Inst::Unary { op, dst, src } => Code::<T>::lanewise(*op).rr(dst, src),
            Inst::Round { mode, dst, src } => {
                Code::<T>::m0f3a_66(0x08).imm(*mode as u8).rr(dst, src)
            }
            // The destination is `vvvv` and the `/digit` is `reg`.
            Inst::Shift {
                direction,
                dst,
                src,
                amount,
            } => Code::<T>::m0f_66(0x72)
                .imm(*amount)
                .vrr(direction.digit(), dst, src),
            Inst::Fma {
                form,
                dst,
                src2,
                src3,
            } => Code::<T>::m0f38_66(form.opcode()).rrr(dst, src2, src3),
            Inst::Fnma {
                form,
                dst,
                src2,
                src3,
            } => Code::<T>::m0f38_66(form.neg_opcode()).rrr(dst, src2, src3),
            Inst::Ones { dst } => T::ones(dst),
            Inst::Zero { dst } => Code::<T>::alu(Alu::Xor).idiom(dst),
            Inst::Mov { dst, src } => Code::<T>::m0f(0x28).rr(dst, src),
            Inst::LoadConst { dst, .. } => Code::<T>::m0f38_66(0x18).rip(dst),
            Inst::SpillVector { src, slot } => Code::<T>::m0f(0x11).frame_vector(src, *slot),
            Inst::ReloadVector { dst, slot } => Code::<T>::m0f(0x10).frame_vector(dst, *slot),
            // Only the low scalar survives the following broadcast; `merge` is
            // freshly zeroed by instruction selection so `vcvtsi2ss` has no
            // false dependency on stale register contents.
            Inst::IndexScalar { dst, merge, src } => {
                Code::<T>::m0f_f3(0x2A).w1().xmm().rrr(dst, merge, src)
            }
            Inst::SplatScalar { dst, src } => Code::<T>::m0f38_66(0x18).rr(dst, src),
            Inst::Cvtt { dst, src } => Code::<T>::m0f_f3(0x2C).w1().rr(dst, src),
            Inst::Movq { dst, src } => Code::<T>::m0f_66(0x6E).w1().xmm().rr(dst, src),
            Inst::StoreBatch { dst, src } => Code::<T>::m0f(0x11).rm(src, &dst.base, dst.disp),
            Inst::Broadcast { dst, src } => Code::<T>::m0f38_66(0x18).rm(dst, &src.base, src.disp),
            Inst::BroadcastIndexed { dst, base, index } => {
                Code::<T>::m0f38_66(0x18).rm_scaled4(dst, base, index)
            }
            Inst::BroadcastRow { dst, base, index } => {
                Code::<T>::m0f38_66(0x5A).rm_scaled4(dst, base, index)
            }
            Inst::LoadBatchIndexed { dst, base, index } => {
                Code::<T>::m0f(0x10).rm_scaled4(dst, base, index)
            }
            Inst::Call { .. } => unreachable!("call requires a linked entry"),
            Inst::Argument { dst, base, axis } => Code::<T>::m0f(0x10).rm(
                dst,
                base,
                Imm32(i32::from(*axis) * i32::try_from(T::VECTOR_BYTES).expect("vector bytes")),
            ),
            Inst::Extra(extra) => T::encode_extra(extra),
        }
    }

    /// The instruction's bytes, and the label fields in them.
    fn assemble(&self, out: &mut Encoding<'_>) {
        let inst = self.encode();
        out.bytes(inst.as_bytes());
        if let Inst::LoadConst { at, .. } = self {
            // The displacement is the instruction's last four bytes.
            out.field(inst.as_bytes().len() - 4, *at, patch_rel32);
        }
    }
}

/// What the selection pipeline builds for tier `T`: a vector instruction or a
/// general-register one (the loop nest's, and the store's address
/// arithmetic). One type so a block holds both; no derives, because a
/// selected instruction owns its definitions.
pub(super) enum Op<S: Stage, T: X86> {
    Vector(Inst<S, T>),
    General(Gp<S>),
}

impl<T: X86> Op<Selected, T> {
    pub(super) fn walk<To: Stage>(&self, f: &mut impl Rebind<To>) -> Op<To, T> {
        match self {
            Op::Vector(inst) => Op::Vector(inst.walk(f)),
            Op::General(gp) => Op::General(gp.walk(f)),
        }
    }
}

impl<'m, T: X86> Op<Bound<'m, T>, T> {
    pub(super) fn assemble(&self, out: &mut Encoding<'_>) {
        match self {
            Op::Vector(inst) => inst.assemble(out),
            Op::General(gp) => gp.assemble(out),
        }
    }
}

// =============================================================================
// Displacements
// =============================================================================

/// Bytes one `f32` occupies: the element pitch of a uniform block.
pub(super) const F32_BYTES: u64 = 4;

/// The `disp32` that reaches element `index` of an array of `size`-byte
/// elements: the one place a uniform's or a pool entry's 64-bit position meets
/// the width x86 gives a displacement, shared by the VEX and EVEX tiers the
/// way [`mem_operand_into`] is.
///
/// # Errors
///
/// [`CompileError::BudgetExceeded`] when it does not fit a signed 32-bit
/// displacement: an offset past the encoding is refused, never wrapped into an
/// address that reads some other argument.
pub(super) fn displacement(index: u64, size: u64) -> Result<Imm32, CompileError> {
    index
        .checked_mul(size)
        .and_then(|bytes| i32::try_from(bytes).ok())
        .map(Imm32)
        .ok_or(CompileError::BudgetExceeded(
            "address offset exceeded backend reach",
        ))
}

// =============================================================================
// Memory operands
// =============================================================================

/// The displacement half of a [`Mem`] — and, because x86 spells the
/// displacement's *width* in the ModRM `mod` field, the addressing mode.
///
/// `mod = 00 / 01 / 10` are three modes rather than three spellings of one:
/// they cost a different number of bytes, and `mod = 00` is not "a
/// displacement of zero" (see [`NoDisp`]). So the width is picked by the
/// operand's TYPE — never by the caller reaching for a differently-named
/// function.
pub(super) trait Disp: Copy {
    /// The ModRM `mod` field this displacement implies.
    const MOD: u8;
    /// Append the displacement bytes into an `EncodedInst`.
    fn emit_inst(self, inst: &mut EncodedInst);
}

/// No displacement — the `mod = 00` form, `[base]`.
///
/// A mode of its own, not `Imm8(0)`: it is a byte shorter, and it is not
/// available for every base. `mod = 00` with `rm = 101` (rbp/r13) means
/// RIP-relative, a different address entirely, so those two registers have no
/// bare `[base]` form and must spell it `Imm8(0)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct NoDisp;

impl Disp for NoDisp {
    const MOD: u8 = 0x00;
    #[inline(always)]
    fn emit_inst(self, _inst: &mut EncodedInst) {}
}

impl Disp for Imm8 {
    const MOD: u8 = 0x40;
    #[inline(always)]
    fn emit_inst(self, inst: &mut EncodedInst) {
        inst.push(self.0 as u8);
    }
}

impl Disp for Imm32 {
    const MOD: u8 = 0x80;
    #[inline(always)]
    fn emit_inst(self, inst: &mut EncodedInst) {
        inst.extend(&self.0.to_le_bytes());
    }
}

/// An address spelled `[base + disp]`.
///
/// The base being a `Pointer` is the point: an address is a value, so one
/// encoder serves every base. `rsp` is in no class (the frame's, see
/// `regalloc::resource::Frame`), so a frame slot is not a `Mem`: it is the
/// frame form, [`frame_operand_into`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Mem<S: Stage, D> {
    /// The register the displacement is measured from.
    pub(super) base: S::Read<Pointer>,
    /// The displacement — and, through its type, the mode (see [`Disp`]).
    pub(super) disp: D,
}

impl<D: Copy> Mem<Selected, D> {
    /// Rebuild at stage `T`: the base is the one operand.
    pub(super) fn walk<T: Stage>(&self, f: &mut impl Rebind<T>) -> Mem<T, D> {
        Mem {
            base: f.read(self.base),
            disp: self.disp,
        }
    }
}

/// ModRM `rm` meaning "a SIB byte follows" — also the low three bits of
/// `rsp`/`r12`, which is why exactly those two bases always take one.
const RM_SIB: u8 = 0b100;

/// ModRM `rm` that means RIP-relative when `mod = 00` — also the low three
/// bits of `rbp`/`r13`.
const RM_RIP_AT_MOD0: u8 = 0b101;

/// SIB naming the base register alone: scale 1, index `100` (none).
const SIB_BASE_ONLY: u8 = 0x24;

/// Write the ModRM/SIB tail for `[base + index*4]` into an `EncodedInst`:
/// `mod = 00`, a SIB with scale 4 and no displacement — the element of a plane
/// of `f32`s, addressed in one instruction, or a gather's VSIB. The tail is the
/// architecture's, not the prefix's, so VEX and EVEX share it the way they
/// share [`mem_operand_into`].
fn scaled4_operand_into(
    inst: &mut EncodedInst,
    reg: impl RegField,
    base: impl RegField,
    index: impl RegField,
) {
    assert!(
        low3(base) != RM_RIP_AT_MOD0,
        "[base + index*4] has no mod=00 form: rbp/r13 as a SIB base means no base"
    );
    inst.push((low3(reg) << 3) | RM_SIB);
    inst.push((0b10 << 6) | (low3(index) << 3) | low3(base));
}

/// Write the ModRM/SIB/disp tail of `[base + disp]` into an `EncodedInst`.
fn mem_operand_into<D: Disp>(
    inst: &mut EncodedInst,
    reg: impl RegField,
    base: impl RegField,
    disp: D,
) {
    let rm = low3(base);
    debug_assert!(
        D::MOD != NoDisp::MOD || rm != RM_RIP_AT_MOD0,
        "[rbp]/[r13] has no mod=00 form: that encoding is RIP-relative"
    );
    inst.push(D::MOD | (low3(reg) << 3) | rm);
    if rm == RM_SIB {
        inst.push(SIB_BASE_ONLY);
    }
    disp.emit_inst(inst);
}

/// Write the ModRM/SIB/disp32 tail of `[rsp + slot]` into an `EncodedInst`:
/// the frame form. The stack pointer is the frame's and in no file, so it is
/// not an operand here but the bits the SIB form spells it with: `rm = 100`
/// ([`RM_SIB`], which is also its low three bits) and a SIB whose base field
/// is those bits again ([`SIB_BASE_ONLY`]), under a full `disp32`.
fn frame_operand_into(inst: &mut EncodedInst, reg: impl RegField, slot: FrameSlot) {
    frame_operand_with(inst, reg, Imm32(slot_disp(slot)));
}

/// The ModRM, SIB and displacement of `[rsp + disp]`, as
/// [`frame_operand_into`] spells the base.
fn frame_operand_with<D: Disp>(inst: &mut EncodedInst, reg: impl RegField, disp: D) {
    inst.push(D::MOD | (low3(reg) << 3) | RM_SIB);
    inst.push(SIB_BASE_ONLY);
    disp.emit_inst(inst);
}

/// The ModRM and `disp32` of `[rip + label]`: the displacement is a label
/// field, the last four bytes of the instruction.
fn rip_operand_into(inst: &mut EncodedInst, reg: impl RegField) {
    inst.push((low3(reg) << 3) | RM_RIP_AT_MOD0);
    inst.extend(&[0, 0, 0, 0]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::emit::asm::{AsmProgram, Item, Labels, assemble};

    /// An instruction's bytes, and the label field in them if it has one.
    type Word = (EncodedInst, Option<(usize, Label)>);

    fn word(bytes: &[u8]) -> EncodedInst {
        let mut inst = EncodedInst::new();
        inst.extend(bytes);
        inst
    }

    /// `jmp rel32` with its label field, as the assembler is handed it.
    fn jmp(to: Label) -> Item<Word> {
        Item::Inst((word(&[0xE9, 0, 0, 0, 0]), Some((JMP_DISP, to))))
    }

    fn jb(to: Label) -> Item<Word> {
        Item::Inst((word(&[0x0F, 0x82, 0, 0, 0, 0]), Some((JCC_DISP, to))))
    }

    fn plain(bytes: &[u8]) -> Item<Word> {
        Item::Inst((word(bytes), None))
    }

    fn ret() -> Item<Word> {
        plain(&[0xC3])
    }

    fn assembled(text: Vec<Item<Word>>, labels: Labels) -> Vec<u8> {
        assemble(
            &AsmProgram {
                text,
                data: Vec::new(),
                labels,
            },
            |(inst, field), out| {
                out.bytes(inst.as_bytes());
                if let Some((at, label)) = *field {
                    out.field(at, label, patch_rel32);
                }
            },
        )
        .code
    }

    /// The one thing a label does that a fixup token could not: name a
    /// position that does not exist yet.
    #[test]
    fn a_forward_branch_names_a_position_bound_later() {
        let mut labels = Labels::default();
        let end = labels.mint();
        let code = assembled(vec![jmp(end), ret(), Item::Bind(end)], labels);

        // `jmp rel32` is five bytes; `ret` is one; the label lands at 6. The
        // displacement is measured from the end of the branch, so it is 1.
        assert_eq!(code.len(), 6);
        assert_eq!(code[0], 0xE9);
        assert_eq!(i32::from_le_bytes([code[1], code[2], code[3], code[4]]), 1);
    }

    /// A back edge — the shape a loop is made of, and the reason the
    /// resolution pass is separate from the layout pass.
    #[test]
    fn a_back_edge_resolves_to_a_negative_displacement() {
        let mut labels = Labels::default();
        let top = labels.mint();
        let code = assembled(vec![Item::Bind(top), ret(), jmp(top)], labels);

        // `ret` at 0, `jmp` at 1..6. Target 0, origin 6, so the displacement
        // is -6 — and getting this sign backwards is the classic way a loop
        // becomes an infinite one.
        assert_eq!(code.len(), 6);
        assert_eq!(i32::from_le_bytes([code[2], code[3], code[4], code[5]]), -6);
    }

    /// A label may name a position no instruction occupies — the end of the
    /// program. That is why binding a label is a step of its own rather than
    /// a field on an instruction: there is nothing here to hang it on.
    #[test]
    fn a_label_can_end_the_program() {
        let mut labels = Labels::default();
        let end = labels.mint();
        let code = assembled(vec![jmp(end), Item::Bind(end)], labels);
        assert_eq!(code.len(), 5);
        assert_eq!(i32::from_le_bytes([code[1], code[2], code[3], code[4]]), 0);
    }

    /// And two labels may name the same position, for the same reason.
    #[test]
    fn two_labels_can_share_a_position() {
        let mut labels = Labels::default();
        let (a, b) = (labels.mint(), labels.mint());
        let code = assembled(vec![jb(a), jmp(b), Item::Bind(a), Item::Bind(b)], labels);
        // `jb` is 6 bytes, `jmp` 5, both landing at 11.
        assert_eq!(code.len(), 11);
        assert_eq!(i32::from_le_bytes([code[2], code[3], code[4], code[5]]), 5);
        assert_eq!(i32::from_le_bytes([code[7], code[8], code[9], code[10]]), 0);
    }

    /// Offsets are relative to the program, not the buffer, so a program can
    /// be assembled after bytes that are already there.
    #[test]
    fn a_program_is_position_independent() {
        let program = |prefix: &[u8]| {
            let mut labels = Labels::default();
            let end = labels.mint();
            let mut text = Vec::new();
            if !prefix.is_empty() {
                text.push(plain(prefix));
            }
            text.extend([jmp(end), Item::Bind(end)]);
            assembled(text, labels)
        };
        let offset = program(&[0x90; 7]);
        assert_eq!(&program(&[])[..], &offset[7..]);
    }

    #[test]
    #[should_panic(expected = "never bound")]
    fn an_unbound_label_is_a_bug_and_not_a_jump_to_itself() {
        let mut labels = Labels::default();
        let target = labels.mint();
        let code = assembled(vec![jmp(target)], labels);
        unreachable!("assembled {} bytes around an unbound label", code.len());
    }

    #[test]
    #[should_panic(expected = "bound twice")]
    fn a_label_bound_twice_is_a_bug() {
        let mut labels = Labels::default();
        let twice = labels.mint();
        let code = assembled(vec![Item::Bind(twice), Item::Bind(twice)], labels);
        unreachable!("assembled {} bytes around a label bound twice", code.len());
    }

    /// A register by its number, for a test of the encoding alone.
    #[derive(Copy, Clone)]
    struct Numbered(u8);

    impl RegField for Numbered {
        fn field(self) -> u8 {
            self.0
        }
    }

    impl ReadField for Numbered {}
    impl WriteField for Numbered {}

    /// `op r0, r1, r2` under both prefixes, for each word op, against the
    /// bytes `llvm-mc --show-encoding` gives for `ymm` and for `zmm`.
    #[test]
    fn a_word_op_encodes_as_the_assembler_says() {
        let [r0, r1, r2] = [0, 1, 2].map(Numbered);
        for (op, vex, evex) in [
            (
                Alu::ISub,
                &[0xc5, 0xf5, 0xfa, 0xc2][..],
                &[0x62, 0xf1, 0x75, 0x48, 0xfa, 0xc2][..],
            ),
            (
                Alu::IMul,
                &[0xc4, 0xe2, 0x75, 0x40, 0xc2],
                &[0x62, 0xf2, 0x75, 0x48, 0x40, 0xc2],
            ),
            (
                Alu::IMin,
                &[0xc4, 0xe2, 0x75, 0x39, 0xc2],
                &[0x62, 0xf2, 0x75, 0x48, 0x39, 0xc2],
            ),
            (
                Alu::IMax,
                &[0xc4, 0xe2, 0x75, 0x3d, 0xc2],
                &[0x62, 0xf2, 0x75, 0x48, 0x3d, 0xc2],
            ),
            (
                Alu::UMin,
                &[0xc4, 0xe2, 0x75, 0x3b, 0xc2],
                &[0x62, 0xf2, 0x75, 0x48, 0x3b, 0xc2],
            ),
            (
                Alu::Xor,
                &[0xc5, 0xf4, 0x57, 0xc2],
                &[0x62, 0xf1, 0x74, 0x48, 0x57, 0xc2],
            ),
            (
                Alu::Shuffle,
                &[0xc4, 0xe2, 0x75, 0x00, 0xc2],
                &[0x62, 0xf2, 0x75, 0x48, 0x00, 0xc2],
            ),
            (
                Alu::UnpackLow,
                &[0xc5, 0xf5, 0x62, 0xc2],
                &[0x62, 0xf1, 0x75, 0x48, 0x62, 0xc2],
            ),
            (
                Alu::UnpackHigh,
                &[0xc5, 0xf5, 0x6a, 0xc2],
                &[0x62, 0xf1, 0x75, 0x48, 0x6a, 0xc2],
            ),
            (
                Alu::EvenLanes,
                &[0xc5, 0xf4, 0xc6, 0xc2, 0x88],
                &[0x62, 0xf1, 0x74, 0x48, 0xc6, 0xc2, 0x88],
            ),
            (
                Alu::Affine,
                &[0xc4, 0xe3, 0xf5, 0xce, 0xc2, 0x00],
                &[0x62, 0xf3, 0xf5, 0x48, 0xce, 0xc2, 0x00],
            ),
        ] {
            assert_eq!(Vex::alu(op).rrr(r0, r1, r2).as_bytes(), vex, "{op:?}");
            assert_eq!(Evex::alu(op).rrr(r0, r1, r2).as_bytes(), evex, "{op:?}");
        }

        // `vgf2p8affineqb ymm11, ymm10, ymm9, 0` and its `zmm17, zmm25, zmm9`:
        // the high registers beside `W1`.
        assert_eq!(
            Vex::alu(Alu::Affine)
                .rrr(Numbered(11), Numbered(10), Numbered(9))
                .as_bytes(),
            [0xc4, 0x43, 0xad, 0xce, 0xd9, 0x00]
        );
        assert_eq!(
            Evex::alu(Alu::Affine)
                .rrr(Numbered(17), Numbered(25), Numbered(9))
                .as_bytes(),
            [0x62, 0xc3, 0xb5, 0x40, 0xce, 0xc9, 0x00]
        );

        // `vpmulld ymm11, ymm10, ymm9` and `vpmulld zmm17, zmm25, zmm9`: the
        // registers whose high bits live in the prefix.
        assert_eq!(
            Vex::alu(Alu::IMul)
                .rrr(Numbered(11), Numbered(10), Numbered(9))
                .as_bytes(),
            [0xc4, 0x42, 0x2d, 0x40, 0xd9]
        );
        assert_eq!(
            Evex::alu(Alu::IMul)
                .rrr(Numbered(17), Numbered(25), Numbered(9))
                .as_bytes(),
            [0x62, 0xc2, 0x35, 0x40, 0x40, 0xc9]
        );
    }

    /// `vpopcntd zmm0, zmm2` and `vpopcntd zmm17, zmm25`, whose high register
    /// bits live in the prefix. That the backend emits this opcode is
    /// `crate::codegen::aot`'s to test.
    #[test]
    fn a_bit_count_encodes_as_the_assembler_says() {
        let popcnt = |dst, src| Evex::m0f38_66(0x55).rr(Numbered(dst), Numbered(src));
        assert_eq!(
            popcnt(0, 2).as_bytes(),
            [0x62, 0xf2, 0x7d, 0x48, 0x55, 0xc2]
        );
        assert_eq!(
            popcnt(17, 25).as_bytes(),
            [0x62, 0x82, 0x7d, 0x48, 0x55, 0xc9]
        );
    }

    /// A lookup table's row: `vbroadcasti128 ymm0, [rax + rcx*4]`, and the
    /// same opcode under EVEX, `vbroadcasti32x4 zmm0, [rax + rcx*4]`.
    #[test]
    fn a_table_row_encodes_as_the_assembler_says() {
        let (r0, base, index) = (Numbered(0), Numbered(0), Numbered(1));
        assert_eq!(
            Vex::m0f38_66(0x5A).rm_scaled4(r0, base, index).as_bytes(),
            [0xc4, 0xe2, 0x7d, 0x5a, 0x04, 0x88]
        );
        assert_eq!(
            Evex::m0f38_66(0x5A).rm_scaled4(r0, base, index).as_bytes(),
            [0x62, 0xf2, 0x7d, 0x48, 0x5a, 0x04, 0x88]
        );
    }

    /// `vpsrad r0, r1, 6`, the shift that keeps the sign: `/4`.
    #[test]
    fn an_arithmetic_right_shift_encodes_as_the_assembler_says() {
        let digit = Direction::SignedRight.digit();
        let (r0, r1) = (Numbered(0), Numbered(1));
        assert_eq!(
            Vex::m0f_66(0x72).imm(6).vrr(digit, r0, r1).as_bytes(),
            [0xc5, 0xfd, 0x72, 0xe1, 0x06]
        );
        assert_eq!(
            Evex::m0f_66(0x72).imm(6).vrr(digit, r0, r1).as_bytes(),
            [0x62, 0xf1, 0x7d, 0x48, 0x72, 0xe1, 0x06]
        );
    }

    /// `vfmadd{132,213,231}ps` under VEX and EVEX, on both low and extended
    /// registers, verified against `clang -target x86_64` + `objdump -d`.
    #[test]
    fn fma_forms_encode_as_the_assembler_says() {
        let [r0, r1, r2] = [0, 1, 2].map(Numbered);
        for (form, vex, evex) in [
            (
                FmaForm::R132,
                &[0xc4, 0xe2, 0x75, 0x98, 0xc2][..],
                &[0x62, 0xf2, 0x75, 0x48, 0x98, 0xc2][..],
            ),
            (
                FmaForm::R213,
                &[0xc4, 0xe2, 0x75, 0xa8, 0xc2],
                &[0x62, 0xf2, 0x75, 0x48, 0xa8, 0xc2],
            ),
            (
                FmaForm::R231,
                &[0xc4, 0xe2, 0x75, 0xb8, 0xc2],
                &[0x62, 0xf2, 0x75, 0x48, 0xb8, 0xc2],
            ),
        ] {
            assert_eq!(
                Vex::m0f38_66(form.opcode()).rrr(r0, r1, r2).as_bytes(),
                vex,
                "VEX {form:?}"
            );
            assert_eq!(
                Evex::m0f38_66(form.opcode()).rrr(r0, r1, r2).as_bytes(),
                evex,
                "EVEX {form:?}"
            );
        }

        // Extended registers: `ymm11, ymm10, ymm9` and `zmm17, zmm25, zmm9`.
        for (form, vex, evex) in [
            (
                FmaForm::R132,
                &[0xc4, 0x42, 0x2d, 0x98, 0xd9][..],
                &[0x62, 0xc2, 0x35, 0x40, 0x98, 0xc9][..],
            ),
            (
                FmaForm::R213,
                &[0xc4, 0x42, 0x2d, 0xa8, 0xd9],
                &[0x62, 0xc2, 0x35, 0x40, 0xa8, 0xc9],
            ),
            (
                FmaForm::R231,
                &[0xc4, 0x42, 0x2d, 0xb8, 0xd9],
                &[0x62, 0xc2, 0x35, 0x40, 0xb8, 0xc9],
            ),
        ] {
            assert_eq!(
                Vex::m0f38_66(form.opcode())
                    .rrr(Numbered(11), Numbered(10), Numbered(9))
                    .as_bytes(),
                vex,
                "VEX high {form:?}"
            );
            assert_eq!(
                Evex::m0f38_66(form.opcode())
                    .rrr(Numbered(17), Numbered(25), Numbered(9))
                    .as_bytes(),
                evex,
                "EVEX high {form:?}"
            );
        }
    }

    /// A whole-vector frame move's compressed displacement. The `zmm` cases
    /// in a byte's reach and the first past it were checked against
    /// `clang -target x86_64-unknown-linux-gnu` and `objdump -d -M intel`; the
    /// last two apply the same rule (`disp8 * N`, `N` the vector's bytes).
    #[test]
    fn a_vector_frame_move_compresses_its_displacement_by_its_own_length() {
        let [r0, r1, r17] = [0, 1, 17].map(Numbered);
        let frame = |op: Evex, reg, disp| {
            op.encode(Ext::reg(reg), |inst| op.scheme.vector_at(inst, reg, disp))
        };
        let evex_frame = |opcode, reg, disp| frame(Evex::m0f(opcode), reg, disp);
        // A whole number of 64-byte vectors within a byte's reach is one byte.
        assert_eq!(
            evex_frame(0x10, r0, 0x40).as_bytes(),
            [0x62, 0xf1, 0x7c, 0x48, 0x10, 0x44, 0x24, 0x01]
        );
        assert_eq!(
            evex_frame(0x11, r1, 0x80).as_bytes(),
            [0x62, 0xf1, 0x7c, 0x48, 0x11, 0x4c, 0x24, 0x02]
        );
        assert_eq!(
            evex_frame(0x10, r17, 0x1fc0).as_bytes(),
            [0x62, 0xe1, 0x7c, 0x48, 0x10, 0x4c, 0x24, 0x7f]
        );
        // Past it, and off a vector boundary, the full displacement.
        assert_eq!(
            evex_frame(0x11, r17, 0x2000).as_bytes(),
            [
                0x62, 0xe1, 0x7c, 0x48, 0x11, 0x8c, 0x24, 0x00, 0x20, 0x00, 0x00
            ]
        );
        assert_eq!(
            evex_frame(0x10, r0, 0x20).as_bytes(),
            [
                0x62, 0xf1, 0x7c, 0x48, 0x10, 0x84, 0x24, 0x20, 0x00, 0x00, 0x00
            ]
        );
        // The scale is the instruction's own length: the `xmm` form of the
        // same move counts 16-byte vectors, so the same address is a
        // different byte (`{evex} vmovups xmm0, [rsp + 0x40]`).
        assert_eq!(
            frame(Evex::m0f(0x10).xmm(), r0, 0x40).as_bytes(),
            [0x62, 0xf1, 0x7c, 0x08, 0x10, 0x44, 0x24, 0x04]
        );
    }

    /// `vxorps` (full-width, no AVX-512VL) and `vcvtsi2ss xmm, xmm, r64` under
    /// VEX and EVEX, for low and extended registers and both `dst == merge` and
    /// `dst != merge`, verified against `clang -target x86_64` + `objdump -d`.
    #[test]
    fn index_scalar_and_zero_encode_as_the_assembler_says() {
        let [r0, r1, rcx] = [0, 1, 1].map(Numbered);
        let vcvtsi2ss_vex = |dst, merge, src| Vex::m0f_f3(0x2A).w1().xmm().rrr(dst, merge, src);
        let vcvtsi2ss_evex = |dst, merge, src| Evex::m0f_f3(0x2A).w1().xmm().rrr(dst, merge, src);

        // Low registers: VEX.
        assert_eq!(
            Vex::alu(Alu::Xor).idiom(r0).as_bytes(),
            [0xc5, 0xfc, 0x57, 0xc0]
        );
        assert_eq!(
            vcvtsi2ss_vex(r0, r0, rcx).as_bytes(),
            [0xc4, 0xe1, 0xfa, 0x2a, 0xc1]
        );
        assert_eq!(
            vcvtsi2ss_vex(r0, r1, rcx).as_bytes(),
            [0xc4, 0xe1, 0xf2, 0x2a, 0xc1]
        );

        // Extended registers: VEX (`ymm11`, `ymm10`, `r9`).
        assert_eq!(
            Vex::alu(Alu::Xor).idiom(Numbered(11)).as_bytes(),
            [0xc4, 0x41, 0x24, 0x57, 0xdb]
        );
        assert_eq!(
            vcvtsi2ss_vex(Numbered(11), Numbered(10), Numbered(9)).as_bytes(),
            [0xc4, 0x41, 0xaa, 0x2a, 0xd9]
        );

        // Low registers: EVEX (512-bit `vxorps zmm0, zmm0, zmm0` has L'L = 0b10
        // so it requires only AVX-512DQ, never AVX-512VL).
        let evex_zero_0 = Evex::alu(Alu::Xor).idiom(r0);
        assert_eq!(evex_zero_0.as_bytes(), [0x62, 0xf1, 0x7c, 0x48, 0x57, 0xc0]);
        assert_eq!((evex_zero_0.as_bytes()[3] >> 5) & 0b11, 0b10);
        assert_eq!(
            vcvtsi2ss_evex(r0, r0, rcx).as_bytes(),
            [0x62, 0xf1, 0xfe, 0x08, 0x2a, 0xc1]
        );
        assert_eq!(
            vcvtsi2ss_evex(r0, r1, rcx).as_bytes(),
            [0x62, 0xf1, 0xf6, 0x08, 0x2a, 0xc1]
        );

        // Extended registers: EVEX (`zmm17`, `zmm25`, `r9`).
        let evex_zero_17 = Evex::alu(Alu::Xor).idiom(Numbered(17));
        assert_eq!(
            evex_zero_17.as_bytes(),
            [0x62, 0xa1, 0x74, 0x40, 0x57, 0xc9]
        );
        assert_eq!((evex_zero_17.as_bytes()[3] >> 5) & 0b11, 0b10);
        assert_eq!(
            vcvtsi2ss_evex(Numbered(17), Numbered(25), Numbered(9)).as_bytes(),
            [0x62, 0xc1, 0xb6, 0x00, 0x2a, 0xc9]
        );
    }
}
