//! x86-64 AVX-512 (EVEX) JIT encoder — 512-bit, 16-lane `zmm` kernels.
//!
//! The widest of the x86-64 tiers (`crate::codegen::isa`), above the AVX2 VEX
//! encoders (`avx2.rs`, 256-bit). It targets the full `zmm0..zmm31` register
//! file via EVEX, so it can also use the extended registers (`zmm16..31`)
//! that VEX cannot reach; the general-register half of every kernel and the
//! vector instructions both tiers have are `x86_64.rs`'s, shared with AVX2.
//! What is this file's is the EVEX prefix, the instructions only AVX-512 has
//! ([`Extra`]), and how it selects.
//!
//! Scope: arithmetic, FMA, sqrt/recip/rsqrt, min/max, bitwise, comparisons,
//! `If`, constant broadcast, the integer bit-manipulation atoms
//! (`BitAnd`/`BitOr`/`BitXor`/`TruncToInt`/`IntToFloat`), the word arithmetic
//! (`IAdd`/`ISub`/`IMul`/`IMin`/`IMax`/`UMin`), and shifts by an immediate — so the
//! exp/log lowering reaches this backend intact.
//! A comparison is `vcmpps` into a mask register. [`Avx512`] keeps it in `k`
//! ([`Lane`]) and widens it (`vpmovm2d`) only where an instruction has no mask
//! form. Note `vpmovm2d` is AVX-512**DQ**, not F: an
//! F-only part would fault on any kernel containing a comparison.
//!
//! Transcendentals are expanded by `legalize` before any backend sees them;
//! ops with no rule here are refused up front rather than mis-emitted.
//!
//! Spills use a real stack frame (a `zmm` is 64 bytes — far past the 128-byte
//! red zone).

use super::build::{Builder, Spiller};
use super::regalloc::resource::FrameSlot;
use super::x86_64;
use super::x86_64::{
    Alu, Direction, Evex, EvexPrefix, Lanewise, Mem, NoDisp, Pred, ReadField, RegField, Sign, Vex,
    WriteField, X86, emit,
};
use super::{
    Bound, ClassId, Edges, EncodedInst, Flags, Integer, LaneOp, Operand, Opmask, Pointer, Rebind,
    Selected, Stage, Store, Test, Value, ValueName, Vector,
};
use crate::codegen::error::CompileError;
use crate::codegen::program::IfArm;
use crate::codegen::program::MaskOp;

/// `vpternlogd`'s truth table for `B | ~C` (`src1 | !src2`), independent of `dst`.
const TERNLOG_OR_NOT: u8 = 0xDD;

/// The three `vpternlogd` bitwise-select truth tables (`imm8`): all compute
/// `(mask & if_true) | (!mask & if_false)` across all 512 bits, differing only
/// in which operand is tied to the destination `A` (`ModRM.reg`).
///
/// With `A = 0xF0`, `B = 0xCC` (`EVEX.vvvv`), `C = 0xAA` (`ModRM.rm`):
/// - [`BlendForm::Mask`] (`0xCA`): `A = mask, B = if_true, C = if_false`
/// - [`BlendForm::True`] (`0xE2`): `A = if_true, B = mask, C = if_false`
/// - [`BlendForm::False`] (`0xB8`): `A = if_false, B = mask, C = if_true`
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum BlendForm {
    /// `(A & B) | (!A & C)` — `dst` is `mask`, `src2` is `if_true`, `src3` is `if_false`.
    Mask = 0xCA,
    /// `(B & A) | (!B & C)` — `dst` is `if_true`, `src2` is `mask`, `src3` is `if_false`.
    True = 0xE2,
    /// `(B & C) | (!B & A)` — `dst` is `if_false`, `src2` is `mask`, `src3` is `if_true`.
    False = 0xB8,
}

type Inst<S> = x86_64::Inst<S, Avx512>;
type Op<S> = x86_64::Op<S, Avx512>;

/// The instructions only AVX-512 has: EVEX forms with no VEX twin, and the
/// VEX-encoded mask-register forms. A destination that is also a source says
/// so with a `Tie`.
pub(super) enum Extra<S: Stage> {
    /// `vpternlogd dst, src2, src3, imm8`: bitwise select
    /// `(mask & if_true) | (!mask & if_false)`. `dst` is tied; which operand
    /// it holds is [`BlendForm`]'s.
    Blend {
        form: BlendForm,
        dst: S::Tie<Vector>,
        src2: S::Read<Vector>,
        src3: S::Read<Vector>,
    },
    /// `vpinsrq dst, dst, src, 1`: eight bytes into the high half of the low
    /// 128 bits.
    InsertHigh {
        dst: S::Tie<Vector>,
        src: S::Read<Integer>,
    },
    /// `vcmpps dst, a, b, pred`: a bit where it holds, clear where it does not.
    CmpK {
        pred: Pred,
        dst: S::Write<Opmask>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `vpmovm2d dst, k`: an all-ones lane where the bit is set, all-zero
    /// where it is not. AVX-512**DQ**, not F: an F-only part would fault.
    Movm2d {
        dst: S::Write<Vector>,
        k: S::Read<Opmask>,
    },
    /// `vpopcntd dst, src`: how many bits of each lane are set. VPOPCNTDQ,
    /// which no tier guarantees ([`feature_ops`](super::feature_ops)).
    Popcount {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `vptestmd dst, a, b`: a bit where the lanes' AND is nonzero.
    Ptestm {
        dst: S::Write<Opmask>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `kortestw k, k`: ZF iff no bit is set, CF iff all sixteen are.
    KorTest {
        flags: S::Write<Flags>,
        k: S::Read<Opmask>,
    },
    /// `kmovw dst, src`: the low sixteen bits of a general register.
    KFromGpr {
        dst: S::Write<Opmask>,
        src: S::Read<Integer>,
    },
    /// `vgatherdps dst{mask}, [base + index*4]`: one `f32` per lane whose
    /// `mask` bit is set. The instruction clears the bits as it completes
    /// lanes, and `#UD`s if `dst` and `index` are one register.
    Gather {
        dst: S::Early<Vector>,
        base: S::Read<Pointer>,
        index: S::Read<Vector>,
        mask: S::Tie<Opmask>,
    },
    /// `vmovups [dst]{mask}, src`: the lanes whose bit is set, the rest of
    /// memory left untouched.
    StoreMasked {
        dst: Mem<S, NoDisp>,
        src: S::Read<Vector>,
        mask: S::Read<Opmask>,
    },
    /// `vblendmps dst{k}, if_false, if_true`: `if_true` where the bit is set,
    /// `if_false` where it is not.
    BlendK {
        dst: S::Write<Vector>,
        k: S::Read<Opmask>,
        if_true: S::Read<Vector>,
        if_false: S::Read<Vector>,
    },
    /// `kandw`/`kandnw`/`korw`/`kxorw dst, a, b`
    KLogic {
        op: KOp,
        dst: S::Write<Opmask>,
        a: S::Read<Opmask>,
        b: S::Read<Opmask>,
    },
    /// `knotw dst, src`: bitwise invert of a 16-bit opmask.
    KNot {
        dst: S::Write<Opmask>,
        src: S::Read<Opmask>,
    },
    /// `vpternlogd dst, a, b, 0xDD`: `a | !b` per bit, independent of `dst`.
    OrNot {
        dst: S::Write<Vector>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `kxnorw dst, k0, k0`: all sixteen bits set. `k0` is never written, so
    /// the instruction waits on nothing, where `kxnorw k, k, k` would wait on
    /// the last gather still clearing `k`. `k0` is part of the idiom's
    /// encoding, not a value: plan H8 asks for a source nothing writes.
    KOnes { dst: S::Write<Opmask> },
    /// `kmovw dst, src`
    KMov {
        dst: S::Write<Opmask>,
        src: S::Read<Opmask>,
    },
    /// `kmovw [rsp + slot], src`: the allocator's spill.
    SpillMask { src: S::Read<Opmask>, slot: S::Slot },
    /// `kmovw dst, [rsp + slot]`: the allocator's reload.
    ReloadMask {
        dst: S::Write<Opmask>,
        slot: S::Slot,
    },
}

/// The bitwise operations on mask registers that [`Extra::KLogic`] spells.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum KOp {
    And = 0x41,
    /// `kandnw dst, a, b`: `(~a) & b`.
    AndNot = 0x42,
    Or = 0x45,
    Xor = 0x47,
}

impl From<MaskOp> for KOp {
    /// The mask-register form of a bitwise op on masks
    /// ([`BinaryOp::on_masks`](crate::codegen::program::BinaryOp::on_masks)).
    fn from(op: MaskOp) -> Self {
        match op {
            MaskOp::And => Self::And,
            MaskOp::Or => Self::Or,
            MaskOp::Xor => Self::Xor,
        }
    }
}

/// `kxnorw`'s opcode.
const KXNOR: u8 = 0x46;

/// The two `k0` fields of `kxnorw dst, k0, k0`: all-ones however `k0` was
/// left, because nothing writes it. A field the encoding fixes, not a
/// register: `k0` is in no file, and reaches the word as the zero this is.
#[derive(Copy, Clone)]
struct K0;

impl RegField for K0 {
    fn field(self) -> u8 {
        0
    }
}

impl ReadField for K0 {}

/// `vpternlogd`'s truth table for all-ones.
const TERNLOG_ONES: u8 = 0xFF;

/// The bytes `0..8` and `8..16`, little end first: what two `movabs` carry
/// in for `vpmovzxbd` to widen into the iota.
const IOTA_BYTES: [u64; 2] = [0x0706_0504_0302_0100, 0x0F0E_0D0C_0B0A_0908];

// =============================================================================
// Selection
// =============================================================================

/// The AVX-512 machine, as the selection pipeline sees it.
pub(in crate::codegen::emit) enum Avx512 {}

/// One IR lane value on this machine. A comparison, and the
/// `kandw`/`korw`/`kxorw` of two of them, is a bit per lane in the opmask file;
/// everything else is in the vector file. `ScheduledOp::is_mask` asks the same
/// question before selection, through the same `BinaryOp::on_masks`, and a test
/// holds the two equal. Where an instruction reads the other file's lane it is
/// first widened (`vpmovm2d`), or, when it has a form for the lane where it is
/// (`vblendmps`, `kortestw`), it reads it there.
#[derive(Copy, Clone)]
pub(super) enum Lane {
    Vector(Value<Vector>),
    Opmask(Value<Opmask>),
}

impl Lane {
    /// This lane as a mask, if it is held in the opmask file.
    fn opmask(self) -> Option<Value<Opmask>> {
        match self {
            Lane::Vector(_) => None,
            Lane::Opmask(k) => Some(k),
        }
    }

    /// For an instruction with no `k` form: this lane in the vector file, all
    /// ones where its bit is set.
    fn vector(self, b: &mut Builder<Avx512>) -> Value<Vector> {
        match self {
            Lane::Vector(vector) => vector,
            Lane::Opmask(k) => emit(b, |dst| Inst::Extra(Extra::Movm2d { dst, k })),
        }
    }
}

impl X86 for Avx512 {
    type Prefix = EvexPrefix;
    type Extra<S: Stage> = Extra<S>;
    fn extra_token(inst: &Extra<Selected>) -> u64 {
        match inst {
            Extra::Blend { form, .. } => 0x501_0000_0000 | *form as u64,
            Extra::InsertHigh { .. } => 0x502_0000_0000,
            Extra::CmpK { pred, .. } => 0x503_0000_0000 | *pred as u64,
            Extra::Movm2d { .. } => 0x504_0000_0000,
            Extra::Popcount { .. } => 0x505_0000_0000,
            Extra::Ptestm { .. } => 0x506_0000_0000,
            Extra::KorTest { .. } => 0x507_0000_0000,
            Extra::KFromGpr { .. } => 0x508_0000_0000,
            Extra::Gather { .. } => 0x509_0000_0000,
            Extra::StoreMasked { .. } => 0x50a_0000_0000,
            Extra::BlendK { .. } => 0x50b_0000_0000,
            Extra::KLogic { op, .. } => 0x50c_0000_0000 | *op as u64,
            Extra::KOnes { .. } => 0x50d_0000_0000,
            Extra::KMov { .. } => 0x50e_0000_0000,
            Extra::SpillMask { .. } => 0x50f_0000_0000,
            Extra::ReloadMask { .. } => 0x510_0000_0000,
            Extra::KNot { .. } => 0x511_0000_0000,
            Extra::OrNot { .. } => 0x512_0000_0000,
        }
    }
    type Held = Lane;

    // All thirty-two `zmm`. `k0` is not an opmask member: an EVEX `aaa` of 0
    // means "no mask".
    const VECTORS: &'static [u8] = &[
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31,
    ];
    const OPMASKS: &'static [u8] = &[1, 2, 3, 4, 5, 6, 7];
    const VECTOR_BYTES: u64 = 64;

    /// `vpternlogd dst, dst, dst, 0xFF`
    fn ones(dst: impl WriteField) -> EncodedInst {
        Evex::m0f3a_66(0x25).imm(TERNLOG_ONES).idiom(dst)
    }

    /// All-ones shifted by the amount that leaves the sign bit, or all that is
    /// below it: two instructions and no read of the pool, where a loop would
    /// read it every trip.
    fn sign_mask(b: &mut Builder<Self>, sign: Sign) -> Result<Value<Vector>, CompileError> {
        let (direction, amount) = match sign {
            Sign::Negate => (Direction::Left, 31),
            Sign::Magnitude => (Direction::Right, 1),
        };
        let ones = emit(b, |dst| Inst::Ones { dst });
        Ok(emit(b, |dst| Inst::Shift {
            direction,
            dst,
            src: ones,
            amount,
        }))
    }

    fn rematerializable_extra(extra: &Extra<Selected>) -> bool {
        matches!(extra, Extra::KOnes { .. })
    }

    fn retie_extra(
        extra: &Extra<Selected>,
        _operands: &[Operand],
        new_tied_read: usize,
    ) -> Option<Extra<Selected>> {
        let Extra::Blend {
            form,
            dst,
            src2,
            src3,
        } = extra
        else {
            return None;
        };
        // Walk order of `Extra::Blend` is:
        //   [0] dst.read() (Read), [1] dst.write() (Tied { read: 0 }),
        //   [2] src2 (Read), [3] src3 (Read).
        // Decompose into canonical `(mask, if_true, if_false)`.
        let d = dst.read();
        let (mask, if_true, if_false, new_form) = match (form, new_tied_read) {
            (BlendForm::Mask, 2) => (d, *src2, *src3, BlendForm::True),
            (BlendForm::Mask, 3) => (d, *src2, *src3, BlendForm::False),
            (BlendForm::True, 2) => (*src2, d, *src3, BlendForm::Mask),
            (BlendForm::True, 3) => (*src2, d, *src3, BlendForm::False),
            (BlendForm::False, 2) => (*src2, *src3, d, BlendForm::Mask),
            (BlendForm::False, 3) => (*src2, *src3, d, BlendForm::True),
            _ => return None,
        };
        let (new_read, new_src2, new_src3) = match new_form {
            BlendForm::Mask => (mask, if_true, if_false),
            BlendForm::True => (if_true, mask, if_false),
            BlendForm::False => (if_false, mask, if_true),
        };
        Some(Extra::Blend {
            form: new_form,
            dst: dst.retie(new_read),
            src2: new_src2,
            src3: new_src3,
        })
    }

    fn walk_extra<To: Stage>(extra: &Extra<Selected>, f: &mut impl Rebind<To>) -> Extra<To> {
        match extra {
            Extra::Blend {
                form,
                dst,
                src2,
                src3,
            } => Extra::Blend {
                form: *form,
                dst: f.tie(dst),
                src2: f.read(*src2),
                src3: f.read(*src3),
            },
            Extra::InsertHigh { dst, src } => Extra::InsertHigh {
                dst: f.tie(dst),
                src: f.read(*src),
            },
            Extra::CmpK { pred, dst, a, b } => Extra::CmpK {
                pred: *pred,
                dst: f.write(dst),
                a: f.read(*a),
                b: f.read(*b),
            },
            Extra::Movm2d { dst, k } => Extra::Movm2d {
                dst: f.write(dst),
                k: f.read(*k),
            },
            Extra::Popcount { dst, src } => Extra::Popcount {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Extra::Ptestm { dst, a, b } => Extra::Ptestm {
                dst: f.write(dst),
                a: f.read(*a),
                b: f.read(*b),
            },
            Extra::KorTest { flags, k } => Extra::KorTest {
                flags: f.write(flags),
                k: f.read(*k),
            },
            Extra::KFromGpr { dst, src } => Extra::KFromGpr {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Extra::Gather {
                dst,
                base,
                index,
                mask,
            } => Extra::Gather {
                dst: f.early(dst),
                base: f.read(*base),
                index: f.read(*index),
                mask: f.tie(mask),
            },
            Extra::StoreMasked { dst, src, mask } => Extra::StoreMasked {
                dst: dst.walk(f),
                src: f.read(*src),
                mask: f.read(*mask),
            },
            Extra::BlendK {
                dst,
                k,
                if_true,
                if_false,
            } => Extra::BlendK {
                dst: f.write(dst),
                k: f.read(*k),
                if_true: f.read(*if_true),
                if_false: f.read(*if_false),
            },
            Extra::KLogic { op, dst, a, b } => Extra::KLogic {
                op: *op,
                dst: f.write(dst),
                a: f.read(*a),
                b: f.read(*b),
            },
            Extra::KNot { dst, src } => Extra::KNot {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Extra::OrNot { dst, a, b } => Extra::OrNot {
                dst: f.write(dst),
                a: f.read(*a),
                b: f.read(*b),
            },
            Extra::KOnes { dst } => Extra::KOnes { dst: f.write(dst) },
            Extra::KMov { dst, src } => Extra::KMov {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Extra::SpillMask { src, slot } => Extra::SpillMask {
                src: f.read(*src),
                slot: f.slot(*slot),
            },
            Extra::ReloadMask { dst, slot } => Extra::ReloadMask {
                dst: f.write(dst),
                slot: f.slot(*slot),
            },
        }
    }

    fn encode_extra(extra: &Extra<Bound<'_, Self>>) -> EncodedInst {
        match extra {
            Extra::Blend {
                form,
                dst,
                src2,
                src3,
            } => Evex::m0f3a_66(0x25).imm(*form as u8).rrr(dst, src2, src3),
            Extra::InsertHigh { dst, src } => {
                Evex::m0f3a_66(0x22).w1().xmm().imm(1).rrr(dst, dst, src)
            }
            Extra::CmpK { pred, dst, a, b } => Evex::m0f(0xC2).imm(*pred as u8).rrr(dst, a, b),
            Extra::Movm2d { dst, k } => Evex::m0f38_f3(0x38).rr(dst, k),
            Extra::Popcount { dst, src } => Evex::m0f38_66(0x55).rr(dst, src),
            Extra::Ptestm { dst, a, b } => Evex::m0f38_66(0x27).rrr(dst, a, b),
            // Both operands the one mask register.
            Extra::KorTest { k, .. } => Vex::m0f(0x98).xmm().rr(k, k),
            Extra::KFromGpr { dst, src } => Vex::m0f(0x92).xmm().rr(dst, src),
            Extra::Gather {
                dst,
                base,
                index,
                mask,
            } => {
                debug_assert!(
                    dst.number() != index.number(),
                    "vgatherdps: dst and index must differ"
                );
                // `base` is never `rbp`/`r13` (`GENERAL` excludes them), so
                // the SIB's no-base encoding is unreachable.
                Evex::m0f38_66(0x92)
                    .masked(mask)
                    .vsib_scaled4(dst, base, index)
            }
            Extra::StoreMasked { dst, src, mask: k } => {
                Evex::m0f(0x11).masked(k).rm(src, &dst.base, dst.disp)
            }
            // `vvvv` is the lanes the mask leaves, and `rm` the ones it takes.
            Extra::BlendK {
                dst,
                k,
                if_true,
                if_false,
            } => Evex::m0f38_66(0x65).masked(k).rrr(dst, if_false, if_true),
            Extra::KLogic { op, dst, a, b } => Vex::m0f(*op as u8).rrr(dst, a, b),
            Extra::KNot { dst, src } => Vex::m0f(0x44).xmm().rr(dst, src),
            Extra::OrNot { dst, a, b } => Evex::m0f3a_66(0x25).imm(TERNLOG_OR_NOT).rrr(dst, a, b),
            Extra::KOnes { dst } => Vex::m0f(KXNOR).rrr(dst, K0, K0),
            Extra::KMov { dst, src } => Vex::m0f(0x90).xmm().rr(dst, src),
            Extra::SpillMask { src, slot } => Vex::m0f(0x91).xmm().frame(src, *slot),
            Extra::ReloadMask { dst, slot } => Vex::m0f(0x90).xmm().frame(dst, *slot),
        }
    }

    fn lane(b: &mut Builder<Self>, op: LaneOp<Lane>) -> Result<Lane, CompileError> {
        Ok(match op {
            LaneOp::Const(value) => Lane::Vector(x86_64::constant(b, value.bits())?),
            // The bytes `0..16` in through two general registers, widened to
            // dwords, converted.
            LaneOp::Lanes => {
                let [low, high] = IOTA_BYTES;
                let low = x86_64::define(b, |dst| x86_64::Gp::Movabs { dst, imm: low });
                let packed = emit(b, |dst| Inst::Movq { dst, src: low });
                let high = x86_64::define(b, |dst| x86_64::Gp::Movabs { dst, imm: high });
                let joined = b.tie(packed);
                let halves = joined.write();
                b.push(Op::Vector(Inst::Extra(Extra::InsertHigh {
                    dst: joined,
                    src: high,
                })));
                Lane::Vector(x86_64::iota(b, halves))
            }
            LaneOp::Unary(op, src) => {
                let src = src.vector(b);
                Lane::Vector(x86_64::unary(b, op, src)?)
            }
            LaneOp::Binary(op, a, c) => match op.on_masks(a.opmask(), c.opmask()) {
                Some((op, x, y)) => Lane::Opmask(emit(b, |dst| {
                    Inst::Extra(Extra::KLogic {
                        op: op.into(),
                        dst,
                        a: x,
                        b: y,
                    })
                })),
                None => {
                    let (a, c) = (a.vector(b), c.vector(b));
                    Lane::Vector(x86_64::arithmetic(b, op, a, c)?)
                }
            },
            LaneOp::Compare(op, a, c) => {
                let pair = [a.vector(b), c.vector(b)];
                let (pred, [a, c]) = x86_64::comparison(b, op, pair)?;
                Lane::Opmask(emit(b, |dst| {
                    Inst::Extra(Extra::CmpK { pred, dst, a, b: c })
                }))
            }
            LaneOp::MulAdd(x, y, addend) => {
                let (x, y, addend) = (x.vector(b), y.vector(b), addend.vector(b));
                Lane::Vector(x86_64::mul_add(b, x, y, addend))
            }
            LaneOp::NegMulAdd(x, y, addend) => {
                let (x, y, addend) = (x.vector(b), y.vector(b), addend.vector(b));
                Lane::Vector(x86_64::neg_mul_add(b, [x, y], addend))
            }
            // `a & !c`: `kandnw dst, kc, ka` on opmasks (`(~kc) & ka`), else `vandnps dst, c, a`.
            LaneOp::BitAndNot(a, c) => match (a.opmask(), c.opmask()) {
                (Some(ka), Some(kc)) => Lane::Opmask(emit(b, |dst| {
                    Inst::Extra(Extra::KLogic {
                        op: KOp::AndNot,
                        dst,
                        a: kc,
                        b: ka,
                    })
                })),
                _ => {
                    let (a, c) = (a.vector(b), c.vector(b));
                    Lane::Vector(x86_64::alu(b, Alu::AndNot, c, a))
                }
            },
            // `a | !c`: AVX-512 has no `kornw`, so `knotw` + `korw` on opmasks;
            // one non-destructive `vpternlogd dst, a, c, 0xDD` on vectors.
            LaneOp::BitOrNot(a, c) => match (a.opmask(), c.opmask()) {
                (Some(ka), Some(kc)) => {
                    let not_c = emit(b, |dst| Inst::Extra(Extra::KNot { dst, src: kc }));
                    Lane::Opmask(emit(b, |dst| {
                        Inst::Extra(Extra::KLogic {
                            op: KOp::Or,
                            dst,
                            a: ka,
                            b: not_c,
                        })
                    }))
                }
                _ => {
                    let (a, c) = (a.vector(b), c.vector(b));
                    Lane::Vector(emit(b, |dst| Inst::Extra(Extra::OrNot { dst, a, b: c })))
                }
            },
            // `cond ? if_true : if_false`: `vblendmps` under a mask register,
            // else `vpternlogd` bit by bit.
            LaneOp::Blend {
                cond,
                if_true,
                if_false,
            } => {
                let (if_true, if_false) = (if_true.vector(b), if_false.vector(b));
                Lane::Vector(match cond {
                    Lane::Opmask(k) => emit(b, |dst| {
                        Inst::Extra(Extra::BlendK {
                            dst,
                            k,
                            if_true,
                            if_false,
                        })
                    }),
                    Lane::Vector(mask) => {
                        let dst = b.tie(mask);
                        let blended = dst.write();
                        b.push(Op::Vector(Inst::Extra(Extra::Blend {
                            form: BlendForm::Mask,
                            dst,
                            src2: if_true,
                            src3: if_false,
                        })));
                        blended
                    }
                })
            }
            LaneOp::Shift(op, src, amount) => {
                let src = src.vector(b);
                Lane::Vector(x86_64::shift(b, op, src, amount))
            }
            LaneOp::Uniform { base, element } => Lane::Vector(x86_64::uniform(b, base, element)?),
            // `vgatherdps` under an all-ones mask: the indices are floats, so
            // they are truncated first, and the instruction clears the mask
            // as it completes lanes.
            LaneOp::Gather { base, index } => {
                let index = index.vector(b);
                let indices = emit(b, |dst| Inst::Unary {
                    op: Lanewise::ToInt,
                    dst,
                    src: index,
                });
                let ones = emit(b, |dst| Inst::Extra(Extra::KOnes { dst }));
                let (dst, mask) = (b.early(), b.tie(ones));
                let gathered = dst.value();
                b.push(Op::Vector(Inst::Extra(Extra::Gather {
                    dst,
                    base,
                    index: indices,
                    mask,
                })));
                Lane::Vector(gathered)
            }
            LaneOp::Broadcast { base, index } => {
                let index = index.vector(b);
                Lane::Vector(x86_64::broadcast(b, base, index))
            }
            LaneOp::LoadContiguous { base, index } => {
                let index = index.vector(b);
                Lane::Vector(x86_64::load_contiguous(b, base, index))
            }
            LaneOp::TableRow { base, index } => {
                let index = index.vector(b);
                Lane::Vector(x86_64::table_row(b, base, index))
            }
            // `vpshufb zmm` is AVX-512BW, which the tier requires.
            LaneOp::Shuffle { table, x } => {
                let (table, x) = (table.vector(b), x.vector(b));
                Lane::Vector(x86_64::shuffle(b, table, x))
            }
            LaneOp::Popcount(x) => {
                let src = x.vector(b);
                Lane::Vector(emit(b, |dst| Inst::Extra(Extra::Popcount { dst, src })))
            }
            LaneOp::SaturatingAdd(..) => crate::codegen::selection::not_native("a saturating add"),
            LaneOp::Dot(..) => crate::codegen::selection::not_native("a byte dot product"),
            LaneOp::UnaryTranscendental(..) | LaneOp::BinaryTranscendental(..) => {
                crate::codegen::selection::not_native("a native transcendental")
            }
            LaneOp::Gather2D { .. } => crate::codegen::selection::not_native("a 2D gather"),
            LaneOp::MatrixRows { pair, m0, m1 } => {
                let columns = [m0.vector(b), m1.vector(b)];
                Lane::Vector(x86_64::matrix_rows(b, pair, columns)?)
            }
            LaneOp::MatrixProduct { rows, x } => {
                let (rows, x) = (rows.vector(b), x.vector(b));
                Lane::Vector(x86_64::alu(b, Alu::Affine, x, rows))
            }
            LaneOp::LanewiseMatrixProduct { low, high, x } => {
                let (rows, x) = ([low.vector(b), high.vector(b)], x.vector(b));
                Lane::Vector(x86_64::lanewise_matrix_product(b, rows, x))
            }
            LaneOp::NibbleColumns(crate::codegen::program::NibbleJoin::Xor, _)
            | LaneOp::NibbleProduct {
                join: crate::codegen::program::NibbleJoin::Xor,
                ..
            } => crate::codegen::selection::not_native("XOR nibble tables"),
            LaneOp::NibbleColumns(crate::codegen::program::NibbleJoin::Or, word) => {
                let word = word.vector(b);
                Lane::Vector(x86_64::union_table(b, word)?)
            }
            LaneOp::NibbleProduct {
                join: crate::codegen::program::NibbleJoin::Or,
                low,
                high,
                x,
            } => {
                let (tables, x) = ([low.vector(b), high.vector(b)], x.vector(b));
                Lane::Vector(x86_64::union_product(b, tables, x)?)
            }
        })
    }

    fn lane_name(lane: Lane) -> ValueName {
        match lane {
            Lane::Vector(vector) => vector.name(),
            Lane::Opmask(k) => k.name(),
        }
    }

    fn as_vector(b: &mut Builder<Self>, lane: Lane) -> Value<Vector> {
        lane.vector(b)
    }

    fn param_lane(param: ValueName) -> Lane {
        Lane::Vector(param.typed())
    }

    /// A full batch is one `vmovups`; a remainder is the same store under a
    /// writemask of its lanes.
    fn store(b: &mut Builder<Self>, store: Store<Self::Held>) {
        let Store { base, value, lanes } = store;
        let value = value.vector(b);
        let dst = Mem { base, disp: NoDisp };
        if u64::from(lanes) == Self::VECTOR_BYTES / 4 {
            b.push(Op::Vector(Inst::StoreBatch { dst, src: value }));
            return;
        }
        let bits = x86_64::define(b, |dst| x86_64::Gp::MovImm32 {
            dst,
            imm: (1u32 << lanes) - 1,
        });
        let mask = emit(b, |dst| Inst::Extra(Extra::KFromGpr { dst, src: bits }));
        b.push(Op::Vector(Inst::Extra(Extra::StoreMasked {
            dst,
            src: value,
            mask,
        })));
    }

    /// `kortestw` of the mask (`vptestmd` first when it is a vector), then
    /// `je` (ZF: no lane is set) or `jb` (CF: all sixteen are).
    fn branch(b: &mut Builder<Self>, test: Test<Self>, edges: Edges) {
        let k = match test.cond {
            Lane::Opmask(k) => k,
            Lane::Vector(mask) => emit(b, |dst| {
                Inst::Extra(Extra::Ptestm {
                    dst,
                    a: mask,
                    b: mask,
                })
            }),
        };
        let flags = b.def();
        let tested = flags.value();
        b.push(Op::Vector(Inst::Extra(Extra::KorTest { flags, k })));
        let cond = match test.dead {
            IfArm::True => x86_64::Cond::E,
            IfArm::False => x86_64::Cond::B,
        };
        x86_64::branch(b, cond, tested, edges);
    }

    fn copy_other(b: &mut Spiller<'_, Self>, src: ValueName) -> ValueName {
        match src.class {
            ClassId::Opmask => b.define::<Opmask>(|dst| {
                Op::Vector(Inst::Extra(Extra::KMov {
                    dst,
                    src: src.typed(),
                }))
            }),
            class => unreachable!("{class:?} is not copied"),
        }
    }

    fn spill_other(b: &mut Spiller<'_, Self>, src: ValueName, slot: FrameSlot) {
        match src.class {
            ClassId::Opmask => b.push(Op::Vector(Inst::Extra(Extra::SpillMask {
                src: src.typed(),
                slot: slot.name(),
            }))),
            class => unreachable!("{class:?} is not spilled"),
        }
    }

    fn reload_other(b: &mut Spiller<'_, Self>, class: ClassId, slot: FrameSlot) -> ValueName {
        match class {
            ClassId::Opmask => b.define::<Opmask>(|dst| {
                Op::Vector(Inst::Extra(Extra::ReloadMask {
                    dst,
                    slot: slot.name(),
                }))
            }),
            class => unreachable!("{class:?} is not reloaded"),
        }
    }
}

/// Fixed-shape platform cost vector for baseline AVX-512 (F+DQ+BW).
///
/// Reflects 512-bit `vdivps`/`vsqrtps` including reciprocal arithmetic
/// and `vgatherdps` latencies, native `vpshufb` lookup and `BitMatOr`, and
/// software-emulated `Popcount`, `UAddSat`, and `BitMatXor` (optional CPU
/// features such as GFNI and VPOPCNTDQ override individual entries in
/// `emit::apply_feature_cost`).
pub(super) const COST_VECTOR: crate::ir::PlatformCostVector = x86_64::with_reciprocals(
    crate::ir::PlatformCostVector::NEUTRAL
        // A zmm spill is twice as wide as on AVX2. A vbroadcastss still
        // reads four bytes, so the carry prior favors avoiding stack traffic.
        .with_carry(crate::ir::cost::CarryPrices {
            reloads: 3,
            latch_stores: 3,
            ..crate::ir::PlatformCostVector::NEUTRAL.carry()
        })
        .with_op(crate::ir::OpKind::Neg, 1)
        .with_op(crate::ir::OpKind::Abs, 1)
        .with_op(crate::ir::OpKind::Div, 13)
        .with_op(crate::ir::OpKind::Sqrt, 15)
        .with_op(crate::ir::OpKind::Gather, 16)
        .with_op(crate::ir::OpKind::RawGather, 16)
        .with_op(crate::ir::OpKind::Lookup, 5)
        .with_op(crate::ir::OpKind::RawLookup, 5)
        .with_op(crate::ir::OpKind::BitMatOr, 10)
        .with_op(crate::ir::OpKind::BitMatXor, 40)
        .with_op(crate::ir::OpKind::Popcount, 12)
        .with_op(crate::ir::OpKind::UAddSat, 3)
        // No instruction for a magnitude difference or comparison: each is
        // `vsubps`/`vandps`/`vcmpps` as its meaning says.
        .with_absolute_fusions_as_steps()
        .with_branch_cycles(16)
        .with_guard_edge_min_work(0),
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::emit::IsaBackend;
    use crate::codegen::program::{BinaryOp, CompareOp, ScheduledOp, ShiftOp, UnaryOp, ValueId};
    use crate::ir::Lit;

    /// Whether `selected` lands in the opmask file exactly when `scheduled`
    /// is a mask, value 0 of the schedule being the one mask operand.
    fn is_where_is_mask_says(
        b: &mut Builder<Avx512>,
        selected: LaneOp<Lane>,
        scheduled: &ScheduledOp,
    ) -> bool {
        let lane = <Avx512 as X86>::lane(b, selected).expect("the op selects");
        let in_opmask = matches!(lane, Lane::Opmask(_));
        in_opmask == scheduled.is_mask(|value| value == ValueId(0))
    }

    /// Lowering refuses a fold's bound that is a mask (`ScheduledOp::is_mask`),
    /// which names no count, by asking before selection which values this tier
    /// will keep in the opmask file. The two answer one question: this
    /// selects every op that reads a lane over a mask and a number in every
    /// operand position (unary, shift, compare, binary, mul-add, the select,
    /// gather and broadcast), and asks the file each result lands in. A
    /// constant, the lane iota and a uniform read no lane, so they have no
    /// operand to make a mask.
    #[test]
    fn a_value_is_an_opmask_exactly_when_is_mask_says_it_is_a_mask() {
        let (mut b, entry) = Builder::<Avx512>::new();
        <Avx512 as IsaBackend>::enter(&mut b);
        let number = <Avx512 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(1.0)))
            .expect("a constant selects");
        let compared = LaneOp::Compare(CompareOp::Lt, number, number);
        let mask = <Avx512 as X86>::lane(&mut b, compared).expect("a comparison selects");
        assert!(matches!(mask, Lane::Opmask(_)));

        // The schedule's view of the same two values.
        let operands = [(mask, ValueId(0)), (number, ValueId(1))];
        let mut every = |selected: LaneOp<Lane>, scheduled: ScheduledOp| {
            assert!(
                is_where_is_mask_says(&mut b, selected, &scheduled),
                "{scheduled:?}"
            );
        };
        for &(x, x_id) in &operands {
            for op in UnaryOp::ALL {
                every(LaneOp::Unary(*op, x), ScheduledOp::Unary(*op, x_id));
            }
            every(LaneOp::Popcount(x), ScheduledOp::Popcount(x_id));
            for op in ShiftOp::ALL {
                every(
                    LaneOp::Shift(*op, x, 3),
                    ScheduledOp::ShiftImm(*op, x_id, 3),
                );
            }
            // The base is a pointer, the context's; the schedule names it by an
            // id no lane can be.
            let base = ValueId(2);
            every(
                LaneOp::Gather {
                    base: entry.ctx,
                    index: x,
                },
                ScheduledOp::Gather(x_id, base),
            );
            every(
                LaneOp::Broadcast {
                    base: entry.ctx,
                    index: x,
                },
                ScheduledOp::Broadcast(x_id, base),
            );
            every(
                LaneOp::LoadContiguous {
                    base: entry.ctx,
                    index: x,
                },
                ScheduledOp::LoadContiguous(crate::codegen::program::LoadStart::Sample(x_id), base),
            );
            for &(y, y_id) in &operands {
                for op in CompareOp::ALL {
                    every(
                        LaneOp::Compare(*op, x, y),
                        ScheduledOp::Compare(*op, x_id, y_id),
                    );
                }
                for op in BinaryOp::ALL {
                    every(
                        LaneOp::Binary(*op, x, y),
                        ScheduledOp::Binary(*op, x_id, y_id),
                    );
                }
                for &(z, z_id) in &operands {
                    every(
                        LaneOp::MulAdd(x, y, z),
                        ScheduledOp::MulAdd(x_id, y_id, z_id),
                    );
                    every(
                        LaneOp::NegMulAdd(x, y, z),
                        ScheduledOp::NegMulAdd(x_id, y_id, z_id),
                    );
                    every(
                        LaneOp::Blend {
                            cond: x,
                            if_true: y,
                            if_false: z,
                        },
                        ScheduledOp::If(x_id, y_id, z_id),
                    );
                }
            }
        }

        // The agreement is not vacuous: a comparison and a bitwise op on two
        // masks are masks, and the same op on a number is not.
        let bitwise = |op| ScheduledOp::Binary(op, ValueId(0), ValueId(0));
        let on_a_number = |op| ScheduledOp::Binary(op, ValueId(1), ValueId(0));
        let is_mask = |scheduled: ScheduledOp| scheduled.is_mask(|value| value == ValueId(0));
        assert!(is_mask(ScheduledOp::Compare(
            CompareOp::Lt,
            ValueId(1),
            ValueId(1)
        )));
        for op in [BinaryOp::BitAnd, BinaryOp::BitOr, BinaryOp::BitXor] {
            assert!(is_mask(bitwise(op)), "{op:?} on two masks is a mask");
            assert!(!is_mask(on_a_number(op)), "{op:?} on a number is a number");
        }
    }

    #[derive(Copy, Clone)]
    struct Numbered(u8);

    impl RegField for Numbered {
        fn field(self) -> u8 {
            self.0
        }
    }

    impl ReadField for Numbered {}
    impl WriteField for Numbered {}

    /// `kandw`/`kandnw`/`korw`/`kxorw`, `knotw`, and `vpternlogd 0xDD`
    /// against the bytes LLVM's x86-64 assembler produces.
    #[test]
    fn klogic_encodes_as_the_assembler_says() {
        let [k1, k2, k3] = [1, 2, 3].map(Numbered);
        for (op, expected) in [
            (KOp::And, &[0xc5, 0xec, 0x41, 0xcb][..]),
            (KOp::AndNot, &[0xc5, 0xec, 0x42, 0xcb][..]),
            (KOp::Or, &[0xc5, 0xec, 0x45, 0xcb][..]),
            (KOp::Xor, &[0xc5, 0xec, 0x47, 0xcb][..]),
        ] {
            assert_eq!(
                Vex::m0f(op as u8).rrr(k1, k2, k3).as_bytes(),
                expected,
                "{op:?} k1, k2, k3"
            );
        }
        assert_eq!(
            Vex::m0f(KOp::AndNot as u8)
                .rrr(Numbered(7), Numbered(5), Numbered(6))
                .as_bytes(),
            [0xc5, 0xd4, 0x42, 0xfe],
            "kandnw k7, k5, k6"
        );
        assert_eq!(
            Vex::m0f(KOp::Xor as u8)
                .rrr(Numbered(7), Numbered(5), Numbered(6))
                .as_bytes(),
            [0xc5, 0xd4, 0x47, 0xfe],
            "kxorw k7, k5, k6"
        );
        assert_eq!(
            Vex::m0f(0x44).xmm().rr(k1, k2).as_bytes(),
            [0xc5, 0xf8, 0x44, 0xca],
            "knotw k1, k2"
        );
        assert_eq!(
            Vex::m0f(0x44).xmm().rr(Numbered(7), Numbered(5)).as_bytes(),
            [0xc5, 0xf8, 0x44, 0xfd],
            "knotw k7, k5"
        );
        assert_eq!(
            Evex::m0f3a_66(0x25)
                .imm(TERNLOG_OR_NOT)
                .rrr(Numbered(0), Numbered(1), Numbered(2))
                .as_bytes(),
            [0x62, 0xf3, 0x75, 0x48, 0x25, 0xc2, 0xdd],
            "vpternlogd zmm0, zmm1, zmm2, 0xdd"
        );
        assert_eq!(
            Evex::m0f3a_66(0x25)
                .imm(TERNLOG_OR_NOT)
                .rrr(Numbered(20), Numbered(25), Numbered(30))
                .as_bytes(),
            [0x62, 0x83, 0x35, 0x40, 0x25, 0xe6, 0xdd],
            "vpternlogd zmm20, zmm25, zmm30, 0xdd"
        );
    }

    /// x86 has no instruction for an absolute difference or a comparison of
    /// magnitudes, so each op selects its meaning: `vsubps` then the
    /// magnitude's `vandps`, and two `vandps` then the `vcmpps` predicate the
    /// relation has on plain values (so `AbsGt` is unordered, as `Gt` is).
    #[test]
    fn the_absolute_fusions_select_their_meaning() {
        use crate::codegen::emit::x86_64::Pred;
        let (mut b, _) = Builder::<Avx512>::new();
        <Avx512 as IsaBackend>::enter(&mut b);
        let a = <Avx512 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(1.0))).expect("a");
        let c = <Avx512 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(-2.0))).expect("c");
        let distance =
            <Avx512 as X86>::lane(&mut b, LaneOp::Binary(BinaryOp::AbsDiff, a, c)).expect("abd");
        assert!(matches!(distance, Lane::Vector(_)));
        let relations = [
            (CompareOp::AbsLt, Pred::Lt),
            (CompareOp::AbsLe, Pred::Le),
            (CompareOp::AbsGt, Pred::Nle),
            (CompareOp::AbsGe, Pred::Ge),
        ];
        for (op, _) in relations {
            let mask = <Avx512 as X86>::lane(&mut b, LaneOp::Compare(op, a, c)).expect("compare");
            assert!(matches!(mask, Lane::Opmask(_)), "{op:?} answers a mask");
        }
        <Avx512 as IsaBackend>::ret(&mut b);
        let f = b.finish();
        let insts = &f.blocks[0].insts;
        let count = |alu| {
            insts
                .iter()
                .filter(|p| matches!(p.inst, Op::Vector(Inst::Alu { op, .. }) if op == alu))
                .count()
        };
        assert_eq!(count(Alu::Sub), 1, "one difference");
        // One magnitude for the difference, two for each comparison.
        assert_eq!(count(Alu::And), 1 + 2 * relations.len());
        let predicates: Vec<Pred> = insts
            .iter()
            .filter_map(|p| match p.inst {
                Op::Vector(Inst::Extra(Extra::CmpK { pred, .. })) => Some(pred),
                _ => None,
            })
            .collect();
        assert_eq!(predicates, relations.map(|(_, pred)| pred));
    }

    /// `BitAndNot` and `BitOrNot` on two opmasks stay in the opmask file
    /// (`kandnw` and `knotw` + `korw`) without widening via `vpmovm2d`.
    #[test]
    fn bit_and_not_and_bit_or_not_on_masks_stay_in_opmask_file() {
        let (mut b, _) = Builder::<Avx512>::new();
        <Avx512 as IsaBackend>::enter(&mut b);
        let a = <Avx512 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(1.0))).expect("const");
        let c = <Avx512 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(2.0))).expect("const");
        let m1 = <Avx512 as X86>::lane(&mut b, LaneOp::Compare(CompareOp::Lt, a, c)).expect("cmp");
        let m2 = <Avx512 as X86>::lane(&mut b, LaneOp::Compare(CompareOp::Gt, a, c)).expect("cmp");
        let and_not = <Avx512 as X86>::lane(&mut b, LaneOp::BitAndNot(m1, m2)).expect("and_not");
        let or_not = <Avx512 as X86>::lane(&mut b, LaneOp::BitOrNot(m1, m2)).expect("or_not");
        assert!(matches!(and_not, Lane::Opmask(_)));
        assert!(matches!(or_not, Lane::Opmask(_)));
        <Avx512 as IsaBackend>::ret(&mut b);

        let f = b.finish();
        let insts = &f.blocks[0].insts;
        assert!(insts.iter().any(|p| matches!(
            p.inst,
            Op::Vector(Inst::Extra(Extra::KLogic {
                op: KOp::AndNot,
                ..
            }))
        )));
        assert!(
            insts
                .iter()
                .any(|p| matches!(p.inst, Op::Vector(Inst::Extra(Extra::KNot { .. }))))
        );
        assert!(insts.iter().any(|p| matches!(
            p.inst,
            Op::Vector(Inst::Extra(Extra::KLogic { op: KOp::Or, .. }))
        )));
        assert!(
            !insts
                .iter()
                .any(|p| matches!(p.inst, Op::Vector(Inst::Extra(Extra::Movm2d { .. })))),
            "opmask BitAndNot/BitOrNot must not widen via vpmovm2d"
        );
    }

    /// `BitXor` on two masks stays in the opmask file (`kxorw`) without
    /// widening via `vpmovm2d` + `vxorps`.
    #[test]
    fn bitxor_of_two_masks_emits_kxorw_without_widening() {
        let (mut b, _) = Builder::<Avx512>::new();
        <Avx512 as IsaBackend>::enter(&mut b);
        let a = <Avx512 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(1.0))).expect("const");
        let c = <Avx512 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(2.0))).expect("const");
        let m1 = <Avx512 as X86>::lane(&mut b, LaneOp::Compare(CompareOp::Lt, a, c)).expect("cmp");
        let m2 = <Avx512 as X86>::lane(&mut b, LaneOp::Compare(CompareOp::Gt, a, c)).expect("cmp");
        let xored = <Avx512 as X86>::lane(&mut b, LaneOp::Binary(BinaryOp::BitXor, m1, m2))
            .expect("mask xor");
        assert!(matches!(xored, Lane::Opmask(_)));
        <Avx512 as IsaBackend>::ret(&mut b);

        let f = b.finish();
        let insts = &f.blocks[0].insts;
        assert!(
            insts.iter().any(|p| matches!(
                p.inst,
                Op::Vector(Inst::Extra(Extra::KLogic { op: KOp::Xor, .. }))
            )),
            "expected kxorw (Extra::KLogic {{ op: KOp::Xor }})"
        );
        assert!(
            !insts
                .iter()
                .any(|p| matches!(p.inst, Op::Vector(Inst::Extra(Extra::Movm2d { .. })))),
            "mask BitXor must not widen via vpmovm2d"
        );
        assert!(
            !insts
                .iter()
                .any(|p| matches!(p.inst, Op::Vector(Inst::Alu { op: Alu::Xor, .. }))),
            "mask BitXor must not emit vxorps"
        );
    }

    /// End-to-end AVX-512 compilation of `BitXor` on two comparisons emits
    /// `kxorw` (`c5 .. 47 ..`) and feeds `vblendmps` directly without widening.
    #[test]
    fn compiled_avx512_emits_kxorw_for_mask_bitxor() {
        use crate::codegen::isa::Isa;
        use crate::codegen::pass::Pass;
        use crate::ir::{ExprArena, LatticeShape, OpKind};

        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let half = a.push_const(4.0);
        let m1 = a.push_binary(OpKind::Lt, x, half);
        let m2 = a.push_binary(OpKind::Lt, y, half);
        let xored = a.push_binary(OpKind::BitXor, m1, m2);
        let root = a.push_ternary(OpKind::If, xored, x, y);

        let target = Isa::Avx512.guaranteed();
        let schedule = crate::codegen::schedule::schedule_for_batches(
            LatticeShape::new([16, 8]),
            16,
            super::super::native_schedule(target),
            target.search_model(),
        )
        .run(a.term(root))
        .expect("schedule");
        let compiled = super::super::Link::Entry(&Default::default())
            .machine(target, schedule, target.search_model())
            .expect("avx512 compile");

        let has_kxorw = compiled.code.windows(4).any(|w| {
            w[0] == 0xC5 && (w[1] & 0x87) == 0x84 && w[2] == 0x47 && (w[3] & 0xC0) == 0xC0
        });
        assert!(has_kxorw, "expected kxorw in compiled AVX-512 machine code");

        // `vpmovm2d` is `EVEX.512.F3.0F38.W0 38 /r`: byte0=0x62, byte1 low2=0x02,
        // byte2 low2=0x02 (F3), byte4=0x38.
        let has_vpmovm2d = compiled.code.windows(6).any(|w| {
            w[0] == 0x62 && (w[1] & 0x03) == 0x02 && (w[2] & 0x83) == 0x02 && w[4] == 0x38
        });
        assert!(
            !has_vpmovm2d,
            "mask BitXor + If on AVX-512 must not widen via vpmovm2d"
        );
    }

    /// Exhaustive 8-entry truth-table law: all three `BlendForm` variants
    /// compute `(mask & if_true) | (!mask & if_false)` across every bit tuple.
    #[test]
    fn vpternlogd_blend_forms_preserve_select_truth_table() {
        let eval_ternlog = |imm8: u8, a: u8, b: u8, c: u8| -> u8 {
            let idx = ((a & 1) << 2) | ((b & 1) << 1) | (c & 1);
            (imm8 >> idx) & 1
        };
        for mask in 0..=1u8 {
            for if_true in 0..=1u8 {
                for if_false in 0..=1u8 {
                    let want = (mask & if_true) | ((mask ^ 1) & if_false);
                    assert_eq!(
                        eval_ternlog(BlendForm::Mask as u8, mask, if_true, if_false),
                        want,
                        "BlendForm::Mask({mask}, {if_true}, {if_false})"
                    );
                    assert_eq!(
                        eval_ternlog(BlendForm::True as u8, if_true, mask, if_false),
                        want,
                        "BlendForm::True({mask}, {if_true}, {if_false})"
                    );
                    assert_eq!(
                        eval_ternlog(BlendForm::False as u8, if_false, mask, if_true),
                        want,
                        "BlendForm::False({mask}, {if_true}, {if_false})"
                    );
                }
            }
        }
    }

    /// `vpternlogd` for all three `BlendForm` truth tables (`0xCA`/`0xE2`/`0xB8`),
    /// on both low and extended `zmm` registers, verified against
    /// `clang -target x86_64-apple-darwin -mavx512f` + `objdump -d`.
    #[test]
    fn vpternlogd_blend_forms_encode_as_the_assembler_says() {
        let [r0, r1, r2] = [0, 1, 2].map(Numbered);
        let [r17, r25, r9] = [17, 25, 9].map(Numbered);
        for (form, low, high) in [
            (
                BlendForm::Mask,
                [0x62, 0xf3, 0x75, 0x48, 0x25, 0xc2, 0xca],
                [0x62, 0xc3, 0x35, 0x40, 0x25, 0xc9, 0xca],
            ),
            (
                BlendForm::True,
                [0x62, 0xf3, 0x75, 0x48, 0x25, 0xc2, 0xe2],
                [0x62, 0xc3, 0x35, 0x40, 0x25, 0xc9, 0xe2],
            ),
            (
                BlendForm::False,
                [0x62, 0xf3, 0x75, 0x48, 0x25, 0xc2, 0xb8],
                [0x62, 0xc3, 0x35, 0x40, 0x25, 0xc9, 0xb8],
            ),
        ] {
            assert_eq!(
                Evex::m0f3a_66(0x25)
                    .imm(form as u8)
                    .rrr(r0, r1, r2)
                    .as_bytes(),
                low,
                "low {form:?}"
            );
            assert_eq!(
                Evex::m0f3a_66(0x25)
                    .imm(form as u8)
                    .rrr(r17, r25, r9)
                    .as_bytes(),
                high,
                "high {form:?}"
            );
        }
    }
}
