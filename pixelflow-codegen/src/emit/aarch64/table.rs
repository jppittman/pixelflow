//! The AArch64 operation vocabulary: the enums whose discriminants are the
//! opcodes, the memory operands and the sizes their immediates scale by.
//!
//! The instructions themselves are `Inst`'s arms, grouped by their algebraic
//! morphism:
//! - [`Alu`]: $V \times V \to V$
//! - [`Lanewise`]: $V \to V$, and the horizontal reductions $V \to S$
//!
//! Magic hex opcodes live strictly on the enums below, and on the arms of
//! `Inst::encode` whose words carry no operation to choose.

use crate::emit::{Integer, Pointer, Rebind, Selected, Stage};

// =============================================================================
// Algebraic Instruction Shapes
// =============================================================================

/// 12-bit unsigned immediate for AArch64 arithmetic instructions: a value the
/// field holds, so `Inst::encode` needs no mask.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::emit) struct Imm12(u16);

impl Imm12 {
    /// # Panics
    ///
    /// If `value` is past [`MAX_IMM12`]: the field would wrap into a
    /// different instruction.
    pub(super) fn new(value: u32) -> Self {
        assert!(
            value <= MAX_IMM12,
            "a 12-bit immediate holds at most {MAX_IMM12}, not {value}"
        );
        Self(value as u16)
    }

    pub(super) fn bits(self) -> u32 {
        u32::from(self.0)
    }
}

/// Non-negative 7-bit signed immediate for AArch64 `STP`/`LDP` of `Q`
/// registers, counting 16-byte vectors (`0..=63`, reaching `+1008` bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::emit) struct StpImm7(u8);

impl StpImm7 {
    /// # Panics
    ///
    /// If `vectors` is past [`MAX_STP_IMM7`]: bit 6 is the sign bit of the
    /// 7-bit signed field, so a larger value would encode a negative offset.
    pub(super) fn new(vectors: u32) -> Self {
        assert!(
            vectors <= MAX_STP_IMM7,
            "an STP positive imm7 holds at most {MAX_STP_IMM7} vectors, not {vectors}"
        );
        Self(vectors as u8)
    }

    /// The `imm7` bitfield placed at bit 15 of an `STP`/`LDP` word.
    pub(super) fn field(self) -> u32 {
        u32::from(self.0) << 15
    }
}

/// One of the four 32-bit `.S[i]` element lanes of a 128-bit NEON vector
/// register, as encoded by indexed-element instructions (`FMUL`/`FMLA`/`FMLS`
/// by element).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::emit) enum ElemLane {
    S0 = 0,
    S1 = 1,
    S2 = 2,
    S3 = 3,
}

impl ElemLane {
    /// Construct from a lane index `0..4`.
    ///
    /// # Panics
    ///
    /// If `index >= 4`.
    pub(super) fn from_index(index: u8) -> Self {
        match index {
            0 => Self::S0,
            1 => Self::S1,
            2 => Self::S2,
            3 => Self::S3,
            _ => panic!("ElemLane index {index} out of range 0..4"),
        }
    }

    /// The `L` (bit 21) and `H` (bit 11) bitfields for `.4S` by-element
    /// instructions (`size = 10`, `Q = 1`).
    pub(super) fn field(self) -> u32 {
        let idx = self as u32;
        ((idx & 1) << 21) | ((idx >> 1) << 11)
    }
}

/// Two-source vector operations: `dst = a ⊗ b` across all lanes. The
/// discriminant is the opcode with its register fields clear.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::emit) enum Alu {
    ZipLow = 0x4e40_3800,
    ZipHigh = 0x4e40_7800,
    /// `zip1 dst.4s, a.4s, b.4s`: interleave low two 32-bit lanes of each source.
    Zip1S = 0x4E80_3800,
    /// `zip1 dst.2d, a.2d, b.2d`: interleave low 64-bit halves of each source.
    Zip1D = 0x4EC0_3800,
    UzpH = 0x4e40_1800,
    TrnH = 0x4e40_2800,
    AddH = 0x4e60_8400,
    SubH = 0x6e60_8400,
    MinH = 0x6e60_6c00,
    MaxH = 0x6e60_6400,
    Umull = 0x2e60_c000,
    Umull2 = 0x6e60_c000,
    Sqdmulh = 0x4e60_b400,
    Fadd = 0x4E20_D400,
    Fsub = 0x4EA0_D400,
    /// `fabd dst.4s, a.4s, b.4s`: `|a - b|`.
    Fabd = 0x6EA0_D400,
    Fmul = 0x6E20_DC00,
    Fdiv = 0x6E20_FC00,
    Fmin = 0x4EA0_F400,
    Fmax = 0x4E20_F400,
    Frsqrts = 0x4EA0_FC00,
    Frecps = 0x4E20_FC00,
    /// A comparison's result is a bit mask: all-ones where it holds.
    Fcmgt = 0x6EA0_E400,
    Fcmge = 0x6E20_E400,
    Fcmeq = 0x4E20_E400,
    /// `facgt dst.4s, a.4s, b.4s`: `|a| > |b|`.
    Facgt = 0x6EA0_EC00,
    /// `facge dst.4s, a.4s, b.4s`: `|a| >= |b|`.
    Facge = 0x6E20_EC00,
    AddI32 = 0x4EA0_8400,
    And = 0x4E20_1C00,
    /// `bic dst.16b, a.16b, b.16b`: `a & !b`.
    Bic = 0x4E60_1C00,
    Orr = 0x4EA0_1C00,
    /// `orn dst.16b, a.16b, b.16b`: `a | !b`.
    Orn = 0x4EE0_1C00,
    SubI32 = 0x6EA0_8400,
    /// The low half of the product.
    MulI32 = 0x4EA0_9C00,
    Smin = 0x4EA0_6C00,
    Smax = 0x4EA0_6400,
    /// Unsigned and saturating.
    Uqadd = 0x6EA0_0C00,
    Umin = 0x6EA0_6C00,
    Eor = 0x6E20_1C00,
    /// `tbl dst.16b, {a.16b}, b.16b`: each byte of `b` replaced by that byte
    /// of `a`, or zero for an index past fifteen.
    Tbl = 0x4E00_0000,
    /// `tbx dst.16b, {a.16b}, b.16b`: like [`Alu::Tbl`], leaving `dst`
    /// unchanged for indices past fifteen.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "assembler-only primitive, not yet selected by upstream"
        )
    )]
    Tbx = 0x4E00_1000,
    /// `sdot dst.4s, a.16b, b.16b`: signed byte dot product (FEAT_DotProd).
    Sdot = 0x4E80_9400,
    /// `udot dst.4s, a.16b, b.16b`: unsigned byte dot product (FEAT_DotProd).
    Udot = 0x6E80_9400,
}

/// One-source vector operations: `dst = f(src)` across all lanes. The
/// discriminant is the opcode with its register fields clear. `Uminv` and
/// `Umaxv` are the horizontal reductions: the scalar lands in lane 0.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::emit) enum Lanewise {
    Extend = 0x2f10_a400,
    Extend2 = 0x6f10_a400,
    DupH = 0x4e02_0400,
    Fsqrt = 0x6EA1_F800,
    Fabs = 0x4EA0_F800,
    Fneg = 0x6EA0_F800,
    Not = 0x6E20_5800,
    /// Floor.
    Frintm = 0x4E21_9800,
    /// Ceil.
    Frintp = 0x4EA1_8800,
    /// Round, ties to even.
    Frintn = 0x4E21_8800,
    /// `rev32 dst.16b, src.16b`: reverse bytes within each 32-bit element.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "assembler-only primitive, not yet selected by upstream"
        )
    )]
    Rev32B = 0x6E20_0800,
    /// `rev64 dst.16b, src.16b`: reverse bytes within each 64-bit element.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "assembler-only primitive, not yet selected by upstream"
        )
    )]
    Rev64B = 0x4E20_0800,
    /// `rev64 dst.4s, src.4s`: reverse 32-bit lanes within each 64-bit element.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "assembler-only primitive, not yet selected by upstream"
        )
    )]
    Rev64S = 0x4EA0_0800,
    Frsqrte = 0x6EA1_D800,
    Frecpe = 0x4EA1_D800,
    /// Float to signed int32.
    Fcvtzs = 0x4EA1_B800,
    /// Signed int32 to float.
    Scvtf = 0x4E21_D800,
    /// The bits set in each byte.
    Cnt = 0x4E20_5800,
    /// Adjacent bytes summed into halfwords.
    UaddlpBytes = 0x6E20_2800,
    /// Adjacent halfwords summed into words.
    UaddlpHalves = 0x6E60_2800,
    Uminv = 0x6EB1_A800,
    Umaxv = 0x6E30_A800,
    /// `fcmgt dst.4s, src.4s, #0.0`: `src > 0.0`.
    FcmgtZero = 0x4EA0_C800,
    /// `fcmge dst.4s, src.4s, #0.0`: `src >= 0.0`.
    FcmgeZero = 0x6EA0_C800,
    /// `fcmeq dst.4s, src.4s, #0.0`: `src == 0.0`.
    FcmeqZero = 0x4EA0_D800,
    /// `fcmle dst.4s, src.4s, #0.0`: `src <= 0.0`.
    FcmleZero = 0x6EA0_D800,
    /// `fcmlt dst.4s, src.4s, #0.0`: `src < 0.0`.
    FcmltZero = 0x4EA0_E800,
}

/// The three AArch64 NEON bitwise-select forms: all compute
/// `(mask & if_true) | (!mask & if_false)` across all 128 bits, differing only
/// in which operand is tied to the destination register `Vd`. The discriminant
/// is the opcode with its register fields clear.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::emit) enum SelectForm {
    /// `bsl vd.16b, vn.16b, vm.16b`: `vd` is `mask` (tied), `vn` is `if_true`,
    /// `vm` is `if_false`.
    Bsl = 0x6E60_1C00,
    /// `bit vd.16b, vn.16b, vm.16b`: `vd` is `if_false` (tied), `vn` is
    /// `if_true`, `vm` is `mask`.
    Bit = 0x6EA0_1C00,
    /// `bif vd.16b, vn.16b, vm.16b`: `vd` is `if_true` (tied), `vn` is
    /// `if_false`, `vm` is `mask`.
    Bif = 0x6EE0_1C00,
}

/// The ARM64 Advanced SIMD modified-immediate forms (`Q = 1`, 128-bit) that
/// broadcast one 32-bit pattern across all four lanes of `Vd.4S`.
///
/// The discriminant is the instruction word with `a:b:c`, `d:e:f:g:h` and `Rd`
/// clear (`0x4F00_0400 | (op << 29) | (cmode << 12)`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::emit) enum ModImmForm {
    /// `movi vd.4s, #imm8` (`op = 0, cmode = 0000`): `0x0000_00xx`.
    MoviLsl0 = 0x4F00_0400,
    /// `movi vd.4s, #imm8, lsl #8` (`op = 0, cmode = 0010`): `0x0000_xx00`.
    MoviLsl8 = 0x4F00_2400,
    /// `movi vd.4s, #imm8, lsl #16` (`op = 0, cmode = 0100`): `0x00xx_0000`.
    MoviLsl16 = 0x4F00_4400,
    /// `movi vd.4s, #imm8, lsl #24` (`op = 0, cmode = 0110`): `0xxx_0000`.
    MoviLsl24 = 0x4F00_6400,
    /// `movi vd.8h, #imm8` (`op = 0, cmode = 1000`): `0x00xx_00xx`.
    MoviH0 = 0x4F00_8400,
    /// `movi vd.8h, #imm8, lsl #8` (`op = 0, cmode = 1010`): `0xxx00_xx00`.
    MoviH8 = 0x4F00_A400,
    /// `movi vd.4s, #imm8, msl #8` (`op = 0, cmode = 1100`): `0x0000_xxFF`.
    MoviMsl8 = 0x4F00_C400,
    /// `movi vd.4s, #imm8, msl #16` (`op = 0, cmode = 1101`): `0x00xx_FFFF`.
    MoviMsl16 = 0x4F00_D400,
    /// `movi vd.16b, #imm8` (`op = 0, cmode = 1110`): `0xxxxx_xxxx`.
    MoviByte = 0x4F00_E400,
    /// `fmov vd.4s, #imm8` (`op = 0, cmode = 1111`): 8-bit float immediate.
    Fmov = 0x4F00_F400,
    /// `mvni vd.4s, #imm8` (`op = 1, cmode = 0000`): `!(0x0000_00xx)`.
    MvniLsl0 = 0x6F00_0400,
    /// `mvni vd.4s, #imm8, lsl #8` (`op = 1, cmode = 0010`): `!(0x0000_xx00)`.
    MvniLsl8 = 0x6F00_2400,
    /// `mvni vd.4s, #imm8, lsl #16` (`op = 1, cmode = 0100`): `!(0x00xx_0000)`.
    MvniLsl16 = 0x6F00_4400,
    /// `mvni vd.4s, #imm8, lsl #24` (`op = 1, cmode = 0110`): `!(0xxx_0000)`.
    MvniLsl24 = 0x6F00_6400,
    /// `mvni vd.8h, #imm8` (`op = 1, cmode = 1000`): `!(0x00xx_00xx)`.
    MvniH0 = 0x6F00_8400,
    /// `mvni vd.8h, #imm8, lsl #8` (`op = 1, cmode = 1010`): `!(0xxx00_xx00)`.
    MvniH8 = 0x6F00_A400,
    /// `mvni vd.4s, #imm8, msl #8` (`op = 1, cmode = 1100`): `!(0x0000_xxFF)`.
    MvniMsl8 = 0x6F00_C400,
    /// `mvni vd.4s, #imm8, msl #16` (`op = 1, cmode = 1101`): `!(0x00xx_FFFF)`.
    MvniMsl16 = 0x6F00_D400,
    /// `movi vd.2d, #imm64` (`op = 1, cmode = 1110`): each byte of the lane is
    /// `0x00` or `0xFF`, repeated across both 32-bit halves of each 64-bit lane.
    MoviMask64 = 0x6F00_E400,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LaneShape {
    Lsl0,
    Lsl8,
    Lsl16,
    Lsl24,
    Msl8,
    Msl16,
    Half0,
    Half8,
}

impl LaneShape {
    const fn direct(self) -> ModImmForm {
        match self {
            Self::Lsl0 => ModImmForm::MoviLsl0,
            Self::Lsl8 => ModImmForm::MoviLsl8,
            Self::Lsl16 => ModImmForm::MoviLsl16,
            Self::Lsl24 => ModImmForm::MoviLsl24,
            Self::Msl8 => ModImmForm::MoviMsl8,
            Self::Msl16 => ModImmForm::MoviMsl16,
            Self::Half0 => ModImmForm::MoviH0,
            Self::Half8 => ModImmForm::MoviH8,
        }
    }

    const fn inverted(self) -> ModImmForm {
        match self {
            Self::Lsl0 => ModImmForm::MvniLsl0,
            Self::Lsl8 => ModImmForm::MvniLsl8,
            Self::Lsl16 => ModImmForm::MvniLsl16,
            Self::Lsl24 => ModImmForm::MvniLsl24,
            Self::Msl8 => ModImmForm::MvniMsl8,
            Self::Msl16 => ModImmForm::MvniMsl16,
            Self::Half0 => ModImmForm::MvniH0,
            Self::Half8 => ModImmForm::MvniH8,
        }
    }
}

/// Try to match `bits` against one of the direct/inverted 32-bit or 16-bit
/// `MOVI`/`MVNI` lane shapes.
fn try_lane_shape(bits: u32) -> Option<(LaneShape, u8)> {
    if bits & 0xFFFF_FF00 == 0 {
        return Some((LaneShape::Lsl0, bits as u8));
    }
    if bits & 0xFFFF_00FF == 0 {
        return Some((LaneShape::Lsl8, (bits >> 8) as u8));
    }
    if bits & 0xFF00_FFFF == 0 {
        return Some((LaneShape::Lsl16, (bits >> 16) as u8));
    }
    if bits & 0x00FF_FFFF == 0 {
        return Some((LaneShape::Lsl24, (bits >> 24) as u8));
    }
    if bits & 0xFFFF_00FF == 0x0000_00FF {
        return Some((LaneShape::Msl8, (bits >> 8) as u8));
    }
    if bits & 0xFF00_FFFF == 0x0000_FFFF {
        return Some((LaneShape::Msl16, (bits >> 16) as u8));
    }
    let lo = bits as u16;
    let hi = (bits >> 16) as u16;
    if lo == hi {
        if lo & 0xFF00 == 0 {
            return Some((LaneShape::Half0, lo as u8));
        }
        if lo & 0x00FF == 0 {
            return Some((LaneShape::Half8, (lo >> 8) as u8));
        }
    }
    None
}

/// Try to encode an IEEE-754 `f32` bit pattern as an ARM64 `FMOV` (vector,
/// immediate) 8-bit value (`abcdefgh`).
///
/// An `f32` is `FMOV`-encodable when its bit pattern matches:
///   `[a][NOT(b)][bbbbb][cdefgh][19 zeros]`
/// covering `(-1)^a * 2^n * (1.0 + frac/64)` for `n in -3..=4`, `frac in 0..=63`.
/// Returns `None` for non-encodable values (including ±0.0, denormals, NaN, Inf).
#[must_use]
pub(super) fn try_encode_fmov_imm8(bits: u32) -> Option<u8> {
    if bits & 0x7_FFFF != 0 {
        return None;
    }
    // ±0.0 is not FMOV-encodable (b=0 would decode as exponent 0, a denormal).
    if bits & 0x7FFF_FFFF == 0 {
        return None;
    }
    let not_b = (bits >> 30) & 1;
    let b = not_b ^ 1;
    let rep5 = if b == 1 { 0x1F } else { 0x00 };
    if (bits >> 25) & 0x1F != rep5 {
        return None;
    }
    let a = (bits >> 31) & 1;
    let cdefgh = (bits >> 19) & 0x3F;
    Some(((a << 7) | (b << 6) | cdefgh) as u8)
}

/// A repeating 32-bit lane constant materializable by a single zero-memory
/// 128-bit ARM64 Advanced SIMD modified-immediate instruction (`MOVI`, `MVNI`,
/// or `FMOV`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::emit) struct ModImm {
    form: ModImmForm,
    imm8: u8,
}

impl ModImm {
    /// Construct a `ModImm` for `bits`, or `None` when the constant must live
    /// in the constant pool.
    #[must_use]
    pub(super) fn from_u32(bits: u32) -> Option<Self> {
        if let Some(imm8) = try_encode_fmov_imm8(bits) {
            return Some(Self {
                form: ModImmForm::Fmov,
                imm8,
            });
        }
        if let Some((shape, imm8)) = try_lane_shape(bits) {
            return Some(Self {
                form: shape.direct(),
                imm8,
            });
        }
        if let Some((shape, imm8)) = try_lane_shape(!bits) {
            return Some(Self {
                form: shape.inverted(),
                imm8,
            });
        }
        let byte = bits as u8;
        if bits == u32::from_le_bytes([byte; 4]) {
            return Some(Self {
                form: ModImmForm::MoviByte,
                imm8: byte,
            });
        }
        let bytes = bits.to_le_bytes();
        if bytes.iter().all(|&b| b == 0x00 || b == 0xFF) {
            let mut nibble = 0u8;
            for (i, &b) in bytes.iter().enumerate() {
                if b == 0xFF {
                    nibble |= 1 << i;
                }
            }
            return Some(Self {
                form: ModImmForm::MoviMask64,
                imm8: nibble | (nibble << 4),
            });
        }
        None
    }

    pub(super) fn form(self) -> ModImmForm {
        self.form
    }

    /// The instruction word with `Rd` clear.
    pub(super) fn word(self) -> u32 {
        let abc = u32::from(self.imm8 >> 5);
        let defgh = u32::from(self.imm8 & 0x1F);
        self.form as u32 | (abc << 16) | (defgh << 5)
    }

    #[cfg(test)]
    pub(super) fn from_parts(form: ModImmForm, imm8: u8) -> Self {
        if form == ModImmForm::MoviMask64 {
            assert_eq!(
                imm8 & 0x0F,
                imm8 >> 4,
                "MoviMask64 splats 32-bit lanes only when both nibbles match"
            );
        }
        Self { form, imm8 }
    }

    /// The exact 32-bit value placed in every lane of `Vd.4S` by this
    /// modified-immediate instruction.
    #[cfg(test)]
    pub(super) fn lane_bits(self) -> u32 {
        let v = u32::from(self.imm8);
        match self.form {
            ModImmForm::MoviLsl0 => v,
            ModImmForm::MoviLsl8 => v << 8,
            ModImmForm::MoviLsl16 => v << 16,
            ModImmForm::MoviLsl24 => v << 24,
            ModImmForm::MoviH0 => v | (v << 16),
            ModImmForm::MoviH8 => (v << 8) | (v << 24),
            ModImmForm::MoviMsl8 => (v << 8) | 0x0000_00FF,
            ModImmForm::MoviMsl16 => (v << 16) | 0x0000_FFFF,
            ModImmForm::MoviByte => u32::from_le_bytes([self.imm8; 4]),
            ModImmForm::Fmov => {
                let a = u32::from(self.imm8 >> 7);
                let b = u32::from((self.imm8 >> 6) & 1);
                let not_b = b ^ 1;
                let rep5 = if b == 1 { 0x1F } else { 0x00 };
                let cdefgh = u32::from(self.imm8 & 0x3F);
                (a << 31) | (not_b << 30) | (rep5 << 25) | (cdefgh << 19)
            }
            ModImmForm::MvniLsl0 => !v,
            ModImmForm::MvniLsl8 => !(v << 8),
            ModImmForm::MvniLsl16 => !(v << 16),
            ModImmForm::MvniLsl24 => !(v << 24),
            ModImmForm::MvniH0 => !(v | (v << 16)),
            ModImmForm::MvniH8 => !((v << 8) | (v << 24)),
            ModImmForm::MvniMsl8 => !((v << 8) | 0x0000_00FF),
            ModImmForm::MvniMsl16 => !((v << 16) | 0x0000_FFFF),
            ModImmForm::MoviMask64 => u32::from_le_bytes(core::array::from_fn(|i| {
                if (self.imm8 >> i) & 1 != 0 {
                    0xFF
                } else {
                    0x00
                }
            })),
        }
    }
}

/// `stp qt1, qt2, [xn, #imm]` (signed offset, scaled by 16): registers and `imm7` clear.
pub(super) const STP_Q_OFFSET: u32 = 0xAD00_0000;
/// `stp qt1, qt2, [xn], #imm` (post-index, scaled by 16): registers and `imm7` clear.
pub(super) const STP_Q_POST: u32 = 0xAC80_0000;
/// `ld1r {vt.4s}, [xn]`: load one 32-bit element and replicate to all four lanes.
pub(super) const LD1R_4S: u32 = 0x4D40_C800;
/// `fmul vd.4s, vn.4s, vm.s[i]`: register and `H:L` fields clear.
pub(super) const FMUL_ELEM_4S: u32 = 0x4F80_9000;
/// `fmla vd.4s, vn.4s, vm.s[i]`: register and `H:L` fields clear.
pub(super) const FMLA_ELEM_4S: u32 = 0x4F80_1000;
/// `fmls vd.4s, vn.4s, vm.s[i]`: register and `H:L` fields clear.
pub(super) const FMLS_ELEM_4S: u32 = 0x4F80_5000;

/// Paired signed-offset load/store opcodes (`[base, #imm7 * unit]`).
/// The discriminant is the instruction word with `imm7`, `Rt2`, `Rn`, and `Rt` clear.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::emit) enum PairOp {
    StpQ = 0xAD00_0000,
    LdpQ = 0xAD40_0000,
    StpX = 0xA900_0000,
    LdpX = 0xA940_0000,
    StpD = 0x6D00_0000,
    LdpD = 0x6D40_0000,
}

/// Unsigned scaled-immediate load/store opcodes (`[base, #imm12 * unit]`).
/// The discriminant is the instruction word with `imm12`, `Rn`, and `Rt` clear.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::emit) enum SingleOp {
    StrQ = 0x3D80_0000,
    LdrQ = 0x3DC0_0000,
    StrX = 0xF900_0000,
    LdrX = 0xF940_0000,
    StrD = 0xFD00_0000,
    LdrD = 0xFD40_0000,
}

/// Base register and unsigned scaled 7-bit slot offset for `stp`/`ldp`.
#[derive(Copy, Clone, Debug)]
pub(super) struct PairBase {
    pub(super) rn: u32,
    pub(super) slot: u32,
}

/// Base register and unsigned scaled 12-bit slot offset for `str`/`ldr`.
#[derive(Copy, Clone, Debug)]
pub(super) struct SingleBase {
    pub(super) rn: u32,
    pub(super) slot: Imm12,
}

/// Encode a paired load/store `stp`/`ldp t1, t2, [rn, #slot * unit]` with an
/// unsigned 7-bit scaled slot offset (`0..=63`).
///
/// # Panics
///
/// If `base.slot > 63` (bit 6 would set the sign bit of signed `imm7`).
pub(super) fn encode_pair(op: PairOp, [first, second]: [u32; 2], base: PairBase) -> u32 {
    assert!(
        first < 32 && second < 32,
        "paired transfer registers must be < 32, got ({first}, {second})"
    );
    assert!(
        base.slot <= 63,
        "paired transfer imm7 holds at most 63 unsigned slots, not {}",
        base.slot
    );
    op as u32 | (base.slot << 15) | (second << 10) | base.rn | first
}

/// Encode an unsigned scaled-immediate load/store `str`/`ldr rt, [rn, #imm12 * unit]`.
pub(super) fn encode_single(op: SingleOp, reg: u32, base: SingleBase) -> u32 {
    assert!(reg < 32, "single transfer register must be < 32, got {reg}");
    op as u32 | (base.slot.bits() << 10) | base.rn | reg
}

/// Bytes moved by a `q` (128-bit vector) access — also the scale of its offset.
pub(super) const Q_BYTES: u32 = 16;
/// Bytes moved by an `x` (64-bit general/pointer) access.
pub(super) const X_BYTES: u32 = 8;
/// Bytes moved by an `s` (32-bit scalar SIMD&FP) access.
pub(super) const S_BYTES: u32 = 4;
/// The largest value a 12-bit scaled immediate holds.
pub(super) const MAX_IMM12: u32 = 4095;
/// The largest non-negative value a 7-bit signed `STP`/`LDP` immediate holds.
pub(super) const MAX_STP_IMM7: u32 = 63;

/// An address spelled `[base, #offset]` — the scaled-immediate addressing mode.
///
/// `offset` is in BYTES. aarch64 encodes it divided by the access size.
/// The base being a pointer-class operand guarantees an integer counter or
/// index cannot be mistakenly passed as an address.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::emit) struct Mem<S: Stage> {
    /// The register holding the base address.
    pub(super) base: S::Read<Pointer>,
    /// Displacement in bytes; must be a multiple of the access size.
    pub(super) offset: u32,
}

/// An address spelled `[base, w<index>, uxtw #2]` — a 32-bit index register,
/// zero-extended to 64 bits and scaled by 4.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::emit) struct MemIndexed<S: Stage> {
    /// The register holding the buffer base pointer.
    pub(super) base: S::Read<Pointer>,
    /// The element index, read as the 32-bit `w<index>`.
    pub(super) index: S::Read<Integer>,
}

/// `offset` in units of the access it addresses: what `imm12` holds.
///
/// # Panics
///
/// If the offset is not a multiple of the access size.
pub(super) fn scaled(offset: u32, access: u32) -> u32 {
    assert!(
        offset.is_multiple_of(access),
        "{}-bit access offset {offset} is not {access}-byte aligned",
        access * 8
    );
    offset / access
}

impl<S: Stage> Mem<S> {
    pub(super) fn scaled(&self, access: u32) -> u32 {
        scaled(self.offset, access)
    }
}

impl Mem<Selected> {
    /// Rebuild at stage `T`.
    pub(super) fn walk<T: Stage>(&self, f: &mut impl Rebind<T>) -> Mem<T> {
        Mem {
            base: f.read(self.base),
            offset: self.offset,
        }
    }
}

impl MemIndexed<Selected> {
    /// Rebuild at stage `T`.
    pub(super) fn walk<T: Stage>(&self, f: &mut impl Rebind<T>) -> MemIndexed<T> {
        MemIndexed {
            base: f.read(self.base),
            index: f.read(self.index),
        }
    }
}
