//! x86-64 AVX2 (VEX.256) JIT encoder — 256-bit, 8-lane `ymm` kernels.
//!
//! The floor of the x86-64 tiers (`crate::isa`), below the AVX-512 EVEX
//! encoders (`avx512.rs`, 512-bit). Sixteen registers, `ymm0-15` — AVX2 has
//! no extended file — and the general-register half of every kernel (the
//! loop nest, the store's address, the pointer class, the constant pool) and
//! the vector instructions both tiers have are `x86_64.rs`'s, shared with
//! AVX-512; what is this file's is the VEX prefix, the instructions only AVX2
//! has ([`Extra`]), and how it selects.
//!
//! VEX is 3-operand and non-destructive — the same property AVX-512's EVEX
//! has — so an operand may alias the destination in every encoding here.
//! Comparisons are simpler here than on AVX-512: `vcmpps` writes an ordinary
//! all-ones/all-zeros `ymm` directly (no k-register, no mask-to-vector
//! conversion) — the same representation NEON uses.
//!
//! Spills use a real stack frame, not the red zone: mirrors `avx512.rs`'s
//! reasoning (a `ymm` slot is 32 bytes; keeping the red-zone arithmetic exact
//! for two different slot widths is not worth it for a bit of frame reuse on
//! tiny kernels).
//!
//! A gather is the hardware's: `vgatherdps ymm, [base + ymm*4], ymm` reads
//! one element per lane through a VSIB, under a vector mask the instruction
//! clears as it completes lanes — so each gather sets its mask to all-ones
//! first, from a register the allocator reserved for it, the way the
//! AVX-512 tier resets `k1`.

use super::build::Builder;
use super::x86_64;
use super::x86_64::{
    Alu, Imm8, Lanewise, Mem, NoDisp, Pred, RegField, Sign, Vex, VexPrefix, X86, emit,
};
use super::{
    Bound, Edges, EncodedInst, Integer, LaneOp, Pointer, Rebind, Selected, Stage, Store, Test,
    Value, ValueName, Vector,
};
use crate::error::CompileError;
use crate::program::IfArm;
use pixelflow_ir::Lit;

type Inst<S> = x86_64::Inst<S, Avx2>;
type Op<S> = x86_64::Op<S, Avx2>;

/// The instructions only AVX2 has: what the shared [`x86_64::Inst`] leaves to
/// a tier whose masks are ordinary vectors.
pub(super) enum Extra<S: Stage> {
    /// `vcmpps dst, a, b, pred`: an all-ones lane where it holds, all-zero
    /// where it does not.
    Cmp {
        pred: Pred,
        dst: S::Write<Vector>,
        a: S::Read<Vector>,
        b: S::Read<Vector>,
    },
    /// `vblendvps dst, if_false, if_true, cond`: per 32-bit lane, selects
    /// `if_true` when the sign bit of `cond` is set and `if_false` when it is
    /// clear. Emitted only when `cond` is a proven canonical lane mask
    /// ([`Lane::Mask`]).
    BlendMask {
        dst: S::Write<Vector>,
        cond: S::Read<Vector>,
        if_true: S::Read<Vector>,
        if_false: S::Read<Vector>,
    },
    /// `vgatherdps dst, [base + index*4], mask`: one `f32` per lane, for
    /// every lane whose `mask` sign bit is set. The instruction clears the
    /// mask as it completes lanes, and `#UD`s unless `dst`, `index` and `mask`
    /// are three registers.
    Gather {
        dst: S::Early<Vector>,
        base: S::Read<Pointer>,
        index: S::Read<Vector>,
        mask: S::Tie<Vector>,
    },
    /// `vmovmskps dst, src`: the lane sign bits, in the low bits of `dst`.
    MoveMask {
        dst: S::Write<Integer>,
        src: S::Read<Vector>,
    },
    /// `vextractf128 dst, src, 1`: the high 128 bits.
    ExtractHigh {
        dst: S::Write<Vector>,
        src: S::Read<Vector>,
    },
    /// `vextractps [dst], src, lane`: one lane of the low half, stored.
    ExtractLane {
        dst: Mem<S, Imm8>,
        src: S::Read<Vector>,
        lane: u8,
    },
}

// =============================================================================
// Selection
// =============================================================================

/// The bytes `0..8`, little end first: what one `movabs` carries in for
/// `vpmovzxbd` to widen into the iota.
const IOTA_BYTES: u64 = 0x0706_0504_0302_0100;

/// The AVX2 machine, as the selection pipeline sees it.
pub(in crate::emit) enum Avx2 {}

/// One IR lane value on this machine, always held in the `ymm` vector file.
///
/// A value proved to be a canonical lane mask (every 32-bit lane is all-ones
/// or all-zeros: a comparison, a [`Lit::Mask`], a mask-preserving bitwise op
/// on two masks via [`BinaryOp::on_masks`](crate::program::BinaryOp::on_masks),
/// or a mask-conditioned blend of two masks) is carried as [`Lane::Mask`].
/// Both variants share the same physical `ymm` register file with zero moves;
/// `LaneOp::Blend` uses the distinction to emit a single `vblendvps` for
/// canonical masks while keeping the bit-exact `vandps`/`vandnps`/`vorps`
/// sequence for arbitrary word-level selects.
#[derive(Copy, Clone, Debug)]
pub(super) enum Lane {
    Vector(Value<Vector>),
    Mask(Value<Vector>),
}

impl Lane {
    /// The underlying `ymm` value, whether or not it is a proven mask.
    fn value(self) -> Value<Vector> {
        match self {
            Lane::Vector(v) | Lane::Mask(v) => v,
        }
    }

    /// This lane as a proven canonical mask, if it is one.
    fn mask(self) -> Option<Value<Vector>> {
        match self {
            Lane::Mask(v) => Some(v),
            Lane::Vector(_) => None,
        }
    }
}

impl X86 for Avx2 {
    type Prefix = VexPrefix;
    type Extra<S: Stage> = Extra<S>;
    fn extra_token(inst: &Extra<Selected>) -> u64 {
        match inst {
            Extra::Cmp { pred, .. } => 0x401_0000_0000 | *pred as u64,
            Extra::BlendMask { .. } => 0x402_0000_0000,
            Extra::Gather { .. } => 0x403_0000_0000,
            Extra::MoveMask { .. } => 0x404_0000_0000,
            Extra::ExtractHigh { .. } => 0x405_0000_0000,
            Extra::ExtractLane { .. } => 0x406_0000_0000,
        }
    }
    type Held = Lane;

    // AVX2 has no extended file: `ymm0-15`.
    const VECTORS: &'static [u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    const VECTOR_BYTES: u64 = 32;

    /// `vpcmpeqd dst, dst, dst`
    fn ones(dst: impl RegField) -> EncodedInst {
        Vex::m0f_66(0x76).rrr(dst, dst, dst)
    }

    /// The constant, from the pool.
    fn sign_mask(b: &mut Builder<Self>, sign: Sign) -> Result<Value<Vector>, CompileError> {
        x86_64::constant(
            b,
            match sign {
                Sign::Negate => 0x8000_0000,
                Sign::Magnitude => 0x7FFF_FFFF,
            },
        )
    }

    fn walk_extra<To: Stage>(extra: &Extra<Selected>, f: &mut impl Rebind<To>) -> Extra<To> {
        match extra {
            Extra::Cmp { pred, dst, a, b } => Extra::Cmp {
                pred: *pred,
                dst: f.write(dst),
                a: f.read(*a),
                b: f.read(*b),
            },
            Extra::BlendMask {
                dst,
                cond,
                if_true,
                if_false,
            } => Extra::BlendMask {
                dst: f.write(dst),
                cond: f.read(*cond),
                if_true: f.read(*if_true),
                if_false: f.read(*if_false),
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
            Extra::MoveMask { dst, src } => Extra::MoveMask {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Extra::ExtractHigh { dst, src } => Extra::ExtractHigh {
                dst: f.write(dst),
                src: f.read(*src),
            },
            Extra::ExtractLane { dst, src, lane } => Extra::ExtractLane {
                dst: dst.walk(f),
                src: f.read(*src),
                lane: *lane,
            },
        }
    }

    fn encode_extra(extra: &Extra<Bound<'_, Self>>) -> EncodedInst {
        match extra {
            Extra::Cmp { pred, dst, a, b } => Vex::m0f(0xC2).imm(*pred as u8).rrr(dst, a, b),
            // `vvvv` is the lanes the mask leaves (`if_false`), `rm` the ones
            // it takes (`if_true`), and `imm8[7:4]` is the mask (`cond`).
            Extra::BlendMask {
                dst,
                cond,
                if_true,
                if_false,
            } => Vex::m0f3a_66(0x4A).rrrr(dst, if_false, if_true, cond),
            Extra::Gather {
                dst,
                base,
                index,
                mask,
            } => {
                debug_assert!(
                    dst.number() != index.number()
                        && dst.number() != mask.number()
                        && index.number() != mask.number(),
                    "vgatherdps: dst, index and mask must be three registers"
                );
                // `base` is never `rbp`/`r13` (`GENERAL` excludes them), so
                // the SIB's no-base encoding is unreachable.
                Vex::m0f38_66(0x92).vsib_scaled4_masked(dst, mask, base, index)
            }
            Extra::MoveMask { dst, src } => Vex::m0f(0x50).rr(dst, src),
            // The destination is the `rm` operand here, the reverse of the
            // usual direction.
            Extra::ExtractHigh { dst, src } => Vex::m0f3a_66(0x19).imm(1).rr(src, dst),
            Extra::ExtractLane { dst, src, lane } => {
                debug_assert!(*lane < 4, "vextractps reads the low 128 bits");
                Vex::m0f3a_66(0x17)
                    .xmm()
                    .imm(*lane)
                    .rm(src, &dst.base, dst.disp)
            }
        }
    }

    fn lane(b: &mut Builder<Self>, op: LaneOp<Lane>) -> Result<Lane, CompileError> {
        Ok(match op {
            LaneOp::Const(value) => {
                let v = x86_64::constant(b, value.bits())?;
                match value {
                    Lit::Mask(_) => Lane::Mask(v),
                    Lit::Real(_) | Lit::Int(_) => Lane::Vector(v),
                }
            }
            // The bytes `0..8` in through a general register, widened to
            // dwords, converted.
            LaneOp::Lanes => {
                let bytes = x86_64::define(b, |dst| x86_64::Gp::Movabs {
                    dst,
                    imm: IOTA_BYTES,
                });
                let packed = emit(b, |dst| Inst::Movq { dst, src: bytes });
                Lane::Vector(x86_64::iota(b, packed))
            }
            LaneOp::Unary(op, src) => Lane::Vector(x86_64::unary(b, op, src.value())?),
            // A comparison is an ordinary all-ones/all-zeros vector directly
            // (no k-register step, unlike AVX-512).
            LaneOp::Binary(op, a, c) => {
                let v = x86_64::arithmetic(b, op, a.value(), c.value());
                if op.on_masks(a.mask(), c.mask()).is_some() {
                    Lane::Mask(v)
                } else {
                    Lane::Vector(v)
                }
            }
            LaneOp::Compare(op, a, c) => Lane::Mask(emit(b, |dst| {
                Inst::Extra(Extra::Cmp {
                    pred: op.into(),
                    dst,
                    a: a.value(),
                    b: c.value(),
                })
            })),
            LaneOp::MulAdd(x, y, addend) => {
                Lane::Vector(x86_64::mul_add(b, x.value(), y.value(), addend.value()))
            }
            // `cond ? if_true : if_false`: one `vblendvps` when `cond` is a
            // proven canonical lane mask, else bit-by-bit `and`/`andn`/`or`.
            LaneOp::Blend {
                cond,
                if_true,
                if_false,
            } => {
                let (t, f) = (if_true.value(), if_false.value());
                match cond {
                    Lane::Mask(cond) => {
                        let blended = emit(b, |dst| {
                            Inst::Extra(Extra::BlendMask {
                                dst,
                                cond,
                                if_true: t,
                                if_false: f,
                            })
                        });
                        match (if_true, if_false) {
                            (Lane::Mask(_), Lane::Mask(_)) => Lane::Mask(blended),
                            _ => Lane::Vector(blended),
                        }
                    }
                    Lane::Vector(cond) => {
                        let kept = emit(b, |dst| Inst::Alu {
                            op: Alu::And,
                            dst,
                            a: cond,
                            b: t,
                        });
                        let other = emit(b, |dst| Inst::Alu {
                            op: Alu::AndNot,
                            dst,
                            a: cond,
                            b: f,
                        });
                        Lane::Vector(emit(b, |dst| Inst::Alu {
                            op: Alu::Or,
                            dst,
                            a: kept,
                            b: other,
                        }))
                    }
                }
            }
            LaneOp::Shift(op, src, amount) => {
                Lane::Vector(x86_64::shift(b, op, src.value(), amount))
            }
            LaneOp::Uniform { base, element } => Lane::Vector(x86_64::uniform(b, base, element)?),
            // `vgatherdps` under an all-ones mask: the indices are floats, so
            // they are truncated first, and the instruction clears the mask
            // as it completes lanes.
            LaneOp::Gather { base, index } => {
                let indices = emit(b, |dst| Inst::Unary {
                    op: Lanewise::ToInt,
                    dst,
                    src: index.value(),
                });
                let ones = emit(b, |dst| Inst::Ones { dst });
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
            LaneOp::GatherInt { base, index } => {
                let ones = emit(b, |dst| Inst::Ones { dst });
                let (dst, mask) = (b.early(), b.tie(ones));
                let gathered = dst.value();
                b.push(Op::Vector(Inst::Extra(Extra::Gather {
                    dst,
                    base,
                    index: index.value(),
                    mask,
                })));
                Lane::Vector(gathered)
            }
            LaneOp::LoadContiguous { base, index } => {
                Lane::Vector(x86_64::load_contiguous(b, base, index.value()))
            }
            LaneOp::Broadcast { base, index } => {
                Lane::Vector(x86_64::broadcast(b, base, index.value()))
            }
            LaneOp::TableRow { base, index } => {
                Lane::Vector(x86_64::table_row(b, base, index.value()))
            }
            LaneOp::Shuffle { table, x } => {
                Lane::Vector(x86_64::shuffle(b, table.value(), x.value()))
            }
            LaneOp::Popcount(_) => crate::selection::not_native("a bit count"),
            LaneOp::SaturatingAdd(..) => crate::selection::not_native("a saturating add"),
            LaneOp::MatrixRows { pair, m0, m1 } => {
                Lane::Vector(x86_64::matrix_rows(b, pair, [m0.value(), m1.value()])?)
            }
            LaneOp::MatrixProduct { rows, x } => {
                Lane::Vector(x86_64::alu(b, Alu::Affine, x.value(), rows.value()))
            }
            LaneOp::LanewiseMatrixProduct { low, high, x } => Lane::Vector(
                x86_64::lanewise_matrix_product(b, [low.value(), high.value()], x.value()),
            ),
            LaneOp::NibbleColumns(crate::program::NibbleJoin::Xor, _)
            | LaneOp::NibbleProduct {
                join: crate::program::NibbleJoin::Xor,
                ..
            } => crate::selection::not_native("XOR nibble tables"),
            LaneOp::NibbleColumns(crate::program::NibbleJoin::Or, word) => {
                Lane::Vector(x86_64::union_table(b, word.value())?)
            }
            LaneOp::NibbleProduct {
                join: crate::program::NibbleJoin::Or,
                low,
                high,
                x,
            } => Lane::Vector(x86_64::union_product(
                b,
                [low.value(), high.value()],
                x.value(),
            )?),
        })
    }

    fn lane_name(lane: Lane) -> ValueName {
        lane.value().name()
    }

    fn param_lane(param: ValueName) -> Lane {
        Lane::Vector(param.typed())
    }

    /// A full batch is one `vmovups`; a remainder is `vextractps` per lane,
    /// the low four straight out of the value and the rest out of its high
    /// half.
    fn store(b: &mut Builder<Self>, store: Store<Self>) {
        let Store { base, value, lanes } = store;
        let value = value.value();
        if u64::from(lanes) == Self::VECTOR_BYTES / 4 {
            b.push(Op::Vector(Inst::StoreBatch {
                dst: Mem { base, disp: NoDisp },
                src: value,
            }));
            return;
        }
        let mut half = value;
        for lane in 0..lanes {
            if lane == 4 {
                half = emit(b, |dst| Inst::Extra(Extra::ExtractHigh { dst, src: value }));
            }
            b.push(Op::Vector(Inst::Extra(Extra::ExtractLane {
                dst: Mem {
                    base,
                    disp: Imm8((lane * 4) as i8),
                },
                src: half,
                lane: (lane % 4) as u8,
            })));
        }
    }

    /// `vmovmskps`, then `test` (ZF iff no lane is set) or `cmp al, 0xFF` (ZF
    /// iff all eight are), then `je`: the `cmp al` form on a byte, because the
    /// sign-extending `cmp eax, imm8` could never equal a zero-extended mask.
    fn branch(b: &mut Builder<Self>, test: Test<Self>, edges: Edges) {
        let bits = emit(b, |dst| {
            Inst::Extra(Extra::MoveMask {
                dst,
                src: test.cond.value(),
            })
        });
        let flags = b.def();
        let tested = flags.value();
        b.push(Op::General(match test.dead {
            IfArm::True => x86_64::Gp::Test { flags, src: bits },
            IfArm::False => x86_64::Gp::CmpByte {
                flags,
                src: bits,
                imm: 0xFF,
            },
        }));
        x86_64::branch(b, x86_64::Cond::E, tested, edges);
    }
}

/// Fixed-shape platform cost vector for baseline AVX2+FMA.
///
/// Reflects `vdivps`/`vsqrtps` reciprocal arithmetic, `vpshufb`
/// byte lookup (`Lookup`/`RawLookup`) and nibble-table `BitMatOr`, `vgatherdps`
/// hardware gather, `vblendvps` mask blend, and software-emulated `Popcount`,
/// `UAddSat`, and `BitMatXor` (optional CPU features such as GFNI override
/// individual entries in `emit::apply_feature_cost`).
pub(super) const COST_VECTOR: pixelflow_ir::PlatformCostVector = x86_64::with_reciprocals(
    pixelflow_ir::PlatformCostVector::NEUTRAL
        // The neutral 2:1 carry ratio was fitted on frame_bake and constant_traffic.
        // At 8:1, packed_kernel_hot_loop regressed 12% despite fewer stack loads.
        .with_op(pixelflow_ir::OpKind::Neg, 1)
        .with_op(pixelflow_ir::OpKind::Abs, 1)
        .with_op(pixelflow_ir::OpKind::Sqrt, 14)
        .with_op(pixelflow_ir::OpKind::Gather, 12)
        .with_op(pixelflow_ir::OpKind::RawGather, 12)
        .with_op(pixelflow_ir::OpKind::Lookup, 5)
        .with_op(pixelflow_ir::OpKind::RawLookup, 5)
        .with_op(pixelflow_ir::OpKind::BitMatOr, 10)
        .with_op(pixelflow_ir::OpKind::BitMatXor, 40)
        .with_op(pixelflow_ir::OpKind::Popcount, 12)
        .with_op(pixelflow_ir::OpKind::UAddSat, 3)
        .with_branch_cycles(16)
        .with_guard_edge_min_work(0),
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::IsaBackend;
    use crate::isa::Isa;
    use crate::program::{BinaryOp, CompareOp};
    use crate::schedule::schedule;
    use pixelflow_ir::{ExprArena, LatticeShape, OpKind};

    #[derive(Copy, Clone)]
    struct Numbered(u8);

    impl RegField for Numbered {
        fn field(self) -> u8 {
            self.0
        }
    }

    /// `vblendvps ymm_dst, ymm_false, ymm_true, ymm_cond`
    /// (`VEX.256.66.0F3A.W0 4A /r /is4`) across low, high (`REX.R`/`REX.B`,
    /// `vvvv`, `imm8[7:4]`), and aliased registers against the bytes LLVM's
    /// x86-64 assembler produces.
    #[test]
    fn vblendvps_encodes_as_the_assembler_says() {
        for (dst, if_false, if_true, cond, expected) in [
            (0, 1, 2, 3, [0xc4, 0xe3, 0x75, 0x4a, 0xc2, 0x30]),
            (8, 1, 2, 3, [0xc4, 0x63, 0x75, 0x4a, 0xc2, 0x30]),
            (0, 9, 2, 3, [0xc4, 0xe3, 0x35, 0x4a, 0xc2, 0x30]),
            (0, 1, 10, 3, [0xc4, 0xc3, 0x75, 0x4a, 0xc2, 0x30]),
            (0, 1, 2, 11, [0xc4, 0xe3, 0x75, 0x4a, 0xc2, 0xb0]),
            (11, 10, 9, 12, [0xc4, 0x43, 0x2d, 0x4a, 0xd9, 0xc0]),
            (15, 14, 13, 15, [0xc4, 0x43, 0x0d, 0x4a, 0xfd, 0xf0]),
            (12, 12, 12, 12, [0xc4, 0x43, 0x1d, 0x4a, 0xe4, 0xc0]),
        ] {
            let encoded = Vex::m0f3a_66(0x4A).rrrr(
                Numbered(dst),
                Numbered(if_false),
                Numbered(if_true),
                Numbered(cond),
            );
            assert_eq!(
                encoded.as_bytes(),
                expected,
                "vblendvps ymm{dst}, ymm{if_false}, ymm{if_true}, ymm{cond}"
            );
        }
    }

    fn count_blend_ops(b: Builder<Avx2>) -> (usize, usize, usize, usize) {
        let f = b.finish();
        let insts = &f.blocks[0].insts;
        let blend_mask = insts
            .iter()
            .filter(|p| matches!(p.inst, Op::Vector(Inst::Extra(Extra::BlendMask { .. }))))
            .count();
        let ands = insts
            .iter()
            .filter(|p| matches!(p.inst, Op::Vector(Inst::Alu { op: Alu::And, .. })))
            .count();
        let andns = insts
            .iter()
            .filter(|p| {
                matches!(
                    p.inst,
                    Op::Vector(Inst::Alu {
                        op: Alu::AndNot,
                        ..
                    })
                )
            })
            .count();
        let ors = insts
            .iter()
            .filter(|p| matches!(p.inst, Op::Vector(Inst::Alu { op: Alu::Or, .. })))
            .count();
        (blend_mask, ands, andns, ors)
    }

    /// Every proven canonical lane mask (`Compare`, `Lit::Mask`, mask-preserving
    /// `BitAnd`/`BitOr`/`BitXor`, and mask-conditioned `Blend` of two masks)
    /// stays `Lane::Mask` and lowers `Blend` to a single `vblendvps`.
    #[test]
    fn mask_blend_emits_vblendvps_and_tracks_mask_propagation() {
        let (mut b, _) = Builder::<Avx2>::new();
        <Avx2 as IsaBackend>::enter(&mut b);
        let a = <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(1.0))).expect("a");
        let c = <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(2.0))).expect("c");
        let cmp1 = <Avx2 as X86>::lane(&mut b, LaneOp::Compare(CompareOp::Lt, a, c)).expect("cmp1");
        let cmp2 = <Avx2 as X86>::lane(&mut b, LaneOp::Compare(CompareOp::Gt, a, c)).expect("cmp2");
        let lit_t = <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Mask(true))).expect("lit_t");
        let lit_f = <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Mask(false))).expect("lit_f");
        assert!(matches!(cmp1, Lane::Mask(_)));
        assert!(matches!(lit_t, Lane::Mask(_)));
        assert!(matches!(lit_f, Lane::Mask(_)));

        let m_and =
            <Avx2 as X86>::lane(&mut b, LaneOp::Binary(BinaryOp::BitAnd, cmp1, cmp2)).expect("and");
        let m_or =
            <Avx2 as X86>::lane(&mut b, LaneOp::Binary(BinaryOp::BitOr, cmp1, lit_f)).expect("or");
        let m_xor = <Avx2 as X86>::lane(&mut b, LaneOp::Binary(BinaryOp::BitXor, cmp1, lit_t))
            .expect("xor");
        assert!(matches!(m_and, Lane::Mask(_)));
        assert!(matches!(m_or, Lane::Mask(_)));
        assert!(matches!(m_xor, Lane::Mask(_)));

        // Mask-conditioned blend of two masks yields a canonical mask.
        let m_blend = <Avx2 as X86>::lane(
            &mut b,
            LaneOp::Blend {
                cond: m_xor,
                if_true: m_and,
                if_false: m_or,
            },
        )
        .expect("mask blend");
        assert!(matches!(m_blend, Lane::Mask(_)));

        // Using that blended mask to select floats emits vblendvps and yields a Vector.
        let selected = <Avx2 as X86>::lane(
            &mut b,
            LaneOp::Blend {
                cond: m_blend,
                if_true: a,
                if_false: c,
            },
        )
        .expect("float blend");
        assert!(matches!(selected, Lane::Vector(_)));

        <Avx2 as IsaBackend>::ret(&mut b);
        let (blend_mask, ands, andns, ors) = count_blend_ops(b);
        assert_eq!(blend_mask, 2, "both blends should emit vblendvps");
        // Only the explicit BitAnd/BitOr above (1 each), zero AndNot from bitwise blend.
        assert_eq!(ands, 1);
        assert_eq!(andns, 0);
        assert_eq!(ors, 1);
    }

    /// A non-mask `Lane::Vector` condition (arbitrary bitmask or mixed word op)
    /// must keep the bit-exact 3-instruction `vandps`/`vandnps`/`vorps` select,
    /// and a non-mask blend of two masks must NOT be tagged as `Lane::Mask`.
    #[test]
    fn non_mask_blend_emits_three_op_bitwise_select() {
        let (mut b, _) = Builder::<Avx2>::new();
        <Avx2 as IsaBackend>::enter(&mut b);
        let a = <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(1.0))).expect("a");
        let c = <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Real(2.0))).expect("c");
        let bits =
            <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Int(0x00FF_00FF))).expect("word mask");
        let lit_t = <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Mask(true))).expect("lit_t");
        let lit_f = <Avx2 as X86>::lane(&mut b, LaneOp::Const(Lit::Mask(false))).expect("lit_f");
        assert!(matches!(bits, Lane::Vector(_)));

        // Bitwise select of two canonical masks under a non-mask word condition
        // can produce partial-lane bits (`bits`), so its result must stay Vector.
        let partial = <Avx2 as X86>::lane(
            &mut b,
            LaneOp::Blend {
                cond: bits,
                if_true: lit_t,
                if_false: lit_f,
            },
        )
        .expect("bitwise mask blend");
        assert!(matches!(partial, Lane::Vector(_)));

        // Blending with that result must also stay 3-op bitwise, never vblendvps.
        let selected = <Avx2 as X86>::lane(
            &mut b,
            LaneOp::Blend {
                cond: partial,
                if_true: a,
                if_false: c,
            },
        )
        .expect("second bitwise blend");
        assert!(matches!(selected, Lane::Vector(_)));

        <Avx2 as IsaBackend>::ret(&mut b);
        let (blend_mask, ands, andns, ors) = count_blend_ops(b);
        assert_eq!(blend_mask, 0, "non-mask blend must never emit vblendvps");
        assert_eq!(ands, 2);
        assert_eq!(andns, 2);
        assert_eq!(ors, 2);
    }

    fn has_vblendvps(code: &[u8]) -> bool {
        // VEX.256.66.0F3A.W0 4A /r /is4:
        // byte 0 = 0xC4, byte 1 low 5 bits = 0x03 (map 0F3A),
        // byte 2: W=0 (bit 7 = 0), L=1 (bit 2 = 1), pp=66 (bits 1..0 = 01),
        // byte 3 = 0x4A, byte 4 = ModRM (mod = 11), byte 5 = is4 << 4 (low nibble 0).
        code.windows(6).any(|w| {
            w[0] == 0xC4
                && (w[1] & 0x1F) == 0x03
                && (w[2] & 0x87) == 0x05
                && w[3] == 0x4A
                && (w[4] & 0xC0) == 0xC0
                && (w[5] & 0x0F) == 0x00
        })
    }

    fn has_vandnps(code: &[u8]) -> bool {
        // `vandnps ymm, ymm, ymm`: VEX.256.0F.WIG 55 /r (2-byte or 3-byte VEX).
        let vex2 = code.windows(4).any(|w| {
            w[0] == 0xC5 && (w[1] & 0x07) == 0x04 && w[2] == 0x55 && (w[3] & 0xC0) == 0xC0
        });
        let vex3 = code.windows(5).any(|w| {
            w[0] == 0xC4
                && (w[1] & 0x1F) == 0x01
                && (w[2] & 0x87) == 0x04
                && w[3] == 0x55
                && (w[4] & 0xC0) == 0xC0
        });
        vex2 || vex3
    }

    /// End-to-end AVX2 compilation: `Compare` + `If` emits `vblendvps`, while
    /// a non-mask word condition in `If` emits bitwise `and`/`andn`/`or`.
    #[test]
    fn compiled_avx2_uses_vblendvps_for_compare_if_and_bitwise_for_word_if() {
        let shape = LatticeShape::new([8, 1]);
        let target = Isa::Avx2.guaranteed();

        // Compare + If -> vblendvps (and no vandnps).
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let cond = a.push_binary(OpKind::Lt, x, y);
        let root = a.push_ternary(OpKind::If, cond, x, y);
        let compiled = super::super::machine(
            target,
            |lanes, native| schedule(shape, lanes, native),
            a.term(root),
            target.search_model(),
        )
        .expect("avx2 compile");
        assert!(
            has_vblendvps(&compiled.code),
            "Compare+If on AVX2 should emit vblendvps"
        );
        assert!(
            !has_vandnps(&compiled.code),
            "Compare+If on AVX2 should not emit bitwise vandnps"
        );

        // Non-mask word bitmask + If -> bitwise and/andn/or (no vblendvps).
        let mut b = ExprArena::new();
        let (x, y) = (b.push_var(0), b.push_var(1));
        let word_cond = b.push_unary(OpKind::TruncToInt, x);
        let root = b.push_ternary(OpKind::If, word_cond, x, y);
        let compiled = super::super::machine(
            target,
            |lanes, native| schedule(shape, lanes, native),
            b.term(root),
            target.search_model(),
        )
        .expect("avx2 compile");
        assert!(
            !has_vblendvps(&compiled.code),
            "non-mask word If on AVX2 must not emit vblendvps"
        );
        assert!(
            has_vandnps(&compiled.code),
            "non-mask word If on AVX2 should emit bitwise vandnps"
        );
    }

    fn has_avx2_vmovups_sib_load(code: &[u8]) -> bool {
        // `vmovups ymm, [base + index*4]`:
        // 2-byte VEX (C5 xx 10 modrm sib) or 3-byte VEX (C4 xx xx 10 modrm sib)
        // with ModRM mod=00, rm=100 (SIB) and SIB scale=10 (*4).
        let vex2 = code.windows(5).any(|w| {
            w[0] == 0xC5
                && (w[1] & 0x07) == 0x04
                && w[2] == 0x10
                && (w[3] & 0xC7) == 0x04
                && (w[4] & 0xC0) == 0x80
        });
        let vex3 = code.windows(6).any(|w| {
            w[0] == 0xC4
                && (w[1] & 0x1F) == 0x01
                && (w[2] & 0x07) == 0x04
                && w[3] == 0x10
                && (w[4] & 0xC7) == 0x04
                && (w[5] & 0xC0) == 0x80
        });
        vex2 || vex3
    }

    fn has_avx512_vmovups_sib_load(code: &[u8]) -> bool {
        // `vmovups zmm, [base + index*4]`:
        // EVEX (62 P0 P1 P2 10 modrm sib) with map=0F (P0[1:0]=01),
        // ModRM mod=00, rm=100 (SIB), SIB scale=10 (*4).
        code.windows(7).any(|w| {
            w[0] == 0x62
                && (w[1] & 0x03) == 0x01
                && w[4] == 0x10
                && (w[5] & 0xC7) == 0x04
                && (w[6] & 0xC0) == 0x80
        })
    }

    fn count_avx2_vpaddd(code: &[u8]) -> usize {
        // `vpaddd ymm, ymm, ymm`: VEX.256.66.0F FE /r (ModRM mod=11).
        let vex2 = code
            .windows(4)
            .filter(|w| {
                w[0] == 0xC5 && (w[1] & 0x07) == 0x05 && w[2] == 0xFE && (w[3] & 0xC0) == 0xC0
            })
            .count();
        let vex3 = code
            .windows(5)
            .filter(|w| {
                w[0] == 0xC4
                    && (w[1] & 0x1F) == 0x01
                    && (w[2] & 0x07) == 0x05
                    && w[3] == 0xFE
                    && (w[4] & 0xC0) == 0xC0
            })
            .count();
        vex2 + vex3
    }

    #[test]
    fn unit_stride_gather_emits_vmovups_on_avx2_and_avx512() {
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 32,
            height: 8,
        });
        let (x, y) = (a.push_var(0), a.push_var(1));
        let root = a.push_gather(buf, x, y);

        let shape = LatticeShape::new([16, 4]);
        let avx2 = Isa::Avx2.guaranteed();
        let compiled_avx2 = super::super::machine(
            avx2,
            |lanes, native| schedule(shape, lanes, native),
            a.term(root),
            avx2.search_model(),
        )
        .expect("avx2 compile");
        assert!(
            has_avx2_vmovups_sib_load(&compiled_avx2.code),
            "unit-stride gather on AVX2 should emit indexed vmovups"
        );

        let avx512 = Isa::Avx512.guaranteed();
        let compiled_avx512 = super::super::machine(
            avx512,
            |lanes, native| schedule(shape, lanes, native),
            a.term(root),
            avx512.search_model(),
        )
        .expect("avx512 compile");
        assert!(
            has_avx512_vmovups_sib_load(&compiled_avx512.code),
            "unit-stride gather on AVX-512 should emit indexed vmovups"
        );
    }

    #[test]
    fn sibling_gathers_emit_vpaddd_on_avx2() {
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 320,
            height: 4,
        });
        let (x, y) = (a.push_var(0), a.push_var(1));
        let stride = a.push_const(10.0);
        let fx = a.push_unary(OpKind::Floor, x);
        let cx = a.push_binary(OpKind::Mul, fx, stride);
        let one = a.push_const(1.0);
        let two = a.push_const(2.0);
        let cx1 = a.push_binary(OpKind::Add, cx, one);
        let cx2 = a.push_binary(OpKind::Add, cx, two);
        let g0 = a.push_gather(buf, cx, y);
        let g1 = a.push_gather(buf, cx1, y);
        let g2 = a.push_gather(buf, cx2, y);
        let sum01 = a.push_binary(OpKind::Add, g0, g1);
        let root = a.push_binary(OpKind::Add, sum01, g2);

        let avx2 = Isa::Avx2.guaranteed();
        let compiled = super::super::machine(
            avx2,
            |lanes, native| schedule(LatticeShape::new([16, 4]), lanes, native),
            a.term(root),
            avx2.search_model(),
        )
        .expect("avx2 compile");
        assert!(
            count_avx2_vpaddd(&compiled.code) >= 2,
            "coalesced sibling gathers on AVX2 should emit vpaddd"
        );
    }
}
