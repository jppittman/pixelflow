//! End-to-end execution parity and emitted-code checks for NEON local
//! instruction encodings:
//! 1. `MOVI`/`MVNI` modified-immediate splats (zero-memory rematerializable).
//! 2. `STP` post-indexed and paired vector stores across batch widths.
//! 3. `LD1R {Vt.4S}, [Xn]` for offset-0 uniforms and broadcasts.
//! 4. `LDR St, [Xn, Wm, UXTW #2]` + `ZIP1` gather without GP value round-trips.
//!
//! Executes live on any host ISA (`x86_64` or `aarch64`) against an independent
//! Rust oracle; NEON-specific machine-word assertions run when the startup ISA
//! probe selects `Isa::Neon`.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use pixelflow_codegen::isa::{Isa, detect};
use pixelflow_codegen::lattice::compile;
use pixelflow_ir::arena::{BufferDecl, BufferIdentity, ExprArena, UniformDecl, UniformIdentity};
use pixelflow_ir::{LatticeShape, Lit, OpKind};

fn text_words(code: &[u8]) -> Vec<u32> {
    let (chunks, rest) = code.as_chunks::<4>();
    assert!(rest.is_empty(), "AArch64 text is 4-byte aligned");
    chunks.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

/// Every representative `MOVI`/`MVNI` bit pattern executes bit-exact across
/// all lanes, and on NEON materializes in one zero-memory instruction without
/// hitting the constant pool.
#[test]
fn mod_imm_constants_execute_bit_exact_and_skip_constant_pool_on_neon() {
    let cases: &[(u32, u32)] = &[
        // (lane_bits, expected_word_ignoring_rd)
        (0x0000_0000, 0x4f00_0400), // movi.4s #0
        (0xFFFF_FFFF, 0x6f00_0400), // mvni.4s #0
        (0x0000_007F, 0x4f03_07e0), // movi.4s #0x7f (exp2 bias)
        (0x007F_FFFF, 0x4f03_d7e0), // movi.4s #0x7f, msl #16 (log2 mantissa mask)
        (0xFF00_0000, 0x4f07_67e0), // movi.4s #0xff, lsl #24 (opaque alpha)
        (0x8000_0000, 0x4f04_6400), // movi.4s #0x80, lsl #24 (-0.0 / sign bit)
        (0x7FFF_FFFF, 0x6f04_6400), // mvni.4s #0x80, lsl #24 (abs mask)
        (0x0000_FFFF, 0x4f07_c7e0), // movi.4s #0xff, msl #8
        (0x0F0F_0F0F, 0x4f00_e5e0), // movi.16b #0x0f (nibble mask)
        (0xFFFF_0000, 0x6f07_c7e0), // mvni.4s #0xff, msl #8
        (0xFF80_0000, 0x6f03_d7e0), // mvni.4s #0x7f, msl #16
        (0x00FF_FFFF, 0x4f07_d7e0), // movi.4s #0xff, msl #16
        (0x00AA_00AA, 0x4f05_8540), // movi.8h #0xaa
        (0xBB00_BB00, 0x4f05_a760), // movi.8h #0xbb, lsl #8
        (0xFF55_FF55, 0x6f05_8540), // mvni.8h #0xaa
        (0x44FF_44FF, 0x6f05_a760), // mvni.8h #0xbb, lsl #8
        (0xFF00_00FF, 0x6f04_e720), // movi.2d #0xff0000ffff0000ff
        (0x00FF_FF00, 0x6f03_e4c0), // movi.2d #0x00ffff0000ffff00
        (0x4200_0000, 0x4f02_6440), // movi.4s #0x42, lsl #24 (32.0f32)
    ];

    const WIDTH: usize = 4;
    const ORIGIN: [f32; 2] = [0.0, 0.0];
    // Clear Rd (bits 4..0) to compare the immediate opcode regardless of register choice.
    const RD_MASK: u32 = 0x1F;
    // `ldr q<t>, [xn, #imm12*16]` opcode mask (bits 31..22).
    const LDR_Q_OP_MASK: u32 = 0xFFC0_0000;
    const LDR_Q_OP: u32 = 0x3DC0_0000;

    for &(bits, expected_word) in cases {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let x_bits = a.push_unary(OpKind::Bits, x);
        let c = a.push_lit(Lit::Int(bits as i32));
        let root_bits = a.push_binary(OpKind::BitXor, x_bits, c);
        let root = a.push_unary(OpKind::Float, root_bits);

        let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, 1]))
            .unwrap_or_else(|e| panic!("compile {bits:#010x}: {e:?}"));

        let mut out = [0.0f32; WIDTH];
        let ctx = [core::ptr::null::<f32>(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        for (lane, &got) in out.iter().enumerate() {
            let want = (lane as f32).to_bits() ^ bits;
            assert_eq!(
                got.to_bits(),
                want,
                "constant {bits:#010x} lane {lane}: got {:#010x}, want {want:#010x}",
                got.to_bits()
            );
        }

        if detect() == Isa::Neon {
            let text_bytes: usize = compiled
                .traffic
                .scopes
                .iter()
                .map(|s| s.bytes as usize)
                .sum();
            let words = text_words(&compiled.code.as_bytes()[..text_bytes]);
            assert!(
                words.iter().any(|&w| (w & !RD_MASK) == expected_word),
                "constant {bits:#010x} did not emit expected ModImm {expected_word:#010x}; \
                 words: {words:#010x?}"
            );
            // Only the lattice iota `[0, 1, 2, 3]` may use a pool load; the
            // constant itself must not add a second pool load or pool entry.
            let ldr_q_count = words
                .iter()
                .filter(|&&w| (w & LDR_Q_OP_MASK) == LDR_Q_OP)
                .count();
            assert!(
                ldr_q_count <= 1,
                "constant {bits:#010x} unexpectedly loaded from pool ({ldr_q_count} ldr q): \
                 {words:#010x?}"
            );
        }
    }
}

/// Multi-batch column stores (`STP Q` post-indexed and paired offsets) write
/// every pixel identically to the scalar oracle across widths 1..=64 and
/// non-unit row pitches, leaving sentinel padding untouched.
#[test]
fn multi_batch_stores_preserve_layout_and_emit_stp_on_neon() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let c3 = a.push_const(3.0);
    let c7 = a.push_const(7.0);
    let sy = a.push_binary(OpKind::Mul, y, c7);
    let sx = a.push_binary(OpKind::Mul, x, c3);
    let root = a.push_binary(OpKind::Add, sx, sy);

    const ORIGIN: [f32; 2] = [1.5, -2.0];
    const SENTINEL: u32 = 0xDEAD_BEEF;
    const ROWS: usize = 3;
    const PAD: usize = 5;

    // `stp qt1, qt2, [xn], #imm` (post-index): bits 31..22 == 0xAC80_0000 >> 22.
    const STP_POST_MASK: u32 = 0xFFC0_0000;
    const STP_POST_OP: u32 = 0xAC80_0000;

    let mut saw_stp_post = false;
    for width in [1usize, 3, 4, 7, 8, 12, 15, 16, 20, 32, 33, 64] {
        let compiled = compile(&a, root, LatticeShape::new([width as u32, ROWS as u32]))
            .unwrap_or_else(|e| panic!("compile width={width}: {e:?}"));

        let pitch = width + PAD;
        let mut out = vec![f32::from_bits(SENTINEL); pitch * ROWS];
        let ctx = [core::ptr::null::<f32>(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), pitch) };

        for row in 0..ROWS {
            for col in 0..width {
                let xv = ORIGIN[0] + col as f32;
                let yv = ORIGIN[1] + row as f32;
                let want = xv * 3.0 + yv * 7.0;
                let got = out[row * pitch + col];
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "width={width} row={row} col={col}: got {got}, want {want}"
                );
            }
            for pad in width..pitch {
                assert_eq!(
                    out[row * pitch + pad].to_bits(),
                    SENTINEL,
                    "width={width} row={row} pad={pad} was overwritten"
                );
            }
        }

        if detect() == Isa::Neon && width >= 16 {
            let text_bytes: usize = compiled
                .traffic
                .scopes
                .iter()
                .map(|s| s.bytes as usize)
                .sum();
            let words = text_words(&compiled.code.as_bytes()[..text_bytes]);
            if words.iter().any(|&w| (w & STP_POST_MASK) == STP_POST_OP) {
                saw_stp_post = true;
            }
        }
    }

    if detect() == Isa::Neon {
        assert!(
            saw_stp_post,
            "expected post-indexed STP Q on wide NEON column loops"
        );
    }
}

/// `LaneOp::Uniform` at offset 0, non-zero offset, and page-aligned offset
/// past `MAX_IMM12` (element 4096) all execute bit-exact; on NEON, zero-offset
/// uniforms use `LD1R {Vt.4S}, [Xn]`.
#[test]
fn uniform_offset_zero_and_page_aligned_use_ld1r_and_match_oracle() {
    const ORIGIN: [f32; 2] = [0.5, 1.25];
    const WIDTH: usize = 8;
    const ROWS: usize = 2;
    // `ld1r {vt.4s}, [xn]`: bits 31..10 == 0x4D40_C800 >> 10.
    const LD1R_MASK: u32 = 0xFFFF_FC00;
    const LD1R_OP: u32 = 0x4D40_C800;

    for (target_slot, expect_ld1r) in [(0usize, true), (1, false), (4096, true), (4097, false)] {
        let mut a = ExprArena::new();
        let mut target_id = None;
        for i in 0..=target_slot {
            let id = a.declare_uniform(UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(i as f32),
            });
            if i == target_slot {
                target_id = Some(id);
            }
        }
        let x = a.push_var(0);
        let y = a.push_var(1);
        let u = a.push_uniform(target_id.expect("declared"));
        let sum_xy = a.push_binary(OpKind::Add, x, y);
        let root = a.push_binary(OpKind::Add, sum_xy, u);

        let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]))
            .unwrap_or_else(|e| panic!("compile slot={target_slot}: {e:?}"));

        let block: Vec<f32> = (0..=target_slot)
            .map(|i| (i as f32) * 0.25 + 11.0)
            .collect();
        let mut out = vec![f32::NAN; WIDTH * ROWS];
        let ctx = [block.as_ptr(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        let expected_u = block[target_slot];
        for row in 0..ROWS {
            for col in 0..WIDTH {
                let want = (ORIGIN[0] + col as f32) + (ORIGIN[1] + row as f32) + expected_u;
                assert_eq!(
                    out[row * WIDTH + col].to_bits(),
                    want.to_bits(),
                    "slot={target_slot} row={row} col={col}"
                );
            }
        }

        if detect() == Isa::Neon && expect_ld1r {
            let text_bytes: usize = compiled
                .traffic
                .scopes
                .iter()
                .map(|s| s.bytes as usize)
                .sum();
            let words = text_words(&compiled.code.as_bytes()[..text_bytes]);
            assert!(
                words.iter().any(|&w| (w & LD1R_MASK) == LD1R_OP),
                "slot={target_slot} expected LD1R in NEON text: {words:#010x?}"
            );
        }
    }
}

/// `LaneOp::Broadcast` (`AddLsl2` with `LD1R`) and `LaneOp::Gather`
/// (`LdrSIndexed` with a `ZIP1` tree) execute bit-exact on arbitrary `f32` bit
/// patterns (including negative values, `-0.0`, subnormals, and non-monotonic
/// indices).
#[test]
fn broadcast_and_gather_execute_bit_exact_with_simd_loads_on_neon() {
    const TABLE_LEN: usize = 32;
    const WIDTH: usize = 8;
    const ROWS: usize = 4;
    const ORIGIN: [f32; 2] = [0.0, 0.0];

    let table: Vec<f32> = (0..TABLE_LEN)
        .map(|i| match i {
            0 => -0.0,
            1 => f32::from_bits(0x0000_0007), // subnormal
            2 => f32::from_bits(0x8000_0005), // negative subnormal
            3 => -1234.5,
            _ => {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                sign * ((i as f32) * 13.75 + 0.125)
            }
        })
        .collect();

    // 1. Broadcast: lane-uniform index `Y * 5 + 1` -> AddLsl2 + LD1R on NEON.
    {
        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: TABLE_LEN as u32,
            height: 1,
        });
        let x = a.push_var(0);
        let y = a.push_var(1);
        let zero = a.push_const(0.0);
        let c5 = a.push_const(5.0);
        let c1 = a.push_const(1.0);
        let y5 = a.push_binary(OpKind::Mul, y, c5);
        let idx = a.push_binary(OpKind::Add, y5, c1);
        let sample = a.push_gather(buf_id, idx, zero);
        let root = a.push_binary(OpKind::Add, sample, x);

        let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]))
            .expect("compile broadcast");
        let mut out = vec![f32::NAN; WIDTH * ROWS];
        let ctx = [table.as_ptr(), core::ptr::null(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        for row in 0..ROWS {
            let idx_val = row * 5 + 1;
            for col in 0..WIDTH {
                let want = table[idx_val] + col as f32;
                assert_eq!(
                    out[row * WIDTH + col].to_bits(),
                    want.to_bits(),
                    "broadcast row={row} col={col}"
                );
            }
        }

        if detect() == Isa::Neon {
            const LD1R_MASK: u32 = 0xFFFF_FC00;
            const LD1R_OP: u32 = 0x4D40_C800;
            let text_bytes: usize = compiled
                .traffic
                .scopes
                .iter()
                .map(|s| s.bytes as usize)
                .sum();
            let words = text_words(&compiled.code.as_bytes()[..text_bytes]);
            assert!(
                words.iter().any(|&w| (w & LD1R_MASK) == LD1R_OP),
                "broadcast expected LD1R in NEON text: {words:#010x?}"
            );
        }
    }

    // 1b. Broadcast with exact loop-binder index (`sum_over(0..8, |i| table[i])`):
    //     exercises `scalar_index` exact-index recovery -> `AddLsl2` + `LD1R`.
    {
        use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};

        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: TABLE_LEN as u32,
            height: 1,
        });
        let binder = Binder::from_slot(0).expect("slot 0");
        let i = a.push_var(binder.var());
        let zero = a.push_const(0.0);
        let sample = a.push_gather(buf_id, i, zero);
        let sum = a.push_reduce(
            Fold::new(Monoid::SUM, binder),
            Bound::Lit(0),
            Bound::Lit(8),
            sample,
        );
        let x = a.push_var(0);
        let root = a.push_binary(OpKind::Add, sum, x);

        let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, 1]))
            .expect("compile fold broadcast");
        let mut out = vec![f32::NAN; WIDTH];
        let ctx = [table.as_ptr(), core::ptr::null(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        let expected_sum: f32 = table[0..8].iter().copied().fold(0.0f32, |acc, v| acc + v);
        for (col, &got) in out.iter().enumerate() {
            let want = expected_sum + col as f32;
            assert!(
                (got - want).abs() <= 1e-4,
                "fold broadcast col={col}: got {got}, want {want}"
            );
        }
    }

    // 2. Gather: lane-varying non-contiguous index `((X * 3 + Y * 2) & 31)` ->
    //    4x `ldr s, [base, w_idx, uxtw #2]` + `zip1.4s` + `zip1.2d` on NEON,
    //    with ZERO GP `ldr w` or GP-to-SIMD `ins` round-trips.
    {
        let mut a = ExprArena::new();
        let buf_id = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: TABLE_LEN as u32,
            height: 1,
        });
        let x = a.push_var(0);
        let y = a.push_var(1);
        let zero = a.push_const(0.0);
        let c3 = a.push_const(3.0);
        let c2 = a.push_const(2.0);
        let x3 = a.push_binary(OpKind::Mul, x, c3);
        let y2 = a.push_binary(OpKind::Mul, y, c2);
        let raw_idx = a.push_binary(OpKind::Add, x3, y2);
        let int_idx = a.push_unary(OpKind::TruncToInt, raw_idx);
        let mask31 = a.push_lit(Lit::Int(31));
        let wrapped = a.push_binary(OpKind::BitAnd, int_idx, mask31);
        let idx_f = a.push_unary(OpKind::IntToFloat, wrapped);
        let root = a.push_gather(buf_id, idx_f, zero);

        let compiled = compile(&a, root, LatticeShape::new([WIDTH as u32, ROWS as u32]))
            .expect("compile gather");
        let mut out = vec![f32::NAN; WIDTH * ROWS];
        let ctx = [table.as_ptr(), core::ptr::null(), ORIGIN.as_ptr()];
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };

        for row in 0..ROWS {
            for col in 0..WIDTH {
                let idx_val = (col * 3 + row * 2) & 31;
                let want = table[idx_val];
                assert_eq!(
                    out[row * WIDTH + col].to_bits(),
                    want.to_bits(),
                    "gather row={row} col={col} idx={idx_val}: got {:#010x}, want {:#010x}",
                    out[row * WIDTH + col].to_bits(),
                    want.to_bits()
                );
            }
        }

        if detect() == Isa::Neon {
            const THREE_REG_MASK: u32 = 0x001F_03FF;
            const LDR_S_INDEXED_OP: u32 = 0xBC60_5800;
            const LDR_W_INDEXED_OP: u32 = 0xB860_5800;
            const INS_GP_MASK: u32 = 0xFFE0_FC00;
            const INS_GP_OP: u32 = 0x4E00_1C00;
            const ZIP1_4S_OP: u32 = 0x4E80_3800;
            const ZIP1_2D_OP: u32 = 0x4EC0_3800;

            let text_bytes: usize = compiled
                .traffic
                .scopes
                .iter()
                .map(|s| s.bytes as usize)
                .sum();
            let words = text_words(&compiled.code.as_bytes()[..text_bytes]);

            let ldr_s_count = words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == LDR_S_INDEXED_OP)
                .count();
            let ldr_w_count = words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == LDR_W_INDEXED_OP)
                .count();
            let ins_gp_count = words
                .iter()
                .filter(|&&w| (w & INS_GP_MASK) == INS_GP_OP)
                .count();
            let zip1_s_count = words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == ZIP1_4S_OP)
                .count();
            let zip1_d_count = words
                .iter()
                .filter(|&&w| (w & !THREE_REG_MASK) == ZIP1_2D_OP)
                .count();

            assert!(
                ldr_s_count >= 4,
                "expected >= 4 LdrSIndexed in gather, found {ldr_s_count}: {words:#010x?}"
            );
            assert!(
                zip1_s_count >= 2,
                "expected >= 2 Zip1.4S in gather, found {zip1_s_count}: {words:#010x?}"
            );
            assert!(
                zip1_d_count >= 1,
                "expected >= 1 Zip1.2D in gather, found {zip1_d_count}: {words:#010x?}"
            );
            assert_eq!(
                ldr_w_count, 0,
                "gather must not load float values via GP LDR W: {words:#010x?}"
            );
            assert_eq!(
                ins_gp_count, 0,
                "gather must not insert values from GP registers: {words:#010x?}"
            );
        }
    }
}
