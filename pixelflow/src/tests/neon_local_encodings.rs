//! End-to-end execution parity and emitted-code checks for NEON local
//! instruction encodings:
//! 1. `MOVI`/`MVNI` modified-immediate splats (zero-memory rematerializable).
//!
//! Executes live on any host ISA (`x86_64` or `aarch64`) against an independent
//! Rust oracle; NEON-specific machine-word assertions compile explicitly for
//! NEON on every host.

use crate::codegen::aot;
use crate::codegen::lattice::compile;
use crate::codegen::linker::IsaTag;
use crate::ir::arena::ExprArena;
use crate::ir::{Kernel, LatticeShape, Lit, OpKind};

fn neon_text_words(arena: &ExprArena, root: crate::ir::ExprId, shape: LatticeShape) -> Vec<u32> {
    let kernel = Kernel::from_parts(arena.clone(), root);
    let artifact = aot::compile(&kernel, shape.extent()).expect("aot neon");
    let code = artifact.tier_bytes(IsaTag::Neon).expect("neon tier");
    let (chunks, rest) = code.as_chunks::<4>();
    assert!(rest.is_empty(), "AArch64 text is 4-byte aligned");
    let words: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();
    let end = words
        .iter()
        .rposition(|&w| w == 0xD65F_03C0)
        .expect("AArch64 RET")
        + 1;
    words[..end].to_vec()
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
        unsafe { compiled.code.call(ctx.as_ptr(), out.as_mut_ptr()) };

        for (lane, &got) in out.iter().enumerate() {
            let want = (lane as f32).to_bits() ^ bits;
            assert_eq!(
                got.to_bits(),
                want,
                "constant {bits:#010x} lane {lane}: got {:#010x}, want {want:#010x}",
                got.to_bits()
            );
        }

        {
            let words = neon_text_words(&a, root, LatticeShape::new([WIDTH as u32, 1]));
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
