//! Bytes through tables: multiply bytes by coefficients in GF(2⁸), and count
//! the bits of the products.
//!
//! A product `c·x` in GF(2⁸) is linear in `x`, so it splits by nibble:
//! `c·x = c·(x & 15) ⊕ c·(x & 0xf0)`, each half a sixteen-entry table. Two
//! rows per coefficient hold those tables, and [`WordParam::lookup`] maps
//! every byte of a word through one row at once. The tables are a bound
//! argument: the coefficients change without a recompile.
//!
//! `cargo run -p pixelflow-core --example byte_tables`

use pixelflow_core::{IndexRange, Kernel, Lattice, Manifold, Word, WordParam, WordValues};

/// `a·b` in GF(2⁸) under the AES polynomial, by shift and add.
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0;
    while b != 0 {
        if b & 1 != 0 {
            product ^= a;
        }
        let carry = a & 0x80 != 0;
        a <<= 1;
        if carry {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    product
}

/// The two lookup rows for coefficient `c`: products with the low nibbles,
/// then with the high ones, each sixteen bytes as four words.
fn rows_for(c: u8) -> [u32; 8] {
    let mut rows = [0; 8];
    for n in 0..16u8 {
        let (word, shift) = (usize::from(n / 4), 8 * u32::from(n % 4));
        rows[word] |= u32::from(gf_mul(c, n)) << shift;
        rows[4 + word] |= u32::from(gf_mul(c, n << 4)) << shift;
    }
    rows
}

const COEFFICIENTS: usize = 3;
const WORDS: usize = 4;

fn main() {
    // Sixteen data bytes, four to a word.
    let data: [u32; WORDS] = [0x0302_0100, 0x8040_2010, 0xfffe_fdfc, 0x1b2b_3b4b];
    let input = WordParam::new([WORDS as u32, 1]);
    let tables = WordParam::new([4, 2 * COEFFICIENTS as u32]);

    // Row y of the lattice multiplies by coefficient y; column x is a word.
    let x = input.at(&Kernel::x(), &Kernel::constant(0.0));
    let low = Kernel::y().floor().mul(&Kernel::constant(2.0));
    let high = low.add(&Kernel::constant(1.0));
    let product: Kernel<Word> = tables
        .lookup(&low, &x)
        .xor(&tables.lookup(&high, &x.shr(4)));
    let bits = product.popcount();

    let products = Manifold::compile(
        &input.capture(product.into_kernel(), &data),
        [WORDS as u32, COEFFICIENTS as u32],
    );
    let counts = Manifold::compile(
        &input.capture(bits.bits().into_kernel(), &data),
        [WORDS as u32, COEFFICIENTS as u32],
    );

    let mut values = WordValues::new(&[0; 8 * COEFFICIENTS]);
    for coefficients in [[1u8, 2, 3], [0x53, 0xca, 0x1b]] {
        for (k, &c) in coefficients.iter().enumerate() {
            for (j, word) in rows_for(c).into_iter().enumerate() {
                values.set(8 * k + j, word);
            }
        }
        let collapse = |manifold: &Manifold| {
            let bound = manifold.with_inputs(&[tables.snapshot(&values)]);
            let mut out = [0u32; WORDS * COEFFICIENTS];
            Lattice::from_buffer(IndexRange::new(0, 0, WORDS, COEFFICIENTS), &mut out)
                .collapse(&bound);
            out
        };
        let (got, counted) = (collapse(&products), collapse(&counts));
        for (k, &c) in coefficients.iter().enumerate() {
            let row = &got[WORDS * k..WORDS * (k + 1)];
            println!(
                "{c:#04x} · data = {row:08x?}, bits set per word {:?}",
                &counted[WORDS * k..WORDS * (k + 1)]
            );
            for (j, &word) in row.iter().enumerate() {
                for byte in 0..4 {
                    let x = (data[j] >> (8 * byte)) as u8;
                    assert_eq!((word >> (8 * byte)) as u8, gf_mul(c, x));
                }
                assert_eq!(counted[WORDS * k + j], word.count_ones());
            }
        }
    }
}
