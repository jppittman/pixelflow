# Integer and finite-field arithmetic against f32

Measured 2026-12-22 for [arithmetic is finite](../language/2026-12-22-arithmetic-is-finite.md).

**These are hand-written C++ kernels, not PixelFlow's output.** They show what the
operations can reach. The benchmark sources were scratch files and are not in the
repository, so these numbers cannot be rerun from it. Treat them as the reason to build
the primitives, and measure the emitted code before claiming a speedup.

**Host:** one pinned core of a shared 4-core Xeon VM with AVX-512 (F, BW, DQ, VL, VBMI,
VNNI) and GFNI. Runs drifted by up to 1.5x, so compare within a table and not between
them. Every kernel matched a scalar reference before timing: all 65,536 field products,
all 256 inverses, all 65,536 byte pairs, and extreme patterns for the dot products.

## Matrix times vector, 256×256, ns per element

| Kernel | AVX-512 | AVX2 |
|---|---:|---:|
| `f32` with FMA | 0.0294 | 0.0341 |
| `u8`·`i8` with VNNI | 0.0075 | 0.0085 (256-bit) |
| `u8`·`i8` exact, without VNNI | 0.0163 | 0.0224 |
| `u8`·`i8` where the `u8` is at most 127 | – | 0.0116 |
| GF(2⁸), stored matrix, GFNI | 0.0076 | 0.0093 (256-bit) |
| GF(2⁸), stored matrix, nibble tables | 0.0168 | 0.0225 |
| GF(2⁸), both operands varying, no GFNI | – | 0.164 |
| GF(2⁸), Cauchy matrix generated while evaluating | 0.0082 | 0.0581 |

- **Packing is the gain.** With one byte per 32-bit lane, integers (0.035 to 0.046) and
  field products (0.033) are no faster than `f32`.
- **Generating a Cauchy matrix costs 8% more than reading one**, given GFNI. Without
  GFNI, on AVX2, it costs 2.6 times as much as reading one.
- **Without GFNI, hold one operand fixed** across the lanes. That is 7 times faster than
  multiplying two varying values.
- **Changing polynomial from 0x11B to 0x11D is free** when an affine step is already
  there to absorb it.

## Packed RGBA8, 16K pixels, 512-bit, ns per pixel

| Operation | `f32` | Integer, exact |
|---|---:|---:|
| Constant gain | 0.252 | 0.108 |
| Product of two varying colours, `round(a·b/255)` | 0.435 | 0.157 |

## A function of one byte, applied to every pixel

Replacing each byte `x` by `f(x)`, as a tone curve or a multiply by a known coefficient
does. AVX-512, ns per pixel, medians of one run. "RGB" keeps alpha, so it computes four
bytes and discards one. "All four" is the bare operation.

| Method | Which `f` | RGB, 2K px | All four, 2K px | RGB, 16K px | All four, 16K px |
|---|---|---:|---:|---:|---:|
| Copy, the memory floor | none | 0.020 | – | 0.088 | – |
| One GFNI instruction | affine over GF(2) | 0.029 | 0.029 | 0.092 | 0.091 |
| Two nibble lookups, `VPERMB` (VBMI) | `hi[x>>4] ^ lo[x&15]` | 0.067 | 0.053 | 0.102 | 0.093 |
| Two nibble lookups, `VPSHUFB` | `hi[x>>4] ^ lo[x&15]` | 0.081 | 0.067 | 0.107 | 0.096 |
| Full table, two `VPERMI2B` (VBMI) | any | 0.097 | 0.087 | 0.105 | 0.104 |
| Full table, `VPERMI2W` (BW) | any | 0.272 | 0.258 | 0.281 | 0.266 |
| Full table, gathers | any | 0.490 | – | 0.516 | – |

- **With VBMI, an arbitrary table costs about as much as a nibble split**, 1.2 to 1.3
  times in cache. A gamma curve needs no approximation there.
- **The data is dense.** Each step looks up both nibbles of all 64 bytes, 128 lookups for
  16 pixels. **The `VPSHUFB` tables are not:** the instruction reads 16 entries per
  128-bit lane, so the same 16 bytes are stored four times in the register. `VPERMI2B`
  indexes across the whole register and holds 128 distinct entries in two of them.
- At 16K pixels the fast methods sit near the memory floor, and at a million they are
  indistinguishable. Compare them at 2K.

**Negative results.**
- Factoring a byte table over GF(2) stops paying at about rank 6, and sooner with VBMI.
  Gamma curves have rank 13 or 14, so they need the full table.
- Only 7 of the 256 constant gains split into two nibble tables joined by XOR. Gains want
  the rounding 16-bit multiply.

## OR of ANDs: which layout

A 512×512 bit matrix times one vector, AVX-512, ns, medians of one run. "Set" is the
average number of ones in each row and in the vector. All forms matched a scalar
reference.

| Layout | 2 set | 16 set | 128 set | 256 set |
|---|---:|---:|---:|---:|
| Rows: AND with the vector, test for nonzero | 143 | 136 | 136 | 138 |
| Columns: OR together those the vector selects | 6 | 12 | 77 | 173 |
| Nibble tables of whole columns, 128 KB | 111 | 103 | 56 | 55 |

- The tables take 4 times the space of the bits and took 9 to 82 µs to build, so they pay
  only for a dense matrix reused more than about a hundred times.
- **GFNI's product is not the OR form, transposed or not.** It computes parity, and
  differed from OR on 68% of 512,000 random 8×8 cases. It does transpose an 8×8 block in
  one instruction, which is what makes switching layouts cheap.
- For one 8×8 matrix applied to many bytes, two nibble lookups joined by OR took 15.8 ns
  per KB, against 71 for row tests and 5.9 for GFNI's XOR product.

## PixelFlow's own 8×8 bit matrix products

Unlike the tables above, this is **emitted code**, and it can be rerun:
`pixelflow-core/examples/bit_matrix_products.rs`, once per `PIXELFLOW_ISA` target. Each
kernel is checked against scalar Rust before it is timed.

**Host:** one pinned core of a shared 4-vCPU Xeon VM at 2.30 GHz (family 6, model 167,
AVX-512 and GFNI), with other work running. Nanoseconds per 1,000 products, a product being
the four bytes of one 32-bit lane. Each entry is the lowest of four runs, a run being the
median of 41 samples. Runs of the expansion drifted by up to 1.7x, runs of the other forms by up to
1.5x and mostly under 1.1x. "No product" is the same kernel with the
products left out, and is included in every row but the one per term.

| XOR of ANDs, one matrix per | AVX2 expansion | AVX2 GFNI | AVX-512 expansion | AVX-512 GFNI |
|---|---:|---:|---:|---:|
| (no product) | 86 | 86 | 56 | 56 |
| call | 694 | 162 | 500 | 102 |
| lattice row | 665 | 163 | 567 | 103 |
| term of a fold | 454 | 43 | 399 | 30 |
| lane | 670 | 255 | 532 | 193 |

| OR of ANDs, one matrix per | AVX2 expansion | AVX2 tables | AVX-512 expansion | AVX-512 tables |
|---|---:|---:|---:|---:|
| (no product) | 86 | 86 | 56 | 56 |
| call | 586 | 156 | 499 | 112 |
| lattice row | 595 | 160 | 513 | 119 |
| term of a fold | 467 | 98 | 399 | 81 |
| lane | 671 | – | 532 | – |

The expansion column of the OR table is the commit before the tables, `7cd6b324`.

- **GFNI is 7.5 to 11 times the expansion's speed with the overhead taken off** where the
  lanes share a matrix, and 10 to 13 times in a fold whose matrix changes every term, where
  the conversion to the instruction's layout is paid every term too.
- **A matrix per lane still gains 3.4 times.** A quadword holds one matrix, so that form does
  two products and keeps half of each. It is kept on this evidence.
- **The OR form gets two byte shuffles**, not GFNI: each half of a matrix is a table of the
  ors of its four columns. That needs only what the tiers guarantee, so linked code has it.

**Negative results.**
- The tables read one matrix per batch, so an OR product with a matrix per lane is still the
  expansion and gains nothing.
- **GFNI does nothing for the OR form.** With it on and off the OR numbers agree within the
  noise, as they should: the emitted code is the same.
- **Without GFNI the XOR form is still the expansion**, about 4 to 5 times slower than the
  OR tables on the same machine. The same tables joined by XOR would serve it. Not built.
- Linked code uses the expansion for the XOR form on every host.

## PixelFlow's own bit count

**Emitted code**, and it can be rerun: `pixelflow-core/examples/bit_counts.rs`, once per
`PIXELFLOW_ISA` target. Each kernel is checked against scalar Rust before it is timed.

**Host (2026-12-23):** one pinned core of a shared 4-vCPU Xeon VM at 2.10 GHz (family 6, model
207, AVX-512, GFNI and VPOPCNTDQ). It is not the host of the tables above. Nanoseconds per 1,000
counts, a count being one 32-bit lane. Each entry is the lowest of six runs, a run being the
median of 41 samples. The highest run was up to 1.6x the lowest. "Before" is commit `6c412f7e`
with this example added, where no x86 target had an instruction for it.

| Kernel | AVX2, before and after | AVX-512, before | AVX-512 with VPOPCNTDQ |
|---|---:|---:|---:|
| 16 shifts of a word, summed without counting | 102 | 60 | 60 |
| 16 shifts of a word, each counted, summed | 315 | 213 | 70 |
| a fold of 64 words xor another, not counted | 46 | 29 | 32 |
| the same fold, counting each (Hamming distance) | 255 | 171 | 39 |

- **`vpopcntd` makes the summed counts 3.0 times faster and the Hamming fold 4.4 times.** What
  the counts add over the same kernel without them falls from about 150 to about 10. That
  remainder is near the noise, so do not quote its ratio.

**Negative results.**
- The AVX2 tier gains nothing. The 256-bit instruction needs AVX512VL.
- AVX-512 without VPOPCNTDQ is unchanged within the noise, and linked code, which is emitted for
  a tier's guarantee, still uses the expansion on every x86 host.

## PixelFlow at the same commit

A 256×256 `f32` matrix times vector through `Kernel::sum_over` takes about 0.27 ns per
element at the AVX-512 tier, because each table read is a gather. That is about 9 times
the hand-written `f32` kernel. New arithmetic alone will not close that gap for a stored
matrix.

## Laws, all 16,777,216 byte triples

| Law | Failures, wrapping | Failures, saturating unsigned |
|---|---:|---:|
| `max(a,b)+c = max(a+c, b+c)` | 5,592,320 | 0 |
| `min(a,b)+c = min(a+c, b+c)` | 5,592,320 | 0 |
| `max(a,b)·c = max(a·c, b·c)` | 8,160,512 | 0 |
| `min(a,b)·c = min(a·c, b·c)` | 8,160,512 | 0 |
| `+` associative, `·` associative, `·` over `+` | 0 | 0 |

Signed saturating addition fails associativity on 4,177,792 triples.

Coding a level as a power of a generator of GF(2⁸) turns multiplication into a field
product, with no mismatch over all 65,025 pairs when exponents are taken mod 255. In
32,385 of those pairs the exponent wraps, so an encoding of brightness has to clamp.
