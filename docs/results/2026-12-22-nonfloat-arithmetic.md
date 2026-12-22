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

An arbitrary 256-entry table costs 0.273 with `VPERMI2W` and 0.512 with gathers. Two
nibble lookups cost 0.104 and one GFNI instruction 0.089, against 0.087 for a plain copy.
At a million pixels memory dominates, and those last three are indistinguishable.

**Negative results.**
- Factoring a byte table over GF(2) stops paying at about rank 6. Gamma curves have rank
  13 or 14, so they need the full table.
- Only 7 of the 256 constant gains split into two nibble tables joined by XOR. Gains want
  the rounding 16-bit multiply.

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
