# The program states its requirement, and each target chooses the representation

**Status:** `Plan of record` for §0 (JP, 2026-12-22). Sections 5 through 9 describe bounded entries and target pricing.
Propagating a requirement through arbitrary consumers remains open.
**Created:** 2026-12-22.
**Builds on:** [arithmetic is finite](2026-12-22-arithmetic-is-finite.md) and
[expression cost is a matrix](../compiler/2026-12-22-expression-cost-is-a-matrix.md).

## 0. The rulings

From JP, 2026-12-22. Words in quotation marks are JP's.

1. **`f32` leaves the front end.** *"There's gonna be pixelflow front end work that removes
   f32s. Programs are gonna specify their requirements, we're gonna model everything in its
   normal form and f32 is a representation we might pick on the backend based on the cost
   model."*
2. **`IAdd` is a low-level choice.** The application gives a value's range. Whether `IAdd`
   computes with it depends on the target and on cost, including what packing gains. This
   is a direction, in summary and not in JP's words. Exactly where the choice is made is
   open.
3. **Every platform's cost matrix has the same shape.** *"different platforms drivers are
   gonna emit cost matricies that are the same shape."*

## 1. What a program means

A program means an **exact function** and a **requirement**: the range of each input, and
the error allowed in each output. `+` is exact addition. It has no width and cannot wrap.

This makes the ordinary laws true. Regrouping a sum is an equality, not a tolerated
change, and NaN is not a value: an input outside its range breaks the contract.

## 2. Worked example: a value from 1 to 3 billion

Let `foo` be an integer in `1..=3_000_000_000`, needed exactly.

| Representation | Holds `foo`? |
|---|---|
| `f32` | No. It holds every integer only up to 2²⁴ = 16,777,216. |
| signed 32-bit | No. It stops at 2,147,483,647. |
| unsigned 32-bit | Yes. It stops at 4,294,967,295. |

`foo + foo` reaches 6 billion, so `IAdd`, which adds mod 2³², can wrap. It is still a
legal choice when the consumer needs only the low 32 bits, or when later steps bring the
result back into range: arithmetic mod 2³² then gives the exact answer. Otherwise the sum
needs a wider lane or two words.

The range therefore decides which representations are **legal**. The cost model picks
among the legal ones.

## 3. Where the choice is made (proposed)

| Layer | Knows |
|---|---|
| Front end | the exact function, the ranges, the allowed error |
| E-graph | exact equalities between exact expressions |
| Extraction, for one target | which representation holds each value, and which operation computes it |
| Emitter | the bytes that encode the chosen operation |

The proposal is to choose in extraction for one target, not in the emitter. The emitter
sees one operation at a time, and packing is decided across a loop. Going from 32-bit to
8-bit lanes gives four times the values per register only if the neighbouring operations
go narrow as well. Otherwise the conversions spend the gain.

Three rules follow.

- **Only exact equalities enter the e-graph.** "Close enough" does not chain: `a ≈ b` and
  `b ≈ c` do not give `a ≈ c`, so merging on tolerance lets error grow without limit.
- **Error is a limit, not a price.** The same rounding can be harmless in one place and
  grow under a later division, so it depends on the value ranges and the consumers. A
  candidate that exceeds the allowed error is illegal, however cheap.
- **Normal form is local.** A finite function has a normal form that can be exponentially
  large, and equality of real expressions with `sin`, `exp` and `abs` is undecidable in
  general. The program stays factored. Only small pieces are normalized: polynomials,
  affine parts, functions of a few bits.

## 4. One shape for every platform's cost matrix

Each platform's driver emits its matrix with **the same columns, in the same order and
the same units**. The numbers differ. One evaluator then scores AVX2, AVX-512, NEON, WGSL
and Metal, and a set of learned weights can be compared or replayed across them.

Two things keep the shape shared. Both are this design's reading of ruling 3.

- **A choice that a target lacks is marked illegal.** It keeps its place, and never appears
  as a zero. A zero price reads as "free" and would win.
- **A target's special abilities change numbers, not columns.** The columns name what is
  counted, never an instruction. GFNI makes a bit-matrix product cheap on one machine. It
  does not add a GFNI column.

To price a representation, the matrix has to count:

- each operation at each lane width;
- each conversion between two representations;
- how many values fit in a register, which sets the visits for the whole loop;
- loads and stores, which shrink with the width.

Packing pays differently by platform. AVX-512 has byte lanes. WGSL's basic numbers are
32-bit, and it offers only a few packed-byte operations.

## 5. Bounded shader entries

The [front end](../../pixelflow-compiler/src/parser/requirement.rs) accepts
input intervals and a rational upper bound on absolute error. A shader
can declare the bound even when the coordinates supply all its inputs.

```rust
kernel! {
    pub fn coverage() -> Real where abs_error <= 1 / 510 {
        let t = X.clamp(0, 1);
        t * t * (3 - 2 * t)
    }
}
```

[Unit::smooth_coverage](../../pixelflow-graphics/src/unit.rs) exposes this
transfer for display coverage. The contract grants half an eight-bit step
at the scalar result. Truncation can move a packed byte by one at a threshold.
A subsequent gain can amplify the error. Differentiate before the transfer.
Use the existing `Unit::smooth` for a continuous intermediate. Unannotated
shaders retain their original arithmetic.

The [selector](../../pixelflow-search/src/representation.rs) certifies
direct binary32 leaves and simple operations, and signed fixed-point
candidates with and without intermediate rescaling. It bounds magnitudes
before multiplying. A narrower result cannot rescue an overflowing product.
If a product has half-unit error bound E, discarding d fractional bits
by an arithmetic right shift gives the new half-unit bound

```text
ceil((E + 2 × (2^d − 1)) / 2^d)
```

This accounts for negative values rounding toward minus infinity. After
propagating every bound, including conversion back to the field ABI,
the selector rejects candidates that exceed the entry budget. It reports
a compile error if none survive. [Binding checks](../../pixelflow-compiler/tests/requirements.rs)
apply to both initial values and later updates.

[Word projections](../../pixelflow-search/src/representation/projection.rs)
compose linear maps on bits by the [packed GF(2) product](../../pixelflow-search/src/contraction/rows/panel.rs)
at compile time. A column is the image of one input bit. Equality on all
32 columns proves equality for these linear maps. Shifts, constant masks
and multiplication by a power of two qualify. General products still use
integer arithmetic with carries. The projected DAG competes with the
original under the same prices and the same error certificate. No matrix
is allocated per pixel.

CPU frame planning can also [derive a transfer table from the error bound](../compiler/2026-12-25-bounded-transfer-tables.md).
The precision sweep prices its storage and read operations alongside the
direct implementations. Every alternative has its own error certificate.

## 6. Open

- The scalar contract ends at the entry result. Propagating a display
  budget through several fields, packing and named calls remains open.
- The narrow NEON implementation covers lane-local unsigned regions. Nested
  reductions and layouts with a column as the outer loop need separate proofs.
- A direct clamp supplies coordinate bounds. A general range analysis
  would admit more functions and prove tighter error intervals.

## 7. A conversion the consumer can absorb

A bounded field can cross an ordinary call as `IntToFloat(z) * 2^-p`.
For positive integer maximum M, a quantizing reader truncates after scaling
by M and clamping to [0,M]. The [runtime graph](../../pixelflow-search/src/runtime/alternatives/fixed.rs)
also admits
`(clamp(z, 0, 2^p) * M) >> p` when M × 2^p ≤ 2²⁴.
In range, every product is an exactly representable integer and the
power-of-two scale is exact. Outside the range monotonic conversion
saturates to the same endpoint. A reader using the original value still
has that value. This equality costs no additional error.

The [call matrix](../../pixelflow-search/src/runtime/tiles/cache_cost.rs)
includes `result_conversion`. Charging the price of a visible conversion
to both sides of admission prevents an expensive conversion alone from
hiding its own elimination. This estimates an opportunity. Only extraction
can decide whether the consumer actually benefits, including the price of
other readers. The proof is local to the conversion. It does not certify
other floating-point evaluations of the bounded field.

## 8. When the target chooses

[Macro expansion](../../pixelflow-compiler/src/emit/host.rs) calls
`representation::defer` to record certified alternatives in a precision node.
An error certificate can authorize two distinct answers. It cannot justify
an e-class union between them. [Row search](../../pixelflow-search/src/runtime/precision.rs)
prices each legal implementation in its consumer, including work shared
with other readers, retained calls and any conversions still needed.

For eligible NEON rows the [layout search](../../pixelflow-codegen/src/program/half.rs)
also prices eight halfwords against two groups of four words. A
[register map](../../pixelflow-codegen/src/packed/register_map.rs) specifies
which input bit supplies each output bit, or zero. The packed GF(2) program
computes selectors once. Native shuffles and byte lookups compete under
[the routing row](../compiler/2026-12-22-search-decision-matrices.md#tune-by-row-and-column).
Changing that row can change the emitted instructions without changing the
selected arithmetic. The [coverage tests](../../pixelflow-graphics/tests/coverage_contract.rs)
exercise price reversal and every Q14 input from zero through one.

## 9. A fixed sampling grid can remove coordinate conversions

A kernel can describe the same coverage curve at many origins.
[PlaneRegion::compile](../../pixelflow-core/src/lattice/manifold.rs)
binds one extent and origin to a native entry. For example, on a grid of
pixel centers the expression `X / 2048 + Y / 1024` in Q14 units has
initial value 12, horizontal increment 8 and vertical increment 16.
Moving across a group of eight pixels adds 64. The same entry would
start at zero on an integer grid, so the origin travels with the code.

The [index interpreter](../../pixelflow-search/src/representation/indices.rs)
propagates exact affine coefficients on each binder's range. Intermediate
rounding, overflow or nonlinear terms prevent this proof. A certificate
for the coverage function alone cannot justify rounding the coordinates.
The [induction planner](../../pixelflow-codegen/src/program/half/induction.rs)
uses the register map's sample order and the existing extraction prices.
A consumer that still needs a word must have its value restored.

This choice is limited to complete NEON groups in a two-sweep plane.
The ordinary implementation remains available for every origin. A
[bound grid entry](../../pixelflow-codegen/src/jit_cache.rs) supplies its
own origin to both implementations and stays out of the general image
cache. Callers may keep that entry while its grid is unchanged.
