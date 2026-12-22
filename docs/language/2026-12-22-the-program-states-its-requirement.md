# The program states its requirement, and each target chooses the representation

**Status:** `Plan of record` for §0 (JP, 2026-12-22). The rest is a design that follows
from it and is unbuilt.
**Created:** 2026-12-22.
**Verified against:** `3d3774394a328c4707a0b41acd40ac8d9eedf228`.
**Builds on:** [arithmetic is finite](2026-12-22-arithmetic-is-finite.md) and
[expression cost is a matrix](../compiler/2026-12-22-expression-cost-is-a-matrix.md).

## 0. The rulings

Quoted from JP, 2026-12-22.

1. **`f32` leaves the front end.** *"There's gonna be pixelflow front end work that removes
   f32s. Programs are gonna specify their requirements, we're gonna model everything in its
   normal form and f32 is a representation we might pick on the backend based on the cost
   model."*
2. **`IAdd` is a low-level choice.** *"IADD should be really low level. because like, the
   application is going to say foo is a value between 1 and 3 billion, and we might pick
   iadd in the like emitter. But its gonna depend on are we in the gpu, etc. And the cost
   model will know how much we gain from packing vs how much iadd costs, etc."*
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

## 3. Where the choice is made

| Layer | Knows |
|---|---|
| Front end | the exact function, the ranges, the allowed error |
| E-graph | exact equalities between exact expressions |
| Extraction, for one target | which representation holds each value, and which operation computes it |
| Emitter | the bytes that encode the chosen operation |

Ruling 2 says "in the like emitter". This design puts the choice one step earlier, in
extraction for that target, because the emitter sees one operation at a time and packing
is decided across a loop. Going from 32-bit to 8-bit lanes gives four times the values per
register only if the neighbouring operations go narrow as well. Otherwise the conversions
spend the gain.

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

## 5. What exists today

- `OpKind::IAdd` is in the shared IR, and the word operations in
  [arithmetic is finite, §4](2026-12-22-arithmetic-is-finite.md#4-the-primitives) join it.
  That is higher than ruling 2 wants. No exact `+` exists above them yet. When one does,
  they become the choices beneath it. Their encodings and tests carry over.
- A kernel's `+` means `f32` addition, so `f32` is the meaning and not yet a choice.
- Extraction prices operations with one table, `CostModel::latency_prior()`, measured on
  one NEON machine. No table is per target and none has a lane width.
- The [decision matrix](../../pixelflow-search/src/runtime/tiles/cache_cost.rs) already
  has named, ordered `COLUMNS`, with weights in the same order. It covers caching
  decisions, not representations. It is the pattern to extend.

**Migration can be gradual.** An existing kernel's requirement is "what `f32` gives". It is
loosened one kernel at a time, as someone states what that kernel really needs.

## 6. Open

- How a program writes a range and an allowed error.
- Whether allowed error is a limit on each output, or a budget the scheduler divides among
  steps. [Arithmetic is finite, §3](2026-12-22-arithmetic-is-finite.md#3-rounding-is-a-step-not-a-property-of-equality)
  leaves this open too.
- How ranges are found for intermediate values, and how tight they must be to be useful.
- What happens at run time when an input breaks its contract.
- The exact list of columns.
