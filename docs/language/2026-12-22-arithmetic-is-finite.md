# Arithmetic is finite, and the type names the algebra

**Status:** `Plan of record` (JP, 2026-12-22).
**Created:** 2026-12-22.
**Verified against:** `3d3774394a328c4707a0b41acd40ac8d9eedf228`. None of the operations
in §4 exist at that commit.
**Builds on:** [the arena is typed](2026-10-17-the-arena-is-typed.md) (the `Int` sort),
[expression cost is a matrix](../compiler/2026-12-22-expression-cost-is-a-matrix.md) (the
first consumer) and [a bound is a value](2026-10-20-a-bound-is-a-value.md).
**Evidence:** [the measurements](../results/2026-12-22-nonfloat-arithmetic.md).

## 0. The rulings

Settled by JP on 2026-12-22. They are quoted so that nobody has to argue them again. A
change that relies on them cites this section. A change that contradicts one needs a new
ruling from JP.

1. **The primitives get built.** *"It's about doing machine learning on non-floats. [...]
   Think stockfish. It's gonna run on ints and finite fields, using cauchy at eval
   time."*
2. **One engine serves pixels, training and the compiler.** *"It's gonna do both with the
   same engine, where appropriate, using the same primitives and cost model."*
3. **`f32` is a choice, not the default.** *"Floats might not necessarily stay for pixels
   and geometry. [...] The compiler will be free to pick either."*
4. **The compiler's own evaluation is bits and small integers.** *"[...] the plan is for most
   of the compiler stuff to be bit matrix work. There's no reason for the compiler to
   think in 32-bit floating point."*
5. **The first consumer is the cost matrix, at run time.** *"Every decision in the
   eGraph is going to go through the same like linear and matrix algebra. [...] we're
   going to allow loop dimensions to vary based on uniforms, and we're going to run this
   in order to determine, I guess what Halide would call the schedule at runtime per set
   of dimension sizes."*
6. **Start from what the machine computes.** *"We're doing math that's in line with how
   the machine works. Not like trying to use the machine to approximate like infinite
   things."*
7. **Primitives stay low level, and the cost model chooses among them.** *"Don't worry
   about constant baking in the JIT. [...] I want lower level stuff. [...] The cost model
   is going to figure all of that out."*
8. **Values stay in 32-bit lanes, and a result is one vector register wide.** *"You might
   not need 64-bit slots for everything. [...] The output result is going to be the size
   of the vector register, since it's going to be there anyway."*

## 1. The claim

A register holds finitely many bits, so all of its arithmetic is finite. `f32` presents
finite arithmetic as if it were the real line, and the price is its laws: addition is not
associative and multiplication does not distribute over it. An e-graph is a machine for
applying laws. Over an algebra whose laws hold exactly, its rewrites are equalities. Over
`f32` the same rewrites are justified only by the tolerance in the
[as-if contract](../DENOTATION.md#8-the-optimizer-and-the-as-if-contract).

So the same 32 bits carry several exact algebras, and **the type says which one**. The
compiler may use every law that algebra has and none that it lacks.

## 2. The algebras

| Bits read as | Structure | Division | Use it for |
|---|---|---|---|
| Bits with XOR and AND | GF(2), a field | trivial | Boolean networks, elimination, rank |
| Bits with OR and AND | Boolean semiring | none | dependency, reachability, liveness, legality |
| Bytes | GF(2⁸), a field | by any nonzero byte | exact linear algebra, Cauchy matrices |
| Integers mod 2ⁿ | commutative ring | by odd values only | dot products, accumulators, fixed point |
| Unsigned integers, saturating | commutative semiring for `+` and `·`; `min` and `max` distribute | none, and no subtraction | costs, light that clips at white |
| `f32` | not a ring | approximate | whatever the cost model still finds it best for |

Six facts decide which row a computation belongs in. Each is easy to get wrong.

- **Finite does not mean field.** In integers mod 2³², `2 · 2³¹ = 0`, so 2 has no inverse.
  Elimination divides by its pivots, so it runs in a field. An even pivot in the integer
  ring needs a different algorithm.
- **Reachability is OR of ANDs, never XOR of ANDs.** Under XOR, two paths from `x` to `y`
  cancel, and the compiler concludes that `y` does not depend on `x`. That is a silent
  miscompile. GFNI's matrix instruction computes the XOR form only. A pair of nibble
  lookups computes either, because only the combining step changes.
- **`max` needs an order, and wrapping arithmetic does not respect one.**
  `max(a,b)+c = max(a+c, b+c)` fails for a third of all byte triples when addition wraps
  and for none when unsigned addition saturates. Costs therefore saturate: overflow then
  means "too expensive" and never wraps round to cheap. *Signed* saturating addition is
  not a way out, because it is not associative.
- **A field has no order that its operations respect.** Field values cannot rank costs.
  They can decide exact questions such as rank and independence.
- **A field product is not an integer product.** In GF(2⁸) mod 0x11B, `2 · 128` is 27.
  Types keep the two apart, because confusing them yields plausible values.
- **Changing the polynomial does not change the algebra.** Every GF(2⁸) is the same field
  with its bytes relabelled. The freedom is in how a quantity is *encoded*.

Every function on 32-bit words is a polynomial over GF(2³²), `iadd` and `fmul` included.
In that sense each arithmetic instruction is a hardware-accelerated special case of one
general algebra. This gives every operation an exact meaning. It does not make integer
`+` into field `+`: a carry chain is not linear over GF(2).

## 3. Rounding is a step, not a property of equality

Inside an exact algebra, equal means equal. A value is approximated only where it changes
representation, and that conversion is an explicit step.

- **The target is an error of at most 1 in each 8-bit output channel**, for the finished
  output. A step before a steep curve must do better, because the curve multiplies its
  error. sRGB encoding has a slope of about 13 near black.
- **In the exact algebras, two forms that differ by a tolerance do not share an e-class.**
  If A is within 1 of B
  and B within 1 of C, then A and C can differ by 2. They are separate candidates, each
  carrying its error. The existing `f32` rules keep their standing under the as-if
  contract; this ruling does not remove them.
- **Open:** whether rounding and permitted error become part of the schedule. The
  proposal is that error is another feature of a candidate, with a limit in place of a
  price. JP: *"maybe the rounding and the allowed error becomes part of the schedule."*
- **Open:** the front end's contracts for precision and input domains, which JP describes
  as "Ada-like". The primitives are total and exact so that contracts can rest on them.
  The direction is settled: [the program states its
  requirement](2026-12-22-the-program-states-its-requirement.md), and these primitives are
  the low-level choices beneath it.

## 4. The primitives

**Shape.** An operation takes and returns 32-bit lanes, and byte operations treat a lane
as four packed bytes. The packing is the speedup: one byte per lane is no faster than
`f32`. A matrix product stays a fold over a shared index, as
[DENOTATION §11](../DENOTATION.md#11-not-concepts) already says, so that factorization and
the cost matrix can see inside it.

**The function is an operand.** Tables and matrices are data that training replaces at
every step, without a recompile. A constant is an operand that happens not to change.

**A matrix means its bits. How they are stored is the backend's choice.** The best layout
depends on the machine and on how often the matrix is reused: rows, columns, or nibble
tables that take several times the space. So the language's matrix is plain bits, and a
machine's prepared form is derived from them, with a price like any other step. With GFNI,
transposing an 8×8 block takes one instruction, so converting between rows and columns is
cheap.

| Step | Operations |
|---|---|
| 1 | integer constants; XOR, wrapping subtract and multiply, signed min and max, arithmetic shift; popcount; lookup of each byte's low nibble in a 16-entry table; XOR, OR and integer-sum folds |
| 2 | product by an 8×8 bit matrix, in the XOR and OR forms, the matrix held as its columns (`BitMatrix`) |
| 3 | dot product of four `u8` by four `i8` into `i32`; saturating unsigned add and unsigned min, with their folds, under a type of their own (`Cost`); rounding 16-bit multiply; packed `round(a·b/255)` |
| 4 | GF(2⁸) multiply and inverse, and Cauchy entries `inverse(xᵢ ⊕ yⱼ)` generated during evaluation |

The nibble lookup is required, not optional. It is the split-table method of Plank,
Greenan and Miller (*Screaming Fast Galois Field Arithmetic Using Intel SIMD
Instructions*, FAST 2013): two lookups joined by XOR. On NEON that is `TBL` and `EOR`; on
x86, `VPSHUFB` and `VPXOR`.

**Each fact has one layer.**

| Layer | Holds | Does not hold |
|---|---|---|
| `pixelflow-ir` | the operation, its meaning on every bit pattern, its laws, one expansion into simpler operations | nibble tricks, `TBL`, GFNI, VNNI |
| `pixelflow-search` | machine-independent equalities and prices | instruction choice, CPU features |
| `pixelflow-codegen` program passes | the operation, carried through so that it hoists and schedules | registers |
| `emit/` | each backend's instructions for one operation | choices among operations |
| `isa/` | which optional CPU features exist, decided once at startup | everything else |

**Every operation arrives with its laws written down and tested**, exhaustively where the
domain is small enough: 256 inputs for a byte function, 65,536 for a pair. Rewrite rules
come later and rest on those laws.

## 5. Consumers

**Choosing a schedule.** `score[s] = Σ visits · price`, then the cheapest legal `s`. It
runs when a program meets new dimensions, over schedules that already exist. The kernel
that computes scores is compiled once and never consults itself.

**Training.** Three methods, all over bits.

1. *Boolean coordinate descent.* The derivative is exact: `Dᵢf(x) = f(x) ⊕ f(x ⊕ eᵢ)`. For
   an AND gate, `Δ(ab) = b·Δa ⊕ a·Δb ⊕ Δa·Δb`, and the last term cannot be dropped. A
   prototype outside this repository was reported at 93.67% on a Boolean test task.
2. *Algebraic solving.* Write the function as a quadratic polynomial over GF(2) and solve
   for its coefficients by elimination. The same report gives 100% on that task. It
   found no exact quadratic for a relative-magnitude task, and the number of monomials
   grows combinatorially with degree.
3. *Inverse target propagation.* Push the wanted output back through invertible layers.
   Not built. How to share blame among layers is open.

Elimination chooses pivots from data, so it is ordinary Rust, not a kernel.

**Pixels.** RGBA8 is four bytes. An exact integer gain and an exact integer product were
2.3 and 2.8 times as fast as the `f32` forms at 16K pixels.

## 6. Objections already answered

| Objection | Answer |
|---|---|
| "Use float unless integers are proven better here." | Rulings 3 and 6. Both are candidates, and the cost model decides. |
| "This is only for pixels", or "only for ML." | Ruling 2. |
| "Scores need 64-bit accumulators." | Ruling 8. With saturation, an overflowing cost can never look cheap, though two that both saturate tie. Consider a wider encoding when a real cost needs one. |
| "Finite fields wrap from dark to bright." | So does integer addition. Clamping is a property of the chosen operation, not of fields. |
| "A byte map should pick its instructions from its table." | Ruling 7. The operations are primitives, and the cost model picks. |
| "Gradient descent does not work over a finite field." | True, and not the plan. See §5. |
| "Multiplying brightness is not linear over GF(2)." | True of the usual encoding. The encoding is open: see §7. |

## 7. Open: brightness

JP: *"Maybe our expression of brightness is wrong, and there's a more natural one in GF2
to the 8. [...] There's room for exploration there. I would withhold judgment."* Nothing
here is decided. What is known:

- Storing brightness as `gᵏ` makes dimming a field product, exact while the exponents do
  not wrap. 255 levels span 255:1 in steps of 2.2%.
- Storing the exponent `k` itself, as a count of darkness, makes dimming a saturating byte
  add. Too dark then stops at darkest.
- In neither encoding is adding two lights an XOR. `x ⊕ x = 0`, and two equal lights are
  brighter than one.

## 8. Not decided here

- Automatic dispatch: when the optimizer replaces `f32` arithmetic with one of these
  algebras. It follows the primitives and uses the matrix cost model.
- VNNI. (GFNI is decided:
  [optional features](../codegen/2026-09-22-the-isa-is-decided-at-startup.md), §4.1. Linked code
  equals the JIT's bytes for the same target, and is emitted for a tier's guarantee.)
- A 256-entry lookup, with its table as an operand, beside the 16-entry one. With VBMI it
  costs about as much as two nibble lookups and holds any function of a byte.
- ARM timings. JP will measure those.
- Reading a stored matrix quickly. Table reads are gathers today, which hides most of the
  gain for a stored matrix. A contiguous load is separate work and helps `f32` too.
