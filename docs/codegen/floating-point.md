# Floating point at the edges

**Rust already ships reasonably fast IEEE-754 arithmetic.** `f32::min`,
`f32::round`, ordered comparisons — correct, conformant, and quick enough for
almost everything. Reaching for pixelflow *is* the decision that "almost
everything" excludes you: the library exists because conformant-and-quick was
judged inadequate on performance grounds. So the trade is made deliberately and
in one direction — **the language gives you the instruction.** Edge-case IEEE
conformance is not on offer, and code that needs it should compute that part in
scalar `f32` where it is already available and already fast.

That is the whole contract. The tables below are reference material for what the
instructions do, not a list of defects, and nothing here should be "fixed" by
spending hot-path instructions to match scalar Rust.

## Behavior every target agrees on

Pinned by `pixelflow/src/codegen/pipeline/tests/transcendental_jit.rs`:

| Op | Behavior |
|---|---|
| `Lt`, `Le` | ordered — false for NaN |
| `Eq`, `Ne` | **exact** comparison; NaN never equal, always unequal |
| `AbsLt`, `AbsLe` | `Lt`, `Le` of the two magnitudes: ordered — false for NaN |
| `AbsDiff` | `\|a - b\|`: `+0.0` for equal operands of either zero sign; NaN for a NaN operand or `inf - inf` |
| every comparison's *result* | an **all-ones** lane for true, all-zero for false — a mask, never `1.0` |
| `exp`, `exp2` | saturate past ±126 exponents rather than overflowing to `inf` |
| `Round` | nearest, ties to **even**, the sign of a zero kept — `round(2.5) == 2`, `round(-0.25) == -0.0` (`vroundps` imm 0x00, `FRINTN`, `f32x4.nearest`, Metal `rint`, WGSL `round`) |

A mask is a bit pattern, not a number, and that is a load-bearing distinction:
`If`'s final **select** is a bitwise blend on every backend
(`andps`/`andnps`/`orps`, `vpternlogd 0xCA`, `BSL`) and `BitAnd`/`BitOr` are
literal bitwise ops. Spell a true mask `1.0` and `mask & 1.0` is `0x3f800000`,
which blends `7.0` against `9.0` into `4.5` — a value neither branch held. So a
constant mask is its own literal: `Lit::Mask(bool)` (`pixelflow/src/ir/lit.rs`),
beside `Lit::Real(f32)`, and the folder's comparison arms yield one. A mask is
never spelled as a float, the e-graph keys a constant by its typed value, so a
true mask and the NaN that shares its lane are two e-classes, and the backend is
the one place a mask becomes bits (`Lit::bits`). A word is its own literal too:
`Lit::Int(i32)`, which is what `TruncToInt`, `Bits`, the integer ops, the shifts
and `BitAnd`/`BitOr` of two words fold to, and only `Bits` takes a real's bits
as a word. The folder's "refuse non-finite results" guard therefore sees only
reals, and `OpKind::is_bitwise_domain()` matters to it for `If` alone, which
hands a non-finite arm through; `Float` of a word that reads as an infinity or a
NaN is left unfolded. The predicate lasts until every node has a type of its
own.

## Behavior that differs by target

Because the instructions do:

| Op | x86 | aarch64 |
|---|---|---|
| `Min`, `Max` (NaN operand) | `(a OP b) ? a : b` → the **second** operand | `FMIN`/`FMAX` **propagate** NaN |
| `Min`, `Max` (opposite-signed zeros) | operand order → the **second** zero | `FMIN` picks `-0.0`, `FMAX` picks `+0.0` |
| `Gt`, `Ge` (NaN operand) | unordered (imm8 6/5) — **true** | `FCMGT`/`FCMGE` ordered — **false** |
| `AbsGt`, `AbsGe` (NaN operand) | two `vandps` then the same unordered `vcmpps` — **true** | `FACGT`/`FACGE` ordered — **false** |
| `Recip`, `Rsqrt` | `vdivps` with numerator one, after `vsqrtps` for `Rsqrt` | `FRECPE` + one `FRECPS` step |
| `MulAdd` | **one** rounding (`vfmadd231ps`; every selectable tier has FMA3), under any register pressure | one (`FMLA`) |
| `NegMulAdd` | **one** rounding (`vfnmadd{132,213,231}ps`; every selectable tier has FMA3), under any register pressure | one (`FMLS`) |
| `TruncToInt` (NaN, or `x >= 2^31`) | `cvttps2dq` → **`i32::MIN`** (integer indefinite) | `FCVTZS` **saturates**; NaN → 0 |
| `Shl`, `Shr` (count outside `0..32`) | count > 31 zeroes the **whole** destination | immediate carries into `immh` → decodes as **`.2D`**, crossing lanes |

`AbsDiff` and the four magnitude comparisons are fused ops: each states its
meaning once (`OpKind::meaning`: `Abs(Sub(a, b))`, `Gt(Abs(a), Abs(b))` and its
three siblings), a rewrite rule offers it, and the tier's price decides.
aarch64 has the instruction (`FABD`, `FACGT`, `FACGE`, the last two with
operands swapped for `AbsLt`/`AbsLe`); x86-64, WebAssembly, Metal and WebGPU
emit the meaning's own steps and price the op as those steps, so under such a
target's own prices the fused form costs what its steps do and loses to them
whenever something else reads a step. Only the runtime tier offers these rules.
The `kernel!` step saturates before the target is known and nothing takes a
fused op back to its steps, so a kernel fused there would repeat a shared
subtraction or magnitude on x86, and would hide `Lt(Abs(x - c), c)` from the
passes that read it before saturation. On any one target the op and its meaning
are the same function bit for bit, which is what
`an_absolute_fusion_is_bit_for_bit_its_meaning_on_this_target` pins. There are
four comparison ops and not two because `Lt`/`Le` are ordered everywhere while
`Gt`/`Ge` are not: `|a| < |b|` spelled as `AbsGt(b, a)` would answer a NaN
differently on x86.

The x86 tiers use hardware division here because a shared reciprocal can feed a
cell boundary or a glyph area. A raw `rcpps` changes even `1 / 4`. NEON retains
its refinement step. Across targets `Recip`/`Rsqrt` remain estimates — only ever
guaranteed close, never equal — so no argument to them is ever foldable.
`MulAdd` and `NegMulAdd` are the opposite case and are *not* fold-refused: an
FMA instruction is on every selectable native tier (the x86-64 floor requires
FMA3 and aarch64 has `FMLA`/`FMLS`), and the native emitters always use it,
whatever the register pressure. On WebAssembly, Baseline SIMD128 decomposes
`MulAdd`/`NegMulAdd` into `f32x4.mul` + `f32x4.add`/`f32x4.sub` (two roundings),
and Relaxed SIMD emits `f32x4.relaxed_madd`/`f32x4.relaxed_nmadd`, which (like
WGSL `fma`) by spec may round once or twice depending on host hardware. The
folder and the oracle round once too (`libm::fmaf`); one rounding versus two
stays within the documented precision tolerance, so a differential check bounds
the product's rounding as tolerance rather than skipping the point.

Unifying any row costs instructions — NaN or signed-zero blending is a compare
plus a select — so none of them are unified. (`Round` was a row until aarch64
moved from `FRINTA`, ties away, to `FRINTN`: that unification was free, one
instruction for another.) Portable code should not depend on a single row's
answer; `OpKind::fold_is_platform_specific(args)` marks them, and is value-aware
because the divergence is: `min(1.0, 2.0)` is perfectly foldable,
`min(-0.0, 0.0)` is not. Note `==` cannot see the signed-zero case
(`-0.0 == 0.0`), so compare bit patterns — `1.0 / x` turns it into `+inf` versus
`-inf`.

**The one thing this does not license: folding on the wrong machine.** Constant
folding runs on the *build host* at macro-expansion time while the constant
executes on the *target*, so folding a row from the second table bakes the build
machine's answer into a binary that runs somewhere else. That is not a
speed-for-conformance trade — it is simply the wrong value for that target — so
`ConstantFold` declines those cases. Everything else folds.

Corollary, easy to get wrong: **within a target, the optimizer may still produce
a different answer than the unoptimized code.** `Min`/`Max` are not commutative
on NaN (`min(1.0, NaN)` vs `min(NaN, 1.0)` differ on x86), yet the e-graph
installs commutativity for them. That is sound precisely because no value was
promised; it would be a miscompile the moment anything promised one.

The rule that follows from all of it: **take what the hardware gives, and never
hand-roll something worse.** `(x + 0.5).floor()` is two instructions where
`roundps` is one, and not any IEEE rounding mode. Slower *and* wrong is never
the trade.

## Precision is on the table; range is not

The trade above buys speed with *accuracy* — an answer close to the true one,
off in the last bits. It never licenses an answer **outside the function's
range**. `sin` returning 8.64e8 is not an imprecise sine, it is not a sine; no
budget was saved by computing it, and nothing downstream can recover from it.
So range is a hard property, asserted with no tolerance, while accuracy is a
tunable. It is pinned on the JIT by `pixelflow/src/tests/trig_range_jit.rs`.

Where a function cannot be computed over the whole input type, it gets a
**documented domain** and returns **NaN** outside it. `sin`/`cos`/`tan` are
defined for `|x| < TRIG_DOMAIN` (2²⁰); beyond that, Cody-Waite argument
reduction stops being exact, and full-range Payne-Hanek reduction costs far
more than the polynomial it would protect. Past 2²⁴ the question is meaningless
anyway — `ulp(x)` exceeds 1 radian, so an f32 no longer names a phase.

NaN specifically, and not a clamp into `[-1, 1]`: a clamped value is a wrong
answer wearing a right answer's clothes, and nothing downstream can tell. Nor
can a same-form check, which runs the same expansion on both sides and agrees
with itself on garbage: only an external bound sees a shared-definition bug.
This is the no-silent-failures rule in a data-parallel setting, where a lane
cannot panic but a NaN does propagate.

Two consequences of that domain, both pinned by tests rather than left to drift:
`sin(-0.0)` is `+0.0` (the reduction's last step is `Sub(-0.0, -0.0)`; the
all-positive split that would preserve the sign costs 15× the drift across the
whole domain), and `asin`/`acos` must guard `|x| ≤ 1` explicitly, because the
expansion's `sqrt` is the fast one — it *has* to select 0 for a non-positive
radicand, since `rsqrt(0)` is `inf` and `0·inf` is NaN, which also silently
turns an out-of-domain argument into `atan2(x, 0) = ±π/2` unless you stop it.

Corollary for the two-tier structure: **one definition, imported, not restated.**
The expansion in `pixelflow/src/ir/passes` is the only definition of `sin`. A
copy is a future divergence.
