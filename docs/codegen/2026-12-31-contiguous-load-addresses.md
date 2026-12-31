# The address of a contiguous load

A [discrete kernel](../DENOTATION.md#6-discrete-kernels) reads one element per
lane. Let `s(k)` be the legalized index in lane `k` of a batch of width `L`.
One vector load at address `i` implements that read exactly when

```text
trunc(s(k)) = i + k            for every 0 <= k < L
0 <= i and i + L <= length
```

This includes lanes that the final store will discard. A grid five samples
wide on a four-lane target starts its last batch at four. Reading the whole
batch requires eight accessible words. A clamp to four changes the discarded
lanes, so the proof also fails when the backing allocation happens to be larger.

## What the schedule may use for i

[Lowering](../../pixelflow-codegen/src/program/lower.rs) carries a witness for
the first address with each proven unit-stride range. The sample itself is
always a witness. Two equalities let a read use an earlier one.

- On exact nonnegative integers and half-integers, truncating after `floor`
  gives the same address as truncating the operand. An upper or lower clamp
  that leaves every lane unchanged also preserves its operand's witness.
- For a column counter `c` and exact samples `s(k) = c + k + δ`, where `δ`
  is zero or one half, the integer counter itself is the address. The summand
  must be the bound column. The row can have the very same range while taking
  a different value.

Only the load reads the witness. A second user of the sample, floor or clamp
still reads the original value. Dropping one use lets the existing scope and
demand passes remove any private arithmetic. The load keeps its variance,
pointer and guard. A grouped column loop binds a separate counter to each
batch that reads it, even when induction replaces all floating coordinates.

[Selection](../../pixelflow-codegen/src/selection.rs) resolves the witness
in the current binding frame. A sampled address still truncates lane zero.
An integer address feeds the same vector load directly. A dynamic origin,
active clamp, inexact coordinate or missing extent proof leaves the general
read available. Nothing here infers a bound on the words in the table.
