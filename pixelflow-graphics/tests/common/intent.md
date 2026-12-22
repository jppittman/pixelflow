# pixelflow-graphics/tests/common

**Is.** A shared integration-test comparison for RGB images produced by
[graphics](../../intent.md), compiled into each test that declares `mod common`.

## Owns
- [Golden support](mod.rs) writes binary P6 images, reads the matching header
  and compares rendered pixels with [checked-in references](../golden/).
- A pixel exceeds tolerance when any RGB channel does. The caller specifies
  both the per-channel tolerance and the permitted fraction of such pixels.
  A few flipped edge samples and a changed gradient have different signatures.

## Never
- Keep golden files and test tolerances out of [render](../../src/render/intent.md).
  This helper measures the final RGB image. It cannot prove expression
  equivalence, alpha correctness, pitch handling or compiler performance.
- A missing reference or changed dimensions fails an ordinary comparison.
  Regeneration is a separate operation that overwrites the named reference.

## Contract
- [`write_ppm`](mod.rs) takes a dense `Frame<Rgba8>` and returns an I/O result.
- `assert_golden` takes the rendered frame and both budgets. Leave `UPDATE_GOLDENS`
  unset for checks. Any readable value currently enables writes, including
  `0`. On excess mismatch the helper writes actual and amplified difference
  images under the temporary directory’s `pixelflow_golden_failures` and panics.

## Enforced by
[Gradients and solid colour](../e2e_render_to_file.rs), [analytic scenes](../scene3d_test.rs),
[spheres](../raymarch_sphere.rs) and [atlas coverage](../glyph_atlas_golden.rs)
exercise the shared comparison. [Pixel tests](../pixel_contract.rs) separately
check representation. [Font tests](../../src/fonts/intent.md) use area oracles.

## Behind
As of 2026-12-22 the reader checks the dimensions but zips RGB triples without
validating the payload length. A truncated reference can skip trailing pixels.
The helper’s header also describes a different missing-file policy. Verify
short and overlong payloads, absent files and update mode independently.

## Decided in
[As-if tests](../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md) ·
[Graphics validation](../../README.md#validation) ·
[Module map](../../../docs/MODULES.md)
