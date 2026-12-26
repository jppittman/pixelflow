# Program selection after adding guarded algebra laws

We compared the [previous selections](2026-12-24-shared-selection.md) with
two builds on the same macOS arm64 host. With the demand scheduling and
trainer changes alone, all fourteen selected programs and the rendered
samples stayed identical. Adding the [new declarations](../compiler/2026-12-23-rewrite-declarations-as-matrices.md)
changed ten program digests. The original tests and a second capture of
each selected program agreed on all fourteen digests before we updated
the expected values. The tests still check the selected shifts and grid
division and reciprocal restrictions.

## Changed programs

The middle column counts nodes reachable from the output. The two byte
orders are RGBA and BGRA. The two simpler packed fixtures kept both
programs unchanged.

| Input | Nodes before → after | Previous digest | Selected digest |
| --- | ---: | --- | --- |
| Glyph(2, 1) | 221 → 221 | `fcc884d97c17ac19` | `1931769a1b160b17` |
| Glyph(2, 2) | 224 → 224 | `2c401d8f04c5b080` | `cb8f3b5c698e660c` |
| Glyph(2, 16) | 228 → 228 | `f068cbad79935416` | `e66753c742ef523a` |
| Glyph(40, 1) | 3793 → 3793 | `638ce338df3c8f3e` | `869af04e095d2b14` |
| Glyph(40, 2) | 3873 → 3873 | `5b86855f53053f57` | `0489714ec7671329` |
| Glyph(40, 16) | 3873 → 3873 | `5b86855f53053f57` | `0489714ec7671329` |
| Grid RGBA | 119 → 117 | `52b366b5edc12b29` | `75aea759596d2de6` |
| Grid BGRA | 119 → 117 | `dc5c437411353e70` | `d2f26fd298ed9cbf` |
| Chrome RGBA | 449 → 436 | `a029c4a1e973d5f5` | `52a0f2f9fffd91ac` |
| Chrome BGRA | 449 → 436 | `00ff85f99b15e27f` | `7c3f14821e9611b0` |

The glyph searches committed excess-over-min and subtract-product.
The grid committed subtract-product and the selected programs lost two
multiplications. The chrome searches committed constant-divisor and
subtract-product. Both selected chrome programs contain three more
multiply-adds and nine fewer subtractions. Rule activity alone does not
attribute a timing gain to any one rule.

## Render check

We repeated the [previous render inputs](2026-12-24-shared-selection.md#render-comparison).
Both grid packings matched across all 2,073,600 pixels each. Six of 24,320
glyph coverage samples changed, with a maximum absolute change of
5.96 × 10⁻⁸. In both chrome packings 15 of 2,073,600 pixels changed by
one channel step, thirteen red and two green. Alpha stayed unchanged.
These are observations on the captured inputs, with no new tolerance
applied to other programs.

To check all fourteen selections, run
`cargo test --locked -p pixelflow-graphics --lib selects_what_it_selected`.
