# Program selection after adding `NegMulAdd` fusion

We compared the [previous selections](2026-12-25-guarded-selection.md) on the
same macOS arm64 host after adding `OpKind::NegMulAdd` (`c - a * b`) and the
`NegFmaFusion` rewrite (`Sub(c, Mul(a, b)) -> NegMulAdd(a, b, c)`). Ten of the
fourteen pinned programs changed digest, and every change is an exact
1-for-1 fusion of `Sub` + `Mul` pairs into `NegMulAdd`: for each changed
program, `nodes_before - nodes_after` equals the number of `NegMulAdd` nodes
in the extracted DAG. The two simpler packed fixtures kept both byte orders
unchanged, and the tests continue to verify shift counts, division counts,
reciprocal exclusions, and `NegMulAdd` presence.

## Changed programs

The middle columns count reachable nodes from the output and `NegMulAdd` nodes
fused in the selected program. The two byte orders are RGBA and BGRA.

| Input | Nodes before → after | `NegMulAdd` fused | Previous digest | Selected digest |
| --- | ---: | ---: | --- | --- |
| Glyph(2, 1) | 221 → 219 | 2 | `1931769a1b160b17` | `941af69517b81d45` |
| Glyph(2, 2) | 224 → 222 | 2 | `cb8f3b5c698e660c` | `3da6a5a74c425ef4` |
| Glyph(2, 16) | 228 → 226 | 2 | `e66753c742ef523a` | `ca4b74a365a3ada2` |
| Glyph(40, 1) | 3793 → 3753 | 40 | `869af04e095d2b14` | `25f2a572c4938b01` |
| Glyph(40, 2) | 3873 → 3833 | 40 | `0489714ec7671329` | `36383dbe097e3599` |
| Glyph(40, 16) | 3873 → 3833 | 40 | `0489714ec7671329` | `36383dbe097e3599` |
| Grid RGBA | 117 → 115 | 2 | `75aea759596d2de6` | `4fd23f167f31c5a6` |
| Grid BGRA | 117 → 115 | 2 | `d2f26fd298ed9cbf` | `cc3be0366086b327` |
| Chrome RGBA | 436 → 433 | 3 | `52a0f2f9fffd91ac` | `197e49a58314f083` |
| Chrome BGRA | 436 → 433 | 3 | `7c3f14821e9611b0` | `04b00cf3ce5aef9d` |

Each Loop-Blinn glyph piece fuses one `c - a * b` expression (2 for the
two-piece fixture, 40 for the forty-piece fixture), each cell-grid program
fuses 2, and each chrome packing fuses 3. No unrelated structural rewrite
changed across the fourteen selections.

## Render and parity checks

All `pixelflow-graphics` render parity, Loop-Blinn adversarial coverage,
band-tiling, packed cell-grid, and scene tests pass on both Apple Silicon
NEON (`FMLS`) and x86-64 AVX2 / AVX-512 (`vfnmadd*`) with no relaxed
tolerances. `OpKind::NegMulAdd` computes `c - a * b` with one rounding on
native FMA targets, matching `MulAdd`'s precision contract.

To check all fourteen selections, run
`cargo test --locked -p pixelflow-graphics --lib selects_what_it_selected`.
