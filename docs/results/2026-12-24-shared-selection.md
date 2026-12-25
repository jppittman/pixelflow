# Reviewing program selections under shared extraction

The [grid](../../pixelflow-graphics/src/render/cell_grid.rs),
[packed color](../../pixelflow-graphics/src/render/packed.rs) and
[glyph](../../pixelflow-graphics/src/vector/loop_blinn/program/tests.rs)
tests compare an ordered program digest with the expected selection.
The shared compiler changed eight of the fourteen entries. The tests still
check every digest, input and selected shift count, and the grid's division
and reciprocal restrictions. The other six digests remain unchanged.

An independent comparison ran the normal target on macOS arm64 with the
same integer noise fix on both sides. It captured ordered graphs and
rendered outputs. The integration workspace reproduced all fourteen
candidate digests before this table was updated. The selected programs
are sensitive to operand order, sharing and reachability. A change in
digest alone predicts neither execution time nor a visible difference.

## Structural comparison

The order of channels is RGBA for shifts [0, 8, 16, 24] and BGRA for
[16, 8, 0, 24]. Digests are hexadecimal. The columns count nodes reachable
from the output, excluding unused instructions in the arena.

| Input | Old nodes | New nodes | Old digest | New digest |
| --- | ---: | ---: | --- | --- |
| Glyph, 2 pieces, side 1 | 221 | 221 | `ba5b768293c86881` | `fcc884d97c17ac19` |
| Glyph, 2 pieces, side 2 | 224 | 224 | `2c401d8f04c5b080` | `2c401d8f04c5b080` |
| Glyph, 2 pieces, side 16 | 228 | 228 | `f068cbad79935416` | `f068cbad79935416` |
| Glyph, 40 pieces, side 1 | 3793 | 3793 | `4383ceb259da7522` | `638ce338df3c8f3e` |
| Glyph, 40 pieces, side 2 | 3953 | 3873 | `0e7090702f14ad58` | `5b86855f53053f57` |
| Glyph, 40 pieces, side 16 | 3953 | 3873 | `0e7090702f14ad58` | `5b86855f53053f57` |
| Grid RGBA | 119 | 119 | `90c12d8ca780f376` | `52b366b5edc12b29` |
| Grid BGRA | 119 | 119 | `a8a7df290f7496d1` | `dc5c437411353e70` |
| Leaf RGBA | 35 | 35 | `1d81d1466fb17245` | `1d81d1466fb17245` |
| Leaf BGRA | 35 | 35 | `6c1af3436e85cc43` | `6c1af3436e85cc43` |
| Choice RGBA | 66 | 66 | `e5e311b46c9735ac` | `e5e311b46c9735ac` |
| Choice BGRA | 66 | 66 | `83ea109e93cea90c` | `83ea109e93cea90c` |
| Chrome RGBA | 487 | 449 | `f4e2511f8ee8cc66` | `a029c4a1e973d5f5` |
| Chrome BGRA | 487 | 449 | `5b192dc798dd1aa2` | `00ff85f99b15e27f` |

For both grid orders, nine fewer multiply-adds and nine more adds leave
119 reachable nodes. Expanding multiply-adds and allowing commutation
gives the same expression. Chrome has 18 fewer multiplies, six fewer
divisions and one fewer square root. At side one the glyphs replace
two or forty subtractions with additions. At sides two and sixteen the
forty-piece glyph uses forty fewer multiply-adds and forty fewer adds.

## Render comparison

| Fixture | Samples per layout | Differences |
| --- | ---: | --- |
| Grid, RGBA and BGRA | 2,073,600 pixels | Identical bytes |
| Chrome, RGBA and BGRA | 2,073,600 pixels | 8 pixels per layout, one channel by one code value |
| Printable ASCII | 24,320 floats | Identical bytes |

Chrome is not bit-identical. Six red, one green and one blue channel
differ per layout, with no alpha changes. No channel changed by more
than one. These results apply to the measured inputs only.

To repeat the selection checks, run
`cargo test --locked -p pixelflow-graphics --lib selects_what_it_selected`.
To compare renders across the same two builds, use the following inputs.

- Render the test's chrome sphere over its checker floor on a 1920 × 1080
  lattice for each byte order.
- Use the grid test's 80 × 24 cells, 1024 × 512 atlas and 1920 × 1080 frame.
  At index i, set the cell data to ((13i) mod 17) / 16 and the atlas data to
  ((7i) mod 11) / 10. Use [0.9, 0.8, 0.7, 0.6] for the four compile inputs.
  Use the test's tiny metrics with width 23.75, height 44.75 and density 0.37.
- Draw all 95 printable ASCII characters at 16 × 16 using the test font.
  Compare each float's bits. The six structural glyph checks above cover
  three sizes independently of this render sample.
