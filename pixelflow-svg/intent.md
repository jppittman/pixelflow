# pixelflow-svg

**Is.** A build-time translation from an SVG resource to a reusable [graphics drawing](../pixelflow-graphics/src/svg.rs) with compiled producer programs. Placement, binding and evaluation still belong to the consuming scene.

## Owns
- [The procedural macro](src/lib.rs) resolves the source and optional library relative to the invoking manifest, tracks file dependencies, parses options and turns failures into diagnostics at the call site.
- Read the requested view through `Drawing::read`. `fit` can lower the requested scale. Tile the resulting drawing and compile each producer for each shape requested by [the lattice](../pixelflow-core/src/lattice/intent.md). Keep channel and shape order paired with the frozen layers.
- Preserve floating-point bits when emitting static data. Emit the [AOT artifacts](../pixelflow-codegen/src/aot.rs) with their digests so runtime linking can verify the relationship between code and expression.

## Never
- No build-time bitmap, SVG parser fork, raster loop or scene cache here. SVG meaning and compositing belong to [graphics](../pixelflow-graphics/intent.md), including [vector coverage](../pixelflow-graphics/src/vector/intent.md) and [scene rendering](../pixelflow-graphics/src/render/intent.md).
- Never let the build host choose the running machine's instructions. [Codegen](../pixelflow-codegen/src/intent.md) selects the linked tiers, emits each for what it guarantees with no optional CPU feature, and [ISA detection](../pixelflow-codegen/src/isa/intent.md) identifies what the host can execute.

## Contract
- `include_svg!("asset.svg", scale = 2.0, fit = 256, group = "badge", library = "symbols.svg")` produces a `Svg` expression suitable for a static initializer. Options after the path are independent. Scale must be finite and positive.
- `Svg::place(x, y)` addresses the original user coordinate system. `Svg::at(u, v)` addresses producer pixels. A group retains its relation to the source frame. Unsupported features, unresolved references and unreadable files must be reported.

## Enforced by
- [End-to-end tests](tests/include_svg.rs) compare producer code and keys with ahead-of-time compilation in the running process, compare frozen layers with the source, check placement in both coordinate systems and exercise external reference refusal.
- [AOT linking](../pixelflow-codegen/src/aot.rs) verifies the digest and running tier. The [graphics consumer](../pixelflow-graphics/src/svg.rs) couples each linked artifact to the corresponding channel and tile.

## Behind
- As of 2026-12-22 the artifact covers producer shapes. A transformed scene can still require compilation of a different producer or the residual frame. Measure those separately before attributing startup time to a missed link.
- Proc-macro build time depends on the consuming workspace's build profile. The [workspace profile](../Cargo.toml) controls local measurements.

## Decided in
[Module map](../docs/MODULES.md) · [Composition is linking](../docs/language/2026-09-09-composition-is-linking.md) · [ISA selection at startup](../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md)
