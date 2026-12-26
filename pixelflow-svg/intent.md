# pixelflow-svg

**Is.** A build-time translation from an SVG resource to a reusable [graphics drawing](../pixelflow-graphics/src/svg.rs) with compiled producer programs. Placement, binding and evaluation still belong to the consuming scene.

## Owns
- [The procedural macro](src/lib.rs) resolves the source and optional library relative to the invoking manifest, tracks file dependencies, parses options and turns failures into diagnostics at the call site.
- Read the requested view through `Drawing::read`. `fit` can lower the requested scale. Tile the resulting drawing, serialize the 4-channel painting as `v1alpha2` `.pixelflow` metadata (`Contract` + `WireIr`) with its carried piece-row tables, and compile each producer for each shape requested by [the lattice](../pixelflow-core/src/lattice/intent.md).
- Preserve floating-point bits when emitting static data. Emit `v1alpha2` [linker](../pixelflow-codegen/src/linker/intent.md) metadata and static native code tiers (`__static_tiers!`) so runtime registration through `LinkRegistry::global()` verifies ABI version, contract, and digest before binding code.

## Never
- No build-time bitmap, SVG parser fork, raster loop or scene cache here. SVG meaning and compositing belong to [graphics](../pixelflow-graphics/intent.md), including [vector coverage](../pixelflow-graphics/src/vector/intent.md) and [scene rendering](../pixelflow-graphics/src/render/intent.md).
- Never let the build host choose the running machine's instructions. [Codegen](../pixelflow-codegen/src/intent.md) selects the linked tiers, emits each for what it guarantees with no optional CPU feature, and [ISA detection](../pixelflow-codegen/src/isa/intent.md) identifies what the host can execute.

## Contract
- `include_svg!("asset.svg", scale = 2.0, fit = 256, group = "badge", library = "symbols.svg")` produces a `Svg` expression suitable for a static initializer. Options after the path are independent. Scale must be finite and positive.
- `Svg::place(x, y)` addresses the original user coordinate system. `Svg::at(u, v)` addresses producer pixels. A group retains its relation to the source frame. Unsupported features, unresolved references and unreadable files must be reported.

## Enforced by
- [End-to-end tests](tests/include_svg.rs) compare producer code, contracts, and digests with ahead-of-time compilation in the running process, verify `LinkRegistry::global()` registration and bit-for-bit painting parity against the parsed source, check placement in both coordinate systems, and exercise external reference refusal.
- The [v1alpha2 linker](../pixelflow-codegen/src/linker/intent.md) validates metadata, ABI version, alignment, and cache digest. The [graphics consumer](../pixelflow-graphics/src/svg.rs) registers producer units through `register_static_units` and decodes the 4-channel painting directly from `v1alpha2` wire IR.

## Behind
- As of 2026-12-22 the artifact covers producer shapes. A transformed scene can still require compilation of a different producer or the residual frame. Measure those separately before attributing startup time to a missed link.
- Proc-macro build time depends on the consuming workspace's build profile. The [workspace profile](../Cargo.toml) controls local measurements.

## Decided in
[Module map](../docs/MODULES.md) · [Composition is linking](../docs/language/2026-09-09-composition-is-linking.md) · [ISA selection at startup](../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md)
