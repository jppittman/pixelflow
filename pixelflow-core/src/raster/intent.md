# pixelflow-core/src/raster

**Is.** A reusable team of raster transducers for one renderer.

## Owns
[Rasterizers](mod.rs) divides each borrowed frame into disjoint pitched
bands. Workers take tickets until the pass is complete. The [native host](native.rs)
keeps the team on the renderer thread and joins it after the inboxes close.
The browser driver supplies its WASI worker spawner.

## Never
A worker cannot retain a row or the borrowed callback after returning a loan.
The renderer must join every loan even if dispatch unwinds.

## Contract
Each output element belongs to exactly one ticket. Long single rows split into contiguous spans with global column indices. The kernel writes the logical width
and leaves padding alone. An abandoned loan fails the pass.

## Enforced by
[Tests](tests.rs) cover worker reuse, exactly-once coverage, pitched tails
and deferred producers shared by repeated frames.

## Behind
A blocking renderer waits for the slowest outstanding loan.

## Decided in
[PixelFlow architecture](../../../docs/MASTER_PLAN.md).
