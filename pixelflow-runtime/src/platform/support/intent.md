# pixelflow-runtime/src/platform/support

**Is.** Target selection for runtime support exports.

## Owns
The testing module gate and the RuntimeError re-export.

## Never
Keep the mock engine and native test scene constructors out of WASI.

## Contract
Every target exposes RuntimeError. Native consumers can also import testing helpers.

## Enforced by
Runtime tests and the Foldlight WASI build.

## Behind
No WASI mock engine.

## Decided in
[PixelFlow architecture](../../../../docs/MASTER_PLAN.md).
