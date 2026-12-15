# pixelflow-codegen/src/web

**Is.** The common lowering and binding layout for browser pixel targets.

## Owns
Canonical uniform slots, captured defaults and contiguous table bytes.
The Wasm emitter also links runtime row programs through a typed indirect call.

## Never
Do not feed browser compilation through native ISA detection.

## Contract
Both emitters consume the same linked graph. SIMD writes a row interval and WGSL shades a fullscreen triangle.

## Enforced by
The canonical argument and unsupported tail tests in mod.rs plus Foldlight parity checks.

## Behind
SIMD requires widths divisible by four. Private tile inputs are unsupported.

## Decided in
[PixelFlow architecture](../../../docs/MASTER_PLAN.md).
