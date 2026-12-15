# pixelflow-runtime/src/audio/backend

**Is.** Device-rate preparation for the shared voice mixer.

## Owns
Native lattice sampling, CPAL selection and the WASI worklet field adapter.

## Never
Never compile or allocate in the audio pull.

## Contract
Prepare once at device rate. Collapse only the requested sample interval and supply a proven cycle length when available.

## Enforced by
Native tests in tests.rs and offline worklet checks in verify.js.

## Behind
The worklet supports finite and periodic fields. It cannot import lookup tables.

## Decided in
[PixelFlow architecture](../../../../docs/MASTER_PLAN.md).
