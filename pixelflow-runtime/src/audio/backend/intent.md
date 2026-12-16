# pixelflow-runtime/src/audio/backend

**Is.** Device-rate preparation for the shared voice mixer.

## Owns
CPAL device selection and linking prepared JIT entries in the WASI worklet.

## Never
Never compile or allocate in the audio pull.

## Contract
`AudioScene::prepare` samples every kernel at device rate. The driver links
all resident regions before the mixer reads any samples. Captured inputs
stay alive through the manifold's table directory.

## Enforced by
Native tests in tests.rs and offline worklet checks in verify.js.

## Behind
- The browser device and its callback stack live for the lifetime of the page.

## Decided in
[PixelFlow architecture](../../../../docs/MASTER_PLAN.md).
