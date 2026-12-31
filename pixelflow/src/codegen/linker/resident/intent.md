# Resident code

**Is.** The [linker](../intent.md) boundary between a closed layout's ordered calls and executable storage.

[Module map](../../../../../docs/MODULES.md) · [Module root](mod.rs)

## Owns

- A call records the exact shape and binding of one use. The [native implementation](native.rs)
  asks the [emitter](../../emit/executable/static_text.rs) to place shared text.
- Opaque rows carry KernelRef metadata. A private registry checks their contracts as one batch.

## Never

- Linking does not open search, select a cheaper program or seed the process JIT cache.
- A private tile takes extra axis arguments and cannot serve as a public row.

## Contract

Two calls can share text and still need distinct bindings. Two realizations of the
same contract can also have different text. Both identities survive linking.
Only trusted, same-build inputs may supply executable code. The generated
source records the layout version and checksums for its `scene.bin` (including
the optional surface image) and `scene.text`. The [compiler](../../../../../pixelflow-compiler/intent.md)
checks both files before linking. The checksums detect stale build outputs.
They do not authenticate untrusted programs.

## Enforced by

The [scene test](../../../../../bazel/linked_scene_test.rs) links two copies, changes
loop counts and draws older schedules with compiler and registry counters held fixed.

## Behind

The [native adapter](native.rs) requires the original CPU tier. The [Wasm adapter](wasm.rs)
assigns a worker cache identity to each distinct module at link time.

## Decided in

[KernelRef ABI](../../../../../docs/compiler/2026-12-26-kernel-ref-abi.md) ·
[Linked CPU scenes](../../../../../docs/compiler/2026-12-24-linked-cpu-scenes.md)
