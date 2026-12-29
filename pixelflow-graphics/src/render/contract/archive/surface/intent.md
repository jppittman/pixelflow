# Linked presentation

**Is.** The [renderer](../../../intent.md) binding between a closed scene and a drawable.

[Module map](../../../../../../docs/MODULES.md) · [Module root](mod.rs)

## Owns

[Browser bindings](browser.rs) map exported uniform identities to input slots and
viewport coordinates. [Raster bindings](raster.rs) carry no additional state.

## Never

Never request a device during export or for a memory destination. The
[WebGPU backend](../../../../../../pixelflow-codegen/src/webgpu/mod.rs) owns WGSL and installation.

## Contract

Intern immutable words in the same [scene archive](../../../../../../pixelflow-core/src/lattice/manifold/archive.rs)
as the raster schedule. Preserve the shader's slot order and lengths. Assemble
the device buffer at installation. A raster-only request skips installation
without changing the library or another frame's backend.

Snapshot the arguments for each queued frame. Retain one installed pipeline
across resizes. An absent device leaves the same bound raster program available.
Reject a broken capture dictionary before probing the device. Report export,
installation and presentation failures to the caller.

## Enforced by

The [packaged test](../../../../../../bazel/linked_scene_test.mjs) observes link,
release, resize, animation, corrupt captures, install and draw failures and
unavailable device behavior.

## Behind

Portable shader generation uses baseline device capabilities. A device loss
after installation may require a new library to restore GPU presentation.

## Decided in

[Linked scenes](../../../../../../BAZEL.md#linked-scenes)
