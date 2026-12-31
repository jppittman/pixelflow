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

Use the projected kernel and ordered inputs supplied by [export](../export.rs).
Snapshot the arguments for each queued frame. Retain one installed pipeline
across resizes and one raster binding map per schedule variant. A successful
device presentation must not run CPU producer kernels. On first memory access
or fallback, use the [common raster binder](../../../contract.rs) with the queued
snapshot, even after another frame binds or the original schedule drops.
Reject a broken capture dictionary before probing the device. Report export,
installation and presentation failures to the caller.

## Enforced by

The [packaged test](../../../../../../bazel/linked_scene_test.mjs) observes link,
release, pixel and fitted viewports, animation, corrupt captures, install and
draw failures, and unavailable device behavior. It counts CPU invocations
across device draws and checks that an explicit raster target never probes
the device.

## Behind

Portable shader generation uses baseline device capabilities. A device loss
after installation may require a new library to restore GPU presentation.

## Decided in

[Linked scenes](../../../../../../BAZEL.md#linked-scenes)
