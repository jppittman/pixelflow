# pixelflow-codegen/src/linker

**Is.** The unified static and dynamic linking boundary inside [pixelflow-codegen](../intent.md): it owns the `v1alpha1` KernelRef ABI, canonical wire IR codec, contract registry, ELF/Mach-O object emitter, and POSIX shared-object loader.

[Module map](../../../docs/MODULES.md) · [Module root](mod.rs) · [Target selection](../intent.md)
· [KernelRef ABI specification](../../../docs/compiler/2026-12-26-kernel-ref-abi.md)

## Owns

- [v1alpha1.rs](v1alpha1.rs): pre-release versioned ABI (`ABI_MAGIC`, `ABI_VERSION = v1alpha1`,
  `AbiStage::{Alpha, Stable}`), `KernelFn`, `PortableKey`, `Contract` (`KernelSignature`,
  `DependencySummary`, `CostMatrix`, `AlgebraicAssumptions`), `ImplTarget`, `NativeImpl`
  (4 KiB aligned), and `#[repr(C)]` descriptors (`CEntryPoint`, `ExternalKernelDesc`, `CManifest`).
- [wire.rs](wire.rs): `WireIr` envelope encoder and validated decoder over canonical tags `0..=16`.
- [static_link.rs](static_link.rs): `StaticLinker`, `StaticArtifact`, and `InliningLinker`
  delegating to `pixelflow_ir::passes` while refusing opaque references.
- [dynamic_link.rs](dynamic_link.rs): `DynamicLinker`, `LinkedUnit`, `LinkRegistry`, and
  `validate_external_desc`.
- [object.rs](object.rs): ELF64 and Mach-O64 `.o` emission with 4 KiB-aligned code, `.pixelflow`
  metadata codec, and `link_shared_object`.
- [loader.rs](loader.rs): Unix `dlopen`/`dlsym` (`RTLD_NODELETE`) loader registering manifests
  into `LinkRegistry` and `jit_cache::linked`.

## Never

- Never forces IR expansion to execute an opaque `NativeImpl`.
- Never silently accepts ABI version mismatches: `v1alpha1` enforces exact `(major, stage)`
  equality and rejects mismatches with `LinkerError::VersionMismatch`.
- Never panics on untrusted wire bytes, malformed `.pixelflow` metadata, misaligned `KernelFn`
  entry addresses, or invalid enum discriminants.
- Never `dlclose`s libraries registered through `Pages::Linked` (`RTLD_NODELETE` residency).

## Contract

- Every `KernelFn` entry obeys 4 KiB alignment (`KERNEL_CODE_ALIGN = 4096`) for AArch64 `AdrpAdd`.
- `decode_term` followed by `encode_term` reproduces the byte-identical canonical node stream.
- `load_shared_object` validates magic, version, metadata, alignments, and `cache_digest` before
  installing into `LinkRegistry` and `jit_cache::linked`.

## Enforced by

- Unit suites in [v1alpha1.rs](v1alpha1.rs), [wire.rs](wire.rs), [static_link.rs](static_link.rs),
  [dynamic_link.rs](dynamic_link.rs), and [object.rs](object.rs).
- End-to-end `.o` -> `.dylib`/`.so` -> `dlopen` dynamic execution and `InliningLinker` static
  inlining parity tests in [linker_object_roundtrip.rs](../../tests/linker_object_roundtrip.rs).

## Behind

- `AbiKind::BatchCall` (L5) and `ExtentSpec::Dynamic` are reserved in the ABI schema; only
  `AbiKind::Collapse` with fixed extents is emitted today.
- `Pages::Dynamic` for unloadable libraries is deferred; loaded libraries stay resident.

## Decided in

[KernelRef ABI specification](../../../docs/compiler/2026-12-26-kernel-ref-abi.md)
· [Composition is linking](../../../docs/language/2026-09-09-composition-is-linking.md)
