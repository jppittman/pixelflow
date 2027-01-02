# pixelflow/src/codegen/linker

**Is.** The unified static and dynamic linking boundary inside [pixelflow-codegen](../intent.md): it owns the `v1alpha4` KernelRef ABI, canonical wire IR codec, contract registry, ELF/Mach-O object emitter, and POSIX shared-object loader.

[Module map](../../../../docs/MODULES.md) · [Module root](mod.rs) · [Target selection](../intent.md)
· [KernelRef ABI specification](../../../../docs/compiler/2026-12-26-kernel-ref-abi.md)

## Owns

- [definitions.rs](definitions.rs) binds named applications after costed extraction,
  resolves retained definitions recursively under the caller's model, and visits
  the shared graph in dependency order against one entry environment. Every
  emitter receives the selected graph. A sweep quote may expand a copy.
- [factored.rs](factored.rs) compiles [integer demand](../../../../docs/compiler/2027-01-01-demanded-images.md) into extent-specific producers and a residual. Only scratch space and code persist across calls.

- [v1alpha1.rs](v1alpha1.rs): pre-release versioned ABI (`ABI_MAGIC`, `ABI_VERSION = v1alpha4`,
  `AbiStage::{Alpha, Stable}`), `KernelFn`, `PortableKey`, `ParamBinding`, `ExportBinding`,
  `Contract` (`KernelSignature`, `Variance`, `CostMatrix` unified over
  `pixelflow_ir::operations::OperationMatrix`, `AlgebraicAssumptions`), `ImplTarget`,
  `NativeImpl` (4 KiB aligned), and `#[repr(C)]` descriptors (`CParamDesc`, `CEntryPoint`,
  `ExternalKernelDesc`, `CManifest`).
- [wire.rs](wire.rs): `WireIr` envelope encoder and validated decoder over canonical tags `0..=16`
  (covering every closed `ExprData` variant, including `Lit::Int` and `Precision`), plus
  slot-preserving bound term transport (`write_bound_term` / `read_bound_term`).
- [static_link.rs](static_link.rs): `StaticLinker`, `StaticArtifact`, and `InliningLinker`
  delegating to `pixelflow_ir::passes` while refusing opaque references.
- [dynamic_link.rs](dynamic_link.rs): `DynamicLinker`, `LinkedUnit`, `LoadedExport`,
  `CompiledSlot`, `StaticUnitDesc`, and `LinkRegistry` (the single process-global registry
  `LinkRegistry::global()` owning contracts, IR bodies, `NativeImpl`s, precompiled
  `CompiledKernel` lookups / `linked_tile`, target-portable build-time registration
  `register_static_units`, and
  `pixelflow_search::runtime::tiles::invocation::LinkOracle` for e-graph LTO), plus
  `validate_external_desc`.
- [object.rs](object.rs): ELF64 (with non-executable `.note.GNU-stack`) and Mach-O64 `.o` emission
  with 4 KiB-aligned code, `UnitMetadata` `.pixelflow` codec, and architecture-checked
  `link_shared_object`.
- [loader.rs](loader.rs): `unsafe` Unix `dlopen`/`dlsym` (`RTLD_NODELETE`) loader performing
  two-phase validate-then-commit manifest registration directly into `LinkRegistry`.

## Never

- Never forces IR expansion to execute an opaque `NativeImpl`.
- Never silently accepts ABI version mismatches, foreign-tier-only manifests, mismatched
  `portable_key` / `cache_digest`, or cross-architecture shared-object links.
- Never mutates `LinkRegistry` when manifest validation fails.
- Never panics on untrusted wire bytes, malformed `.pixelflow` metadata, misaligned `KernelFn`
  entry addresses, or invalid enum discriminants.
- Never `dlclose`s libraries registered through `Pages::Linked` (`RTLD_NODELETE` residency).

## Contract

- Every `KernelFn` entry obeys 4 KiB alignment (`KERNEL_CODE_ALIGN = 4096`) for AArch64 `AdrpAdd`.
- `decode_term` followed by `encode_term` reproduces the byte-identical canonical node stream.
- `CParamDesc` / `ExportBinding` map every declared parameter (in declaration order) to its
  runtime `ctx[0]` slot or `PARAM_SLOT_DROPPED` / `None`, kept separate from `Contract` so exports
  with identical maths share one `PortableKey` without colliding.
- `load_shared_object` and `register_manifest` validate every unit atomically (magic, version,
  metadata, alignments, host-ISA availability, and `cache_digest`) before committing into
  `LinkRegistry`.

## Enforced by

- Unit suites in [v1alpha1.rs](v1alpha1.rs), [wire.rs](wire.rs), [static_link.rs](static_link.rs),
  [dynamic_link.rs](dynamic_link.rs), and [object.rs](object.rs).
- End-to-end `.o` -> `.dylib`/`.so` -> `dlopen` dynamic execution, atomic failure rollback,
  foreign-tier rejection, and `InliningLinker` static inlining parity tests in
  [linker_object_roundtrip.rs](../../tests/linker_object_roundtrip.rs).

## Behind

- `AbiKind::BatchCall` (L5) and `ExtentSpec::Dynamic` are reserved in the ABI schema; only
  `AbiKind::Collapse` with fixed extents is emitted today.
- `Pages::Dynamic` for unloadable libraries is deferred; loaded libraries stay resident.

## Decided in

[KernelRef ABI specification](../../../../docs/compiler/2026-12-26-kernel-ref-abi.md)
· [AC Factorization in the KernelRef ABI](../../../../docs/compiler/2026-12-31-ac-factorization-abi.md)
· [Composition is linking](../../../../docs/language/2026-09-09-composition-is-linking.md)
