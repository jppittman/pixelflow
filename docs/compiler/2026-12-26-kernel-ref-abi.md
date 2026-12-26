# PixelFlow Kernel ABI Specification

**2026-12-26 · Draft specification · PixelFlow at `ff20cbfd1`**

**Inlining is static linking; `Ref` is dynamic linking.** Every language
speaks C, so PixelFlow speaks C at the host, FFI, and lattice boundary —
and keeps separate, versioned **internal ABIs** for static wire IR,
dynamic `KernelRef` contracts, and future kernel-to-kernel batch calls.

Because a serialized `KernelRef` travels inside native `.o`, `.a`, `.so`,
and `.dylib` artifacts across builds, processes, and compiler bootstrap
stages, the object metadata schema tied to `KernelRef` **is an ABI**.

[Denotation](../DENOTATION.md) ·
[Composition is linking](../language/2026-09-09-composition-is-linking.md) ·
[Expression cost as a matrix](2026-12-22-expression-cost-is-a-matrix.md) ·
[Repository guide](../../AGENTS.md)

---

## 1. Denotational Principle

A `Kernel` is a pure function `D → R` (`docs/DENOTATION.md` §1). Composing
two kernels has two representations with the same denotation:

| Mechanism | Linking model | Boundary | What crosses the boundary |
|---|---|---|---|
| **Splicing / `expand_refs`** | **Static linking** | Collapsed into one DAG | Wire IR (`Canonical`) — full term for rewrites, `Dwrt`, fusion |
| **`ExprData::Ref` / `Apply`** | **Dynamic linking** | Preserved as a named unit | `KernelRef` contract (identity, signature, variance/cofactors, cost matrix) + realizations (`Option<Canonical>`, native `impls`) |

Today, `KernelStore` (`pixelflow-ir/src/store.rs`) holds live in-memory
`Kernel` ASTs keyed by process-local `KernelKey`s, and `passes::link` always
inlines. The moment a `Ref` crosses a compilation or process boundary —
an AOT `.o`/`.a` archive, a dynamically loaded `.so`/`.dylib`, or a
self-hosted Stage 2 compiler kernel — the compiler's internal assumptions
about a `Ref` become a binary interface.

One invariant governs all layers below:

> **One `linker/` module in `pixelflow-codegen`, pure IR in `pixelflow-ir`, no new crate.**
> `pixelflow-ir` stays 100% pure IR primitives (`ExprArena`, `Kernel`,
> `KernelRef`, `Canonical`). The entire `linker/` module — `v1alpha1` ABI,
> wire IR codec, `Contract`, `StaticLinker` (inlining + `.o`/`.a`),
> `DynamicLinker` (`KernelRef` + `.so`/`.dylib`), and native object emission
> & loading — lives directly in `pixelflow-codegen/src/linker/` (`mod.rs` +
> `intent.md`). Both `StaticLinker` and `DynamicLinker` share one `Contract`
> and one registry pair (`KernelStore` for semantic identity + optional IR,
> `jit_cache::linked` for native entrypoints).
>
> For AOT compilation from source, `pixelflow-frontend` (extracted from
> `pixelflow-compiler`) parses and lowers `.pf` files into `pixelflow-ir`
> kernels and feeds them into `pixelflow-codegen::linker` to emit `.o`/`.so`
> artifacts.

### 1.1 Versioning Policy: `linker::v1alpha1` & The Release Switch

All wire, C-ABI, and `KernelRef` contract types are exposed under
`pixelflow_codegen::linker::v1alpha1` and stamped with `ABI_MAGIC` and
`AbiVersion { major: 1, stage: AbiStage::Alpha(1) }`.

| Lifecycle Phase | `AbiStage` | Breaking Changes | Compatibility & Rejection Rule |
|---|---|---|---|
| **Pre-release (`v1alpha1`)** | `Alpha(1)` | **Allowed & expected.** No legacy compatibility shims are kept. | Loaders enforce strict exact `(major, stage)` equality and reject mismatches cleanly with `LinkerError::VersionMismatch`. |
| **Released (`v1`, switch flipped)** | `Stable` | **Forbidden within `v1`.** Only backward-compatible additive changes are allowed. | Any breaking change opens `v2alpha1` alongside `v1`; `v1` remains frozen. |

Flipping the release switch is a single explicit transition from
`AbiStage::Alpha(_)` to `AbiStage::Stable` once the container, wire IR,
`Contract`, and bootstrap fixed-point are proven end-to-end.

---

## 2. External C ABI (Host / FFI / Lattice Boundary)

Every host language (Rust, C, Swift, Zig, Python/ctypes, or a Stage 2
`build.rs` static archive) invokes a collapsed kernel and discovers its
metadata through C-ABI symbols.

### 2.1 `KernelFn` Calling Convention

One function signature on every native CPU target (`pixelflow-codegen/src/emit/executable.rs`):

```rust
pub type KernelFn = unsafe extern "C" fn(
    ctx: *const *const f32,
    out: *mut f32,
    pitch: usize,
);
```

| Parameter | x86-64 (SysV AMD64) | AArch64 (AAPCS64) | Contract |
|---|---|---|---|
| `ctx` | `rdi` | `x0` | Read-only pointer table; live for the call. |
| `out` | `rsi` | `x1` | Writable output plane; at least `(height - 1) * pitch + width` `f32` elements. |
| `pitch` | `rdx` | `x2` | Row stride of `out` in `f32` elements (`pitch >= width`). |

The loop nest, lane width, and partial-tail masking live inside the emitted
code. Every lane of every batch within `[0, width) × [0, height)` is stored;
a row's final partial batch stores only its active remainder.

### 2.2 `ctx` Memory Layout

Emitted machine code (`pixelflow-codegen/src/emit/select.rs`) reads three
fixed slots from `ctx`:

```text
ctx[0] : *const f32         // uniforms block, in ABI slot order (may be dummy if 0 uniforms)
ctx[1] : *const f32         // origin block: [x0, y0] (2 × f32)
ctx[2] : *const *const f32  // tables_dir: double-indirected; slot i is ctx[2][i]
```

Table-free kernels (`tables == 0`) address only `ctx[0]` and `ctx[1]`.

`CompiledKernel::call` (`emit/executable.rs`) also accepts a flat legacy
host layout `[table_0, ..., table_{T-1}, uniforms, origin]` and adapts it
via `call_tables` into `[uniforms, origin, tables_dir]` before invoking
`KernelFn`. Direct C/FFI callers and Stage 2 compiler kernels pass the
3-slot `[uniforms, origin, tables_dir]` layout directly (or `[uniforms,
origin]` when `tables == 0`).

### 2.3 Concurrency & Atomic Visibility for Table Gathers

Native table gathers read one naturally aligned 32-bit word per lane
(AArch64 scalar `ldr` or x86-64 `vgatherdps`), including masked lanes where
the hardware performs a load.

- Concurrent producers populating a table must use aligned relaxed atomic
  32-bit word stores and publish demanded samples (release/acquire barrier)
  before invoking `KernelFn`.
- No table backing memory may be aliased as a Rust `&[f32]` / `&mut [f32]`
  slice while another thread is concurrently populating it.

### 2.4 Placement & 4 KiB Alignment Invariant

Emitted native code is self-contained position-independent machine code
(text followed by 16-byte-aligned constant pool data, zero external calls,
zero external relocations).

- **Hard alignment rule:** every emitted `KernelFn` byte blob **must** be
  placed on a **4096-byte (4 KiB) boundary** (`#[repr(C, align(4096))]` in
  `emit/executable.rs`; section/symbol alignment `2^12` in `.o`/`.so`).
- **Why:** AArch64 `AdrpAdd` (`emit/aarch64.rs`) patches 4 KiB page deltas
  assuming buffer offset `0` starts on a 4 KiB page boundary. Misalignment
  corrupts constant-pool addressing.

### 2.5 C-Linkable Metadata Descriptor Symbol (`linker::v1alpha1`)

Any `.o`, `.a`, `.so`, or `.dylib` exports a C-ABI descriptor (`#[repr(C)]`,
defined in `pixelflow_codegen::linker::v1alpha1`) so any host language
(via C FFI) or `pixelflow-codegen::linker` loader can discover, verify, and
register kernels:

```rust
pub const ABI_MAGIC: [u8; 4] = *b"PFLK";

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiStage {
    Alpha(u8), // e.g. Alpha(1) => v1alpha1 (pre-release)
    Stable,    // v1 (frozen release switch)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbiVersion {
    pub major: u16,
    pub stage_kind: u8, // 0 = Alpha, 1 = Stable
    pub stage_num: u8,  // alpha ordinal (1 for v1alpha1); 0 for Stable
}

pub const ABI_VERSION: AbiVersion = AbiVersion {
    major: 1,
    stage_kind: 0,
    stage_num: 1,
}; // v1alpha1

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsaTag {
    Avx2   = 1,
    Avx512 = 2,
    Neon   = 3,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiKind {
    /// Whole-lattice C ABI: `KernelFn(ctx, out, pitch)`.
    Collapse  = 1,
    /// Reserved (L5): internal SIMD-batch kernel-to-kernel call ABI.
    BatchCall = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CEntryPoint {
    pub isa: IsaTag,
    pub abi: AbiKind,
    pub extent_kind: u8,       // 0 = Fixed([w, h]), 1 = Dynamic (reserved)
    pub _reserved: u8,
    pub extent: [u32; 2],      // [w, h] when extent_kind == 0; [0, 0] when Dynamic
    pub entry: KernelFn,       // 4 KiB-aligned symbol address
    pub code_len: usize,       // byte length of emitted machine code
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExternalKernelDesc {
    pub magic: [u8; 4],        // must equal ABI_MAGIC
    pub abi_version: AbiVersion, // exact match required; else LinkerError::VersionMismatch
    pub flags: u32,            // bit 0: has_ir_body, bit 1: has_cost_matrix
    pub portable_key: u64,     // stable structural + ABI digest (§3.1)
    pub cache_digest: u64,     // jit_cache::key_digest for primary Collapse entry
    pub tables: u32,           // declared table slot count
    pub uniforms: u32,         // declared uniform slot count
    pub entries_ptr: *const CEntryPoint,
    pub entries_len: usize,
    pub meta_ptr: *const u8,   // pointer to .pixelflow encoded KernelRef Contract (§3.2)
    pub meta_len: usize,
}
```

A shared object or archive also exports a manifest symbol
(`pixelflow_kernel_manifest() -> CManifest { ptr: *const *const ExternalKernelDesc, len: usize }`)
for bulk registration on `dlopen` or startup.

### 2.6 Static vs. Dynamic Linker Interfaces (`pixelflow-codegen/src/linker/`)

Behind `pixelflow_codegen::linker`, static and dynamic linking are distinct
interfaces over the same `Contract`:

- **`StaticLinker`** (`linker::static_link`): resolves `Ref`/`Apply`
  statically — either by inlining decoded wire IR (`InliningLinker`,
  delegating to `pixelflow_ir::passes::{expand_refs, link, expand_applies, open_calls}`)
  or by emitting and binding static native object archives (`.o`/`.a`).
- **`DynamicLinker`** (`linker::dynamic_link`): manages runtime `KernelRef`
  units in `KernelStore`, registers loaded `.so`/`.dylib` manifests via
  `ExternalKernelDesc`, and resolves native entrypoints for `isa::detect()`
  without forcing IR expansion.

---

## 3. Internal ABIs

Inside PixelFlow, three distinct internal contracts sit behind the C ABI.

### 3.1 Static-Link ABI (Wire IR & Portable Identity)

The static-link wire format is a versioned envelope around `Term::canonical`
(`pixelflow-ir/src/key.rs`). All multi-byte integers are little-endian.

#### Canonical Post-Order Node Stream (`ABI_MAGIC` + `ABI_VERSION = v1alpha1`)

Nodes are emitted in post-order from the root; each node receives a dense
canonical ID `0, 1, ...` (`u32`) and references only strictly smaller IDs.
The final node emitted is the root.

| Tag | Variant (`ExprData`) | Payload (after 1-byte tag) |
|---:|---|---|
| `0` | `Var(u8)` | `var: u8` (`0 = X`, `1 = Y`, `4..=63` fold binder; `2..=3` retired axes, `>= 64` rejected) |
| `1` | `Const(Lit::Real(f32))` | `bits: u32` (`f32::to_bits()`) |
| `2` | `Param(u8)` | `param: u8` |
| `3` | `Op(op)` (1 child) | `op: u8` (`OpKind::marshal`), `c0: u32` |
| `4` | `Op(op)` (2 children) | `op: u8`, `c0: u32`, `c1: u32` |
| `5` | `Op(op)` (3 children) | `op: u8`, `c0: u32`, `c1: u32`, `c2: u32` |
| `6` | `Op(op)` (n-ary) | `op: u8`, `count: u16`, `c0..c_{n-1}: [u32; n]` |
| `7` | `Buffer(b)` | `slot: u16`, `width: u32`, `height: u32` |
| `8` | `Uniform(u)` | `slot: u64` |
| `9` | `Ref(r)` | `referent_key: u64` |
| `10` | `Reduce(header)` | `header_bits: u128` (`FoldHeader::to_bits`), `body: u32`, `bound_vals: [u32; arity - 1]` |
| `11` | *(retired: `Guard`)* | Reserved — never reused; decoder rejects. |
| `12` | *(retired: `Write`)* | Reserved — never reused; decoder rejects. |
| `13` | `Const(Lit::Mask(bool))` | `value: u8` (`0` or `1`) |
| `14` | `Apply(r)` | `referent_key: u64`, `cx: u32`, `cy: u32` |
| `15` | `Const(Lit::Int(i32))` | `value: i32` (little-endian two's complement) |
| `16` | `Precision(proof)` | `proof_bytes` (`Precision::write`), `children: [u32; 1 + alternatives.len()]` |

`ExprData::Placeholder` is forbidden in canonical streams (panics on encode;
unrepresentable on decode).

#### Portable Identity vs. Process-Local Identity

Today, `KernelKey::of_canonical` (`pixelflow-ir/src/key.rs`) digests
`form.key` **plus** `form.buffers` and `form.uniforms` (which embed
process-local minted `BufferIdentity(u32)` and `UniformIdentity(u64)`). That
prevents a `Ref` from surviving across processes (`pixelflow-frontend/src/emit/arena.rs`).

The Static-Link ABI separates the two projections cleanly:

- **Portable identity (`PortableKey: u64`)**: `fnv1a64` + SplitMix64 over
  `ABI_VERSION`, the typed I/O signature (§3.2), the `Canonical::key` byte
  stream (with `Ref`/`Apply` referencing callees by `PortableKey`), buffer
  extents `(width, height)` in dense slot order, and uniform defaults/sorts
  in dense slot order — **never** process-local minted IDs.
- **Process-local identity (`KernelKey: u64`)**: unchanged for in-process
  `KernelStore` interning of live memory bindings; when decoding an imported
  wire unit, fresh `BufferIdentity`/`UniformIdentity` values are minted for
  its declared slots (or bound to caller-supplied slots), and any carried
  table payload (`Vec<f32>` per buffer slot, optional in the wire envelope)
  is attached to the reconstructed `Kernel`.

#### Round-Trip Decoding Contract

A `Canonical` decoder (`pixelflow_codegen::linker::wire`) must validate:
1. `ABI_MAGIC` and `ABI_VERSION` match exactly (otherwise `LinkerError::VersionMismatch`); no retired tags (`11`, `12`) or unknown tags.
2. Every `OpCode` passes `OpKind::unmarshal`; child count matches op arity
   and `FoldHeader::arity`.
3. Every child canonical ID is `< current_node_id` (acyclic by construction).
4. Every `Ref`/`Apply` target key resolves in the bundle's transitive table
   or `KernelStore` (topologically ordered, callees before callers).
5. The byte stream is consumed exactly with no trailing garbage.

Decoding is deterministic: re-encoding a decoded term produces the identical
`Canonical::key` byte stream.

### 3.2 Dynamic-Link ABI (`KernelRef` Contract)

When a kernel is referenced dynamically (`.o`, `.so`/`.dylib`, or in-process
`by_ref`), its `KernelRef` points to a **Contract** plus **Realizations**:

```text
KernelUnit
├── contract : Contract                  // ALWAYS present (portable)
│   ├── portable_key : PortableKey       // 64-bit structural + ABI digest
│   ├── signature    : KernelSignature   // typed I/O & slot schema
│   │   ├── domain   : DomainSort        // R² | Z² | Lattice(w, h)
│   │   ├── range    : RangeSort         // Real | Int | Mask | Record([FieldSort])
│   │   ├── uniforms : [UniformSchema]   // (sort: Real | Count, default: Option<f32>) in slot order
│   │   └── buffers  : [BufferSchema]    // (width: u32, height: u32) in slot order
│   ├── dependencies : DependencySummary // output/factor variance + formal→actual pullback map
│   ├── cost_matrix  : Option<CostMatrix>// sparse M[S, op] counts (2026-12-22 proposal)
│   └── assumptions  : AssumptionFlags   // total, pure, no_dwrt_required, domain_guards
└── realizations
    ├── body  : Option<CanonicalBody>    // optional Static-Link wire IR (+ carried tables)
    └── impls : [NativeImpl]             // keyed by (IsaTag, AbiKind, ExtentSpec)
```

**Why every field is load-bearing:**
- **`signature`**: closes the gap where `Ty` exists only in
  `pixelflow-compiler/src/sema/` (`docs/DENOTATION.md` §9). Allows `kernel!`
  and `pixelflow-ir` to typecheck calls to imported native kernels without
  seeing their body.
- **`dependencies`**: allows `variance::transfer` (`pixelflow-ir/src/variance.rs`)
  and `applications.rs` pullback pricing to work when `body` is `None` (opaque
  `.o`/`.so`) or without re-walking the IR DAG.
- **`cost_matrix`**: stores sparse `M[S, op]` rows per projection `S`
  (`docs/compiler/2026-12-22-expression-cost-is-a-matrix.md`), letting
  extraction price `ENode::Ref` as `vᵀ M w` (or native call cost) for any
  schedule, extent, or target — replacing both `ENode::Ref => 0` in
  `pixelflow-search/src/egraph/cost.rs` and the per-tile body re-walk in
  `pixelflow-search/src/runtime/tiles/applications.rs`.
- **`body` + `impls`**: unifies all linking modes in extraction:
  - If `body` is `Some` and the extractor chooses **inline** (or `Dwrt`
    crosses the `Ref`), `passes::link` splices the decoded body.
  - If `Dwrt` crosses a `Ref` with `body == None`, compilation refuses by
    name (an opaque native symbol has no symbolic derivative).
  - If a matching `NativeImpl` exists and extraction chooses **keep `Ref`**,
    no expansion occurs; the host or codegen invokes the native symbol.

### 3.3 Internal Kernel-to-Kernel Call ABI (`AbiKind::BatchCall`, Reserved / L5)

Today, only `AbiKind::Collapse` with `ExtentSpec::Fixed([w, h])` is emitted.
Two additional internal execution ABIs are reserved in the container schema
so `ExternalKernelDesc` and `KernelUnit` do not hardcode fixed-extent C
collapse:

1. **`AbiKind::Collapse` + `ExtentSpec::Dynamic` (reserved)**:
   whole-lattice collapse with runtime `[width, height]` passed in `ctx`,
   supporting terminal resize without re-emission
   (`2026-12-22-expression-cost-is-a-matrix.md`).
2. **`AbiKind::BatchCall` (L5, reserved)**:
   per-SIMD-batch kernel-to-kernel call for surviving `Ref`/`Apply` nodes
   inside a caller's loop nest (`composition-is-linking.md` §5.2, §8):
   - Arguments `(x_vec, y_vec)` and return value(s) pass directly in
     target SIMD registers (`ymm0..1`/`zmm0..1`/`v0..1` -> `ymm0`/`zmm0`/`v0`)
     plus `ctx` pointer; caller/callee register-save sets are defined per
     `IsaTag` inside `pixelflow-codegen`.
   - Never exposed as C ABI; strictly an internal ABI between PixelFlow-emitted
     code units of the same `IsaTag`.

---

## 4. Object & Shared-Object Container Binding (`.o` / `.a` / `.so` / `.dylib`)

Native object files and shared libraries carry code and metadata in standard
platform sections — no bespoke archive format is required.

### 4.1 Section Layout

| Content | Linux (ELF) | macOS (Mach-O) | Alignment | Flags |
|---|---|---|---|---|
| Native tier code (`KernelFn`) | `.text` | `__TEXT,__text,regular,pure_instructions` | **4096 B** (`2^12`) | `RX` (executable, read-only) |
| Encoded `Contract` + optional wire IR | `.pixelflow` | `__DATA,__pixelflow` (or `__TEXT,__pixelflow`) | 8 B | `R` (read-only) |
| C descriptors (`ExternalKernelDesc`) | `.rodata` / `.data.rel.ro` | `__DATA_CONST,__const` | 8 B | `R` (relocated symbol ptrs) |

### 4.2 Symbol Naming & Zero-Relocation PIC

- Code symbols: `pf_k_<portable_key_hex>_<isa>_<abi>_<w>x<h>` (4 KiB-aligned).
- Descriptor symbols: `pf_desc_<portable_key_hex>`.
- Manifest symbol (per object/dylib): `pf_manifest_<unit_name>` (or
  `pixelflow_kernel_manifest` for a standalone `.so`/`.dylib`).
- **Zero-relocation code body:** inside each `pf_k_*` function, every jump
  and constant-pool load is PC-relative (`emit/asm.rs`). Only the
  `ExternalKernelDesc` / `CEntryPoint` tables carry standard linker
  relocations pointing to `pf_k_*` and `.pixelflow` bytes.

### 4.3 Loading & Registration (Retiring Ad-Hoc Glue)

Both static linking (`.o`/`.a` via `extern "C"`) and dynamic loading
(`.so`/`.dylib` via `dlopen`/`dlsym` on `pixelflow_kernel_manifest`) feed the
exact same registration function:

1. Verify `desc.magic == ABI_MAGIC` and `desc.abi_version == ABI_VERSION`
   (failing cleanly with `LinkerError::VersionMismatch` on any mismatch).
2. Decode `desc.meta_ptr[..meta_len]` into `Contract` + `Option<CanonicalBody>`.
3. Intern the `KernelUnit` into `KernelStore` (producing an ordinary
   `KernelRef` whose mathematical identity is preserved).
4. Select the entry matching `isa::detect()` (for `AbiKind::Collapse`) and
   wrap `(entry.entry as *const u8, entry.code_len)` as `StaticKernel`
   (`Pages::Linked`, zero-copy, never `munmap`ped). Because `StaticKernel`
   carries `&'static [u8]` and `Pages::Linked` owns no library handle, any
   `dlopen`ed `.so`/`.dylib` mapped through `Pages::Linked` must stay
   resident for the process lifetime (never `dlclose`d / `RTLD_NODELETE`);
   unloadable libraries would require a separate `Pages::Dynamic` variant
   owning an `Arc` to the library handle.
5. Install into `jit_cache::linked` under `(key, shape, cache_digest)`.

This directly retires `pixelflow-svg`'s `FrozenLayer` reconstruction hack
(`pixelflow-graphics/src/svg.rs:432-490`): an AOT SVG layer is simply an
imported `KernelRef` with `body: Some(...)` and pre-linked `Collapse` impls.

---

## 5. Bootstrapping & Crate-DAG Invariants

Self-hosting compiler kernels inside `pixelflow-search` or
`pixelflow-codegen` cannot introduce Cargo dependency cycles
(`pixelflow-codegen → pixelflow-search → pixelflow-ir`, and
`pixelflow-core → {pixelflow-search, pixelflow-codegen}`).

### 5.1 Two-Place Layout (`pixelflow-ir` Pure IR + `pixelflow-codegen/src/linker/`)

There is **no** separate `pixelflow-linker` crate:

- **`pixelflow-ir`** stays 100% pure IR primitives (`ExprArena`, `Kernel`,
  `KernelRef`, `Canonical`, `passes`), keeping
  `cargo check -p pixelflow-ir --no-default-features` green with zero
  object-file, ABI, or C-FFI machinery.
- **`pixelflow-codegen/src/linker/`** (`mod.rs`, `intent.md`, `v1alpha1.rs`,
  `wire.rs`, `static_link.rs`, `dynamic_link.rs`, plus native `.o`/`.a` and
  `.so`/`.dylib` emission/loading) owns the entire `v1alpha1` ABI, wire IR
  codec, `Contract`, `KernelFn` (`unsafe extern "C" fn`), `StaticLinker`,
  and `DynamicLinker`.
- **`pixelflow-frontend`** (extracted from `pixelflow-compiler`) parses and
  lowers `.pf` files into `pixelflow-ir` kernels and hands them to
  `pixelflow-codegen::linker` for AOT `.o`/`.so` emission.

**Why `pixelflow-search` does not need to import the linker:**
1. **Inline-vs-call optimization:** `pixelflow-codegen` passes `Contract`
   facts (cost matrix, variance, native call cost) down into
   `pixelflow-search` through a trait or callback parameter (the same
   pattern `Prices` / `offer` uses in `applications.rs` today).
2. **Stage 2 bootstrapped compiler kernels:** `pixelflow-search`'s `build.rs`
   links the Stage 1 static `.a` archive, and `pixelflow-search` declares
   and calls the pure C `extern "C"` symbol directly ("every language speaks
   C") — zero Rust crate dependency on `pixelflow-codegen`.

### 5.2 Platform Encapsulation (`AGENTS.md` Three-Seam Rule)

`AGENTS.md` restricts CPU ISA / OS target selection to three seams, of which
CPU ISA lives exclusively in `pixelflow-codegen/src/mod.rs`.

- Lower crates (`pixelflow-search`, `pixelflow-ir`) **must never** add
  `cfg(target_arch)` or CPUID checks to choose between AVX2, AVX-512, and
  NEON symbols.
- Instead, a Stage 1 static archive either:
  - exports a single target-resolved `extern "C"` dispatcher/symbol per
    kernel built by the target-aware Stage 1 emitter, or
  - registers its `ExternalKernelDesc` slice through a hook supplied by
    `pixelflow-codegen` at process startup (where `isa::detect()` already
    lives).

### 5.3 Stage 0 → Stage 1 → Stage 2 Fixed-Point Contract

1. **Stage 0 (Seed)**: pure-Rust build of the full workspace with no
   bootstrapped archives (`cfg(not(has_bootstrapped_kernels))`). Cold builds
   and cross-compilation always succeed with pure-Rust fallbacks.
2. **Stage 1 (AOT Producer)**: an out-of-band tool above the compiler DAG
   (`xtask` / `pixelflow-pipeline`, using `pixelflow-frontend` +
   `pixelflow-codegen::linker`) compiles the compiler's own `.pf` kernels
   for `Isa::ALL`, emitting native `.o`/`.a` artifacts conforming to §2 and
   §4 with pure C `extern "C"` entrypoints.
3. **Stage 2 (Self-Hosted)**: `pixelflow-search` / `pixelflow-codegen`
   `build.rs` links the Stage 1 `.a` archive (`cargo:rustc-link-lib=static=...`)
   and binds the exported `extern "C"` symbols directly — zero Cargo cycle
   and zero dependency from `pixelflow-search` on `pixelflow-codegen`.
4. **Fixed-Point Check**: running Stage 1 built from Stage 2 must emit
   byte-identical `.text` code and identical `portable_key` / `cache_digest`
   values as Stage 1 built from Stage 0.

---

## 6. Current Gaps & Compatibility Table

| ABI Component | Status at `ff20cbfd1` | Gap / Planned Slice |
|---|---|---|
| `KernelFn` C ABI (`ctx, out, pitch`) | Implemented (`emit/executable.rs`, `emit/select.rs`) | Exported as `unsafe extern "C" fn` under `pixelflow_codegen::linker::v1alpha1` (**Slice 1**). |
| 4 KiB-aligned PIC emission (`Machine.code`) | Implemented (`emit/asm.rs`, `Page<N>`) | Emitted directly into ELF/Mach-O `.o` sections with `align(4096)` (**Slice 3**). |
| `Canonical` wire encoder (tags `0..=16`) | Implemented (`pixelflow-ir/src/key.rs`) | Versioned envelope, `PortableKey` (excluding minted IDs), and round-trip decoder (**Slice 1**). |
| `KernelRef` / `KernelStore` | Mandatory live `Kernel` body; process-local `KernelKey` (`store.rs`) | Split into `Contract` + `Option<Kernel>` + `TargetImpls` (**Slice 2**). |
| Typed I/O signature on IR / `Ref` | Lives only in `pixelflow-frontend/src/sema/` (`DENOTATION.md` §9) | Carried as `KernelSignature` on `Contract` (**Slice 2**). |
| `Ref` variance & cost pricing | Walks body (`variance.rs`); `ENode::Ref => 0` (`cost.rs`) + ad-hoc `Prices` (`applications.rs`) | Read `DependencySummary` + sparse `CostMatrix` from `Contract` (**Slice 2**). |
| `jit_cache` / `link_signature` | Eagerly calls `self.linked()` (`kernel.rs`, `jit_cache.rs`) | Key opaque `Ref`s by `PortableKey` without forcing expansion (**Slice 2**). |
| `.o`/`.a`/`.so`/`.dylib` emission & loading | Implemented in `pixelflow-codegen::linker` | Object emitter + `dlopen`/static descriptor loader registering into `KernelStore` + `jit_cache::linked` (**Slice 3**). |
| `kernel!` external `Ref` emission | Panics on `Ref`/`Apply` (`pixelflow-frontend/src/emit/arena.rs`) | Emit portable `ExternalKernelDesc` / `Ref` references (**Slice 3–4**). |
| L5 `AbiKind::BatchCall` lowering | Unbuilt (`program/lower.rs` panics on surviving `Ref`/`Apply`) | Reserved in `AbiKind`; add call lowering in `pixelflow-codegen` (**Slice 4+**). |
| Stage 0 → 1 → 2 bootstrap | Unbuilt | `xtask bootstrap` + Stage 2 `build.rs` static linking + fixed-point CI check (**Slice 4**). |
