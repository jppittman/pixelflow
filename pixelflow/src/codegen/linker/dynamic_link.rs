//! Dynamic linking: registering and resolving kernel units by [`Contract`].
//!
//! A dynamically linked kernel unit crosses a boundary as a [`Contract`] plus
//! optional realizations (`Option<Kernel>` IR body, bridged to
//! [`crate::ir::KernelStore`] / [`KernelRef`], and target-tagged
//! [`NativeImpl`] entrypoints). Opaque units (`body: None`) carry full
//! variance, signature, and cost-matrix metadata so analysis and extraction
//! remain sound without an IR body.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use crate::ir::kind::OpMap;
use crate::ir::{Kernel, KernelKey, KernelRef, KernelStore, LatticeShape};
use crate::search::runtime::tiles::invocation::{
    LinkOracle, Protocol, RefContract, RefCut, RefFactorization,
};

use crate::codegen::emit::CompiledKernel;
use crate::codegen::jit_cache::{CacheKey, Plan, TileQuery, plan};
use crate::codegen::linker::object::{UnitMetadata, decode_metadata};
use crate::codegen::linker::v1alpha1::{
    ABI_MAGIC, ABI_VERSION, AbiKind, AbiVersion, Contract, ExportBinding, ExtentSpec,
    ExternalKernelDesc, FLAG_HAS_COST_MATRIX, FLAG_HAS_FACTORIZATION, FLAG_HAS_IR_BODY,
    Factorization, ImplTarget, LinkerError, NativeImpl, PortableKey,
};
use crate::codegen::linker::wire::decode_term;

/// One exported entry returned by loading a manifest or shared object.
///
/// Pairs the library's own [`ExportBinding`] (exported name and
/// declaration-order parameter-to-slot map) with the committed [`LinkedUnit`]
/// (whose [`Contract`] and [`PortableKey`] describe the shared computation).
#[derive(Clone, Debug)]
pub struct LoadedExport {
    /// How this manifest entry names and binds the kernel's parameters.
    pub export: ExportBinding,
    /// The registered computation unit backing this export.
    pub unit: LinkedUnit,
}

/// A registered kernel unit inside a [`DynamicLinker`] / [`LinkRegistry`].
#[derive(Clone)]
pub struct LinkedUnit {
    /// Portable semantic contract of this unit.
    pub contract: Contract,
    /// Optional IR body (`None` for opaque native-only units).
    pub body: Option<Kernel>,
    /// The process-local name of either a definition or an import.
    pub kernel_ref: KernelRef,
    /// Native target realizations attached to this unit.
    pub impls: Vec<NativeImpl>,
}

impl fmt::Debug for LinkedUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LinkedUnit")
            .field("contract", &self.contract)
            .field("has_body", &self.body.is_some())
            .field("kernel_ref", &self.kernel_ref)
            .field("impls", &self.impls)
            .finish()
    }
}

impl Contract {
    pub(super) fn import(&self) -> KernelRef {
        KernelStore::import(
            self.portable_key.bits(),
            self.dependencies.variance,
            self.signature.range.clone(),
        )
    }
}

impl LinkedUnit {
    /// Instantiate an independently bindable word entry without decoding
    /// source IR. The symbol is shared, argument identities are per instance.
    pub fn word_kernel(&self) -> Result<Kernel<crate::Word>, LinkerError> {
        self.import(super::RangeSort::Int)
    }

    /// Instantiate a scalar entry with the same private ABI as a packed entry.
    pub fn real_kernel(&self) -> Result<Kernel, LinkerError> {
        self.import(super::RangeSort::Real)
    }

    fn import<T>(&self, expected: super::RangeSort) -> Result<Kernel<T>, LinkerError> {
        use crate::ir::arena::{BufferDecl, BufferIdentity, UniformDecl, UniformIdentity};
        let signature = &self.contract.signature;
        if signature.range != expected {
            return Err(LinkerError::InvalidNativeImpl(
                "linked kernel result type mismatch",
            ));
        }
        Ok(Kernel::imported(
            self.contract.import(),
            signature.uniforms.iter().map(|s| UniformDecl {
                id: UniformIdentity::mint_admitting_at_stage(s.admits, s.stage),
                default: s.default,
            }),
            signature.buffers.iter().map(|s| BufferDecl {
                id: BufferIdentity::mint(),
                width: s.width,
                height: s.height,
            }),
        ))
    }

    /// Select the best matching [`NativeImpl`] on this unit for `target`.
    ///
    /// Prefers an exact `target.extent` match; falls back to
    /// [`ExtentSpec::Dynamic`] if a fixed extent was requested and a dynamic
    /// realization is present.
    #[must_use]
    pub fn select_impl(&self, target: ImplTarget) -> Option<&NativeImpl> {
        let mut dynamic_fallback = None;
        for candidate in &self.impls {
            if candidate.isa != target.isa || candidate.abi != target.abi {
                continue;
            }
            if candidate.extent == target.extent {
                return Some(candidate);
            }
            if candidate.extent == ExtentSpec::Dynamic && dynamic_fallback.is_none() {
                dynamic_fallback = Some(candidate);
            }
        }
        dynamic_fallback
    }
}

/// Dynamic linker interface for registering and resolving kernel units.
pub trait DynamicLinker {
    /// Register a kernel unit with its [`Contract`], optional IR `body`, and
    /// native `impls`, returning the registered [`LinkedUnit`].
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::Collision`] if a different contract is already
    /// registered under `contract.portable_key`.
    fn register_unit(
        &self,
        contract: Contract,
        body: Option<Kernel>,
        impls: Vec<NativeImpl>,
    ) -> Result<LinkedUnit, LinkerError>;

    /// Register an opaque native-only kernel unit (`body: None`).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::register_unit`].
    fn register_opaque(
        &self,
        contract: Contract,
        impls: Vec<NativeImpl>,
    ) -> Result<LinkedUnit, LinkerError> {
        self.register_unit(contract, None, impls)
    }

    /// Look up a registered [`LinkedUnit`] by its [`PortableKey`].
    #[must_use]
    fn lookup(&self, key: PortableKey) -> Option<LinkedUnit>;

    /// Select the best matching [`NativeImpl`] for `key` at `target`.
    #[must_use]
    fn select_impl(&self, key: PortableKey, target: ImplTarget) -> Option<NativeImpl> {
        self.lookup(key)
            .and_then(|unit| unit.select_impl(target).copied())
    }
}

/// Validate the `#[repr(C)]` header fields of an [`ExternalKernelDesc`]
/// against [`ABI_MAGIC`] and [`ABI_VERSION`] without performing any OS calls.
///
/// # Errors
///
/// Returns [`LinkerError::InvalidMagic`] if `desc.magic != ABI_MAGIC`,
/// [`LinkerError::VersionMismatch`] if `desc.abi_version != ABI_VERSION.to_u32()`,
/// or [`LinkerError::InvalidNativeImpl`] if reserved fields are non-zero or a
/// non-zero length is paired with a null pointer.
pub const fn validate_external_desc(desc: &ExternalKernelDesc) -> Result<AbiVersion, LinkerError> {
    if desc.magic[0] != ABI_MAGIC[0]
        || desc.magic[1] != ABI_MAGIC[1]
        || desc.magic[2] != ABI_MAGIC[2]
        || desc.magic[3] != ABI_MAGIC[3]
    {
        return Err(LinkerError::InvalidMagic { found: desc.magic });
    }
    if desc.abi_version != ABI_VERSION.to_u32() {
        return Err(LinkerError::VersionMismatch {
            expected: ABI_VERSION,
            found_raw: desc.abi_version,
        });
    }
    if desc._reserved != 0 {
        return Err(LinkerError::InvalidNativeImpl(
            "ExternalKernelDesc has non-zero reserved field",
        ));
    }
    if desc.name_len > 0 && desc.name_ptr.is_null() {
        return Err(LinkerError::InvalidNativeImpl(
            "ExternalKernelDesc has non-zero name_len with null name_ptr",
        ));
    }
    if desc.params_len > 0 && desc.params_ptr.is_null() {
        return Err(LinkerError::InvalidNativeImpl(
            "ExternalKernelDesc has non-zero params_len with null params_ptr",
        ));
    }
    if desc.entries_len > 0 && desc.entries_ptr.is_null() {
        return Err(LinkerError::InvalidNativeImpl(
            "ExternalKernelDesc has non-zero entries_len with null entries_ptr",
        ));
    }
    if desc.meta_len > 0 && desc.meta_ptr.is_null() {
        return Err(LinkerError::InvalidNativeImpl(
            "ExternalKernelDesc has non-zero meta_len with null meta_ptr",
        ));
    }
    Ok(ABI_VERSION)
}

/// Compile-cache slot and expected build digest for [`LinkRegistry::install_compiled`].
#[derive(Clone, Copy)]
pub struct CompiledSlot<'a> {
    /// Source kernel implemented by the linked code.
    pub kernel: &'a Kernel,
    /// Lattice shape the linked code was compiled at.
    pub shape: LatticeShape,
    /// Expected [`crate::codegen::jit_cache::key_digest`] for `(kernel, shape)`.
    pub digest: u64,
}

/// Build-time linked `v1alpha4` kernel unit descriptor: `.pixelflow` metadata
/// paired with its static native tiers (`__static_tiers!`).
///
/// The target supplies its native tiers or SIMD module and its device program.
#[derive(Clone, Copy, Debug)]
pub struct StaticUnitDesc {
    /// The tile shape `[width, height]` the code's loops run over.
    pub extent: [u32; 2],
    /// Stable 64-bit `v1alpha4` [`PortableKey`] digest.
    pub portable_key: u64,
    /// The compile cache's key digest for that unit at `extent`.
    pub cache_digest: u64,
    /// `v1alpha4` [`ExternalKernelDesc::flags`] bitmask.
    pub flags: u32,
    /// Declared buffer/table slot count.
    pub tables: u32,
    /// Declared uniform slot count.
    pub uniforms: u32,
    /// Serialized `v1alpha4` `.pixelflow` metadata (`Contract` + `WireIr`).
    pub metadata: &'static [u8],
    /// Build-time linked native tiers for the current target (`__static_tiers!`).
    pub tiers: crate::codegen::aot::LinkedTiers,
    /// Private row entries. Their ABI appends two schedule coordinates.
    pub spans: &'static [(u32, crate::codegen::aot::LinkedTiers)],
}

/// Header fields and `.pixelflow` metadata bytes for validating a build-time
/// [`StaticUnitDesc`].
struct UnitMeta<'a> {
    portable_key: u64,
    cache_digest: u64,
    flags: u32,
    tables: u32,
    uniforms: u32,
    metadata: &'a [u8],
}

#[derive(Default)]
struct RegistryState {
    by_portable: HashMap<PortableKey, LinkedUnit>,
    by_kernel_key: HashMap<KernelKey, PortableKey>,
    compiled: HashMap<CacheKey, (Option<PortableKey>, Arc<CompiledKernel>)>,
    // A body-free image cannot reconstruct a process-local CacheKey until
    // the caller supplies its actual arguments and the complete term.
    spans: HashMap<PortableKey, Vec<(LatticeShape, Arc<CompiledKernel>)>>,
    // A device installation outlives individual argument bindings. Each
    // definition has distinct plane and surface entries, independent of extent.
    devices: HashMap<PortableKey, (usize, crate::codegen::aot::LinkedTiers)>,
    images: HashMap<(u64, LatticeShape), HashMap<PortableKey, Arc<CompiledKernel>>>,
}

/// Thread-safe dynamic link registry holding [`Contract`]s, optional IR bodies
/// (bridged to [`KernelStore`] / [`KernelRef`]), [`NativeImpl`]s, and
/// precompiled `CompiledKernel` realizations indexed by compile-cache key.
///
/// Use [`LinkRegistry::global`] for the process-global linker registry shared
/// across runtime linking, `dlopen` loading, compile-cache lookup, and e-graph
/// LTO (`LinkOracle`), or [`LinkRegistry::new`] for an isolated registry.
#[derive(Default)]
pub struct LinkRegistry {
    state: RwLock<RegistryState>,
}

#[derive(Clone, Copy)]
pub(crate) enum DeviceTarget {
    Samples,
    Words,
    Surface,
}

impl RegistryState {
    // An unadorned import names the exported entry itself. Its wrapper has
    // a different structural hash and supplies no argument bindings.
    fn imported_entry(&self, kernel: &Kernel) -> Option<PortableKey> {
        let crate::ir::ExprData::Ref(reference) = kernel.root().get() else {
            return None;
        };
        let owner = PortableKey::from_bits(reference.import()?);
        let signature = &self.by_portable.get(&owner)?.contract.signature;
        let slots = &kernel.link_signature().expanded;
        assert!(
            signature.buffers.iter().copied().eq(slots
                .buffers
                .iter()
                .copied()
                .map(super::BufferSchema::from_decl)),
            "import buffer signature mismatch"
        );
        assert!(
            signature.uniforms.iter().cloned().eq(slots
                .uniforms
                .iter()
                .copied()
                .map(super::UniformSchema::from_decl)),
            "import uniform signature mismatch"
        );
        Some(owner)
    }
}

impl LinkRegistry {
    /// Return the single process-global [`LinkRegistry`].
    #[must_use]
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<LinkRegistry> = OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    /// Create an empty, isolated [`LinkRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Derive a [`Contract`] from `kernel` and register it with `impls`.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::Collision`] if a different contract occupies the
    /// derived [`PortableKey`].
    pub fn register_kernel(
        &self,
        kernel: &Kernel,
        impls: Vec<NativeImpl>,
    ) -> Result<LinkedUnit, LinkerError> {
        let contract = Contract::from_kernel(kernel);
        self.register_unit(contract, Some(kernel.clone()), impls)
    }

    /// Look up a registered unit by its process-local [`KernelKey`].
    #[must_use]
    pub fn lookup_by_kernel_key(&self, key: KernelKey) -> Option<LinkedUnit> {
        let guard = self.state.read().expect("LinkRegistry: lock poisoned");
        let portable = guard.by_kernel_key.get(&key)?;
        guard.by_portable.get(portable).cloned()
    }

    /// Resolve a name independently of the availability of an inline body.
    ///
    /// # Errors
    /// An unknown symbol has no contract in this registry.
    pub fn resolve_ref(&self, key: PortableKey) -> Result<KernelRef, LinkerError> {
        let guard = self.state.read().expect("LinkRegistry: lock poisoned");
        guard
            .by_portable
            .get(&key)
            .map(|unit| unit.kernel_ref.clone())
            .ok_or(LinkerError::UnresolvedRef { key })
    }

    /// Install precompiled host code for `slot` (`kernel` at `shape`, verified
    /// against `slot.digest`), making it the compiled realization served for
    /// that key.
    ///
    /// When invoked on [`LinkRegistry::global`], any already-resident compile
    /// cache entry for the key whose row slot is still empty is seeded with the
    /// installed handle.
    ///
    /// # Panics
    ///
    /// Panics before calling `build` if `slot.digest` disagrees with the
    /// kernel's key digest at `slot.shape`.
    pub fn install_compiled(
        &self,
        slot: CompiledSlot<'_>,
        build: impl FnOnce(usize) -> CompiledKernel,
    ) -> Arc<CompiledKernel> {
        let Plan { buffers, key, .. } = plan(slot.kernel, slot.shape);
        assert_eq!(
            key.digest(),
            slot.digest,
            "linked code for a {:?} lattice was compiled from a different kernel or pricing checkpoint than the one \
             linking it; rebuild the crate that emitted it",
            slot.shape.extent()
        );
        let owner = Some(Contract::from_kernel(slot.kernel).portable_key);
        let code = Arc::new(build(buffers.len()));
        {
            let mut guard = self.state.write().expect("LinkRegistry: lock poisoned");
            guard
                .compiled
                .insert(key.clone(), (owner, Arc::clone(&code)));
        }
        // Release `self.state` before touching `jit_cache` so the two locks are never nested.
        if core::ptr::eq(self, Self::global()) {
            crate::codegen::jit_cache::seed_resident_rows(&key, &code);
        }
        code
    }

    /// Look up a precompiled row realization by internal [`CacheKey`].
    pub(crate) fn lookup_compiled(&self, key: &CacheKey) -> Option<Arc<CompiledKernel>> {
        self.state
            .read()
            .expect("LinkRegistry: lock poisoned")
            .compiled
            .get(key)
            .map(|(_, code)| Arc::clone(code))
    }

    /// Look up a precompiled row realization for `kernel` at `shape`.
    #[must_use]
    pub fn lookup_compiled_kernel(
        &self,
        kernel: &Kernel,
        shape: LatticeShape,
    ) -> Option<Arc<CompiledKernel>> {
        let signature = plan(kernel, shape);
        let key = &signature.key;
        let state = self.state.read().expect("LinkRegistry: lock poisoned");
        if let Some((_, code)) = state.compiled.get(key) {
            return Some(Arc::clone(code));
        }
        if state.images.is_empty() {
            return None;
        }
        if let Some(owner) = state.imported_entry(kernel) {
            return state.images.iter().find_map(|((_, extent), images)| {
                (*extent == shape)
                    .then(|| images.get(&owner).cloned())
                    .flatten()
            });
        }
        let digest = key.digest();
        let candidates = state.images.get(&(digest, shape))?;
        let owner = Contract::for_image(kernel).portable_key;
        let code = candidates.get(&owner)?;
        assert_eq!(
            state.by_portable[&owner].contract.signature.buffers.len(),
            signature.buffers.len(),
            "linked table layout mismatch"
        );
        Some(Arc::clone(code))
    }

    pub(crate) fn spans(
        &self,
        kernel: &Kernel,
    ) -> Option<Vec<(LatticeShape, Arc<CompiledKernel>)>> {
        let state = self.state.read().expect("LinkRegistry: lock poisoned");
        if let Some(owner) = state.imported_entry(kernel) {
            return state.spans.get(&owner).cloned();
        }
        if state.spans.is_empty() {
            return None;
        }
        state
            .spans
            .get(&Contract::for_image(kernel).portable_key)
            .cloned()
    }

    pub(crate) fn device(
        &self,
        kernel: &Kernel,
        target: DeviceTarget,
    ) -> Option<(usize, crate::codegen::aot::DeviceCode)> {
        let state = self.state.read().expect("LinkRegistry: lock poisoned");
        if state.devices.is_empty() {
            return None;
        }
        let owner = state
            .imported_entry(kernel)
            .unwrap_or_else(|| Contract::for_image(kernel).portable_key);
        let (id, tiers) = *state.devices.get(&owner)?;
        let slots = kernel
            .link_signature()
            .expanded
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(i, b)| kernel.buffer_data().all(|(id, _)| id != b.id).then_some(i));
        assert!(
            slots.eq(tiers.open.iter().copied()),
            "linked device buffer layout mismatch"
        );
        let (plane, surface) = tiers.device.expect("registered device program");
        match (target, surface) {
            (DeviceTarget::Samples, None) | (DeviceTarget::Words, Some(_)) => Some((id, plane)),
            (DeviceTarget::Surface, Some(texture)) => Some((id + 1, texture)),
            _ => None,
        }
    }

    pub(super) fn install_image(
        &self,
        owner: PortableKey,
        key: (u64, LatticeShape),
        code: Arc<CompiledKernel>,
    ) {
        let mut state = self.state.write().expect("LinkRegistry: lock poisoned");
        assert!(
            state.by_portable.contains_key(&owner),
            "unregistered executable"
        );
        state.images.entry(key).or_default().insert(owner, code);
    }

    /// Largest linked row entry for `kernel` whose whole rectangle fits within
    /// `limit`.
    #[must_use]
    pub fn linked_tile(&self, kernel: &Kernel, limit: [u32; 2]) -> Option<[u32; 2]> {
        self.matching_compiled_tiles(kernel, limit)
            .into_iter()
            .map(|(extent, _)| extent)
            .max_by_key(|&[w, h]| (u64::from(w) * u64::from(h), w, h))
    }

    /// All linked row entries for `kernel` whose rectangles fit within `limit`.
    pub(crate) fn matching_compiled_tiles(
        &self,
        kernel: &Kernel,
        limit: [u32; 2],
    ) -> Vec<([u32; 2], Arc<CompiledKernel>)> {
        let sig = kernel.link_signature();
        let query = TileQuery {
            expanded: &sig.expanded.key,
            as_written: sig.composition.as_deref(),
            checkpoint: crate::codegen::host_policy::checkpoint(kernel),
            limit,
        };
        let guard = self.state.read().expect("LinkRegistry: lock poisoned");
        let owner = (!guard.images.is_empty()).then(|| Contract::for_image(kernel).portable_key);
        let images = guard
            .images
            .iter()
            .filter_map(|(&(digest, shape), owners)| {
                let code = owners.get(&owner?)?;
                let extent = shape.extent();
                if extent[0] > limit[0] || extent[1] > limit[1] {
                    return None;
                }
                assert_eq!(
                    digest,
                    crate::codegen::jit_cache::key_digest(kernel, shape),
                    "linked tile digest mismatch"
                );
                Some((extent, Arc::clone(code)))
            });
        guard
            .compiled
            .iter()
            .filter_map(|(key, (_, code))| {
                key.matches_tile(&query)
                    .map(|size| (size, Arc::clone(code)))
            })
            .chain(images)
            .collect()
    }

    /// Validate a single build-time static unit's metadata, header fields,
    /// decoded body, host-tier availability, and `cache_digest` without
    /// mutating `self`.
    unsafe fn validate_described_unit(
        &self,
        meta: &UnitMeta<'_>,
        impls: Vec<NativeImpl>,
        staged_refs: &mut BTreeMap<PortableKey, KernelRef>,
    ) -> Result<PreparedStaticUnit, LinkerError> {
        let UnitMetadata {
            contract,
            export: _,
            body: wire_ir,
        } = decode_metadata(meta.metadata)?;

        if meta.portable_key != contract.portable_key.bits() {
            return Err(LinkerError::InvalidNativeImpl(
                "unit descriptor portable_key disagrees with .pixelflow Contract",
            ));
        }
        if meta.tables as usize != contract.signature.buffers.len() {
            return Err(LinkerError::InvalidNativeImpl(
                "unit descriptor tables count disagrees with .pixelflow Contract",
            ));
        }
        if meta.uniforms as usize != contract.signature.uniforms.len() {
            return Err(LinkerError::InvalidNativeImpl(
                "unit descriptor uniforms count disagrees with .pixelflow Contract",
            ));
        }
        if (meta.flags & FLAG_HAS_IR_BODY != 0) != wire_ir.is_some() {
            return Err(LinkerError::InvalidNativeImpl(
                "unit descriptor FLAG_HAS_IR_BODY disagrees with .pixelflow payload",
            ));
        }
        if (meta.flags & FLAG_HAS_COST_MATRIX != 0) != contract.cost_matrix.is_some() {
            return Err(LinkerError::InvalidNativeImpl(
                "unit descriptor FLAG_HAS_COST_MATRIX disagrees with .pixelflow payload",
            ));
        }
        if (meta.flags & FLAG_HAS_FACTORIZATION != 0) != !contract.factorization.is_empty() {
            return Err(LinkerError::InvalidNativeImpl(
                "unit descriptor FLAG_HAS_FACTORIZATION disagrees with .pixelflow payload",
            ));
        }

        if !impls.is_empty() && !crate::codegen::host_policy::has_runnable_impl(&impls) {
            return Err(LinkerError::InvalidNativeImpl(
                "unit carries no native implementation for the running host ISA",
            ));
        }

        match wire_ir {
            Some(wire) => {
                let expected_key =
                    PortableKey::derive(ABI_VERSION, &contract.signature, &wire.canonical_nodes);
                if contract.portable_key != expected_key {
                    return Err(LinkerError::InvalidNativeImpl(
                        "unit Contract portable_key disagrees with decoded WireIr body",
                    ));
                }

                let (arena, root) = decode_term(&wire, |pk| {
                    if let Some(entry) = staged_refs.get(&pk) {
                        return Ok(entry.clone());
                    }
                    self.resolve_ref(pk)
                })?;
                let kernel = Kernel::from_parts(arena, root);

                // Validate cache_digest for every fixed-extent Collapse entry
                // unconditionally before mutating the registry.
                for native in &impls {
                    if native.abi != AbiKind::Collapse {
                        continue;
                    }
                    if let ExtentSpec::Fixed(extent) = native.extent {
                        let shape = LatticeShape::new(extent);
                        let expected_digest = crate::codegen::jit_cache::key_digest(&kernel, shape);
                        if meta.cache_digest != expected_digest {
                            return Err(LinkerError::InvalidNativeImpl(
                                "unit descriptor cache_digest disagrees with decoded kernel",
                            ));
                        }
                    }
                }

                let mut compiled = Vec::new();
                for native in crate::codegen::host_policy::host_collapse_impls(&impls) {
                    let ExtentSpec::Fixed(extent) = native.extent else {
                        continue;
                    };
                    let shape = LatticeShape::new(extent);
                    let Plan { buffers, key, .. } = plan(&kernel, shape);
                    // SAFETY: caller guarantees process-lifetime validated executable code.
                    let code = unsafe {
                        crate::codegen::host_policy::compiled_kernel_from_impl(
                            native,
                            buffers.len(),
                        )
                    }?;
                    compiled.push((key, Arc::new(code)));
                }

                staged_refs.insert(contract.portable_key, KernelStore::intern(&kernel));
                Ok(PreparedStaticUnit {
                    contract,
                    body: Some(kernel),
                    impls,
                    compiled,
                })
            }
            None => {
                staged_refs
                    .entry(contract.portable_key)
                    .or_insert_with(|| contract.import());
                Ok(PreparedStaticUnit {
                    contract,
                    body: None,
                    impls,
                    compiled: Vec::new(),
                })
            }
        }
    }

    /// Validate and atomically register build-time linked [`StaticUnitDesc`]
    /// units into this registry, installing host-ISA `Collapse` realizations
    /// when present.
    ///
    /// Performs two-phase validate-then-commit across all units in `units`: on
    /// any error, `self` is left untouched.
    ///
    /// The target supplies its native tiers or SIMD module and its device program.
    ///
    /// # Safety
    ///
    /// Every [`StaticUnitDesc`] in `units` must pair `.pixelflow` `metadata`
    /// with `tiers` compiled from that exact kernel at `extent` (matching
    /// `tables`, `uniforms`, and `cache_digest`), with process-lifetime
    /// 4 KiB-aligned executable machine code.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError`] on invalid metadata or wire IR, header/contract
    /// disagreements, invalid native tier alignment/length, missing host-tier
    /// entrypoint, cache-digest mismatch, or registry contract collision.
    pub unsafe fn register_static_units(
        &self,
        units: &[StaticUnitDesc],
    ) -> Result<Vec<LinkedUnit>, LinkerError> {
        let mut staged = Vec::with_capacity(units.len());
        let mut staged_refs = BTreeMap::new();
        for unit in units {
            let extent = ExtentSpec::Fixed(unit.extent);
            let impls = unit.tiers.implementations(extent)?;
            let meta = UnitMeta {
                portable_key: unit.portable_key,
                cache_digest: unit.cache_digest,
                flags: unit.flags,
                tables: unit.tables,
                uniforms: unit.uniforms,
                metadata: unit.metadata,
            };
            // SAFETY: caller upholds `register_static_units` preconditions for
            // each `StaticUnitDesc` and its `'static` executable tier bytes.
            staged.push(unsafe { self.validate_described_unit(&meta, impls, &mut staged_refs)? });
        }

        let mut devices = Vec::new();
        let mut spans = Vec::new();
        let mut images = Vec::new();
        let mut compiled_plan = Vec::new();
        let mut commit_batch = Vec::with_capacity(staged.len());
        for (unit, desc) in staged.into_iter().zip(units) {
            let owner = unit.contract.portable_key;
            if !desc.spans.is_empty() {
                if !desc
                    .spans
                    .iter()
                    .map(|(width, _)| [*width, 1])
                    .eq(crate::Manifold::span_shapes())
                {
                    return Err(LinkerError::InvalidNativeImpl("incomplete span schedule"));
                }
                let mut entries = Vec::with_capacity(desc.spans.len());
                for &(width, tier) in desc.spans {
                    let size = [width, 1];
                    let code = if let Some(module) = tier.module()? {
                        module
                    } else {
                        let impls = tier.implementations(ExtentSpec::Fixed(size))?;
                        let native = crate::codegen::host_policy::select_host_collapse(&impls)
                            .ok_or(LinkerError::InvalidNativeImpl("missing host span"))?;
                        // SAFETY: the static descriptor supplies permanent code with
                        // the entry's table layout and the three private schedule slots.
                        unsafe {
                            crate::codegen::host_policy::compiled_kernel_from_impl(
                                native,
                                unit.contract.signature.buffers.len(),
                            )?
                        }
                    };
                    entries.push((LatticeShape::new(size), Arc::new(code)));
                }
                spans.push((owner, entries));
            }
            if desc.tiers.device.is_some() {
                devices.push((owner, desc.tiers));
            }
            if let Some(code) = desc.tiers.module()? {
                images.push((
                    owner,
                    LatticeShape::new(desc.extent),
                    desc.cache_digest,
                    Arc::new(code),
                ));
            }
            if unit.body.is_none() {
                for native in crate::codegen::host_policy::host_collapse_impls(&unit.impls) {
                    // SAFETY: the descriptor guarantees permanent executable storage.
                    let code = unsafe {
                        crate::codegen::host_policy::compiled_kernel_from_impl(
                            native,
                            unit.contract.signature.buffers.len(),
                        )
                    }?;
                    images.push((
                        owner,
                        LatticeShape::new(desc.extent),
                        desc.cache_digest,
                        Arc::new(code),
                    ));
                }
            }
            for (cache_key, code) in unit.compiled {
                compiled_plan.push((owner, cache_key, code));
            }
            commit_batch.push((unit.contract, unit.body, unit.impls));
        }

        let committed = self.commit_units(commit_batch)?;

        {
            let mut state = self.state.write().expect("LinkRegistry: lock poisoned");
            for (owner, tiers) in devices {
                state.devices.entry(owner).or_insert_with(|| {
                    // Zero denotes a transient, unregistered driver program.
                    use core::sync::atomic::{AtomicUsize, Ordering};
                    static NEXT: AtomicUsize = AtomicUsize::new(1);
                    let id = NEXT
                        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(2))
                        .expect("device installation IDs exhausted");
                    (id, tiers)
                });
            }
            state.spans.extend(spans);
        }
        for (owner, shape, digest, code) in images {
            self.install_image(owner, (digest, shape), code);
        }
        if !compiled_plan.is_empty() {
            let is_global = core::ptr::eq(self, Self::global());
            {
                let mut guard = self.state.write().expect("LinkRegistry: lock poisoned");
                for (owner, cache_key, code) in &compiled_plan {
                    guard
                        .compiled
                        .insert(cache_key.clone(), (Some(*owner), Arc::clone(code)));
                }
            }
            if is_global {
                for (_, cache_key, code) in &compiled_plan {
                    crate::codegen::jit_cache::seed_resident_rows(cache_key, code);
                }
            }
        }

        Ok(committed)
    }

    /// Remove a registered unit and any compiled realizations owned by
    /// `key`, returning the removed unit if present.
    pub fn unregister(&self, key: PortableKey) -> Option<LinkedUnit> {
        let mut guard = self.state.write().expect("LinkRegistry: lock poisoned");
        let removed = guard.by_portable.remove(&key)?;
        guard.by_kernel_key.retain(|_, &mut pk| pk != key);
        guard.compiled.retain(|_, (owner, _)| *owner != Some(key));
        guard.devices.remove(&key);
        guard.spans.remove(&key);
        guard.images.retain(|_, owners| {
            owners.remove(&key);
            !owners.is_empty()
        });
        Some(removed)
    }

    /// Number of currently registered units.
    #[must_use]
    pub fn len(&self) -> usize {
        self.state
            .read()
            .expect("LinkRegistry: lock poisoned")
            .by_portable
            .len()
    }

    /// Whether the registry holds no units.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Atomically validate compatibility with existing registrations (and
    /// within `batch`) and commit all units under one lock acquisition.
    ///
    /// If any unit collides with an existing unit or another unit in `batch`,
    /// returns [`LinkerError::Collision`] without mutating the registry.
    pub(crate) fn commit_units(
        &self,
        batch: Vec<(Contract, Option<Kernel>, Vec<NativeImpl>)>,
    ) -> Result<Vec<LinkedUnit>, LinkerError> {
        let prepared: Vec<StagedUnit> = batch
            .into_iter()
            .map(|(contract, body, impls)| {
                let kernel_ref = body
                    .as_ref()
                    .map_or_else(|| contract.import(), KernelStore::intern);
                StagedUnit {
                    contract,
                    body,
                    kernel_ref,
                    impls,
                }
            })
            .collect();

        let mut guard = self.state.write().expect("LinkRegistry: lock poisoned");

        // Phase 1: check every unit in `prepared` for collisions before mutating anything.
        let mut seen_in_batch: HashMap<PortableKey, &Contract> =
            HashMap::with_capacity(prepared.len());
        for staged in &prepared {
            let key = staged.contract.portable_key;
            if let Some(existing) = guard.by_portable.get(&key)
                && existing.contract != staged.contract
            {
                return Err(LinkerError::Collision { key });
            }
            if let Some(prev) = seen_in_batch.insert(key, &staged.contract)
                && *prev != staged.contract
            {
                return Err(LinkerError::Collision { key });
            }
        }

        // Phase 2: commit all units cleanly, merging both body and impls on updates,
        // then return each entry's final merged `LinkedUnit` in manifest order.
        let mut keys = Vec::with_capacity(prepared.len());
        for staged in prepared {
            keys.push(staged.contract.portable_key);
            let _ = apply_unit_locked(&mut guard, staged);
        }
        let out = keys
            .into_iter()
            .map(|key| {
                guard
                    .by_portable
                    .get(&key)
                    .expect("unit just committed")
                    .clone()
            })
            .collect();
        Ok(out)
    }
}

struct PreparedStaticUnit {
    contract: Contract,
    body: Option<Kernel>,
    impls: Vec<NativeImpl>,
    compiled: Vec<(CacheKey, Arc<CompiledKernel>)>,
}

struct StagedUnit {
    contract: Contract,
    body: Option<Kernel>,
    kernel_ref: KernelRef,
    impls: Vec<NativeImpl>,
}

fn apply_unit_locked(guard: &mut RegistryState, unit: StagedUnit) -> LinkedUnit {
    let StagedUnit {
        contract,
        body,
        kernel_ref,
        impls,
    } = unit;
    let key = contract.portable_key;
    if let Some(existing) = guard.by_portable.get_mut(&key) {
        let mut new_kkey = None;
        if existing.body.is_none() && body.is_some() {
            existing.body = body;
            existing.kernel_ref = kernel_ref;
            new_kkey = Some(existing.kernel_ref.key());
        }
        for candidate in impls {
            if !existing.impls.contains(&candidate) {
                existing.impls.push(candidate);
            }
        }
        let unit_clone = existing.clone();
        if let Some(kkey) = new_kkey {
            guard.by_kernel_key.insert(kkey, key);
        }
        return unit_clone;
    }

    let unit = LinkedUnit {
        contract,
        body,
        kernel_ref: kernel_ref.clone(),
        impls,
    };
    guard.by_portable.insert(key, unit.clone());
    guard.by_kernel_key.insert(kernel_ref.key(), key);
    unit
}

impl DynamicLinker for LinkRegistry {
    fn register_unit(
        &self,
        contract: Contract,
        body: Option<Kernel>,
        impls: Vec<NativeImpl>,
    ) -> Result<LinkedUnit, LinkerError> {
        let key = contract.portable_key;
        let kernel_ref = body
            .as_ref()
            .map_or_else(|| contract.import(), KernelStore::intern);

        let mut guard = self.state.write().expect("LinkRegistry: lock poisoned");
        if let Some(existing) = guard.by_portable.get(&key)
            && existing.contract != contract
        {
            return Err(LinkerError::Collision { key });
        }
        Ok(apply_unit_locked(
            &mut guard,
            StagedUnit {
                contract,
                body,
                kernel_ref,
                impls,
            },
        ))
    }

    fn lookup(&self, key: PortableKey) -> Option<LinkedUnit> {
        self.state
            .read()
            .expect("LinkRegistry: lock poisoned")
            .by_portable
            .get(&key)
            .cloned()
    }
}

fn project_factorization(fact: &Factorization) -> RefFactorization {
    RefFactorization {
        cuts: fact
            .cuts
            .iter()
            .map(|cut| {
                let mut ops = OpMap::<u128>::default();
                for entry in &cut.ops {
                    ops[entry.op] = ops[entry.op].saturating_add(entry.count);
                }
                RefCut {
                    bound_set: cut.bound_set,
                    wire_width: cut.wire_fields.len() as u64,
                    ops,
                }
            })
            .collect(),
    }
}

impl LinkOracle for LinkRegistry {
    fn contract(&self, key: KernelKey) -> Option<RefContract> {
        let unit = self.lookup_by_kernel_key(key)?;
        let cm = unit.contract.cost_matrix.as_ref()?;
        Some(RefContract {
            variance: unit.contract.dependencies,
            operations: cm.to_operation_matrix(),
            call_overhead: cm.call_overhead,
            inlineable: unit.body.is_some(),
            factorization: project_factorization(&unit.contract.factorization),
        })
    }

    fn protocol(&self, key: KernelKey) -> Option<Protocol> {
        let unit = self.lookup_by_kernel_key(key)?;
        // Registered implementations supply a cost contract. Only the loader
        // chooses an executable implementation for the running process.
        if unit.body.is_some() || !unit.impls.is_empty() {
            super::Resolver.protocol(key)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::variance::Variance;

    use crate::codegen::linker::v1alpha1::{
        ABI_VERSION_TAG, AbiKind, AbiStage, AlgebraicAssumptions, DomainSort, IsaTag,
        KERNEL_CODE_ALIGN, KernelFn, KernelSignature, RangeSort,
    };

    fn dummy_aligned_fn(pages: usize) -> KernelFn {
        // SAFETY: Never invoked; only address alignment and identity are checked.
        unsafe { core::mem::transmute::<usize, KernelFn>(pages * KERNEL_CODE_ALIGN) }
    }

    #[test]
    fn validate_external_desc_rejects_version_mismatch_and_null_slices() {
        let mut desc = ExternalKernelDesc {
            magic: ABI_MAGIC,
            abi_version: ABI_VERSION_TAG,
            flags: 0,
            tables: 0,
            uniforms: 0,
            _reserved: 0,
            portable_key: 0x1234,
            cache_digest: 0x5678,
            name_ptr: core::ptr::null(),
            name_len: 0,
            params_ptr: core::ptr::null(),
            params_len: 0,
            entries_ptr: core::ptr::null(),
            entries_len: 0,
            meta_ptr: core::ptr::null(),
            meta_len: 0,
        };
        assert_eq!(validate_external_desc(&desc), Ok(ABI_VERSION));

        desc.magic = *b"NOPE";
        assert_eq!(
            validate_external_desc(&desc),
            Err(LinkerError::InvalidMagic { found: *b"NOPE" })
        );
        desc.magic = ABI_MAGIC;

        let stable_tag = AbiVersion {
            major: 1,
            stage: AbiStage::Stable,
        }
        .to_u32();
        desc.abi_version = stable_tag;
        assert_eq!(
            validate_external_desc(&desc),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: stable_tag,
            })
        );

        desc.abi_version = ABI_VERSION_TAG;
        desc.entries_len = 1;
        assert!(matches!(
            validate_external_desc(&desc),
            Err(LinkerError::InvalidNativeImpl(_))
        ));
    }

    #[test]
    fn adding_body_to_opaque_unit_preserves_and_merges_native_impls() {
        let registry = LinkRegistry::new();
        let kernel = Kernel::x().add(&Kernel::y());
        let contract = Contract::from_kernel(&kernel);
        let key = contract.portable_key;

        let first_target = ImplTarget {
            isa: IsaTag::Neon,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Fixed([8, 8]),
        };
        let second_target = ImplTarget {
            isa: IsaTag::Neon,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Fixed([16, 8]),
        };
        let first_impl =
            NativeImpl::new(first_target, dummy_aligned_fn(10), 256).expect("valid first impl");
        let second_impl =
            NativeImpl::new(second_target, dummy_aligned_fn(11), 320).expect("valid second impl");

        // Register opaque with one impl, then upgrade with body + second impl
        // and verify both impls are preserved and selectable.
        registry
            .register_opaque(contract.clone(), alloc::vec![first_impl])
            .expect("register opaque");
        let updated = registry
            .register_unit(contract.clone(), Some(kernel), alloc::vec![second_impl])
            .expect("upgrade opaque with body and second impl");
        assert!(updated.body.is_some());
        assert!(updated.kernel_ref.body().is_some());
        assert_eq!(updated.impls, alloc::vec![first_impl, second_impl]);
        assert_eq!(registry.lookup(key).unwrap().impls.len(), 2);
        assert_eq!(registry.select_impl(key, first_target), Some(first_impl));
        assert_eq!(registry.select_impl(key, second_target), Some(second_impl));

        // Re-merging an already-present impl is idempotent.
        let merged = registry
            .register_unit(contract, None, alloc::vec![second_impl])
            .expect("idempotent impl merge");
        assert_eq!(merged.impls, alloc::vec![first_impl, second_impl]);
    }

    #[test]
    fn opaque_word_entry_preserves_frame_schedule_and_buffer_slots() {
        let registry = LinkRegistry::new();
        let param = crate::DiscreteParam::new([11, 3]);
        let frame = crate::Uniform::new(5.);
        let count = crate::ScheduleParam::new(3);
        let kernel = param
            .nearest()
            .add(&frame.kernel())
            .add(&count.kernel())
            .trunc_to_int();
        let contract = Contract::for_image(&kernel.expression());
        let key = contract.portable_key;
        let unit = registry.register_opaque(contract, Vec::new()).unwrap();
        let first = unit.word_kernel().unwrap().expression();
        let second = unit.word_kernel().unwrap().expression();
        assert_ne!(first.uniforms()[0].id, second.uniforms()[0].id);
        assert_ne!(first.buffers()[0].id, second.buffers()[0].id);
        assert_eq!(first.uniforms().len(), 2);
        assert!(
            first
                .uniforms()
                .iter()
                .any(|u| u.id.stage() == crate::ir::arena::BindingStage::Schedule)
        );
        let state = registry.state.read().unwrap();
        assert_eq!(state.imported_entry(&first), Some(key));
        assert_eq!(state.imported_entry(&second), Some(key));
    }

    #[test]
    fn link_registry_supports_opaque_units_impl_selection_pullback_and_collisions() {
        let registry = LinkRegistry::new();
        let key = PortableKey::from_bits(0xBEEF_CAFE_0000_0042);
        let contract = Contract {
            portable_key: key,
            signature: KernelSignature {
                domain: DomainSort::R2,
                range: RangeSort::Real,
                uniforms: Vec::new(),
                buffers: Vec::new(),
            },
            dependencies: Variance::X,
            cost_matrix: None,
            factorization: crate::codegen::linker::v1alpha1::Factorization::empty(),
            assumptions: AlgebraicAssumptions::STANDARD,
        };
        let fixed_target = ImplTarget {
            isa: IsaTag::Neon,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Fixed([64, 64]),
        };
        let dyn_target = ImplTarget {
            isa: IsaTag::Neon,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Dynamic,
        };
        let fixed_impl =
            NativeImpl::new(fixed_target, dummy_aligned_fn(8), 512).expect("valid fixed impl");
        let dyn_impl =
            NativeImpl::new(dyn_target, dummy_aligned_fn(9), 640).expect("valid dynamic impl");

        let opaque = registry
            .register_opaque(contract.clone(), alloc::vec![fixed_impl, dyn_impl])
            .expect("register opaque unit");
        assert!(opaque.body.is_none());
        assert!(opaque.kernel_ref.body().is_none());
        assert_eq!(opaque.contract.portable_key, key);
        assert!(registry.lookup(key).is_some());

        // Exact fixed match preferred; unknown fixed falls back to Dynamic.
        assert_eq!(registry.select_impl(key, fixed_target), Some(fixed_impl));
        assert_eq!(
            registry.select_impl(
                key,
                ImplTarget {
                    isa: IsaTag::Neon,
                    abi: AbiKind::Collapse,
                    extent: ExtentSpec::Fixed([128, 128]),
                },
            ),
            Some(dyn_impl)
        );
        assert_eq!(
            registry.select_impl(
                key,
                ImplTarget {
                    isa: IsaTag::Avx2,
                    abi: AbiKind::Collapse,
                    extent: ExtentSpec::Fixed([64, 64]),
                },
            ),
            None
        );

        // Opaque unit pullback computes warped variance from Contract without IR body.
        assert_eq!(
            opaque
                .contract
                .dependencies
                .pullback([Variance::Y, Variance::X]),
            Variance::Y
        );
        assert_eq!(
            opaque
                .contract
                .dependencies
                .pullback([Variance::CONST, Variance::X]),
            Variance::CONST
        );

        // Resolving a name does not request an inline body.
        let resolved = registry.resolve_ref(key).expect("registered import");
        assert_eq!(resolved.import(), Some(key.bits()));
        assert!(resolved.body().is_none());

        // Collision with a different contract at the same PortableKey is rejected.
        let mut bad_contract = contract;
        bad_contract.dependencies = Variance::Y;
        assert_eq!(
            registry
                .register_opaque(bad_contract, Vec::new())
                .unwrap_err(),
            LinkerError::Collision { key }
        );

        assert!(registry.unregister(key).is_some());
        assert!(registry.lookup(key).is_none());
    }

    #[test]
    fn link_registry_link_oracle_projects_contracts_and_handles_missing_cost_matrix() {
        let registry = LinkRegistry::new();
        let host_isa = IsaTag::from(crate::codegen::isa::target().isa());
        let target = ImplTarget {
            isa: host_isa,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Fixed([16, 4]),
        };
        let native = NativeImpl::new(target, dummy_aligned_fn(12), 512).expect("valid native");

        // Body-backed unit with CostMatrix projects inlineable = true and host protocol.
        let body = Kernel::sum_over(6, |i| Kernel::x().mul(i).sin());
        let unit = registry
            .register_kernel(&body, alloc::vec![native])
            .expect("register body-backed unit");
        let kref = unit.kernel_ref;
        let contract = registry
            .contract(kref.key())
            .expect("LinkOracle returns RefContract");
        assert!(contract.inlineable);
        assert_eq!(contract.variance, Variance::X);
        assert_eq!(
            contract.operations.row(Variance::X)[crate::ir::kind::OpKind::Sin],
            6
        );
        assert!(registry.protocol(kref.key()).is_some());

        // A registered unit with `cost_matrix: None` must NOT pretend to cost zero ops.
        let other = Kernel::x().add(&Kernel::y());
        let mut no_cm_contract = Contract::from_kernel(&other);
        no_cm_contract.cost_matrix = None;
        let no_cm_unit = registry
            .register_unit(no_cm_contract, Some(other), Vec::new())
            .expect("register unit without cost matrix");
        let no_cm_ref = no_cm_unit.kernel_ref;
        assert!(
            registry.contract(no_cm_ref.key()).is_none(),
            "LinkOracle must return None when Contract::cost_matrix is absent"
        );
    }

    #[test]
    fn register_described_unit_is_atomic_and_rejects_bad_digest_foreign_tier_and_forged_key() {
        let host_isa = IsaTag::from(crate::codegen::isa::target().isa());
        let foreign_isa = match host_isa {
            IsaTag::Neon => IsaTag::Avx2,
            IsaTag::Avx2 | IsaTag::Avx512 => IsaTag::Neon,
        };
        let kernel = Kernel::x().add(&Kernel::y()).sin();
        let extent = [16, 16];
        let shape = LatticeShape::new(extent);
        let contract = Contract::from_kernel(&kernel);
        let wire = crate::codegen::linker::encode_term(kernel.term());
        let metadata = crate::codegen::linker::encode_metadata(&UnitMetadata {
            contract: contract.clone(),
            export: ExportBinding::anonymous(),
            body: Some(wire.clone()),
        });
        let flags = FLAG_HAS_IR_BODY
            | if contract.cost_matrix.is_some() {
                FLAG_HAS_COST_MATRIX
            } else {
                0
            }
            | if !contract.factorization.is_empty() {
                FLAG_HAS_FACTORIZATION
            } else {
                0
            };
        let valid_digest = crate::codegen::jit_cache::key_digest(&kernel, shape);
        let host_impl = NativeImpl::new(
            ImplTarget {
                isa: host_isa,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed(extent),
            },
            dummy_aligned_fn(16),
            256,
        )
        .expect("host_impl");
        let foreign_impl = NativeImpl::new(
            ImplTarget {
                isa: foreign_isa,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed(extent),
            },
            dummy_aligned_fn(17),
            256,
        )
        .expect("foreign_impl");

        // 1. Bad cache_digest must fail AND leave nothing registered.
        let reg_bad_digest = LinkRegistry::new();
        let bad_digest_meta = UnitMeta {
            portable_key: contract.portable_key.bits(),
            cache_digest: valid_digest ^ 1,
            flags,
            tables: 0,
            uniforms: 0,
            metadata: &metadata,
        };
        let mut staged_refs = BTreeMap::new();
        // SAFETY: rejected before invoking or wrapping native code.
        assert!(matches!(
            unsafe {
                reg_bad_digest.validate_described_unit(
                    &bad_digest_meta,
                    alloc::vec![host_impl],
                    &mut staged_refs,
                )
            },
            Err(LinkerError::InvalidNativeImpl(_))
        ));
        assert!(reg_bad_digest.lookup(contract.portable_key).is_none());
        assert!(
            reg_bad_digest
                .lookup_compiled_kernel(&kernel, shape)
                .is_none()
        );

        // 2. Foreign-tier-only impl on a native host must fail loudly and leave nothing registered.
        let reg_foreign = LinkRegistry::new();
        let good_meta = UnitMeta {
            portable_key: contract.portable_key.bits(),
            cache_digest: valid_digest,
            flags,
            tables: 0,
            uniforms: 0,
            metadata: &metadata,
        };
        let mut staged_refs = BTreeMap::new();
        // SAFETY: rejected before wrapping native code because ISA is foreign.
        assert!(matches!(
            unsafe {
                reg_foreign.validate_described_unit(
                    &good_meta,
                    alloc::vec![foreign_impl],
                    &mut staged_refs,
                )
            },
            Err(LinkerError::InvalidNativeImpl(_))
        ));
        assert!(reg_foreign.lookup(contract.portable_key).is_none());

        // 3. Forged Contract::portable_key that disagrees with decoded WireIr body must fail.
        let reg_forged = LinkRegistry::new();
        let mut forged_contract = contract.clone();
        forged_contract.portable_key = PortableKey::from_bits(contract.portable_key.bits() ^ 0x55);
        let forged_metadata = crate::codegen::linker::encode_metadata(&UnitMetadata {
            contract: forged_contract.clone(),
            export: ExportBinding::anonymous(),
            body: Some(wire),
        });
        let forged_meta = UnitMeta {
            portable_key: forged_contract.portable_key.bits(),
            cache_digest: valid_digest,
            flags,
            tables: 0,
            uniforms: 0,
            metadata: &forged_metadata,
        };
        let mut staged_refs = BTreeMap::new();
        // SAFETY: `impls` is empty; testing body/portable_key verification.
        assert!(matches!(
            unsafe {
                reg_forged.validate_described_unit(&forged_meta, Vec::new(), &mut staged_refs)
            },
            Err(LinkerError::InvalidNativeImpl(_))
        ));
        assert!(reg_forged.lookup(forged_contract.portable_key).is_none());
    }

    #[test]
    fn unregister_clears_compiled_kernel_index() {
        let registry = LinkRegistry::new();
        let kernel = Kernel::x().mul(&Kernel::y()).add(&Kernel::constant(1.0));
        let shape = LatticeShape::new([8, 4]);
        let digest = crate::codegen::jit_cache::key_digest(&kernel, shape);
        let unit = registry
            .register_kernel(&kernel, Vec::new())
            .expect("register kernel");
        registry.install_compiled(
            CompiledSlot {
                kernel: &kernel,
                shape,
                digest,
            },
            |_| {
                let mut arena = crate::ir::ExprArena::new();
                let root = arena.splice_term(kernel.term());
                crate::codegen::host_policy::compile(&arena, root, shape)
                    .expect("compile kernel")
                    .code
            },
        );
        assert!(registry.lookup_compiled_kernel(&kernel, shape).is_some());
        assert!(registry.unregister(unit.contract.portable_key).is_some());
        assert!(registry.lookup(unit.contract.portable_key).is_none());
        assert!(registry.lookup_compiled_kernel(&kernel, shape).is_none());
    }

    #[test]
    fn register_static_units_decodes_metadata_and_rejects_header_mismatches() {
        let registry = LinkRegistry::new();
        let kernel = Kernel::x().add(&Kernel::y()).sin();
        let contract = Contract::from_kernel(&kernel);
        let wire = crate::codegen::linker::encode_term(kernel.term());
        let metadata: &'static [u8] = alloc::boxed::Box::leak(
            crate::codegen::linker::encode_metadata(&UnitMetadata {
                contract: contract.clone(),
                export: ExportBinding::anonymous(),
                body: Some(wire),
            })
            .into_boxed_slice(),
        );
        let flags = FLAG_HAS_IR_BODY
            | if contract.cost_matrix.is_some() {
                FLAG_HAS_COST_MATRIX
            } else {
                0
            }
            | if !contract.factorization.is_empty() {
                FLAG_HAS_FACTORIZATION
            } else {
                0
            };
        let valid = StaticUnitDesc {
            extent: [16, 16],
            portable_key: contract.portable_key.bits(),
            cache_digest: crate::codegen::jit_cache::key_digest(
                &kernel,
                LatticeShape::new([16, 16]),
            ),
            flags,
            tables: 0,
            uniforms: 0,
            metadata,
            tiers: crate::codegen::aot::LinkedTiers::empty(),
            spans: &[],
        };

        // SAFETY: `tiers` is empty and `metadata` is a valid `'static` `.pixelflow` payload.
        let units = unsafe { registry.register_static_units(&[valid]) }
            .expect("valid static unit registers");
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].contract, contract);
        assert!(units[0].body.is_some());
        assert!(registry.lookup(contract.portable_key).is_some());

        // Header mismatches are rejected cleanly without panicking.
        let mut bad_key = valid;
        bad_key.portable_key ^= 1;
        // SAFETY: `tiers` is empty; testing header validation error path.
        assert!(matches!(
            unsafe { registry.register_static_units(&[bad_key]) },
            Err(LinkerError::InvalidNativeImpl(_))
        ));

        let mut bad_flags = valid;
        bad_flags.flags &= !FLAG_HAS_IR_BODY;
        // SAFETY: `tiers` is empty; testing flag validation error path.
        assert!(matches!(
            unsafe { registry.register_static_units(&[bad_flags]) },
            Err(LinkerError::InvalidNativeImpl(_))
        ));

        // Spurious FLAG_HAS_FACTORIZATION on an unfactored kernel must be rejected.
        let mut bad_fact_flag = valid;
        bad_fact_flag.flags |= FLAG_HAS_FACTORIZATION;
        // SAFETY: `tiers` is empty; testing FLAG_HAS_FACTORIZATION mismatch.
        assert!(matches!(
            unsafe { registry.register_static_units(&[bad_fact_flag]) },
            Err(LinkerError::InvalidNativeImpl(_))
        ));

        // Missing FLAG_HAS_FACTORIZATION on a factored kernel must be rejected.
        let factored = Kernel::x().sin().add(&Kernel::y().cos());
        let factored_contract = Contract::from_kernel(&factored);
        assert!(!factored_contract.factorization.is_empty());
        let factored_meta: &'static [u8] = alloc::boxed::Box::leak(
            crate::codegen::linker::encode_metadata(&UnitMetadata {
                contract: factored_contract.clone(),
                export: ExportBinding::anonymous(),
                body: None,
            })
            .into_boxed_slice(),
        );
        let missing_fact_flag = StaticUnitDesc {
            extent: [16, 16],
            portable_key: factored_contract.portable_key.bits(),
            cache_digest: 0,
            flags: FLAG_HAS_COST_MATRIX,
            tables: 0,
            uniforms: 0,
            metadata: factored_meta,
            tiers: crate::codegen::aot::LinkedTiers::empty(),
            spans: &[],
        };
        // SAFETY: `tiers` is empty; testing missing FLAG_HAS_FACTORIZATION.
        assert!(matches!(
            unsafe { registry.register_static_units(&[missing_fact_flag]) },
            Err(LinkerError::InvalidNativeImpl(_))
        ));
    }

    #[test]
    fn link_oracle_projects_abi_factorization_for_factored_work() {
        let registry = LinkRegistry::new();
        let child = Kernel::x().sin().cos().add(&Kernel::y());
        let contract = Contract::from_kernel(&child);
        assert!(contract.factorization.cut(Variance::X).is_some());

        let kernel_ref = KernelStore::intern(&child);
        let key = kernel_ref.key();
        registry
            .register_unit(contract, Some(child), Vec::new())
            .expect("register factored child");

        let ref_contract = registry
            .contract(key)
            .expect("LinkOracle returns RefContract with projected factorization");
        let x_cut = ref_contract
            .factorization
            .cut(Variance::X)
            .expect("X cut projected from ABI Contract");
        assert_eq!(x_cut.wire_width, 1);
        assert!(x_cut.ops[crate::ir::OpKind::Sin] >= 1);
        assert!(x_cut.ops[crate::ir::OpKind::Cos] >= 1);

        let shape = LatticeShape::new([64, 64]);
        let costs = crate::search::egraph::CostModel::latency_prior();
        let factored = ref_contract.factored_work([Variance::X, Variance::Y], shape, &costs);

        let mut unfactored_contract = ref_contract.clone();
        unfactored_contract.factorization = RefFactorization::empty();
        let unfactored =
            unfactored_contract.factored_work([Variance::X, Variance::Y], shape, &costs);

        assert!(
            factored < unfactored,
            "projected X-only cut must price strictly cheaper than unfactored opaque call ({factored} vs {unfactored})"
        );
    }
}
