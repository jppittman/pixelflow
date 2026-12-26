//! Dynamic linking: registering and resolving kernel units by [`Contract`].
//!
//! A dynamically linked kernel unit crosses a boundary as a [`Contract`] plus
//! optional realizations (`Option<Kernel>` IR body, bridged to
//! [`pixelflow_ir::KernelStore`] / [`KernelRef`], and target-tagged
//! [`NativeImpl`] entrypoints). Opaque units (`body: None`) carry full
//! variance, signature, and cost-matrix metadata so analysis and extraction
//! remain sound without an IR body.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;
use std::collections::HashMap;
use std::sync::Mutex;

use pixelflow_ir::{Kernel, KernelKey, KernelRef, KernelStore};

use crate::linker::v1alpha1::{
    ABI_MAGIC, ABI_VERSION, AbiVersion, Contract, ExportBinding, ExtentSpec, ExternalKernelDesc,
    ImplTarget, LinkerError, NativeImpl, PortableKey,
};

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
    /// Process-local [`KernelRef`] interned in [`KernelStore`] when `body` is present.
    pub kernel_ref: Option<KernelRef>,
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

impl LinkedUnit {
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

#[derive(Default)]
struct RegistryState {
    by_portable: HashMap<PortableKey, LinkedUnit>,
    by_kernel_key: HashMap<KernelKey, PortableKey>,
}

/// Thread-safe dynamic link registry holding [`Contract`]s, optional IR bodies
/// (bridged to [`KernelStore`] / [`KernelRef`]), and [`NativeImpl`]s.
#[derive(Default)]
pub struct LinkRegistry {
    state: Mutex<RegistryState>,
}

impl LinkRegistry {
    /// Create an empty [`LinkRegistry`].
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
        let guard = self.state.lock().expect("LinkRegistry: lock poisoned");
        let portable = guard.by_kernel_key.get(&key)?;
        guard.by_portable.get(portable).cloned()
    }

    /// Resolve a [`PortableKey`] to a body-backed [`KernelRef`] for wire IR decoding.
    ///
    /// # Errors
    ///
    /// - [`LinkerError::UnresolvedRef`] if `key` is not registered.
    /// - [`LinkerError::OpaqueRefCannotInline`] if `key` is registered as opaque (`body: None`).
    pub fn resolve_ref(&self, key: PortableKey) -> Result<KernelRef, LinkerError> {
        let guard = self.state.lock().expect("LinkRegistry: lock poisoned");
        let unit = guard
            .by_portable
            .get(&key)
            .ok_or(LinkerError::UnresolvedRef { key })?;
        unit.kernel_ref
            .clone()
            .ok_or(LinkerError::OpaqueRefCannotInline { key })
    }

    /// Return the map of `KernelKey -> PortableKey` for any registered units
    /// whose IR body is absent (used by [`crate::linker::InliningLinker::for_registry`]).
    #[must_use]
    pub fn opaque_kernel_keys(&self) -> BTreeMap<KernelKey, PortableKey> {
        let guard = self.state.lock().expect("LinkRegistry: lock poisoned");
        let mut out = BTreeMap::new();
        for (&kernel_key, &portable_key) in &guard.by_kernel_key {
            if let Some(unit) = guard.by_portable.get(&portable_key)
                && unit.body.is_none()
            {
                out.insert(kernel_key, portable_key);
            }
        }
        out
    }

    /// Remove a registered unit by [`PortableKey`], returning it if present.
    pub fn unregister(&self, key: PortableKey) -> Option<LinkedUnit> {
        let mut guard = self.state.lock().expect("LinkRegistry: lock poisoned");
        let removed = guard.by_portable.remove(&key)?;
        if let Some(kref) = &removed.kernel_ref {
            guard.by_kernel_key.remove(&kref.key());
        }
        Some(removed)
    }

    /// Number of currently registered units.
    #[must_use]
    pub fn len(&self) -> usize {
        self.state
            .lock()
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
                let kernel_ref = body.as_ref().map(KernelStore::intern);
                StagedUnit {
                    contract,
                    body,
                    kernel_ref,
                    impls,
                }
            })
            .collect();

        let mut guard = self.state.lock().expect("LinkRegistry: lock poisoned");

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

struct StagedUnit {
    contract: Contract,
    body: Option<Kernel>,
    kernel_ref: Option<KernelRef>,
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
            if let Some(kref) = &existing.kernel_ref {
                new_kkey = Some(kref.key());
            }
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
    if let Some(kref) = kernel_ref {
        guard.by_kernel_key.insert(kref.key(), key);
    }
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
        let kernel_ref = body.as_ref().map(KernelStore::intern);

        let mut guard = self.state.lock().expect("LinkRegistry: lock poisoned");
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
            .lock()
            .expect("LinkRegistry: lock poisoned")
            .by_portable
            .get(&key)
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::variance::Variance;

    use crate::linker::v1alpha1::{
        ABI_VERSION_TAG, AbiKind, AbiStage, AlgebraicAssumptions, DependencySummary, DomainSort,
        IsaTag, KERNEL_CODE_ALIGN, KernelFn, KernelSignature, RangeSort,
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

        let first_impl = NativeImpl::new(
            ImplTarget {
                isa: IsaTag::Neon,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed([8, 8]),
            },
            dummy_aligned_fn(10),
            256,
        )
        .expect("valid first impl");
        let second_impl = NativeImpl::new(
            ImplTarget {
                isa: IsaTag::Neon,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed([16, 8]),
            },
            dummy_aligned_fn(11),
            320,
        )
        .expect("valid second impl");

        // Register opaque with zero impls, then add body + one impl.
        registry
            .register_opaque(contract.clone(), Vec::new())
            .expect("register opaque");
        let updated = registry
            .register_unit(contract.clone(), Some(kernel), alloc::vec![first_impl])
            .expect("upgrade opaque with body and impl");
        assert!(updated.body.is_some());
        assert!(updated.kernel_ref.is_some());
        assert_eq!(updated.impls, alloc::vec![first_impl]);

        // Merging another impl preserves both.
        let merged = registry
            .register_unit(contract, None, alloc::vec![second_impl])
            .expect("merge second impl");
        assert_eq!(merged.impls, alloc::vec![first_impl, second_impl]);
        assert_eq!(registry.lookup(key).unwrap().impls.len(), 2);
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
            dependencies: DependencySummary::from_variance(Variance::X),
            cost_matrix: None,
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
        assert!(opaque.kernel_ref.is_none());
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

        // Wire resolve_ref refuses opaque units with OpaqueRefCannotInline.
        assert_eq!(
            registry.resolve_ref(key),
            Err(LinkerError::OpaqueRefCannotInline { key })
        );

        // Collision with a different contract at the same PortableKey is rejected.
        let mut bad_contract = contract;
        bad_contract.dependencies = DependencySummary::from_variance(Variance::Y);
        assert_eq!(
            registry
                .register_opaque(bad_contract, Vec::new())
                .unwrap_err(),
            LinkerError::Collision { key }
        );

        assert!(registry.unregister(key).is_some());
        assert!(registry.lookup(key).is_none());
    }
}
