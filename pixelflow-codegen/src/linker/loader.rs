//! Dynamic shared-object (`.dylib` / `.so`) loader and manifest registration.
//!
//! Loads PixelFlow shared libraries via POSIX `dlopen(..., RTLD_NOW |
//! RTLD_LOCAL | RTLD_NODELETE)` and resolves [`MANIFEST_SYMBOL`]
//! (`pixelflow_manifest_v1alpha1`) via `dlsym`.
//!
//! ## Residency Invariant (`Pages::Linked`)
//!
//! Loaded native entrypoints are wrapped as zero-copy [`StaticKernel`] handles
//! (`Pages::Linked`, never `munmap`ped). Opening libraries with
//! `RTLD_NODELETE` and never calling `dlclose` guarantees that mapped text
//! pages remain valid for the process lifetime, matching ABI §4.3.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::ffi::{CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use pixelflow_ir::{Kernel, KernelRef, KernelStore, LatticeShape};

use crate::emit::{CompiledKernel, StaticKernel};
use crate::linker::dynamic_link::{LinkRegistry, LoadedExport, validate_external_desc};
use crate::linker::object::{UnitMetadata, decode_metadata};
use crate::linker::v1alpha1::{
    ABI_VERSION, AbiKind, CManifest, Contract, ExportBinding, ExtentSpec, ExternalKernelDesc,
    FLAG_HAS_COST_MATRIX, FLAG_HAS_IR_BODY, IsaTag, LinkerError, MANIFEST_SYMBOL, NativeImpl,
    PARAM_SLOT_DROPPED, PortableKey, UniformSort,
};
use crate::linker::wire::decode_term;

/// Load a PixelFlow shared object (`.dylib` or `.so`) at `path`, validate its
/// `v1alpha1` [`CManifest`] and all [`ExternalKernelDesc`] /
/// [`crate::linker::CEntryPoint`] / [`crate::linker::CParamDesc`] records,
/// decode `.pixelflow` metadata, and atomically register every unit into
/// `registry` and `jit_cache::linked`.
///
/// The library is opened with `RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE` and kept
/// resident for the process lifetime so `Pages::Linked` handles stay sound.
///
/// # Safety
///
/// `path` must point to a trusted shared object: `dlopen` executes arbitrary
/// library initializers (`.init_array` / `__mod_init_func`), and the exported
/// [`MANIFEST_SYMBOL`] (`CManifest`) and every pointer reachable from it
/// (`ptr`, each `ExternalKernelDesc`, `name_ptr`, `params_ptr`, `entries_ptr`,
/// `meta_ptr`, and each code entrypoint `entry`) are trusted as valid,
/// immutable, process-lifetime memory.
///
/// # Errors
///
/// Returns:
/// - [`LinkerError::DynamicLoad`] if `path` is invalid, `dlopen` fails, or
///   [`MANIFEST_SYMBOL`] is missing.
/// - [`LinkerError::InvalidMagic`] / [`LinkerError::VersionMismatch`] if any
///   descriptor or metadata payload does not match `v1alpha1`.
/// - [`LinkerError::InvalidNativeImpl`] if any pointer, alignment (4 KiB),
///   code length, `portable_key`, `cache_digest`, parameter binding, or host
///   CPU-tier compatibility check fails.
/// - [`LinkerError::InvalidWireIr`] if `.pixelflow` metadata or wire IR fails
///   validation.
/// - [`LinkerError::Collision`] if a conflicting contract occupies the same
///   `PortableKey`.
///
/// On any error, `registry` and `jit_cache::linked` are left untouched.
pub unsafe fn load_shared_object(
    path: &Path,
    registry: &LinkRegistry,
) -> Result<Vec<LoadedExport>, LinkerError> {
    let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        LinkerError::DynamicLoad(format!(
            "shared object path contains interior NUL byte: {}",
            path.display()
        ))
    })?;
    let c_sym =
        CString::new(MANIFEST_SYMBOL).expect("MANIFEST_SYMBOL is a valid ASCII C identifier");

    let flags = libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE;
    // SAFETY: caller trusts `path` for `dlopen`; `c_path` is a valid NUL-terminated
    // path and `RTLD_NODELETE` keeps the mapping resident for the process lifetime.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), flags) };
    if handle.is_null() {
        return Err(LinkerError::DynamicLoad(format!(
            "dlopen({}) failed: {}",
            path.display(),
            last_dlerror()
        )));
    }

    // SAFETY: `handle` is a valid non-null dlopen handle and `c_sym` is NUL-terminated.
    let sym_ptr = unsafe { libc::dlsym(handle, c_sym.as_ptr()) };
    if sym_ptr.is_null() {
        return Err(LinkerError::DynamicLoad(format!(
            "dlsym({}, {MANIFEST_SYMBOL}) failed: {}",
            path.display(),
            last_dlerror()
        )));
    }

    let manifest_ptr = sym_ptr.cast::<CManifest>();
    // SAFETY: `MANIFEST_SYMBOL` exports a static, read-only `#[repr(C)] CManifest`
    // resident for the lifetime of the process (guaranteed by caller).
    unsafe { register_manifest(&*manifest_ptr, registry) }
}

/// Validate and atomically register all kernel units referenced by a
/// process-lifetime [`CManifest`] into `registry` and `jit_cache::linked`.
///
/// Performs two-phase validate-then-commit: every descriptor, metadata block,
/// `portable_key`, `cache_digest`, parameter table, entrypoint, and host-tier
/// availability check must succeed for every unit before any unit is committed
/// to `registry` or installed into `jit_cache::linked`.
///
/// # Safety
///
/// `manifest` and every non-null pointer reachable from it (`ptr`, each
/// [`ExternalKernelDesc`], `name_ptr`, `params_ptr`, `entries_ptr`, `meta_ptr`,
/// and each code entrypoint `entry`) must point to valid, immutable,
/// process-lifetime memory (e.g. from a static link or an `RTLD_NODELETE`
/// `dlopen`).
///
/// # Errors
///
/// Returns [`LinkerError`] on magic/version mismatch, invalid metadata/wire IR,
/// alignment, `portable_key`, `cache_digest`, missing host CPU-tier entrypoint,
/// or registry collision, leaving `registry` untouched.
pub unsafe fn register_manifest(
    manifest: &CManifest,
    registry: &LinkRegistry,
) -> Result<Vec<LoadedExport>, LinkerError> {
    if manifest.len > 0 && manifest.ptr.is_null() {
        return Err(LinkerError::InvalidNativeImpl(
            "CManifest has non-zero len with null ptr",
        ));
    }

    let host_isa = IsaTag::from(crate::isa::detect());
    let mut staged = StagedManifest::new(registry, manifest.len);

    // Phase 1: validate every descriptor completely without mutating `registry` or `jit_cache`.
    for i in 0..manifest.len {
        // SAFETY: caller guarantees `manifest.ptr` has `manifest.len` valid entries.
        let desc_ptr = unsafe { *manifest.ptr.add(i) };
        if desc_ptr.is_null() {
            return Err(LinkerError::InvalidNativeImpl(
                "CManifest contains null ExternalKernelDesc pointer",
            ));
        }
        // SAFETY: caller guarantees each descriptor pointer is valid and static.
        let desc = unsafe { &*desc_ptr };
        // SAFETY: caller upholds pointer validity for all fields reachable from `desc`.
        unsafe { staged.validate_desc(desc, host_isa)? };
    }

    // Phase 2: atomically commit all units to `registry`, then install host Collapse entries.
    let mut install_plan = Vec::new();
    let mut exports = Vec::with_capacity(staged.units.len());
    let mut commit_batch = Vec::with_capacity(staged.units.len());
    for unit in staged.units {
        if let (Some(kernel), Some((shape, digest, native))) = (&unit.body, unit.host_install) {
            install_plan.push((kernel.clone(), shape, digest, native));
        }
        exports.push(unit.export);
        commit_batch.push((unit.contract, unit.body, unit.impls));
    }

    let committed = registry.commit_units(commit_batch)?;

    for (kernel, shape, digest, native) in install_plan {
        let ptr = native.entry as *const u8;
        // SAFETY: process-lifetime `RTLD_NODELETE` executable code validated to 4 KiB align.
        let code_slice: &'static [u8] =
            unsafe { core::slice::from_raw_parts(ptr, native.code_len) };
        // SAFETY: `StaticKernel` wraps 4 KiB-aligned whole `KernelFn` bytes.
        let static_kernel = unsafe { StaticKernel::new(code_slice) };
        crate::jit_cache::linked::install(&kernel, shape, digest, |tables| {
            static_kernel.compiled(tables)
        });
    }

    let loaded = exports
        .into_iter()
        .zip(committed)
        .map(|(export, unit)| LoadedExport { export, unit })
        .collect();
    Ok(loaded)
}

/// Wrap a process-lifetime resident [`NativeImpl`] (such as one loaded via
/// [`load_shared_object`]) as a zero-copy [`CompiledKernel`] (`Pages::Linked`).
///
/// # Safety
///
/// `native.entry` must point to at least `native.code_len` bytes of valid
/// executable machine code for the running host ISA, remaining mapped for the
/// lifetime of the process.
///
/// # Errors
///
/// Returns [`LinkerError::InvalidNativeImpl`] if `native` fails validation.
pub unsafe fn compiled_kernel_from_impl(
    native: NativeImpl,
    tables: usize,
) -> Result<CompiledKernel, LinkerError> {
    let validated = native.validate()?;
    let ptr = validated.entry as *const u8;
    // SAFETY: caller guarantees process-lifetime executable code at `ptr..ptr+code_len`.
    let slice: &'static [u8] = unsafe { core::slice::from_raw_parts(ptr, validated.code_len) };
    // SAFETY: `StaticKernel` requires a 4 KiB-aligned whole `KernelFn` in executable memory.
    let static_kernel = unsafe { StaticKernel::new(slice) };
    Ok(static_kernel.compiled(tables))
}

struct ValidatedUnit {
    contract: Contract,
    export: ExportBinding,
    body: Option<Kernel>,
    impls: Vec<NativeImpl>,
    host_install: Option<(LatticeShape, u64, NativeImpl)>,
}

struct StagedManifest<'a> {
    registry: &'a LinkRegistry,
    units: Vec<ValidatedUnit>,
    staged_refs: BTreeMap<PortableKey, Option<KernelRef>>,
}

impl<'a> StagedManifest<'a> {
    fn new(registry: &'a LinkRegistry, capacity: usize) -> Self {
        Self {
            registry,
            units: Vec::with_capacity(capacity),
            staged_refs: BTreeMap::new(),
        }
    }

    fn resolve_ref(&self, key: PortableKey) -> Result<KernelRef, LinkerError> {
        if let Some(entry) = self.staged_refs.get(&key) {
            return entry
                .clone()
                .ok_or(LinkerError::OpaqueRefCannotInline { key });
        }
        self.registry.resolve_ref(key)
    }

    unsafe fn validate_desc(
        &mut self,
        desc: &ExternalKernelDesc,
        host_isa: IsaTag,
    ) -> Result<(), LinkerError> {
        validate_external_desc(desc)?;

        let meta_bytes = if desc.meta_len == 0 {
            &[][..]
        } else {
            // SAFETY: `validate_external_desc` checked `meta_ptr` non-null; caller guarantees validity.
            unsafe { core::slice::from_raw_parts(desc.meta_ptr, desc.meta_len) }
        };
        let UnitMetadata {
            contract,
            export,
            body: wire_ir,
        } = decode_metadata(meta_bytes)?;

        if desc.portable_key != contract.portable_key.bits() {
            return Err(LinkerError::InvalidNativeImpl(
                "ExternalKernelDesc portable_key disagrees with .pixelflow Contract",
            ));
        }
        if desc.tables as usize != contract.signature.buffers.len() {
            return Err(LinkerError::InvalidNativeImpl(
                "ExternalKernelDesc tables count disagrees with .pixelflow Contract",
            ));
        }
        if desc.uniforms as usize != contract.signature.uniforms.len() {
            return Err(LinkerError::InvalidNativeImpl(
                "ExternalKernelDesc uniforms count disagrees with .pixelflow Contract",
            ));
        }
        if (desc.flags & FLAG_HAS_IR_BODY != 0) != wire_ir.is_some() {
            return Err(LinkerError::InvalidNativeImpl(
                "ExternalKernelDesc FLAG_HAS_IR_BODY disagrees with .pixelflow payload",
            ));
        }
        if (desc.flags & FLAG_HAS_COST_MATRIX != 0) != contract.cost_matrix.is_some() {
            return Err(LinkerError::InvalidNativeImpl(
                "ExternalKernelDesc FLAG_HAS_COST_MATRIX disagrees with .pixelflow payload",
            ));
        }

        // Cross-check C-ABI entry name and parameter descriptors against `.pixelflow` ExportBinding.
        // SAFETY: caller upholds pointer validity for `name_ptr` and `params_ptr`.
        unsafe { validate_c_name_and_params(desc, &export)? };

        let mut impls = Vec::with_capacity(desc.entries_len);
        for j in 0..desc.entries_len {
            // SAFETY: `validate_external_desc` checked `entries_ptr` non-null; caller guarantees bounds.
            let entry_ptr = unsafe { desc.entries_ptr.add(j) };
            let raw_bytes = entry_ptr.cast::<u8>();
            // Validate `#[repr(u8)]` enum discriminants before forming `&CEntryPoint`.
            // SAFETY: `entry_ptr` points to a readable `CEntryPoint` (>= 2 bytes).
            let (isa_byte, abi_byte) = unsafe { (*raw_bytes, *raw_bytes.add(1)) };
            if IsaTag::from_u8(isa_byte).is_none() {
                return Err(LinkerError::InvalidNativeImpl("unknown CEntryPoint IsaTag"));
            }
            if AbiKind::from_u8(abi_byte).is_none() {
                return Err(LinkerError::InvalidNativeImpl(
                    "unknown CEntryPoint AbiKind",
                ));
            }
            // SAFETY: enum discriminants are valid and pointer is aligned & readable.
            let raw_entry = unsafe { &*entry_ptr };
            let native = NativeImpl::try_from_c(raw_entry)?;
            impls.push(native);
        }

        // Select the runnable Collapse entry for the host CPU tier (prefer exact match,
        // fall back to narrower runnable tier such as AVX2 on an AVX-512 host).
        let host_collapse =
            select_host_collapse(&impls, host_isa).ok_or(LinkerError::InvalidNativeImpl(
                "manifest unit contains no runnable Collapse entrypoint for host CPU tier",
            ))?;

        let (body, host_install) = match wire_ir {
            Some(wire) => {
                // Verify Contract's portable_key matches its decoded WireIr + signature.
                let expected_key =
                    PortableKey::derive(ABI_VERSION, &contract.signature, &wire.canonical_nodes);
                if contract.portable_key != expected_key {
                    return Err(LinkerError::InvalidNativeImpl(
                        "Contract portable_key disagrees with WireIr body and signature",
                    ));
                }

                let (arena, root) = decode_term(&wire, |pk| self.resolve_ref(pk))?;
                let kernel = Kernel::from_parts(arena, root);

                // Validate `cache_digest` unconditionally for every fixed-extent Collapse entry
                // (not only host-tier entries).
                for native in &impls {
                    if native.abi != AbiKind::Collapse {
                        continue;
                    }
                    if let ExtentSpec::Fixed(extent) = native.extent {
                        let shape = LatticeShape::new(extent);
                        let expected_digest = crate::jit_cache::key_digest(&kernel, shape);
                        if desc.cache_digest != expected_digest {
                            return Err(LinkerError::InvalidNativeImpl(
                                "ExternalKernelDesc cache_digest disagrees with decoded kernel",
                            ));
                        }
                    }
                }

                let install = match host_collapse.extent {
                    ExtentSpec::Fixed(extent) => {
                        Some((LatticeShape::new(extent), desc.cache_digest, host_collapse))
                    }
                    ExtentSpec::Dynamic => None,
                };
                let kref = KernelStore::intern(&kernel);
                self.staged_refs
                    .entry(contract.portable_key)
                    .and_modify(|slot| {
                        if slot.is_none() {
                            *slot = Some(kref.clone());
                        }
                    })
                    .or_insert(Some(kref));
                (Some(kernel), install)
            }
            None => {
                self.staged_refs
                    .entry(contract.portable_key)
                    .or_insert(None);
                (None, None)
            }
        };

        self.units.push(ValidatedUnit {
            contract,
            export,
            body,
            impls,
            host_install,
        });
        Ok(())
    }
}

fn select_host_collapse(impls: &[NativeImpl], host_isa: IsaTag) -> Option<NativeImpl> {
    let mut fallback = None;
    for &candidate in impls {
        if candidate.abi != AbiKind::Collapse {
            continue;
        }
        if candidate.isa == host_isa {
            return Some(candidate);
        }
        if host_isa.can_execute(candidate.isa) && fallback.is_none() {
            fallback = Some(candidate);
        }
    }
    fallback
}

unsafe fn validate_c_name_and_params(
    desc: &ExternalKernelDesc,
    export: &ExportBinding,
) -> Result<(), LinkerError> {
    let c_name = if desc.name_ptr.is_null() {
        None
    } else {
        // SAFETY: caller guarantees `name_ptr` points to `name_len` valid bytes + NUL.
        let bytes = unsafe { core::slice::from_raw_parts(desc.name_ptr, desc.name_len) };
        let nul = unsafe { *desc.name_ptr.add(desc.name_len) };
        if nul != 0 {
            return Err(LinkerError::InvalidNativeImpl(
                "ExternalKernelDesc name_ptr is not NUL-terminated",
            ));
        }
        let s = core::str::from_utf8(bytes).map_err(|_| {
            LinkerError::InvalidNativeImpl("ExternalKernelDesc name_ptr is not valid UTF-8")
        })?;
        Some(s)
    };
    if c_name != export.entry_name.as_deref() {
        return Err(LinkerError::InvalidNativeImpl(
            "ExternalKernelDesc entry name disagrees with .pixelflow ExportBinding",
        ));
    }

    if desc.params_len != export.parameters.len() {
        return Err(LinkerError::InvalidNativeImpl(
            "ExternalKernelDesc params_len disagrees with .pixelflow ExportBinding",
        ));
    }
    for (idx, expected) in export.parameters.iter().enumerate() {
        // SAFETY: `validate_external_desc` checked `params_ptr` non-null when `params_len > 0`.
        let param_ptr = unsafe { desc.params_ptr.add(idx) };
        let raw_bytes = param_ptr.cast::<u8>();
        // Validate `UniformSort` discriminant at offset 16 before forming `&CParamDesc`.
        // SAFETY: `param_ptr` points to a readable 24-byte `CParamDesc`.
        let sort_byte = unsafe { *raw_bytes.add(16) };
        let Some(sort) = UniformSort::from_u8(sort_byte) else {
            return Err(LinkerError::InvalidNativeImpl(
                "unknown CParamDesc UniformSort",
            ));
        };
        // SAFETY: enum discriminant is valid and pointer is aligned & readable.
        let c_param = unsafe { &*param_ptr };
        if c_param._reserved != [0, 0, 0] {
            return Err(LinkerError::InvalidNativeImpl(
                "CParamDesc has non-zero reserved bytes",
            ));
        }
        if c_param.name_ptr.is_null() {
            return Err(LinkerError::InvalidNativeImpl(
                "CParamDesc has null name_ptr",
            ));
        }
        // SAFETY: caller guarantees `name_ptr` points to `name_len` valid bytes + NUL.
        let p_bytes = unsafe { core::slice::from_raw_parts(c_param.name_ptr, c_param.name_len) };
        let p_nul = unsafe { *c_param.name_ptr.add(c_param.name_len) };
        if p_nul != 0 {
            return Err(LinkerError::InvalidNativeImpl(
                "CParamDesc name_ptr is not NUL-terminated",
            ));
        }
        let p_name = core::str::from_utf8(p_bytes).map_err(|_| {
            LinkerError::InvalidNativeImpl("CParamDesc name_ptr is not valid UTF-8")
        })?;
        let expected_slot = expected.slot.unwrap_or(PARAM_SLOT_DROPPED);
        if p_name != expected.name || sort != expected.sort || c_param.slot != expected_slot {
            return Err(LinkerError::InvalidNativeImpl(
                "CParamDesc disagrees with .pixelflow Contract parameter binding",
            ));
        }
    }
    Ok(())
}

fn last_dlerror() -> String {
    // SAFETY: `dlerror` returns either null or a valid NUL-terminated static/TLS C string.
    let err_ptr = unsafe { libc::dlerror() };
    if err_ptr.is_null() {
        return String::from("unknown dlerror");
    }
    // SAFETY: non-null pointer returned by `dlerror` is NUL-terminated.
    unsafe { CStr::from_ptr(err_ptr) }
        .to_string_lossy()
        .into_owned()
}
