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

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::ffi::{CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use pixelflow_ir::{Kernel, LatticeShape};

use crate::emit::{CompiledKernel, StaticKernel};
use crate::linker::dynamic_link::{
    DynamicLinker, LinkRegistry, LinkedUnit, validate_external_desc,
};
use crate::linker::object::decode_metadata;
use crate::linker::v1alpha1::{
    AbiKind, CManifest, ExtentSpec, ExternalKernelDesc, FLAG_HAS_COST_MATRIX, FLAG_HAS_IR_BODY,
    IsaTag, LinkerError, MANIFEST_SYMBOL, NativeImpl,
};
use crate::linker::wire::decode_term;

/// Load a PixelFlow shared object (`.dylib` or `.so`) at `path`, validate its
/// `v1alpha1` [`CManifest`] and all [`ExternalKernelDesc`] / [`crate::linker::CEntryPoint`]
/// records, decode `.pixelflow` metadata, and register every unit into
/// `registry` and `jit_cache::linked`.
///
/// The library is opened with `RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE` and kept
/// resident for the process lifetime so `Pages::Linked` handles stay sound.
///
/// # Errors
///
/// Returns:
/// - [`LinkerError::DynamicLoad`] if `path` is invalid, `dlopen` fails, or
///   [`MANIFEST_SYMBOL`] is missing.
/// - [`LinkerError::VersionMismatch`] if any descriptor or metadata payload
///   does not match `v1alpha1`.
/// - [`LinkerError::InvalidNativeImpl`] if any pointer, alignment (4 KiB),
///   code length, or `cache_digest` invariant fails.
/// - [`LinkerError::InvalidMagic`] / [`LinkerError::InvalidWireIr`] if
///   `.pixelflow` metadata or wire IR fails validation.
/// - [`LinkerError::Collision`] if a conflicting contract occupies the same
///   `PortableKey`.
pub fn load_shared_object(
    path: &Path,
    registry: &LinkRegistry,
) -> Result<Vec<LinkedUnit>, LinkerError> {
    let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        LinkerError::DynamicLoad(format!(
            "shared object path contains interior NUL byte: {}",
            path.display()
        ))
    })?;
    let c_sym =
        CString::new(MANIFEST_SYMBOL).expect("MANIFEST_SYMBOL is a valid ASCII C identifier");

    let flags = libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE;
    // SAFETY: `c_path` is a valid NUL-terminated path; `RTLD_NODELETE` keeps
    // the mapping resident for the process lifetime (never `dlclose`d).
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
    // resident for the lifetime of the process.
    unsafe { register_manifest(&*manifest_ptr, registry) }
}

/// Validate and register all kernel units referenced by a process-lifetime
/// [`CManifest`] into `registry` and `jit_cache::linked`.
///
/// # Safety
///
/// `manifest` and every non-null pointer reachable from it (`ptr`, each
/// [`ExternalKernelDesc`], `entries_ptr`, `meta_ptr`, and each code entrypoint
/// `entry`) must point to valid, immutable, process-lifetime memory (e.g. from
/// a static link or an `RTLD_NODELETE` `dlopen`).
///
/// # Errors
///
/// Returns [`LinkerError`] on version mismatch, invalid metadata/wire IR,
/// alignment or digest violations, or registry collisions.
pub unsafe fn register_manifest(
    manifest: &CManifest,
    registry: &LinkRegistry,
) -> Result<Vec<LinkedUnit>, LinkerError> {
    if manifest.len > 0 && manifest.ptr.is_null() {
        return Err(LinkerError::InvalidNativeImpl(
            "CManifest has non-zero len with null ptr",
        ));
    }

    let host_isa = IsaTag::from(crate::isa::detect());
    let mut units = Vec::with_capacity(manifest.len);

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
        let unit = unsafe { register_external_desc(desc, host_isa, registry)? };
        units.push(unit);
    }

    Ok(units)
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

unsafe fn register_external_desc(
    desc: &ExternalKernelDesc,
    host_isa: IsaTag,
    registry: &LinkRegistry,
) -> Result<LinkedUnit, LinkerError> {
    validate_external_desc(desc)?;

    let meta_bytes = if desc.meta_len == 0 {
        &[][..]
    } else {
        // SAFETY: `validate_external_desc` checked `meta_ptr` non-null; caller guarantees validity.
        unsafe { core::slice::from_raw_parts(desc.meta_ptr, desc.meta_len) }
    };
    let (contract, wire_ir) = decode_metadata(meta_bytes)?;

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

    match wire_ir {
        Some(wire) => {
            let (arena, root) = decode_term(&wire, |pk| registry.resolve_ref(pk))?;
            let kernel = Kernel::from_parts(arena, root);
            let unit = registry.register_unit(contract, Some(kernel.clone()), impls.clone())?;

            for native in impls {
                if native.isa != host_isa || native.abi != AbiKind::Collapse {
                    continue;
                }
                let ExtentSpec::Fixed(extent) = native.extent else {
                    continue;
                };
                let shape = LatticeShape::new(extent);
                let expected_digest = crate::jit_cache::key_digest(&kernel, shape);
                if desc.cache_digest != expected_digest {
                    return Err(LinkerError::InvalidNativeImpl(
                        "ExternalKernelDesc cache_digest disagrees with decoded kernel",
                    ));
                }
                let ptr = native.entry as *const u8;
                // SAFETY: process-lifetime `RTLD_NODELETE` executable code validated to 4 KiB align.
                let code_slice: &'static [u8] =
                    unsafe { core::slice::from_raw_parts(ptr, native.code_len) };
                // SAFETY: `StaticKernel` wraps 4 KiB-aligned whole `KernelFn` bytes.
                let static_kernel = unsafe { StaticKernel::new(code_slice) };
                crate::jit_cache::linked::install(&kernel, shape, desc.cache_digest, |tables| {
                    static_kernel.compiled(tables)
                });
            }

            Ok(unit)
        }
        None => registry.register_opaque(contract, impls),
    }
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
