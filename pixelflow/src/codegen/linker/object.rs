//! Native relocatable object (`.o`) emission and `.pixelflow` metadata codec.
//!
//! Emits ELF64 (`ObjectFormat::Elf`) and Mach-O 64-bit (`ObjectFormat::MachO`)
//! relocatable object files for both x86-64 and AArch64 targets without any
//! `target_os` or `target_arch` conditional compilation: format and
//! architecture are explicit data parameters.
//!
//! Each emitted object contains:
//! - 4 KiB-aligned (`KERNEL_CODE_ALIGN = 4096`) PIC machine code in `.text` /
//!   `__TEXT,__text` (satisfying AArch64 `AdrpAdd` page-delta invariants).
//! - Versioned `.pixelflow` / `__DATA,__pixelflow` metadata payloads carrying
//!   `ABI_MAGIC`, `ABI_VERSION`, the portable [`Contract`], and optional
//!   [`WireIr`].
//! - Relocated `#[repr(C)]` [`CEntryPoint`], [`ExternalKernelDesc`], and
//!   [`CManifest`] tables in `.data.rel.ro` / `__DATA_CONST,__const`, exporting
//!   [`MANIFEST_SYMBOL`] (`pixelflow_manifest_v1alpha5`; prefixed with `_`
//!   automatically on Mach-O so `dlsym` resolves it directly).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::{offset_of, size_of};
use std::path::Path;
use std::process::Command;

use crate::ir::kind::{OpCode, OpKind, OpMap};
use crate::ir::operations::OperationMatrix;
use crate::ir::variance::Variance;
use object::write::{
    MachOBuildVersion, Object, Relocation, StandardSection, Symbol, SymbolSection,
};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationEncoding, RelocationFlags, RelocationKind,
    SectionKind, SymbolFlags, SymbolKind, SymbolScope,
};

use crate::codegen::linker::static_link::StaticArtifact;
use crate::codegen::linker::v1alpha1::{
    ABI_MAGIC, ABI_VERSION, AbiKind, AbiVersion, AlgebraicAssumptions, BufferSchema, CEntryPoint,
    CManifest, CParamDesc, Contract, CostMatrix, CostMatrixEntry, CutOpCount, DomainSort,
    ExportBinding, ExtentSpec, ExternalKernelDesc, FLAG_HAS_COST_MATRIX, FLAG_HAS_FACTORIZATION,
    FLAG_HAS_IR_BODY, FactorCut, Factorization, FieldSort, IsaTag, KERNEL_CODE_ALIGN,
    KernelSignature, LinkerError, MANIFEST_SYMBOL, PARAM_SLOT_DROPPED, ParamBinding, PortableKey,
    RangeSort, UniformSchema, UniformSort, WireErrorKind, strict_bound_index,
    uniform_stage_from_u8, variance_from_raw_bits,
};
use crate::codegen::linker::wire::WireIr;

// Compile-time verification that our 64-bit C-ABI serialization layout matches
// the `#[repr(C)]` Rust struct definitions byte-for-byte.
const _: () = {
    if size_of::<usize>() == 8 {
        assert!(size_of::<CEntryPoint>() == 32);
        assert!(offset_of!(CEntryPoint, isa) == 0);
        assert!(offset_of!(CEntryPoint, abi) == 1);
        assert!(offset_of!(CEntryPoint, extent_kind) == 2);
        assert!(offset_of!(CEntryPoint, _reserved) == 3);
        assert!(offset_of!(CEntryPoint, extent) == 4);
        assert!(offset_of!(CEntryPoint, entry) == 16);
        assert!(offset_of!(CEntryPoint, code_len) == 24);

        assert!(size_of::<CParamDesc>() == 24);
        assert!(offset_of!(CParamDesc, name_ptr) == 0);
        assert!(offset_of!(CParamDesc, name_len) == 8);
        assert!(offset_of!(CParamDesc, sort) == 16);
        assert!(offset_of!(CParamDesc, _reserved) == 17);
        assert!(offset_of!(CParamDesc, slot) == 20);

        assert!(size_of::<ExternalKernelDesc>() == 104);
        assert!(offset_of!(ExternalKernelDesc, magic) == 0);
        assert!(offset_of!(ExternalKernelDesc, abi_version) == 4);
        assert!(offset_of!(ExternalKernelDesc, flags) == 8);
        assert!(offset_of!(ExternalKernelDesc, tables) == 12);
        assert!(offset_of!(ExternalKernelDesc, uniforms) == 16);
        assert!(offset_of!(ExternalKernelDesc, _reserved) == 20);
        assert!(offset_of!(ExternalKernelDesc, portable_key) == 24);
        assert!(offset_of!(ExternalKernelDesc, cache_digest) == 32);
        assert!(offset_of!(ExternalKernelDesc, name_ptr) == 40);
        assert!(offset_of!(ExternalKernelDesc, name_len) == 48);
        assert!(offset_of!(ExternalKernelDesc, params_ptr) == 56);
        assert!(offset_of!(ExternalKernelDesc, params_len) == 64);
        assert!(offset_of!(ExternalKernelDesc, entries_ptr) == 72);
        assert!(offset_of!(ExternalKernelDesc, entries_len) == 80);
        assert!(offset_of!(ExternalKernelDesc, meta_ptr) == 88);
        assert!(offset_of!(ExternalKernelDesc, meta_len) == 96);

        assert!(size_of::<CManifest>() == 16);
        assert!(offset_of!(CManifest, ptr) == 0);
        assert!(offset_of!(CManifest, len) == 8);
    }
};

/// Target native object container format (pure data; no `target_os` checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjectFormat {
    /// ELF64 (Linux / SysV).
    Elf,
    /// Mach-O 64-bit (macOS).
    MachO,
}

impl ObjectFormat {
    const fn to_binary_format(self) -> BinaryFormat {
        match self {
            Self::Elf => BinaryFormat::Elf,
            Self::MachO => BinaryFormat::MachO,
        }
    }
}

/// Target 64-bit CPU architecture for an emitted object file (pure data).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjectArch {
    /// x86-64 (`Avx2` and/or `Avx512` tiers).
    X86_64,
    /// AArch64 (`Neon` tier).
    AArch64,
}

impl ObjectArch {
    /// Whether this object architecture can carry code emitted for `isa`.
    #[must_use]
    pub const fn accepts_isa(self, isa: IsaTag) -> bool {
        match (self, isa) {
            (Self::X86_64, IsaTag::Avx2 | IsaTag::Avx512) | (Self::AArch64, IsaTag::Neon) => true,
            (Self::X86_64, IsaTag::Neon) | (Self::AArch64, IsaTag::Avx2 | IsaTag::Avx512) => false,
        }
    }

    const fn to_architecture(self) -> Architecture {
        match self {
            Self::X86_64 => Architecture::X86_64,
            Self::AArch64 => Architecture::Aarch64,
        }
    }
}

/// Target object container format paired with its 64-bit CPU architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObjectTarget {
    /// Native object file container format (ELF or Mach-O).
    pub format: ObjectFormat,
    /// Target 64-bit CPU architecture.
    pub arch: ObjectArch,
}

/// One compiled native code entry to embed into an object file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectCodeEntry {
    /// Target ISA of `code`.
    pub isa: IsaTag,
    /// Calling convention of `code`.
    pub abi: AbiKind,
    /// Lattice extent specialization of `code`.
    pub extent: ExtentSpec,
    /// Self-contained PIC machine code bytes (placed on a 4 KiB boundary).
    pub code: Vec<u8>,
}

/// One kernel unit to serialize into a relocatable `.o` object file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectUnit {
    /// ABI version stamped into `ExternalKernelDesc` and `.pixelflow` metadata.
    pub abi_version: AbiVersion,
    /// Portable semantic contract of the kernel unit.
    pub contract: Contract,
    /// Export name and declaration-order parameter bindings for this unit.
    pub export: ExportBinding,
    /// Primary `Collapse` compile-cache digest (`jit_cache::key_digest`).
    pub cache_digest: u64,
    /// Optional Static-Link wire IR body (`None` produces an opaque unit).
    pub body: Option<WireIr>,
    /// Native code realizations for this unit.
    pub entries: Vec<ObjectCodeEntry>,
}

/// Decoded `.pixelflow` metadata payload for one object/manifest unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitMetadata {
    /// Portable semantic contract of the kernel.
    pub contract: Contract,
    /// Export name and declaration-order parameter-to-slot bindings.
    pub export: ExportBinding,
    /// Optional Static-Link wire IR body (`None` for opaque units).
    pub body: Option<WireIr>,
}

impl ObjectUnit {
    /// Construct an [`ObjectUnit`] from a [`StaticArtifact`], its compile-cache
    /// `cache_digest`, and compiled native `entries`.
    #[must_use]
    pub fn from_static_artifact(
        artifact: StaticArtifact,
        cache_digest: u64,
        entries: Vec<ObjectCodeEntry>,
    ) -> Self {
        Self {
            abi_version: artifact.abi_version,
            contract: artifact.contract,
            export: ExportBinding::anonymous(),
            cache_digest,
            body: Some(artifact.body),
            entries,
        }
    }

    /// Construct an opaque [`ObjectUnit`] (`body: None`) with a [`Contract`]
    /// and native code `entries`.
    #[must_use]
    pub fn opaque(contract: Contract, cache_digest: u64, entries: Vec<ObjectCodeEntry>) -> Self {
        Self {
            abi_version: ABI_VERSION,
            contract,
            export: ExportBinding::anonymous(),
            cache_digest,
            body: None,
            entries,
        }
    }

    /// Attach an [`ExportBinding`] (entry name and declaration-order parameter bindings).
    #[must_use]
    pub fn with_export(mut self, export: ExportBinding) -> Self {
        self.export = export;
        self
    }

    /// Override the stamped [`AbiVersion`] (primarily for version-mismatch testing).
    #[must_use]
    pub const fn with_abi_version(mut self, abi_version: AbiVersion) -> Self {
        self.abi_version = abi_version;
        self
    }
}

/// Serialize a `v1alpha5` [`UnitMetadata`] ([`Contract`], [`ExportBinding`], and
/// optional [`WireIr`]) into the `.pixelflow` section payload format (prefixed
/// with [`ABI_MAGIC`] and [`ABI_VERSION`]).
#[must_use]
pub fn encode_metadata(meta: &UnitMetadata) -> Vec<u8> {
    encode_metadata_with_version(ABI_VERSION, meta)
}

/// Serialize a [`UnitMetadata`] stamped with `abi_version`.
#[must_use]
pub fn encode_metadata_with_version(abi_version: AbiVersion, meta: &UnitMetadata) -> Vec<u8> {
    let contract = &meta.contract;
    let export = &meta.export;
    let body = meta.body.as_ref();
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(&ABI_MAGIC);
    out.extend_from_slice(&abi_version.to_u32().to_le_bytes());
    out.extend_from_slice(&contract.portable_key.bits().to_le_bytes());

    // KernelSignature
    match contract.signature.domain {
        DomainSort::R2 => out.push(0),
        DomainSort::Z2 => out.push(1),
        DomainSort::Lattice([w, h]) => {
            out.push(2);
            out.extend_from_slice(&w.to_le_bytes());
            out.extend_from_slice(&h.to_le_bytes());
        }
    }
    match &contract.signature.range {
        RangeSort::Real => out.push(0),
        RangeSort::Int => out.push(1),
        RangeSort::Mask => out.push(2),
        RangeSort::Record(fields) => {
            out.push(3);
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for field in fields {
                out.push(match field {
                    FieldSort::Real => 0,
                    FieldSort::Int => 1,
                    FieldSort::Mask => 2,
                });
            }
        }
    }
    out.extend_from_slice(&(contract.signature.uniforms.len() as u32).to_le_bytes());
    for u in &contract.signature.uniforms {
        out.push(u.sort as u8);
        match u.default {
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            None => out.push(0),
        }
        u.admits.encode_canonical(&mut out);
        out.push(u.stage.to_u8());
    }
    out.extend_from_slice(&(contract.signature.buffers.len() as u32).to_le_bytes());
    for b in &contract.signature.buffers {
        out.extend_from_slice(&b.width.to_le_bytes());
        out.extend_from_slice(&b.height.to_le_bytes());
    }

    // Legacy axis slots are redundant, but remain on the wire.
    out.extend_from_slice(&contract.dependencies.bits().to_le_bytes());
    for mask in contract
        .dependencies
        .project_coordinates([Variance::X, Variance::Y], Variance::CONST)
    {
        out.extend_from_slice(&mask.bits().to_le_bytes());
    }

    // AlgebraicAssumptions
    out.extend_from_slice(&contract.assumptions.bits().to_le_bytes());

    // Option<CostMatrix>
    match &contract.cost_matrix {
        None => out.push(0),
        Some(cm) => {
            out.push(1);
            out.extend_from_slice(&cm.call_overhead.to_le_bytes());
            out.extend_from_slice(&(cm.entries.len() as u32).to_le_bytes());
            for entry in &cm.entries {
                out.extend_from_slice(&entry.projection.bits().to_le_bytes());
                let [op_byte] = entry.op.marshal().to_bytes();
                out.push(op_byte);
                out.extend_from_slice(&entry.count.to_le_bytes());
            }
        }
    }

    // Factorization
    out.extend_from_slice(&(contract.factorization.cuts.len() as u64).to_le_bytes());
    for cut in &contract.factorization.cuts {
        out.extend_from_slice(&cut.bound_set.bits().to_le_bytes());
        out.extend_from_slice(&(cut.wire_fields.len() as u64).to_le_bytes());
        for field in &cut.wire_fields {
            out.push(match field {
                FieldSort::Real => 0,
                FieldSort::Int => 1,
                FieldSort::Mask => 2,
            });
        }
        out.extend_from_slice(&(cut.ops.len() as u64).to_le_bytes());
        for op_entry in &cut.ops {
            let [op_byte] = op_entry.op.marshal().to_bytes();
            out.push(op_byte);
            out.extend_from_slice(&op_entry.count.to_le_bytes());
        }
    }

    // Option<entry_name>
    match &export.entry_name {
        None => out.push(0),
        Some(name) => {
            out.push(1);
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
        }
    }

    // ParamBinding list in declaration order
    out.extend_from_slice(&(export.parameters.len() as u32).to_le_bytes());
    for param in &export.parameters {
        out.extend_from_slice(&(param.name.len() as u32).to_le_bytes());
        out.extend_from_slice(param.name.as_bytes());
        out.push(param.sort as u8);
        out.extend_from_slice(&param.slot.unwrap_or(PARAM_SLOT_DROPPED).to_le_bytes());
    }

    // Option<WireIr>
    match body {
        None => out.push(0),
        Some(wire) => {
            out.push(1);
            let wire_bytes = wire.to_bytes();
            out.extend_from_slice(&(wire_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&wire_bytes);
        }
    }

    out
}

/// Decode and validate a `.pixelflow` metadata payload into a [`UnitMetadata`].
///
/// # Errors
///
/// Returns:
/// - [`LinkerError::InvalidMagic`] if the 4-byte prefix is not [`ABI_MAGIC`].
/// - [`LinkerError::VersionMismatch`] if the encoded version does not match [`ABI_VERSION`].
/// - [`LinkerError::InvalidWireIr`] if any field is truncated, malformed, or has trailing bytes.
pub fn decode_metadata(bytes: &[u8]) -> Result<UnitMetadata, LinkerError> {
    let mut cur = MetaCursor::new(bytes);
    let magic = cur.read_array::<4>()?;
    if magic != ABI_MAGIC {
        return Err(LinkerError::InvalidMagic { found: magic });
    }
    let version_raw = cur.read_u32()?;
    ABI_VERSION.check_u32(version_raw)?;

    let portable_key = PortableKey::from_bits(cur.read_u64()?);

    let domain_tag_off = cur.pos;
    let domain = match cur.read_u8()? {
        0 => DomainSort::R2,
        1 => DomainSort::Z2,
        2 => DomainSort::Lattice([cur.read_u32()?, cur.read_u32()?]),
        other => {
            return Err(LinkerError::InvalidWireIr {
                offset: domain_tag_off,
                reason: WireErrorKind::UnknownTag(other),
            });
        }
    };

    let range_tag_off = cur.pos;
    let range = match cur.read_u8()? {
        0 => RangeSort::Real,
        1 => RangeSort::Int,
        2 => RangeSort::Mask,
        3 => {
            let count = cur.read_u32()? as usize;
            let mut fields = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                let f_off = cur.pos;
                let field = match cur.read_u8()? {
                    0 => FieldSort::Real,
                    1 => FieldSort::Int,
                    2 => FieldSort::Mask,
                    other => {
                        return Err(LinkerError::InvalidWireIr {
                            offset: f_off,
                            reason: WireErrorKind::UnknownTag(other),
                        });
                    }
                };
                fields.push(field);
            }
            RangeSort::Record(fields)
        }
        other => {
            return Err(LinkerError::InvalidWireIr {
                offset: range_tag_off,
                reason: WireErrorKind::UnknownTag(other),
            });
        }
    };

    let uni_count = cur.read_u32()? as usize;
    let mut uniforms = Vec::with_capacity(uni_count.min(1024));
    for _ in 0..uni_count {
        let sort_off = cur.pos;
        let sort_byte = cur.read_u8()?;
        let sort = UniformSort::from_u8(sort_byte).ok_or(LinkerError::InvalidWireIr {
            offset: sort_off,
            reason: WireErrorKind::InvalidUniformSort(sort_byte),
        })?;
        let flag_off = cur.pos;
        let default = match cur.read_u8()? {
            0 => None,
            1 => Some(f32::from_bits(cur.read_u32()?)),
            other => {
                return Err(LinkerError::InvalidWireIr {
                    offset: flag_off,
                    reason: WireErrorKind::InvalidUniformDefault(other),
                });
            }
        };
        let admits_off = cur.pos;
        let mut rest = &cur.bytes[cur.pos..];
        let start_len = rest.len();
        let admits = crate::ir::arena::Admits::decode_canonical(&mut rest).ok_or(
            LinkerError::InvalidWireIr {
                offset: admits_off,
                reason: WireErrorKind::InvalidUniformAdmits,
            },
        )?;
        cur.pos += start_len - rest.len();
        if let Some(v) = default
            && admits != crate::ir::arena::Admits::Finite
            && !admits.contains(v)
        {
            return Err(LinkerError::InvalidWireIr {
                offset: flag_off,
                reason: WireErrorKind::InvalidUniformAdmits,
            });
        }
        let stage_off = cur.pos;
        let stage_byte = cur.read_u8()?;
        let stage = uniform_stage_from_u8(stage_byte).ok_or(LinkerError::InvalidWireIr {
            offset: stage_off,
            reason: WireErrorKind::InvalidUniformStage(stage_byte),
        })?;
        uniforms.push(UniformSchema {
            sort,
            default,
            admits,
            stage,
        });
    }

    let buf_count_off = cur.pos;
    let buf_count = cur.read_u32()? as usize;
    if buf_count > usize::from(u16::MAX) {
        return Err(LinkerError::InvalidWireIr {
            offset: buf_count_off,
            reason: WireErrorKind::TooManyBuffers(buf_count),
        });
    }
    let mut buffers = Vec::with_capacity(buf_count.min(1024));
    for _ in 0..buf_count {
        let width = cur.read_u32()?;
        let height = cur.read_u32()?;
        buffers.push(BufferSchema { width, height });
    }

    let dependencies = variance_from_raw_bits(cur.read_u64()?);
    for expected in dependencies.project_coordinates([Variance::X, Variance::Y], Variance::CONST) {
        let offset = cur.pos;
        if cur.read_u64()? != expected.bits() {
            return Err(LinkerError::InvalidWireIr {
                offset,
                reason: WireErrorKind::InvalidDependencyProjection,
            });
        }
    }

    let assumptions = AlgebraicAssumptions::from_bits(cur.read_u32()?);

    let has_cm_off = cur.pos;
    let (cost_matrix, validated_op_matrix) = match cur.read_u8()? {
        0 => (None, None),
        1 => {
            let call_overhead = cur.read_u32()?;
            let entry_count = cur.read_u32()? as usize;
            let mut entries = Vec::with_capacity(entry_count.min(1024));
            let mut validate_matrix = OperationMatrix::default();
            for _ in 0..entry_count {
                let proj_off = cur.pos;
                let projection = variance_from_raw_bits(cur.read_u64()?);
                if !projection.without(Variance::COORDS).is_const() {
                    return Err(LinkerError::InvalidWireIr {
                        offset: proj_off,
                        reason: WireErrorKind::InvalidVar(
                            projection.without(Variance::COORDS).bits().trailing_zeros() as u8,
                        ),
                    });
                }
                let op_off = cur.pos;
                let op_byte = cur.read_u8()?;
                let op = OpKind::unmarshal(OpCode::from_bytes([op_byte])).ok_or(
                    LinkerError::InvalidWireIr {
                        offset: op_off,
                        reason: WireErrorKind::UnknownOpCode(op_byte),
                    },
                )?;
                let count_off = cur.pos;
                let count = cur.read_u128()?;
                validate_matrix.record(projection, op, count).map_err(|_| {
                    LinkerError::InvalidWireIr {
                        offset: count_off,
                        reason: WireErrorKind::Overflow,
                    }
                })?;
                entries.push(CostMatrixEntry {
                    projection,
                    op,
                    count,
                });
            }
            (
                Some(CostMatrix {
                    entries,
                    call_overhead,
                }),
                Some(validate_matrix),
            )
        }
        other => {
            return Err(LinkerError::InvalidWireIr {
                offset: has_cm_off,
                reason: WireErrorKind::UnknownTag(other),
            });
        }
    };

    // Factorization
    let cut_count_off = cur.pos;
    let cut_count = cur.read_u64()?;
    if cut_count > 3 {
        return Err(LinkerError::InvalidWireIr {
            offset: cut_count_off,
            reason: WireErrorKind::InvalidFactorization,
        });
    }
    let mut cuts = Vec::with_capacity(cut_count as usize);
    let mut prev_bound_idx: Option<usize> = None;
    for _ in 0..cut_count {
        let bound_off = cur.pos;
        let bound_set = variance_from_raw_bits(cur.read_u64()?);
        let Some(bound_idx) = strict_bound_index(bound_set) else {
            return Err(LinkerError::InvalidWireIr {
                offset: bound_off,
                reason: WireErrorKind::InvalidFactorization,
            });
        };
        if bound_set == dependencies
            || !bound_set.without(dependencies).is_const()
            || prev_bound_idx.is_some_and(|prev| bound_idx <= prev)
        {
            return Err(LinkerError::InvalidWireIr {
                offset: bound_off,
                reason: WireErrorKind::InvalidFactorization,
            });
        }
        prev_bound_idx = Some(bound_idx);

        let wf_count_off = cur.pos;
        let wf_count = cur.read_u64()?;
        if wf_count == 0 {
            return Err(LinkerError::InvalidWireIr {
                offset: wf_count_off,
                reason: WireErrorKind::InvalidFactorization,
            });
        }
        let remaining = (cur.bytes.len() - cur.pos) as u64;
        if wf_count > remaining {
            return Err(LinkerError::InvalidWireIr {
                offset: wf_count_off,
                reason: WireErrorKind::UnexpectedEof,
            });
        }
        let wf_count = wf_count as usize;
        let mut wire_fields = Vec::with_capacity(wf_count.min(1024));
        for _ in 0..wf_count {
            let f_off = cur.pos;
            let field = match cur.read_u8()? {
                0 => FieldSort::Real,
                1 => FieldSort::Int,
                2 => FieldSort::Mask,
                other => {
                    return Err(LinkerError::InvalidWireIr {
                        offset: f_off,
                        reason: WireErrorKind::UnknownTag(other),
                    });
                }
            };
            wire_fields.push(field);
        }

        let op_count_off = cur.pos;
        let op_count = cur.read_u64()?;
        let remaining_ops = ((cur.bytes.len() - cur.pos) / 17) as u64;
        if op_count > remaining_ops {
            return Err(LinkerError::InvalidWireIr {
                offset: op_count_off,
                reason: WireErrorKind::UnexpectedEof,
            });
        }
        let op_count = op_count as usize;
        let mut ops = Vec::with_capacity(op_count.min(1024));
        let mut cut_op_totals = OpMap::<u128>::splat(0);
        for _ in 0..op_count {
            let op_off = cur.pos;
            let op_byte = cur.read_u8()?;
            let op = OpKind::unmarshal(OpCode::from_bytes([op_byte])).ok_or(
                LinkerError::InvalidWireIr {
                    offset: op_off,
                    reason: WireErrorKind::UnknownOpCode(op_byte),
                },
            )?;
            let count_off = cur.pos;
            let count = cur.read_u128()?;
            if count == 0 {
                return Err(LinkerError::InvalidWireIr {
                    offset: count_off,
                    reason: WireErrorKind::InvalidFactorization,
                });
            }
            cut_op_totals[op] =
                cut_op_totals[op]
                    .checked_add(count)
                    .ok_or(LinkerError::InvalidWireIr {
                        offset: count_off,
                        reason: WireErrorKind::Overflow,
                    })?;
            ops.push(CutOpCount { op, count });
        }
        if let Some(ref cm_matrix) = validated_op_matrix {
            let row = cm_matrix.row(bound_set);
            for (op, &total) in cut_op_totals.iter() {
                if total > row[op] {
                    return Err(LinkerError::InvalidWireIr {
                        offset: op_count_off,
                        reason: WireErrorKind::InvalidFactorization,
                    });
                }
            }
        }
        cuts.push(FactorCut {
            bound_set,
            wire_fields,
            ops,
        });
    }
    let factorization = Factorization { cuts };

    let has_name_off = cur.pos;
    let entry_name = match cur.read_u8()? {
        0 => None,
        1 => {
            let name_len = cur.read_u32()? as usize;
            let name_off = cur.pos;
            let raw = cur.read_slice(name_len)?;
            let name = decode_utf8_no_nul(raw, name_off)?;
            Some(name)
        }
        other => {
            return Err(LinkerError::InvalidWireIr {
                offset: has_name_off,
                reason: WireErrorKind::UnknownTag(other),
            });
        }
    };

    let param_count = cur.read_u32()? as usize;
    let mut parameters = Vec::with_capacity(param_count.min(1024));
    for _ in 0..param_count {
        let name_len = cur.read_u32()? as usize;
        let name_off = cur.pos;
        let raw = cur.read_slice(name_len)?;
        let name = decode_utf8_no_nul(raw, name_off)?;
        let sort_off = cur.pos;
        let sort_byte = cur.read_u8()?;
        let sort = UniformSort::from_u8(sort_byte).ok_or(LinkerError::InvalidWireIr {
            offset: sort_off,
            reason: WireErrorKind::InvalidUniformSort(sort_byte),
        })?;
        let slot_off = cur.pos;
        let raw_slot = cur.read_u32()?;
        let slot = if raw_slot == PARAM_SLOT_DROPPED {
            None
        } else {
            if (raw_slot as usize) >= uniforms.len() {
                return Err(LinkerError::InvalidWireIr {
                    offset: slot_off,
                    reason: WireErrorKind::InvalidUniformSlot(u64::from(raw_slot)),
                });
            }
            Some(raw_slot)
        };
        parameters.push(ParamBinding { name, sort, slot });
    }

    let has_body_off = cur.pos;
    let body = match cur.read_u8()? {
        0 => None,
        1 => {
            let wire_len = cur.read_u32()? as usize;
            let wire_bytes = cur.read_slice(wire_len)?;
            Some(WireIr::from_bytes(wire_bytes)?)
        }
        other => {
            return Err(LinkerError::InvalidWireIr {
                offset: has_body_off,
                reason: WireErrorKind::UnknownTag(other),
            });
        }
    };

    if !cur.is_eof() {
        return Err(LinkerError::InvalidWireIr {
            offset: cur.pos,
            reason: WireErrorKind::TrailingBytes,
        });
    }

    let contract = Contract {
        portable_key,
        signature: KernelSignature {
            domain,
            range,
            uniforms,
            buffers,
        },
        dependencies,
        cost_matrix,
        factorization,
        assumptions,
    };
    let export = ExportBinding {
        entry_name,
        parameters,
    };

    Ok(UnitMetadata {
        contract,
        export,
        body,
    })
}

/// Emit a relocatable native object file (`.o`) for `target`,
/// containing all `units` and exporting [`MANIFEST_SYMBOL`]
/// (`pixelflow_manifest_v1alpha5`) as a [`CManifest`].
///
/// # Errors
///
/// Returns:
/// - [`LinkerError::InvalidNativeImpl`] if any code entry is empty.
/// - [`LinkerError::ObjectEmit`] if an entry's ISA does not match `target.arch`
///   or object serialization fails.
pub fn emit_object(target: ObjectTarget, units: &[ObjectUnit]) -> Result<Vec<u8>, LinkerError> {
    let format = target.format;
    let arch = target.arch;
    let mut obj = Object::new(
        format.to_binary_format(),
        arch.to_architecture(),
        Endianness::Little,
    );

    let text_sec = obj.section_id(StandardSection::Text);
    let relro_sec = obj.section_id(StandardSection::ReadOnlyDataWithRel);
    let meta_sec = match format {
        ObjectFormat::Elf => {
            // Mark stack as non-executable for GNU ld / glibc `dlopen`.
            obj.add_section(Vec::new(), b".note.GNU-stack".to_vec(), SectionKind::Other);
            obj.add_section(
                Vec::new(),
                b".pixelflow".to_vec(),
                SectionKind::ReadOnlyData,
            )
        }
        ObjectFormat::MachO => {
            // Stamp an explicit macOS LC_BUILD_VERSION load command so modern Apple `ld`
            // links the `.o` cleanly without platform-assumption warnings under
            // `-Wl,-fatal_warnings`.
            let mut build = MachOBuildVersion::default();
            build.platform = object::macho::PLATFORM_MACOS;
            build.minos = 11 << 16; // macOS 11.0.0
            build.sdk = 11 << 16;
            obj.set_macho_build_version(build);
            obj.add_section(
                b"__DATA".to_vec(),
                b"__pixelflow".to_vec(),
                SectionKind::ReadOnlyData,
            )
        }
    };

    let abs64 = RelocationFlags::Generic {
        kind: RelocationKind::Absolute,
        encoding: RelocationEncoding::Generic,
        size: 64,
    };

    let mut desc_syms = Vec::with_capacity(units.len());

    for (unit_idx, unit) in units.iter().enumerate() {
        let mut code_syms = Vec::with_capacity(unit.entries.len());
        for (entry_idx, entry) in unit.entries.iter().enumerate() {
            if entry.code.is_empty() {
                return Err(LinkerError::InvalidNativeImpl("code_len must be non-zero"));
            }
            if !arch.accepts_isa(entry.isa) {
                return Err(LinkerError::ObjectEmit(format!(
                    "ISA {:?} is incompatible with object architecture {:?}",
                    entry.isa, arch
                )));
            }
            let code_offset =
                obj.append_section_data(text_sec, &entry.code, KERNEL_CODE_ALIGN as u64);
            let coords = SymbolCoords {
                key: unit.contract.portable_key,
                unit: unit_idx,
                entry: entry_idx,
            };
            let sym_name = code_symbol_name(coords, entry);
            let sym_id = obj.add_symbol(Symbol {
                name: sym_name.into_bytes(),
                value: code_offset,
                size: entry.code.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            code_syms.push(sym_id);
        }

        // Emit `.pixelflow` metadata payload.
        let meta_payload = UnitMetadata {
            contract: unit.contract.clone(),
            export: unit.export.clone(),
            body: unit.body.clone(),
        };
        let meta_bytes = encode_metadata_with_version(unit.abi_version, &meta_payload);
        let meta_offset = obj.append_section_data(meta_sec, &meta_bytes, 8);
        let meta_sym = obj.add_symbol(Symbol {
            name: format!("pf_meta_{}_{unit_idx}", unit.contract.portable_key).into_bytes(),
            value: meta_offset,
            size: meta_bytes.len() as u64,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(meta_sec),
            flags: SymbolFlags::None,
        });

        // Emit `CEntryPoint` array in `.data.rel.ro` / `__DATA_CONST,__const`.
        let entries_sym = if unit.entries.is_empty() {
            None
        } else {
            let mut entries_bytes = Vec::with_capacity(unit.entries.len() * 32);
            for entry in &unit.entries {
                let (extent_kind, extent) = entry.extent.to_c();
                entries_bytes.push(entry.isa as u8);
                entries_bytes.push(entry.abi as u8);
                entries_bytes.push(extent_kind);
                entries_bytes.push(0); // _reserved
                entries_bytes.extend_from_slice(&extent[0].to_le_bytes());
                entries_bytes.extend_from_slice(&extent[1].to_le_bytes());
                entries_bytes.extend_from_slice(&[0u8; 4]); // 64-bit alignment padding
                entries_bytes.extend_from_slice(&0u64.to_le_bytes()); // entry: KernelFn (relocated)
                entries_bytes.extend_from_slice(&(entry.code.len() as u64).to_le_bytes());
            }
            let entries_offset = obj.append_section_data(relro_sec, &entries_bytes, 8);
            for (i, &code_sym) in code_syms.iter().enumerate() {
                obj.add_relocation(
                    relro_sec,
                    Relocation {
                        offset: entries_offset + (i as u64) * 32 + 16,
                        symbol: code_sym,
                        addend: 0,
                        flags: abs64,
                    },
                )
                .map_err(|e| LinkerError::ObjectEmit(format!("entry relocation failed: {e}")))?;
            }
            let sym = obj.add_symbol(Symbol {
                name: format!("pf_entries_{}_{unit_idx}", unit.contract.portable_key).into_bytes(),
                value: entries_offset,
                size: entries_bytes.len() as u64,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Section(relro_sec),
                flags: SymbolFlags::None,
            });
            Some(sym)
        };

        // Emit NUL-terminated UTF-8 entry name if present.
        let (name_sym, name_len) = match &unit.export.entry_name {
            Some(name) => {
                if name.as_bytes().contains(&0) {
                    return Err(LinkerError::ObjectEmit(String::from(
                        "entry_name contains interior NUL byte",
                    )));
                }
                let mut nul_name = Vec::with_capacity(name.len() + 1);
                nul_name.extend_from_slice(name.as_bytes());
                nul_name.push(0);
                let name_offset = obj.append_section_data(meta_sec, &nul_name, 1);
                let sym = obj.add_symbol(Symbol {
                    name: format!("pf_name_{}_{unit_idx}", unit.contract.portable_key).into_bytes(),
                    value: name_offset,
                    size: nul_name.len() as u64,
                    kind: SymbolKind::Data,
                    scope: SymbolScope::Compilation,
                    weak: false,
                    section: SymbolSection::Section(meta_sec),
                    flags: SymbolFlags::None,
                });
                (Some(sym), name.len())
            }
            None => (None, 0usize),
        };

        // Emit `CParamDesc` array (24 bytes each) in `.data.rel.ro` / `__DATA_CONST,__const`.
        let params_sym = if unit.export.parameters.is_empty() {
            None
        } else {
            let mut param_name_syms = Vec::with_capacity(unit.export.parameters.len());
            let mut params_bytes = Vec::with_capacity(unit.export.parameters.len() * 24);
            for (p_idx, param) in unit.export.parameters.iter().enumerate() {
                if param.name.as_bytes().contains(&0) {
                    return Err(LinkerError::ObjectEmit(String::from(
                        "parameter name contains interior NUL byte",
                    )));
                }
                if let Some(slot) = param.slot
                    && (slot as usize) >= unit.contract.signature.uniforms.len()
                {
                    return Err(LinkerError::ObjectEmit(format!(
                        "parameter `{}` slot {slot} out of bounds for {} runtime uniforms",
                        param.name,
                        unit.contract.signature.uniforms.len()
                    )));
                }
                let mut nul_name = Vec::with_capacity(param.name.len() + 1);
                nul_name.extend_from_slice(param.name.as_bytes());
                nul_name.push(0);
                let p_name_off = obj.append_section_data(meta_sec, &nul_name, 1);
                let p_name_sym = obj.add_symbol(Symbol {
                    name: format!("pf_pname_{}_{unit_idx}_{p_idx}", unit.contract.portable_key)
                        .into_bytes(),
                    value: p_name_off,
                    size: nul_name.len() as u64,
                    kind: SymbolKind::Data,
                    scope: SymbolScope::Compilation,
                    weak: false,
                    section: SymbolSection::Section(meta_sec),
                    flags: SymbolFlags::None,
                });
                param_name_syms.push(p_name_sym);

                params_bytes.extend_from_slice(&0u64.to_le_bytes()); // name_ptr (relocated)
                params_bytes.extend_from_slice(&(param.name.len() as u64).to_le_bytes());
                params_bytes.push(param.sort as u8);
                params_bytes.extend_from_slice(&[0u8; 3]); // _reserved
                params_bytes
                    .extend_from_slice(&param.slot.unwrap_or(PARAM_SLOT_DROPPED).to_le_bytes());
            }
            let params_offset = obj.append_section_data(relro_sec, &params_bytes, 8);
            for (i, &p_name_sym) in param_name_syms.iter().enumerate() {
                obj.add_relocation(
                    relro_sec,
                    Relocation {
                        offset: params_offset + (i as u64) * 24,
                        symbol: p_name_sym,
                        addend: 0,
                        flags: abs64,
                    },
                )
                .map_err(|e| {
                    LinkerError::ObjectEmit(format!("CParamDesc name_ptr relocation failed: {e}"))
                })?;
            }
            let sym = obj.add_symbol(Symbol {
                name: format!("pf_params_{}_{unit_idx}", unit.contract.portable_key).into_bytes(),
                value: params_offset,
                size: params_bytes.len() as u64,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Section(relro_sec),
                flags: SymbolFlags::None,
            });
            Some(sym)
        };

        // Emit `ExternalKernelDesc` (104 bytes).
        let mut flags = 0u32;
        if unit.body.is_some() {
            flags |= FLAG_HAS_IR_BODY;
        }
        if unit.contract.cost_matrix.is_some() {
            flags |= FLAG_HAS_COST_MATRIX;
        }
        if !unit.contract.factorization.is_empty() {
            flags |= FLAG_HAS_FACTORIZATION;
        }
        let tables = u32::try_from(unit.contract.signature.buffers.len())
            .map_err(|_| LinkerError::ObjectEmit(String::from("table count overflows u32")))?;
        let uniforms = u32::try_from(unit.contract.signature.uniforms.len())
            .map_err(|_| LinkerError::ObjectEmit(String::from("uniform count overflows u32")))?;

        let mut desc_bytes = Vec::with_capacity(104);
        desc_bytes.extend_from_slice(&ABI_MAGIC);
        desc_bytes.extend_from_slice(&unit.abi_version.to_u32().to_le_bytes());
        desc_bytes.extend_from_slice(&flags.to_le_bytes());
        desc_bytes.extend_from_slice(&tables.to_le_bytes());
        desc_bytes.extend_from_slice(&uniforms.to_le_bytes());
        desc_bytes.extend_from_slice(&0u32.to_le_bytes()); // _reserved
        desc_bytes.extend_from_slice(&unit.contract.portable_key.bits().to_le_bytes());
        desc_bytes.extend_from_slice(&unit.cache_digest.to_le_bytes());
        desc_bytes.extend_from_slice(&0u64.to_le_bytes()); // name_ptr (relocated if Some)
        desc_bytes.extend_from_slice(&(name_len as u64).to_le_bytes());
        desc_bytes.extend_from_slice(&0u64.to_le_bytes()); // params_ptr (relocated if non-empty)
        desc_bytes.extend_from_slice(&(unit.export.parameters.len() as u64).to_le_bytes());
        desc_bytes.extend_from_slice(&0u64.to_le_bytes()); // entries_ptr (relocated)
        desc_bytes.extend_from_slice(&(unit.entries.len() as u64).to_le_bytes());
        desc_bytes.extend_from_slice(&0u64.to_le_bytes()); // meta_ptr (relocated)
        desc_bytes.extend_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        debug_assert_eq!(desc_bytes.len(), 104);

        let desc_offset = obj.append_section_data(relro_sec, &desc_bytes, 8);
        if let Some(nsym) = name_sym {
            obj.add_relocation(
                relro_sec,
                Relocation {
                    offset: desc_offset + 40,
                    symbol: nsym,
                    addend: 0,
                    flags: abs64,
                },
            )
            .map_err(|e| LinkerError::ObjectEmit(format!("name_ptr relocation failed: {e}")))?;
        }
        if let Some(psym) = params_sym {
            obj.add_relocation(
                relro_sec,
                Relocation {
                    offset: desc_offset + 56,
                    symbol: psym,
                    addend: 0,
                    flags: abs64,
                },
            )
            .map_err(|e| LinkerError::ObjectEmit(format!("params_ptr relocation failed: {e}")))?;
        }
        if let Some(esym) = entries_sym {
            obj.add_relocation(
                relro_sec,
                Relocation {
                    offset: desc_offset + 72,
                    symbol: esym,
                    addend: 0,
                    flags: abs64,
                },
            )
            .map_err(|e| LinkerError::ObjectEmit(format!("entries_ptr relocation failed: {e}")))?;
        }
        obj.add_relocation(
            relro_sec,
            Relocation {
                offset: desc_offset + 88,
                symbol: meta_sym,
                addend: 0,
                flags: abs64,
            },
        )
        .map_err(|e| LinkerError::ObjectEmit(format!("meta_ptr relocation failed: {e}")))?;

        let desc_sym = obj.add_symbol(Symbol {
            name: format!("pf_desc_{}_{unit_idx}", unit.contract.portable_key).into_bytes(),
            value: desc_offset,
            size: 104,
            kind: SymbolKind::Data,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(relro_sec),
            flags: SymbolFlags::None,
        });
        desc_syms.push(desc_sym);
    }

    // Emit pointer table `[*const ExternalKernelDesc; units.len()]`.
    let desc_ptrs_sym = if desc_syms.is_empty() {
        None
    } else {
        let ptr_table = alloc::vec![0u8; desc_syms.len() * 8];
        let ptr_table_offset = obj.append_section_data(relro_sec, &ptr_table, 8);
        for (i, &desc_sym) in desc_syms.iter().enumerate() {
            obj.add_relocation(
                relro_sec,
                Relocation {
                    offset: ptr_table_offset + (i as u64) * 8,
                    symbol: desc_sym,
                    addend: 0,
                    flags: abs64,
                },
            )
            .map_err(|e| LinkerError::ObjectEmit(format!("manifest ptr relocation failed: {e}")))?;
        }
        let sym = obj.add_symbol(Symbol {
            name: b"pf_manifest_ptrs".to_vec(),
            value: ptr_table_offset,
            size: ptr_table.len() as u64,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(relro_sec),
            flags: SymbolFlags::None,
        });
        Some(sym)
    };

    // Emit exported `CManifest` (`pixelflow_manifest_v1alpha5`, 16 bytes).
    let mut manifest_bytes = Vec::with_capacity(16);
    manifest_bytes.extend_from_slice(&0u64.to_le_bytes()); // ptr (relocated)
    manifest_bytes.extend_from_slice(&(units.len() as u64).to_le_bytes());
    let manifest_offset = obj.append_section_data(relro_sec, &manifest_bytes, 8);
    if let Some(ptrs_sym) = desc_ptrs_sym {
        obj.add_relocation(
            relro_sec,
            Relocation {
                offset: manifest_offset,
                symbol: ptrs_sym,
                addend: 0,
                flags: abs64,
            },
        )
        .map_err(|e| LinkerError::ObjectEmit(format!("CManifest relocation failed: {e}")))?;
    }
    obj.add_symbol(Symbol {
        name: MANIFEST_SYMBOL.as_bytes().to_vec(),
        value: manifest_offset,
        size: 16,
        kind: SymbolKind::Data,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Section(relro_sec),
        flags: SymbolFlags::None,
    });

    obj.write()
        .map_err(|e| LinkerError::ObjectEmit(format!("object::write failed: {e}")))
}

/// Emit a relocatable `.o` file and write it to `path`.
///
/// # Errors
///
/// Propagates [`emit_object`] errors or returns [`LinkerError::Io`] if writing fails.
pub fn write_object(
    path: &Path,
    target: ObjectTarget,
    units: &[ObjectUnit],
) -> Result<(), LinkerError> {
    let bytes = emit_object(target, units)?;
    std::fs::write(path, bytes)
        .map_err(|e| LinkerError::Io(format!("failed to write {}: {e}", path.display())))
}

/// Link a relocatable `.o` file into a shared library (`.dylib` for Mach-O,
/// `.so` for ELF) for `target` using the system C compiler driver (`cc`).
///
/// Refuses cross-format linking, refuses cross-architecture ELF linking, passes
/// `-arch` on Mach-O, and treats linker warnings as fatal so an architecture
/// mismatch never silently produces an empty shared library.
///
/// # Errors
///
/// Returns [`LinkerError::Io`] if `target` cannot be linked on this host or if
/// invoking `cc` fails or exits non-zero.
pub fn link_shared_object(
    target: ObjectTarget,
    obj_path: &Path,
    out_path: &Path,
) -> Result<(), LinkerError> {
    let Some(host) = crate::codegen::host_policy::host_object_target() else {
        return Err(LinkerError::Io(String::from(
            "cannot link native shared objects on a non-native host; use `--emit obj` instead",
        )));
    };
    if target.format != host.format {
        return Err(LinkerError::Io(format!(
            "cannot link {:?} shared object on {:?} host; use `--emit obj` for cross-format emission",
            target.format, host.format
        )));
    }
    let mut cmd = Command::new("cc");
    let link_desc = match target.format {
        ObjectFormat::MachO => {
            let darwin_arch = match target.arch {
                ObjectArch::AArch64 => "arm64",
                ObjectArch::X86_64 => "x86_64",
            };
            cmd.arg("-dynamiclib")
                .arg("-arch")
                .arg(darwin_arch)
                .arg("-Wl,-fatal_warnings");
            format!("cc -dynamiclib -arch {darwin_arch}")
        }
        ObjectFormat::Elf => {
            if target.arch != host.arch {
                return Err(LinkerError::Io(format!(
                    "cannot link {:?} ELF shared object on {:?} host with system `cc`; use `--emit obj` for cross-target objects",
                    target.arch, host.arch
                )));
            }
            cmd.arg("-shared").arg("-Wl,--fatal-warnings");
            String::from("cc -shared")
        }
    };
    let output = cmd
        .arg("-o")
        .arg(out_path)
        .arg(obj_path)
        .output()
        .map_err(|e| LinkerError::Io(format!("failed to invoke `{link_desc}`: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(LinkerError::Io(format!(
            "`{link_desc}` failed with {}: {}",
            output.status,
            stderr.trim()
        )));
    }
    Ok(())
}

fn decode_utf8_no_nul(raw: &[u8], offset: usize) -> Result<String, LinkerError> {
    if raw.contains(&0) {
        return Err(LinkerError::InvalidWireIr {
            offset,
            reason: WireErrorKind::InvalidUtf8,
        });
    }
    let s = core::str::from_utf8(raw).map_err(|_| LinkerError::InvalidWireIr {
        offset,
        reason: WireErrorKind::InvalidUtf8,
    })?;
    Ok(String::from(s))
}

#[derive(Clone, Copy)]
struct SymbolCoords {
    key: PortableKey,
    unit: usize,
    entry: usize,
}

fn code_symbol_name(coords: SymbolCoords, entry: &ObjectCodeEntry) -> String {
    let isa = match entry.isa {
        IsaTag::Avx2 => "avx2",
        IsaTag::Avx512 => "avx512",
        IsaTag::Neon => "neon",
    };
    let abi = match entry.abi {
        AbiKind::Collapse => "collapse",
        AbiKind::BatchCall => "batch",
    };
    let (key, unit_idx, entry_idx) = (coords.key, coords.unit, coords.entry);
    match entry.extent {
        ExtentSpec::Fixed([w, h]) => {
            format!("pf_k_{key}_{isa}_{abi}_{w}x{h}_u{unit_idx}_e{entry_idx}")
        }
        ExtentSpec::Dynamic => format!("pf_k_{key}_{isa}_{abi}_dyn_u{unit_idx}_e{entry_idx}"),
    }
}

/// Zero-copy little-endian cursor for `.pixelflow` metadata decoding.
struct MetaCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MetaCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], LinkerError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(LinkerError::InvalidWireIr {
                offset: self.pos,
                reason: WireErrorKind::UnexpectedEof,
            })?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(LinkerError::InvalidWireIr {
                offset: self.pos,
                reason: WireErrorKind::UnexpectedEof,
            })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], LinkerError> {
        let slice = self.read_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8, LinkerError> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_u32(&mut self) -> Result<u32, LinkerError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, LinkerError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_u128(&mut self) -> Result<u128, LinkerError> {
        Ok(u128::from_le_bytes(self.read_array::<16>()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Kernel;

    #[test]
    fn metadata_round_trip_with_and_without_body() {
        use crate::ir::arena::{ExprArena, UniformDecl, UniformIdentity};

        let mut arena = ExprArena::new();
        let u = arena.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(2.5),
        });
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let ul = arena.push_uniform(u);
        let prod = arena.push_binary(OpKind::Mul, x, ul);
        let sy = arena.push_unary(OpKind::Sqrt, y);
        let root = arena.push_binary(OpKind::Add, prod, sy);
        let kernel = Kernel::from_parts(arena, root);
        let artifact = StaticArtifact::from_kernel(&kernel);
        let export = ExportBinding::anonymous()
            .with_entry_name("sample_entry")
            .with_parameters(alloc::vec![
                ParamBinding {
                    name: String::from("dropped_param"),
                    sort: UniformSort::Real,
                    slot: None,
                },
                ParamBinding {
                    name: String::from("scale"),
                    sort: UniformSort::Real,
                    slot: Some(0),
                },
            ]);

        let meta = UnitMetadata {
            contract: artifact.contract.clone(),
            export: export.clone(),
            body: Some(artifact.body.clone()),
        };
        let encoded = encode_metadata(&meta);
        let decoded = decode_metadata(&encoded).expect("metadata decodes");
        let projection = [Variance::COORDS, Variance::X, Variance::Y]
            .map(|v| v.bits().to_le_bytes())
            .concat();
        let mut invalid = encoded.clone();
        let start = invalid
            .windows(projection.len())
            .position(|w| w == projection)
            .expect("XY dependency and both legacy masks");
        invalid[start + 8] = 0;
        assert!(matches!(
            decode_metadata(&invalid),
            Err(LinkerError::InvalidWireIr {
                reason: WireErrorKind::InvalidDependencyProjection,
                ..
            })
        ));
        assert_eq!(decoded.contract, artifact.contract);
        assert_eq!(decoded.export, export);
        assert_eq!(decoded.export.entry_name.as_deref(), Some("sample_entry"));
        assert_eq!(decoded.export.param_slot("dropped_param"), Some(None));
        assert_eq!(decoded.export.param_slot("scale"), Some(Some(0)));
        assert_eq!(decoded.body, Some(artifact.body));

        let opaque_meta = UnitMetadata {
            contract: artifact.contract.clone(),
            export: export.clone(),
            body: None,
        };
        let opaque_encoded = encode_metadata(&opaque_meta);
        let opaque_decoded = decode_metadata(&opaque_encoded).expect("opaque metadata decodes");
        assert_eq!(opaque_decoded.contract, artifact.contract);
        assert_eq!(opaque_decoded.export, export);
        assert_eq!(opaque_decoded.body, None);
    }

    fn elf64_find_section(bytes: &[u8], target_name: &str) -> Option<(u32, u64)> {
        let e_shoff = u64::from_le_bytes(bytes[40..48].try_into().ok()?) as usize;
        let e_shentsize = u16::from_le_bytes(bytes[58..60].try_into().ok()?) as usize;
        let e_shnum = u16::from_le_bytes(bytes[60..62].try_into().ok()?) as usize;
        let e_shstrndx = u16::from_le_bytes(bytes[62..64].try_into().ok()?) as usize;

        let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
        let shstr_off =
            u64::from_le_bytes(bytes[shstr_hdr + 24..shstr_hdr + 32].try_into().ok()?) as usize;
        let shstr_size =
            u64::from_le_bytes(bytes[shstr_hdr + 32..shstr_hdr + 40].try_into().ok()?) as usize;
        let strtab = &bytes[shstr_off..shstr_off + shstr_size];

        for i in 0..e_shnum {
            let hdr = e_shoff + i * e_shentsize;
            let sh_name = u32::from_le_bytes(bytes[hdr..hdr + 4].try_into().ok()?) as usize;
            let sh_type = u32::from_le_bytes(bytes[hdr + 4..hdr + 8].try_into().ok()?);
            let sh_flags = u64::from_le_bytes(bytes[hdr + 8..hdr + 16].try_into().ok()?);
            let end = strtab[sh_name..].iter().position(|&b| b == 0)?;
            let name = core::str::from_utf8(&strtab[sh_name..sh_name + end]).ok()?;
            if name == target_name {
                return Some((sh_type, sh_flags));
            }
        }
        None
    }

    #[test]
    fn emit_object_produces_valid_elf_and_macho_headers() {
        let kernel = Kernel::x().add(&Kernel::y());
        let artifact = StaticArtifact::from_kernel(&kernel);

        for (arch, isa, code) in [
            (ObjectArch::X86_64, IsaTag::Avx2, alloc::vec![0xC3]),
            (
                ObjectArch::AArch64,
                IsaTag::Neon,
                0xD65F_03C0u32.to_le_bytes().to_vec(),
            ),
        ] {
            let elf_unit = ObjectUnit::from_static_artifact(
                artifact.clone(),
                0x1122_3344_5566_7788,
                alloc::vec![ObjectCodeEntry {
                    isa,
                    abi: AbiKind::Collapse,
                    extent: ExtentSpec::Fixed([8, 8]),
                    code,
                }],
            );
            let elf_bytes = emit_object(
                ObjectTarget {
                    format: ObjectFormat::Elf,
                    arch,
                },
                &[elf_unit],
            )
            .expect("ELF emits");
            assert_eq!(&elf_bytes[0..4], b"\x7fELF");
            // `.note.GNU-stack` must exist as SHT_PROGBITS (1) with sh_flags == 0 (non-exec).
            let (sh_type, sh_flags) = elf64_find_section(&elf_bytes, ".note.GNU-stack")
                .expect("ELF object must carry .note.GNU-stack section");
            assert_eq!(sh_type, 1, ".note.GNU-stack must be SHT_PROGBITS");
            assert_eq!(
                sh_flags, 0,
                ".note.GNU-stack must have sh_flags == 0 (non-executable stack)"
            );
        }

        let macho_unit = ObjectUnit::from_static_artifact(
            artifact,
            0x1122_3344_5566_7788,
            alloc::vec![ObjectCodeEntry {
                isa: IsaTag::Neon,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed([8, 8]),
                code: 0xD65F_03C0u32.to_le_bytes().to_vec(),
            }],
        );
        let macho_bytes = emit_object(
            ObjectTarget {
                format: ObjectFormat::MachO,
                arch: ObjectArch::AArch64,
            },
            &[macho_unit],
        )
        .expect("Mach-O aarch64 emits");
        assert_eq!(
            u32::from_le_bytes(macho_bytes[0..4].try_into().unwrap()),
            0xfeed_facf
        );
    }

    #[test]
    fn decode_metadata_rejects_cost_matrix_u128_overflow_with_overflow_error() {
        let mut contract = Contract::from_kernel(&Kernel::x().sin());
        contract.cost_matrix = Some(CostMatrix {
            entries: alloc::vec![
                CostMatrixEntry {
                    projection: Variance::X,
                    op: OpKind::Sin,
                    count: u128::MAX,
                },
                CostMatrixEntry {
                    projection: Variance::X,
                    op: OpKind::Sin,
                    count: 1,
                },
            ],
            call_overhead: 0,
        });
        let encoded = encode_metadata(&UnitMetadata {
            contract,
            export: ExportBinding::anonymous(),
            body: None,
        });
        let err = decode_metadata(&encoded).expect_err("u128 overflow must be rejected");
        assert!(matches!(
            err,
            LinkerError::InvalidWireIr {
                reason: WireErrorKind::Overflow,
                ..
            }
        ));
    }

    #[test]
    fn decode_metadata_rejects_v1alpha1_payload_with_version_mismatch() {
        let v1_alpha1 = AbiVersion {
            major: 1,
            stage: crate::codegen::linker::v1alpha1::AbiStage::Alpha(1),
        };
        let contract = Contract::from_kernel(&Kernel::x().sin());
        let encoded = encode_metadata_with_version(
            v1_alpha1,
            &UnitMetadata {
                contract,
                export: ExportBinding::anonymous(),
                body: None,
            },
        );
        assert_eq!(
            decode_metadata(&encoded),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: v1_alpha1.to_u32(),
            })
        );
    }

    #[test]
    fn decode_metadata_rejects_v1alpha4_payload_with_version_mismatch() {
        let v1_alpha4 = AbiVersion {
            major: 1,
            stage: crate::codegen::linker::v1alpha1::AbiStage::Alpha(4),
        };
        let contract = Contract::from_kernel(&Kernel::x().sin().add(&Kernel::y().cos()));
        let encoded = encode_metadata_with_version(
            v1_alpha4,
            &UnitMetadata {
                contract,
                export: ExportBinding::anonymous(),
                body: None,
            },
        );
        assert_eq!(
            decode_metadata(&encoded),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: v1_alpha4.to_u32(),
            })
        );
    }

    #[test]
    fn child_without_a_constant_wire_preserves_operation_projections() {
        let child = Kernel::x().add(&Kernel::input(1.).exp());
        let mut local = Contract::from_kernel(&child);
        // A separately linked definition may keep constant work private.
        local.factorization.cuts.clear();
        let parent = child.by_ref().add(&Kernel::y());
        let contract = Contract::from_term_with_contracts(parent.term(), |_| Some(local.clone()));
        let cut = contract.factorization.cut(Variance::X).expect("x result crosses into xy");
        assert!(cut.ops.iter().any(|entry| entry.op == OpKind::Add));
        assert!(!cut.ops.iter().any(|entry| entry.op == OpKind::Exp));
        let encoded = encode_metadata(&UnitMetadata {
            contract: contract.clone(),
            export: ExportBinding::anonymous(),
            body: None,
        });
        assert_eq!(decode_metadata(&encoded).unwrap().contract, contract);
    }

    #[test]
    fn encode_decode_metadata_round_trips_factorization() {
        let kernel = Kernel::x().sin().add(&Kernel::y().cos());
        let contract = Contract::from_kernel(&kernel);
        assert_eq!(contract.factorization.cuts.len(), 2);
        let encoded = encode_metadata(&UnitMetadata {
            contract: contract.clone(),
            export: ExportBinding::anonymous(),
            body: None,
        });
        let decoded = decode_metadata(&encoded).expect("valid factorization metadata decodes");
        assert_eq!(decoded.contract, contract);
        assert_eq!(decoded.contract.factorization, contract.factorization);
    }

    #[test]
    fn decode_metadata_rejects_malformed_factorization_payloads() {
        let base_kernel = Kernel::x().sin().add(&Kernel::y().cos());
        let base_contract = Contract::from_kernel(&base_kernel);

        // Helper: encode a modified contract and assert decode fails with expected reason.
        let assert_invalid = |contract: Contract, expected: WireErrorKind, label: &str| {
            let encoded = encode_metadata(&UnitMetadata {
                contract,
                export: ExportBinding::anonymous(),
                body: None,
            });
            let err = decode_metadata(&encoded).expect_err(&format!(
                "{label}: malformed factorization must fail decode"
            ));
            assert!(
                matches!(err, LinkerError::InvalidWireIr { reason, .. } if reason == expected),
                "{label}: expected {expected:?}, got {err:?}"
            );
        };

        // 1. Duplicate bound_set (X twice).
        let mut dup = base_contract.clone();
        dup.factorization.cuts = alloc::vec![
            FactorCut {
                bound_set: Variance::X,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![],
            },
            FactorCut {
                bound_set: Variance::X,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![],
            },
        ];
        assert_invalid(
            dup,
            WireErrorKind::InvalidFactorization,
            "duplicate bound_set",
        );

        // 2. Unsorted bound_set (Y before X).
        let mut unsorted = base_contract.clone();
        unsorted.factorization.cuts = alloc::vec![
            FactorCut {
                bound_set: Variance::Y,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![],
            },
            FactorCut {
                bound_set: Variance::X,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![],
            },
        ];
        assert_invalid(
            unsorted,
            WireErrorKind::InvalidFactorization,
            "unsorted bound_set",
        );

        // 3. Non-strict bound_set (COORDS).
        let mut coords = base_contract.clone();
        coords.factorization.cuts = alloc::vec![FactorCut {
            bound_set: Variance::COORDS,
            wire_fields: alloc::vec![FieldSort::Real],
            ops: alloc::vec![],
        }];
        assert_invalid(
            coords,
            WireErrorKind::InvalidFactorization,
            "COORDS bound_set",
        );

        // 4. Cut bound_set equal to dependencies (X in an X-only kernel).
        let mut non_strict_x = Contract::from_kernel(&Kernel::x().sin());
        non_strict_x.factorization.cuts = alloc::vec![FactorCut {
            bound_set: Variance::X,
            wire_fields: alloc::vec![FieldSort::Real],
            ops: alloc::vec![],
        }];
        assert_invalid(
            non_strict_x,
            WireErrorKind::InvalidFactorization,
            "non-strict X in X-only kernel",
        );

        // 5. Empty wire_fields.
        let mut empty_wf = base_contract.clone();
        empty_wf.factorization.cuts = alloc::vec![FactorCut {
            bound_set: Variance::X,
            wire_fields: alloc::vec![],
            ops: alloc::vec![],
        }];
        assert_invalid(
            empty_wf,
            WireErrorKind::InvalidFactorization,
            "empty wire_fields",
        );

        // 6. Zero CutOpCount::count.
        let mut zero_op = base_contract.clone();
        zero_op.factorization.cuts = alloc::vec![FactorCut {
            bound_set: Variance::X,
            wire_fields: alloc::vec![FieldSort::Real],
            ops: alloc::vec![CutOpCount {
                op: OpKind::Sin,
                count: 0,
            }],
        }];
        assert_invalid(
            zero_op,
            WireErrorKind::InvalidFactorization,
            "zero op count",
        );

        // 7. u128 overflow in CutOpCount::count.
        let mut overflow = base_contract.clone();
        overflow.cost_matrix = None;
        overflow.factorization.cuts = alloc::vec![FactorCut {
            bound_set: Variance::X,
            wire_fields: alloc::vec![FieldSort::Real],
            ops: alloc::vec![
                CutOpCount {
                    op: OpKind::Sin,
                    count: u128::MAX,
                },
                CutOpCount {
                    op: OpKind::Sin,
                    count: 1,
                },
            ],
        }];
        assert_invalid(
            overflow,
            WireErrorKind::Overflow,
            "u128 overflow in cut ops",
        );

        // 8. Law L5 violation: cut claims more Sin ops than CostMatrix row X.
        let mut l5_bad = base_contract.clone();
        l5_bad.factorization.cuts = alloc::vec![FactorCut {
            bound_set: Variance::X,
            wire_fields: alloc::vec![FieldSort::Real],
            ops: alloc::vec![CutOpCount {
                op: OpKind::Sin,
                count: 99,
            }],
        }];
        assert_invalid(
            l5_bad,
            WireErrorKind::InvalidFactorization,
            "L5 violation against CostMatrix",
        );

        // 9. cut_count > 3 (4 cuts).
        let mut too_many = base_contract.clone();
        too_many.cost_matrix = None;
        too_many.factorization.cuts = alloc::vec![
            FactorCut {
                bound_set: Variance::CONST,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![],
            },
            FactorCut {
                bound_set: Variance::X,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![],
            },
            FactorCut {
                bound_set: Variance::Y,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![],
            },
            FactorCut {
                bound_set: Variance::Y,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![],
            },
        ];
        assert_invalid(
            too_many,
            WireErrorKind::InvalidFactorization,
            "cut_count > 3",
        );

        // 10. Unknown FieldSort tag (patch valid wire byte from 0 -> 9).
        let mut no_cm = base_contract.clone();
        no_cm.cost_matrix = None;
        no_cm.factorization.cuts = alloc::vec![FactorCut {
            bound_set: Variance::X,
            wire_fields: alloc::vec![FieldSort::Real],
            ops: alloc::vec![CutOpCount {
                op: OpKind::Sin,
                count: 1,
            }],
        }];
        let valid_bytes = encode_metadata(&UnitMetadata {
            contract: no_cm,
            export: ExportBinding::anonymous(),
            body: None,
        });
        // Truncated payload right in the middle of factorization.
        let truncated = &valid_bytes[..valid_bytes.len() - 10];
        assert!(matches!(
            decode_metadata(truncated),
            Err(LinkerError::InvalidWireIr {
                reason: WireErrorKind::UnexpectedEof,
                ..
            })
        ));

        // Layout tail when export is anonymous & body is None:
        //   option_name(1) + param_count(4) + option_body(1) = 6 trailing bytes.
        // Before those 6 bytes is the single CutOpCount: op_code(1) + count(16) = 17 bytes.
        // Before that is op_count(8), before that is wire_fields[0](1).
        let tail = 6;
        let op_code_pos = valid_bytes.len() - tail - 17;
        let field_sort_pos = op_code_pos - 8 - 1;

        let mut bad_field = valid_bytes.clone();
        bad_field[field_sort_pos] = 9;
        assert!(matches!(
            decode_metadata(&bad_field),
            Err(LinkerError::InvalidWireIr {
                reason: WireErrorKind::UnknownTag(9),
                ..
            })
        ));

        let mut bad_op = valid_bytes;
        bad_op[op_code_pos] = 255;
        assert!(matches!(
            decode_metadata(&bad_op),
            Err(LinkerError::InvalidWireIr {
                reason: WireErrorKind::UnknownOpCode(255),
                ..
            })
        ));
    }

    #[test]
    fn metadata_persists_uniform_binding_stage_and_rejects_invalid_stage() {
        use crate::ir::arena::BindingStage;
        use crate::ir::{Kernel, Monoid, ScheduleParam, Uniform};

        let count = ScheduleParam::new(5);
        let gain = Uniform::new(1.5);
        let k = Kernel::over_schedule(Monoid::SUM, count, |i| {
            Kernel::x().add(i).mul(&gain.kernel())
        });
        let contract = Contract::from_kernel(&k);
        assert!(
            contract
                .signature
                .uniforms
                .iter()
                .any(|u| u.stage == BindingStage::Schedule)
        );
        let meta = UnitMetadata {
            contract: contract.clone(),
            export: ExportBinding::anonymous(),
            body: Some(crate::codegen::linker::wire::encode_term(k.term())),
        };
        let encoded = encode_metadata(&meta);
        let decoded = decode_metadata(&encoded).expect("decode metadata with schedule uniform");
        assert_eq!(decoded, meta);

        // Build a minimal single-uniform metadata payload to tamper with the stage byte directly.
        let mut single_contract = contract;
        single_contract.signature.uniforms = alloc::vec![UniformSchema::schedule(Some(5.0))];
        single_contract.signature.buffers.clear();
        single_contract.cost_matrix = None;
        single_contract.factorization = Factorization::empty();
        let single_meta = UnitMetadata {
            contract: single_contract,
            export: ExportBinding::anonymous(),
            body: None,
        };
        let single_bytes = encode_metadata(&single_meta);
        // Header: magic(4) + ver(4) + key(8) + domain(1) + range(1) + uni_count(4) + sort(1) + has_def(1) + def(4) + admits(9) = 37
        let stage_off = 4 + 4 + 8 + 1 + 1 + 4 + 1 + 1 + 4 + 9;
        assert_eq!(single_bytes[stage_off], BindingStage::Schedule.to_u8());
        for bad in [0u8, 3, 42] {
            let mut tampered = single_bytes.clone();
            tampered[stage_off] = bad;
            assert_eq!(
                decode_metadata(&tampered).unwrap_err(),
                LinkerError::InvalidWireIr {
                    offset: stage_off,
                    reason: WireErrorKind::InvalidUniformStage(bad),
                }
            );
        }
    }
}
