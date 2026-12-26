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
//!   [`MANIFEST_SYMBOL`] (`pixelflow_manifest_v1alpha1`; prefixed with `_`
//!   automatically on Mach-O so `dlsym` resolves it directly).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::{offset_of, size_of};
use std::path::Path;
use std::process::Command;

use object::write::{Object, Relocation, StandardSection, Symbol, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationEncoding, RelocationFlags, RelocationKind,
    SectionKind, SymbolFlags, SymbolKind, SymbolScope,
};
use pixelflow_ir::kind::{OpCode, OpKind};

use crate::linker::static_link::StaticArtifact;
use crate::linker::v1alpha1::{
    ABI_MAGIC, ABI_VERSION, AbiKind, AbiVersion, AlgebraicAssumptions, BufferSchema, CEntryPoint,
    CManifest, Contract, CostMatrix, CostMatrixEntry, DependencySummary, DomainSort, ExtentSpec,
    ExternalKernelDesc, FLAG_HAS_COST_MATRIX, FLAG_HAS_IR_BODY, FieldSort, IsaTag,
    KERNEL_CODE_ALIGN, KernelSignature, LinkerError, MANIFEST_SYMBOL, PortableKey, RangeSort,
    UniformSchema, UniformSort, WireErrorKind, variance_from_raw_bits,
};
use crate::linker::wire::WireIr;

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

        assert!(size_of::<ExternalKernelDesc>() == 64);
        assert!(offset_of!(ExternalKernelDesc, abi_version) == 0);
        assert!(offset_of!(ExternalKernelDesc, flags) == 4);
        assert!(offset_of!(ExternalKernelDesc, portable_key) == 8);
        assert!(offset_of!(ExternalKernelDesc, cache_digest) == 16);
        assert!(offset_of!(ExternalKernelDesc, tables) == 24);
        assert!(offset_of!(ExternalKernelDesc, uniforms) == 28);
        assert!(offset_of!(ExternalKernelDesc, entries_ptr) == 32);
        assert!(offset_of!(ExternalKernelDesc, entries_len) == 40);
        assert!(offset_of!(ExternalKernelDesc, meta_ptr) == 48);
        assert!(offset_of!(ExternalKernelDesc, meta_len) == 56);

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
    /// Primary `Collapse` compile-cache digest (`jit_cache::key_digest`).
    pub cache_digest: u64,
    /// Optional Static-Link wire IR body (`None` produces an opaque unit).
    pub body: Option<WireIr>,
    /// Native code realizations for this unit.
    pub entries: Vec<ObjectCodeEntry>,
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
            cache_digest,
            body: None,
            entries,
        }
    }

    /// Override the stamped [`AbiVersion`] (primarily for version-mismatch testing).
    #[must_use]
    pub const fn with_abi_version(mut self, abi_version: AbiVersion) -> Self {
        self.abi_version = abi_version;
        self
    }
}

/// Serialize a `v1alpha1` [`Contract`] and optional [`WireIr`] into the
/// `.pixelflow` section payload format (prefixed with [`ABI_MAGIC`] and
/// [`ABI_VERSION`]).
#[must_use]
pub fn encode_metadata(contract: &Contract, body: Option<&WireIr>) -> Vec<u8> {
    encode_metadata_with_version(ABI_VERSION, contract, body)
}

/// Serialize a [`Contract`] and optional [`WireIr`] stamped with `abi_version`.
#[must_use]
pub fn encode_metadata_with_version(
    abi_version: AbiVersion,
    contract: &Contract,
    body: Option<&WireIr>,
) -> Vec<u8> {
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
    }
    out.extend_from_slice(&(contract.signature.buffers.len() as u32).to_le_bytes());
    for b in &contract.signature.buffers {
        out.extend_from_slice(&b.width.to_le_bytes());
        out.extend_from_slice(&b.height.to_le_bytes());
    }

    // DependencySummary
    out.extend_from_slice(&contract.dependencies.variance.bits().to_le_bytes());
    out.extend_from_slice(&contract.dependencies.cofactors[0].bits().to_le_bytes());
    out.extend_from_slice(&contract.dependencies.cofactors[1].bits().to_le_bytes());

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

/// Decode and validate a `.pixelflow` metadata payload into a [`Contract`] and
/// optional [`WireIr`].
///
/// # Errors
///
/// Returns:
/// - [`LinkerError::InvalidMagic`] if the 4-byte prefix is not [`ABI_MAGIC`].
/// - [`LinkerError::VersionMismatch`] if the encoded version does not match [`ABI_VERSION`].
/// - [`LinkerError::InvalidWireIr`] if any field is truncated, malformed, or has trailing bytes.
pub fn decode_metadata(bytes: &[u8]) -> Result<(Contract, Option<WireIr>), LinkerError> {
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
        uniforms.push(UniformSchema { sort, default });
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

    let variance = variance_from_raw_bits(cur.read_u64()?);
    let cofactor_x = variance_from_raw_bits(cur.read_u64()?);
    let cofactor_y = variance_from_raw_bits(cur.read_u64()?);
    let dependencies = DependencySummary {
        variance,
        cofactors: [cofactor_x, cofactor_y],
    };

    let assumptions = AlgebraicAssumptions::from_bits(cur.read_u32()?);

    let has_cm_off = cur.pos;
    let cost_matrix = match cur.read_u8()? {
        0 => None,
        1 => {
            let call_overhead = cur.read_u32()?;
            let entry_count = cur.read_u32()? as usize;
            let mut entries = Vec::with_capacity(entry_count.min(1024));
            for _ in 0..entry_count {
                let projection = variance_from_raw_bits(cur.read_u64()?);
                let op_off = cur.pos;
                let op_byte = cur.read_u8()?;
                let op = OpKind::unmarshal(OpCode::from_bytes([op_byte])).ok_or(
                    LinkerError::InvalidWireIr {
                        offset: op_off,
                        reason: WireErrorKind::UnknownOpCode(op_byte),
                    },
                )?;
                let count = cur.read_u32()?;
                entries.push(CostMatrixEntry {
                    projection,
                    op,
                    count,
                });
            }
            Some(CostMatrix {
                entries,
                call_overhead,
            })
        }
        other => {
            return Err(LinkerError::InvalidWireIr {
                offset: has_cm_off,
                reason: WireErrorKind::UnknownTag(other),
            });
        }
    };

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
        assumptions,
    };

    Ok((contract, body))
}

/// Emit a relocatable native object file (`.o`) for `target`,
/// containing all `units` and exporting [`MANIFEST_SYMBOL`]
/// (`pixelflow_manifest_v1alpha1`) as a [`CManifest`].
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
        ObjectFormat::Elf => obj.add_section(
            Vec::new(),
            b".pixelflow".to_vec(),
            SectionKind::ReadOnlyData,
        ),
        ObjectFormat::MachO => obj.add_section(
            b"__DATA".to_vec(),
            b"__pixelflow".to_vec(),
            SectionKind::ReadOnlyData,
        ),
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
        let meta_bytes =
            encode_metadata_with_version(unit.abi_version, &unit.contract, unit.body.as_ref());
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

        // Emit `ExternalKernelDesc` (64 bytes).
        let mut flags = 0u32;
        if unit.body.is_some() {
            flags |= FLAG_HAS_IR_BODY;
        }
        if unit.contract.cost_matrix.is_some() {
            flags |= FLAG_HAS_COST_MATRIX;
        }
        let tables = u32::try_from(unit.contract.signature.buffers.len())
            .map_err(|_| LinkerError::ObjectEmit(String::from("table count overflows u32")))?;
        let uniforms = u32::try_from(unit.contract.signature.uniforms.len())
            .map_err(|_| LinkerError::ObjectEmit(String::from("uniform count overflows u32")))?;

        let mut desc_bytes = Vec::with_capacity(64);
        desc_bytes.extend_from_slice(&unit.abi_version.to_u32().to_le_bytes());
        desc_bytes.extend_from_slice(&flags.to_le_bytes());
        desc_bytes.extend_from_slice(&unit.contract.portable_key.bits().to_le_bytes());
        desc_bytes.extend_from_slice(&unit.cache_digest.to_le_bytes());
        desc_bytes.extend_from_slice(&tables.to_le_bytes());
        desc_bytes.extend_from_slice(&uniforms.to_le_bytes());
        desc_bytes.extend_from_slice(&0u64.to_le_bytes()); // entries_ptr (relocated)
        desc_bytes.extend_from_slice(&(unit.entries.len() as u64).to_le_bytes());
        desc_bytes.extend_from_slice(&0u64.to_le_bytes()); // meta_ptr (relocated)
        desc_bytes.extend_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        debug_assert_eq!(desc_bytes.len(), 64);

        let desc_offset = obj.append_section_data(relro_sec, &desc_bytes, 8);
        if let Some(esym) = entries_sym {
            obj.add_relocation(
                relro_sec,
                Relocation {
                    offset: desc_offset + 32,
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
                offset: desc_offset + 48,
                symbol: meta_sym,
                addend: 0,
                flags: abs64,
            },
        )
        .map_err(|e| LinkerError::ObjectEmit(format!("meta_ptr relocation failed: {e}")))?;

        let desc_sym = obj.add_symbol(Symbol {
            name: format!("pf_desc_{}_{unit_idx}", unit.contract.portable_key).into_bytes(),
            value: desc_offset,
            size: 64,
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

    // Emit exported `CManifest` (`pixelflow_manifest_v1alpha1`, 16 bytes).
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
/// `.so` for ELF) using the system C compiler driver (`cc`).
///
/// # Errors
///
/// Returns [`LinkerError::Io`] if invoking `cc` fails or exits non-zero.
pub fn link_shared_object(
    format: ObjectFormat,
    obj_path: &Path,
    out_path: &Path,
) -> Result<(), LinkerError> {
    let link_flag = match format {
        ObjectFormat::MachO => "-dynamiclib",
        ObjectFormat::Elf => "-shared",
    };
    let output = Command::new("cc")
        .arg(link_flag)
        .arg("-o")
        .arg(out_path)
        .arg(obj_path)
        .output()
        .map_err(|e| LinkerError::Io(format!("failed to invoke cc {link_flag}: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(LinkerError::Io(format!(
            "cc {link_flag} failed with {}: {}",
            output.status,
            stderr.trim()
        )));
    }
    Ok(())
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Kernel;

    #[test]
    fn metadata_round_trip_with_and_without_body() {
        use pixelflow_ir::arena::{ExprArena, UniformDecl, UniformIdentity};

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

        let encoded = encode_metadata(&artifact.contract, Some(&artifact.body));
        let (decoded_contract, decoded_body) = decode_metadata(&encoded).expect("metadata decodes");
        assert_eq!(decoded_contract, artifact.contract);
        assert_eq!(decoded_body, Some(artifact.body));

        let opaque_encoded = encode_metadata(&artifact.contract, None);
        let (opaque_contract, opaque_body) =
            decode_metadata(&opaque_encoded).expect("opaque metadata decodes");
        assert_eq!(opaque_contract, artifact.contract);
        assert_eq!(opaque_body, None);
    }

    #[test]
    fn emit_object_produces_valid_elf_and_macho_headers() {
        let kernel = Kernel::x().add(&Kernel::y());
        let artifact = StaticArtifact::from_kernel(&kernel);

        let elf_unit = ObjectUnit::from_static_artifact(
            artifact.clone(),
            0x1122_3344_5566_7788,
            alloc::vec![ObjectCodeEntry {
                isa: IsaTag::Avx2,
                abi: AbiKind::Collapse,
                extent: ExtentSpec::Fixed([8, 8]),
                code: alloc::vec![0xC3],
            }],
        );
        let elf_bytes = emit_object(
            ObjectTarget {
                format: ObjectFormat::Elf,
                arch: ObjectArch::X86_64,
            },
            &[elf_unit],
        )
        .expect("ELF x86_64 emits");
        assert_eq!(&elf_bytes[0..4], b"\x7fELF");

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
}
