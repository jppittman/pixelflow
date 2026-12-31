//! Build-time native text placement and target resolution for closed programs.
use super::Call;
use crate::codegen::{
    aot,
    emit::{CompiledKernel, StaticKernel},
    isa,
    linker::{
        Contract, ExportBinding, ExtentSpec, FLAG_HAS_COST_MATRIX, LinkRegistry, LinkerError,
        NativeImpl, StaticUnitDesc, UnitMetadata, compiled_kernel_from_impl, encode_metadata,
    },
};
use std::io::{self, Write};

/// One private call site in a generated image.
pub enum Entry {
    /// A fixed traversal with a portable contract.
    Row(StaticUnitDesc),
    /// A tile's private axis prefix belongs to its enclosing program.
    Tile {
        /// Executable text for this tile.
        code: StaticKernel,
        /// Dimensions of one invocation.
        extent: [u32; 2],
        /// Number of bound tables, excluding the axis prefix.
        tables: usize,
    },
}

/// Resolved calls in layout order. A scene's implementations never populate
/// the global compile cache, where a different pricing policy might find them.
pub struct Image(Vec<(NativeImpl, usize)>);

impl Image {
    /// Validate all rows as a single batch and resolve private tiles locally.
    ///
    /// # Safety
    /// Entries and target must come from the same trusted exporter as the layout.
    ///
    /// # Errors
    /// Rejects incompatible targets, malformed contracts and invalid implementations.
    pub unsafe fn link(slot: usize, entries: &[Entry]) -> Result<Self, LinkerError> {
        if slot != aot::host_slot() {
            return Err(LinkerError::InvalidNativeImpl("incompatible CPU tier"));
        }
        let rows: Vec<_> = entries
            .iter()
            .filter_map(|entry| match entry {
                Entry::Row(row) => Some(*row),
                Entry::Tile { .. } => None,
            })
            .collect();
        for row in &rows {
            if !matches!(row.tiers.as_slice(), [(tier, _)] if *tier == crate::codegen::linker::IsaTag::from(isa::target().isa()))
                || row.flags & crate::codegen::linker::FLAG_HAS_IR_BODY != 0
                || row.extent.contains(&0)
            {
                return Err(LinkerError::InvalidNativeImpl(
                    "expected one opaque host row",
                ));
            }
        }
        // SAFETY: the exporter paired each opaque contract with its static text.
        let units = unsafe { LinkRegistry::new().register_static_units(&rows)? };
        let mut units = units.into_iter();
        let mut calls = Vec::with_capacity(entries.len());
        for entry in entries {
            let resolved = match entry {
                Entry::Row(row) => {
                    // The registry merges equal contracts. Keep the precise realization
                    // chosen by this schedule even when another has the same shape.
                    let unit = units.next().expect("one unit per row");
                    let address = row.tiers.as_slice()[0].1.as_bytes().as_ptr();
                    let native = unit
                        .impls
                        .into_iter()
                        .find(|n| {
                            n.entry as *const u8 == address
                                && n.extent == ExtentSpec::Fixed(row.extent)
                        })
                        .ok_or(LinkerError::InvalidNativeImpl("missing selected row"))?;
                    (native, row.tables as usize)
                }
                Entry::Tile {
                    code,
                    extent,
                    tables,
                } => {
                    if extent.contains(&0) {
                        return Err(LinkerError::InvalidNativeImpl("empty tile"));
                    }
                    (
                        code.to_native_impl(
                            crate::codegen::linker::IsaTag::from(isa::target().isa()),
                            ExtentSpec::Fixed(*extent),
                        )?,
                        *tables,
                    )
                }
            };
            calls.push(resolved);
        }
        Ok(Self(calls))
    }

    /// Bind a call without consulting the compiler or its caches.
    ///
    /// # Panics
    /// The private layout must refer to the same ordered calls and table counts.
    #[must_use]
    pub fn resolve(&self, index: usize, tables: usize) -> CompiledKernel {
        let (native, expected) = self.0[index];
        assert_eq!(tables, expected, "resident table ABI mismatch");
        // SAFETY: link validated this process-lifetime entry on this host.
        unsafe { compiled_kernel_from_impl(native, tables) }.expect("validated native entry")
    }
}

impl super::Object {
    /// Write the static descriptors and their backing storage for a closed program.
    ///
    /// # Errors
    /// Propagates output failures and rejects a different table ABI.
    pub(super) fn place(self, mut source: impl Write, mut text: impl Write) -> io::Result<()> {
        let Self {
            calls,
            text: kernels,
        } = self;
        let mut offset = crate::codegen::emit::place(kernels, &mut source, &mut text)?;
        writeln!(
            source,
            r#"
use pixelflow::linker::{{resident::{{Entry, Image}}, StaticUnitDesc}};
fn link_image() -> Result<Image, pixelflow::linker::LinkerError> {{
    // SAFETY: the exporter generated SLOT and ENTRIES together with the layout.
    unsafe {{ Image::link(SLOT, ENTRIES) }}
}}
static ENTRIES: &[Entry] = &["#
        )?;
        for Call {
            text: index,
            extent,
            tables,
            row,
        } in calls
        {
            let Some(kernel) = row else {
                writeln!(
                    source,
                    "Entry::Tile {{ code: CODE[{index}], extent: {extent:?}, tables: {tables} }},"
                )?;
                continue;
            };
            let contract = Contract::from_kernel(&kernel.linked());
            if contract.signature.buffers.len() != tables {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "row table ABI mismatch",
                ));
            }
            let uniforms = contract.signature.uniforms.len();
            let flags = if contract.cost_matrix.is_some() {
                FLAG_HAS_COST_MATRIX
            } else {
                0
            };
            let key = contract.portable_key.bits();
            let digest = crate::codegen::jit_cache::key_digest(
                &kernel,
                crate::ir::LatticeShape::new(extent),
            );
            let metadata = encode_metadata(&UnitMetadata {
                contract,
                export: ExportBinding::anonymous(),
                body: None,
            });
            text.write_all(&metadata)?;
            writeln!(
                source,
                r#"Entry::Row(StaticUnitDesc {{
            extent: {extent:?}, portable_key: {key}, cache_digest: {digest}, flags: {flags},
            tables: {tables}, uniforms: {uniforms},
            metadata: {{
                static META: [u8; {len}] = *TEXT.split_at({offset}).1.first_chunk::<{len}>().unwrap();
                &META
            }},
            tiers: {{
                static TIERS: [(pixelflow::linker::IsaTag, StaticKernel); 1] = [(TIER, CODE[{index}])];
                pixelflow::__private::aot::LinkedTiers::__from_raw(&TIERS)
            }},
        }}),"#,
                len = metadata.len(),
            )?;
            offset += metadata.len();
        }
        writeln!(source, "];")
    }
}
