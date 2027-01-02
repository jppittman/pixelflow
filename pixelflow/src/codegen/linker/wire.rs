//! `v1alpha4` Static-Link wire IR encoder and validated round-trip decoder.
//!
//! Encodes any closed [`Term`] into a versioned [`WireIr`] envelope over the
//! canonical post-order node stream (`0..=17` tags, matching
//! [`crate::ir::key`]) and decodes it back into a fresh [`ExprArena`] with
//! full structural, opcode, arity, buffer-table-bound, `Var`-bound, and
//! fold-header validation.
//!
//! Re-encoding a decoded term produces the identical canonical node byte
//! stream.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use crate::ir::KernelRef;
use crate::ir::arena::{
    BindingStage, BufferDecl, BufferId, BufferIdentity, ExprArena, ExprId, UniformDecl, UniformId,
    UniformIdentity,
};
use crate::ir::expr::ExprData;
use crate::ir::fold::{Bound, BoundEnd, Fold, FoldHeader};
use crate::ir::kind::{OpCode, OpKind};
use crate::ir::lit::Lit;
use crate::ir::requirement::{Certificate, Encoding, Interval, Precision};
use crate::ir::term::Term;

use crate::codegen::linker::v1alpha1::{
    ABI_MAGIC, ABI_VERSION, AbiVersion, BufferSchema, Contract, LinkerError, PortableKey,
    UniformSchema, UniformSort, WireErrorKind, uniform_stage_from_u8,
};

/// Versioned Static-Link wire IR envelope around a canonical post-order node stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireIr {
    /// ABI version this wire envelope was encoded under.
    pub abi_version: AbiVersion,
    /// Portable buffer extents in dense slot order.
    pub buffers: Vec<BufferSchema>,
    /// Portable uniform schemas in dense slot order.
    pub uniforms: Vec<UniformSchema>,
    /// Canonical post-order node stream (`0..=17` tags; `Ref`/`Apply` carry callee [`PortableKey`]s).
    pub canonical_nodes: Vec<u8>,
}

impl WireIr {
    /// Serialize this wire envelope into a self-contained little-endian byte vector.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let cap = 4
            + 4
            + 4
            + self.buffers.len() * 8
            + 4
            + self.uniforms.len() * 5
            + 4
            + self.canonical_nodes.len();
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&ABI_MAGIC);
        out.extend_from_slice(&self.abi_version.to_u32().to_le_bytes());
        out.extend_from_slice(&(self.buffers.len() as u32).to_le_bytes());
        for b in &self.buffers {
            out.extend_from_slice(&b.width.to_le_bytes());
            out.extend_from_slice(&b.height.to_le_bytes());
        }
        out.extend_from_slice(&(self.uniforms.len() as u32).to_le_bytes());
        for u in &self.uniforms {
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
        out.extend_from_slice(&(self.canonical_nodes.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.canonical_nodes);
        out
    }

    /// Parse and version-check a serialized [`WireIr`] envelope from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`LinkerError::InvalidMagic`] if the 4-byte magic prefix does not match [`ABI_MAGIC`].
    /// - [`LinkerError::VersionMismatch`] if the encoded version does not match [`ABI_VERSION`].
    /// - [`LinkerError::InvalidWireIr`] if the stream is truncated, malformed, exceeds
    ///   `u16::MAX` buffer slots, or has trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LinkerError> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_array::<4>()?;
        if magic != ABI_MAGIC {
            return Err(LinkerError::InvalidMagic { found: magic });
        }
        let version_raw = cur.read_u32()?;
        ABI_VERSION.check_u32(version_raw)?;

        let buf_count_offset = cur.pos;
        let buf_count = cur.read_u32()? as usize;
        if buf_count > usize::from(u16::MAX) {
            return Err(LinkerError::InvalidWireIr {
                offset: buf_count_offset,
                reason: WireErrorKind::TooManyBuffers(buf_count),
            });
        }
        let mut buffers = Vec::with_capacity(buf_count.min(1024));
        for _ in 0..buf_count {
            let width = cur.read_u32()?;
            let height = cur.read_u32()?;
            buffers.push(BufferSchema { width, height });
        }

        let uni_count = cur.read_u32()? as usize;
        let mut uniforms = Vec::with_capacity(uni_count.min(1024));
        for _ in 0..uni_count {
            let sort_offset = cur.pos;
            let sort_byte = cur.read_u8()?;
            let sort = UniformSort::from_u8(sort_byte).ok_or(LinkerError::InvalidWireIr {
                offset: sort_offset,
                reason: WireErrorKind::InvalidUniformSort(sort_byte),
            })?;
            let has_default_offset = cur.pos;
            let default = match cur.read_u8()? {
                0 => None,
                1 => Some(f32::from_bits(cur.read_u32()?)),
                other => {
                    return Err(LinkerError::InvalidWireIr {
                        offset: has_default_offset,
                        reason: WireErrorKind::InvalidUniformDefault(other),
                    });
                }
            };
            let admits_offset = cur.pos;
            let admits = read_admits(&mut cur, admits_offset)?;
            if let Some(v) = default
                && admits != crate::ir::arena::Admits::Finite
                && !admits.contains(v)
            {
                return Err(LinkerError::InvalidWireIr {
                    offset: has_default_offset,
                    reason: WireErrorKind::InvalidUniformAdmits,
                });
            }
            let stage_offset = cur.pos;
            let stage_byte = cur.read_u8()?;
            let stage = uniform_stage_from_u8(stage_byte).ok_or(LinkerError::InvalidWireIr {
                offset: stage_offset,
                reason: WireErrorKind::InvalidUniformStage(stage_byte),
            })?;
            uniforms.push(UniformSchema {
                sort,
                default,
                admits,
                stage,
            });
        }

        let nodes_len = cur.read_u32()? as usize;
        let canonical_nodes = cur.read_slice(nodes_len)?.to_vec();
        if !cur.is_eof() {
            return Err(LinkerError::InvalidWireIr {
                offset: cur.pos,
                reason: WireErrorKind::TrailingBytes,
            });
        }

        Ok(Self {
            abi_version: ABI_VERSION,
            buffers,
            uniforms,
            canonical_nodes,
        })
    }
}

/// Encode `term` into a `v1alpha4` [`WireIr`] envelope.
///
/// Uses the canonical post-order walk (`0..=16` tags) with `Ref` and `Apply`
/// referencing callees by their derived [`PortableKey`].
#[must_use]
pub fn encode_term(term: Term<'_>) -> WireIr {
    encode_term_with_ref_key(term, |r| super::PortableKey::of_ref(r))
}

/// Encode `term` into a `v1alpha4` [`WireIr`] envelope using `ref_key` to map
/// each referenced [`KernelRef`] to its [`PortableKey`].
#[must_use]
pub fn encode_term_with_ref_key(
    term: Term<'_>,
    mut ref_key: impl FnMut(&KernelRef) -> PortableKey,
) -> WireIr {
    let canonical = term.canonical_with_ref_ids(|r| ref_key(r).bits());
    WireIr {
        abi_version: ABI_VERSION,
        buffers: canonical
            .buffers
            .iter()
            .copied()
            .map(BufferSchema::from_decl)
            .collect(),
        uniforms: canonical
            .uniforms
            .iter()
            .copied()
            .map(UniformSchema::from_decl)
            .collect(),
        canonical_nodes: canonical.key,
    }
}

/// Pre-declared destination buffer and uniform slots for [`WireIr::decode_into`].
struct BoundSlots<'a> {
    buffers: &'a [BufferId],
    uniforms: &'a [UniformId],
}

impl WireIr {
    /// Decode this validated wire envelope directly into `arena`, binding
    /// each wire buffer/uniform slot to the corresponding slot in `slots`.
    fn decode_into<F>(
        &self,
        mut arena: ExprArena,
        slots: BoundSlots<'_>,
        mut resolve_ref: F,
    ) -> Result<(ExprArena, ExprId), LinkerError>
    where
        F: FnMut(PortableKey) -> Result<KernelRef, LinkerError>,
    {
        ABI_VERSION.check(self.abi_version)?;
        if self.buffers.len() > usize::from(u16::MAX) {
            return Err(LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::TooManyBuffers(self.buffers.len()),
            });
        }
        if self.canonical_nodes.is_empty() {
            return Err(LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::EmptyNodeStream,
            });
        }
        debug_assert_eq!(slots.buffers.len(), self.buffers.len());
        debug_assert_eq!(slots.uniforms.len(), self.uniforms.len());

        let mut nodes: Vec<ExprId> = Vec::new();
        let mut cur = Cursor::new(&self.canonical_nodes);

        while !cur.is_eof() {
            let node_offset = cur.pos;
            let current_id =
                u32::try_from(nodes.len()).map_err(|_| LinkerError::InvalidWireIr {
                    offset: node_offset,
                    reason: WireErrorKind::UnexpectedEof,
                })?;
            let tag = cur.read_u8()?;
            let expr_id = match tag {
                0 => {
                    let var = cur.read_u8()?;
                    if !is_valid_wire_var(var) {
                        return Err(LinkerError::InvalidWireIr {
                            offset: node_offset,
                            reason: WireErrorKind::InvalidVar(var),
                        });
                    }
                    arena.push_var(var)
                }
                1 => {
                    let bits = cur.read_u32()?;
                    arena.push_lit(Lit::Real(f32::from_bits(bits)))
                }
                2 => {
                    let param = cur.read_u8()?;
                    arena.push_param(param)
                }
                3 => {
                    let op = read_op(&mut cur, node_offset, 1)?;
                    let c0 = read_child(&mut cur, &nodes, current_id)?;
                    arena.push_unary(op, c0)
                }
                4 => {
                    let op = read_op(&mut cur, node_offset, 2)?;
                    let c0 = read_child(&mut cur, &nodes, current_id)?;
                    let c1 = read_child(&mut cur, &nodes, current_id)?;
                    arena.push_binary(op, c0, c1)
                }
                5 => {
                    let op = read_op(&mut cur, node_offset, 3)?;
                    let c0 = read_child(&mut cur, &nodes, current_id)?;
                    let c1 = read_child(&mut cur, &nodes, current_id)?;
                    let c2 = read_child(&mut cur, &nodes, current_id)?;
                    arena.push_ternary(op, c0, c1, c2)
                }
                6 => {
                    let op_byte = cur.read_u8()?;
                    let count = usize::from(cur.read_u16()?);
                    let op = validate_op(op_byte, node_offset, count)?;
                    let mut kids = Vec::with_capacity(count);
                    for _ in 0..count {
                        kids.push(read_child(&mut cur, &nodes, current_id)?);
                    }
                    arena.push_nary(op, &kids)
                }
                7 => {
                    let slot = cur.read_u16()?;
                    let width = cur.read_u32()?;
                    let height = cur.read_u32()?;
                    let schema =
                        self.buffers
                            .get(usize::from(slot))
                            .ok_or(LinkerError::InvalidWireIr {
                                offset: node_offset,
                                reason: WireErrorKind::InvalidBufferSlot(slot),
                            })?;
                    if schema.width != width || schema.height != height {
                        return Err(LinkerError::InvalidWireIr {
                            offset: node_offset,
                            reason: WireErrorKind::InvalidBufferSlot(slot),
                        });
                    }
                    arena.push_buffer(slots.buffers[usize::from(slot)])
                }
                8 | 17 => {
                    let expected_stage = if tag == 17 {
                        BindingStage::Schedule
                    } else {
                        BindingStage::Frame
                    };
                    let slot = cur.read_u64()?;
                    let admits = read_admits(&mut cur, node_offset)?;
                    let idx = usize::try_from(slot).map_err(|_| LinkerError::InvalidWireIr {
                        offset: node_offset,
                        reason: WireErrorKind::InvalidUniformSlot(slot),
                    })?;
                    let schema = self.uniforms.get(idx).ok_or(LinkerError::InvalidWireIr {
                        offset: node_offset,
                        reason: WireErrorKind::InvalidUniformSlot(slot),
                    })?;
                    if schema.stage != expected_stage {
                        return Err(LinkerError::InvalidWireIr {
                            offset: node_offset,
                            reason: WireErrorKind::InvalidUniformStage(schema.stage.to_u8()),
                        });
                    }
                    if schema.admits.canonical_bits() != admits.canonical_bits() {
                        return Err(LinkerError::InvalidWireIr {
                            offset: node_offset,
                            reason: WireErrorKind::InvalidUniformAdmits,
                        });
                    }
                    let uniform_id =
                        *slots.uniforms.get(idx).ok_or(LinkerError::InvalidWireIr {
                            offset: node_offset,
                            reason: WireErrorKind::InvalidUniformSlot(slot),
                        })?;
                    arena.push_uniform(uniform_id)
                }
                9 => {
                    let key = PortableKey::from_bits(cur.read_u64()?);
                    let referent = resolve_ref(key)?;
                    arena.push_ref(referent)
                }
                10 => {
                    let header_bits = cur.read_u128()?;
                    let header =
                        FoldHeader::from_bits(header_bits).ok_or(LinkerError::InvalidWireIr {
                            offset: node_offset,
                            reason: WireErrorKind::InvalidFoldHeader,
                        })?;
                    let init = read_child(&mut cur, &nodes, current_id)?;
                    let step = read_child(&mut cur, &nodes, current_id)?;
                    let value_count = header.arity() - 2;
                    let mut values = Vec::with_capacity(value_count);
                    for _ in 0..value_count {
                        values.push(read_child(&mut cur, &nodes, current_id)?);
                    }
                    let (lo, hi) = header.attach(values);
                    validate_reduce_bounds(&arena, header, [lo, hi]).map_err(|reason| {
                        LinkerError::InvalidWireIr {
                            offset: node_offset,
                            reason,
                        }
                    })?;
                    arena.push_fold(header.fold(), [lo, hi], [init, step])
                }
                11 | 12 => {
                    return Err(LinkerError::InvalidWireIr {
                        offset: node_offset,
                        reason: WireErrorKind::RetiredTag(tag),
                    });
                }
                13 => {
                    let b = cur.read_u8()?;
                    let mask = match b {
                        0 => false,
                        1 => true,
                        other => {
                            return Err(LinkerError::InvalidWireIr {
                                offset: node_offset,
                                reason: WireErrorKind::InvalidMaskLit(other),
                            });
                        }
                    };
                    arena.push_lit(Lit::Mask(mask))
                }
                14 => {
                    let key = PortableKey::from_bits(cur.read_u64()?);
                    let cx = read_child(&mut cur, &nodes, current_id)?;
                    let cy = read_child(&mut cur, &nodes, current_id)?;
                    let referent = resolve_ref(key)?;
                    arena.push_apply(referent, cx, cy)
                }
                15 => {
                    let val = i32::from_le_bytes(cur.read_array::<4>()?);
                    arena.push_lit(Lit::Int(val))
                }
                16 => {
                    let proof = read_precision(&mut cur, node_offset)?;
                    let child_count = 1 + proof.alternatives.len();
                    let mut kids = Vec::with_capacity(child_count);
                    for _ in 0..child_count {
                        kids.push(read_child(&mut cur, &nodes, current_id)?);
                    }
                    arena.push_precision(Arc::new(proof), &kids)
                }
                other => {
                    return Err(LinkerError::InvalidWireIr {
                        offset: node_offset,
                        reason: WireErrorKind::UnknownTag(other),
                    });
                }
            };
            nodes.push(expr_id);
        }

        let root = *nodes.last().ok_or(LinkerError::InvalidWireIr {
            offset: 0,
            reason: WireErrorKind::EmptyNodeStream,
        })?;
        Ok((arena, root))
    }
}

/// Decode and validate a [`WireIr`] envelope into a fresh [`ExprArena`] and root [`ExprId`].
///
/// Fresh process-local [`BufferIdentity`] and [`UniformIdentity`] values are
/// minted for each declared slot in `wire`. Any `Ref` or `Apply` node resolves
/// its callee's [`PortableKey`] through `resolve_ref`.
///
/// # Errors
///
/// Returns [`LinkerError::VersionMismatch`] if `wire.abi_version != ABI_VERSION`,
/// [`LinkerError::InvalidWireIr`] if `wire.buffers.len() > u16::MAX` or any node
/// tag, opcode, arity, `Var` index, slot index, child index, or `FoldHeader` is
/// invalid, or propagates any error returned by `resolve_ref`.
pub fn decode_term<F>(wire: &WireIr, resolve_ref: F) -> Result<(ExprArena, ExprId), LinkerError>
where
    F: FnMut(PortableKey) -> Result<KernelRef, LinkerError>,
{
    ABI_VERSION.check(wire.abi_version)?;
    if wire.buffers.len() > usize::from(u16::MAX) {
        return Err(LinkerError::InvalidWireIr {
            offset: 0,
            reason: WireErrorKind::TooManyBuffers(wire.buffers.len()),
        });
    }
    let mut arena = ExprArena::new();
    let buffer_ids: Vec<BufferId> = wire
        .buffers
        .iter()
        .map(|schema| {
            arena.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: schema.width,
                height: schema.height,
            })
        })
        .collect();
    let mut uniform_ids = Vec::with_capacity(wire.uniforms.len());
    for schema in &wire.uniforms {
        if !schema.admits.is_valid() {
            return Err(LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::InvalidUniformAdmits,
            });
        }
        if let Some(v) = schema.default
            && schema.admits != crate::ir::arena::Admits::Finite
            && !schema.admits.contains(v)
        {
            return Err(LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::InvalidUniformAdmits,
            });
        }
        if !matches!(schema.stage, BindingStage::Schedule | BindingStage::Frame) {
            return Err(LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::InvalidUniformStage(schema.stage.to_u8()),
            });
        }
        uniform_ids.push(arena.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting_at_stage(schema.admits, schema.stage),
            default: schema.default,
        }));
    }
    wire.decode_into(
        arena,
        BoundSlots {
            buffers: &buffer_ids,
            uniforms: &uniform_ids,
        },
        resolve_ref,
    )
}

/// Encode `(arena, root)` as a length-prefixed `v1alpha4` [`WireIr`] envelope
/// paired with the dense-slot -> declaration-slot remapping into `arena`'s
/// buffer and uniform tables.
///
/// Preserves the caller's exact buffer/uniform ABI layout even when
/// optimization reorders or eliminates uses of declared slots.
///
/// # Panics
///
/// Panics if the serialized [`WireIr`] length exceeds `u32::MAX` or if a
/// uniform declaration slot exceeds `u32::MAX`.
pub fn write_bound_term(out: &mut Vec<u8>, arena: &ExprArena, root: ExprId) {
    write_bound_with(out, arena, root, |r| super::PortableKey::of_ref(r).bits());
}

pub(super) fn write_bound_with(
    out: &mut Vec<u8>, arena: &ExprArena, root: ExprId,
    name: impl FnMut(&KernelRef) -> u64,
) {
    let canonical = arena.term(root).canonical_with_ref_ids(name);
    let wire = WireIr {
        abi_version: ABI_VERSION,
        buffers: canonical
            .buffers
            .iter()
            .copied()
            .map(BufferSchema::from_decl)
            .collect(),
        uniforms: canonical
            .uniforms
            .iter()
            .copied()
            .map(UniformSchema::from_decl)
            .collect(),
        canonical_nodes: canonical.key,
    };
    let wire_bytes = wire.to_bytes();
    let wire_len = u32::try_from(wire_bytes.len()).expect("wire IR exceeds u32 length");
    out.extend_from_slice(&wire_len.to_le_bytes());
    out.extend_from_slice(&wire_bytes);
    for decl in &canonical.buffers {
        let slot = arena
            .buffers()
            .iter()
            .position(|d| d.id == decl.id)
            .expect("canonical buffer missing from arena");
        let slot = u16::try_from(slot).expect("buffer slot fits u16");
        out.extend_from_slice(&slot.to_le_bytes());
    }
    for decl in &canonical.uniforms {
        let slot = arena
            .uniforms()
            .iter()
            .position(|d| d.id == decl.id)
            .expect("canonical uniform missing from arena");
        let slot = u32::try_from(slot).expect("uniform slot fits u32");
        out.extend_from_slice(&slot.to_le_bytes());
    }
}

/// Read a length-prefixed `v1alpha4` [`WireIr`] envelope and slot remapping
/// written by [`write_bound_term`], decoding its nodes directly into `arena`
/// against `arena`'s pre-declared buffer and uniform tables.
///
/// Advances `input` past the consumed record on success.
///
/// # Errors
///
/// Returns [`LinkerError`] if the envelope, ABI version, slot mapping, buffer
/// extents, or canonical node stream fail validation, or if `resolve_ref` fails.
pub fn read_bound_term<F>(
    input: &mut &[u8],
    arena: ExprArena,
    resolve_ref: F,
) -> Result<(ExprArena, ExprId), LinkerError>
where
    F: FnMut(PortableKey) -> Result<KernelRef, LinkerError>,
{
    let mut cur = Cursor::new(input);
    let wire_len = cur.read_u32()? as usize;
    let wire_bytes = cur.read_slice(wire_len)?;
    let wire = WireIr::from_bytes(wire_bytes)?;

    let mut buffer_ids = Vec::with_capacity(wire.buffers.len());
    for schema in &wire.buffers {
        let slot_offset = cur.pos;
        let slot = cur.read_u16()?;
        let decl = arena
            .buffers()
            .get(usize::from(slot))
            .ok_or(LinkerError::InvalidWireIr {
                offset: slot_offset,
                reason: WireErrorKind::InvalidBufferSlot(slot),
            })?;
        if decl.width != schema.width || decl.height != schema.height {
            return Err(LinkerError::InvalidWireIr {
                offset: slot_offset,
                reason: WireErrorKind::InvalidBufferSlot(slot),
            });
        }
        buffer_ids.push(BufferId(slot));
    }

    let mut uniform_ids = Vec::with_capacity(wire.uniforms.len());
    for schema in &wire.uniforms {
        let slot_offset = cur.pos;
        let slot = u64::from(cur.read_u32()?);
        let idx = usize::try_from(slot).map_err(|_| LinkerError::InvalidWireIr {
            offset: slot_offset,
            reason: WireErrorKind::InvalidUniformSlot(slot),
        })?;
        let decl = arena
            .uniforms()
            .get(idx)
            .ok_or(LinkerError::InvalidWireIr {
                offset: slot_offset,
                reason: WireErrorKind::InvalidUniformSlot(slot),
            })?;
        // Caller's possible values must be a subset of what the callee assumes.
        if !decl.id.admits().is_subset_of(schema.admits) {
            return Err(LinkerError::InvalidWireIr {
                offset: slot_offset,
                reason: WireErrorKind::IncompatibleUniformDomain(slot),
            });
        }
        if decl.id.stage() != schema.stage {
            return Err(LinkerError::InvalidWireIr {
                offset: slot_offset,
                reason: WireErrorKind::IncompatibleUniformStage(slot),
            });
        }
        uniform_ids.push(UniformId(slot));
    }

    let decoded = wire.decode_into(
        arena,
        BoundSlots {
            buffers: &buffer_ids,
            uniforms: &uniform_ids,
        },
        resolve_ref,
    )?;
    *input = &input[cur.pos..];
    Ok(decoded)
}

fn read_admits(
    cur: &mut Cursor<'_>,
    offset: usize,
) -> Result<crate::ir::arena::Admits, LinkerError> {
    let mut rest = &cur.bytes[cur.pos..];
    let start_len = rest.len();
    let admits = crate::ir::arena::Admits::decode_canonical(&mut rest).ok_or(
        LinkerError::InvalidWireIr {
            offset,
            reason: WireErrorKind::InvalidUniformAdmits,
        },
    )?;
    cur.pos += start_len - rest.len();
    Ok(admits)
}

/// Parse a serialized [`WireIr`] byte slice and decode its term in one step.
///
/// # Errors
///
/// Propagates errors from [`WireIr::from_bytes`] and [`decode_term`].
pub fn decode_bytes<F>(bytes: &[u8], resolve_ref: F) -> Result<(ExprArena, ExprId), LinkerError>
where
    F: FnMut(PortableKey) -> Result<KernelRef, LinkerError>,
{
    let wire = WireIr::from_bytes(bytes)?;
    decode_term(&wire, resolve_ref)
}

/// Allowed `Var` indices in canonical wire IR: `0` (X), `1` (Y), and `4..=63`
/// (fold binders). Retired axes `2..=3` and indices `>= 64` are rejected.
const fn is_valid_wire_var(var: u8) -> bool {
    var == 0 || var == 1 || (var >= 4 && var < 64)
}

/// Read an `OpCode` byte and validate that it names an `ExprData::Op` variant
/// accepting `count` children.
fn read_op(cur: &mut Cursor<'_>, node_offset: usize, count: usize) -> Result<OpKind, LinkerError> {
    let op_byte = cur.read_u8()?;
    validate_op(op_byte, node_offset, count)
}

fn validate_op(op_byte: u8, node_offset: usize, count: usize) -> Result<OpKind, LinkerError> {
    let op =
        OpKind::unmarshal(OpCode::from_bytes([op_byte])).ok_or(LinkerError::InvalidWireIr {
            offset: node_offset,
            reason: WireErrorKind::UnknownOpCode(op_byte),
        })?;
    let is_leaf_op = matches!(
        op,
        OpKind::Var
            | OpKind::Const
            | OpKind::Buffer
            | OpKind::Uniform
            | OpKind::Param
            | OpKind::Reduce
    );
    if is_leaf_op || !op.takes(count) {
        return Err(LinkerError::InvalidWireIr {
            offset: node_offset,
            reason: WireErrorKind::InvalidOpArity { op, count },
        });
    }
    Ok(op)
}

/// Read one `u32` canonical child ID and validate `child < current_id`.
fn read_child(
    cur: &mut Cursor<'_>,
    nodes: &[ExprId],
    current_id: u32,
) -> Result<ExprId, LinkerError> {
    let offset = cur.pos;
    let child = cur.read_u32()?;
    if child >= current_id {
        return Err(LinkerError::InvalidWireIr {
            offset,
            reason: WireErrorKind::ChildOutOfBounds {
                child,
                current: current_id,
            },
        });
    }
    Ok(nodes[child as usize])
}

/// Read and validate a `Precision` proof record from `cur` without panicking.
fn read_precision(cur: &mut Cursor<'_>, node_offset: usize) -> Result<Precision, LinkerError> {
    let invalid = || LinkerError::InvalidWireIr {
        offset: node_offset,
        reason: WireErrorKind::InvalidPrecision,
    };
    use crate::ir::requirement::HAS_OUTPUT;
    let header = cur.read_u64()?;
    let has_output = header & HAS_OUTPUT != 0;
    let count = usize::try_from(header & !HAS_OUTPUT).map_err(|_| invalid())?;
    let scheduled = usize::try_from(cur.read_u64()?).map_err(|_| invalid())?;
    if scheduled > count || count > cur.remaining() / 9 {
        return Err(invalid());
    }
    let mut inputs = Vec::with_capacity(count);
    for _ in 0..count + usize::from(has_output) {
        let tag = cur.read_u8()?;
        let lo = cur.read_u32()?;
        let hi = cur.read_u32()?;
        let interval = match tag {
            0 => {
                if lo > hi || u64::from(hi) > Fold::EXACT_BOUND {
                    return Err(invalid());
                }
                Interval::Count([lo, hi])
            }
            1 => {
                let lo_f = f32::from_bits(lo);
                let hi_f = f32::from_bits(hi);
                if !lo_f.is_finite() || !hi_f.is_finite() || lo_f > hi_f {
                    return Err(invalid());
                }
                Interval::Real([lo, hi])
            }
            _ => return Err(invalid()),
        };
        inputs.push(interval);
    }
    let output = if has_output {
        Some(inputs.pop().ok_or_else(invalid)?)
    } else {
        None
    };
    let n = cur.read_u64()?;
    let d = NonZeroU64::new(cur.read_u64()?).ok_or_else(invalid)?;
    let arms = usize::try_from(cur.read_u64()?).map_err(|_| invalid())?;
    if arms == 0 || arms > cur.remaining() / 17 {
        return Err(invalid());
    }
    let mut alternatives = Vec::with_capacity(arms);
    for _ in 0..arms {
        let encoding = match cur.read_u8()? {
            0 => Encoding::Binary32,
            1 => Encoding::Fixed {
                fractional_bits: cur.read_u32()?,
            },
            2 => {
                let bits = cur.read_u8()?;
                let width =
                    crate::ir::requirement::PackedWidth::from_bits(bits).ok_or_else(invalid)?;
                let signedness = match cur.read_u8()? {
                    0 => crate::ir::requirement::Signedness::Unsigned,
                    1 => crate::ir::requirement::Signedness::Signed,
                    _ => return Err(invalid()),
                };
                Encoding::Packed { width, signedness }
            }
            _ => return Err(invalid()),
        };
        let p = cur.read_u64()?;
        let q = cur.read_u64()?;
        if q == 0 || u128::from(p) * u128::from(d.get()) > u128::from(n) * u128::from(q) {
            return Err(invalid());
        }
        alternatives.push(Certificate {
            encoding,
            error: (p, q),
        });
    }
    Ok(Precision {
        output,
        inputs,
        scheduled,
        abs_error: (n, d),
        alternatives,
    })
}

/// Pre-validate `Reduce` value bounds against L3 before calling
/// `ExprArena::push_reduce` so corrupt wire input returns `Err` instead of panicking.
fn validate_reduce_bounds(
    arena: &ExprArena,
    header: FoldHeader,
    [lo, hi]: [Bound<ExprId>; 2],
) -> Result<(), WireErrorKind> {
    let literal_at = |id: ExprId| match *arena.at(id) {
        ExprData::Const(lit) => Some(lit),
        _ => None,
    };
    let (lo, hi) =
        Bound::discover(lo, hi, literal_at).map_err(|_| WireErrorKind::InvalidFoldHeader)?;
    let fold = header.fold();
    for (end, bound) in [(BoundEnd::Lo, lo), (BoundEnd::Hi, hi)] {
        let Bound::Value(term) = bound else {
            continue;
        };
        if fold.admits_bound(end, arena.at(term).variance()).is_err() {
            return Err(WireErrorKind::InvalidFoldHeader);
        }
    }
    Ok(())
}

/// Zero-copy little-endian cursor over a wire byte slice.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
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

    fn read_u16(&mut self) -> Result<u16, LinkerError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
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
    use crate::ir::arena::{BufferDecl, BufferIdentity, ExprArena, UniformDecl, UniformIdentity};
    use crate::ir::fold::{Binder, Bound, Monoid};
    use crate::ir::kind::OpKind;
    use crate::ir::lit::Lit;

    use crate::codegen::linker::LinkRegistry;
    use crate::codegen::linker::v1alpha1::AbiStage;

    fn no_refs(key: PortableKey) -> Result<KernelRef, LinkerError> {
        Err(LinkerError::UnresolvedRef { key })
    }

    fn assert_round_trip(arena: &ExprArena, root: ExprId) {
        let wire = encode_term(arena.term(root));
        let bytes = wire.to_bytes();
        let parsed = WireIr::from_bytes(&bytes).expect("envelope parses");
        assert_eq!(parsed, wire);

        let (decoded_arena, decoded_root) = decode_term(&parsed, no_refs).expect("wire decodes");
        let re_encoded = encode_term(decoded_arena.term(decoded_root));
        assert_eq!(
            re_encoded.canonical_nodes, wire.canonical_nodes,
            "re-encoding decoded term must produce byte-identical canonical stream"
        );
        assert_eq!(re_encoded.buffers, wire.buffers);
        assert_eq!(re_encoded.uniforms, wire.uniforms);
    }

    #[test]
    fn round_trip_all_core_expr_data_variants() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c_pos = a.push_lit(Lit::Real(3.25));
        let c_neg_zero = a.push_lit(Lit::Real(-0.0));
        let c_nan = a.push_lit(Lit::Real(f32::NAN));
        let m_true = a.push_lit(Lit::Mask(true));
        let m_false = a.push_lit(Lit::Mask(false));
        let p = a.push_param(5);
        let b0 = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 8,
            height: 4,
        });
        let buf_leaf = a.push_buffer(b0);
        let u0 = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(1.5),
        });
        let u1 = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let ul0 = a.push_uniform(u0);
        let ul1 = a.push_uniform(u1);
        let neg_x = a.push_unary(OpKind::Neg, x);
        let sum = a.push_binary(OpKind::Add, neg_x, y);
        let cmp = a.push_binary(OpKind::Lt, sum, c_pos);
        let gathered = a.push_ternary(OpKind::Gather, buf_leaf, x, y);
        let fma = a.push_ternary(OpKind::MulAdd, gathered, ul0, c_neg_zero);
        let branch = a.push_ternary(OpKind::If, cmp, fma, p);
        let binder0 = Binder::from_slot(0).expect("slot 0");
        let idx0 = a.push_var(binder0.var());
        let body_lit = a.push_binary(OpKind::Add, idx0, x);
        let red_lit = a.push_monoid_fold(
            (Monoid::SUM, binder0),
            [Bound::Lit(0), Bound::Lit(4)],
            body_lit,
        );
        let binder_max = Binder::from_slot(59).expect("max slot");
        assert_eq!(binder_max.var(), 63);
        let idx_max = a.push_var(binder_max.var());
        let body_val = a.push_binary(OpKind::Mul, idx_max, ul0);
        let red_val = a.push_monoid_fold(
            (Monoid::SUM, binder_max),
            [Bound::Lit(0), Bound::Value(ul1)],
            body_val,
        );
        let empty_tuple = a.push_nary(OpKind::Tuple, &[]);
        let root = a.push_nary(
            OpKind::Tuple,
            &[
                branch,
                red_lit,
                red_val,
                c_nan,
                m_true,
                m_false,
                empty_tuple,
            ],
        );

        assert_round_trip(&a, root);
    }

    #[test]
    fn round_trip_ref_and_apply_via_portable_key() {
        let registry = LinkRegistry::new();
        let callee = Kernel::x().mul(&Kernel::constant(2.0)).add(&Kernel::y());
        let unit = registry
            .register_kernel(&callee, Vec::new())
            .expect("register callee");
        let callee_ref = unit.kernel_ref;

        let mut a = ExprArena::new();
        let r = a.push_ref(callee_ref.clone());
        let x = a.push_var(0);
        let y = a.push_var(1);
        let app = a.push_apply(callee_ref, y, x);
        let root = a.push_binary(OpKind::Add, r, app);

        let wire = encode_term(a.term(root));
        let bytes = wire.to_bytes();
        let (decoded_arena, decoded_root) = decode_bytes(&bytes, |pk| registry.resolve_ref(pk))
            .expect("Ref and Apply round-trip via PortableKey");

        let re_encoded = encode_term(decoded_arena.term(decoded_root));
        assert_eq!(re_encoded.canonical_nodes, wire.canonical_nodes);
    }

    #[test]
    fn rejects_too_many_buffers_instead_of_panicking() {
        // Direct WireIr with > u16::MAX buffers fails in decode_term.
        let count = usize::from(u16::MAX) + 1;
        let wire = WireIr {
            abi_version: ABI_VERSION,
            buffers: alloc::vec![BufferSchema { width: 1, height: 1 }; count],
            uniforms: Vec::new(),
            canonical_nodes: alloc::vec![0, 0],
        };
        assert_eq!(
            decode_term(&wire, no_refs).err(),
            Some(LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::TooManyBuffers(count),
            })
        );

        // Serialized envelope claiming > u16::MAX buffers fails in from_bytes before allocating.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&ABI_MAGIC);
        bytes.extend_from_slice(&ABI_VERSION.to_u32().to_le_bytes());
        bytes.extend_from_slice(&(count as u32).to_le_bytes());
        assert_eq!(
            WireIr::from_bytes(&bytes),
            Err(LinkerError::InvalidWireIr {
                offset: 8,
                reason: WireErrorKind::TooManyBuffers(count),
            })
        );
    }

    #[test]
    fn rejects_invalid_magic_and_version_mismatch() {
        let mut a = ExprArena::new();
        let root = a.push_var(0);
        let valid = encode_term(a.term(root)).to_bytes();

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            WireIr::from_bytes(&bad_magic),
            Err(LinkerError::InvalidMagic { found: *b"XFLK" })
        );

        let mut v1_stable = valid.clone();
        let stable_tag = AbiVersion {
            major: 1,
            stage: AbiStage::Stable,
        }
        .to_u32();
        v1_stable[4..8].copy_from_slice(&stable_tag.to_le_bytes());
        assert_eq!(
            WireIr::from_bytes(&v1_stable),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: stable_tag,
            })
        );

        let mut v1_alpha1 = valid.clone();
        let alpha1_tag = AbiVersion {
            major: 1,
            stage: AbiStage::Alpha(1),
        }
        .to_u32();
        v1_alpha1[4..8].copy_from_slice(&alpha1_tag.to_le_bytes());
        assert_eq!(
            WireIr::from_bytes(&v1_alpha1),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: alpha1_tag,
            })
        );

        let mut previous = valid;
        let previous_tag = AbiVersion {
            major: 1,
            stage: AbiStage::Alpha(3),
        }
        .to_u32();
        previous[4..8].copy_from_slice(&previous_tag.to_le_bytes());
        assert_eq!(
            WireIr::from_bytes(&previous),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: previous_tag,
            })
        );
    }

    #[test]
    fn rejects_invalid_vars_retired_tags_and_corrupt_streams() {
        let decode_err = |nodes: Vec<u8>| -> LinkerError {
            let wire = WireIr {
                abi_version: ABI_VERSION,
                buffers: Vec::new(),
                uniforms: Vec::new(),
                canonical_nodes: nodes,
            };
            decode_term(&wire, no_refs)
                .err()
                .expect("corrupt wire stream must fail")
        };

        for bad_var in [2u8, 3, 64, 65, 255] {
            let err = decode_err(alloc::vec![0, bad_var]);
            assert_eq!(
                err,
                LinkerError::InvalidWireIr {
                    offset: 0,
                    reason: WireErrorKind::InvalidVar(bad_var),
                }
            );
        }

        for retired in [11u8, 12] {
            let err = decode_err(alloc::vec![retired]);
            assert_eq!(
                err,
                LinkerError::InvalidWireIr {
                    offset: 0,
                    reason: WireErrorKind::RetiredTag(retired),
                }
            );
        }

        assert_eq!(
            decode_err(alloc::vec![18]),
            LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::UnknownTag(18),
            }
        );

        assert_eq!(
            decode_err(alloc::vec![13, 2]),
            LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::InvalidMaskLit(2),
            }
        );

        assert_eq!(
            decode_err(alloc::vec![3, 255, 0, 0, 0, 0]),
            LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::UnknownOpCode(255),
            }
        );

        let [add_code] = OpKind::Add.marshal().to_bytes();
        assert_eq!(
            decode_err(alloc::vec![0, 0, 3, add_code, 0, 0, 0, 0]),
            LinkerError::InvalidWireIr {
                offset: 2,
                reason: WireErrorKind::InvalidOpArity {
                    op: OpKind::Add,
                    count: 1,
                },
            }
        );

        let [neg_code] = OpKind::Neg.marshal().to_bytes();
        assert_eq!(
            decode_err(alloc::vec![0, 0, 3, neg_code, 1, 0, 0, 0]),
            LinkerError::InvalidWireIr {
                offset: 4,
                reason: WireErrorKind::ChildOutOfBounds {
                    child: 1,
                    current: 1,
                },
            }
        );

        assert_eq!(
            decode_err(Vec::new()),
            LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::EmptyNodeStream,
            }
        );
    }

    #[test]
    fn round_trip_int_literal_and_precision_proof() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let word = a.push_lit(Lit::Int(-42));
        let as_f = a.push_unary(OpKind::Float, word);
        let src = a.push_binary(OpKind::Add, x, as_f);
        let alt0 = a.push_binary(OpKind::Add, as_f, x);
        let alt1 = a.push_binary(OpKind::Mul, x, as_f);
        let proof = Arc::new(Precision {
            output: Some(Interval::Real([(-42.0f32).to_bits(), 42.0f32.to_bits()])),
            inputs: alloc::vec![
                Interval::Real([0.0f32.to_bits(), 1.0f32.to_bits()]),
                Interval::Count([0, 16]),
            ],
            scheduled: 1,
            abs_error: (1, NonZeroU64::new(1024).unwrap()),
            alternatives: alloc::vec![
                Certificate {
                    encoding: Encoding::Binary32,
                    error: (1, 2048),
                },
                Certificate {
                    encoding: Encoding::Fixed {
                        fractional_bits: 14,
                    },
                    error: (1, 1024),
                },
            ],
        });
        let root = a.push_precision(proof, &[src, alt0, alt1]);
        assert_round_trip(&a, root);
    }

    #[test]
    fn round_trip_int_literal_boundaries_and_typed_distinctness() {
        let mut a = ExprArena::new();
        let int_nodes: Vec<ExprId> = [0, -1, 1, i32::MIN, i32::MAX, 0x3f80_0000]
            .into_iter()
            .map(|v| a.push_lit(Lit::Int(v)))
            .collect();
        let real_one = a.push_lit(Lit::Real(1.0));
        let mask_true = a.push_lit(Lit::Mask(true));
        let mask_false = a.push_lit(Lit::Mask(false));
        let mut kids = int_nodes;
        kids.extend([real_one, mask_true, mask_false]);
        let root = a.push_nary(OpKind::Tuple, &kids);
        assert_round_trip(&a, root);

        // Ensure Lit::Int(0x3f80_0000) and Lit::Real(1.0) keep distinct wire tags.
        let mut a_int = ExprArena::new();
        let r_int = a_int.push_lit(Lit::Int(0x3f80_0000));
        let mut a_real = ExprArena::new();
        let r_real = a_real.push_lit(Lit::Real(1.0));
        let w_int = encode_term(a_int.term(r_int));
        let w_real = encode_term(a_real.term(r_real));
        assert_eq!(w_int.canonical_nodes[0], 15);
        assert_eq!(w_real.canonical_nodes[0], 1);
        assert_ne!(w_int.canonical_nodes, w_real.canonical_nodes);
    }

    #[test]
    fn rejects_corrupt_precision_records_without_panicking() {
        let decode_err = |nodes: Vec<u8>| -> LinkerError {
            let wire = WireIr {
                abi_version: ABI_VERSION,
                buffers: Vec::new(),
                uniforms: Vec::new(),
                canonical_nodes: nodes,
            };
            decode_term(&wire, no_refs)
                .err()
                .expect("corrupt precision stream must fail")
        };

        // Helper: tag 16 with custom payload after a single Var(0) node (id 0).
        let with_prec = |payload: &[u8]| {
            let mut nodes = alloc::vec![0, 0, 16];
            nodes.extend_from_slice(payload);
            nodes
        };

        // 1. scheduled > inputs.len()
        let mut bad_sched = Vec::new();
        bad_sched.extend_from_slice(&0u64.to_le_bytes()); // count = 0
        bad_sched.extend_from_slice(&1u64.to_le_bytes()); // scheduled = 1 > 0
        assert_eq!(
            decode_err(with_prec(&bad_sched)),
            LinkerError::InvalidWireIr {
                offset: 2,
                reason: WireErrorKind::InvalidPrecision,
            }
        );

        // 2. Zero denominator in abs_error
        let mut zero_den = Vec::new();
        zero_den.extend_from_slice(&0u64.to_le_bytes()); // count
        zero_den.extend_from_slice(&0u64.to_le_bytes()); // scheduled
        zero_den.extend_from_slice(&1u64.to_le_bytes()); // abs_error.n
        zero_den.extend_from_slice(&0u64.to_le_bytes()); // abs_error.d == 0
        assert_eq!(
            decode_err(with_prec(&zero_den)),
            LinkerError::InvalidWireIr {
                offset: 2,
                reason: WireErrorKind::InvalidPrecision,
            }
        );

        // 3. Over-budget alternative certificate (p/q = 1/512 > n/d = 1/1024)
        let mut over_budget = Vec::new();
        over_budget.extend_from_slice(&0u64.to_le_bytes()); // count
        over_budget.extend_from_slice(&0u64.to_le_bytes()); // scheduled
        over_budget.extend_from_slice(&1u64.to_le_bytes()); // n = 1
        over_budget.extend_from_slice(&1024u64.to_le_bytes()); // d = 1024
        over_budget.extend_from_slice(&1u64.to_le_bytes()); // arms = 1
        over_budget.push(0); // Binary32
        over_budget.extend_from_slice(&1u64.to_le_bytes()); // p = 1
        over_budget.extend_from_slice(&512u64.to_le_bytes()); // q = 512
        over_budget.extend_from_slice(&0u32.to_le_bytes()); // child 0
        over_budget.extend_from_slice(&0u32.to_le_bytes()); // child 1
        assert_eq!(
            decode_err(with_prec(&over_budget)),
            LinkerError::InvalidWireIr {
                offset: 2,
                reason: WireErrorKind::InvalidPrecision,
            }
        );

        // 4. NaN in Real interval
        let mut nan_interval = Vec::new();
        nan_interval.extend_from_slice(&1u64.to_le_bytes()); // count = 1
        nan_interval.extend_from_slice(&0u64.to_le_bytes()); // scheduled = 0
        nan_interval.push(1); // Interval::Real
        nan_interval.extend_from_slice(&f32::NAN.to_bits().to_le_bytes());
        nan_interval.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
        assert_eq!(
            decode_err(with_prec(&nan_interval)),
            LinkerError::InvalidWireIr {
                offset: 2,
                reason: WireErrorKind::InvalidPrecision,
            }
        );
    }

    #[test]
    fn bound_term_preserves_reordered_and_unused_declaration_slots() {
        let mut src = ExprArena::new();
        let b_unused = src.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        });
        let b_used = src.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 8,
            height: 3,
        });
        let _ = b_unused;
        let u_unused = src.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let u_second = src.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(2.5),
        });
        let u_first = src.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(-1.0),
        });
        let _ = u_unused;

        let x = src.push_var(0);
        let y = src.push_var(1);
        let buf = src.push_buffer(b_used);
        let g = src.push_ternary(OpKind::Gather, buf, x, y);
        let uf = src.push_uniform(u_first);
        let us = src.push_uniform(u_second);
        let sum = src.push_binary(OpKind::Add, uf, g);
        let root = src.push_binary(OpKind::Mul, sum, us);

        let mut bytes = Vec::new();
        write_bound_term(&mut bytes, &src, root);
        bytes.extend_from_slice(b"TAIL");

        let mut dst = ExprArena::new();
        let dst_b0 = dst.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 4,
            height: 2,
        });
        let dst_b1 = dst.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 8,
            height: 3,
        });
        let dst_u0 = dst.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: None,
        });
        let dst_u1 = dst.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(2.5),
        });
        let dst_u2 = dst.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(-1.0),
        });
        let _ = (dst_b0, dst_u0);

        let mut cursor = bytes.as_slice();
        let (decoded, droot) = read_bound_term(&mut cursor, dst, no_refs).expect("bound decodes");
        assert_eq!(cursor, b"TAIL");
        assert_eq!(decoded.buffers().len(), 2);
        assert_eq!(decoded.uniforms().len(), 3);
        // Verify exact slot identities were preserved (u_first -> slot 2, u_second -> slot 1, b_used -> slot 1).
        let mul_kids: Vec<_> = decoded.at(droot).children().collect();
        assert!(matches!(mul_kids[1].get(), ExprData::Uniform(id) if *id == dst_u1));
        let add_kids: Vec<_> = mul_kids[0].children().collect();
        assert!(matches!(add_kids[0].get(), ExprData::Uniform(id) if *id == dst_u2));
        let gather_kids: Vec<_> = add_kids[1].children().collect();
        assert!(matches!(gather_kids[0].get(), ExprData::Buffer(id) if *id == dst_b1));
    }

    #[test]
    fn constrained_uniform_domains_roundtrip_and_preserve_admission() {
        use crate::ir::arena::{Admits, Parameter};

        static COUNT_0_5: Parameter = Parameter {
            of: "f",
            name: "a",
            admits: Admits::Count([0, 5]),
            stage: crate::ir::arena::BindingStage::Frame,
        };
        static WHOLE_5: Parameter = Parameter {
            of: "f",
            name: "w",
            admits: Admits::Whole(5),
            stage: crate::ir::arena::BindingStage::Frame,
        };
        static OPEN_HI: Parameter = Parameter {
            of: "f",
            name: "r",
            admits: Admits::Within([1.0, f32::INFINITY]),
            stage: crate::ir::arena::BindingStage::Frame,
        };

        for (id, default) in [
            (UniformIdentity::mint(), Some(1.5)),
            (UniformIdentity::of(&COUNT_0_5), Some(3.0)),
            (UniformIdentity::of(&WHOLE_5), Some(0.0)),
            (UniformIdentity::of(&OPEN_HI), Some(42.0)),
        ] {
            let mut a = ExprArena::new();
            let u = a.declare_uniform(UniformDecl { id, default });
            let v = a.push_uniform(u);
            let wire = encode_term(a.term(v));
            let bytes = wire.to_bytes();
            let (b, _) = decode_bytes(&bytes, no_refs).expect("wire roundtrip");
            assert_eq!(
                b.uniforms()[0].id.admits().canonical_bits(),
                a.uniforms()[0].id.admits().canonical_bits()
            );
            for probe in [-1.0f32, 0.0, 1.0, 2.5, 5.0, 6.0, 6.5, 100.0] {
                assert_eq!(
                    b.uniforms()[0].id.admit(probe).is_ok(),
                    a.uniforms()[0].id.admit(probe).is_ok(),
                    "admission mismatch for {:?} at {probe}",
                    id.admits()
                );
            }
        }

        // Count[0,5] isolates integrality (2.5) from upper bound (6, 6.5).
        let mut a = ExprArena::new();
        let u = a.declare_uniform(UniformDecl {
            id: UniformIdentity::of(&COUNT_0_5),
            default: None,
        });
        let v = a.push_uniform(u);
        let (b, _) = decode_term(&encode_term(a.term(v)), no_refs).unwrap();
        assert!(b.uniforms()[0].id.admit(0.0).is_ok());
        assert!(b.uniforms()[0].id.admit(5.0).is_ok());
        assert!(b.uniforms()[0].id.admit(2.5).is_err());
        assert!(b.uniforms()[0].id.admit(6.0).is_err());
        assert!(b.uniforms()[0].id.admit(6.5).is_err());

        // Malformed schema (inadmissible default 6.0 for Count[0,5]) is rejected.
        let mut bad = encode_term(a.term(v));
        bad.uniforms[0].default = Some(6.0);
        assert!(matches!(
            decode_term(&bad, no_refs),
            Err(LinkerError::InvalidWireIr {
                reason: WireErrorKind::InvalidUniformAdmits,
                ..
            })
        ));
    }

    #[test]
    fn read_bound_term_enforces_caller_subset_of_callee_domain() {
        use crate::ir::arena::Admits;

        let encode_with = |admits: Admits| {
            let mut src = ExprArena::new();
            let u = src.declare_uniform(UniformDecl {
                id: UniformIdentity::mint_admitting(admits),
                default: None,
            });
            let v = src.push_uniform(u);
            let mut bytes = Vec::new();
            write_bound_term(&mut bytes, &src, v);
            bytes
        };

        let callee_wide = encode_with(Admits::Count([0, 20]));
        let callee_narrow = encode_with(Admits::Count([0, 5]));

        // Narrow caller [0,5] linking to wide callee [0,20] succeeds.
        let mut narrow_caller = ExprArena::new();
        narrow_caller.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(Admits::Count([0, 5])),
            default: None,
        });
        let mut cur = callee_wide.as_slice();
        assert!(read_bound_term(&mut cur, narrow_caller, no_refs).is_ok());

        // Wide caller [0,20] linking to narrow callee [0,5] is rejected!
        let mut wide_caller = ExprArena::new();
        wide_caller.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(Admits::Count([0, 20])),
            default: None,
        });
        let mut cur = callee_narrow.as_slice();
        assert!(matches!(
            read_bound_term(&mut cur, wide_caller, no_refs),
            Err(LinkerError::InvalidWireIr {
                reason: WireErrorKind::IncompatibleUniformDomain(0),
                ..
            })
        ));
    }

    #[test]
    fn jit_cache_and_wire_distinguish_narrow_and_wide_domains_in_both_orders() {
        use crate::ir::arena::Admits;
        use crate::ir::{Kernel, bounds};

        let build_branch = |admits: Admits| -> Kernel {
            let mut a = ExprArena::new();
            let u = a.declare_uniform(UniformDecl {
                id: UniformIdentity::mint_admitting(admits),
                default: None,
            });
            let uv = a.push_uniform(u);
            let ten = a.push_const(10.0);
            let cond = a.push_binary(OpKind::Lt, uv, ten);
            let x = a.push_var(0);
            let y = a.push_var(1);
            let root = a.push_ternary(OpKind::If, cond, x, y);
            Kernel::from_parts(a, root)
        };

        let run_through_wire = |admits: Admits, u_val: f32| -> f32 {
            let k = build_branch(admits);
            let wire = encode_term(k.term());
            let (decoded_arena, decoded_root) =
                decode_bytes(&wire.to_bytes(), no_refs).expect("wire roundtrip");
            assert!(decoded_arena.uniforms()[0].id.admit(u_val).is_ok());
            let decoded_k = Kernel::from_parts(decoded_arena, decoded_root);
            let shape = bounds::fixed([32, 8]);
            let compiled = crate::codegen::jit_cache::compile(&decoded_k, shape).expect("compile");
            let mut out = vec![0.0f32; 32 * 8];
            let uniforms = [u_val];
            let ctx = crate::codegen::emit::CallContext {
                tables: core::ptr::null(),
                uniforms: uniforms.as_ptr(),
            };
            // SAFETY: decoded_k has 0 tables, 1 uniform, and out holds 32*8 floats with pitch 32.
            unsafe { compiled.kernel.call_tables(ctx, out.as_mut_ptr()) };
            out[7 * 32 + 2]
        };

        // Narrow [0,5] warm-up first, then wide [0,20] at u=15 -> must return Y=7 (not X=2)!
        assert_eq!(run_through_wire(Admits::Count([0, 5]), 3.0), 2.0);
        assert_eq!(run_through_wire(Admits::Count([0, 20]), 15.0), 7.0);
        // Reverse order + Within([0,5]) vs Count([0,5]) distinct key check.
        assert_eq!(run_through_wire(Admits::Within([0.0, 5.0]), 2.5), 2.0);
        assert_eq!(run_through_wire(Admits::Count([0, 20]), 15.0), 7.0);
        assert_eq!(run_through_wire(Admits::Count([0, 5]), 3.0), 2.0);

        // Two independent instances with identical domain share the same canonical key!
        let k1 = build_branch(Admits::Count([0, 5]));
        let k2 = build_branch(Admits::Count([0, 5]));
        let k_within = build_branch(Admits::Within([0.0, 5.0]));
        let k_wide = build_branch(Admits::Count([0, 20]));
        assert_eq!(k1.term().canonical().key, k2.term().canonical().key);
        assert_ne!(k1.term().canonical().key, k_within.term().canonical().key);
        assert_ne!(k1.term().canonical().key, k_wide.term().canonical().key);
    }

    #[test]
    fn schedule_param_round_trips_through_wire_and_bound_term() {
        use crate::ir::arena::Admits;
        use crate::ir::{Kernel, Monoid, ScheduleParam, Uniform};

        let count = ScheduleParam::new(4);
        let gain = Uniform::new(2.0);
        let k = Kernel::over_schedule(Monoid::SUM, count, |i| {
            Kernel::x().add(i).mul(&gain.kernel())
        });

        let wire = encode_term(k.term());
        assert_eq!(wire.uniforms.len(), 2);
        assert!(
            wire.uniforms
                .iter()
                .any(|u| u.stage == BindingStage::Schedule),
            "ScheduleParam must persist BindingStage::Schedule in UniformSchema"
        );
        assert!(
            wire.uniforms.iter().any(|u| u.stage == BindingStage::Frame),
            "Uniform must persist BindingStage::Frame in UniformSchema"
        );

        let bytes = wire.to_bytes();
        let parsed = WireIr::from_bytes(&bytes).expect("parse wire with schedule param");
        assert_eq!(parsed, wire);

        let (decoded_arena, decoded_root) =
            decode_term(&parsed, no_refs).expect("decode schedule param wire");
        let reencoded = encode_term(decoded_arena.term(decoded_root));
        assert_eq!(reencoded, wire);

        // Bound-term round-trip preserves Schedule stage and rejects Frame substitution.
        let mut bound_bytes = Vec::new();
        let mut src = ExprArena::new();
        let s_slot = src.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_schedule(),
            default: Some(3.0),
        });
        let s_node = src.push_uniform(s_slot);
        write_bound_term(&mut bound_bytes, &src, s_node);

        let mut matching_caller = ExprArena::new();
        matching_caller.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_schedule(),
            default: Some(3.0),
        });
        let mut cur = bound_bytes.as_slice();
        let (bound_arena, bound_root) =
            read_bound_term(&mut cur, matching_caller, no_refs).expect("matching schedule caller");
        assert!(cur.is_empty());
        assert_eq!(bound_arena.uniforms()[0].id.stage(), BindingStage::Schedule);
        assert_eq!(
            encode_term(bound_arena.term(bound_root)),
            encode_term(src.term(s_node))
        );

        // A Frame-stage caller uniform with identical Admits must be rejected.
        let mut frame_caller = ExprArena::new();
        frame_caller.declare_uniform(UniformDecl {
            id: UniformIdentity::mint_admitting(Admits::Count([
                0,
                crate::ir::fold::Fold::EXACT_BOUND as u32,
            ])),
            default: Some(3.0),
        });
        let mut cur = bound_bytes.as_slice();
        assert!(matches!(
            read_bound_term(&mut cur, frame_caller, no_refs),
            Err(LinkerError::InvalidWireIr {
                reason: WireErrorKind::IncompatibleUniformStage(0),
                ..
            })
        ));

        // Mismatched node tag (tag 17 with Frame schema) is rejected loudly.
        let mut bad_tag = encode_term(src.term(s_node));
        bad_tag.uniforms[0].stage = BindingStage::Frame;
        assert!(matches!(
            decode_term(&bad_tag, no_refs),
            Err(LinkerError::InvalidWireIr {
                offset: 0,
                reason: WireErrorKind::InvalidUniformStage(2),
            })
        ));

        // Invalid stage byte (Static=0, Evaluation=3, 99) in wire header is rejected.
        let wire_one = encode_term(src.term(s_node));
        for bad_stage in [0u8, 3, 99] {
            let mut raw = wire_one.to_bytes();
            // Layout: magic(4) + ver(4) + buf_count(4) + uni_count(4) + sort(1) + has_def(1) + def(4) + admits(9) = 31 -> stage at index 31
            let stage_idx = 4 + 4 + 4 + 4 + 1 + 1 + 4 + 9;
            raw[stage_idx] = bad_stage;
            assert_eq!(
                WireIr::from_bytes(&raw).unwrap_err(),
                LinkerError::InvalidWireIr {
                    offset: stage_idx,
                    reason: WireErrorKind::InvalidUniformStage(bad_stage),
                }
            );
        }
    }
}
