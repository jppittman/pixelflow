//! Multi-channel kernel bundle serialization for `include_svg!`.

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::{
    Contract, ExportBinding, InliningLinker, LinkRegistry, StaticLinkScope, StaticLinker,
    UnitMetadata, decode_metadata, decode_term, encode_metadata, encode_term,
};

/// Serialized multi-channel kernel bundle plus its carried table bytes in dense
/// buffer-slot order.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct EncodedBundle {
    /// `v1alpha4` unit metadata carrying the bundled `WireIr` body.
    pub metadata: Vec<u8>,
    /// Carried static table bytes in dense buffer-slot order.
    pub tables: Vec<Vec<u8>>,
}

/// Serialize `N` channel kernels into one `v1alpha4` metadata payload plus
/// carried static table bytes in dense buffer-slot order.
#[doc(hidden)]
#[must_use]
pub fn encode_kernel_bundle<const N: usize>(channels: &[crate::ir::Kernel; N]) -> EncodedBundle {
    use crate::ir::OpKind;
    use crate::ir::arena::{ExprArena, ExprId};

    let mut arena = ExprArena::new();
    let roots: [ExprId; N] = channels.each_ref().map(|c| arena.splice_term(c.term()));
    let tuple_root = arena.push_nary(OpKind::Tuple, &roots);
    let tuple_root = InliningLinker::new()
        .link(&mut arena, tuple_root, StaticLinkScope::All)
        .expect("kernel bundle contains only inlineable references");
    let (arena, tuple_root) = arena.compact(tuple_root);
    let term = arena.term(tuple_root);
    let canonical =
        term.canonical_with_ref_ids(|r| Contract::from_kernel(r.kernel()).portable_key.bits());
    let tables: Vec<Vec<u8>> = canonical
        .buffers
        .iter()
        .map(|decl| {
            let data = channels
                .iter()
                .find_map(|c| {
                    c.buffer_data()
                        .find(|(id, _)| *id == decl.id)
                        .map(|(_, data)| data)
                })
                .expect("every bundled buffer carries its table data");
            assert_eq!(
                data.len(),
                decl.width as usize * decl.height as usize,
                "bundled buffer data length matches declared extent"
            );
            let mut bytes = Vec::with_capacity(data.len() * core::mem::size_of::<f32>());
            for &v in data.iter() {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        })
        .collect();
    let contract = Contract::from_term(term);
    let wire = encode_term(term);
    let metadata = encode_metadata(&UnitMetadata {
        contract,
        export: ExportBinding::anonymous(),
        body: Some(wire),
    });
    EncodedBundle { metadata, tables }
}

/// Decode `N` channel kernels serialized by [`encode_kernel_bundle`].
#[doc(hidden)]
#[must_use]
pub fn decode_kernel_bundle<const N: usize>(
    metadata: &[u8],
    raw_tables: &[&[u8]],
) -> [crate::ir::Kernel; N] {
    use crate::ir::arena::{BufferIdentity, ExprId};
    use crate::ir::{ExprData, Kernel, OpKind};

    let UnitMetadata {
        contract,
        export: _,
        body: wire,
    } = decode_metadata(metadata).expect("valid v1alpha4 bundle metadata");
    let wire = wire.expect("bundle carries v1alpha4 WireIr");
    let (arena, tuple_root) = decode_term(&wire, |pk| LinkRegistry::global().resolve_ref(pk))
        .expect("bundle WireIr decodes");
    assert_eq!(
        arena.buffers().len(),
        raw_tables.len(),
        "bundle buffer count matches carried static tables"
    );
    assert_eq!(
        contract.signature.buffers.len(),
        raw_tables.len(),
        "bundle contract buffer count matches carried static tables"
    );

    let tables: Vec<(BufferIdentity, Arc<[f32]>)> = arena
        .buffers()
        .iter()
        .zip(raw_tables)
        .map(|(decl, &raw)| {
            let (chunks, remainder) = raw.as_chunks::<{ core::mem::size_of::<f32>() }>();
            assert!(
                remainder.is_empty(),
                "bundle table byte length is a multiple of 4"
            );
            let data: Arc<[f32]> = chunks
                .iter()
                .map(|&chunk| f32::from_bits(u32::from_le_bytes(chunk)))
                .collect();
            assert_eq!(
                data.len(),
                decl.width as usize * decl.height as usize,
                "bundle table element count matches declared buffer extent"
            );
            (decl.id, data)
        })
        .collect();

    let node = arena.at(tuple_root);
    assert!(
        matches!(node.get(), ExprData::Op(OpKind::Tuple)),
        "bundle root is a tuple"
    );
    let child_ids: [ExprId; N] = node
        .children()
        .map(|child| arena.id_of(child))
        .collect::<Vec<_>>()
        .try_into()
        .expect("bundle tuple arity matches N");

    child_ids.map(|child_id| {
        let canonical = arena.term(child_id).canonical();
        let (ch_arena, ch_root) = arena.relink(child_id, &canonical.buffers, &canonical.uniforms);
        let mut kernel = Kernel::from_parts(ch_arena, ch_root);
        for decl in &canonical.buffers {
            let data = tables
                .iter()
                .find_map(|(id, data)| (*id == decl.id).then(|| Arc::clone(data)))
                .expect("every decoded bundle buffer has static table data");
            kernel = kernel.with_buffer_data(decl.id, data);
        }
        kernel
    })
}
