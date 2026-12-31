//! Only a decoded lattice selection may bypass a second search during image load.
use super::*;
use crate::ir::{OpKind, arena::UniformIdentity, kind::OpCode};

/// Read one byte from a build-local layout.
///
/// # Panics
/// Truncated input.
pub fn byte(b: &mut &[u8]) -> u8 {
    *b.split_off_first().expect("short scene")
}
/// Read one little-endian count.
///
/// # Panics
/// Truncated input.
pub fn number(b: &mut &[u8]) -> u32 {
    u32::from_le_bytes(
        b.split_off(..4)
            .expect("short scene word")
            .try_into()
            .unwrap(),
    )
}
/// Read a checked operation.
///
/// # Panics
/// Unknown or truncated opcode.
pub fn op(b: &mut &[u8]) -> OpKind {
    OpKind::unmarshal(OpCode::from_bytes([byte(b)])).expect("unknown scene opcode")
}

/// An archived full lattice and its optional selected tile. The compiler
/// owns the witness. Consumers cannot supply an arbitrary arena for emission.
pub struct Shaders {
    extent: [u32; 2],
    rows: (ExprArena, ExprId),
    tile: Option<TileShader>,
}

impl Shaders {
    /// Link trusted build data against the same field and lattice.
    ///
    /// # Panics
    /// Malformed or incompatible layouts.
    pub fn read(input: &mut &[u8], field: &Kernel, extent: [u32; 2]) -> Self {
        let link = &field.link_signature().expanded;
        let read = |input: &mut &[u8], prefix: usize| {
            let mut a = ExprArena::new();
            for b in &link.buffers {
                a.declare_buffer(*b);
            }
            for _ in 0..prefix {
                a.declare_uniform(UniformDecl {
                    id: UniformIdentity::mint(),
                    default: None,
                });
            }
            for u in &link.uniforms {
                a.declare_uniform(*u);
            }
            crate::codegen::linker::wire::read_bound_term(input, a, |pk| {
                crate::codegen::linker::LinkRegistry::global().resolve_ref(pk)
            })
            .expect("invalid archived shader wire IR")
        };
        let rows = read(input, 0);
        let tile = match byte(input) {
            0 => None,
            1 => {
                let size = [number(input), number(input)];
                assert!(
                    !size.contains(&0) && extent[0].is_multiple_of(size[0]) && size[1] <= extent[1],
                    "invalid pixel tile"
                );
                let n = number(input);
                assert!(n <= 2, "invalid tile rank");
                let axes: Vec<_> = (0..n).map(|_| number(input) as usize).collect();
                assert!(axes.iter().all(|&axis| axis < 2), "invalid tile axis");
                let (arena, root) = read(input, axes.len());
                Some(TileShader {
                    arena,
                    root,
                    axes,
                    extent: size,
                })
            }
            _ => panic!("invalid pixel schedule"),
        };
        Self { extent, rows, tile }
    }

    /// Full extent represented by this plan.
    #[must_use]
    pub fn extent(&self) -> [u32; 2] {
        self.extent
    }

    /// Load the selected tile, preserving the public row ABI.
    ///
    /// # Errors
    /// Propagates target emission failures.
    pub fn tile(&self) -> Result<Linked<Option<Arc<PixelTile>>>, CompileError> {
        Ok(Linked {
            kernel: self
                .tile
                .as_ref()
                .map(|tile| tile.emit().map(Arc::new))
                .transpose()?,
            buffers: self.rows.0.buffers().to_vec(),
            uniforms: self.rows.0.uniforms().to_vec(),
        })
    }
    /// Specialize this archived selection to a worker band.
    ///
    /// # Errors
    /// Propagates target emission failures.
    ///
    /// # Panics
    /// The band must fit the original lattice and use its full width.
    pub fn band(&self, shape: LatticeShape) -> Result<Linked, CompileError> {
        let [width, height] = shape.extent();
        assert!(
            width == self.extent[0] && height > 0 && height <= self.extent[1],
            "invalid archived band"
        );
        let (arena, root) = &self.rows;
        Ok(Linked {
            kernel: emit_rows(arena, *root, shape)?,
            buffers: arena.buffers().to_vec(),
            uniforms: arena.uniforms().to_vec(),
        })
    }
}
