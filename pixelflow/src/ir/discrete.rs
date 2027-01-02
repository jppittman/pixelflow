//! Discrete inputs and their sampling expressions. Storage belongs to the lattice.
use super::{
    Kernel,
    arena::{BufferDecl, BufferIdentity},
};
use alloc::{sync::Arc, vec::Vec};

/// A discrete function parameter whose extent specializes the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscreteParam {
    id: BufferIdentity,
    extent: [u32; 2],
}

impl<T> Kernel<T> {
    /// Open discrete arguments of this entry in linked slot order.
    pub fn discrete_inputs(&self) -> Vec<DiscreteParam> {
        let field = self.expression();
        field
            .link_signature()
            .expanded
            .buffers
            .iter()
            .filter(|decl| field.buffer_data().all(|(id, _)| id != decl.id))
            .map(|decl| DiscreteParam::for_declaration(*decl))
            .collect()
    }
}

impl DiscreteParam {
    /// Retain the identity assigned to a new input by schedule extraction.
    pub(crate) fn for_declaration(decl: BufferDecl) -> Self {
        let extent = [decl.width, decl.height];
        assert!(!extent.contains(&0), "empty discrete parameter");
        Self {
            id: decl.id,
            extent,
        }
    }

    /// Declare a distinct parameter on a nonempty lattice.
    #[must_use]
    pub fn new(extent: [u32; 2]) -> Self {
        assert!(!extent.contains(&0), "empty discrete parameter");
        Self {
            id: BufferIdentity::mint(),
            extent,
        }
    }
    /// The declared sampling grid, independent of its current snapshot.
    #[must_use]
    pub fn extent(self) -> [u32; 2] {
        self.extent
    }

    /// The binding identity and extent, independent of storage or device.
    #[must_use]
    pub(crate) fn declaration(self) -> BufferDecl {
        let [width, height] = self.extent;
        BufferDecl {
            id: self.id,
            width,
            height,
        }
    }
    /// Whether a linked declaration describes this parameter.
    #[must_use]
    pub(crate) fn matches(self, decl: &BufferDecl) -> bool {
        *decl == self.declaration()
    }
    /// Close this argument over a fixed value before compilation.
    #[must_use]
    pub fn capture(self, kernel: Kernel, samples: Arc<[f32]>) -> Kernel {
        assert_eq!(
            samples.len() as u64,
            u64::from(self.extent[0]) * u64::from(self.extent[1]),
            "wrong discrete snapshot length"
        );
        kernel.with_buffer_data(self.id, samples)
    }
    /// Clamp to the domain and sample the containing cell.
    #[must_use]
    pub fn nearest(self) -> Kernel {
        discretemanifold_kernel(self.id, self.extent[0], self.extent[1])
    }
    /// Interpolate adjacent samples, clamping at the edges.
    #[must_use]
    pub fn bilinear(self) -> Kernel {
        bilinearsampler_kernel(self.id, self.extent[0], self.extent[1])
    }
    /// Supply a row-major snapshot. In-flight frames retain their own values.
    #[must_use]
    pub fn snapshot(self, samples: Arc<Vec<f32>>) -> DiscreteArgument {
        let [w, h] = self.extent;
        assert_eq!(
            samples.len() as u64,
            u64::from(w) * u64::from(h),
            "wrong discrete snapshot length"
        );
        DiscreteArgument {
            param: self,
            samples,
        }
    }
}

/// An immutable value of one [`DiscreteParam`].
#[derive(Clone)]
pub struct DiscreteArgument {
    pub(crate) param: DiscreteParam,
    pub(crate) samples: Arc<Vec<f32>>,
}

impl DiscreteArgument {
    /// Borrow this snapshot together with its full binding identity.
    #[cfg_attr(
        not(any(test, target_arch = "wasm32")),
        expect(dead_code, reason = "used by webgpu backend and unit tests")
    )] // cfg-encapsulation: wasm32 webgpu backend uses DiscreteArgument::binding
    #[must_use]
    pub(crate) fn binding(&self) -> (BufferDecl, &[f32]) {
        (self.param.declaration(), &self.samples)
    }

    pub(crate) fn ordered<'a>(
        decls: impl ExactSizeIterator<Item = BufferDecl>,
        inputs: &'a [Self],
    ) -> Result<Vec<&'a Self>, alloc::boxed::Box<dyn core::error::Error>> {
        if inputs.len() != decls.len() {
            return Err("expected one snapshot per open buffer".into());
        }
        decls
            .map(|decl| {
                inputs
                    .iter()
                    .find(|arg| arg.param.matches(&decl))
                    .ok_or_else(|| alloc::format!("missing input {:?}", decl.id).into())
            })
            .collect()
    }

    pub(crate) fn shares_storage(&self, other: &Self) -> bool {
        self.param == other.param && Arc::ptr_eq(&self.samples, &other.samples)
    }

    pub(crate) fn into_samples(self) -> ([u32; 2], Vec<f32>) {
        (
            self.param.extent,
            Arc::into_inner(self.samples).expect("root retained by another stage"),
        )
    }
}
/// The 4-tap bilinear blend over one declared buffer, as an arena fragment:
/// `Σ tap(x?, y?) · weight` with `x0 = floor(X)`, `fx = X − x0`, and the
/// mirrored pair in y. Gather clamps each tap to the buffer edge.
fn bilinear_arena(
    id: crate::ir::arena::BufferIdentity,
    width: u32,
    height: u32,
) -> (crate::ir::ExprArena, crate::ir::ExprId) {
    use crate::ir::arena::BufferDecl;
    use crate::ir::{ExprArena, OpKind};

    let mut a = ExprArena::new();
    let buf = a.declare_buffer(BufferDecl { id, width, height });
    let x = a.push_var(0);
    let y = a.push_var(1);
    let one = a.push_const(1.0);

    let x0 = a.push_unary(OpKind::Floor, x);
    let y0 = a.push_unary(OpKind::Floor, y);
    let x1 = a.push_binary(OpKind::Add, x0, one);
    let y1 = a.push_binary(OpKind::Add, y0, one);
    let fx = a.push_binary(OpKind::Sub, x, x0);
    let fy = a.push_binary(OpKind::Sub, y, y0);
    let gx = a.push_binary(OpKind::Sub, one, fx);
    let gy = a.push_binary(OpKind::Sub, one, fy);

    let c00 = a.push_gather(buf, x0, y0);
    let c10 = a.push_gather(buf, x1, y0);
    let c01 = a.push_gather(buf, x0, y1);
    let c11 = a.push_gather(buf, x1, y1);

    let w00 = a.push_binary(OpKind::Mul, gx, gy);
    let w10 = a.push_binary(OpKind::Mul, fx, gy);
    let w01 = a.push_binary(OpKind::Mul, gx, fy);
    let w11 = a.push_binary(OpKind::Mul, fx, fy);

    let t00 = a.push_binary(OpKind::Mul, c00, w00);
    let t10 = a.push_binary(OpKind::Mul, c10, w10);
    let t01 = a.push_binary(OpKind::Mul, c01, w01);
    let t11 = a.push_binary(OpKind::Mul, c11, w11);

    let s0 = a.push_binary(OpKind::Add, t00, t10);
    let s1 = a.push_binary(OpKind::Add, s0, t01);
    let root = a.push_binary(OpKind::Add, s1, t11);
    (a, root)
}

/// The 4-tap blend over a buffer of these extents, as a composable
/// fragment — read it at *computed* coordinates inside a larger kernel
/// with `.at(&u, &v)` instead of only at the caller's own.
///
/// Takes extents rather than a sampler because extents are all the IR
/// carries; the data binds later. So a program can compose against a
/// buffer shape it has not filled yet, which is what lets a grid compile
/// from its geometry alone. `bilinear` compiles from this same builder,
/// so the composed and called forms cannot drift apart.
#[must_use]
pub(crate) fn bilinearsampler_kernel(
    id: crate::ir::arena::BufferIdentity,
    width: u32,
    height: u32,
) -> crate::ir::Kernel {
    // Clamping a tap to zero needs at least one sample.
    assert!(
        width > 0 && height > 0,
        "BilinearSampler::kernel_for: empty buffer ({width}x{height})"
    );
    let (arena, root) = bilinear_arena(id, width, height);
    crate::ir::Kernel::from_parts(arena, root)
}
/// A nearest-neighbour read of a buffer of these extents, as a composable
/// fragment — `.at(&idx, &row)` reads at *computed* indices.
///
/// One `Gather` applies the sampling rules in order. Floor each index,
/// clamp to the declared extents, index row-major. Takes extents rather
/// than `&self` for the same reason as the bilinear sampler —
/// extents are what the IR holds, the data binds later.
///
/// # Panics
///
/// Panics on a zero extent, which would make every gather clamp onto an
/// empty buffer.
#[must_use]
pub(crate) fn discretemanifold_kernel(
    id: crate::ir::arena::BufferIdentity,
    width: u32,
    height: u32,
) -> crate::ir::Kernel {
    assert!(
        width > 0 && height > 0,
        "DiscreteManifold::kernel_for: empty buffer ({width}x{height})"
    );
    let mut a = crate::ir::ExprArena::new();
    let buf = a.declare_buffer(crate::ir::arena::BufferDecl { id, width, height });
    let (x, y) = (a.push_var(0), a.push_var(1));
    let root = a.push_gather(buf, x, y);
    crate::ir::Kernel::from_parts(a, root)
}
