use crate::Kernel;

/// A function of N scalar fields, specialized when building the expression graph.
///
/// Each argument may depend on any enclosing lattice or reduction variable.
/// The Rust closure runs once per application during graph construction.
/// Only the operations it builds reach variance analysis and scheduling.
/// Captured fields retain their own dependencies, independently of N.
#[derive(Clone, Copy)]
#[must_use]
pub struct KernelFn<const N: usize, F>(F);

impl<const N: usize, F, T> KernelFn<N, F>
where
    F: Fn([Kernel; N]) -> T,
{
    /// Bind the formal arguments by destructuring the input array.
    pub fn new(body: F) -> Self {
        Self(body)
    }

    /// Supply concrete fields, including indices in the scope of a fold.
    pub fn apply(&self, fields: [Kernel; N]) -> T {
        (self.0)(fields)
    }

    /// Pull this function back along a map from M coordinates to N.
    /// The map can share intermediate expressions among its outputs.
    pub fn at<const M: usize, G>(
        self,
        map: KernelFn<M, G>,
    ) -> KernelFn<M, impl Fn([Kernel; M]) -> T>
    where
        G: Fn([Kernel; M]) -> [Kernel; N],
    {
        KernelFn::new(move |args| self.apply(map.apply(args)))
    }
}

impl<F, T> KernelFn<2, F>
where
    F: Fn([Kernel; 2]) -> T,
{
    /// Bind the two remaining arguments to the frame's column and row.
    pub fn field(&self) -> T {
        self.apply([Kernel::x(), Kernel::y()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Lattice, Monoid, Uniform};
    use alloc::vec::Vec;
    use pixelflow_ir::{
        OpKind,
        arena::ExprNode,
        variance::{Variance, compute_arena_variance},
    };

    #[test]
    fn placement_follows_the_actual_argument() {
        let f = KernelFn::new(|[a, b, c]: [Kernel; 3]| a.exp().mul(&b).add(&c));
        let t = Uniform::new(0.5);
        for (args, expected) in [
            ([Kernel::y(), Kernel::x(), t.kernel()], Variance::Y),
            ([Kernel::x(), Kernel::y(), t.kernel()], Variance::X),
            ([t.kernel(), Kernel::x(), Kernel::y()], Variance::CONST),
        ] {
            let field = f.apply(args);
            let (arena, _) = field.parts();
            let variance = compute_arena_variance(arena);
            let exp = arena
                .nodes()
                .filter_map(|(id, node)| {
                    matches!(node, ExprNode::Unary(OpKind::Exp, _))
                        .then_some(variance[id.0 as usize])
                })
                .collect::<Vec<_>>();
            assert_eq!(exp, [expected]);
        }
    }

    #[test]
    fn fold_indices_survive_composition() {
        let f = KernelFn::new(|[a, b, c]: [Kernel; 3]| a.mul(&b).add(&c));
        let plane = KernelFn::new(|[x, y]: [Kernel; 2]| {
            Kernel::over(Monoid::SUM, 0..4, |i| {
                f.apply([i.clone(), x.clone(), y.clone()])
            })
        });
        let image = Lattice::frame(13, 3).bake(&plane.field());
        for (i, &pixel) in image.buffer().iter().enumerate() {
            assert_eq!(pixel, (6 * (i % 13) + 4 * (i / 13)) as f32);
        }
    }
}
