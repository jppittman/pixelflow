use crate::{__macro::ir::OpKind, Kernel, Lattice, Real};
#[test]
fn fold_indices_survive_composition() {
    let f = Kernel::<Real>::definition(|mut arena, [a, b, c]| {
        let ab = arena.push_binary(OpKind::Mul, a, b);
        let root = arena.push_binary(OpKind::Add, ab, c);
        (arena, root)
    });
    let plane = Kernel::<Real>::sum_over(4, |i| f.at([i.clone(), Kernel::x(), Kernel::y()]));
    let image = Lattice::frame(13, 3).bake(&plane);
    for (i, &pixel) in image.buffer().iter().enumerate() {
        assert_eq!(pixel, (6 * (i % 13) + 4 * (i / 13)) as f32);
    }
}
