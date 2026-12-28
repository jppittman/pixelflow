use pixelflow_codegen::lattice::compile;
use pixelflow_ir::arena::ExprArena;
use pixelflow_ir::{LatticeShape, OpKind};
use std::{hint::black_box, time::Instant};
const WIDTH: usize = 256;
const HEIGHT: usize = 64;

fn arena() -> (ExprArena, pixelflow_ir::arena::ExprId) {
    let mut arena = ExprArena::new();
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let scale = arena.push_const(0.013);
    let bias = arena.push_const(1.75);
    let xs = arena.push_binary(OpKind::Mul, x, scale);
    let ys = arena.push_binary(OpKind::Mul, y, scale);
    let xy = arena.push_binary(OpKind::Mul, xs, ys);
    let ys2 = arena.push_binary(OpKind::Mul, ys, ys);
    let sum = arena.push_binary(OpKind::Add, xy, ys2);
    let root = arena.push_binary(OpKind::Add, sum, bias);
    (arena, root)
}
fn main() {
    let (arena, root) = arena();
    let shape = LatticeShape::new([WIDTH as u32, HEIGHT as u32]);
    let collapse = compile(&arena, root, shape).expect("compile");
    let origin = [0.5f32, 0.5];
    let ctx: [*const f32; 2] = [std::ptr::null(), origin.as_ptr()];
    let mut out = vec![0f32; WIDTH * HEIGHT];
    // SAFETY: This kernel reads only the live two-coordinate origin. The output
    // holds the entire compiled shape with a row stride of WIDTH floats.
    let mut draw = || unsafe {
        black_box(&collapse)
            .code
            .call(black_box(ctx.as_ptr()), black_box(out.as_mut_ptr()), WIDTH)
    };
    for _ in 0..1000 {
        draw();
    }
    let start = Instant::now();
    for _ in 0..30000 {
        draw();
    }
    let draw_ns = start.elapsed().as_nanos() / 30000;
    let start = Instant::now();
    for _ in 0..1500 {
        black_box(compile(black_box(&arena), root, shape).unwrap());
    }
    let emit_ns = start.elapsed().as_nanos() / 1500;
    let start = Instant::now();
    for _ in 0..200000 {
        black_box(arena_build());
    }
    let ir_ns = start.elapsed().as_nanos() / 200000;
    println!("{draw_ns} {emit_ns} {ir_ns}");
    let prefix = std::env::args().nth(1).unwrap();
    std::fs::write(format!("{prefix}.jit"), collapse.code.as_bytes()).unwrap();
    std::fs::write(
        format!("{prefix}.pixels"),
        out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
}
fn arena_build() -> ExprArena {
    arena().0
}
