//! Every path a collapse can take through the emitter, executed: a uniform
//! and a gather read through the context, a surviving `Reduce` nested in the
//! lattice's folds, an `If` whose guard may branch, and a shape narrower
//! than a batch — each at a width with a remainder, each checked against the
//! kernel's own definition computed in scalar `f32`.

#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use pixelflow_codegen::emit::compile;
use pixelflow_codegen::jit_vector_bytes;
use pixelflow_ir::arena::{
    BufferDecl, BufferIdentity, ExprArena, ExprId, UniformDecl, UniformIdentity,
};
use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
use pixelflow_ir::{LatticeShape, OpKind};

/// Two full batches and a remainder, at the tier this host selected.
fn width() -> usize {
    2 * (jit_vector_bytes() / core::mem::size_of::<f32>()) + 3
}
const ROWS: usize = 3;
fn pitch() -> usize {
    width() + 2
}
const ORIGIN: [f32; 2] = [2.0, 5.0];

/// Run `root` over the plane and hand back `(x, y) -> sample`, with the
/// buffers and uniforms the arena declares supplied from `buffers` and
/// `uniforms`.
fn collapse(arena: &ExprArena, root: ExprId, buffers: &[&[f32]], uniforms: &[f32]) -> Vec<f32> {
    let shape = LatticeShape::new([width() as u32, ROWS as u32]);
    let code = compile(arena, root, shape).expect("compile");
    let mut out = vec![f32::NAN; ROWS * pitch()];
    let origin = ORIGIN;
    let mut ctx: Vec<*const f32> = buffers.iter().map(|b| b.as_ptr()).collect();
    ctx.push(uniforms.as_ptr());
    ctx.push(origin.as_ptr());
    unsafe {
        code.code.call(ctx.as_ptr(), out.as_mut_ptr(), pitch());
    }
    out
}

fn check(out: &[f32], want: impl Fn(f32, f32) -> f32) {
    let (width, pitch) = (width(), pitch());
    for row in 0..ROWS {
        for col in 0..width {
            let (x, y) = (ORIGIN[0] + col as f32, ORIGIN[1] + row as f32);
            let got = out[row * pitch + col];
            let want = want(x, y);
            assert!(
                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "row {row} col {col} (x={x}, y={y}): got {got}, want {want}"
            );
        }
        for col in width..pitch {
            assert!(
                out[row * pitch + col].is_nan(),
                "row {row} col {col} past the width was written"
            );
        }
    }
}

/// `x * u0 + y * u1`: two uniforms, read through the block after the
/// (empty) buffer table.
#[test]
fn uniforms_are_read_from_the_context() {
    let mut a = ExprArena::new();
    let u0 = a.declare_uniform(UniformDecl {
        id: UniformIdentity::mint(),
        default: Some(0.0),
    });
    let u1 = a.declare_uniform(UniformDecl {
        id: UniformIdentity::mint(),
        default: Some(0.0),
    });
    let x = a.push_var(0);
    let y = a.push_var(1);
    let u0 = a.push_uniform(u0);
    let u1 = a.push_uniform(u1);
    let xu = a.push_binary(OpKind::Mul, x, u0);
    let yu = a.push_binary(OpKind::Mul, y, u1);
    let root = a.push_binary(OpKind::Add, xu, yu);

    let out = collapse(&a, root, &[], &[3.0, 7.0]);
    check(&out, |x, y| x * 3.0 + y * 7.0);
}

/// `table[x] + y`: a gather whose address is the column, through the first
/// context slot.
#[test]
fn a_gather_reads_the_bound_buffer() {
    let table: Vec<f32> = (0..64).map(|i| (i * i) as f32 * 0.25).collect();
    let mut a = ExprArena::new();
    let buffer = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: table.len() as u32,
        height: 1,
    });
    let x = a.push_var(0);
    let y = a.push_var(1);
    let buf = a.push_buffer(buffer);
    let gathered = a.push_binary(OpKind::RawGather, buf, x);
    let root = a.push_binary(OpKind::Add, gathered, y);

    let out = collapse(&a, root, &[&table], &[]);
    check(&out, |x, y| table[x as usize] + y);
}

/// `table[y] + x`: a gather whose address is the row alone — the same in
/// every lane of a batch — so it is one scalar load broadcast, not a
/// per-lane gather. The row varies by call, so the element read must too.
#[test]
fn a_lane_uniform_read_is_one_broadcast_load() {
    let table: Vec<f32> = (0..16).map(|i| 100.0 + i as f32 * 3.0).collect();
    let mut a = ExprArena::new();
    let buffer = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: table.len() as u32,
        height: 1,
    });
    let x = a.push_var(0);
    let y = a.push_var(1);
    let buf = a.push_buffer(buffer);
    let gathered = a.push_binary(OpKind::RawGather, buf, y);
    let root = a.push_binary(OpKind::Add, gathered, x);

    let out = collapse(&a, root, &[&table], &[]);
    check(&out, |x, y| table[y as usize] + x);
}

/// `sum_{k in [0, 6)} table[k] * (x + k)`: a fold whose table reads are
/// addressed by its own binder and nothing else — a glyph's shape. Each read
/// is a broadcast inside the loop, once per trip, while the body it feeds
/// varies by lane.
#[test]
fn a_folds_table_reads_are_broadcasts() {
    let table: Vec<f32> = (0..8).map(|i| 1.5 + i as f32).collect();
    let mut a = ExprArena::new();
    let buffer = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: table.len() as u32,
        height: 1,
    });
    let x = a.push_var(0);
    let binder = Binder::from_slot(0).expect("slot 0");
    let k = a.push_var(binder.var());
    let buf = a.push_buffer(buffer);
    let tk = a.push_binary(OpKind::RawGather, buf, k);
    let xk = a.push_binary(OpKind::Add, x, k);
    let body = a.push_binary(OpKind::Mul, tk, xk);
    let root = a.push_reduce(
        Fold::new(Monoid::SUM, binder),
        Bound::Lit(0),
        Bound::Lit(6),
        body,
    );

    let out = collapse(&a, root, &[&table], &[]);
    check(&out, |x, _| (0..6).map(|k| table[k] * (x + k as f32)).sum());
}

/// `sum_{k in [0, 5)} (x + k) * y`: a surviving fold nested inside the
/// lattice's own, whose body reads both coordinates.
#[test]
fn a_reduce_runs_inside_the_lattices_folds() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let binder = Binder::from_slot(0).expect("slot 0");
    let k = a.push_var(binder.var());
    let xk = a.push_binary(OpKind::Add, x, k);
    let body = a.push_binary(OpKind::Mul, xk, y);
    let root = a.push_reduce(
        Fold::new(Monoid::SUM, binder),
        Bound::Lit(0),
        Bound::Lit(5),
        body,
    );

    let out = collapse(&a, root, &[], &[]);
    check(&out, |x, y| (0..5).map(|k| (x + k as f32) * y).sum());
}

/// `if x < y { x * x } else { y * y }`: an `If` whose mask varies by lane
/// in some batches and is uniform in others, so both a batch that skips an
/// arm and a batch that runs both execute.
#[test]
fn an_if_blends_and_branches() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let lt = a.push_binary(OpKind::Lt, x, y);
    let xx = a.push_binary(OpKind::Mul, x, x);
    let yy = a.push_binary(OpKind::Mul, y, y);
    let root = a.push_ternary(OpKind::If, lt, xx, yy);

    let out = collapse(&a, root, &[], &[]);
    check(&out, |x, y| if x < y { x * x } else { y * y });
}

/// `if x < edge { x * x + y } else { 3 * x - y }`, both arms with work of
/// their own, with `edge` in the second batch of a row: the first batch is
/// uniformly true, the second is mixed, and the remainder is uniformly false
/// at every lane width. An `If` is a select over two arms that are blocks, and
/// each of the three runs a different set of them.
#[test]
fn an_if_with_work_in_both_arms_is_right_on_every_kind_of_batch() {
    let lanes = jit_vector_bytes() / core::mem::size_of::<f32>();
    let edge_at = ORIGIN[0] + (lanes + lanes / 2) as f32;
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let edge = a.push_const(edge_at);
    let three = a.push_const(3.0);
    let before = a.push_binary(OpKind::Lt, x, edge);
    let xx = a.push_binary(OpKind::Mul, x, x);
    let hot = a.push_binary(OpKind::Add, xx, y);
    let tripled = a.push_binary(OpKind::Mul, three, x);
    let cold = a.push_binary(OpKind::Sub, tripled, y);
    let root = a.push_ternary(OpKind::If, before, hot, cold);

    let out = collapse(&a, root, &[], &[]);
    check(
        &out,
        |x, y| {
            if x < edge_at { x * x + y } else { 3.0 * x - y }
        },
    );
}

/// `if x < 14 { sin(x) * y } else { exp(y / 8) + sqrt(x) }`: both arms own
/// work of their own, so each has a guard. A batch whose mask is uniform runs
/// the one arm it reaches, and a batch whose mask varies runs both and selects,
/// so the three ways through an `If` all execute, a column of them at a time.
#[test]
fn a_guarded_if_runs_the_arm_that_ran() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let edge = a.push_const(14.0);
    let eighth = a.push_const(0.125);
    let before = a.push_binary(OpKind::Lt, x, edge);
    let sine = a.push_unary(OpKind::Sin, x);
    let hot = a.push_binary(OpKind::Mul, sine, y);
    let scaled = a.push_binary(OpKind::Mul, y, eighth);
    let grown = a.push_unary(OpKind::Exp, scaled);
    let root_x = a.push_unary(OpKind::Sqrt, x);
    let cold = a.push_binary(OpKind::Add, grown, root_x);
    let root = a.push_ternary(OpKind::If, before, hot, cold);

    let out = collapse(&a, root, &[], &[]);
    check(&out, |x, y| {
        if x < 14.0 {
            x.sin() * y
        } else {
            (y * 0.125).exp() + x.sqrt()
        }
    });
}

/// A guarded `If` that is the whole true arm of another: `wave` is read only
/// by that arm, and the inner's mask by the false arm too, so the inner's arm
/// begins where the outer's does and ends before it.
#[test]
fn a_guarded_if_nests_in_the_arm_of_another() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let [outer_edge, inner_edge] = [14.0, 7.0].map(|c| a.push_const(c));
    let outer = a.push_binary(OpKind::Lt, x, outer_edge);
    let inner = a.push_binary(OpKind::Lt, y, inner_edge);
    let sine = a.push_unary(OpKind::Sin, x);
    let cosine = a.push_unary(OpKind::Cos, y);
    let wave = a.push_ternary(OpKind::If, inner, sine, cosine);
    let growth = a.push_unary(OpKind::Exp, y);
    let cold = a.push_ternary(OpKind::If, inner, growth, x);
    let root = a.push_ternary(OpKind::If, outer, wave, cold);

    let out = collapse(&a, root, &[], &[]);
    check(&out, |x, y| {
        if x < 14.0 {
            if y < 7.0 { x.sin() } else { y.cos() }
        } else if y < 7.0 {
            y.exp()
        } else {
            x
        }
    });
}

/// Two guarded `If`s in sequence, the first's value used by the second's arm
/// and after it: the first join is read after the second ends.
#[test]
fn a_guarded_if_value_is_read_after_the_next_guarded_if() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let [outer_edge, inner_edge] = [14.0, 7.0].map(|c| a.push_const(c));
    let outer = a.push_binary(OpKind::Lt, x, outer_edge);
    let inner = a.push_binary(OpKind::Lt, y, inner_edge);
    let sine = a.push_unary(OpKind::Sin, x);
    let cosine = a.push_unary(OpKind::Cos, y);
    let wave = a.push_ternary(OpKind::If, inner, sine, cosine);
    let hot = a.push_binary(OpKind::Mul, wave, y);
    let growth = a.push_unary(OpKind::Exp, y);
    let cold = a.push_binary(OpKind::Add, growth, x);
    let outer_if = a.push_ternary(OpKind::If, outer, hot, cold);
    let root = a.push_binary(OpKind::Add, outer_if, wave);

    let out = collapse(&a, root, &[], &[]);
    check(&out, |x, y| {
        let wave = if y < 7.0 { x.sin() } else { y.cos() };
        let arm = if x < 14.0 { wave * y } else { y.exp() + x };
        arm + wave
    });
}

/// A plane narrower than one batch: the main fold is empty and the whole
/// column is the remainder.
#[test]
fn a_shape_narrower_than_a_batch_is_all_remainder() {
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let root = a.push_binary(OpKind::Sub, x, y);
    let shape = LatticeShape::new([3, 2]);
    let code = compile(&a, root, shape).expect("compile");
    let mut out = vec![f32::NAN; 2 * 4];
    let origin = [1.0f32, 10.0];
    let ctx: [*const f32; 2] = [core::ptr::null(), origin.as_ptr()];
    unsafe {
        code.code.call(ctx.as_ptr(), out.as_mut_ptr(), 4);
    }
    for row in 0..2 {
        for col in 0..3 {
            let want = (1.0 + col as f32) - (10.0 + row as f32);
            assert_eq!(out[row * 4 + col], want, "row {row} col {col}");
        }
        assert!(
            out[row * 4 + 3].is_nan(),
            "row {row}: the pitch gap was written"
        );
    }
}
