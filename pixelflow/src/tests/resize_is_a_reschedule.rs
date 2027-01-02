//! Scheduling and drawing a pre-compiled resizable plan at new extents or
//! symbolic fold counts never opens the expression or touches the compiler:
//! between link/compile and the last pixel no saturation is requested, no
//! compile is requested of the JIT cache, and no native emission starts.
//!
//! The compiler's caches and emission counter are process globals, and a
//! sibling test compiling on another thread would move the counters this one
//! holds still. So the test re-runs this test binary with only itself selected.
//! See docs/compiler/2026-12-26-compile-ahead-schedule-at-runtime.md, law L3
//! and §12 step 0.

use crate::codegen::jit_cache;
use crate::ir::{LatticeShape, Monoid, OpKind, operations::FoldSchedule};
use crate::search::{
    egraph::CostModel,
    runtime::{
        saturation_cache_stats,
        tiles::{
            Frequencies,
            cache_cost::{DecisionMatrix, Inputs},
            uniform_strip::{Comparison, Route},
        },
    },
};
use crate::{DiscreteParam, IndexRange, Kernel, Lattice, Manifold, Uniform};
use std::sync::Arc;

/// Every way this process can have asked for compilation: each lookup the
/// two compiler caches have answered (hit or miss) and each native emission
/// started.
fn compiler_requests() -> [u64; 5] {
    let saturation = saturation_cache_stats();
    let jit = jit_cache::stats();
    [
        saturation.hits,
        saturation.misses as u64,
        jit.hits,
        jit.misses as u64,
        crate::codegen::emit::emission_count() as u64,
    ]
}

/// Set in the child process that runs the measurement alone.
const ISOLATED: &str = "PIXELFLOW_RESIZE_ISOLATED";

#[test]
fn scheduling_and_drawing_a_linked_plan_never_asks_the_compiler() {
    if std::env::var_os(ISOLATED).is_some() {
        collapse_prepared_image();
        draw_across_resizes();
        return;
    }
    let module = module_path!()
        .split_once("::")
        .expect("a test module has a crate prefix")
        .1;
    let name = format!("{module}::scheduling_and_drawing_a_linked_plan_never_asks_the_compiler");
    let output = std::process::Command::new(std::env::current_exe().expect("test binary path"))
        .args([name.as_str(), "--exact", "--test-threads=1", "--nocapture"])
        .env(ISOLATED, "1")
        .output()
        .expect("re-run the test binary");
    let stdout = String::from_utf8_lossy(&output.stdout);
    // A filter that matched nothing also exits successfully.
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "isolated run of {name} failed ({}):\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

// An unaligned width also admits a padded, linearized sweep. Allocating
// the result must preserve the same prepared image as borrowing storage.
fn collapse_prepared_image() {
    let sum = Kernel::x().add(&Kernel::y());
    let field = sum.mul(&Kernel::constant(-1. / 256.)).exp();
    let program = Lattice::frame(17, 65).compile(&field);
    // Both rectangles have 1105 points but their images have 81 and 97.
    for (w, h) in [(17, 65), (13, 85), (17, 65), (13, 85)] {
        let before = compiler_requests();
        let mut borrowed = vec![f32::NAN; w * h];
        Lattice::from_buffer(IndexRange::new(0, 0, w, h), &mut borrowed).collapse(&program);
        let prepared = compiler_requests();
        if w == 17 {
            assert_eq!(prepared, before, "recompiled the original projection");
        }
        let result = Lattice::frame(w, h).collapse(&program);
        assert_eq!(
            compiler_requests(),
            prepared,
            "owned {w}x{h} output compiled a second traversal"
        );
        crate::samples::check_samples(result.buffer(), &borrowed);
        for (i, &actual) in result.buffer().iter().enumerate() {
            let expected = (-((i % w + i / w) as f32) / 256.).exp();
            assert!(
                (actual - expected).abs() <= 2e-4 * expected,
                "{w}x{h} at {i}: {actual} vs {expected}"
            );
        }
    }
}

fn draw_across_resizes() {
    // --- Part 1: Exported + linked resident row spans across 5 (w, h, n) resizes ---
    //
    // Explicit pixel-center shift (+0.5) and explicit `row_y` uniform replace
    // the removed runtime origin (#1772). `n` is a symbolic fold bound.
    let n = Uniform::new(0.);
    let row_y = Uniform::new(0.);
    let x = Kernel::x().add(&Kernel::constant(0.5));
    let y = row_y.kernel().add(&Kernel::constant(0.5));
    let k = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.), &n.kernel(), |i| {
        x.add(i)
    })
    .add(&y);

    let before_build = compiler_requests();
    let mut image = Vec::new();
    Lattice::export_row(&k, 64, &mut image);
    let after_export = compiler_requests();
    assert!(
        after_export[1] > before_build[1],
        "export must saturate so the saturation counter can witness a later compile: \
         {before_build:?} -> {after_export:?}"
    );

    let program = Lattice::compile_row(&k, 64, Some(&image));
    let after_link = compiler_requests();
    assert!(
        after_link[4] > after_export[4],
        "compile_row must emit resident spans so the emission counter can witness a later compile: \
         {after_export:?} -> {after_link:?}"
    );
    assert_eq!(
        (after_link[0], after_link[1]),
        (after_export[0], after_export[1]),
        "linking an exported row image must not re-saturate"
    );

    for (w, h, count) in [(129, 7, 0), (64, 8, 3), (13, 17, 3), (191, 5, 5), (1, 1, 1)] {
        let mut block = program.block();
        block.set(n, count as f32).unwrap();
        let mut pixels = vec![-1.; w * h];
        for (y_idx, row) in pixels.chunks_exact_mut(w).enumerate() {
            block.set(row_y, y_idx as f32).unwrap();
            let bound = program.with_uniforms(&block);
            Lattice::from_buffer(IndexRange::new(0, 0, w, 1), row).collapse(&bound);
        }
        for (y_idx, row) in pixels.chunks_exact(w).enumerate() {
            for (x_idx, &v) in row.iter().enumerate() {
                let expected =
                    y_idx as f32 + 0.5 + (0..count).map(|i| (x_idx + i) as f32 + 0.5).sum::<f32>();
                assert_eq!(v, expected, "{x_idx} {y_idx} at {w}x{h}, n={count}");
            }
        }
        assert_eq!(
            compiler_requests(),
            after_link,
            "scheduling or drawing {w}x{h} with n={count} reached the compiler \
             [saturation hits, saturation misses, jit hits, jit misses, emissions]"
        );
    }

    // --- Part 2: Packed u32 resident-span rendering across resizes (PackedManifold path) ---
    let px_x = Uniform::new(0.);
    let px_y = Uniform::new(0.);
    let view_w = Uniform::new(1.);
    let view_h = Uniform::new(1.);
    let sx = Kernel::x().add(&px_x.kernel()).add(&Kernel::constant(0.5));
    let sy = Kernel::y().add(&px_y.kernel()).add(&Kernel::constant(0.5));
    let packed = sx
        .div(&view_w.kernel())
        .mul(&Kernel::constant(255.))
        .trunc_to_int()
        .or(&sy
            .div(&view_h.kernel())
            .mul(&Kernel::constant(255.))
            .trunc_to_int()
            .shl(8))
        .into_kernel();
    let spans = (0..64u32.ilog2()).map(|s| [1 << s, 1]);
    let packed_program = Manifold::compile_regions(&packed, [64, 1], spans);
    let after_packed = compiler_requests();
    assert!(
        after_packed[4] > after_link[4],
        "compiling packed resident spans must move the emission counter"
    );

    for (w, h) in [(129usize, 7usize), (64, 8), (13, 17), (191, 5), (1, 1)] {
        let mut block = packed_program.block();
        block.set(view_w, w as f32).unwrap();
        block.set(view_h, h as f32).unwrap();
        let mut frame = vec![0u32; w * h];
        for (y_idx, row) in frame.chunks_exact_mut(w).enumerate() {
            block.set(px_y, y_idx as f32).unwrap();
            let mut x = 0;
            let mut rem = row;
            while !rem.is_empty() {
                let count = (1usize << rem.len().ilog2()).min(32);
                let (region, rest) = rem.split_at_mut(count);
                block.set(px_x, x as f32).unwrap();
                let bound = packed_program.with_uniforms(&block);
                Lattice::from_buffer(IndexRange::new(0, 0, count, 1), region).collapse(&bound);
                x += count;
                rem = rest;
            }
        }
        for (y_idx, row) in frame.chunks_exact(w).enumerate() {
            for (x_idx, &word) in row.iter().enumerate() {
                let r = (((x_idx as f32 + 0.5) / w as f32) * 255.) as u32;
                let g = (((y_idx as f32 + 0.5) / h as f32) * 255.) as u32;
                assert_eq!(
                    word,
                    r | (g << 8),
                    "packed pixel ({x_idx}, {y_idx}) at {w}x{h}"
                );
            }
        }
        assert_eq!(
            compiler_requests(),
            after_packed,
            "resizing packed scene to {w}x{h} reached the compiler \
             [saturation hits, saturation misses, jit hits, jit misses, emissions]"
        );
    }

    // --- Part 3: Polynomial cost rescheduling (SymbolicRows + uniform_strip::Comparison) ---
    let mut costs = CostModel::latency_prior();
    for (op, c) in [
        (OpKind::Sub, 1),
        (OpKind::Abs, 1),
        (OpKind::Add, 0),
        (OpKind::Neg, 1),
    ] {
        costs.set_cost(op, c);
    }
    let mut model = DecisionMatrix::default();
    model.materialize.x_reads = 3;
    model.materialize.bytes = 0;
    model.materialize.stores = 1;
    model.materialize.planes = 0;

    let count = Uniform::new(0.);
    let strip_producer =
        Kernel::over_values(Monoid::SUM, &Kernel::constant(0.), &count.kernel(), |i| {
            Kernel::x().sub(i).abs()
        })
        .neg();
    let full_field = strip_producer.mul(&Kernel::y());

    let symbolic_matrix = strip_producer
        .operations()
        .symbolic(FoldSchedule::Inline)
        .expect("symbolic op matrix");
    let symbolic = symbolic_matrix
        .contract(costs.costs())
        .expect("contract polynomial rows");

    let extent = [8u32, 3u32];
    let [w, h] = extent.map(|v| v as usize);
    let comparison =
        Comparison::compile(&strip_producer, count, extent, &costs, &model).expect("comparison");
    let strip_param = DiscreteParam::new([extent[0], 1]);
    let direct_prog = Manifold::compile(&full_field, extent);
    let fill_prog = Manifold::compile(&strip_producer, [extent[0], 1]);
    let consume_prog = Manifold::compile(&strip_param.nearest().mul(&Kernel::y()), extent);

    let after_poly_build = compiler_requests();
    assert!(
        after_poly_build[4] > after_packed[4],
        "compiling polynomial schedule entries must move the emission counter"
    );

    let mut direct_block = direct_prog.block();
    let mut fill_block = fill_prog.block();
    let mut strip_buf = Arc::new(vec![0f32; w]);
    let mut out = vec![0f32; w * h];
    let mut saw_direct = false;
    let mut saw_strip = false;

    for n_val in [0u32, 1, 2, 3, 5, 10, 1] {
        let rows = symbolic
            .bind(|id| (id == count.identity()).then_some(n_val as f32))
            .expect("bind polynomial");
        let direct_work = Frequencies::rows(LatticeShape::new(extent))
            .contract(rows)
            .expect("direct work");
        let strip_work = Frequencies::projected(LatticeShape::new(extent))
            .contract(rows)
            .expect("strip work");
        let scores = model.score(Inputs {
            removed: direct_work,
            stores: w as u128,
            bytes: (4 * w) as u128,
            x_reads: (w * h) as u128,
            planes: 1,
            producer: strip_work,
            ..Inputs::default()
        });
        let route = comparison.select(n_val as f32);
        assert_eq!(
            route,
            if scores.direct > scores.materialize {
                Route::Strip
            } else {
                Route::Direct
            },
            "polynomial predicate must agree with contracted SymbolicRows at n={n_val}"
        );

        match route {
            Route::Direct | Route::InvalidBound => {
                saw_direct = true;
                direct_block.set(count, n_val as f32).unwrap();
                Lattice::from_buffer(IndexRange::new(0, 0, w, h), &mut out)
                    .collapse(&direct_prog.with_uniforms(&direct_block));
            }
            Route::Strip => {
                saw_strip = true;
                fill_block.set(count, n_val as f32).unwrap();
                let cells = Arc::get_mut(&mut strip_buf).expect("unique strip buffer");
                Lattice::from_buffer(IndexRange::new(0, 0, w, 1), cells)
                    .collapse(&fill_prog.with_uniforms(&fill_block));
                Lattice::from_buffer(IndexRange::new(0, 0, w, h), &mut out).collapse(
                    &consume_prog.with_inputs(&[strip_param.snapshot(Arc::clone(&strip_buf))]),
                );
            }
        }

        for y_idx in 0..h {
            for x_idx in 0..w {
                let sum: f32 = (0..n_val).map(|i| (x_idx as f32 - i as f32).abs()).sum();
                let expected = -sum * y_idx as f32;
                assert_eq!(
                    out[y_idx * w + x_idx],
                    expected,
                    "({x_idx}, {y_idx}) at n={n_val}"
                );
            }
        }
        assert_eq!(
            compiler_requests(),
            after_poly_build,
            "polynomial rescheduling at n={n_val} reached the compiler \
             [saturation hits, saturation misses, jit hits, jit misses, emissions]"
        );
    }
    assert!(
        saw_direct && saw_strip,
        "must exercise both Direct and Strip schedules"
    );
}
