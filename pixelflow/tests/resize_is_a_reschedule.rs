//! Scheduling and drawing a pre-compiled resizable plan at new extents or
//! symbolic fold counts never opens the expression or touches the compiler:
//! between link/compile and the last pixel no saturation is requested, no
//! compile is requested of the JIT cache, and no native emission starts.
//!
//! This file holds one test on purpose. The compiler's caches and emission
//! counter are process globals, and a sibling test compiling on another thread
//! would move the counters this one holds still.
//! See docs/compiler/2026-12-26-compile-ahead-schedule-at-runtime.md, law L3
//! and §12 step 0.

use pixelflow::codegen::jit_cache;
use pixelflow::ir::{LatticeShape, Monoid, OpKind, operations::FoldSchedule};
use pixelflow::search::{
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
use pixelflow::{DiscreteParam, IndexRange, Kernel, Lattice, Manifold, Uniform};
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
        pixelflow::codegen::emit::emission_count() as u64,
    ]
}

#[test]
fn scheduling_and_drawing_a_linked_plan_never_asks_the_compiler() {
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

    // Exercise the public packed lattice, including partial SIMD tails,
    // nonzero band origins and a width beyond one resident span.
    let bias = Uniform::new(3.);
    let field = Kernel::x()
        .add(&Kernel::y().mul(&Kernel::constant(13.)))
        .add(&bias.kernel())
        .trunc_to_int();
    let mut program = Lattice::new([32, 16]).compile(&field).unwrap();
    assert_eq!(program.uniforms().len(), 1);
    let linked = compiler_requests();
    for [w, h] in [[37, 11], [1, 1], [1031, 5], [64, 9], [32, 16]] {
        program.set_extent([w, h]).unwrap();
        let mut out = vec![0u32; (w * h) as usize];
        let range = IndexRange::new(5, 7, w as usize, h as usize);
        Lattice::from_buffer(range, &mut out).collapse(&program);
        for (i, pixel) in out.into_iter().enumerate() {
            let i = i as u32;
            assert_eq!(pixel, 5 + i % w + 13 * (7 + i / w) + 3);
        }
        assert_eq!(
            compiler_requests(),
            linked,
            "packed resize {w}x{h} compiled"
        );
    }

    let scalar = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(13.)));
    let mut real = Lattice::new([32, 16]).compile(&scalar);
    let linked = compiler_requests();
    for [w, h] in [[1, 1], [1041, 2], [7, 1031]] {
        real.set_extent([w, h]).unwrap();
        let mut out = vec![0f32; (w * h) as usize];
        Lattice::from_buffer(IndexRange::new(5, 7, w as usize, h as usize), &mut out)
            .collapse(&real);
        for (i, &pixel) in out.iter().enumerate() {
            let i = i as u32;
            assert_eq!(pixel, (5 + i % w + 13 * (7 + i / w)) as f32);
        }
        assert_eq!(
            compiler_requests(),
            linked,
            "scalar resize {w}x{h} compiled"
        );
    }
}
