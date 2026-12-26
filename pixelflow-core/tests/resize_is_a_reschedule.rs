//! Scheduling a linked plan at a new extent or fold count is arithmetic on
//! saved prices. It never opens the expression: no saturation, no extraction
//! request and no code generation happen between `link` and the last pixel.
//!
//! This file holds one test on purpose. The compiler's caches are process
//! globals, and a sibling test compiling on another thread would move the
//! counters this one holds still.
//! See docs/compiler/2026-12-26-compile-ahead-schedule-at-runtime.md, law L3.
use pixelflow_codegen::jit_cache::{self, FrameImages};
use pixelflow_core::{
    Kernel, PlaneRegion, Uniform,
    lattice::{
        manifold::{
            PlaneCache, SpanSource,
            archive::{Archive, Loader},
        },
        materialize::{SearchModel, Tables},
    },
};
use pixelflow_ir::{LatticeShape, Monoid};
use pixelflow_search::runtime::saturation_cache_stats;
use std::sync::{Arc, Mutex};

/// Every lookup the compiler's two process caches have answered, hit or miss.
/// A compile request moves at least one of these even when it is served warm.
fn compiler_requests() -> [u64; 4] {
    let saturation = saturation_cache_stats();
    let jit = jit_cache::stats();
    [
        saturation.hits,
        saturation.misses as u64,
        jit.hits as u64,
        jit.misses as u64,
    ]
}

#[test]
fn scheduling_and_drawing_a_linked_plan_never_asks_the_compiler() {
    let n = Uniform::new(0.);
    let k = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.), &n.kernel(), |i| {
        Kernel::x().add(i)
    })
    .add(&Kernel::y());

    // Build: the one place search and emission are allowed.
    let before_build = compiler_requests();
    let model = SearchModel::default();
    let mut pool = Archive::default();
    pool.frame_spans(
        SpanSource {
            residual: &k,
            params: &[n],
            cache: &PlaneCache::default(),
            tables: &Tables::default(),
        },
        &model,
        [129, 7],
    )
    .unwrap();
    let layout = pool.take_layout();
    let (data, text) = pool.finish();
    let tables = Loader::tables(&data);
    let entries = [[64, 1], [1, 1]].map(|shape| {
        let linked = FrameImages::new(Some(&model))
            .rows(&k, LatticeShape::new(shape))
            .expect("fixture program");
        Arc::try_unwrap(linked.kernel).unwrap_or_else(|_| panic!("fixture unexpectedly shared"))
    });
    let entries = Mutex::new(entries.map(Some));
    let resolve = |idx: usize, _slots: usize| {
        let mut entries = entries.lock().unwrap();
        let position = entries
            .iter()
            .position(|p| p.as_ref().is_some_and(|k| k.as_bytes() == text[idx]))
            .expect("same machine text");
        entries[position].take().unwrap()
    };

    // Link.
    let rebound = Uniform::new(0.);
    // SAFETY: the manifest, target, text and ABI are the ones built above.
    let mut reader = unsafe { Loader::new(&layout, &tables, &resolve) };
    let mut plan = reader.spans(&[rebound]);
    reader.finish();

    let after_link = compiler_requests();
    assert_ne!(
        after_link, before_build,
        "the build compiled nothing, so these counters cannot witness a later compile"
    );
    for (w, h, count) in [(129, 7, 0), (64, 8, 3), (13, 17, 3), (191, 5, 5), (1, 1, 1)] {
        let program = plan.schedule([w, h], &[count as f32]).unwrap();
        let mut block = program.block();
        block.set(rebound, count as f32).unwrap();
        let program = program.with_uniforms(&block);
        let [w, h] = [w as usize, h as usize];
        let mut pixels = vec![-1.; w * h];
        program.collapse_rows(PlaneRegion::rows(w, 0, h), &mut pixels, w);
        for (y, row) in pixels.chunks_exact(w).enumerate() {
            for (x, &v) in row.iter().enumerate() {
                let expected =
                    y as f32 + 0.5 + (0..count).map(|i| (x + i) as f32 + 0.5).sum::<f32>();
                assert_eq!(v, expected, "{x} {y} at {w}x{h}, n={count}");
            }
        }
        assert_eq!(
            compiler_requests(),
            after_link,
            "scheduling or drawing {w}x{h} with n={count} reached the compiler \
             [saturation hits, saturation misses, jit hits, jit misses]"
        );
    }
}
