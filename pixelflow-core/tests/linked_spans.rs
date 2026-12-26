//! A build-local transport fixture. Resolve the expected bytes before
//! scheduling, then vary the real drawing dimensions and fold count.
use pixelflow_codegen::jit_cache::FrameImages;
use pixelflow_core::{
    Kernel, PlaneRegion, Uniform,
    lattice::{
        manifold::archive::{Archive, Loader},
        materialize::SearchModel,
    },
};
use pixelflow_ir::{LatticeShape, Monoid};
use std::sync::Arc;

#[test]
fn resize_does_not_retarget_an_already_bound_frame() {
    let n = Uniform::new(0.);
    let k = Kernel::over_values(Monoid::SUM, &Kernel::constant(0.), &n.kernel(), |i| {
        Kernel::x().add(i)
    })
    .add(&Kernel::y());
    let mut pool = Archive::default();
    let model = SearchModel::default();
    pool.frame_spans(
        pixelflow_core::lattice::manifold::SpanSource {
            residual: &k,
            params: &[n],
            cache: &pixelflow_core::lattice::manifold::PlaneCache::default(),
            tables: &pixelflow_core::lattice::materialize::Tables::default(),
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
        assert!(linked.buffers.is_empty());
        Arc::try_unwrap(linked.kernel).unwrap_or_else(|_| panic!("fixture unexpectedly shared"))
    });
    let entries = std::sync::Mutex::new(entries.map(Some));
    let resolve = |idx: usize, slots: usize| {
        assert_eq!(slots, 0);
        let mut entries = entries.lock().unwrap();
        let position = entries
            .iter()
            .position(|p| p.as_ref().is_some_and(|k| k.as_bytes() == text[idx]))
            .expect("same machine text");
        entries[position].take().unwrap()
    };
    let rebound = Uniform::new(0.);
    // SAFETY: original manifest, same target, text and ABI checked above.
    let mut reader = unsafe { Loader::new(&layout, &tables, &resolve) };
    let mut plan = reader.spans(&[rebound]);
    reader.finish();
    assert_eq!(plan.count_slots().collect::<Vec<_>>(), [0]);
    assert!(plan.schedule([17, 3], &[]).is_err());
    assert!(plan.schedule([0, 3], &[0.]).is_err());
    assert!(plan.schedule([17, 3], &[2.5]).is_err());
    let mut queue = vec![];
    for (w, h, n) in [
        (129, 7, 0),
        (64, 8, 3),
        (13, 17, 3),
        (65, 6, 7),
        (191, 5, 5),
        (191, 6, 0),
        (1, 1, 1),
        (129, 7, 0),
    ] {
        let program = plan.schedule([w, h], &[n as f32]).unwrap();
        let mut block = program.block();
        block.set(rebound, n as f32).unwrap();
        queue.push((program.with_uniforms(&block), n));
    }
    let first = &queue[0].0;
    let mut sentinel = [-1.];
    let outside = PlaneRegion::rows(1, first.extent()[1] as usize, 1);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            first.collapse_rows(outside, &mut sentinel, 1);
        }))
        .is_err()
    );
    assert_eq!(sentinel, [-1.]);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| first.eval_at(0., 0.))).is_err()
    );
    for (program, n) in queue.into_iter().rev() {
        let [w, h] = program.extent().map(|v| v as usize);
        let pitch = w + 5;
        let mut pixels = vec![-1.; pitch * h];
        program.collapse_rows(PlaneRegion::rows(w, 0, h), &mut pixels, pitch);
        for (y, row) in pixels.chunks_exact(pitch).enumerate() {
            for (x, &v) in row[..w].iter().enumerate() {
                let expected = y as f32 + 0.5 + (0..n).map(|i| (x + i) as f32 + 0.5).sum::<f32>();
                assert_eq!(v, expected, "{x} {y}, n={n}");
            }
            assert!(row[w..].iter().all(|&v| v == -1.));
        }
    }
}

#[test]
fn keep_caller_counts_open_and_close_only_the_captured_bounds() {
    use pixelflow_ir::operations::FoldSchedule;
    use pixelflow_search::runtime::tiles::scheduled_operations;
    let cap = Uniform::new(6.);
    let n = Uniform::new(2.);
    let part = |end: Kernel| {
        Kernel::over_values(Monoid::SUM, &Kernel::constant(0.), &end, |i| {
            Kernel::x().add(i)
        })
    };
    let k = part(cap.kernel()).add(&part(n.kernel()));
    let closed = part(Kernel::constant(6.)).add(&part(n.kernel()));
    let summary = scheduled_operations(k.term(), |d| d.id == n.identity());
    let rows = summary.symbolic(FoldSchedule::Inline).unwrap();
    assert_eq!(rows.parameters(), &[n.identity()]);
    let reference = closed.operations().symbolic(FoldSchedule::Inline).unwrap();
    for value in [0., 2., 9.] {
        let binding = |id| {
            if id == n.identity() {
                Some(value)
            } else {
                None
            }
        };
        assert!(rows.bind(binding).unwrap() == reference.bind(binding).unwrap());
    }
}
