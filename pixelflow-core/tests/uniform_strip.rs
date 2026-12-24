//! Two real compiled entries and a bind-time comparison. This isolated
//! experiment offers both schedules deliberately so timing has a control.
use pixelflow_core::{DiscreteParam, Kernel as K, Manifold, Monoid, PlaneRegion, Uniform};
use pixelflow_ir::{OpKind, Variance, operations::UniformLoopError};
use pixelflow_search::{
    egraph::CostModel,
    runtime::{
        saturation_cache_stats,
        tiles::{
            cache_cost::DecisionMatrix,
            uniform_strip::{Comparison, Refusal, Route},
        },
    },
};
use std::{hint::black_box, sync::Arc, time::Instant};

fn example_prices() -> (CostModel, DecisionMatrix) {
    // Only this test supplies the illustrative hardware coefficients.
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
    (costs, model)
}

fn producer(n: Uniform) -> K {
    K::over_values(Monoid::SUM, &K::constant(0.), &n.kernel(), |i| {
        K::x().sub(i).abs()
    })
    .neg()
}
fn combine(column: &K) -> K {
    column.mul(&K::y())
}

fn activity() -> (u64, usize, u64, u64) {
    let sat = saturation_cache_stats();
    let jit = pixelflow_codegen::jit_cache::stats();
    (sat.hits, sat.misses, jit.hits as u64, jit.misses as u64)
}

#[test]
fn residual_predicate_matches_full_scores_under_repricing() {
    use pixelflow_search::runtime::tiles::cache_cost::Inputs;
    let (prices, mut model) = example_prices();
    let bound = Uniform::new(0.);
    let field = producer(bound);
    for direct in [0, 1, 3] {
        model.direct.residual = direct;
        model.materialize.residual = direct;
        for removed in [0, 1, 2, 4] {
            model.materialize.removed = removed;
            for setup in [0, 2, 300] {
                model.materialize.planes = setup;
                let comparison =
                    Comparison::compile(&field, bound, [8, 3], &prices, &model).unwrap();
                for n in 0..100u128 {
                    let steps = 1 + 2 * n;
                    let scores = model.score(Inputs {
                        removed: 24 * steps,
                        residual: 43,
                        stores: 8,
                        bytes: 32,
                        x_reads: 24,
                        planes: 1,
                        producer: 8 * steps,
                        ..Inputs::default()
                    });
                    let route = if scores.direct > scores.materialize {
                        Route::Strip
                    } else {
                        Route::Direct
                    };
                    assert_eq!(comparison.select(n as f32), route);
                }
            }
        }
    }
}

#[test]
fn bind_switches_only_the_selected_entry() {
    exercise(Coverage::Smoke);
}

#[test]
#[ignore = "fit and measure fresh bindings on an otherwise idle machine"]
fn fit_and_hold_out() {
    exercise(Coverage::Sweep);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Coverage {
    /// The decisions and one differential check.
    Smoke,
    /// Also fit the prices and hold a set out.
    Sweep,
}

fn exercise(coverage: Coverage) {
    let (hardware, weights) = example_prices();
    let n = Uniform::new(0.);
    let sum = producer(n);
    assert_eq!(sum.root().variance(), Variance::X);
    let size = [8, 3];
    let [w, h] = size.map(|x| x as usize);
    let decision =
        Comparison::compile(&sum, n, size, &hardware, &weights).expect("specialize comparison");
    assert_eq!(decision.coefficients(), [16, 32, 0, 80]);
    assert!(decision.can_win());
    assert!(
        !Comparison::compile(&sum, n, [8, 1], &hardware, &weights)
            .expect("one row")
            .can_win()
    );
    assert_eq!(
        Comparison::compile(&sum, Uniform::new(0.), size, &hardware, &weights),
        Err(Refusal::Bound(UniformLoopError::Range))
    );
    let nested = K::sum_over(2, |i| sum.add(i));
    assert_eq!(
        Comparison::compile(&nested, n, size, &hardware, &weights),
        Err(Refusal::Bound(UniformLoopError::FoldCount))
    );
    assert_eq!(
        Comparison::compile(&sum, n, [0, 1], &hardware, &weights),
        Err(Refusal::Extent)
    );
    let mut changed = weights;
    changed.materialize.x_reads = 5;
    assert_eq!(
        Comparison::compile(&sum, n, size, &hardware, &changed)
            .unwrap()
            .select(3.),
        Route::Direct
    );
    let mut combine_cost = hardware.clone();
    combine_cost.set_cost(OpKind::Add, 3);
    let with_combine =
        Comparison::compile(&sum, n, size, &combine_cost, &weights).expect("nonzero combine");

    let mut excessive = weights;
    excessive.materialize.producer = 1;
    excessive.materialize.residual = u32::MAX;
    excessive.direct.residual = u32::MAX;
    let mut costly = hardware.clone();
    costly.set_cost(OpKind::Abs, usize::MAX);
    assert_eq!(
        Comparison::compile(&sum, n, [1 << 24; 2], &costly, &excessive),
        Err(Refusal::Overflow)
    );
    let original = combine(&sum);
    // Independent expression check. Restriction to the strip loses no input,
    // and substituting the actual X coordinate reconstructs the same DAG.
    let restored = combine(&sum.at(K::x(), K::constant(0.5))).linked();
    let a = original.term().canonical();
    let b = restored.term().canonical();
    assert_eq!(a.key, b.key);
    assert_eq!(a.uniforms, b.uniforms);
    assert_eq!(a.buffers, b.buffers);
    let param = DiscreteParam::new([size[0], 1]);
    let reconstruct = combine(&param.nearest());
    let started = Instant::now();
    let direct = Manifold::compile(&original, size);
    let direct_time = started.elapsed();
    let started = Instant::now();
    let fill = Manifold::compile(&sum, [size[0], 1]);
    let consume = Manifold::compile(&reconstruct, size);
    let strip_time = started.elapsed();
    let mut full_args = direct.block();
    let mut fill_args = fill.block();
    let mut buffer = Arc::new(vec![f32::NAN; w]);
    let mut counts = [0usize; 3];
    let mut evaluate = |route: Route, value: f32, out: &mut [f32]| {
        match route {
            Route::InvalidBound | Route::Direct => {
                counts[0] += 1;
                full_args.set(n, value).expect("direct N");
                direct
                    .with_uniforms(&full_args)
                    .collapse_rows(PlaneRegion::rows(w, 0, h), out, w);
            }
            Route::Strip => {
                counts[1] += 1;
                fill_args.set(n, value).expect("strip N");
                let cells =
                    Arc::get_mut(&mut buffer).expect("the previous binding must release its strip");
                fill.with_uniforms(&fill_args)
                    .collapse_rows(PlaneRegion::rows(w, 0, 1), cells, w);
                counts[2] += 1;
                consume
                    .with_inputs(&[param.snapshot(Arc::clone(&buffer))])
                    .collapse_rows(PlaneRegion::rows(w, 0, h), out, w);
            }
        }
        counts
    };
    let snapshot = activity();
    println!(
        "COMPILED\t{:?}\t{} N + {} > {}\tdirect_ns={}\tstrip_ns={}",
        decision.coefficients(),
        decision.coefficients()[1],
        decision.coefficients()[0],
        decision.coefficients()[3],
        direct_time.as_nanos(),
        strip_time.as_nanos()
    );
    let mut actual = vec![f32::NAN; w * h];
    let mut expected = vec![f32::NAN; w * h];
    let mut counter = [0; 3];
    for value in (0u32..100).chain([3, 0, 2, 3, 2, 0, 7]) {
        let v = value as f32;
        let step = 1 + u128::from(value) * 2;
        let source = 24 * step;
        let table = 8 * (step + 1) + 24 * 3;
        let route = decision.select(v);
        assert_eq!(
            route,
            if table < source {
                Route::Strip
            } else {
                Route::Direct
            }
        );
        let other = step + 3 * u128::from(value.saturating_sub(1));
        assert_eq!(
            with_combine.select(v),
            if 8 * (other + 1) + 24 * 3 < 24 * other {
                Route::Strip
            } else {
                Route::Direct
            }
        );
        if value <= 3 {
            println!("BIND\t{value}\t{source}\t{table}\t{route:?}");
        }
        let after = evaluate(route, v, &mut actual);
        let ran = std::array::from_fn::<_, 3, _>(|i| after[i] - counter[i]);
        assert_eq!(
            ran,
            if route == Route::Strip {
                [0, 1, 1]
            } else {
                [1, 0, 0]
            }
        );
        counter = after;
        for j in 0..h {
            for i in 0..w {
                let x = i as f32 + 0.5;
                let y = j as f32 + 0.5;
                expected[j * w + i] = -(0..value).map(|q| (x - q as f32).abs()).sum::<f32>() * y;
            }
        }
        assert_eq!(actual, expected);
    }
    for v in [-1., 2.5, f32::NAN, f32::INFINITY, 16_777_218.] {
        let route = decision.select(v);
        assert_eq!(route, Route::InvalidBound);
        if !v.is_finite() {
            // Binding now rejects these values before either entry can run.
            assert!(direct.block().set(n, v).is_err());
            continue;
        }
        let after = evaluate(route, v, &mut actual);
        assert_eq!(after, [counter[0] + 1, counter[1], counter[2]]);
        assert!(actual.iter().all(|v| v.is_nan()));
        counter = after;
    }
    assert_eq!(activity(), snapshot);
    println!(
        "ENTRIES\tdirect={}\tfill={}\tconsume={}",
        counter[0], counter[1], counter[2]
    );
    const RUNS: usize = 8192;
    let start = Instant::now();
    for i in 0..(RUNS * 32) {
        black_box(decision.select(black_box((i % 16) as f32)));
    }
    println!(
        "PREDICATE_NS\t{:.3}",
        start.elapsed().as_nanos() as f64 / (RUNS * 32) as f64
    );
    for v in [0., 2., 3., 16., 99.] {
        let mut timings: [Vec<f64>; 3] = [vec![], vec![], vec![]];
        for round in 0..7 {
            for offset in 0..3 {
                let k = (round + offset) % 3;
                let start = Instant::now();
                for _ in 0..RUNS {
                    let mode = match k {
                        0 => Route::Direct,
                        1 => Route::Strip,
                        2 => decision.select(black_box(v)),
                        _ => unreachable!(),
                    };
                    black_box(evaluate(mode, v, &mut actual));
                    black_box(&actual);
                }
                timings[k].push(start.elapsed().as_nanos() as f64 / RUNS as f64);
            }
        }
        let [d, s, p] = timings.map(|mut x| {
            x.sort_by(f64::total_cmp);
            x[3]
        });
        println!("BIND_TIME_NS\t{v}\t{d:.1}\t{s:.1}\t{p:.1}");
    }

    if coverage == Coverage::Sweep {
        // Price the startup of a strip as a single per-plane coefficient.
        // Split by N, never by timing replicate. Controls execute only
        // outside a dispatched call.
        let mut measure = |n: u32, choices: &[Option<Comparison>]| {
            let mut samples = vec![Vec::new(); choices.len()];
            const TRIALS: usize = 1536;
            for round in 0..7 {
                for offset in 0..choices.len() {
                    let k = (round + offset) % choices.len();
                    let t = Instant::now();
                    for _ in 0..TRIALS {
                        let entry = match choices[k] {
                            None if k == 0 => Route::Direct,
                            None if k == 1 => Route::Strip,
                            Some(policy) => policy.select(black_box(n as f32)),
                            None => panic!("missing comparison"),
                        };
                        black_box(evaluate(entry, n as f32, &mut actual));
                        black_box(&actual);
                    }
                    samples[k].push(t.elapsed().as_nanos() as f64 / TRIALS as f64);
                }
            }
            samples
                .into_iter()
                .map(|mut s| {
                    s.sort_by(f64::total_cmp);
                    s[3]
                })
                .collect::<Vec<_>>()
        };
        let mut rows = Vec::new();
        for n in (0..100u32).step_by(4) {
            let ns = measure(n, &[None, None]);
            rows.push((f64::from(n), ns[0] - ns[1]));
            println!("TRAIN\t{n}\t{:.3}\t{:.3}", ns[0], ns[1]);
        }
        let len = rows.len() as f64;
        let mean_x = rows.iter().map(|r| r.0).sum::<f64>() / len;
        let mean_y = rows.iter().map(|r| r.1).sum::<f64>() / len;
        let slope = rows
            .iter()
            .map(|(x, y)| (x - mean_x) * (y - mean_y))
            .sum::<f64>()
            / rows.iter().map(|(x, _)| (x - mean_x).powi(2)).sum::<f64>();
        let intercept = mean_y - slope * mean_x;
        if !slope.is_finite() || slope <= 0.0 {
            panic!("no finite increasing savings from strip reuse");
        }
        let [fixed, step, combine, threshold] = decision.coefficients();
        assert_eq!(combine, 0, "this fit models an affine saving");
        let price = (fixed as f64 - step as f64 * intercept / slope - threshold as f64)
            .round()
            .max(0.);
        assert!(
            price.is_finite() && price <= f64::from(u32::MAX),
            "unrepresentable setup price"
        );
        let mut fit = weights;
        fit.materialize.planes = price as u32;
        let trained = Comparison::compile(&sum, n, size, &hardware, &fit).expect("fitted model");
        println!(
            "FIT\t{slope}\t{intercept}\t{}\t{:?}",
            fit.materialize.planes,
            trained.coefficients()
        );
        for j in 0..100u32 {
            // A permutation spreads N across time within each run.
            let i = (37 * j) % 100;
            if i % 4 == 0 {
                continue;
            }
            let ns = measure(i, &[None, None, Some(decision), Some(trained)]);
            let route = trained.select(i as f32);
            let bc = 1 + 2 * u128::from(i);
            let mincost = 8 * (bc + 1) + 24 * 3 + u128::from(fit.materialize.planes);
            assert_eq!(
                route,
                if mincost < 24 * bc {
                    Route::Strip
                } else {
                    Route::Direct
                }
            );
            println!(
                "HELD\t{i}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:?}\t{route:?}",
                ns[0],
                ns[1],
                ns[2],
                ns[3],
                decision.select(i as f32)
            );
        }
    }

    println!("ACTIVITY\tbefore={snapshot:?}\tafter={:?}", activity());
    assert_eq!(
        activity(),
        snapshot,
        "a bind touched the optimizer or code cache"
    );
}
