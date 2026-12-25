//! Fit two competing allocator rows from terminal timings of single-definition
//! forks. Keep the selected DAG, every other priority and the target fixed.
//! Evaluation replays the fitted rows without a callback on disjoint shaders.
//! Pass an optional timing shuffle seed. Arms are stock / forced for training,
//! stock / fitted / always eager for evaluation. Times are ns per output.
#[path = "support/lattice_fixtures.rs"]
mod fixtures;

use pixelflow_codegen::platform_search_model;
use pixelflow_ir::LatticeShape;
use pixelflow_pipeline::{
    collapse_bench::{corpus, tier},
    decision_credit::gradient_times_four,
    global_refinement::ProductionBaseline,
    jit_bench::{
        BenchSession,
        lattice::{AllocationScore, LatticeTiming},
    },
};
use pixelflow_search::egraph::decision::{SearchModel, Site, allocation::definition};
use serde_json::json;

const N: usize = definition::COLUMNS.len();
type Input = [u128; N];
type Gradient = [i128; N];

/// Every definition pair is a binary decision before liveness analysis.
/// The two arms must still name the same ordered definitions and inputs.
fn choices(log: &[AllocationScore]) -> Vec<(u64, Input, bool)> {
    let mut iter = log
        .iter()
        .filter(|r| matches!(r.site, Site::Rematerialize(_) | Site::Materialize(_)));
    let mut out = Vec::new();
    while let Some(a) = iter.next() {
        let Site::Rematerialize(v) = a.site else {
            panic!("expected defer price")
        };
        let b = iter.next().expect("missing eager price");
        assert_eq!(b.site, Site::Materialize(v));
        assert_eq!(a.columns, definition::COLUMNS);
        assert_eq!(a.columns, b.columns);
        assert_eq!(a.inputs, b.inputs);
        let deferred = a.priority.expect("defer priority") <= b.priority.expect("eager priority");
        out.push((
            v,
            a.inputs.as_ref().try_into().expect("definition shape"),
            deferred,
        ));
    }
    out
}

fn eager_at(value: u64) -> SearchModel {
    platform_search_model().clone().with_scheduler(move |rows| {
        if rows[0].site == Site::Rematerialize(value) {
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[1].site, Site::Materialize(value));
            return vec![1, 0];
        }
        rows.iter().map(|r| r.score).collect()
    })
}

fn ticks(ns: f64) -> u64 {
    let fs = (ns * 1e6).round();
    assert!(
        fs.is_finite() && fs >= 1. && fs < u64::MAX as f64,
        "invalid timing"
    );
    fs as u64
}
fn record(t: &LatticeTiming) -> serde_json::Value {
    json!({"ns":t.summarize(..).0,"iqr":t.summarize(..).1,
        "first_ns":t.summarize(..24).0,"second_ns":t.summarize(24..).0,
        "samples_ns":t.samples.iter().map(|s|s.get()).collect::<Vec<_>>(),
        "stack_ops":t.traffic.dynamic_memory_ops(),"vector_peak":t.traffic.peak_vector,
        "same_as":t.identical_to,"changed_outputs":t.num.changed_outputs})
}

/// One projected descent step from zero on two rows with opposite gradients.
/// Rescale once across all columns, preserving nonnegative integer prices.
fn fit(sum: Gradient) -> SearchModel {
    let scale = sum
        .map(i128::unsigned_abs)
        .into_iter()
        .max()
        .expect("no columns");
    assert_ne!(scale, 0, "no usable terminal gradient");
    let magnitude = sum.map(|g| {
        u32::try_from(
            g.unsigned_abs()
                .checked_mul(u128::from(u32::MAX))
                .expect("gradient rescaling overflow")
                / scale,
        )
        .expect("normalized gradient")
    });
    let mut fitted = platform_search_model().clone();
    fitted.allocation.rematerialize = definition::Weights::from_row(std::array::from_fn(|k| {
        if sum[k] < 0 { magnitude[k] } else { 0 }
    }));
    fitted.allocation.materialize = definition::Weights::from_row(std::array::from_fn(|k| {
        if sum[k] > 0 { magnitude[k] } else { 0 }
    }));
    fitted
}

fn main() {
    let mut session = BenchSession::new();
    let stock = platform_search_model();
    assert_eq!(stock.allocation.rematerialize, definition::Weights::ZERO);
    assert_eq!(stock.allocation.materialize, definition::Weights::ZERO);
    let mut sum = [0_i128; N];
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let initial_seed: u64 = match args.as_slice() {
        [] => 671,
        [seed] => seed.parse().expect("expected a u64 shuffle seed"),
        _ => panic!("usage: definition_credit [shuffle_seed]"),
    };
    let mut seed = initial_seed;
    let mut eager = stock.allocation;
    eager.rematerialize.fixed = 1;
    for case in corpus::synthetic() {
        let shape = LatticeShape::new(case.extent);
        let preview = session
            .interleave_allocations(
                case.arena.term(case.root),
                [stock.allocation],
                pixelflow_pipeline::jit_bench::lattice::Trial {
                    shape,
                    seed,
                    rounds: 4,
                },
            )
            .expect("definition discovery");
        let base = choices(&preview.scores[0]);
        let count = base.len().min(4);
        println!(
            "{}",
            json!({"stage":"eligible","kernel":case.name,"sites":base.len(),"forks":count})
        );
        // Stratify by position only. No timing or allocator feature selects a site.
        for i in 0..count {
            let index = (2 * i + 1) * base.len() / (2 * count);
            let (v, x, deferred) = base[index];
            assert!(deferred);
            seed = seed.checked_add(1).expect("seed overflow");
            let pair = session
                .interleave_schedules(
                    case.arena.term(case.root),
                    [stock.clone(), eager_at(v)],
                    pixelflow_pipeline::jit_bench::lattice::Trial {
                        shape,
                        seed,
                        rounds: 48,
                    },
                )
                .expect("single-definition fork");
            assert_eq!(choices(&pair.scores[0]), base);
            let mut expected = base.clone();
            expected[index].2 = false;
            assert_eq!(
                choices(&pair.scores[1]),
                expected,
                "intervention changed other definition choices"
            );
            let [a, b] = pair.run.timings.as_slice() else {
                panic!("two arms required")
            };
            let g = if b.identical_to == 0 {
                None
            } else {
                // 4 dE[T]/dw_defer. The eager row receives its negative.
                let g = gradient_times_four([x, [0; N]], [a, b].map(|t| ticks(t.summarize(..).0)));
                for (total, value) in sum.iter_mut().zip(g) {
                    *total = total.checked_add(value).expect("gradient sum overflow");
                }
                Some(g)
            };
            println!(
                "{}",
                json!({"stage":"train","reps":pair.run.reps,"seed":seed,"kernel":case.name,"value":v,"input":x,
                "defer_gradient_x4":g,"arms":[record(a),record(b)]})
            );
        }
    }
    let fitted = fit(sum);
    println!(
        "{}",
        json!({"stage":"fit","seed":initial_seed,"target":tier(),"columns":definition::COLUMNS,"defer_gradient_x4":sum,
        "rematerialize":fitted.allocation.rematerialize.row(),"materialize":fitted.allocation.materialize.row()})
    );
    for (name, _, k) in fixtures::evaluation() {
        let shape = LatticeShape::new([64, 64]);
        let p = ProductionBaseline::measure(k.term(), shape).expect("extract shader");
        let (a, r) =
            pixelflow_ir::passes::lower_dwrt_owned(&p.arena, p.root).expect("lower derivatives");
        seed = seed.checked_add(1).expect("seed overflow");
        let pair = session
            .interleave_allocations(
                a.term(r),
                [stock.allocation, fitted.allocation, eager],
                pixelflow_pipeline::jit_bench::lattice::Trial {
                    shape,
                    seed,
                    rounds: 48,
                },
            )
            .expect("held out");
        let [base, trial, always] = [0, 1, 2].map(|i| choices(&pair.scores[i]));
        assert_eq!(always.len(), base.len());
        for ((id, x, defer), (v, y, defer_eager)) in base.iter().zip(&always) {
            assert_eq!((id, x), (v, y));
            assert!(*defer && !*defer_eager, "invalid fixed policy");
        }
        if trial == always || trial == base {
            let index = if trial == base { 0 } else { 1 };
            let matching = if trial == base { 1 } else { 2 };
            assert_eq!(
                pair.run.timings[matching].identical_to, pair.run.timings[index].identical_to,
                "same commitments changed emitted image"
            );
        }
        assert_eq!(base.len(), trial.len());
        let mut flips = 0;
        for ((v, x, defer), (u, y, action)) in base.iter().zip(&trial) {
            assert_eq!((v, x), (u, y));
            flips += usize::from(defer != action);
        }
        println!(
            "{}",
            json!({"stage":"test","reps":pair.run.reps,"seed":seed,"kernel":name,"sites":base.len(),"flips":flips,
            "arms":pair.run.timings.iter().map(record).collect::<Vec<_>>()})
        );
    }
}

#[test]
fn projected_descent_assigns_cost_to_the_slower_action() {
    let x = definition::Inputs {
        fixed: 1,
        reads: 3,
        ..Default::default()
    };
    let measured = gradient_times_four([x.row(), [0; N]], [23, 9]);
    assert!(!fit(measured).defer_definition(0, x));
    assert!(fit(measured.map(|g| -g)).defer_definition(0, x));
}
