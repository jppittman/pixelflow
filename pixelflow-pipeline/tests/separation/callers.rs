//! Run this after the independent expression proof. The normal compiler
//! may optimize both measured implementations after discovery is complete.
use pixelflow_core::{
    Kernel as K, Lattice, PlaneRegion,
    lattice::materialize::{COLUMNS, CacheModel, Plan},
};
use pixelflow_search::math::separation as jet;

use std::{hint::black_box, num::NonZeroU32, time::Instant};

const SIZE: [u32; 2] = [960, 540];

/// The X coordinate the calls are made at.
#[derive(Clone, Copy, PartialEq)]
enum CallX {
    Shared,
    Distinct,
}

fn field(f: &K, n: usize, call_x: CallX) -> K {
    let k = f.by_ref();
    let x = K::x().sub(&K::constant(480.)).mul(&K::constant(0.003));
    let y = K::y().sub(&K::constant(270.));
    (0..n)
        .map(|j| {
            let i = j as f32;
            let u = if call_x == CallX::Shared || j == 0 {
                x.clone()
            } else {
                x.add(&K::constant(i * 0.03))
            };
            let v = y
                .mul(&K::constant(0.003 + i * 0.00008))
                .add(&K::constant(i * 0.01));
            k.at(&u, &v)
        })
        .reduce(|l, r| l.add(&r))
        .expect("at least one call")
}

#[test]
#[ignore = "measure alternating full-frame traversals in release mode"]
fn sharing() {
    let model = {
        let mut m = CacheModel::default();
        // Fixed trial coefficient. The ordinary production margin remains
        // unchanged. Admission and scoring use the very same matrix.
        m.materialize.x_reads = 50;
        m
    };
    let source = K::x().add(&K::y()).sin().by_ref();
    let proof = jet::discover(&source, jet::LIMITS).expect("obtain separated alternative");
    assert_eq!(proof.u.len() + proof.v.len() + proof.basis.len(), 6);
    assert_eq!(proof.anchor, proof.inverse);
    assert_eq!(proof.rows, (2, 0));
    let [w, h] = SIZE.map(|v| v as usize);
    let grid = Lattice::new(SIZE);
    println!("MATRIX\t{:?}", model);
    println!(
        "FEATURES\tshared\tsites\tvariant\ttotal\t{}\tcost\tbytes",
        COLUMNS.join("\t")
    );
    for (call_x, n) in [
        (CallX::Shared, 1),
        (CallX::Shared, 2),
        (CallX::Shared, 4),
        (CallX::Shared, 8),
        (CallX::Shared, 16),
        (CallX::Distinct, 2),
        (CallX::Distinct, 4),
        (CallX::Distinct, 8),
    ] {
        let shared = call_x == CallX::Shared;
        let direct = field(&source, n, call_x);
        let split = field(&proof.reconstructed, n, call_x);
        let build = |variant: &str, k: &K| {
            let start = Instant::now();
            let plan = Plan::for_frames(k, NonZeroU32::MIN, model);
            let estimate = plan.estimate(SIZE);
            let input = estimate.inputs;
            let cost = estimate.cost;
            let total = input.residual + input.removed;
            let prices = model.score(input);
            assert_eq!(
                cost,
                if estimate.count == 0 {
                    prices.direct
                } else {
                    prices.materialize
                }
            );
            let (field, decisions) = plan.deferred_pixels(SIZE);
            let cache = decisions.prepare();
            let out = grid.compile(&field).with_cache(&cache);
            let micros = start.elapsed().as_micros();
            let samples = cache.samples().1;
            assert_eq!(samples as u128, input.stores);
            if variant == "factored" {
                assert_eq!(
                    samples,
                    2 * w * if shared { 1 } else { n },
                    "reuse only the matching X coordinates"
                );
            } else {
                assert_eq!(samples, 0);
            }
            println!(
                "FEATURE\t{shared}\t{n}\t{variant}\t{total}\t{}\t{cost}\t{}",
                input.row().map(|x| x.to_string()).join("\t"),
                samples * 4
            );
            (out, micros, cost)
        };
        let programs = [build("direct", &direct), build("factored", &split)];
        let selected = if programs[1].2 < programs[0].2 { 1 } else { 0 };
        println!("SELECTED\t{shared}\t{n}\t{selected}");
        assert_eq!(selected == 1, shared && n > 1, "trial decision changed");
        let mut buffers = [(); 2].map(|_| vec![f32::NAN; w * h]);
        let mut elapsed = [(); 2].map(|_| vec![]);
        for round in 0..36 {
            for j in [0, 1] {
                let i = (round + j) % 2;
                let start = Instant::now();
                programs[i]
                    .0
                    .collapse_rows(PlaneRegion::rows(w, 0, h), &mut buffers[i], w);
                let us = start.elapsed().as_secs_f64() * 1e6;
                black_box(&buffers[i]);
                if round >= 4 {
                    elapsed[i].push(us);
                }
            }
        }
        let max = buffers[0]
            .iter()
            .zip(&buffers[1])
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0f32, f32::max);
        let [d, f] = elapsed.map(|mut times| {
            times.sort_by(f64::total_cmp);
            (times[15] + times[16]) * 0.5
        });
        println!(
            "SHARE\t{shared}\t{n}\t{}\t{}\t{}\t{}\t{d:.2}\t{f:.2}\t{:.3}\t{max:.9}",
            programs[0].1,
            programs[1].1,
            programs[0].2,
            programs[1].2,
            d / f
        );
    }
}
