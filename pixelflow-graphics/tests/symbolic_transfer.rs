//! Real CPU precision choices. Keep target weights for emission after selection.
#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]

use pixelflow_compiler::kernel;
use pixelflow_core::{Lattice, Manifold, PlaneRegion, lattice::materialize::platform_frame_model};
use pixelflow_ir::{Kernel, OpKind as O};
use pixelflow_search::{
    egraph::decision::SearchModel,
    runtime::{resolve_frame_precision, resolve_precision, tiles::FramePrices},
};
use std::{hint::black_box, time::Instant};
const SIZE: [u32; 2] = [960, 540];
#[path = "symbolic_transfer/srgb.rs"]
mod srgb;

mod fields {
    use pixelflow_compiler::kernel;
    kernel! {
        pub fn sine() -> Real where abs_error <= 1 / 510 {
            X.clamp(0,1).sin()
        }
        pub fn decay() -> Real where abs_error <= 1 / 510 {
            (-X.clamp(0,1)).exp()
        }
        pub fn wave() -> Real where abs_error <= 1 / 510 {
            (-X.clamp(0,1).sin()).exp()
        }
    }
}
fn kernels() -> Vec<(&'static str, Kernel, Kernel)> {
    let r = kernel!(|| {
        let x = X - 480.;
        let y = Y - 270.;
        (x * x + y * y) * (1. / 262144.)
    });
    let t = r.clamp(&Kernel::constant(0.), &Kernel::constant(1.));
    vec![
        ("sin", fields::sine().at(r.clone(), 0.), t.sin()),
        ("exp", fields::decay().at(r.clone(), 0.), t.neg().exp()),
        (
            "wave",
            fields::wave().at(r.clone(), 0.),
            t.sin().neg().exp(),
        ),
        (
            "cubic",
            pixelflow_graphics::unit::Unit::smooth_coverage(r).into_kernel(),
            t.mul(&t)
                .mul(&Kernel::constant(3.).sub(&t.mul(&Kernel::constant(2.)))),
        ),
    ]
}

fn render(p: &Manifold, out: &mut [f32]) {
    let rows = p.preferred_band_rows();
    for y in (0..540).step_by(rows) {
        p.collapse_rows(
            PlaneRegion::rows(960, y, rows.min(540 - y)),
            &mut out[y * 960..],
            960,
        );
    }
}
fn select(field: &Kernel, model: &SearchModel) -> Kernel {
    resolve_frame_precision(
        field,
        FramePrices {
            extent: SIZE,
            frames: std::num::NonZeroU32::MIN,
            model,
        },
    )
    .unwrap()
}
fn strategy(k: &Kernel) -> &'static str {
    let mut decls = k.buffer_data();
    let Some(_) = decls.next() else {
        return "direct";
    };
    assert!(decls.next().is_none());
    if k.root().descendants().any(|n| n.kind() == O::Lookup) {
        "packed"
    } else if k
        .root()
        .descendants()
        .filter(|n| n.kind() == O::Gather)
        .count()
        == 1
    {
        "nearest"
    } else {
        "linear"
    }
}
// Repricing only isolates contenders. It never changes native codegen.
fn control(arm: &str) -> SearchModel {
    // A single signed price on the selector -> shuffle edge suffices
    // to isolate the packed alternative, even against a cheap cubic.
    if arm == "packed" {
        use pixelflow_search::runtime::interactions::encode;
        return platform_frame_model()
            .clone()
            .with_interactions([(encode((O::IAdd, O::Lookup, 2)), -255)].into());
    }
    let bytes = if arm == "linear" { 1_200_000 } else { 1 };
    let mut m = platform_frame_model()
        .clone()
        .reweighted([(("calls.materialize", "bytes"), bytes)])
        .unwrap();
    for op in [O::MulAdd, O::Sub, O::Mul, O::IMax] {
        m.costs.set_cost(op, 12_000);
    }
    m.costs.set_cost(O::Sar, 350);
    m.costs.set_cost(O::Lookup, 1_000_000);
    m
}
fn check(name: &str, arm: &str, out: &[f32]) {
    let mut peak = 0f64;
    for (i, &v) in out.iter().enumerate() {
        let x = (i % 960) as f64 - 479.5;
        let y = (i / 960) as f64 - 269.5;
        let t = ((x * x + y * y) / 262144.).min(1.);
        let exact = match name {
            "sin" => t.sin(),
            "exp" => (-t).exp(),
            "wave" => (-t.sin()).exp(),
            "cubic" => t * t * (3. - 2. * t),
            _ => unreachable!(),
        };
        assert!(v.is_finite());
        peak = peak.max((f64::from(v) - exact).abs());
    }
    eprintln!("ERROR {name} {arm} {peak}");
    if arm != "stock" {
        assert!(peak <= 1. / 510., "{name} {arm} {peak}");
    }
}
// Interpret instruction words only for the emitting backend under test.
fn inspect_neon(selected: &Kernel, name: &str, arm: &str) {
    for h in [8, 4] {
        let linked = pixelflow_codegen::jit_cache::FrameImages::new(None)
            .rows(selected, pixelflow_ir::LatticeShape::new([960, h]))
            .unwrap();
        let code = linked.kernel.as_bytes();
        let mut counts = [0u32; 4];
        let (words, tail) = code.as_chunks::<4>();
        assert!(tail.is_empty(), "partial NEON instruction");
        for &word in words {
            let w = u32::from_le_bytes(word);
            if (w & 0xbfe0_9c00) == 0x0e00_0000 {
                counts[((w >> 13) & 3) as usize] += 1;
            }
        }
        eprintln!("NEON {name} {arm} {h} bytes={} TBL={counts:?}", code.len());
        if strategy(selected) == "packed" {
            assert!(counts[0] > 0);
        }
    }
}

enum Trial {
    Verify,
    Measure,
}

fn compare(trial: Trial) {
    let m = platform_frame_model();
    for (name, field, stock) in kernels() {
        let auto = select(&field, m);
        let winner = strategy(&auto);
        eprintln!("AUTO {name} {winner}");
        let mut programs = Vec::new();
        let mut out = vec![0.; 960 * 540];
        let mut gathered = Vec::new();
        let mut expected = vec![];
        for arm in ["auto", "direct", "stock", "nearest", "linear", "packed"] {
            let selected = match arm {
                "auto" => auto.clone(),
                "stock" => stock.clone(),
                "direct" => resolve_precision(&field, SIZE, m).unwrap(),
                _ => select(&field, &control(arm)),
            };
            let actual = strategy(&selected);
            let words: Vec<_> = selected.buffer_data().map(|(_, data)| data.len()).collect();
            eprintln!("ARM {name} {arm} {actual} {words:?}");
            match arm {
                "auto" => assert_eq!(actual, winner),
                "stock" => assert_eq!(actual, "direct"),
                _ => assert_eq!(actual, arm, "wrong control for {name}"),
            }
            let program = Lattice::new(SIZE).compile_pixels(&selected);
            render(&program, &mut out);
            check(name, arm, &out);
            if arm == "auto" {
                expected = out.clone();
            } else if arm == winner {
                assert_eq!(out, expected, "auto result differs: {name}");
            }
            if arm == "linear" {
                gathered = out.clone();
            }
            if arm == "packed" {
                assert_eq!(out, gathered, "byte routing changed the interpolated value");
            }
            if matches!(trial, Trial::Measure)
                && pixelflow_codegen::isa::detect() == pixelflow_codegen::isa::Isa::Neon
            {
                inspect_neon(&selected, name, arm);
            }
            programs.push((arm, program));
        }
        if matches!(trial, Trial::Verify) {
            continue;
        }
        for pass in 0..32 {
            for j in 0..2 {
                let tables = (pass + j) % 2 == 0;
                let t = Instant::now();
                let chosen = if tables {
                    select(&field, m)
                } else {
                    resolve_precision(&field, SIZE, m).unwrap()
                };
                let ns = t.elapsed().as_nanos();
                black_box(chosen);
                eprintln!("PREP {name} {tables} {pass} {ns}");
            }
        }
        let mut times = Vec::new();
        for block in 0..144 {
            for k in 0..programs.len() {
                let j = if block % 2 == 0 {
                    k
                } else {
                    programs.len() - 1 - k
                };
                let (arm, program) = &programs[(j + block / 2) % programs.len()];
                let t = Instant::now();
                render(program, black_box(&mut out));
                let ns = t.elapsed().as_nanos();
                black_box(&out);
                if block >= 24 {
                    times.push((arm, block - 24, ns));
                }
            }
        }
        for (arm, block, ns) in times {
            eprintln!("TIME {name} {arm} {block} {ns}");
        }
    }
}
#[test]
fn symbolic_choices() {
    compare(Trial::Verify)
}
#[test]
#[ignore = "single-thread native row timing"]
fn symbolic_bench() {
    compare(Trial::Measure)
}

#[test]
fn value_precision_cannot_choose_an_implementation_of_a_derivative() {
    use pixelflow_search::runtime::OptimizationError;
    let m = platform_frame_model();
    let field = fields::sine();
    let prices = FramePrices {
        extent: SIZE,
        frames: std::num::NonZeroU32::MIN,
        model: m,
    };
    for d in [field.dx(), field.by_ref().dx()] {
        let mut row = pixelflow_search::runtime::RowSearch::new(
            d.term(),
            pixelflow_ir::LatticeShape::new(SIZE),
        );
        for error in [
            resolve_frame_precision(&d, prices).err(),
            resolve_precision(&d, SIZE, m).err(),
            row.extract(None).err(),
        ] {
            assert_eq!(
                error,
                Some(OptimizationError::Derivative(
                    "a value error contract does not bound its derivative"
                ))
            );
        }
    }
    // Floor's derivative does not ask for the derivative of its input.
    // The ordinary sibling still gets the full choice of representations.
    let step = field.by_ref().floor().dx();
    let zero = select(&step, m);
    assert!(matches!(
        zero.root().get(),
        pixelflow_ir::ExprData::Const(pixelflow_ir::Lit::Real(0.))
    ));
    let sibling = select(&field.add(&step), &control("nearest"));
    assert_eq!(strategy(&sibling), "nearest");
}
