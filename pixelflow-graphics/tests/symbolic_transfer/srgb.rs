//! Real CPU precision choices. Keep target weights for emission after selection.

use super::{SIZE, Trial, inspect_neon, render, select, strategy};
use pixelflow_compiler::kernel;
use pixelflow_core::{Lattice, Manifold, PlaneRegion, lattice::materialize::platform_frame_model};
use pixelflow_ir::{Kernel, OpKind as O};
use pixelflow_search::{egraph::decision::SearchModel, runtime::resolve_precision};
use std::{hint::black_box, time::Instant};

mod fields {
    use pixelflow_compiler::kernel;
    kernel! {
        pub fn encode() -> Real where abs_error <= 1 / 510 {
            let t = X.clamp(0,1);
            if t <= 0.0031308 { 12.92 * t } else { 1.055 * t.pow(1. / 2.4) - 0.055 }
        }
        pub fn shifted_power() -> Real where abs_error <= 1 / 510 {
            let t = X.clamp(0,1);
            if t <= 0.0031308 { 12.92 * t } else { 1.055 * t.pow(1. / 2.4) - 0.125 }
        }
        pub fn discontinuous() -> Real where abs_error <= 1 / 510 {
            let t = X.clamp(0,1);
            if 0.125 <= t { t.pow(0.25) } else { t * 2. }
        }
    }
}
fn input() -> Kernel {
    let r = kernel!(|| {
        let x = X - 480.;
        let y = Y - 270.;
        (x * x + y * y) * (1. / 262144.)
    });
    fields::encode().at(r, 0.)
}
fn reference(i: usize) -> (f64, bool) {
    let x = (i % 960) as f64 - 479.5;
    let y = (i / 960) as f64 - 269.5;
    let t = ((x * x + y * y) / 262144.).min(1.);
    if t <= 0.0031308 {
        (12.92 * t, true)
    } else {
        (1.055 * t.powf(1. / 2.4) - 0.055, false)
    }
}
fn check(arm: &str, out: &[f32]) {
    let mut peak = 0f64;
    let mut low = 0;
    for (i, &v) in out.iter().enumerate() {
        let (exact, linear) = reference(i);
        low += usize::from(linear);
        assert!(v.is_finite(), "{arm} {i}");
        peak = peak.max((v as f64 - exact).abs());
    }
    eprintln!("ERROR srgb {arm} {peak} {low}");
    assert!(low > 0 && low < out.len());
    assert!(peak <= 1. / 510., "{arm} {peak}");
}
// Counterfactuals only change the price matrix during selection. All
// programs, including the unchanged target model, use the same emitter.
fn prices(arm: &str) -> SearchModel {
    let mut model = platform_frame_model().clone();
    let expensive: &[O] = match arm {
        "direct" => &[O::RawGather, O::Lookup],
        "raw" => &[O::Pow, O::Sqrt],
        "packed" | "compact" => &[O::Pow, O::RawGather],
        "auto" => &[],
        _ => panic!("unknown test arm {arm}"),
    };
    for op in expensive {
        model.costs.set_cost(*op, 10_000);
    }
    if arm == "compact" {
        model = model
            .reweighted([(("calls.materialize", "bytes"), 1_200_000)])
            .unwrap();
    }
    model
}
fn compare(trial: Trial) {
    let name = "srgb";
    let m = platform_frame_model();
    let field = input();
    let mut programs = vec![];
    let mut out = vec![0.; 960 * 540];
    for arm in ["direct", "raw", "auto", "packed", "compact"] {
        let selected = select(&field, &prices(arm));
        let roots = selected
            .root()
            .descendants()
            .filter(|n| n.kind() == O::Sqrt)
            .count();
        let words: Vec<_> = selected.buffer_data().map(|(_, d)| d.len()).collect();
        eprintln!("ARM {name} {arm} {} {roots} {words:?}", strategy(&selected));
        match arm {
            "direct" => assert_eq!(strategy(&selected), "direct"),
            "raw" => assert_eq!((strategy(&selected), roots), ("linear", 0)),
            "packed" | "compact" => assert_eq!(strategy(&selected), "packed"),
            "auto" => assert_eq!(
                selected.root().descendants().any(|n| n.kind() == O::Pow),
                words.is_empty(),
                "auto charged both implementations"
            ),
            _ => unreachable!(),
        }
        let program = Lattice::new(SIZE).compile_pixels(&selected);
        render(&program, &mut out);
        check(arm, &out);
        if matches!(trial, Trial::Measure)
            && pixelflow_codegen::isa::detect() == pixelflow_codegen::isa::Isa::Neon
        {
            inspect_neon(&selected, name, arm);
        }
        programs.push((arm, program));
    }
    if matches!(trial, Trial::Verify) {
        return;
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
#[test]
fn srgb_choices() {
    compare(Trial::Verify)
}
#[test]
#[ignore = "single worker interleaved native renders"]
fn srgb_bench() {
    compare(Trial::Measure);
    scenes(Trial::Measure);
}

#[test]
fn two_warps_share_a_curve_but_a_different_bias_has_its_own_samples() {
    let curve = fields::encode().by_ref();
    // Distinct arguments keep the power nodes independent. Only the
    // lookup recipes for the first two calls should be shared.
    let a = kernel!(|| (X + Y) * (1. / 2048.));
    let b = kernel!(|| (X + 2. * Y) * (1. / 2048.));
    let c = kernel!(|| (2. * X + Y) * (1. / 2048.));
    let two = curve.at(a, 0.).add(&curve.at(b, 0.));
    let three = two.add(&fields::shifted_power().by_ref().at(c, 0.));
    let model = prices("compact");
    let shared = select(&two, &model);
    assert_eq!(shared.buffer_data().count(), 1);
    let selected = select(&three, &model);
    assert!(
        !selected
            .root()
            .descendants()
            .any(|n| n.op() == Some(O::Pow))
    );
    let tables: Vec<_> = selected.buffer_data().map(|(_, t)| t).collect();
    assert_eq!(tables.len(), 2);
    assert_eq!(tables[0].len(), tables[1].len());
    assert!(
        tables[0]
            .iter()
            .zip(tables[1].iter())
            .any(|(a, b)| a.to_bits() != b.to_bits())
    );
}

#[test]
fn the_original_guard_decides_at_a_jump() {
    let ramp = kernel!(|| (X - 0.5) * (1. / 512.));
    let field = fields::discontinuous().at(ramp, 0.);
    for arm in ["direct", "packed"] {
        let selected = select(&field, &prices(arm));
        assert_eq!(strategy(&selected), arm);
        let mut out = vec![0.; 960 * 540];
        render(&Lattice::new(SIZE).compile_pixels(&selected), &mut out);
        for (i, &actual) in out[..960].iter().enumerate() {
            let t = (i as f64 / 512.).min(1.);
            let exact = if t < 0.125 { 2. * t } else { t.powf(0.25) };
            assert!(
                (actual as f64 - exact).abs() <= 1. / 510.,
                "{arm} at t={t}: {actual}"
            );
        }
    }
}

#[test]
fn ordinary_cpu_scene_uses_the_selected_representation() {
    scenes(Trial::Verify);
}

fn render_color(program: &Manifold, out: &mut [u32]) {
    let rows = program.preferred_band_rows();
    for y in (0..540).step_by(rows) {
        program.collapse_int_rows(
            PlaneRegion::rows(960, y, rows.min(540 - y)),
            &mut out[960 * y..],
            960,
        );
    }
}
fn scenes(trial: Trial) {
    use pixelflow_core::lattice::{
        manifold::archive::{Archive, Loader},
        materialize::configured_frame_model,
    };
    use pixelflow_graphics::{
        colors::Rgba,
        render::{
            Pixel,
            color::PlatformPixel,
            scene::{SceneLattice, cpu_scene_kernel},
        },
        unit::Unit,
    };
    let field = input();
    let m = platform_frame_model();
    let mut out = vec![0u32; 960 * 540];
    let [r, _, b, a] = PlatformPixel::packed_shifts().unwrap();
    let scenes = ["direct", "auto"].map(|arm| {
        // Remove the obligation by resolving the direct implementation
        // before scene planning. Keep the same stock target for both.
        let source = if arm == "direct" {
            resolve_precision(&field, SIZE, m).unwrap()
        } else {
            field.clone()
        };
        let color = Rgba::new(Unit::clamp(source), 0., 1., 1.);
        let scene = Lattice::new(SIZE).compile_scene(&color, []).unwrap();
        let mut archive = Archive::default();
        let _layout = scene.archive(&mut archive);
        let (data, code) = archive.finish();
        assert!(!code.is_empty());
        let tables = Loader::tables(&data);
        let sizes: Vec<_> = tables.iter().map(|a| a.len()).collect();
        eprintln!("SCENE srgb {arm} tables={sizes:?}");
        let kernel = cpu_scene_kernel(&color);
        let configured = configured_frame_model(kernel.term());
        let frame = configured
            .as_ref()
            .unwrap_or(m)
            .focused("frame", kernel.term());
        let expected = select(&kernel, &frame);
        assert_eq!(
            tables.len(),
            expected.buffer_data().count(),
            "scene lost or duplicated a selected table"
        );
        // Packed captures carry arbitrary bytes, including NaN bit patterns.
        for (stored, (_, chosen)) in tables.iter().zip(expected.buffer_data()) {
            assert!(
                stored
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(chosen.iter().map(|x| x.to_bits())),
                "archived transfer differs from the chosen capture"
            );
        }
        let program = scene.variants().next().unwrap().0;
        render_color(program, &mut out);
        for (i, &pixel) in out.iter().enumerate() {
            assert_eq!(pixel & !(255 << r), (255 << b) | (255 << a));
            let expected = (reference(i).0 * 255.) as u8;
            let actual = (pixel >> r) as u8;
            assert!(
                actual.abs_diff(expected) <= 1,
                "{i}: {expected} vs {actual}"
            );
        }
        (arm, scene)
    });
    if matches!(trial, Trial::Measure) {
        let mut times = vec![];
        for block in 0..144 {
            for j in 0..2 {
                let (arm, scene) = &scenes[(block + j) % 2];
                let program = scene.variants().next().unwrap().0;
                let t = Instant::now();
                render_color(program, black_box(&mut out));
                let ns = t.elapsed().as_nanos();
                black_box(&out);
                if block >= 24 {
                    times.push((arm, block - 24, ns));
                }
            }
        }
        for (arm, block, ns) in times {
            eprintln!("TIME scene {arm} {block} {ns}");
        }
    }
}
