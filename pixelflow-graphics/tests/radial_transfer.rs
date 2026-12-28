//! Exercise the actual scene and native row image, including the chosen table.
use pixelflow_compiler::kernel;
use pixelflow_core::{
    Lattice, PlaneRegion,
    lattice::{
        manifold::archive::{Archive, Loader},
        materialize::platform_frame_model,
    },
};
use pixelflow_graphics::{
    colors::Rgba,
    render::scene::{CpuField, CpuScene, SceneLattice},
    unit::Unit,
};
use pixelflow_ir::OpKind as O;
use pixelflow_search::egraph::decision::SearchModel;
const SHAPE: [u32; 2] = [960, 540];

fn radial() -> Unit {
    let t = kernel!(|| {
        let x = X - 480.;
        let y = Y - 270.;
        (x * x + y * y) * (1. / 262144.)
    });
    Unit::smooth_coverage(t)
}
fn color() -> Rgba {
    Rgba::new(radial(), 0., 1., 1.)
}
// Sensitivity controls only. Penalize direct arithmetic, then change
// only the byte price to prefer the smaller of the two tables.
fn policy(bytes: u32) -> SearchModel {
    let mut model = platform_frame_model()
        .clone()
        .reweighted([(("calls.materialize", "bytes"), bytes)])
        .unwrap();
    for op in [O::Sub, O::Mul, O::MulAdd] {
        model.costs.set_cost(op, 10_000);
    }
    for op in [O::IMul, O::Sar] {
        model.costs.set_cost(op, 500);
    }
    model
}
fn compile(model: Option<&SearchModel>) -> CpuScene<0> {
    let field = color();
    let lattice = Lattice::new(SHAPE);
    if let Some(m) = model {
        CpuScene::compile_with_search(
            &lattice,
            CpuField {
                color: &field,
                params: [],
                sampling: None,
            },
            m,
        )
        .unwrap()
    } else {
        lattice.compile_scene(&field, []).unwrap()
    }
}
fn entries(scene: &CpuScene<0>) -> Vec<usize> {
    let mut archive = Archive::default();
    let _layout = scene.archive(&mut archive);
    let (data, code) = archive.finish();
    assert!(!code.is_empty());
    Loader::tables(&data).iter().map(|a| a.len()).collect()
}
fn render(p: &pixelflow_core::Manifold, out: &mut [u32]) {
    let rows = p.preferred_band_rows();
    for y in (0..540).step_by(rows) {
        p.collapse_int_rows(
            PlaneRegion::rows(960, y, rows.min(540 - y)),
            &mut out[960 * y..],
            960,
        );
    }
}

// Reprice the representation alone. Every settled winner is passed to the
// SAME target for code generation, without the test prices or a second LUT choice.
fn select(field: &pixelflow_ir::Kernel, model: &SearchModel) -> pixelflow_ir::Kernel {
    use pixelflow_search::runtime::{resolve_frame_precision, tiles::FramePrices};
    resolve_frame_precision(
        field,
        FramePrices {
            extent: SHAPE,
            frames: std::num::NonZeroU32::MIN,
            model,
        },
    )
    .unwrap()
}

fn programs() -> [pixelflow_core::Manifold; 3] {
    use pixelflow_graphics::render::scene::cpu_scene_kernel;
    let field = cpu_scene_kernel(&color());
    let expensive = platform_frame_model()
        .clone()
        .reweighted([(("calls.materialize", "read"), 1_000_000)])
        .unwrap();
    [(&expensive, 0), (&policy(1), 389), (&policy(600_000), 21)].map(|(model, size)| {
        let selected = select(&field, model);
        let data: Vec<_> = selected.buffer_data().map(|(_, t)| t.len()).collect();
        if size == 0 {
            assert!(data.is_empty())
        } else {
            assert_eq!(data, [size])
        }
        Lattice::new(SHAPE).compile_pixels(&selected)
    })
}

fn check(out: &[u32]) {
    use pixelflow_graphics::render::{Pixel, color::PlatformPixel};
    let [r, _, b, a] = PlatformPixel::packed_shifts().unwrap();
    let span = 1i128 << 20;
    for (i, &pixel) in out.iter().enumerate() {
        let x = 2 * (i % 960) as i128 - 959;
        let y = 2 * (i / 960) as i128 - 539;
        let d = (x * x + y * y).min(span);
        let expected = (255 * d * d * (3 * span - 2 * d) / (span * span * span)) as u8;
        assert_eq!(pixel & !(255 << r), (255 << b) | (255 << a));
        let actual = (pixel >> r) as u8;
        assert!(
            actual.abs_diff(expected) <= 1,
            "pixel {i}: {actual} vs {expected}"
        );
    }
}

#[test]
fn radial_choices() {
    let mut out = vec![0; 960 * 540];
    for (name, m) in [
        ("auto", None),
        ("nearest", Some(policy(1))),
        ("linear", Some(policy(600_000))),
    ] {
        let s = compile(m.as_ref());
        let data = entries(&s);
        eprintln!("RADIAL {name} tables={data:?}");
        if m.is_some() {
            assert_eq!(data, [if name == "nearest" { 389 } else { 21 }]);
        }
        render(s.variants().next().unwrap().0, &mut out);
        check(&out);
    }
    for p in programs() {
        render(&p, &mut out);
        check(&out);
    }
}

#[test]
#[ignore = "native warm serial pixel-band timing"]
fn radial_bench() {
    use std::{hint::black_box, time::Instant};
    let names = ["direct", "nearest", "linear"];
    let programs = programs();
    let mut out = vec![0; 960 * 540];
    for p in &programs {
        render(p, &mut out);
        check(&out);
    }
    let orders = [
        [0, 1, 2],
        [2, 1, 0],
        [1, 2, 0],
        [0, 2, 1],
        [2, 0, 1],
        [1, 0, 2],
    ];
    let mut times = vec![];
    for block in 0..216 {
        for i in orders[block % orders.len()] {
            let start = Instant::now();
            render(&programs[i], black_box(&mut out));
            let ns = start.elapsed().as_nanos();
            black_box(&out);
            if block >= 24 {
                times.push((block - 24, i, ns));
            }
        }
    }
    for (block, i, ns) in times {
        eprintln!("RADIAL_NS {block} {} {ns}", names[i]);
    }
}

#[test]
fn native_radial_tables_satisfy_the_unpacked_coverage_bound() {
    let source = radial().into_kernel();
    for (bytes, size) in [(1, 389), (600_000, 21)] {
        let selected = select(&source, &policy(bytes));
        let data: Vec<_> = selected.buffer_data().map(|(_, a)| a.len()).collect();
        assert_eq!(data, [size]);
        let program = Lattice::new(SHAPE).compile_pixels(&selected);
        let mut out = vec![0.; 960 * 540];
        let rows = program.preferred_band_rows();
        for y in (0..540).step_by(rows) {
            program.collapse_rows(
                PlaneRegion::rows(960, y, rows.min(540 - y)),
                &mut out[y * 960..],
                960,
            );
        }
        let m = 1_i128 << 20;
        let scale = m * m * m;
        let mut max = 0;
        for (i, x) in out.iter().copied().enumerate() {
            assert!((0.0..=1.0).contains(&x));
            let units = x * 16384.;
            assert_eq!(units.fract(), 0.);
            let dx = 2 * (i % 960) as i128 - 959;
            let dy = 2 * (i / 960) as i128 - 539;
            let d = (dx * dx + dy * dy).min(m);
            let error = ((units as i128) * (scale >> 14) - d * d * (3 * m - 2 * d)).abs();
            assert!(
                510 * error <= scale,
                "coverage pixel {i} exceeds the declared bound, table {size}"
            );
            max = max.max(error);
        }
        eprintln!(
            "RADIAL entries={size} max_error={max}/{scale} ({} channel levels)",
            max as f64 * 255. / scale as f64
        );
    }
}

#[test]
fn two_warped_calls_share_immutable_codes_across_live_arguments() {
    use pixelflow_core::Uniform;
    use pixelflow_ir::Kernel;
    let shift = Uniform::new(0.);
    let curve = Unit::smooth_coverage(Kernel::x()).into_kernel().by_ref();
    let input = Kernel::x().mul(&Kernel::constant(1. / 1024.));
    let pair = curve
        .at(input.clone(), 0.)
        .add(&curve.at(input.add(&shift.kernel()), 0.));
    let selected = select(&pair, &policy(1));
    let tables: Vec<_> = selected.buffer_data().map(|(_, v)| v.len()).collect();
    assert_eq!(tables, [389]);
    let program = Lattice::new(SHAPE).compile_pixels(&selected);
    let mut args = program.block();
    args.set(shift, 0.).unwrap();
    let a = program.with_uniforms(&args);
    args.set(shift, 0.25).unwrap();
    let b = program.with_uniforms(&args);
    let sample = |p: &pixelflow_core::Manifold| {
        let rows = p.preferred_band_rows();
        let mut out = vec![0.; 960 * rows];
        p.collapse_rows(PlaneRegion::rows(960, 0, rows), &mut out, 960);
        out[256]
    };
    let before = sample(&a);
    let after = sample(&b);
    assert!(after > before + 0.3);
    assert_eq!(sample(&a), before);
}
