//! Same compiled program across several pixel footprints.
#[path = "common/exact_area.rs"]
#[expect(dead_code, reason = "this test uses a subset of the shared reference")]
mod exact_area;
use pixelflow_core::{Kernel, Lattice, Manifold, PlaneRegion, Uniform};
use pixelflow_graphics::fonts::{Affine, Contour, Font, Outline, Segment, loop_blinn};
use pixelflow_graphics::{
    fonts::{FontPrograms, GlyphRows},
    space::Space,
};
use std::time::Instant;

const N: usize = 64;
fn letter() -> Outline {
    let font = Font::parse(include_bytes!("../assets/DejaVuSansMono-Fallback.ttf")).unwrap();
    font.outline_scaled_by_id(font.cmap_lookup('B').unwrap(), 40.)
        .unwrap()
        .translated([-10., -20.])
}
// The quadratic gem setting from Vesper's vector portrait, centered.
fn pendant() -> Outline {
    let a = [0., -15.];
    let b = [0., 15.];
    Outline {
        contours: vec![
            Contour::new(vec![
                Segment::Quad {
                    from: a,
                    control: [-15.25, 0.25],
                    to: b,
                },
                Segment::Quad {
                    from: b,
                    control: [15.75, 0.],
                    to: a,
                },
            ])
            .unwrap(),
        ],
    }
}
fn coords([a, b, c, d]: [Kernel; 4]) -> [Kernel; 2] {
    let x = Kernel::x().sub(&Kernel::constant(32.));
    let y = Kernel::y().sub(&Kernel::constant(32.));
    [a.mul(&x).add(&b.mul(&y)), c.mul(&x).add(&d.mul(&y))]
}
fn placed(path: &Outline, [a, b, c, d]: [f32; 4]) -> Outline {
    let det = a * d - b * c;
    path.transformed(Affine([d / det, -b / det, -c / det, a / det, 32., 32.]))
}
fn render(m: &Manifold, out: &mut [f32]) {
    m.collapse_rows(PlaneRegion::rows(N, 0, N), out, N);
}
fn compile(k: &Kernel) -> Manifold {
    Manifold::compile(k, [N as u32; 2])
}
const ROTATE: [f32; 4] = [0.48, 0.36, -0.36, 0.48];
fn max_error(path: &Outline, output: &[f32]) -> f64 {
    let pieces = exact_area::pieces(path, |p| p.map(f64::from));
    let reference = exact_area::signed_area(
        &pieces,
        exact_area::Grid {
            width: N,
            height: N,
        },
    );
    output
        .iter()
        .zip(reference)
        .map(|(&v, r)| {
            assert!(v.is_finite());
            (f64::from(v) - exact_area::coverage(r)).abs()
        })
        .fold(0., f64::max)
}
#[test]
fn rebind_affine_without_recompiling() {
    for path in [pendant(), letter()] {
        let params = ROTATE.map(Uniform::new);
        let uv = coords(params.map(|p| p.kernel()));
        let program = compile(&loop_blinn::coverage_at(&path, uv.each_ref()));
        let mut block = program.block();
        let mut out = vec![0.; N * N];
        for pose in [
            [1., 0., 0., 1.],
            ROTATE,
            [0., 1., -1., 0.],
            [-1., 0.2, 0.4, 0.75],
            [2., 0., 0., 2.],
            [0.5, 0., 0., 0.5],
        ] {
            for (param, v) in params.into_iter().zip(pose) {
                block.set(param, v).unwrap();
            }
            render(&program.with_uniforms(&block), &mut out);
            let err = max_error(&placed(&path, pose), &out);
            eprintln!("{pose:?} max {err:.6}");
            assert!(err < 0.0011, "{pose:?}: {err}");
        }
    }
}
#[test]
fn through_joint_and_zoom() {
    let path = pendant();
    let angle = Uniform::new(0.);
    // The reciprocal zoom, computed once in scalar f32. Dividing by the zoom
    // per sample costs a `Recip` estimate, about 12 bits on AVX2 (~14 on
    // AVX-512), and at zoom 0.4 that alone is a 0.0047 coverage error on
    // AVX2. That is the tier's precision, not this program's.
    let inverse_zoom = Uniform::new(1.);
    let origin = [Kernel::constant(32.), Kernel::constant(32.)];
    let [x, y] = [Kernel::x(), Kernel::y()];
    let joint = Space::root([&x, &y], origin, [0., 0.], Kernel::constant(0.))
        .joint([0., 0.], angle.kernel());
    let [u, v] = joint.local().map(|coord| coord.mul(&inverse_zoom.kernel()));
    let program = compile(&loop_blinn::coverage_at(&path, [&u, &v]));
    let mut block = program.block();
    let mut pixels = vec![0.; N * N];
    for i in 0..32 {
        let radians = i as f32 * 0.21;
        let z = 0.4 + i as f32 * 0.05;
        block.set(angle, radians).unwrap();
        block.set(inverse_zoom, z.recip()).unwrap();
        render(&program.with_uniforms(&block), &mut pixels);
        let (s, c) = radians.sin_cos();
        let err = max_error(&placed(&path, [c / z, s / z, -s / z, c / z]), &pixels);
        assert!(err < 0.0011, "pose {i} error {err}");
    }
}

fn median_us(mut draw: impl FnMut()) -> f64 {
    let mut samples = Vec::new();
    for _ in 0..31 {
        let t = Instant::now();
        for _ in 0..10 {
            draw();
        }
        samples.push(t.elapsed().as_secs_f64() * 1e5);
    }
    samples.sort_by(f64::total_cmp);
    samples[15]
}
#[test]
#[ignore = "release timing, one CPU thread"]
fn compare() {
    for path in [pendant(), letter()] {
        let uv = coords(ROTATE.map(|v| Uniform::new(v).kernel()));
        let screen = placed(&path, ROTATE);
        let centers = [Kernel::x(), Kernel::y()].map(|p| p.add(&Kernel::constant(0.5)));
        let centered = |o: &Outline| loop_blinn::glyph(o).kernel().at(&centers[0], &centers[1]);
        let tile = Lattice::frame(N, N)
            .bake(&centered(&path.translated([32., 32.])))
            .bilinear()
            .kernel();
        let [u, v] = &uv;
        let hires = Lattice::frame(4 * N, 4 * N)
            .bake(&centered(
                &path.transformed(Affine([4., 0., 0., 4., 128., 128.])),
            ))
            .bilinear()
            .kernel();
        let index = |p: &Kernel| p.mul(&Kernel::constant(4.)).add(&Kernel::constant(127.5));
        let mut fonts = FontPrograms::new([N as u32; 2]);
        let draw = || GlyphRows::of(&placed(&path, ROTATE));
        let start = Instant::now();
        let pixels = fonts.draw(&draw()).into_buffer();
        let first = start.elapsed();
        let time = median_us(|| {
            std::hint::black_box(fonts.draw(&draw()));
        });
        eprintln!(
            "{} edges FontPrograms incl. placement+output: compile+first {first:?}, median {time:.2} us, max {:.6}",
            path.segments().count(),
            max_error(&screen, &pixels)
        );
        for (name, k) in [
            ("fixed", loop_blinn::glyph(&screen).kernel()),
            ("plain warp", loop_blinn::glyph(&path).kernel().at(u, v)),
            (
                "bilinear",
                tile.at(
                    u.add(&Kernel::constant(31.5)),
                    v.add(&Kernel::constant(31.5)),
                ),
            ),
            ("4x tile", hires.at(index(u), index(v))),
            ("footprint", loop_blinn::coverage_at(&path, uv.each_ref())),
        ] {
            let mut out = vec![0.; N * N];
            let start = Instant::now();
            let program = compile(&k);
            render(&program, &mut out);
            let first = start.elapsed();
            let time = median_us(|| {
                render(&program, &mut out);
                std::hint::black_box(&out);
            });
            eprintln!(
                "{} edges {name}: compile+first {first:?}, median {time:.2} us, max {:.6}",
                path.segments().count(),
                max_error(&screen, &out)
            );
        }
    }
}
