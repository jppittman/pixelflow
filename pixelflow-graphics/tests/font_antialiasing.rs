//! Tests for antialiasing in the font path.
//!
//! Antialiasing is intrinsic to the glyph coverage `Kernel`: coverage is the
//! area of the pixel under ink (`vector/loop_blinn.rs`), so across a straight
//! edge it rises linearly over exactly one pixel of the frame the glyph is
//! built in — the screen, for `Font::glyph_kernel_scaled` at any size. There
//! is no separate hard/AA mode — the old Field-domain "hard step" was a
//! degenerate mode of the retired combinator pipeline.

use pixelflow_core::{Kernel, Lattice, Manifold};
use pixelflow_graphics::fonts::{Contour, Font, Glyph, Outline, Segment, loop_blinn};

const FONT_BYTES: &[u8] = include_bytes!("../assets/DejaVuSansMono-Fallback.ttf");

struct PointSample {
    program: Manifold,
    ux: pixelflow_core::Kernel,
    uy: pixelflow_core::Kernel,
}

impl PointSample {
    fn eval_at(&self, x: f32, y: f32) -> f32 {
        let mut block = self.program.block();
        block.set(&self.ux, x).unwrap();
        block.set(&self.uy, y).unwrap();
        self.program.with_uniforms(&block).eval()
    }
}

/// `glyph`'s coverage, compiled once to be read point by point via explicit
/// `(x, y)` uniforms.
fn pointwise(glyph: &Glyph) -> PointSample {
    let ux = pixelflow_core::Kernel::input(0.0);
    let uy = pixelflow_core::Kernel::input(0.0);
    let shifted = glyph.kernel().at([ux.clone(), uy.clone()]);
    PointSample {
        program: pixelflow_core::Lattice::new([1, 1]).compile(&shifted),
        ux,
        uy,
    }
}

/// Bake `kernel` (derived from `glyph` by a coordinate contramap, so it
/// declares the same piece table) over `lattice`.
fn bake(lattice: Lattice, kernel: &Kernel, glyph: &Glyph) -> Vec<f32> {
    glyph.bake(kernel, lattice).into_buffer()
}

/// Coverage of one closed contour.
fn coverage(segments: Vec<Segment>) -> Glyph {
    loop_blinn::glyph(&Outline {
        contours: vec![Contour::new(segments).expect("test contour must close")],
    })
}

/// A square from (100,100) to (500,500) built from line segments.
fn square_coverage() -> Glyph {
    let corners = [
        [100.0, 100.0],
        [500.0, 100.0],
        [500.0, 500.0],
        [100.0, 500.0],
    ];
    coverage(
        (0..4)
            .map(|i| Segment::Line {
                from: corners[i],
                to: corners[(i + 1) % 4],
            })
            .collect(),
    )
}

/// A dome: quadratic from (0,0) up to the control point (50,100) and back to
/// (100,0), closed by the horizontal chord. The curve's Y-extremum is at
/// (50, 50).
fn dome_coverage() -> Glyph {
    coverage(vec![
        Segment::Quad {
            from: [0.0, 0.0],
            control: [50.0, 100.0],
            to: [100.0, 0.0],
        },
        Segment::Line {
            from: [100.0, 0.0],
            to: [0.0, 0.0],
        },
    ])
}

// =============================================================================
// AA behavior: monotonic ~1px ramp across a straight edge
// =============================================================================

#[test]
fn aa_ramp_across_straight_edge() {
    let smooth = pointwise(&square_coverage());

    // Far from the edge, coverage saturates.
    assert!(smooth.eval_at(98.0, 300.0) < 0.01, "far outside must be 0");
    assert!(smooth.eval_at(102.0, 300.0) > 0.99, "far inside must be 1");

    // On the edge, coverage is one half.
    let mid = smooth.eval_at(100.0, 300.0);
    assert!(
        (mid - 0.5).abs() < 0.05,
        "coverage on the edge should be ~0.5, got {mid}"
    );

    // Across the edge: monotonic, with genuinely intermediate values confined
    // to ~1px around the edge.
    let step = 0.125f32;
    let mut prev = -1.0f32;
    let mut intermediate = 0;
    for i in 0..33 {
        let x = 98.0 + i as f32 * step;
        let c = smooth.eval_at(x, 300.0);
        assert!(c >= prev - 1e-4, "AA ramp must be monotonic at x={x}");
        prev = c;
        if c > 0.05 && c < 0.95 {
            intermediate += 1;
            assert!(
                (x - 100.0).abs() <= 0.75,
                "intermediate coverage {c} outside the 1px band at x={x}"
            );
        }
    }
    assert!(
        intermediate >= 3,
        "expected several intermediate samples across the edge, got {intermediate}"
    );
}

// =============================================================================
// Scale invariance: the ramp is ~1 *screen* pixel wide at any em size
// =============================================================================

/// Measure the width (in screen pixels) of the first left-to-right coverage
/// ramp on the given scanline, by scanning at 1/16px resolution and measuring
/// the contiguous run of intermediate values around the 0.5 crossing.
fn first_ramp_width(glyph: &Glyph, y: f32, x_max: f32) -> f32 {
    const STEP: f32 = 1.0 / 16.0;
    let n = (x_max / STEP) as usize;
    let program = pointwise(glyph);
    let cov: Vec<f32> = (0..n)
        .map(|i| program.eval_at(i as f32 * STEP, y))
        .collect();

    // First 0.5 crossing.
    let crossing = cov
        .windows(2)
        .position(|w| w[0] < 0.5 && w[1] >= 0.5)
        .expect("no coverage edge found on scanline");

    // Contiguous run of intermediate samples containing the crossing.
    let is_mid = |c: f32| c > 0.02 && c < 0.98;
    let mut lo = crossing;
    while lo > 0 && is_mid(cov[lo]) {
        lo -= 1;
    }
    let mut hi = crossing + 1;
    while hi < n - 1 && is_mid(cov[hi]) {
        hi += 1;
    }
    (hi - lo - 1) as f32 * STEP
}

#[test]
fn ramp_width_is_one_screen_pixel_at_any_scale() {
    let font = Font::parse(FONT_BYTES).unwrap();

    let mut widths = Vec::new();
    for size in [16.0f32, 64.0f32] {
        let glyph = font.glyph_kernel_scaled('H', size).unwrap();
        let w = first_ramp_width(&glyph, size * 0.5, size);
        assert!(
            (0.4..=1.6).contains(&w),
            "ramp width should be ~1 screen px at {size}px em, got {w}"
        );
        widths.push(w);
    }

    // The glyph is built in the screen frame at every size, so 4x the glyph
    // scale integrates the same screen pixel.
    let diff = (widths[0] - widths[1]).abs();
    assert!(
        diff <= 0.5,
        "ramp width must not scale with em size: 16px -> {}, 64px -> {}",
        widths[0],
        widths[1]
    );
}

// =============================================================================
// Coverage saturates away from edges
// =============================================================================

#[test]
fn coverage_saturates_far_from_edges() {
    let font = Font::parse(FONT_BYTES).unwrap();
    let size = 32.0f32;
    let glyph = font.glyph_kernel_scaled('H', size).unwrap();

    let n = size as usize;
    let centered = glyph.kernel().at([
        Kernel::x().add(&Kernel::constant(0.5)),
        Kernel::y().add(&Kernel::constant(0.5)),
    ]);
    let buf = bake(Lattice::frame(n, n), &centered, &glyph);
    let cov = |i: usize, j: usize| buf[j * n + i];

    let mut saturated_in = 0;
    for j in 1..n - 1 {
        for i in 1..n - 1 {
            // Where the whole 3x3 neighborhood agrees on inside/outside —
            // i.e. at least one pixel from any edge — coverage must saturate.
            let neighborhood = (-1i32..=1)
                .flat_map(|dj| (-1i32..=1).map(move |di| (di, dj)))
                .map(|(di, dj)| cov((i as i32 + di) as usize, (j as i32 + dj) as usize));
            let (mut all_in, mut all_out) = (true, true);
            for h in neighborhood {
                all_in &= h > 0.5;
                all_out &= h <= 0.5;
            }
            let c = cov(i, j);
            if all_in {
                assert!(c > 0.9, "interior coverage {c} not saturated at ({i},{j})");
                saturated_in += 1;
            }
            if all_out {
                assert!(c < 0.1, "exterior coverage {c} not clear at ({i},{j})");
            }
        }
    }
    assert!(
        saturated_in > 20,
        "'H' at 32px should have a solid interior"
    );
}

// =============================================================================
// Quadratics: finite coverage everywhere, including the tangent point
// =============================================================================

#[test]
fn quad_tangent_point_is_finite() {
    let smooth = pointwise(&dome_coverage());

    // Dense grid over the dome, including the exact Y-extremum row (y = 50,
    // where a scanline solver's discriminant would be 0) and the tangent
    // point (50, 50).
    for j in 0..=120 {
        let y = j as f32 * 0.5;
        for i in 0..=100 {
            let x = i as f32;
            let c = smooth.eval_at(x, y);
            assert!(c.is_finite(), "coverage not finite at ({x},{y}): {c}");
            assert!(
                (-1e-3..=1.0 + 1e-3).contains(&c),
                "coverage out of range at ({x},{y}): {c}"
            );
        }
    }

    // Sanity: the dome interior is actually covered.
    assert!(smooth.eval_at(50.0, 25.0) > 0.99);
}

#[test]
fn quad_heavy_glyph_is_finite_everywhere() {
    let font = Font::parse(FONT_BYTES).unwrap();
    let size = 32.0f32;
    let glyph = font.glyph_kernel_scaled('O', size).unwrap();

    // Sample at half-pixel steps: warp coordinates by 1/2 and bake on the
    // integer grid — texel (i, j) holds coverage at (i/2, j/2).
    let n = size as usize * 2 + 1;
    let half = glyph.kernel().at([
        Kernel::x().mul(&Kernel::constant(0.5)),
        Kernel::y().mul(&Kernel::constant(0.5)),
    ]);
    let buf = bake(Lattice::frame(n, n), &half, &glyph);

    let mut covered = 0;
    for &c in &buf {
        assert!(c.is_finite(), "'O' coverage not finite: {c}");
        assert!(
            (-1e-3..=1.0 + 1e-3).contains(&c),
            "'O' coverage out of range: {c}"
        );
        if c > 0.5 {
            covered += 1;
        }
    }
    assert!(covered > 50, "'O' at 32px should cover many samples");
}
