use super::*;
use crate::ir::Kernel;
use crate::lattice::manifold::Manifold;

const PARTIAL_TAIL: usize = 17;

/// Sample the closed field at a point.
fn sample_bound(kernel: &Kernel, x: f32, y: f32) -> f32 {
    Lattice::eval_at(kernel, x, y)
}

// The kernels the tabulation tests bake. Written as `Kernel` arithmetic —
// the arena the compiler consumes — because `Lattice::bake` is the only
// evaluation entry: there is nothing here for a hand-written `Manifold` to
// be handed to.

/// `X + Y`.
fn x_plus_y() -> Kernel {
    Kernel::x().add(&Kernel::y())
}

/// `X`, for the 1D shapes.
fn x_only() -> Kernel {
    Kernel::x()
}

/// `10·Y + X` — each axis readable in one digit of the result, so a
/// transposed or dropped axis in the buffer layout is visible in the value.
fn y_times_10() -> Kernel {
    Kernel::y().mul(&Kernel::constant(10.0)).add(&Kernel::x())
}

// ---- Scanline: a row-range collapse ----

#[test]
fn scanline_is_x_only_at_a_fixed_row() {
    // X + Y at row 5: every sample reads its own column plus the fixed row.
    let discrete = Lattice::scanline(&x_plus_y(), 8, 5);
    assert_eq!(discrete.width(), 8);
    assert_eq!(discrete.height(), 1);
    for x in 0..8 {
        let want = x as f32 + 5.0;
        assert!(
            (discrete.buffer()[x] - want).abs() < 1e-5,
            "x={x}: expected {want}, got {}",
            discrete.buffer()[x]
        );
    }
}

#[test]
fn an_empty_scanline_is_a_zero_width_buffer() {
    let discrete = Lattice::scanline(&x_plus_y(), 0, 5);
    assert_eq!(discrete.buffer().len(), 0);
    assert_eq!(discrete.width(), 0);
}

// ---- eval_at = a single value, not a domain ----

#[test]
fn eval_at_is_a_single_value() {
    // X + Y = 3 + 4 = 7
    let got = Lattice::eval_at(&x_plus_y(), 3.0, 4.0);
    assert!((got - 7.0).abs() < 1e-5, "expected 7.0, got {got}");
}

// ---- DiscreteManifold round-trip ----

#[test]
fn discrete_manifold_round_trip() {
    // Bake X + Y over a small grid, then read the buffer back as a manifold.
    let lattice = Lattice::frame(8, 4);
    let discrete = lattice.bake(&x_plus_y());

    assert_eq!(discrete.width(), 8);
    assert_eq!(discrete.height(), 4);
    assert_eq!(discrete.buffer().len(), 32);

    // Check known values: buffer[y * width + x] should equal x + y.
    for y in 0..4 {
        for x in 0..8 {
            let expected = (x + y) as f32;
            let actual = discrete.buffer()[y * 8 + x];
            assert!(
                (actual - expected).abs() < 1e-5,
                "at ({}, {}): expected {}, got {}",
                x,
                y,
                expected,
                actual,
            );
        }
    }

    // Now read the DiscreteManifold back by coordinate — the other half of
    // `index(collapse(f)) = f`. Querying at (2.0, 1.0) returns
    // buffer[1*8 + 2] = 3.0.
    let got = sample_bound(&discrete.kernel(), 2.0, 1.0);
    assert!((got - 3.0).abs() < 1e-5, "expected 3.0, got {got}");
}

/// **The law, with no side condition.** `index(collapse(f)) = f` at *every*
/// index of a two-axis lattice, for a kernel that reads both axes and is not
/// affine in either.
///
/// It used to need one: a lattice carried an origin, so `collapse(f)(i)` was
/// `f(origin + i)` and the equation only held when `index` knew the origin
/// too. A lattice is an extent, full stop — `Lattice::origin` is gone — so
/// the law is what this asserts directly rather than up to a shift.
///
/// Up to rounding, and not to bits: the two sides are two *compilations* of
/// one expression — a 13x7 frame, and a single-point evaluation whose
/// coordinates fold to constants — so each is extracted against its own set
/// of shared subterms and associates its arithmetic differently. That
/// last-bit freedom is what "Floating point at the edges" reserves, and it
/// is not what this test is for: a real break of the law (an index off by
/// one, a lost origin, a dropped axis) moves a sample by orders of
/// magnitude, not by a few units in the last place.
#[test]
fn index_of_collapse_is_the_kernel_everywhere() {
    /// Units in the last place the two extractions may differ by. Measured
    /// at 3 across this kernel's 91 samples; a real law break is nowhere
    /// near it.
    const LAW_ULPS: i64 = 8;

    // sin(X) · (Y + 2) + X·Y: reads both axes, and no rewrite can turn it
    // into something the buffer could reproduce by accident.
    let k = Kernel::x()
        .sin()
        .mul(&Kernel::y().add(&Kernel::constant(2.0)))
        .add(&Kernel::x().mul(&Kernel::y()));

    let lattice = Lattice::frame(13, 7);
    let collapsed = lattice.bake(&k);
    // `index` is the gather the collapsed buffer composes as a kernel.
    let index = collapsed.kernel();

    for i in 0..lattice.len() {
        let (x, y) = ((i % 13) as f32, (i / 13) as f32);
        // The left-hand side: the buffer read back at the index.
        let indexed = sample_bound(&index, x, y);
        // The right-hand side: the kernel itself, at the same point.
        let direct = Lattice::eval_at(&k, x, y);
        // A sign flip puts the two bit patterns astronomically far apart, so
        // this distance refuses one as loudly as it refuses a wrong value.
        let ulps = (i64::from(indexed.to_bits()) - i64::from(direct.to_bits())).abs();
        assert!(
            ulps <= LAW_ULPS,
            "index(collapse(f)) != f at index {i} = ({x}, {y}): \
             {indexed} vs {direct} ({ulps} ulp)"
        );
    }
}

// ---- Tail handling (a width that is not a multiple of the batch) ----

#[test]
fn frame_bake_non_aligned_width() {
    // Width that's not a multiple of the batch.
    let width = PARTIAL_TAIL;
    let lattice = Lattice::frame(width, 2);
    let discrete = lattice.bake(&x_only());

    assert_eq!(discrete.buffer().len(), width * 2);

    // Each pixel at (x, y) should have value x.
    for y in 0..2 {
        for x in 0..width {
            let expected = x as f32;
            let actual = discrete.buffer()[y * width + x];
            assert!(
                (actual - expected).abs() < 1e-5,
                "at ({}, {}): expected {}, got {}",
                x,
                y,
                expected,
                actual,
            );
        }
    }
}

// ---- DiscreteManifold clamp behavior ----

#[test]
fn discrete_manifold_clamp_oob_coords() {
    let buffer = alloc::vec![10.0, 20.0, 30.0, 40.0];
    let dm = DiscreteManifold::new(buffer, 2, 2);
    // Layout: (0,0)=10, (1,0)=20, (0,1)=30, (1,1)=40

    let read = dm.kernel();

    // Negative coords should clamp to 0.
    let got = sample_bound(&read, -5.0, -5.0);
    assert!(
        (got - 10.0).abs() < 1e-5,
        "expected 10.0 (clamped to 0,0), got {got}"
    );

    // Coords beyond max should clamp.
    let got = sample_bound(&read, 100.0, 100.0);
    assert!(
        (got - 40.0).abs() < 1e-5,
        "expected 40.0 (clamped to 1,1), got {got}"
    );
}

#[test]
#[should_panic(expected = "does not match dimensions")]
fn discrete_manifold_size_mismatch() {
    let _manifold = DiscreteManifold::new(alloc::vec![1.0, 2.0, 3.0], 2, 2);
}

// ---- Constructor shapes ----

#[test]
fn constructor_shapes() {
    let f = Lattice::frame(1920, 1080);
    assert_eq!(f.extent, [1920, 1080]);

    let i = Lattice::index(132);
    assert_eq!(i.extent, [132, 1]);

    let m = Lattice::index2(64, 32);
    assert_eq!(m.extent, [64, 32]);
}

// ---- Empty lattice ----

#[test]
fn frame_zero_dimensions() {
    let lattice = Lattice::frame(0, 0);
    assert!(lattice.is_empty());
    assert_eq!(lattice.len(), 0);

    // Baking over an empty lattice produces an empty discrete manifold.
    let discrete = lattice.bake(&Kernel::constant(42.0));
    assert_eq!(discrete.buffer().len(), 0);
    assert_eq!(discrete.width(), 0);
    assert_eq!(discrete.height(), 0);
}

/// An open input needs a snapshot before any read.
#[test]
#[should_panic(expected = "missing discrete arguments")]
fn baking_with_a_missing_discrete_argument_is_refused() {
    let dataless = crate::DiscreteParam::new([2, 2]).nearest();
    let _refused = Lattice::frame(2, 2).bake(&dataless);
}

/// The other half of the pair above: a kernel built from
/// [`DiscreteManifold::kernel`] carries its own buffer, so `Lattice::bake` —
/// which binds nothing itself — still succeeds, reading the data the kernel
/// seeded rather than a caller-supplied binding.
#[test]
fn a_kernel_carrying_its_own_buffer_bakes_with_no_explicit_binding() {
    let texture = DiscreteManifold::new(alloc::vec![1.0, 2.0, 3.0, 4.0], 2, 2);
    let baked = Lattice::frame(2, 2).bake(&texture.kernel());
    assert_eq!(baked.buffer(), &[1.0, 2.0, 3.0, 4.0]);
}

// ---- Index-space lattices (feature/tensor indexing) ----

#[test]
fn index_bake_identity() {
    let lattice = Lattice::index(4);
    let result = lattice.bake(&x_only());
    assert_eq!(result.width(), 4);
    assert_eq!(result.height(), 1);
    let buf = result.buffer();
    assert!((buf[0] - 0.0).abs() < 1e-6);
    assert!((buf[1] - 1.0).abs() < 1e-6);
    assert!((buf[2] - 2.0).abs() < 1e-6);
    assert!((buf[3] - 3.0).abs() < 1e-6);
}

#[test]
fn sum_over_an_index_domain() {
    // Sum of [0,1,2,3] = 6. The reduction is a binder inside the kernel, so
    // the lattice that tabulates it is a single point.
    let k = Kernel::sum_over(4, |i| i.clone());
    let result = Lattice::eval_at(&k, 0.0, 0.0);
    assert!((result - 6.0).abs() < 1e-5, "expected 6.0, got {result}");
}

#[test]
fn index2_bake_xy_sum() {
    // 3x2 lattice (width=3, height=2). Values = X + Y.
    // Row 0 (Y=0): [0,1,2]. Row 1 (Y=1): [1,2,3].
    let lattice = Lattice::index2(3, 2);
    let result = lattice.bake(&x_plus_y());
    assert_eq!(result.width(), 3);
    assert_eq!(result.height(), 2);
    let buf = result.buffer();
    // Row-major: [y=0,x=0],[y=0,x=1],[y=0,x=2],[y=1,x=0],[y=1,x=1],[y=1,x=2]
    assert!((buf[0] - 0.0).abs() < 1e-6); // x=0, y=0
    assert!((buf[1] - 1.0).abs() < 1e-6); // x=1, y=0
    assert!((buf[2] - 2.0).abs() < 1e-6); // x=2, y=0
    assert!((buf[3] - 1.0).abs() < 1e-6); // x=0, y=1
    assert!((buf[4] - 2.0).abs() < 1e-6); // x=1, y=1
    assert!((buf[5] - 3.0).abs() < 1e-6); // x=2, y=1
}

#[test]
fn nested_sums_over_two_index_domains() {
    // Sum over a 3x2 domain of (i + j) = 0+1+2 + 1+2+3 = 9. Two binders, so
    // the inner index is contracted before the outer fold sees it.
    let k = Kernel::sum_over(2, |j| {
        let j = j.clone();
        Kernel::sum_over(3, move |i| i.add(&j))
    });
    let result = Lattice::eval_at(&k, 0.0, 0.0);
    assert!((result - 9.0).abs() < 1e-5, "expected 9.0, got {result}");
}

// ---- Buffer layout is row-major over the two axes ----

#[test]
fn bake_lays_the_plane_out_row_major() {
    // A lattice is a plane: X innermost, Y outermost, and nothing else.
    let lattice = Lattice::frame(2, 4);
    assert_eq!(lattice.len(), 8);

    let discrete = lattice.bake(&y_times_10());
    assert_eq!(discrete.width(), 2);
    assert_eq!(discrete.height(), 4);
    let buf = discrete.buffer();
    let expected = [0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0];
    for (i, &e) in expected.iter().enumerate() {
        assert!(
            (buf[i] - e).abs() < 1e-5,
            "at {}: expected {}, got {}",
            i,
            e,
            buf[i]
        );
    }
}

// ============================================================================
// BilinearSampler: JIT'd 4-tap read-back semantics
// ============================================================================

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod bilinear_sampler {
    use super::*;
    use crate::BilinearSampler;
    use alloc::vec;

    /// One point of the sampler, read the way its production caller composes
    /// it: the blend as a `Kernel`, compiled at a shape and collapsed with
    /// the texture bound. `Lattice::bake` cannot do this, because the
    /// texture is bound memory and `bake` binds none.
    fn sample(s: &BilinearSampler, x: f32, y: f32) -> f32 {
        sample_bound(&s.kernel(), x, y)
    }

    #[test]
    fn constant_field_is_identity() {
        // A 3x3 constant grid: bilinear must return the constant everywhere.
        let s = DiscreteManifold::new(vec![0.75; 9], 3, 3).bilinear();

        for &(x, y) in &[(0.0, 0.0), (0.5, 0.5), (1.25, 0.75), (1.9, 1.1)] {
            let v = sample(&s, x, y);
            assert!(
                (v - 0.75).abs() < 1e-6,
                "constant field not reproduced at ({x}, {y}): got {v}"
            );
        }
    }

    #[test]
    fn linear_gradient_reproduced_exactly() {
        // Buffer holding f(x, y) = x + 2y sampled at integer coords, 4x4.
        let mut buf = Vec::with_capacity(16);
        for y in 0..4 {
            for x in 0..4 {
                buf.push(x as f32 + 2.0 * y as f32);
            }
        }
        let s = DiscreteManifold::new(buf, 4, 4).bilinear();

        // Bilinear interpolation of an affine function is exact.
        for &(x, y) in &[(0.5, 0.5), (1.25, 2.75), (0.1, 0.9), (2.5, 1.0)] {
            let expect = x + 2.0 * y;
            let v = sample(&s, x, y);
            assert!(
                (v - expect).abs() < 1e-5,
                "gradient not reproduced at ({x}, {y}): got {v}, want {expect}"
            );
        }
    }

    #[test]
    fn exact_at_grid_points_blended_between() {
        // 2x2 checker: (0,0)=0, (1,0)=1, (0,1)=1, (1,1)=0.
        let s = DiscreteManifold::new(vec![0.0, 1.0, 1.0, 0.0], 2, 2).bilinear();

        // At integer grid points: exact stored values, no smoothing.
        assert!((sample(&s, 0.0, 0.0) - 0.0).abs() < 1e-6);
        assert!((sample(&s, 1.0, 0.0) - 1.0).abs() < 1e-6);
        assert!((sample(&s, 0.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((sample(&s, 1.0, 1.0) - 0.0).abs() < 1e-6);

        // Midpoint of an edge: average of its two endpoints.
        assert!((sample(&s, 0.5, 0.0) - 0.5).abs() < 1e-6);
        // Cell center: average of all four corners.
        assert!((sample(&s, 0.5, 0.5) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn no_nearest_jumps_across_cell_boundaries() {
        // Step buffer: left column 0, right column 1. Nearest-neighbor would
        // jump 0 -> 1 crossing x = 1; bilinear must ramp smoothly.
        let s = DiscreteManifold::new(vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0], 3, 2).bilinear();

        let step = 0.125;
        let mut prev = sample(&s, 0.0, 0.5);
        let mut x = step;
        while x <= 2.0 {
            let v = sample(&s, x, 0.5);
            let jump = (v - prev).abs();
            assert!(
                jump < 0.25,
                "non-smooth jump {jump} at x = {x} (bilinear should ramp, not step)"
            );
            prev = v;
            x += step;
        }
        // And the ramp actually reaches the step's top value.
        assert!((sample(&s, 2.0, 0.5) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn out_of_range_taps_clamp_to_edge() {
        // Queries outside the grid clamp to the edge texel, matching
        // `DiscreteManifold::kernel`'s gather convention.
        let s = DiscreteManifold::new(vec![1.0, 2.0, 3.0, 4.0], 2, 2).bilinear();

        assert!((sample(&s, -5.0, -5.0) - 1.0).abs() < 1e-6);
        assert!((sample(&s, 10.0, -5.0) - 2.0).abs() < 1e-6);
        assert!((sample(&s, -5.0, 10.0) - 3.0).abs() < 1e-6);
        assert!((sample(&s, 10.0, 10.0) - 4.0).abs() < 1e-6);
    }
}

// ============================================================================
// Uniforms: a kernel's arguments, bound per call
// ============================================================================

mod uniforms {
    use super::*;
    use crate::DiscreteParam;
    use crate::ir::Uniform;
    use crate::lattice::manifold::{Manifold, PlaneRegion};
    use alloc::sync::Arc;
    use alloc::vec;

    /// `√((x − cx)² + (y − cy)²) − r` over three handles.
    fn circle() -> (Kernel, [Uniform; 3]) {
        let (cx, cy, r) = (Uniform::new(1.5), Uniform::new(-0.5), Uniform::new(2.0));
        let dx = Kernel::x().sub(&cx.kernel());
        let dy = Kernel::y().sub(&cy.kernel());
        let k = dx.mul(&dx).add(&dy.mul(&dy)).sqrt().sub(&r.kernel());
        (k, [cx, cy, r])
    }

    fn circle_at(x: f32, y: f32, [cx, cy, r]: [f32; 3]) -> f32 {
        ((x - cx) * (x - cx) + (y - cy) * (y - cy)).sqrt() - r
    }

    /// `Lattice::bake` (every argument at its default) and a block holding
    /// those defaults are the same bake, bit for bit.
    #[test]
    fn a_bake_with_defaults_is_bit_for_bit_a_block_of_defaults() {
        let (k, _) = circle();
        let lattice = Lattice::frame(37, 5);
        let baked = lattice.bake(&k);
        let program = crate::Lattice::new(lattice.extent).compile(&k);
        assert_eq!(program.uniforms().len(), 3);
        let blocked = lattice.collapse(&program.with_uniforms(&program.block()));
        let (a, b) = (baked.buffer(), blocked.buffer());
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "sample {i}: {x} vs {y}");
        }
    }

    /// Two circles are one compile; the block is what makes them two, and a
    /// set is a write, not a recompile: the JIT agrees with the closed form
    /// across several bindings of one program.
    #[test]
    fn a_block_rebinds_without_recompiling() {
        let (k1, [cx, cy, r]) = circle();
        let (k2, _) = circle();
        let extent = [16, 4];
        let p1 = crate::Lattice::new(extent).compile(&k1);
        let shape = crate::ir::bounds::fixed(extent);
        let compiled = |k: &Kernel| {
            crate::codegen::jit_cache::compile(k, shape)
                .expect("compile")
                .kernel
        };
        assert!(
            std::sync::Arc::ptr_eq(&compiled(&k1), &compiled(&k2)),
            "two instances of one shape share one compiled region"
        );
        let lattice = Lattice::frame(16, 4);
        let mut block = p1.block();
        for values in [[1.5f32, -0.5, 2.0], [3.0, 1.0, 0.5], [-4.25, 2.5, 7.0]] {
            block.set(cx, values[0]).expect("cx is an argument");
            block.set(cy, values[1]).expect("cy is an argument");
            block.set(r, values[2]).expect("r is an argument");
            assert_eq!(block.get(r), Ok(Some(values[2])));
            let plane = lattice.collapse(&p1.with_uniforms(&block));
            for (i, got) in plane.buffer().iter().enumerate() {
                let (x, y) = ((i % 16) as f32, (i / 16) as f32);
                let want = circle_at(x, y, values);
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "at ({x},{y}) under {values:?}: {got} vs {want}"
                );
            }
        }
    }

    /// A handle from another composition is a composition mistake, and the
    /// answer is an error — the pixels would be plausible otherwise.
    #[test]
    fn a_handle_that_is_not_an_argument_is_an_error() {
        let (k, [cx, ..]) = circle();
        let program = crate::Lattice::new([4, 4]).compile(&k);
        let mut block = program.block();
        let stranger = Uniform::new(0.0);
        assert!(matches!(
            block.set(stranger, 1.0),
            Err(crate::WrongArguments::Unknown(crate::UnknownUniform(id)))
                if id == stranger.identity()
        ));
        assert!(block.get(stranger).is_err());
        block.set(cx, 1.0).expect("cx is declared");
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                block.set(cx, value),
                Err(crate::WrongArguments::Inadmissible(_))
            ));
        }
        assert_eq!(block.get(cx), Ok(Some(1.0)), "a refusal writes nothing");
    }

    /// A block laid out for one program cannot be handed to another.
    #[test]
    #[should_panic(expected = "different program")]
    fn a_block_from_another_program_is_refused() {
        let (k1, _) = circle();
        let (k2, _) = circle();
        let p1 = crate::Lattice::new([4, 4]).compile(&k1);
        let p2 = crate::Lattice::new([4, 4]).compile(&k2);
        let _refused = p1.with_uniforms(&p2.block());
    }

    /// A cursor: a column lit where `|x − cx| < ½`, over a background that
    /// reads nothing but the coordinates. Moving the cursor changes the
    /// columns it left and arrived at, and no other pixel.
    #[test]
    fn moving_a_uniform_moves_only_the_pixels_that_read_it() {
        let cx = Uniform::new(2.0);
        let under = Kernel::x()
            .sub(&cx.kernel())
            .abs()
            .lt(&Kernel::constant(0.5));
        let background = Kernel::y().mul(&Kernel::constant(0.25)).add(&Kernel::x());
        let k = under.select(Kernel::constant(-1.0), &background);
        let (w, h) = (9usize, 3usize);
        let lattice = Lattice::frame(w, h);
        let program = crate::Lattice::new(lattice.extent).compile(&k);

        let frame_at = |col: f32| {
            let mut block = program.block();
            block.set(cx, col).expect("cx is the argument");
            lattice.collapse(&program.with_uniforms(&block))
        };
        let (here, there) = (frame_at(2.0), frame_at(5.0));
        for row in 0..h {
            for col in 0..w {
                let (a, b) = (here.buffer()[row * w + col], there.buffer()[row * w + col]);
                let want_a = if col == 2 {
                    -1.0
                } else {
                    col as f32 + 0.25 * row as f32
                };
                let want_b = if col == 5 {
                    -1.0
                } else {
                    col as f32 + 0.25 * row as f32
                };
                assert_eq!(a, want_a, "cursor at 2, ({col},{row})");
                assert_eq!(b, want_b, "cursor at 5, ({col},{row})");
                assert_eq!(a != b, col == 2 || col == 5, "({col},{row}) moved");
            }
        }
    }

    /// The context is filled in the order the code was compiled against —
    /// the link's first-occurrence order — not the arena's declaration
    /// order, and the block pointer follows the buffer slots.
    #[test]
    fn binding_follows_the_link_and_the_block_follows_the_buffers() {
        let (a, b) = (DiscreteParam::new([4, 1]), DiscreteParam::new([4, 1]));
        let read = |id: DiscreteParam| id.nearest().at([Kernel::x(), Kernel::constant(0.0)]);
        let scale = Uniform::new(10.0);
        // `b` is declared first (the receiver's arena) and read second.
        let k = read(b).add(&read(a).mul(&scale.kernel()));
        let program = crate::Lattice::new([4, 1]).compile(&k);
        let bound = program.with_inputs(&[
            a.snapshot(Arc::new(vec![1.; 4])),
            b.snapshot(Arc::new(vec![2.; 4])),
        ]);
        let mut out = vec![0.0f32; 4];
        bound.collapse_rows(PlaneRegion::new(4, 1), &mut out);
        assert_eq!(out, [12.0; 4], "b + 10·a at the default");
        let mut block = program.block();
        block.set(scale, 100.0).expect("scale is the argument");
        bound
            .with_uniforms(&block)
            .collapse_rows(PlaneRegion::new(4, 1), &mut out);
        assert_eq!(out, [102.0; 4], "b + 100·a under the block");
    }
}

mod uniforms_link_and_oracle {
    use super::*;
    use crate::ir::Uniform;
    use crate::lattice::manifold::Manifold;

    /// `Kernel::at` splices every coordinate fragment whether or not the
    /// receiver reads that axis, so a kernel routinely *declares* an
    /// instance it never reads. It must compile, its link must omit the
    /// phantom, and the phantom's handle must be refused as an argument.
    #[test]
    fn a_uniform_spliced_on_an_unread_axis_is_not_an_argument() {
        let (cx, phase) = (Uniform::new(1.0), Uniform::new(0.0));
        // Reads X and cx only; Y is warped by `phase` and never read.
        let circle = Kernel::x().sub(&cx.kernel()).abs();
        let moving = circle.at([Kernel::x(), phase.kernel()]);
        assert_eq!(
            moving.env().uniforms.len(),
            2,
            "the table names the phantom — that is the shape being tested"
        );
        let program = crate::Lattice::new([4, 1]).compile(&moving);
        assert_eq!(
            program.uniforms(),
            &[cx.decl()],
            "the link holds only what is read"
        );
        let mut block = program.block();
        assert!(matches!(
            block.set(phase, 3.0),
            Err(crate::WrongArguments::Unknown(crate::UnknownUniform(id)))
                if id == phase.identity()
        ));
        block.set(cx, 2.0).expect("cx is read");
        let plane = Lattice::frame(4, 1).collapse(&program.with_uniforms(&block));
        assert_eq!(plane.buffer(), &[2.0, 1.0, 0.0, 1.0]);
    }
}

#[test]
fn traversal_across_a_large_column_and_a_partial_batch() {
    let width = (1 << 16) + PARTIAL_TAIL;
    let domain = Lattice::frame(width, 2).on(Cpu);
    let field = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(width as f32)));
    let samples = domain.bake(&field);
    for (index, &sample) in samples.buffer().iter().enumerate() {
        assert_eq!(sample, index as f32);
    }
}

#[test]
fn symbolic_exponential_residuals_replay_and_rebind_without_saturation() {
    use crate::ir::variance::KernelInput;
    let x = Kernel::x();
    let y = Kernel::y();
    let exp = x.mul(&y).exp().by_ref();
    for producer in [x.clone(), x.mul(&x), x.sin()] {
        let f = exp.at([&producer, &y]);
        let linked = f.linked();
        let (support, open) = linked.term().factor_over(|i| i == KernelInput::X);
        let r = open();
        assert_eq!(support.value, [KernelInput::X].into());
        let [port] = *r.key.as_slice() else {
            panic!("expected one producer");
        };
        assert_eq!(r.source.term(port).key(), producer.term().key());
        let mut proof = crate::ir::ExprArena::new();
        let original = proof.splice(&r.source, port);
        assert_eq!(
            r.apply(&mut proof, &[original]),
            proof.splice(&r.source, r.root)
        );
        let mut out = crate::ir::ExprArena::new();
        let arg = out.push_var(0);
        let value = r.apply(&mut out, &[arg]);
        let residual = Kernel::from_parts(out, value);
        for (a, b) in [(-2., 0.25), (0., -1.), (1., 0.5)] {
            let k = Lattice::eval_at(&producer, a, b);
            let expected = Lattice::eval_at(&f, a, b);
            let got = Lattice::eval_at(&residual, k, b);
            assert!((got - expected).abs() <= 2e-4 * expected.abs());
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_tests {
    use super::*;
    #[test]
    fn backend_is_chosen_only_when_the_composed_field_is_demanded() {
        let field = x_plus_y().mul(&Kernel::x());
        for domain in [Lattice::frame(37, 11), Lattice::frame(0, 4)] {
            let cpu = domain.bake(&field);
            let metal = domain.on(Metal);
            assert_eq!(metal.extent, domain.extent);
            let result = metal.bake(&field).expect("Metal lattice bake");
            assert_eq!(result.buffer(), cpu.buffer());
        }
    }
}

#[test]
fn shared_shading_respects_overlaps_mixed_batches_and_tail() {
    let x = Kernel::x();
    let shared = x.mul(&x);
    let mask = |lo, hi| {
        x.ge(&Kernel::constant(lo))
            .and(&x.lt(&Kernel::constant(hi)))
    };
    let first = shared.add(&Kernel::constant(1.));
    let second = shared.add(&Kernel::constant(2.));
    let third = shared.add(&Kernel::constant(3.));
    let field = mask(18., 27.).select(
        first,
        mask(23., 42.).select(second, mask(39., 52.).select(third, -1.)),
    );
    let grid = Lattice::frame(69, 1).bake(&field);
    for (i, &value) in grid.buffer().iter().enumerate() {
        let square = (i * i) as f32;
        let expected = match i {
            18..=26 => square + 1.,
            27..=41 => square + 2.,
            42..=51 => square + 3.,
            _ => -1.,
        };
        assert_eq!(value, expected, "column {i}");
    }
}

#[test]
fn resident_row_respects_nonzero_origins_and_partial_tails() {
    use crate::{Kernel, Manifold, PlaneRegion, Uniform};
    let ox = Uniform::new(0.0);
    let line = crate::Lattice::new([4, 1]).compile(&Kernel::x().add(&ox.kernel()).mul(&Kernel::constant(2.)));
    let mut out = [-1.; 8];
    let mut block = line.block();
    block.set(ox, 3.0).unwrap();
    line.with_uniforms(&block)
        .collapse_rows(PlaneRegion::new(4, 1), &mut out[1..5]);
    block.set(ox, 7.0).unwrap();
    line.with_uniforms(&block)
        .collapse_rows(PlaneRegion::new(2, 1), &mut out[5..7]);
    assert_eq!(out, [-1., 6., 8., 10., 12., 14., 16., -1.]);
    block.set(ox, 0.0).unwrap();
    line.with_uniforms(&block)
        .collapse_rows(PlaneRegion::new(1, 1), &mut out[..1]);
    assert_eq!(out[0], 0.);
}

#[test]
fn portable_uniform_block_matches_native_link_order() {
    use crate::{Uniform, UniformBlock};
    let a = Uniform::new(3.);
    let b = Uniform::new(5.);
    let field = b.kernel().sub(&a.kernel());
    let native = Lattice::index(4).compile(&field);
    let mut portable = UniformBlock::for_kernel(&field);
    assert_eq!(portable.values(), native.block().values());
    portable.set(a, 7.).unwrap();
    assert_eq!(portable.get(a), Ok(Some(7.)));
    assert_eq!(portable.get(b), Ok(Some(5.)));
}

static LIFT: crate::ir::arena::Parameter = crate::ir::arena::Parameter {
    of: "hero",
    name: "lift",
    admits: crate::ir::arena::Admits::Finite,
    stage: crate::ir::arena::BindingStage::Frame,
};

#[test]
fn an_open_argument_runs_once_it_is_bound() {
    let lift = crate::Uniform::open(&LIFT);
    let program = Lattice::index(2).compile(&Kernel::x().add(&lift.kernel()));
    let mut block = program.block();
    assert_eq!(block.get(lift), Ok(None));
    block.set(lift, 0.).expect("the program's argument");
    let plane = Lattice::index(2).collapse(&program.with_uniforms(&block));
    assert_eq!(
        plane.buffer()[..],
        [0., 1.],
        "zero is a value like any other"
    );
}

#[test]
#[should_panic(expected = "no value was given for `hero.lift`")]
fn a_program_run_without_a_block_refuses_an_open_argument() {
    let field = Kernel::x().add(&crate::Uniform::open(&LIFT).kernel());
    let _plane = Lattice::index(2).bake(&field);
}

#[test]
#[should_panic(expected = "no value was given for `hero.lift`")]
fn a_block_with_an_open_argument_is_refused_when_it_is_bound() {
    let field = Kernel::x().add(&crate::Uniform::open(&LIFT).kernel());
    let program = Lattice::index(2).compile(&field);
    let _bound = program.with_uniforms(&program.block());
}

#[test]
fn dense_bake_preserves_global_indices_across_worker_boundaries() {
    for (width, height) in [(131_079, 1), (65_539, 3), (97, 1025), (1, 65_537)] {
        let field = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(width as f32)));
        let result = Lattice::frame(width, height).bake(&field);
        for (i, &sample) in result.buffer().iter().enumerate() {
            assert_eq!(sample, i as f32, "{width}x{height} index {i}");
        }
    }
}

#[test]
fn borrowed_ranges_and_owned_bakes_share_global_indices() {
    let field = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(100_000.)));
    let width = 65_539;
    let program = crate::Lattice::new([width as u32, 3]).compile(&field);
    let mut out = alloc::vec![-1.; width * 3 + 2];
    Lattice::from_buffer(
        crate::IndexRange::new(0, 0, width, 3),
        &mut out[1..=width * 3],
    )
    .collapse(&program);
    assert_eq!(out[0], -1.);
    assert_eq!(out[width * 3 + 1], -1.);
    for (i, &v) in out[1..=width * 3].iter().enumerate() {
        assert_eq!(v, (i % width + (i / width) * 100_000) as f32);
    }
}
