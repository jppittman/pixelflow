//! # Scenes
//!
//! Packed scenes write finished pixel words directly to the destination, in
//! bands that share no word. [`Scene::render`] draws them all on the calling
//! thread. The [renderer](crate::render::renderer) gives them to several.
//! The frame's [`Pixel`] type determines byte order.
//!
//! A [`Scene::CellGrid`] covers a grid and a constant border. The
//! [`CellGridView`](crate::render::cell_grid::CellGridView) specializes
//! metrics at resize. [`compile_cell_grid_for`] supports animated metrics.

use crate::colors::Rgba;
use crate::render::Pixel;
use crate::render::cell_grid::{CellGridPackedFrame, CellGridPackedManifold};
use crate::render::color::PlatformPixel;
use crate::render::frame::Frame;
use crate::render::packed::{PackedFrame, PackedManifold};
use crate::render::pixel::packed_shifts_of;
use core::ops::{Deref, DerefMut};
use pixelflow_core::raster::{Bands, PitchedPlane, Raster};

/// A frame's compiled program and input bindings.
#[derive(Clone)]
pub enum Scene {
    /// A program that answers for the whole frame.
    Packed(PackedFrame),
    /// A cell grid: a program that answers for the grid's own index range,
    /// with a constant border over the rest of the frame.
    ///
    /// The grid may cover only part of the frame, even when the metrics
    /// are fixed. Its program and the border write disjoint regions.
    CellGrid(CellGridPackedFrame),
}

impl From<PackedFrame> for Scene {
    fn from(frame: PackedFrame) -> Self {
        Self::Packed(frame)
    }
}

impl From<CellGridPackedFrame> for Scene {
    fn from(frame: CellGridPackedFrame) -> Self {
        Self::CellGrid(frame)
    }
}

/// Compile a color field for CPU rendering at the frame extent.
/// The pixel type `P` determines the byte order.
#[must_use]
pub fn compile_packed_for<P: Pixel>(color: &Rgba, frame: [u32; 2]) -> PackedManifold {
    PackedManifold::compile(color, packed_shifts_of::<P>("compile_packed_for"), frame)
}

/// [`compile_packed_for`] with THIS platform's pixel byte order.
#[must_use]
pub fn compile_platform_packed(color: &Rgba, frame: [u32; 2]) -> PackedManifold {
    compile_packed_for::<PlatformPixel>(color, frame)
}

/// A solid colour as a packed scene for the pixel format `P`: four constant
/// channel kernels over a `frame[0] × frame[1]` lattice, nothing bound.
///
/// The simplest scene there is, and the shape every scene has — so a caller
/// that only needs one flat colour takes the path production takes rather
/// than a lane of its own.
///
/// # Panics
///
/// Panics for a `P` with no packed RGBA form, on a degenerate frame extent,
/// or if the kernel fails to compile.
#[must_use]
pub fn constant_scene_for<P: Pixel>(rgba: [f32; 4], frame: [u32; 2]) -> Scene {
    let color = Rgba::from(rgba.map(pixelflow_core::Kernel::constant));
    Scene::Packed(compile_packed_for::<P>(&color, frame).frame())
}

/// [`constant_scene_for`] with THIS platform's pixel byte order.
///
/// # Panics
///
/// Panics on a degenerate frame extent, or if the kernel fails to compile.
#[must_use]
pub fn constant_platform_scene(rgba: [f32; 4], frame: [u32; 2]) -> Scene {
    constant_scene_for::<PlatformPixel>(rgba, frame)
}

/// Compose the cell grid's four channel kernels and compile them at its
/// frame's shape for the pixel format `P`, taking byte order from `P` itself
/// — so the format the kernel packs for is the format the frame stores, by
/// construction. Applications pass a shape and colors; they never see a
/// shift. The grid's metric arrives later, through
/// `CellGridPackedManifold::params`, without recompiling anything.
///
/// Use [`compile_platform_cell_grid`] for animated metrics in the platform
/// format. For layouts that change on resize, use
/// [`CellGridView`](crate::render::cell_grid::CellGridView).
///
/// # Panics
///
/// Panics for a `P` with no packed RGBA form ([`Pixel::packed_shifts`]
/// returns `None`) — a grayscale or exotic format has no byte lanes to pack
/// into, and silently packing RGBA into it would be garbage.
#[must_use]
pub fn compile_cell_grid_for<P: Pixel>(
    shape: pixelflow_core::CellGridShape,
    default_bg: [f32; 4],
) -> CellGridPackedManifold {
    CellGridPackedManifold::compile(
        shape,
        default_bg,
        super::pixel::packed_shifts_of::<P>("compile_cell_grid_for"),
    )
}

/// Compile the packed cell-grid program with THIS platform's pixel byte
/// order, which [`PlatformPixel`] is the single statement of.
#[must_use]
pub fn compile_platform_cell_grid(
    shape: pixelflow_core::CellGridShape,
    default_bg: [f32; 4],
) -> CellGridPackedManifold {
    compile_cell_grid_for::<PlatformPixel>(shape, default_bg)
}

impl core::fmt::Debug for Scene {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Packed(_) => f.debug_tuple("Scene::Packed").finish(),
            Self::CellGrid(_) => f.debug_tuple("Scene::CellGrid").finish(),
        }
    }
}

impl Scene {
    /// Render this scene into `frame` on the calling thread. Finished pixels land
    /// straight in the frame's memory, `frame.pitch()` apart row to row. The padding
    /// after each row is never written.
    pub fn render<P: Pixel, M: DerefMut<Target = [P]>>(&self, frame: &mut Frame<P, M>) {
        let plane = plane_of(frame);
        let bands = self.bands::<P>(plane);
        for band in 0..bands.count() {
            let words = bands.words(band).expect("a band below the count");
            let start = words.start;
            self.draw(plane, start, &mut frame.as_u32_slice_mut()[words]);
        }
    }

    /// The bands of a frame of `P` that a CPU scene is drawn in.
    pub(crate) fn bands<P: Pixel>(&self, plane: PitchedPlane) -> Bands {
        let (shifts, bands) = match self {
            Self::Packed(packed) => (
                packed.shifts(),
                if packed.has_band_y() {
                    Raster::new(packed.manifold(), plane).bands()
                } else {
                    Bands::of_rows(plane, plane.height)
                },
            ),
            Self::CellGrid(grid) => (grid.shifts(), Bands::of_rows(plane, grid.band_rows())),
        };
        // The kernel packed its word for the shifts it was compiled with, and a band moves
        // those bits. Stored as a format of another byte order, every pixel would swap R and B.
        assert!(
            bands.count() == 0 || P::packed_shifts() == Some(shifts),
            "packed frame format does not match the shifts its kernel packed \
             for — compile it with `compile_packed_for::<P>`"
        );
        bands
    }

    /// Draw one of [`bands`](Self::bands): the words from `start` on.
    pub(crate) fn draw(&self, plane: PitchedPlane, start: usize, out: &mut [u32]) {
        match self {
            Self::Packed(packed) => {
                // SAFETY: restores the thread's mode when the band is done.
                let _guard = unsafe { pixelflow_core::FastMathGuard::new() };
                let PitchedPlane { width, pitch, .. } = plane;
                let y0 = start / pitch;
                let rows = (out.len() / pitch).max(1);
                let band = pixelflow_core::IndexRange::new(0, y0, width.min(out.len()), rows);
                packed.collapse_band(band, out, pitch);
            }
            Self::CellGrid(grid) => {
                // SAFETY: restores the thread's mode when the band is done.
                let _guard = unsafe { pixelflow_core::FastMathGuard::new() };
                let PitchedPlane { width, pitch, .. } = plane;
                let rows =
                    pixelflow_core::IndexRange::new(0, start / pitch, width, out.len() / pitch);
                grid.collapse_rows(rows, out, pitch);
            }
        }
    }
}

/// How `frame` lies in its memory. A frame with no pixels has no rows.
pub(crate) fn plane_of<P: Pixel, M: Deref<Target = [P]>>(frame: &Frame<P, M>) -> PitchedPlane {
    PitchedPlane {
        width: frame.width,
        height: if frame.width == 0 { 0 } else { frame.height },
        pitch: frame.pitch(),
    }
}

#[cfg(test)]
const STRIPE_ROWS: usize = 8;

#[cfg(test)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::render::color::Rgba8;
    use crate::render::renderer::tests::drawn_by;
    use pixelflow_core::{CellGridMetrics, Kernel};
    use std::sync::Arc;

    /// A 2×2 grid of solid/half tiles; oracle is the scalar blend math.
    fn scene() -> Scene {
        let (aw, ah, slot) = (12usize, 6usize, 6usize);
        let mut atlas = vec![0.0f32; aw * ah];
        for r in 0..4 {
            for c in 0..4 {
                atlas[(1 + r) * aw + 1 + c] = 1.0; // tile 0: solid
                atlas[(1 + r) * aw + slot + 1 + c] = 0.5; // tile 1: half
            }
        }
        let shape = pixelflow_core::CellGridShape {
            cols: 2,
            rows: 2,
            atlas_width: aw as u32,
            atlas_height: ah as u32,
            frame_w: 10,
            frame_h: 10,
        };
        let metrics = CellGridMetrics {
            cell_w: 4.0,
            cell_h: 4.0,
            density: 1.0,
            tile_w: 4,
            tile_h: 4,
            scale: 1.0,
        };
        let program = compile_cell_grid_for::<Rgba8>(shape, [0.25, 0.25, 0.25, 1.0]);
        #[rustfmt::skip]
        let cells = vec![
            // (0,0): solid tile, red on black
            1.0, 1.0,  1.0, 0.0, 0.0, 1.0,  0.0, 0.0, 0.0, 1.0,
            // (1,0): half tile, white on blue
            7.0, 1.0,  1.0, 1.0, 1.0, 1.0,  0.0, 0.0, 1.0, 1.0,
            // (0,1): half tile, green on black
            7.0, 1.0,  0.0, 1.0, 0.0, 1.0,  0.0, 0.0, 0.0, 1.0,
            // (1,1): solid tile, black on white
            1.0, 1.0,  0.0, 0.0, 0.0, 1.0,  1.0, 1.0, 1.0, 1.0,
        ];
        Scene::CellGrid(program.frame(&program.params(&metrics), Arc::new(cells), Arc::new(atlas)))
    }

    #[test]
    fn cell_grid_scene_packs_blended_channels() {
        let scene = scene();
        // 10×10 frame: the 8×8 grid plus a margin of default background.
        let mut frame = Frame::<Rgba8>::new(10, 10);
        scene.render(&mut frame);

        let px = |x: usize, y: usize| frame.data[y * 10 + x];
        // Cell (0,0) interior: coverage 1 → pure red.
        assert_eq!((px(1, 1).r(), px(1, 1).g(), px(1, 1).b()), (255, 0, 0));
        // Cell (1,0) interior: coverage ½ of white over blue → (128, 128, 255)ish.
        let p = px(5, 1);
        assert!(p.r() >= 126 && p.r() <= 129, "half blend r = {}", p.r());
        assert_eq!(p.b(), 255);
        // Cell (1,1) interior: black over white at coverage 1 → black.
        assert_eq!(px(5, 5).r(), 0);
        // Outside the grid: the default background (0.25 → ~64).
        let m = px(9, 9);
        assert!(m.r() >= 62 && m.r() <= 66, "margin r = {}", m.r());
    }

    /// Which worker draws which stripe is a scheduling decision, and no
    /// scheduling decision may be visible in the pixels. The width here is
    /// deliberately not a whole number of SIMD batches, so each stripe's last
    /// column is also the partial-batch case, and the height spans more than
    /// one stripe so the cursor is actually contended.
    #[test]
    fn how_the_stripes_are_shared_out_does_not_change_pixels() {
        let (w, h) = (9u32, (STRIPE_ROWS * 3 + 1) as u32);
        // A coordinate ramp: every pixel's value names where it was sampled,
        // so a stripe placed at the wrong row is a different colour, not a
        // coincidentally equal one.
        let ramp = |scale: f32| {
            Kernel::x()
                .add(&Kernel::y().mul(&Kernel::constant(scale)))
                .mul(&Kernel::constant(1.0 / 255.0))
        };
        let channels = [ramp(1.0), ramp(3.0), ramp(7.0), Kernel::constant(1.0)];
        let color = Rgba::from(&channels);
        let scene = Scene::Packed(compile_packed_for::<Rgba8>(&color, [w, h]).frame());
        let mut one = Frame::<Rgba8>::new(w, h);
        scene.render(&mut one);
        for threads in [1usize, 2, 3, 8, 16] {
            let many = drawn_by(threads, &scene, Frame::<Rgba8>::new(w, h));
            assert_eq!(
                one.data, many.data,
                "{threads} helpers rendered different pixels than the caller"
            );
        }
    }

    #[test]
    fn platform_wrapper_needs_no_shifts_from_the_caller() {
        let (aw, ah) = (12usize, 6usize);
        let atlas = vec![0.0f32; aw * ah];
        let shape = pixelflow_core::CellGridShape {
            cols: 2,
            rows: 2,
            atlas_width: aw as u32,
            atlas_height: ah as u32,
            frame_w: 8,
            frame_h: 8,
        };
        let metrics = CellGridMetrics {
            cell_w: 4.0,
            cell_h: 4.0,
            density: 1.0,
            tile_w: 4,
            tile_h: 4,
            scale: 1.0,
        };
        let program = super::compile_platform_cell_grid(shape, [0.0, 0.0, 0.0, 1.0]);
        // Zero coverage everywhere, so every in-grid pixel shows its cell's
        // BACKGROUND — which must be opaque for the alpha assertion to hold.
        let mut cells = vec![0.0f32; shape.cells_len()];
        for cell in cells.chunks_mut(pixelflow_core::CELL_STRIDE) {
            cell[9] = 1.0; // bg_a
        }
        let frame_data = program.frame(&program.params(&metrics), Arc::new(cells), Arc::new(atlas));
        // The platform wrapper packs for PlatformPixel, so the frame must BE
        // PlatformPixel — pairing it with a hardcoded format is the mistake
        // the render-time format guard exists to catch, and did catch here
        // (this test asserted Rgba8 and failed on Linux, where the platform
        // is Bgra8). Alpha is byte 3 in both orders, so the assertion below
        // is the one claim that holds whichever platform runs it.
        let mut frame = Frame::<crate::render::color::PlatformPixel>::new(8, 8);
        Scene::CellGrid(frame_data).render(&mut frame);
        assert!(
            frame.data.iter().all(|p| p.0 >> 24 == 255),
            "alpha lane must be opaque regardless of platform byte order"
        );
    }

    /// The shader-author path: four channel kernels and a frame size, with
    /// nothing bound. No geometry, no buffers, no `Manifold`.
    #[test]
    fn four_channel_kernels_and_a_frame_size_are_a_scene() {
        let k = Kernel::constant;
        // r ramps across the frame, g down it, b and a constant.
        let channels = [
            Kernel::x().mul(&k(1.0 / 8.0)),
            Kernel::y().mul(&k(1.0 / 8.0)),
            k(0.0),
            k(1.0),
        ];
        let program = compile_packed_for::<Rgba8>(&Rgba::from(&channels), [8, 8]);
        let scene = Scene::Packed(program.frame());
        let mut frame = Frame::<Rgba8>::new(8, 8);
        scene.render(&mut frame);

        for y in 0..8usize {
            for x in 0..8usize {
                let p = frame.data[y * 8 + x];
                let expect = |v: f32| ((v * 255.0).clamp(0.0, 255.0)) as u8;
                assert_eq!(
                    (p.r(), p.g(), p.b(), p.a()),
                    (
                        expect((x as f32 + 0.5) / 8.0),
                        expect((y as f32 + 0.5) / 8.0),
                        0,
                        255
                    ),
                    "pixel ({x}, {y})"
                );
            }
        }
    }

    /// A shader authored in point space targets a denser device frame by
    /// PRECOMPOSITION — `Kernel::at` on the channel kernels, in the language
    /// — not by a wrapper somewhere downstream. The scale is spent at compile
    /// time, so nothing per-frame has to know about it.
    #[test]
    fn a_point_space_shader_reaches_a_denser_frame_by_precomposition() {
        let k = Kernel::constant;
        let red = Kernel::x().mul(&k(1.0 / 16.0));
        let channels = |r: Kernel| [r, k(0.0), k(0.0), k(1.0)];

        // Authored over a 16-point-wide surface...
        let points = compile_packed_for::<Rgba8>(&Rgba::from(channels(red.clone())), [16, 16]);
        let mut point_frame = Frame::<Rgba8>::new(16, 16);
        Scene::Packed(points.frame()).render(&mut point_frame);

        // ...and sampled on a 2x device grid: x_point = x_device / 2.
        let half = |v: &Kernel| v.mul(&k(0.5));
        let device = compile_packed_for::<Rgba8>(
            &Rgba::from(channels(red.at(half(&Kernel::x()), half(&Kernel::y())))),
            [32, 32],
        );
        let mut device_frame = Frame::<Rgba8>::new(32, 32);
        Scene::Packed(device.frame()).render(&mut device_frame);

        for (x, px) in device_frame.data[..32].iter().enumerate() {
            let expected = (((x as f32 + 0.5) * 0.5 / 16.0) * 255.0) as u8;
            assert_eq!(
                px.r(),
                expected,
                "device column {x} does not sample point space"
            );
        }
        // The two agree where they sample the same point: device pixel 2i+…
        // straddles point pixel i, so the point frame's value is between the
        // device frame's two.
        for i in 0..16usize {
            let (lo, hi) = (
                device_frame.data[2 * i].r(),
                device_frame.data[2 * i + 1].r(),
            );
            let mid = point_frame.data[i].r();
            assert!(
                lo <= mid && mid <= hi,
                "point column {i} ({mid}) is not between device columns ({lo}, {hi})"
            );
        }
    }

    #[test]
    fn stripe_split_matches_single_threaded() {
        let scene = scene();
        let mut one = Frame::<Rgba8>::new(9, 8);
        scene.render(&mut one);
        let many = drawn_by(4, &scene, Frame::new(9, 8));
        assert_eq!(one.data, many.data, "thread count must not change pixels");
    }

    /// Render `scene` into a `w × h` frame whose rows are `pitch` apart, the
    /// padding pre-filled with a sentinel no kernel here produces.
    fn render_pitched(
        scene: &Scene,
        (w, h): (u32, u32),
        pitch: u32,
        threads: usize,
    ) -> Frame<Rgba8> {
        let memory = vec![Rgba8(PADDING); (pitch * h) as usize];
        drawn_by(threads, scene, Frame::from_memory(memory, w, h, pitch))
    }

    /// Never a packed pixel of the scenes below: their alpha is opaque.
    const PADDING: u32 = 0x00C0_FFEE;

    /// The law a pitch exists for: `index(collapse(f) into frame) = f`
    /// whatever the rows' spacing, and the padding between rows is the
    /// frame's memory but not its table, so nothing writes it. Checked over
    /// both scene shapes — the cell grid's border is painted by a path of
    /// its own — with a height spanning several stripes and a pitch that is
    /// not a whole number of SIMD batches.
    #[test]
    fn a_pitched_frame_indexes_like_a_dense_one_and_its_padding_is_never_written() {
        let (w, h) = (9u32, (STRIPE_ROWS * 2 + 3) as u32);
        let ramp = |scale: f32| {
            Kernel::x()
                .add(&Kernel::y().mul(&Kernel::constant(scale)))
                .mul(&Kernel::constant(1.0 / 255.0))
        };
        let color = Rgba::from(&[ramp(1.0), ramp(3.0), ramp(7.0), Kernel::constant(1.0)]);
        let ramp_scene = Scene::Packed(compile_packed_for::<Rgba8>(&color, [w, h]).frame());

        for (name, scene, extent) in [
            ("packed ramp", ramp_scene, (w, h)),
            ("cell grid", scene(), (10, 10)),
        ] {
            let mut dense = Frame::<Rgba8>::new(extent.0, extent.1);
            scene.render(&mut dense);
            for (pitch, threads) in [(extent.0 + 1, 1), (extent.0 + 7, 3), (extent.0 * 2, 8)] {
                let pitched = render_pitched(&scene, extent, pitch, threads);
                assert_eq!(pitched.pitch(), pitch as usize);
                for y in 0..extent.1 as usize {
                    let row = &pitched.data[y * pitch as usize..(y + 1) * pitch as usize];
                    let (pixels, padding) = row.split_at(extent.0 as usize);
                    assert_eq!(
                        pixels,
                        &dense.data[y * extent.0 as usize..(y + 1) * extent.0 as usize],
                        "{name}: row {y} at pitch {pitch} differs from the dense frame"
                    );
                    assert!(
                        padding.iter().all(|p| p.0 == PADDING),
                        "{name}: row {y}'s padding at pitch {pitch} was written"
                    );
                }
                assert_eq!(
                    pitched.convert::<Rgba8>().data,
                    dense.data,
                    "{name}: converting drops exactly the padding"
                );
            }
        }
    }
}

#[cfg(test)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod pixel_format_tests {
    use super::*;
    use crate::render::color::{Bgra8, Rgba8};
    use pixelflow_core::{CellGridMetrics, CellGridShape};
    use std::sync::Arc;

    /// The kernel packs for one byte order and the frame stores raw words,
    /// so a mismatched frame format would swap R and B in every pixel. The
    /// old per-pixel `from_rgba` path converted; this one must refuse.
    #[test]
    #[should_panic(expected = "does not match the shifts its kernel packed for")]
    fn mismatched_frame_format_is_refused() {
        let (aw, ah) = (12usize, 6usize);
        let shape = CellGridShape {
            cols: 2,
            rows: 2,
            atlas_width: aw as u32,
            atlas_height: ah as u32,
            frame_w: 8,
            frame_h: 8,
        };
        let metrics = CellGridMetrics {
            cell_w: 4.0,
            cell_h: 4.0,
            density: 1.0,
            tile_w: 4,
            tile_h: 4,
            scale: 1.0,
        };
        // Compiled for Rgba8's lanes...
        let program = compile_cell_grid_for::<Rgba8>(shape, [0.0, 0.0, 0.0, 1.0]);
        let frame_data = program.frame(
            &program.params(&metrics),
            Arc::new(vec![0.0f32; shape.cells_len()]),
            Arc::new(vec![0.0f32; aw * ah]),
        );
        // ...rendered into a Bgra8 frame.
        let mut frame = Frame::<Bgra8>::new(8, 8);
        Scene::CellGrid(frame_data).render(&mut frame);
    }

    /// Both packed formats work when the kernel is compiled for them.
    #[test]
    fn each_packed_format_renders_through_its_own_shifts() {
        let (aw, ah) = (12usize, 6usize);
        let shape = CellGridShape {
            cols: 2,
            rows: 2,
            atlas_width: aw as u32,
            atlas_height: ah as u32,
            frame_w: 8,
            frame_h: 8,
        };
        let metrics = CellGridMetrics {
            cell_w: 4.0,
            cell_h: 4.0,
            density: 1.0,
            tile_w: 4,
            tile_h: 4,
            scale: 1.0,
        };
        // Opaque red background everywhere: coverage is zero (empty atlas),
        // so every in-grid pixel is its cell's background.
        let mut cells = vec![0.0f32; shape.cells_len()];
        for cell in cells.chunks_mut(pixelflow_core::CELL_STRIDE) {
            cell[6] = 1.0; // bg_r
            cell[9] = 1.0; // bg_a
        }
        let atlas = Arc::new(vec![0.0f32; aw * ah]);
        let cells = Arc::new(cells);

        let rgba_program = compile_cell_grid_for::<Rgba8>(shape, [1.0, 0.0, 0.0, 1.0]);
        let rgba = rgba_program.frame(&rgba_program.params(&metrics), cells.clone(), atlas.clone());
        let mut rf = Frame::<Rgba8>::new(8, 8);
        Scene::CellGrid(rgba).render(&mut rf);

        let bgra_program = compile_cell_grid_for::<Bgra8>(shape, [1.0, 0.0, 0.0, 1.0]);
        let bgra = bgra_program.frame(&bgra_program.params(&metrics), cells, atlas);
        let mut bf = Frame::<Bgra8>::new(8, 8);
        Scene::CellGrid(bgra).render(&mut bf);

        // Same color through both formats: the raw words differ (byte order),
        // the decoded channels agree.
        assert_ne!(rf.data[0].0, bf.data[0].0, "byte orders must differ");
        assert_eq!((rf.data[0].r(), rf.data[0].b()), (255, 0));
        assert_eq!((bf.data[0].r(), bf.data[0].b()), (255, 0));
    }
}
