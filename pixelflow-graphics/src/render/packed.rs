//! # A colour output is a colour tree compiled at the frame's shape
//!
//! Four channel kernels in `[0, 1]` — red, green, blue, alpha, which is all a
//! colour output ever is — packed to bytes and OR-folded into a `u32` pixel
//! **inside the kernel**, then compiled at the frame's lattice shape. That is
//! a compiled manifold with four channels, and collapsing a band of its rows
//! writes finished pixels: no per-batch FFI boundary, no virtual dispatch, no
//! per-pixel scalar pack, and the collapse kernel's two-level LICM prologues
//! (per call, per row) active.
//!
//! A colour is an [`Rgba`] tree rather than an array, so a *choice* between
//! colours reaches here as one node and leaves as one `If` on the packed
//! words ([`pixelflow::ir::Bits::select`] — the blend the hardware already
//! does). That is the difference between a scene the emitter can short-circuit
//! and one it cannot: with four `If`s sharing a mask, everything either arm
//! computes is shared from each `If`'s point of view, and none of it can be
//! skipped.
//!
//! The layer below ([`pixelflow_core::Manifold`]) is the same object with
//! one channel and no pack — it knows lattices, buffers and bit patterns and
//! nothing about colour. This is where byte lanes and pixel formats begin.

use pixelflow::Kernel;
use pixelflow_core::{Manifold, PlaneRegion, UniformBlock};

use crate::colors::Rgba;

/// A colour packed to one `u32` pixel: each leaf's four channels packed to a
/// byte exactly as `Pixel::from_rgba` does — `(x·255).clamp(0, 255)` then
/// truncate toward zero — shifted to its byte lane and OR-folded, and each
/// choice between colours blended as one `If` on those words.
///
/// `shifts[c]` is the bit position of channel `c` in `(r, g, b, a)` order.
/// Both pixel orders are little-endian byte arrays wrapping a `u32`, so byte
/// `i` sits at bit `8·i`: `Rgba8` is `[r, g, b, a]` → `[0, 8, 16, 24]`, and
/// `Bgra8` is `[b, g, r, a]` → `[16, 8, 0, 24]`.
///
/// Truncation (not rounding) is deliberate twice over: it is bit-exact with
/// the scalar pack's `as u8`, and `cvttps2dq`/`fcvtzs` both truncate toward
/// zero — no per-target tie divergence to inherit.
///
/// Selecting words and selecting channels give the same bits, since `If`
/// is a lanewise bitwise blend and the pack is lanewise: whatever the
/// not-taken arm packed is masked away whole. That equality is why this
/// changes no pixel and why the goldens do not move
/// (`selecting_packed_words_is_selecting_the_channels`).
#[must_use]
pub fn packed_kernel(color: &Rgba, shifts: [u32; 4]) -> Kernel {
    color.packed(shifts)
}

/// The scalar half of [`packed_kernel`]'s pack: one `[0, 1]` RGBA value as
/// the `u32` word the kernel would compute for it.
///
/// The **one** definition of that arithmetic outside the kernel — the border
/// a partially-covering scene paints and the parity oracle in this crate's
/// tests are the same bytes because they are the same function, not because
/// two restatements happen to agree.
///
/// `(x·255).clamp(0, 255)` then truncate toward zero, shifted to its lane
/// and OR-folded — `Pixel::from_rgba` composed with `Pixel::to_u32`, pinned
/// against exactly that in `border_word_is_the_pixel_conversion`.
#[must_use]
pub(crate) fn pack_scalar(rgba: [f32; 4], shifts: [u32; 4]) -> u32 {
    rgba.iter()
        .zip(shifts)
        .map(|(&x, s)| u32::from((x * 255.0).clamp(0.0, 255.0) as u8) << s)
        .fold(0, |acc, lane| acc | lane)
}

/// A colour output compiled at a frame's lattice shape: a compiled manifold
/// with four channels, whose root is a packed `u32` pixel, so the collapse
/// loop stores finished pixels directly.
///
/// Compile once per field, pixel format and extent. Capture inputs per frame.
pub struct PackedManifold {
    /// The byte lanes this kernel packs into. A frame stores raw words, so
    /// whoever consumes them must confirm their format agrees.
    pub(super) shifts: [u32; 4],
    pub(super) program: Manifold,
    pub(super) band_y: Option<pixelflow_core::Uniform>,
}

impl PackedManifold {
    /// Compose and JIT-compile the packed program for a colour over an
    /// `extent[0] × extent[1]` pixel frame.
    ///
    /// Four channel kernels are a colour with no choice in it
    /// (`Rgba::from(&channels)`), which is what a procedural shader hands over.
    ///
    /// # Panics
    ///
    /// Panics on shifts that are not a permutation of the four byte lanes
    /// (channels would overlap), on a degenerate extent, or for anything
    /// [`Manifold::compile`] refuses — too many buffer slots, a buffer
    /// past exact `f32` indexing, a `Field` width that does not match the
    /// JIT's, or a compile failure.
    #[must_use]
    pub fn compile(color: &Rgba, shifts: [u32; 4], extent: [u32; 2]) -> Self {
        Self::compile_field(&packed_kernel(color, shifts), shifts, extent)
    }

    /// Compile a previously packed field with its pixel layout.
    #[must_use]
    pub fn compile_field(field: &Kernel, shifts: [u32; 4], extent: [u32; 2]) -> Self {
        let band_y = pixelflow_core::Uniform::new(0.0);
        let half = Kernel::constant(0.5);
        let shifted = field.at(
            Kernel::x().add(&half),
            Kernel::y().add(&band_y.kernel()).add(&half),
        );
        let [w, h] = extent;
        let band = Manifold::DEFAULT_BAND_ROWS;
        let mut shapes = Vec::new();
        if h >= band {
            shapes.push([w, band]);
        }
        if h % band != 0 {
            shapes.push([w, h % band]);
        }
        Self {
            shifts,
            program: Manifold::compile_regions(&shifted, extent, shapes),
            band_y: Some(band_y),
        }
    }

    /// This program reading `param` from `table` in every frame.
    pub(super) fn with_tiles(
        &self,
        param: pixelflow_core::DiscreteParam,
        table: std::sync::Arc<pixelflow_core::TileTable>,
    ) -> Self {
        Self {
            shifts: self.shifts,
            program: self.program.clone().with_tiles(param, table),
            band_y: self.band_y,
        }
    }

    /// Collapse a horizontal band starting at `band.y0()` into `out`.
    pub fn collapse_band(&self, band: pixelflow_core::IndexRange, out: &mut [u32], stride: usize) {
        assert_eq!(
            band.x0(),
            0,
            "PackedManifold::collapse_band expects x0 == 0"
        );
        let region = pixelflow_core::PlaneRegion::new(band.width(), band.rows());
        if let Some(band_y) = self.band_y {
            let mut block = self.program.block();
            block.set(band_y, band.y0() as f32).ok();
            self.program
                .with_uniforms(&block)
                .collapse_int_rows(region, out, stride);
        } else {
            assert_eq!(
                band.y0(),
                0,
                "PackedManifold without band_y requires y0 == 0"
            );
            self.program.collapse_int_rows(region, out, stride);
        }
    }
    /// The byte lanes this program's kernel packs into.
    #[must_use]
    pub fn shifts(&self) -> [u32; 4] {
        self.shifts
    }

    /// A block with every argument at its default — set what moved through
    /// the handles the scene kept, then [`PackedManifold::frame_with`].
    #[must_use]
    pub fn block(&self) -> UniformBlock {
        self.program.block()
    }

    /// Prepare a closed scene with no scalar arguments.
    #[must_use]
    pub fn frame(&self) -> PackedFrame {
        self.frame_for(&[])
    }

    /// Apply discrete snapshots to a program with fixed geometry.
    #[must_use]
    pub fn frame_for(&self, inputs: &[pixelflow_core::DiscreteArgument]) -> PackedFrame {
        let user_uniforms = self
            .program
            .uniforms()
            .iter()
            .filter(|d| Some(d.id) != self.band_y.map(pixelflow_core::Uniform::identity))
            .count();
        assert!(
            user_uniforms == 0,
            "this program has {user_uniforms} argument(s); supply a uniform block",
        );
        PackedFrame {
            shifts: self.shifts,
            frame: self.program.with_inputs(inputs),
            band_y: self.band_y,
        }
    }

    /// Apply the execution arguments for an animated scene.
    #[must_use]
    pub fn frame_with(&self, block: &UniformBlock) -> PackedFrame {
        self.frame_with_inputs(&[], block)
    }

    /// Apply both discrete and scalar arguments in the same frame.
    #[must_use]
    pub fn frame_with_inputs(
        &self,
        inputs: &[pixelflow_core::DiscreteArgument],
        block: &UniformBlock,
    ) -> PackedFrame {
        PackedFrame {
            shifts: self.shifts,
            frame: self.program.with_inputs(inputs).with_uniforms(block),
            band_y: self.band_y,
        }
    }
}

/// One frame of a packed program: the compiled manifold, the memory it reads,
/// and the values of the arguments it was bound with. Cheap to clone.
#[derive(Clone)]
pub struct PackedFrame {
    pub(crate) frame: Manifold,
    shifts: [u32; 4],
    band_y: Option<pixelflow_core::Uniform>,
}

impl PackedFrame {
    #[cfg(test)]
    pub(super) fn from_bound(frame: Manifold, shifts: [u32; 4]) -> Self {
        Self {
            frame,
            shifts,
            band_y: None,
        }
    }
    /// The bound pixel program.
    #[must_use]
    pub fn manifold(&self) -> &Manifold {
        &self.frame
    }

    /// The byte lanes these words are packed into.
    #[must_use]
    pub fn shifts(&self) -> [u32; 4] {
        self.shifts
    }

    /// Collapse the pixel rows `y0 .. y0 + rows` at pixel-center coordinates,
    /// straight into `out` — a plane of `u32` words whose rows are `stride`
    /// pixels apart, which for a frame is its own row width.
    ///
    /// The kernel's root is int-domain: each lane already holds a packed
    /// pixel's bit pattern, and the collapse store is a raw vector store, so
    /// what reaches memory is exactly what the OR-fold built. Exactly
    /// `region.width` words per row are written: a program that answers for
    /// part of a frame leaves the border's columns to whatever paints them.
    ///
    /// # Panics
    ///
    /// Panics if the region's width or row count is zero, `stride` is less
    /// than the width, or `out` cannot hold the band.
    pub fn collapse_rows(&self, region: PlaneRegion, out: &mut [u32], stride: usize) {
        self.manifold().collapse_int_rows(region, out, stride);
    }

    /// Whether this frame supports multi-band rendering starting at `y0 > 0`.
    pub(crate) fn has_band_y(&self) -> bool {
        self.band_y.is_some()
    }

    /// Collapse a horizontal band starting at `band.y0()` into `out`.
    pub fn collapse_band(&self, band: pixelflow_core::IndexRange, out: &mut [u32], stride: usize) {
        assert_eq!(band.x0(), 0, "PackedFrame::collapse_band expects x0 == 0");
        let region = PlaneRegion::new(band.width(), band.rows());
        if let Some(band_y) = self.band_y {
            let mut block = self.manifold().block();
            block.set(band_y, band.y0() as f32).ok();
            self.manifold()
                .with_uniforms(&block)
                .collapse_int_rows(region, out, stride);
        } else {
            assert_eq!(band.y0(), 0, "PackedFrame without band_y requires y0 == 0");
            self.manifold().collapse_int_rows(region, out, stride);
        }
    }
}

#[cfg(test)]
use super::psychedelic;

#[cfg(test)]
mod cpu_comparison {
    use super::*;
    use pixelflow_core::Uniform;

    #[test]
    #[ignore = "release benchmark, run alone on an idle CPU"]
    fn psychedelic_cpu_latency() -> Result<(), Box<dyn std::error::Error>> {
        use crate::render::{color::Bgra8, frame::Frame, renderer::tests::Studio, scene::Scene};
        use std::time::Instant;
        const W: usize = 1920;
        const H: usize = 1080;
        const WARM: usize = 20;
        const SAMPLES: usize = 120;
        let extent = [W as u32, H as u32];
        let time = Uniform::new(0.);
        let color = Rgba::from(psychedelic::channels(extent[0], extent[1], time));
        let shifts = [16, 8, 0, 24];
        let kernel = packed_kernel(&color, shifts);
        let start = Instant::now();
        let cpu = PackedManifold::compile_field(&kernel, shifts, extent);
        eprintln!("compile={:?}", start.elapsed());
        let mut args = cpu.block();
        let mut plane = vec![0; W * H];
        let mut frame = Frame::<Bgra8>::new(extent[0], extent[1]);
        let workers = std::thread::available_parallelism()?.get().min(12);
        let studio = Studio::new(workers);
        for count in [1, workers] {
            let mut samples = Vec::with_capacity(SAMPLES);
            for i in 0..WARM + SAMPLES {
                args.set(time, i as f32 / 60.)?;
                let bound = cpu.frame_with(&args);
                let start = Instant::now();
                if count == 1 {
                    bound
                        .manifold()
                        .collapse_int_rows(PlaneRegion::new(W, H), &mut plane, W);
                } else {
                    frame = studio.draw(Scene::Packed(bound), frame);
                }
                let elapsed = start.elapsed();
                std::hint::black_box((&plane, &frame));
                if i >= WARM {
                    samples.push(elapsed);
                }
            }
            samples.sort_unstable();
            eprintln!(
                "workers={count} median={:?} p95={:?}",
                samples[SAMPLES / 2],
                samples[SAMPLES * 95 / 100 - 1]
            );
        }
        if workers > 1 {
            assert_eq!(plane, frame.as_u32_slice());
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod comparison {
    use super::*;
    use pixelflow_core::{Lattice, PlatformGpu, Uniform};

    #[test]
    fn psychedelic_matches_metal() -> Result<(), Box<dyn std::error::Error>> {
        compare([1920, 1080], [0., 1.25, 3.75])
    }

    #[test]
    #[ignore = "writes 120 pairs of raw BGRA frames into PIXELFLOW_COMPARE_DIR"]
    fn psychedelic_clip() -> Result<(), Box<dyn std::error::Error>> {
        std::env::var("PIXELFLOW_COMPARE_DIR")?;
        compare([960, 540], (0..120).map(|frame| frame as f32 / 30.))
    }

    /// Run alone in a fresh process so the CPU compile misses its global cache.
    #[test]
    #[ignore = "release benchmark on a physical Metal device"]
    fn psychedelic_latency() -> Result<(), Box<dyn std::error::Error>> {
        use crate::render::{color::Bgra8, frame::Frame, renderer::tests::Studio, scene::Scene};
        use std::time::{Duration, Instant};
        const W: usize = 1920;
        const H: usize = 1080;
        const WARM: usize = 20;
        const SAMPLES: usize = 120;
        let extent = [W as u32, H as u32];
        let workers = std::thread::available_parallelism()?.get().min(12);
        let studio = Studio::new(workers);
        let start = Instant::now();
        let time = Uniform::new(0.);
        let color = Rgba::from(psychedelic::channels(extent[0], extent[1], time));
        let shifts = [16, 8, 0, 24];
        let kernel = packed_kernel(&color, shifts);
        let build = start.elapsed();
        let start = Instant::now();
        let cpu = PackedManifold::compile_field(&kernel, shifts, extent);
        let cpu_compile = start.elapsed();
        let start = Instant::now();
        let mut gpu = Lattice::new(extent).on(PlatformGpu).compile_pixels(&kernel)?;
        let gpu_compile = start.elapsed();
        eprintln!(
            "workers={workers} build={build:?} cpu_compile={cpu_compile:?} metal_compile={gpu_compile:?}"
        );
        let mut args = cpu.block();
        let mut plane = vec![0; W * H];
        let mut frame = Frame::<Bgra8>::new(extent[0], extent[1]);
        let mut samples = [const { Vec::<Duration>::new() }; 6];
        for i in 0..WARM + SAMPLES {
            let t = i as f32 / 60.;
            args.set(time, t)?;
            gpu.set(time, t)?;
            let bound = cpu.frame_with(&args);
            let start = Instant::now();
            bound
                .manifold()
                .collapse_int_rows(PlaneRegion::new(W, H), &mut plane, W);
            let serial = start.elapsed();
            let scene = Scene::Packed(bound);
            let start = Instant::now();
            frame = studio.draw(scene, frame);
            let parallel = start.elapsed();
            let start = Instant::now();
            let (pixels, timing) = gpu.profile()?;
            let wall = start.elapsed();
            std::hint::black_box((&plane, &frame, &pixels));
            if i == 0 {
                eprintln!("first serial={serial:?} parallel={parallel:?} metal_wall={wall:?}");
            }
            if i >= WARM {
                for (list, duration) in
                    samples
                        .iter_mut()
                        .zip([serial, parallel, timing.execution, wall])
                {
                    list.push(duration);
                }
            }
            if i == WARM + SAMPLES - 1 {
                assert_eq!(pixels.len(), plane.len());
                for ((a, b), c) in plane.iter().zip(frame.as_u32_slice()).zip(pixels) {
                    assert_eq!(a, b);
                    assert!(
                        a.to_le_bytes()
                            .into_iter()
                            .zip(c.to_le_bytes())
                            .all(|(x, y)| x.abs_diff(y) <= 1)
                    );
                }
            }
        }
        // Isolate steady submission from the gaps introduced by both CPU passes.
        for i in 0..WARM + SAMPLES {
            gpu.set(time, i as f32 / 60.)?;
            let start = Instant::now();
            let (pixels, timing) = gpu.profile()?;
            let wall = start.elapsed();
            std::hint::black_box(&pixels);
            if i >= WARM {
                samples[4].push(timing.execution);
                samples[5].push(wall);
            }
        }
        for (name, mut list) in [
            "serial",
            "parallel",
            "gpu",
            "metal_wall",
            "steady_gpu",
            "steady_wall",
        ]
        .into_iter()
        .zip(samples)
        {
            list.sort_unstable();
            eprintln!(
                "{name} median={:?} p95={:?}",
                list[SAMPLES / 2],
                list[SAMPLES * 95 / 100 - 1]
            );
        }
        Ok(())
    }

    fn compare(
        extent: [u32; 2],
        times: impl IntoIterator<Item = f32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let [w, h] = extent;
        let time = Uniform::new(0.);
        let color = Rgba::from(psychedelic::channels(w, h, time));
        let kernel = packed_kernel(&color, [16, 8, 0, 24]);
        let cpu = Lattice::new(extent).compile_pixels(&kernel);
        let mut args = cpu.block();
        let mut gpu = Lattice::new(extent).on(PlatformGpu).compile_pixels(&kernel)?;
        let mut plane = vec![0; (w * h) as usize];
        for (frame, t) in times.into_iter().enumerate() {
            args.set(time, t)?;
            gpu.set(time, t)?;
            cpu.with_uniforms(&args).collapse_int_rows(
                PlaneRegion::new(w as usize, h as usize),
                &mut plane,
                w as usize,
            );
            let metal = gpu.collapse()?;
            assert_eq!(plane.len(), metal.len());
            let mut changed = 0;
            let mut peak = 0;
            for (&a, &b) in plane.iter().zip(metal) {
                changed += usize::from(a != b);
                assert_eq!(a >> 24, 255);
                assert_eq!(b >> 24, 255);
                for (x, y) in a.to_le_bytes().into_iter().zip(b.to_le_bytes()) {
                    peak = peak.max(x.abs_diff(y));
                }
            }
            eprintln!("t={t} changed={changed}/{} peak={peak}", plane.len());
            if let Some(dir) = std::env::var_os("PIXELFLOW_COMPARE_DIR") {
                for (name, words) in [("cpu", plane.as_slice()), ("metal", metal)] {
                    let bytes: Vec<_> = words.iter().flat_map(|p| p.to_le_bytes()).collect();
                    std::fs::write(
                        std::path::Path::new(&dir).join(format!("{name}-{frame}.bgra")),
                        bytes,
                    )?;
                }
            }
            assert!(
                peak <= 1,
                "channel discrepancy greater than one byte step at t={t}"
            );
        }
        Ok(())
    }
}
