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

use core::marker::PhantomData;
use pixelflow::Kernel;
#[cfg(test)]
use pixelflow_core::{IndexRange, Lattice};
use pixelflow_core::{Manifold, UniformBlock};

use crate::colors::Rgba;
use crate::render::Pixel;
use crate::render::color::PlatformPixel;
use crate::render::pixel::packed_shifts_of;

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

#[derive(Clone, Copy)]
struct BandOrigins {
    row_x: Option<pixelflow_core::Uniform>,
    band_y: pixelflow_core::Uniform,
}

/// Default row height of a CPU rasterizer band claim.
pub(crate) const DEFAULT_BAND_ROWS: u32 = 8;

/// A colour output compiled at a frame's lattice shape: a compiled manifold
/// with four channels, whose root is a packed `u32` pixel for pixel format `P`,
/// so the collapse loop stores finished pixels directly.
///
/// Compile once per field, pixel format and extent. Capture inputs per frame.
pub struct PackedManifold<P: Pixel = PlatformPixel> {
    pub(super) program: Manifold,
    origins: Option<std::sync::Arc<BandOrigins>>,
    _pixel: PhantomData<fn() -> P>,
}

impl<P: Pixel> PackedManifold<P> {
    /// Compose and JIT-compile the packed program for a colour over an
    /// `extent[0] × extent[1]` pixel frame in pixel format `P`.
    ///
    /// Four channel kernels are a colour with no choice in it
    /// (`Rgba::from(&channels)`), which is what a procedural shader hands over.
    ///
    /// # Panics
    ///
    /// Panics if `P` has no packed RGBA form, on a degenerate extent, or for
    /// anything [`Manifold::compile`] refuses — too many buffer slots, a buffer
    /// past exact `f32` indexing, or a compile failure.
    #[must_use]
    pub fn compile(color: &Rgba, extent: [u32; 2]) -> Self {
        let shifts = packed_shifts_of::<P>("PackedManifold::compile");
        Self::compile_field(&packed_kernel(color, shifts), extent)
    }

    /// Compile a previously packed field whose pixel words match `P`.
    #[must_use]
    pub fn compile_field(field: &Kernel, extent: [u32; 2]) -> Self {
        let _ = packed_shifts_of::<P>("PackedManifold::compile_field");
        let band_y = pixelflow_core::Uniform::new(0.0);
        let half = Kernel::constant(0.5);
        let shifted = field.at(
            Kernel::x().add(&half),
            Kernel::y().add(&band_y.kernel()).add(&half),
        );
        let [w, h] = extent;
        let band = DEFAULT_BAND_ROWS;
        let mut shapes = Vec::new();
        if h >= band {
            shapes.push([w, band]);
        }
        if h % band != 0 {
            shapes.push([w, h % band]);
        }
        Self {
            program: Manifold::compile_regions(&shifted, extent, shapes),
            origins: Some(std::sync::Arc::new(BandOrigins {
                row_x: None,
                band_y,
            })),
            _pixel: PhantomData,
        }
    }

    /// Compile a colour into resident power-of-two row spans up to `max_span`
    /// so any frame width and height can be rendered by rescheduling spans
    /// without recompiling.
    ///
    /// # Panics
    ///
    /// Panics if `P` has no packed RGBA form, `max_span` is zero, or compilation fails.
    #[must_use]
    pub fn compile_resizable(color: &Rgba, max_span: u32) -> Self {
        let shifts = packed_shifts_of::<P>("PackedManifold::compile_resizable");
        Self::compile_field_resizable(&packed_kernel(color, shifts), max_span)
    }

    /// Compile a previously packed field into resident power-of-two row spans
    /// up to `max_span` for zero-recompile resizing.
    ///
    /// # Panics
    ///
    /// Panics if `P` has no packed RGBA form, `max_span` is zero, or compilation fails.
    #[must_use]
    pub fn compile_field_resizable(field: &Kernel, max_span: u32) -> Self {
        let _ = packed_shifts_of::<P>("PackedManifold::compile_field_resizable");
        assert!(
            max_span > 0,
            "PackedManifold::compile_field_resizable: empty max_span"
        );
        let row_x = pixelflow_core::Uniform::new(0.0);
        let band_y = pixelflow_core::Uniform::new(0.0);
        let half = Kernel::constant(0.5);
        let shifted = field.at(
            Kernel::x().add(&row_x.kernel()).add(&half),
            Kernel::y().add(&band_y.kernel()).add(&half),
        );
        let spans = (0..max_span.ilog2()).map(|shift| [1 << shift, 1]);
        Self {
            program: Manifold::compile_regions(&shifted, [max_span, 1], spans),
            origins: Some(std::sync::Arc::new(BandOrigins {
                row_x: Some(row_x),
                band_y,
            })),
            _pixel: PhantomData,
        }
    }

    /// This program reading `param` from `table` in every frame.
    pub(super) fn with_tiles(
        &self,
        param: pixelflow_core::DiscreteParam,
        table: std::sync::Arc<pixelflow_core::TileTable>,
    ) -> Self {
        Self {
            program: self.program.clone().with_tiles(param, table),
            origins: self.origins.clone(),
            _pixel: PhantomData,
        }
    }

    /// A block with every argument at its default — set what moved through
    /// the handles the scene kept, then [`PackedManifold::frame_with`].
    #[must_use]
    pub fn block(&self) -> UniformBlock {
        self.program.block()
    }

    /// Prepare a closed scene with no scalar arguments.
    #[must_use]
    pub fn frame(&self) -> PackedFrame<P> {
        self.frame_for(&[])
    }

    /// Apply discrete snapshots to a program with fixed geometry.
    #[must_use]
    pub fn frame_for(&self, inputs: &[pixelflow_core::DiscreteArgument]) -> PackedFrame<P> {
        let origins = self.origins.as_deref();
        let band_y = origins.map(|o| o.band_y.identity());
        let row_x = origins.and_then(|o| o.row_x.map(pixelflow_core::Uniform::identity));
        let user_uniforms = self
            .program
            .uniforms()
            .iter()
            .filter(|d| Some(d.id) != band_y && Some(d.id) != row_x)
            .count();
        assert!(
            user_uniforms == 0,
            "this program has {user_uniforms} argument(s); supply a uniform block",
        );
        PackedFrame {
            frame: self.program.with_inputs(inputs),
            origins: self.origins.clone(),
            _pixel: PhantomData,
        }
    }

    /// Apply the execution arguments for an animated scene.
    #[must_use]
    pub fn frame_with(&self, block: &UniformBlock) -> PackedFrame<P> {
        self.frame_with_inputs(&[], block)
    }

    /// Apply both discrete and scalar arguments in the same frame.
    #[must_use]
    pub fn frame_with_inputs(
        &self,
        inputs: &[pixelflow_core::DiscreteArgument],
        block: &UniformBlock,
    ) -> PackedFrame<P> {
        PackedFrame {
            frame: self.program.with_inputs(inputs).with_uniforms(block),
            origins: self.origins.clone(),
            _pixel: PhantomData,
        }
    }
}

/// One frame of a packed program: the compiled manifold, the memory it reads,
/// and the values of the arguments it was bound with. Cheap to clone.
pub struct PackedFrame<P: Pixel = PlatformPixel> {
    pub(crate) frame: Manifold,
    origins: Option<std::sync::Arc<BandOrigins>>,
    _pixel: PhantomData<fn() -> P>,
}

impl<P: Pixel> Clone for PackedFrame<P> {
    fn clone(&self) -> Self {
        Self {
            frame: self.frame.clone(),
            origins: self.origins.clone(),
            _pixel: PhantomData,
        }
    }
}

impl<P: Pixel> PackedFrame<P> {
    #[cfg(test)]
    pub(super) fn from_bound(frame: Manifold) -> Self {
        Self {
            frame,
            origins: None,
            _pixel: PhantomData,
        }
    }
    /// The bound pixel program.
    #[must_use]
    pub fn manifold(&self) -> &Manifold {
        &self.frame
    }

    /// The row-offset uniform for multi-band rendering, if any.
    pub(crate) fn band_y(&self) -> Option<pixelflow_core::Uniform> {
        self.origins.as_deref().map(|o| o.band_y)
    }

    /// The column-offset uniform for resizable row-span rendering, if any.
    pub(crate) fn row_x(&self) -> Option<pixelflow_core::Uniform> {
        self.origins.as_deref().and_then(|o| o.row_x)
    }

    /// The bound pixel program shifted to start at row `y0`.
    #[must_use]
    pub fn manifold_at(&self, y0: usize) -> Manifold {
        if let Some(band_y) = self.band_y() {
            let mut block = self.frame.block();
            block.set(band_y, y0 as f32).ok();
            self.frame.with_uniforms(&block)
        } else {
            assert_eq!(y0, 0, "PackedFrame without band_y requires y0 == 0");
            self.frame.clone()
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
        let cpu = PackedManifold::<Bgra8>::compile_field(&kernel, extent);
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
                    Lattice::from_buffer(IndexRange::new(0, 0, W, H), &mut plane)
                        .collapse(bound.manifold());
                } else {
                    frame = studio.draw(Scene::from(bound), frame);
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
    use pixelflow_core::{Lattice, Metal, Uniform};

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
        let cpu = PackedManifold::<Bgra8>::compile_field(&kernel, extent);
        let cpu_compile = start.elapsed();
        let start = Instant::now();
        let mut gpu = Lattice::new(extent)
            .on(Metal)
            .compile(&crate::render::at_pixel_centers(&kernel))?;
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
            Lattice::from_buffer(IndexRange::new(0, 0, W, H), &mut plane)
                .collapse(bound.manifold());
            let serial = start.elapsed();
            let scene = Scene::from(bound);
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
                            .zip(c.to_bits().to_le_bytes())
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
        let centered = crate::render::at_pixel_centers(&kernel);
        let cpu = Lattice::new(extent).compile(&centered);
        let mut args = cpu.block();
        let mut gpu = Lattice::new(extent).on(Metal).compile(&centered)?;
        let mut plane = vec![0; (w * h) as usize];
        for (frame, t) in times.into_iter().enumerate() {
            args.set(time, t)?;
            gpu.set(time, t)?;
            Lattice::from_buffer(IndexRange::new(0, 0, w as usize, h as usize), &mut plane)
                .collapse(&cpu.with_uniforms(&args));
            let metal = gpu.collapse()?;
            assert_eq!(plane.len(), metal.len());
            let mut changed = 0;
            let mut peak = 0;
            for (&a, &raw) in plane.iter().zip(metal) {
                let b = raw.to_bits();
                changed += usize::from(a != b);
                assert_eq!(a >> 24, 255);
                assert_eq!(b >> 24, 255);
                for (x, y) in a.to_le_bytes().into_iter().zip(b.to_le_bytes()) {
                    peak = peak.max(x.abs_diff(y));
                }
            }
            eprintln!("t={t} changed={changed}/{} peak={peak}", plane.len());
            if let Some(dir) = std::env::var_os("PIXELFLOW_COMPARE_DIR") {
                let metal_words: Vec<u32> = metal.iter().map(|v| v.to_bits()).collect();
                for (name, words) in [("cpu", plane.as_slice()), ("metal", metal_words.as_slice())]
                {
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
