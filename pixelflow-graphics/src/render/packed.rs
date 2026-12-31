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
use pixelflow::UniformDecl;
use pixelflow_core::lattice::materialize::SearchModel;
use pixelflow_core::{Lattice, Manifold, PlaneRegion, Uniform, UniformBlock};

use super::contract::surface::Submission;
use crate::colors::Rgba;
pub use crate::colors::{ColorCube, color_cube_for};

#[cfg(all(feature = "metal", target_os = "macos"))]
mod surface {
    use super::*;
    /// Compile for the BGRA IOSurface used by the macOS platform driver.
    pub fn compile_surface(
        color: &Rgba,
        extent: [u32; 2],
    ) -> Result<pixelflow::metal::Program<pixelflow::metal::Surface>, Box<dyn std::error::Error>>
    {
        Lattice::new(extent)
            .on(pixelflow_core::Metal)
            .compile_surface(&surface_kernel(color))
    }

    pub(crate) fn surface_kernel(color: &Rgba) -> Kernel {
        packed_kernel(color, [16, 8, 0, 24])
    }
}
#[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: surface API
pub use surface::compile_surface;
#[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: shared BGRA encoder
pub(super) use surface::surface_kernel;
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

// Positions in the frame's public argument list that the linked code
// actually consumes. A fixed branch can remove several at once.
pub(super) struct Variant<P> {
    pub(super) program: P,
    pub(super) slots: Vec<usize>,
}

// The selected residual can read a subset of the arguments its producers need.
// Keep that mapping separate from each frame's values.
pub(super) struct Bindings<'a> {
    pub params: &'a [Uniform],
    pub slots: &'a [usize],
    pub values: &'a [f32],
}

impl Bindings<'_> {
    pub(super) fn iter(&self) -> impl Iterator<Item = (Uniform, f32)> + '_ {
        self.slots.iter().map(|&i| (self.params[i], self.values[i]))
    }
}

/// At most two compiled programs. Choose the schedule before binding, once
/// per frame. The general field remains valid for every binding.
pub(super) struct Schedule<P> {
    pub(super) general: Variant<P>,
    pub(super) temporal: Option<(
        pixelflow_core::lattice::materialize::BindingGuard,
        Variant<P>,
    )>,
}

/// The frame contract and the storage domains supported by this target.
pub(super) struct FrameRequest<'a> {
    pub extent: [u32; 2],
    pub params: &'a [pixelflow_core::Uniform],
    pub sampling: Option<pixelflow_core::lattice::materialize::Sampling>,
    pub domains: pixelflow_core::lattice::materialize::Domains,
    pub policy: Option<&'a SearchModel>,
}

impl<P> Schedule<P> {
    pub(super) fn compile(
        field: &Kernel,
        FrameRequest {
            extent,
            params,
            sampling,
            domains,
            policy,
        }: FrameRequest<'_>,
        mut compile: impl FnMut(
            &Kernel,
            &pixelflow_core::lattice::manifold::PlaneCache,
            &pixelflow_core::lattice::materialize::Decisions,
        ) -> Result<P, Box<dyn std::error::Error>>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        use pixelflow_core::lattice::materialize::Plan;
        let original = field;
        use pixelflow_core::lattice::materialize::{Sampling, platform_frame_model};
        let frames = match &sampling {
            Some(Sampling::Fixed(r)) => r.frames,
            Some(Sampling::Inferred(p)) => p.frames,
            // A changing argument can select the same exact specialization
            // more than once even when filtering has not been authorized.
            None if !params.is_empty() => core::num::NonZeroU32::MAX,
            None => core::num::NonZeroU32::MIN,
        };
        let model = policy.unwrap_or_else(|| platform_frame_model());
        let frame = model.focused("frame", field.term());
        let model = frame.as_ref();
        let ((general, decisions), guarded) = Plan::frame(
            field,
            pixelflow_core::lattice::materialize::Frame {
                extent,
                varying: params,
                sampling,
                frames,
                model,
                domains,
            },
        )
        .map_err(|e| format!("frame placement failed {e:?}"))?;
        let mut build =
            |kernel: &Kernel, decisions: &pixelflow_core::lattice::materialize::Decisions| {
                let reads = &kernel.link_signature().expanded.uniforms;
                let read = reads.iter().chain(decisions.uniforms());
                pixelflow_core::OpenArguments::none_beyond(read, params)?;
                let mut slots = Vec::new();
                for (i, param) in params.iter().enumerate() {
                    if reads.contains(&param.decl()) {
                        slots.push(i);
                    } else if matches!(domains, pixelflow_core::lattice::materialize::Domains::Paged(camera) if camera.contains(&param.identity()))
                    {
                        // A projection may use only one axis. These private
                        // schedule slots never enter the frame-input ABI.
                        continue;
                    } else if !original
                        .link_signature()
                        .expanded
                        .uniforms
                        .contains(&param.decl())
                    {
                        return Err(format!("unknown scene input {param:?}").into());
                    }
                }
                let cache = match policy {
                    Some(_) => decisions.prepare_shared_with_search(),
                    None => decisions.prepare_shared(),
                };
                let program = compile(kernel, &cache, decisions)?;
                Ok::<_, Box<dyn std::error::Error>>(Variant { program, slots })
            };
        let general = build(&general, &decisions)?;
        let temporal = match guarded {
            Some((guard, kernel, decisions)) => Some((guard, build(&kernel, &decisions)?)),
            None => None,
        };
        Ok(Self { general, temporal })
    }

    pub(super) fn guard(&self) -> Option<pixelflow_core::lattice::materialize::BindingGuard> {
        self.temporal.as_ref().map(|(g, _)| *g)
    }

    pub(super) fn programs(&self) -> impl Iterator<Item = (&P, &[usize])> {
        std::iter::once(&self.general)
            .chain(self.temporal.iter().map(|(_, v)| v))
            .map(|v| (&v.program, v.slots.as_slice()))
    }

    /// The program for `values`, and what to bind on it.
    ///
    /// # Panics
    ///
    /// Panics on a value its input does not take, naming it: here, at the
    /// caller's `bind`, before a frame is queued or a program locked.
    pub(super) fn select<'a, const N: usize>(
        &'a mut self,
        params: &'a [Uniform; N],
        values: &'a [f32; N],
    ) -> (&'a mut P, Bindings<'a>) {
        for (param, &value) in params.iter().zip(values) {
            if let Err(refused) = param.identity().admit(value) {
                panic!("{refused}");
            }
        }
        let variant = match &mut self.temporal {
            Some((guard, variant)) if guard.matches(values) => variant,
            _ => &mut self.general,
        };
        (
            &mut variant.program,
            Bindings {
                params,
                slots: &variant.slots,
                values,
            },
        )
    }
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
        Self {
            shifts,
            program: Lattice::new(extent).compile_pixels(field),
        }
    }

    /// Supply the selected local producers before taking frame snapshots.
    #[must_use]
    pub fn with_cache(mut self, cache: &pixelflow_core::lattice::manifold::PlaneCache) -> Self {
        self.program = self.program.with_cache(cache);
        self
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
        }
    }

    pub(super) fn with_tables(
        mut self,
        cache: &pixelflow_core::lattice::manifold::PlaneCache,
        tables: &pixelflow_core::lattice::materialize::Tables,
    ) -> Self {
        self.program = tables.attach(self.program, cache);
        self
    }

    pub(super) fn on_lattice(
        field: &Kernel,
        lattice: &Lattice,
        policy: Option<&SearchModel>,
    ) -> Self {
        Self {
            shifts: super::pixel::packed_shifts_of::<super::color::PlatformPixel>("compile_scene"),
            program: match policy {
                Some(model) => Manifold::compile_pixel_bands_with_search(
                    field,
                    pixelflow_core::lattice::manifold::Bands {
                        extent: lattice.extent,
                        rows: Manifold::DEFAULT_BAND_ROWS,
                    },
                    model,
                ),
                None => Manifold::compile_pixel_bands(
                    field,
                    lattice.extent,
                    Manifold::DEFAULT_BAND_ROWS,
                ),
            },
        }
    }

    /// The byte lanes this program's kernel packs into.
    #[must_use]
    pub fn shifts(&self) -> [u32; 4] {
        self.shifts
    }

    /// The pixel extents this manifold was compiled for.
    #[must_use]
    pub fn extent(&self) -> [u32; 2] {
        self.program.extent()
    }

    /// The kernel's arguments, in the order the block holds them.
    #[must_use]
    pub fn uniforms(&self) -> &[UniformDecl] {
        self.program.uniforms()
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
        assert!(
            self.program.uniforms().is_empty(),
            "this program has {} argument(s); supply a uniform block",
            self.program.uniforms().len()
        );
        PackedFrame {
            shifts: self.shifts,
            frame: self.program.with_inputs(inputs).into(),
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
            frame: self.program.with_inputs(inputs).with_uniforms(block).into(),
        }
    }
}

/// One frame of a packed program: the compiled manifold, the memory it reads,
/// and the values of the arguments it was bound with. Cheap to clone.
#[derive(Clone)]
pub struct PackedFrame {
    pub(crate) frame: Submission,
    shifts: [u32; 4],
}

impl PackedFrame {
    pub(super) fn from_bound(frame: Submission, shifts: [u32; 4]) -> Self {
        Self { frame, shifts }
    }
    /// The bound pixel program.
    #[must_use]
    pub fn manifold(&self) -> &Manifold {
        self.frame.as_ref()
    }

    /// The byte lanes these words are packed into.
    #[must_use]
    pub fn shifts(&self) -> [u32; 4] {
        self.shifts
    }

    /// The same compiled program with its arguments taken from `block` — how
    /// an animated scene stays compiled: the channel kernels read time as a
    /// [`Uniform`](pixelflow::ir::Uniform), the program is compiled once, and
    /// each frame writes its timestamp into a block. Baking the time into the
    /// kernel as a constant would recompile the scene every frame instead.
    ///
    /// # Panics
    ///
    /// Panics if `block` was laid out for a different program.
    #[must_use]
    pub fn with_uniforms(mut self, block: &UniformBlock) -> Self {
        self.frame = self.manifold().with_uniforms(block).into();
        self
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
        let cpu = PackedManifold {
            shifts,
            program: Lattice::new(extent).compile_pixels(&kernel),
        };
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
                        .collapse_int_rows(PlaneRegion::rows(W, 0, H), &mut plane, W);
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
    use pixelflow_core::Metal;
    use pixelflow_core::Uniform;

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
        let cpu = PackedManifold {
            shifts,
            program: Lattice::new(extent).compile_pixels(&kernel),
        };
        let cpu_compile = start.elapsed();
        let start = Instant::now();
        let mut gpu = Lattice::new(extent).on(Metal).compile_pixels(&kernel)?;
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
                .collapse_int_rows(PlaneRegion::rows(W, 0, H), &mut plane, W);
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
        let mut gpu = Lattice::new(extent).on(Metal).compile_pixels(&kernel)?;
        let mut plane = vec![0; (w * h) as usize];
        for (frame, t) in times.into_iter().enumerate() {
            args.set(time, t)?;
            gpu.set(time, t)?;
            cpu.with_uniforms(&args).collapse_int_rows(
                PlaneRegion::rows(w as usize, 0, h as usize),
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
