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
//! words ([`pixelflow_ir::Bits::select`] — the blend the hardware already
//! does). That is the difference between a scene the emitter can short-circuit
//! and one it cannot: with four `If`s sharing a mask, everything either arm
//! computes is shared from each `If`'s point of view, and none of it can be
//! skipped.
//!
//! The layer below ([`pixelflow_core::Manifold`]) is the same object with
//! one channel and no pack — it knows lattices, buffers and bit patterns and
//! nothing about colour. This is where byte lanes and pixel formats begin.

use pixelflow_core::lattice::materialize::SearchModel;
use pixelflow_core::{Lattice, Manifold, PlaneRegion, Uniform, UniformBlock};
use pixelflow_ir::Kernel;
use pixelflow_ir::arena::UniformDecl;

use super::contract::surface::Submission;
use crate::colors::Rgba;
pub use crate::colors::{ColorCube, color_cube_for};
#[cfg(test)]
use pixelflow_core::KernelFn;

#[cfg(all(feature = "metal", target_os = "macos"))]
mod surface {
    use super::*;
    /// Compile for the BGRA IOSurface used by the macOS platform driver.
    pub fn compile_surface(
        color: &Rgba,
        extent: [u32; 2],
    ) -> Result<
        pixelflow_codegen::metal::Program<pixelflow_codegen::metal::Surface>,
        Box<dyn std::error::Error>,
    > {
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
    /// [`Uniform`](pixelflow_ir::Uniform), the program is compiled once, and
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
mod tests {
    use super::*;
    use crate::test_support::{owned_term, program_digest};
    use pixelflow_core::Lattice;
    use pixelflow_ir::ExprData;
    use pixelflow_ir::OpKind;
    use pixelflow_ir::arena::{ExprArena, ExprId};
    use pixelflow_search::runtime::optimize_runtime;

    const RGBA: [u32; 4] = [0, 8, 16, 24];
    const BGRA: [u32; 4] = [16, 8, 0, 24];

    #[test]
    fn static_color_channels_keep_their_own_spatial_factors() {
        use pixelflow_core::{PlaneRegion, lattice::materialize::Plan};
        let ink = |axis: Kernel| (0..12).fold(axis, |v, _| v.sin()).abs();
        let color = Rgba::new(ink(Kernel::y()), ink(Kernel::x()), 0.25, 1.);
        let size = [960, 540];
        let lattice = Lattice::new(size);
        for shifts in [RGBA, BGRA] {
            let packed = packed_kernel(&color, shifts);
            let plan = Plan::discover(&packed);
            let (open, choices) = plan.deferred_pixels(size);
            let cache = choices.prepare();
            assert_eq!(cache.samples(), (0, 1500));
            let closed = plan.pixel_program(size);
            assert_eq!(
                closed
                    .buffer_data()
                    .map(|(_, data)| data.len())
                    .sum::<usize>(),
                1500
            );
            let browser = pixelflow_codegen::web::pixels(&closed, size, &[]).unwrap();
            assert_eq!(browser.tables.len(), 1500 * size_of::<f32>());
            assert!(browser.wasm().unwrap().starts_with(b"\0asm"));
            assert!(browser.wgsl().unwrap().contains("@fragment"));
            let [live, eager, deferred] = [
                lattice.compile(&packed),
                lattice.compile(&closed),
                lattice.compile(&open).with_cache(&cache),
            ]
            .map(|program| {
                let mut pixels = vec![0; 960 * 540];
                program.collapse_int_rows(PlaneRegion::rows(960, 0, 540), &mut pixels, 960);
                pixels
            });
            assert!(live == eager && live == deferred);
            assert!(live.iter().all(|word| word >> 24 == 255));
            assert_eq!(cache.samples(), (1500, 1500));
        }
    }

    #[test]
    fn color_cube_applies_directly_to_fields() {
        let [r, g, b, a] = leaf(&two_colours()[0]);
        let rgba = ColorCube.at(&r, &g, &b, &a);
        let bgra = ColorCube.at(b, g, r, a);
        for (word, shifts) in [(rgba, RGBA), (bgra, BGRA)] {
            assert_eq!(
                words(&word.into_kernel(), 17),
                words(&packed_kernel(&two_colours()[0], shifts), 17)
            );
        }
    }

    #[test]
    fn color_cube_composes_through_three_dimensions() {
        use crate::render::color::{Bgra8, Rgba8};
        let k = Kernel::constant;
        let rgba = KernelFn::new(|[u, v, t]: [Kernel; 3]| [u, v, t, Kernel::constant(1.0)]);
        let plane =
            KernelFn::new(|[x, y]: [Kernel; 2]| [x.mul(&k(0.125)), y.mul(&k(0.25)), k(0.5)]);
        let reference = Rgba::new(
            Kernel::x().mul(&k(0.125)),
            Kernel::y().mul(&k(0.25)),
            k(0.5),
            k(1.0),
        );
        for (cube, shifts) in [
            (color_cube_for::<Rgba8>().at(rgba).at(plane).field(), RGBA),
            (color_cube_for::<Bgra8>().at(rgba).at(plane).field(), BGRA),
        ] {
            let lattice = Lattice::frame(17, 7);
            let render = |kernel: Kernel| {
                lattice
                    .bake(&kernel)
                    .buffer()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                render(cube.into_kernel()),
                render(packed_kernel(&reference, shifts))
            );
        }
    }

    #[test]
    fn color_cube_keeps_one_packed_choice() {
        let [_, color] = two_colours();
        let field = packed_kernel(&color, BGRA);
        let (arena, _) = owned_term(&field);
        assert_eq!(
            arena
                .dag()
                .iter()
                .filter(|n| matches!((n.get(), n.child_count()), (ExprData::Op(OpKind::If), 3)))
                .count(),
            1
        );
        let expected: Vec<_> = (0..17)
            .map(|x| {
                let x = x as f32;
                let rgb = if x < 3.0 {
                    [x * 0.125, 0., x * 0.03125, 0.]
                } else {
                    [0., x * 0.5, x * 0.015625, (x + 1.) * 0.0625]
                };
                pack_scalar(rgb, BGRA)
            })
            .collect();
        assert_eq!(words(&field, 17), expected);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    mod metal_tests {
        use super::*;
        #[test]
        #[ignore = "requires a Metal device"]
        fn color_cube_metal_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
            let [_, color] = two_colours();
            let extent = [17, 7];
            let mut expected = vec![0; 17 * 7];
            PackedManifold::compile(&color, BGRA, extent)
                .frame()
                .collapse_rows(PlaneRegion::rows(17, 0, 7), &mut expected, 17);
            let mut gpu = Lattice::new(extent)
                .on(pixelflow_core::Metal)
                .compile_pixels(&packed_kernel(&color, BGRA))?;
            assert_eq!(gpu.collapse()?, expected);
            Ok(())
        }
    }

    #[test]
    #[should_panic(expected = "permutation")]
    fn color_cube_rejects_duplicate_lanes() {
        let _invalid = packed_kernel(&Rgba::opaque_gray(0.5), [0, 8, 8, 24]);
    }

    /// The packed words a kernel produces over a `w × 1` strip. The root is
    /// int-domain, so the lane's bit pattern IS the pixel.
    fn words(kernel: &Kernel, w: usize) -> Vec<u32> {
        Lattice::frame(w, 1)
            .bake(kernel)
            .buffer()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// The four channels of a colour that has no choice in it.
    fn leaf(color: &Rgba) -> [Kernel; 4] {
        color.fold(&|channels| channels.clone(), &|_, _, _| {
            panic!("this colour is a choice, not a leaf")
        })
    }

    /// **The equality S3b rests on.** Choosing between two packed words is
    /// choosing between each of their channels: `If` is a lanewise
    /// bitwise blend and the pack is lanewise, so the not-taken arm's bytes
    /// are masked away whole. Bit-exact, under both byte orders — which is
    /// why one `If` over a whole colour draws the same picture as four, and
    /// why no golden moves when the colour becomes a tree.
    #[test]
    fn temporal_program_requires_exact_binding_bits() {
        for default in [0., 0.25, -1.] {
            let params = [(); 2].map(|_| pixelflow_core::Uniform::new(default));
            let input = Kernel::x().mul(&Kernel::y()).mul(&params[1].kernel());
            let heavy = (0..12).fold(input, |v, _| v.sin());
            let field = heavy.add(&params[0].kernel());
            let mut schedule = Schedule::compile(
                &field,
                crate::render::packed::FrameRequest {
                    extent: [17, 3],
                    params: &params,
                    sampling: None,
                    domains: pixelflow_core::lattice::materialize::Domains::Spatial,
                    policy: None,
                },
                |kernel, _, _| Ok(kernel.uniforms().len()),
            )
            .unwrap();
            for offset in [0., 0.25, -0., -1., 0.] {
                let frame = [7., offset];
                let (arity, args) = schedule.select(&params, &frame);
                let repeated = offset.to_bits() == default.to_bits();
                let values: Vec<_> = args.iter().map(|(_, v)| v.to_bits()).collect();
                assert_eq!(*arity, values.len());
                assert_eq!(
                    values,
                    [7f32.to_bits(), offset.to_bits()][..if repeated { 1 } else { 2 }]
                );
            }
        }
    }

    #[test]
    fn selecting_packed_words_is_selecting_the_channels() {
        let k = Kernel::constant;
        let ramp = |scale: f32| Kernel::x().mul(&k(scale / 8.0));
        let a = Rgba::new(ramp(1.0), k(0.25), k(0.5), k(1.0));
        let b = Rgba::new(k(0.75), ramp(0.5), k(0.125), k(1.0));
        // A mask that is neither uniform nor aligned to a SIMD batch, so the
        // two forms are compared where the blend actually blends.
        let mask = Kernel::x().lt(&k(3.0));

        let (ca, cb) = (leaf(&a), leaf(&b));
        let per_channel = Rgba::new(
            mask.select(&ca[0], &cb[0]),
            mask.select(&ca[1], &cb[1]),
            mask.select(&ca[2], &cb[2]),
            mask.select(&ca[3], &cb[3]),
        );
        let one_if = a.select(&mask, &b);

        for shifts in [RGBA, BGRA] {
            assert_eq!(
                words(&packed_kernel(&one_if, shifts), 8),
                words(&packed_kernel(&per_channel, shifts), 8),
                "one select on the words disagrees with four on the channels, \
                 shifts {shifts:?}"
            );
        }
    }

    /// A leaf colour and a choice between it and another, every channel
    /// varying by lane so that no byte folds to a literal before it is
    /// shifted: the program keeps all three shifts.
    fn two_colours() -> [Rgba; 2] {
        let k = Kernel::constant;
        let (x, y) = (Kernel::x(), Kernel::y());
        let a = Rgba::new(
            x.mul(&k(0.125)),
            y.mul(&k(0.0625)),
            x.add(&y).mul(&k(0.03125)),
            x.mul(&y).mul(&k(0.001)),
        );
        let b = Rgba::new(
            y.mul(&k(0.25)),
            x.mul(&k(0.5)),
            x.sub(&y).mul(&k(0.015625)),
            x.add(&k(1.0)).mul(&k(0.0625)),
        );
        let chosen = a.select(&x.lt(&k(3.0)), &b);
        [a, chosen]
    }

    /// The counts of every `Shl` the program reaches from `root`, one entry per
    /// shift node, ascending.
    fn shift_counts(arena: &ExprArena, root: ExprId) -> Vec<u32> {
        let mut counts = Vec::new();
        for n in arena.at(root).descendants() {
            let n_kids = n.kids();
            if let (ExprData::Op(OpKind::Shl), &[_, count]) = (n.get(), &*n_kids) {
                match count.get() {
                    ExprData::Const(pixelflow_ir::Lit::Real(c)) => counts.push(*c as u32),
                    other => panic!("a shift's count is {other:?}, not a real literal"),
                }
            }
        }
        counts.sort_unstable();
        counts
    }

    /// **What the optimizer selects for the packed frame program is pinned,
    /// under both pixel orders.** The shift is the one production operator
    /// with a static count parameter, and the packed program is its only
    /// user: no font or scene kernel has one. How the e-graph holds that
    /// parameter changes the classes the program inserts to, the tier and
    /// class cap it saturates under, and the order equal-cost classes settle
    /// in, and this is the only gate that sees any of it.
    ///
    /// Three programs, so that the pin reaches past the small ones: a leaf
    /// colour, a choice between two, and the chrome sphere over a checker
    /// floor, whose saturation stops at the class cap. Each is pinned as the
    /// arena the choices materialize to, through the runtime tier's entry on
    /// the kernel's term (what `jit_cache::compile` hands the optimizer), as
    /// a structural digest rather than machine-code bytes: the same program
    /// on every ISA tier.
    ///
    /// A digest could go on pinning a program that lost its shifts, or
    /// duplicated them, so the shifts are checked first: the multiset of
    /// counts on the arena handed in and on the selected one is the one
    /// recorded in [`SHIFT_COUNTS`], counted per shift node.
    #[test]
    fn the_packed_program_selects_what_it_selected() {
        let observed: Vec<(usize, [u32; 4], u64)> = pinned_colours()
            .iter()
            .enumerate()
            .flat_map(|(which, color)| [RGBA, BGRA].map(|shifts| (which, color, shifts)))
            .map(|(which, color, shifts)| {
                let kernel = packed_kernel(color, shifts);
                let (arena, root) = owned_term(&kernel);
                let optimized =
                    optimize_runtime(kernel.term(), pixelflow_ir::LatticeShape::new(FRAME))
                        .unwrap_or_else(|_| {
                            panic!("colour {which}, shifts {shifts:?}: the program declined")
                        });
                let (out, out_root) = &*optimized;
                for (side, counts) in [
                    ("handed in", shift_counts(&arena, root)),
                    ("selected", shift_counts(out, *out_root)),
                ] {
                    assert_eq!(
                        counts, SHIFT_COUNTS[which],
                        "colour {which}, shifts {shifts:?}: the program {side} holds other \
                         shifts than the ones recorded"
                    );
                }
                if which == 2 {
                    assert!(
                        out.dag()
                            .iter()
                            .any(|n| n.kind() == pixelflow_ir::OpKind::NegMulAdd),
                        "chrome scene should fuse subtract-product into NegMulAdd"
                    );
                    // Only what the root reaches: the arena holds more than the program.
                    let (mut pending, mut seen) = (vec![*out_root], Vec::new());
                    while let Some(id) = pending.pop() {
                        if seen.contains(&id) {
                            continue;
                        }
                        seen.push(id);
                        pending.extend(out.at(id).children().map(|child| out.id_of(child)));
                    }
                    assert!(
                        seen.iter()
                            .any(|&id| out.at(id).kind() == pixelflow_ir::OpKind::AbsDiff),
                        "chrome scene should fuse the magnitude of a difference into AbsDiff"
                    );
                }
                (which, shifts, program_digest(out, *out_root))
            })
            .collect();
        assert_eq!(
            observed, SELECTED_PACKED_DIGESTS,
            "(colour, shifts, digest): the optimizer selected other programs than the \
             ones recorded"
        );
    }

    /// The programs the pin covers: the two small ones, then the chrome scene.
    fn pinned_colours() -> [Rgba; 3] {
        let [leaf, choice] = two_colours();
        [leaf, choice, chrome()]
    }

    /// The nonzero shift counts [`shift_counts`] reads off each of [`pinned_colours`]
    /// before and after optimization. The low byte needs no shift.
    /// A choice shifts each arm's other channels, so
    /// it holds two of each nonzero shift. The chrome sphere's leaves share one
    /// alpha, the literal `1.0`, so its shift by 24 is one node.
    const SHIFT_COUNTS: [&[u32]; 3] = [
        &[8, 16, 24],
        &[8, 8, 16, 16, 24, 24],
        &[8, 8, 8, 8, 16, 16, 16, 16, 24],
    ];

    /// `(colour, shifts, digest)` in [`pinned_colours`] order, each under
    /// `RGBA` then `BGRA`: the selection the production optimizer makes for
    /// these programs.
    // See docs/results/2026-12-27-absolute-fusions.md for the program comparison.
    const SELECTED_PACKED_DIGESTS: [(usize, [u32; 4], u64); 6] = [
        (0, RGBA, 0x1d81_d146_6fb1_7245),
        (0, BGRA, 0x6c1a_f343_6e85_cc43),
        (1, RGBA, 0xe5e3_11b4_6c97_35ac),
        (1, BGRA, 0x83ea_109e_93ce_a90c),
        (2, RGBA, 0xb7c3_00db_1c6f_5c81),
        (2, BGRA, 0x5494_6eef_65aa_6243),
    ];

    /// A scene whose clock is an argument at its default draws a plausible
    /// picture — frozen at time zero — so nothing downstream can notice it.
    /// `frame` refuses it instead, and this is the check that keeps the
    /// refusal: without it the mistake is invisible to every job we run.
    #[test]
    #[should_panic(expected = "this program has 1 argument(s)")]
    fn binding_a_scene_without_its_arguments_is_refused() {
        let clock = pixelflow_core::Uniform::new(0.0);
        let k = Kernel::constant;
        let color = Rgba::new(clock.kernel(), k(0.0), k(0.0), k(1.0));
        let _refused = PackedManifold::compile(&color, RGBA, [4, 1]).frame();
    }

    /// The other half: the same program binds once a block carries the
    /// argument, so the refusal is a missing block and not a ban on scenes
    /// that have one.
    #[test]
    fn the_same_scene_binds_with_a_block() {
        let clock = pixelflow_core::Uniform::new(0.0);
        let k = Kernel::constant;
        let color = Rgba::new(clock.kernel(), k(0.0), k(0.0), k(1.0));
        let program = PackedManifold::compile(&color, RGBA, [4, 1]);
        let mut block = program.block();
        block.set(clock, 1.0).expect("the clock is the argument");
        assert_eq!(program.frame_with(&block).shifts(), RGBA);
    }

    /// The two byte orders are the same pixels in a different arrangement, so
    /// a test that passed by packing everything into one lane would not
    /// notice. This one does.
    #[test]
    fn the_two_byte_orders_disagree_about_where_red_goes() {
        let k = Kernel::constant;
        let red = Rgba::new(k(1.0), k(0.0), k(0.0), k(1.0));
        assert_eq!(words(&packed_kernel(&red, RGBA), 1)[0], 0xff00_00ff);
        assert_eq!(
            words(&packed_kernel(&red, BGRA), 1)[0],
            0xff00_0000 | 0xff_0000
        );
    }

    // -- The code a scene compiles to ---------------------------------------
    //
    // A guarded `If` and a blended one produce the same picture, so no golden
    // sees a scene lose a branch; it only gets slower — the chrome sphere ran
    // 3.5x slower on AVX-512 and 2.6x on AVX2 when its arms lost their
    // contiguity (docs/results/2026-10-03-guard-structure-baseline.md). What
    // the compile emits is the output that does see it, so the tests below
    // read the code through `jit_cache::compile`, the entry a
    // [`PackedManifold`] compiles by.

    /// The frame the scenes compile at: the size the throughput numbers are
    /// quoted for.
    const FRAME: [u32; 2] = [1920, 1080];

    fn ray() -> crate::scene3d::Ray {
        crate::scene3d::Ray::through_screen(FRAME[0] as f32, FRAME[1] as f32)
    }

    fn sphere_hit(ray: &crate::scene3d::Ray) -> crate::scene3d::Hit {
        let k = Kernel::constant;
        crate::scene3d::Sphere::new([k(0.0), k(0.0), k(4.0)], k(1.0)).hit(ray)
    }

    /// The floor checker under the sky: what one ray sees of the world.
    fn world(ray: &crate::scene3d::Ray) -> Rgba {
        use crate::scene3d::{Plane, checker, sky};
        let floor = Plane::at_height(Kernel::constant(-1.0)).hit(ray);
        floor.select(
            &checker(&floor.point()[0], &floor.point()[2], &floor.footprint()),
            &sky(ray),
        )
    }

    /// A chrome sphere over a checker floor, reflecting the floor and sky:
    /// the sphere's `If`, and a world's `If`s on each side of it.
    fn chrome() -> Rgba {
        let ray = ray();
        let sphere = sphere_hit(&ray);
        let mirrored = ray.reflected(sphere.normal());
        sphere.select(&world(&mirrored), &world(&ray))
    }

    /// `color`'s packed program as this host's tier emits it for a frame.
    fn code_of(color: &Rgba) -> Vec<u8> {
        pixelflow_codegen::jit_cache::compile(
            &packed_kernel(color, RGBA),
            pixelflow_ir::LatticeShape::new(FRAME),
        )
        .expect("compile")
        .kernel
        .as_bytes()
        .to_vec()
    }

    /// Compare independent fields under the same pitched, single-threaded traversal.
    #[test]
    #[ignore = "release CPU scheduling benchmark"]
    fn column_schedules() {
        use std::time::Instant;
        let k = Kernel::constant;
        let x = Kernel::x().mul(&k(1.0 / 1920.));
        let y = Kernel::y().mul(&k(1.0 / 1080.));
        let dx = x.sub(&k(0.5));
        let dy = y.sub(&k(0.5));
        let radius = dx.mul(&dx).add(&dy.mul(&dy)).sqrt();
        let gradient = Rgba::from([x.clone(), y.clone(), x.mul(&y), k(1.)]);
        let circle = Rgba::from([radius.clone(), radius.clone(), radius.clone(), k(1.)]);
        let waves = Rgba::from([
            x.mul(&k(17.)).add(&y).sin(),
            radius.mul(&k(50.)).cos(),
            y.clone(),
            k(1.),
        ]);
        let shader = Rgba::from(super::psychedelic::channels(
            1920,
            1080,
            pixelflow_core::Uniform::new(1.25),
        ));
        let pitch = 1920 + 16;
        let mut pixels = vec![0xdead_beef; pitch * 1080];
        let mut fields = vec![
            ("gradient".to_owned(), gradient),
            ("circle".to_owned(), circle),
            ("waves".to_owned(), waves),
            ("floor".to_owned(), world(&ray())),
            ("chrome".to_owned(), chrome()),
            ("psychedelic".to_owned(), shader),
        ];
        let dump = std::env::var_os("PF_SCHEDULE_IMAGES");
        if dump.is_some() {
            for depth in [1, 3, 6, 10] {
                let mut a = x.clone();
                let mut b = y.clone();
                let mut c = radius.clone();
                for _ in 0..depth {
                    a = a.mul(&a).add(&y).mul(&k(0.5));
                    b = x.add(&k(1.)).div(&b.add(&k(1.)));
                    c = c.add(&x).sqrt();
                }
                for (kind, channels) in [
                    ("poly", [a.clone(), x.clone(), y.clone(), k(1.)]),
                    ("ratio", [b.clone(), x.clone(), y.clone(), k(1.)]),
                    ("roots", [c.clone(), x.clone(), y.clone(), k(1.)]),
                    ("mixed", [a, b, c, k(1.)]),
                ] {
                    fields.push((format!("{kind}{depth}"), Rgba::from(channels)));
                }
            }
        }
        for (name, color) in fields {
            if let Some(dir) = &dump {
                std::fs::write(
                    std::path::Path::new(dir).join(format!("{name}.bin")),
                    code_of(&color),
                )
                .expect("write schedule candidate");
            }
            let program = PackedManifold::compile(&color, RGBA, FRAME);
            let frame = program.frame_with(&program.block());
            let mut samples = Vec::new();
            for i in 0..35 {
                let start = Instant::now();
                frame.collapse_rows(PlaneRegion::rows(1920, 0, 1080), &mut pixels, pitch);
                let elapsed = start.elapsed();
                std::hint::black_box(&pixels);
                if i >= 5 {
                    samples.push(elapsed);
                }
            }
            samples.sort_unstable();
            assert!(
                pixels
                    .chunks_exact(pitch)
                    .all(|row| row[1920..].iter().all(|&p| p == 0xdead_beef))
            );
            let checksum = pixels
                .iter()
                .fold(0u64, |a, &v| a.rotate_left(5).wrapping_add(u64::from(v)));
            eprintln!(
                "{name} {} {checksum:x} {}",
                samples[15].as_nanos(),
                code_of(&color).len()
            );
        }
    }

    /// The jet tier ran geometry once and carried colour as an opaque packed
    /// `Discrete` because running the geometry once per channel cost 3x. Four
    /// channel kernels are four separate expressions over the *same*
    /// geometry, so that saving is now a property of the compiler rather than
    /// of the scene's shape: the four copies hash-cons into one e-class and
    /// the geometry is emitted once.
    ///
    /// Measured as emitted code size, which is exact and has no timing
    /// variance: a four-channel chrome sphere against the same scene with one
    /// channel live. Duplicated geometry would show up as a multiple, not a
    /// margin.
    #[test]
    fn four_channels_share_one_geometry() {
        let four = chrome();
        // The same scene with one channel live: every leaf keeps its red and
        // zeroes the rest, so the geometry and the choice are the same
        // expression.
        let k = Kernel::constant;
        let one = four.map_channels(&|ch| [ch[0].clone(), k(0.0), k(0.0), k(1.0)]);
        let (four, one) = (code_of(&four).len(), code_of(&one).len());
        let ratio = four as f64 / one as f64;
        assert!(
            ratio < 2.0,
            "four channels emitted {ratio:.2}x the code of one ({four} bytes against \
             {one}), which is the geometry being emitted per channel rather than shared"
        );
    }
}

#[cfg(test)]
use super::psychedelic;

#[cfg(test)]
mod cpu_comparison {
    use super::*;
    use pixelflow_core::Uniform;
    use pixelflow_ir::LatticeShape;

    #[test]
    #[ignore = "writes the CPU JIT images to PIXELFLOW_COMPARE_DIR"]
    fn psychedelic_cpu_code() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::var_os("PIXELFLOW_COMPARE_DIR").ok_or("set PIXELFLOW_COMPARE_DIR")?;
        let color = Rgba::from(psychedelic::channels(1920, 1080, Uniform::new(0.)));
        let kernel = packed_kernel(&color, [16, 8, 0, 24]);
        for height in [8, 1080] {
            let shape = LatticeShape::new([1920, height]);
            let linked = pixelflow_codegen::jit_cache::compile(&kernel, shape)?;
            std::fs::write(
                std::path::Path::new(&dir).join(format!("cpu-{height}.bin")),
                linked.kernel.as_bytes(),
            )?;
        }
        Ok(())
    }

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
