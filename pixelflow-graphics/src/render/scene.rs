//! # Scenes and frame targets
//!
//! For CPU playback, [`LinkedScene::scene`] schedules a built [`SceneLibrary`]
//! on a lattice. [`CpuField::bake`] prepares that library at build time.
//! [`SceneLattice`] explicitly compiles a raw color field for a backend and extent.
//! [`SceneProgram::bind`] captures the uniform values for one submission.
//! CPU scenes write packed words directly to the destination. Workers
//! claim horizontal bands and fill each with a row traversal or complete
//! tiles. The frame's [`Pixel`] type determines byte order.
//!
//! A [`Scene::CellGrid`] covers a grid and a constant border. The
//! [`CellGridView`](crate::render::cell_grid::CellGridView) specializes
//! metrics at resize. [`compile_cell_grid_for`] supports animated metrics.
//!
//! On macOS with the `metal` feature, the runtime's [`RenderTarget`]
//! implementation can also submit a Metal scene to a BGRA surface. On WASI,
//! it can submit a WebGPU scene to the browser canvas surface.

use crate::colors::Rgba;
use crate::render::Pixel;
use crate::render::cell_grid::{CellGridPackedFrame, CellGridPackedManifold};
use crate::render::color::PlatformPixel;
use crate::render::frame::Frame;
use crate::render::packed::{PackedFrame, PackedManifold};
use core::ops::DerefMut;

pub use super::contract::*;

/// Storage that can surrender exclusive ownership of a frame during a render.
pub trait RenderTarget<P: Pixel>: DerefMut<Target = [P]> + Sized {
    /// Return the same frame with the completed scene.
    fn render_scene(mut frame: Frame<P, Self>, scene: &Scene, threads: usize) -> Frame<P, Self> {
        scene.render(&mut frame, threads);
        frame
    }
}

#[cfg(not(any(all(feature = "metal", target_os = "macos"), target_arch = "wasm32")))] // cfg-encapsulation: fallback target impl
mod host_targets {
    use super::*;
    impl<P: Pixel, M: DerefMut<Target = [P]>> RenderTarget<P> for M {}
}
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    use super::{Pixel, RenderTarget};
    impl<P: Pixel> RenderTarget<P> for Vec<P> {}
    impl<P: Pixel> RenderTarget<P> for Box<[P]> {}
    use super::{Rgba, Scene};
    use pixelflow_codegen::metal::{Program, Surface};
    use pixelflow_core::Uniform;
    use std::sync::{Arc, Mutex, MutexGuard};

    /// Compiled lattice shared by queued frames, with fixed uniform identities.
    pub struct MetalScene<const N: usize> {
        extent: [u32; 2],
        schedule: crate::render::packed::Schedule<Arc<Mutex<Program<Surface>>>>,
        params: [Uniform; N],
    }
    impl super::SceneLattice for pixelflow_core::Lattice<pixelflow_core::Metal> {
        type Program<const N: usize> = MetalScene<N>;
        fn compile_scene_with<const N: usize>(
            &self,
            color: &Rgba,
            params: [Uniform; N],
            sampling: Option<impl Into<super::Sampling>>,
        ) -> Result<Self::Program<N>, Box<dyn std::error::Error>> {
            let field = crate::render::packed::surface_kernel(color);
            crate::render::contract::check_inputs(&field, &[])?;
            let schedule = crate::render::packed::Schedule::compile(
                &field,
                crate::render::packed::FrameRequest {
                    extent: self.extent,
                    params: &params,
                    sampling: sampling.map(Into::into),
                    domains: pixelflow_core::lattice::materialize::Domains::Spatial,
                    policy: None,
                },
                |kernel, cache, _| {
                    self.compile_surface(&cache.capture(kernel))
                        .map(|p| Arc::new(Mutex::new(p)))
                },
            )?;
            Ok(MetalScene {
                extent: self.extent,
                schedule,
                params,
            })
        }
    }
    impl<const N: usize> super::SceneProgram<N> for MetalScene<N> {
        /// Snapshot every changing input before submitting the scene.
        fn bind(&mut self, values: [f32; N]) -> Scene {
            let (program, args) = self.schedule.select(&self.params, &values);
            Scene::Metal(MetalFrame {
                extent: self.extent,
                program: program.clone(),
                args: args.iter().collect(),
            })
        }
    }

    /// Immutable bindings for one submission.
    #[derive(Clone)]
    pub struct MetalFrame {
        extent: [u32; 2],
        program: Arc<Mutex<Program<Surface>>>,
        args: Vec<(Uniform, f32)>,
    }
    impl MetalFrame {
        /// Texture size required by this dispatch.
        #[must_use]
        pub fn extent(&self) -> [u32; 2] {
            self.extent
        }
        /// Bind on the rendering thread and retain exclusive access through completion.
        pub fn program(&self) -> MutexGuard<'_, Program<Surface>> {
            let mut program = self.program.lock().expect("Metal renderer poisoned");
            for &(arg, value) in &self.args {
                program.set(arg, value).expect("bind Metal scene uniform");
            }
            program
        }
    }
}
#[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: device exports
pub use metal::{MetalFrame, MetalScene};

#[cfg(target_arch = "wasm32")]
mod webgpu {
    use super::{Pixel, RenderTarget, Rgba, Scene};
    use pixelflow_codegen::webgpu::{Program, Surface};
    use pixelflow_core::Uniform;
    use std::sync::{Arc, Mutex, MutexGuard};

    impl<P: Pixel> RenderTarget<P> for Vec<P> {}
    impl<P: Pixel> RenderTarget<P> for Box<[P]> {}

    /// Compiled WebGPU lattice shared by queued frames, with fixed uniform identities.
    pub struct WebGpuScene<const N: usize> {
        extent: [u32; 2],
        schedule: crate::render::packed::Schedule<Arc<Mutex<Program<Surface>>>>,
        params: [Uniform; N],
    }

    impl super::SceneLattice for pixelflow_core::Lattice<pixelflow_core::WebGpu> {
        type Program<const N: usize> = WebGpuScene<N>;
        fn compile_scene_with<const N: usize>(
            &self,
            color: &Rgba,
            params: [Uniform; N],
            sampling: Option<impl Into<super::Sampling>>,
        ) -> Result<Self::Program<N>, Box<dyn std::error::Error>> {
            let field = crate::render::packed::packed_kernel(color, [0, 8, 16, 24]);
            crate::render::contract::check_inputs(&field, &[])?;
            let schedule = crate::render::packed::Schedule::compile(
                &field,
                crate::render::packed::FrameRequest {
                    extent: self.extent,
                    params: &params,
                    sampling: sampling.map(Into::into),
                    domains: pixelflow_core::lattice::materialize::Domains::Spatial,
                    policy: None,
                },
                |kernel, cache, _| {
                    self.compile_surface(&cache.capture(kernel))
                        .map(|p| Arc::new(Mutex::new(p)))
                },
            )?;
            Ok(WebGpuScene {
                extent: self.extent,
                schedule,
                params,
            })
        }
    }

    impl<const N: usize> super::SceneProgram<N> for WebGpuScene<N> {
        /// Snapshot every changing input before submitting the scene.
        fn bind(&mut self, values: [f32; N]) -> Scene {
            let (program, args) = self.schedule.select(&self.params, &values);
            Scene::WebGpu(WebGpuFrame {
                extent: self.extent,
                program: program.clone(),
                args: args.iter().collect(),
            })
        }
    }

    /// Immutable bindings for one WebGPU submission.
    #[derive(Clone)]
    pub struct WebGpuFrame {
        extent: [u32; 2],
        program: Arc<Mutex<Program<Surface>>>,
        args: Vec<(Uniform, f32)>,
    }

    impl WebGpuFrame {
        /// Surface size required by this submission.
        #[must_use]
        pub fn extent(&self) -> [u32; 2] {
            self.extent
        }

        /// Bind on the rendering thread and retain exclusive access through completion.
        pub fn program(&self) -> MutexGuard<'_, Program<Surface>> {
            let mut program = self.program.lock().expect("WebGPU renderer poisoned");
            for &(arg, value) in &self.args {
                program.set(arg, value).expect("bind WebGPU scene uniform");
            }
            program
        }
    }
}
#[cfg(target_arch = "wasm32")] // cfg-encapsulation: device exports
pub use webgpu::{WebGpuFrame, WebGpuScene};

/// A frame's compiled program and input bindings. Use [`Scene::render`]
/// for CPU scenes or submit to a compatible [`RenderTarget`].
#[derive(Clone)]
pub enum Scene {
    /// A snapshot of a Metal surface program and its uniforms.
    #[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: Metal variant
    Metal(MetalFrame),
    /// A snapshot of a WebGPU surface program and its uniforms.
    #[cfg(target_arch = "wasm32")] // cfg-encapsulation: WebGPU variant
    WebGpu(WebGpuFrame),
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
            #[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: Metal debug
            Self::Metal(_) => f.write_str("Scene::Metal"),
            #[cfg(target_arch = "wasm32")] // cfg-encapsulation: WebGPU debug
            Self::WebGpu(_) => f.write_str("Scene::WebGpu"),
            Self::Packed(_) => f.debug_tuple("Scene::Packed").finish(),
            Self::CellGrid(_) => f.debug_tuple("Scene::CellGrid").finish(),
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod packed_render {
    use super::*;

    pub(super) fn render<P: Pixel + Send, M: DerefMut<Target = [P]>>(
        packed: &PackedFrame,
        frame: &mut Frame<P, M>,
        num_threads: usize,
    ) {
        render_bands(
            packed.shifts(),
            crate::render::raster::Rasterizers::pixel_claims(
                packed.manifold(),
                frame.width,
                frame.pitch(),
                frame.height,
            ),
            frame,
            num_threads,
            |pool, pixels, width, pitch| pool.pixels(packed.manifold(), pixels, width, pitch),
        );
    }

    pub(super) fn render_cell_grid<P: Pixel + Send, M: DerefMut<Target = [P]>>(
        grid: &CellGridPackedFrame,
        frame: &mut Frame<P, M>,
        num_threads: usize,
    ) {
        render_bands(
            grid.shifts(),
            frame.height.div_ceil(grid.band_rows()),
            frame,
            num_threads,
            |pool, pixels, width, pitch| {
                pool.render(pixels, pitch, grid.band_rows(), |rows, out| {
                    // SAFETY: restore the worker's mode before returning the loan.
                    let _guard = unsafe { pixelflow_core::FastMathGuard::new() };
                    grid.collapse_rows(
                        pixelflow_core::IndexRange::new(0, rows.start, width, rows.len()),
                        out,
                        pitch,
                    );
                })
            },
        );
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod packed_render {
    use super::*;

    pub(super) fn render<P: Pixel + Send, M: DerefMut<Target = [P]>>(
        packed: &PackedFrame,
        frame: &mut Frame<P, M>,
        _num_threads: usize,
    ) {
        let (width, height, pitch) = (frame.width, frame.height, frame.pitch());
        if width == 0 || height == 0 {
            return;
        }
        assert_eq!(
            P::packed_shifts(),
            Some(packed.shifts()),
            "packed frame format does not match the shifts its kernel packed \
             for — compile it with `compile_packed_for::<P>`"
        );
        packed.manifold().collapse_int_rows(
            pixelflow_core::PlaneRegion::rows(width, 0, height),
            frame.as_u32_slice_mut(),
            pitch,
        );
    }

    pub(super) fn render_cell_grid<P: Pixel + Send, M: DerefMut<Target = [P]>>(
        grid: &CellGridPackedFrame,
        frame: &mut Frame<P, M>,
        _num_threads: usize,
    ) {
        let (width, height, pitch) = (frame.width, frame.height, frame.pitch());
        if width == 0 || height == 0 {
            return;
        }
        assert_eq!(
            P::packed_shifts(),
            Some(grid.shifts()),
            "packed frame format does not match the shifts its kernel packed \
             for — compile it with `compile_cell_grid_for::<P>`"
        );
        grid.collapse_rows(
            pixelflow_core::IndexRange::new(0, 0, width, height),
            frame.as_u32_slice_mut(),
            pitch,
        );
    }
}

impl Scene {
    /// Render this scene into `frame` with up to `num_threads` workers.
    /// Workers pull bands of the height chosen by the lattice, with finished
    /// pixels landing straight in the frame's memory, `frame.pitch()` apart
    /// row to row. The padding after each row is never written.
    pub fn render<P: Pixel + Send, M: DerefMut<Target = [P]>>(
        &self,
        frame: &mut Frame<P, M>,
        num_threads: usize,
    ) {
        match self {
            #[cfg(all(feature = "metal", target_os = "macos"))] // cfg-encapsulation: Metal guard
            Self::Metal(_) => panic!("Metal scenes require a Metal surface target"),
            #[cfg(target_arch = "wasm32")] // cfg-encapsulation: WebGPU guard
            Self::WebGpu(_) => panic!("WebGPU scenes require a WebGPU surface target"),
            Self::Packed(packed) => packed_render::render(packed, frame, num_threads),
            Self::CellGrid(grid) => packed_render::render_cell_grid(grid, frame, num_threads),
        }
    }
}

#[cfg(test)]
const STRIPE_ROWS: usize = pixelflow_codegen::jit_cache::DEFAULT_BAND_ROWS as usize;

/// Check the packed format and lend a frame to the rendering thread’s team.
///
/// The pool dynamically claims work because band costs vary across a frame.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn render_bands<P: Pixel + Send, M: DerefMut<Target = [P]>>(
    shifts: [u32; 4],
    claims: usize,
    frame: &mut Frame<P, M>,
    num_threads: usize,
    draw: impl FnOnce(&mut super::raster::Rasterizers, &mut [u32], usize, usize),
) {
    let (width, height, pitch) = (frame.width, frame.height, frame.pitch());
    if width == 0 || height == 0 {
        return;
    }
    // The kernel packed its word for the shifts it was compiled with;
    // storing that word as a format with different byte order would swap R
    // and B in every pixel. The old per-pixel `from_rgba` path converted, so
    // any `P` worked; this path moves bits, so the formats must match.
    assert_eq!(
        P::packed_shifts(),
        Some(shifts),
        "packed frame format does not match the shifts its kernel packed \
         for — compile it with `compile_packed_for::<P>`"
    );
    let workers = worker_count(num_threads, claims);
    // A packed pixel IS a `u32` word here — that is what the kernel's root
    // computed and what `packed_shifts` above just agreed on. The slice is
    // the frame's whole storage, `height` rows `pitch` words apart.
    let pixels: &mut [u32] = frame.as_u32_slice_mut();
    super::raster::render(workers, |pool| {
        draw(pool, pixels, width, pitch);
    });
}

/// How many workers to actually spawn for a request of `num_threads` over
/// `stripes` stripes.
///
/// A request larger than the machine has cores is honoured as *the machine's
/// cores*, not as itself. Stripes are pure compute with no I/O to overlap, so
/// extra threads cannot hide latency; they only add context switches and
/// evict each other's cache lines, and with a shared cursor there is no
/// load-imbalance argument left for oversubscribing either — the pull already
/// covers it. (`PerformanceConfig::default().render_threads` is 12, which on a
/// four-core host used to mean twelve stripes contending for four cores.)
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn worker_count(num_threads: usize, stripes: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    num_threads.clamp(1, cores).min(stripes.max(1))
}

#[cfg(test)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::render::color::Rgba8;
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
        scene.render(&mut frame, 2);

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

    #[test]
    fn reconstruction_follows_each_source_through_its_own_warp() {
        use pixelflow_core::{Uniform, lattice::materialize::Plan};
        let (x, y) = (Kernel::x(), Kernel::y());
        let shift = Uniform::new(0.);
        let ink = |v: Kernel| (0..24).fold(v, |p, _| p.sin());
        let first = ink(x.add(&y));
        let second = ink(x.mul(&y));
        let exact = ink(x.sub(&y));
        let u = x.add(&shift.kernel());
        let bounded =
            |v: &Kernel, r: f32| v.sub(&Kernel::constant(r)).abs().lt(&Kernel::constant(r));
        let guard = bounded(&u, 4.).and(&bounded(&y, 8.));
        let color = |k: Kernel| Rgba::new(k, 0., 0., 1.);
        let layer = color(first.at(&u, &y))
            .mix(0.5, &color(second.at(&y, &u)))
            .select(&guard, &color(exact.at(&u, &y)));
        let (field, decisions) = Plan::repeated(
            &crate::render::packed::packed_kernel(&layer, PlatformPixel::packed_shifts().unwrap()),
            [32, 32],
            &[shift],
            Automatic {
                frames: 120.try_into().unwrap(),
            },
        )
        .unwrap();
        assert_eq!(decisions.planes.len(), 2);
        let mut sizes: Vec<_> = field
            .buffers()
            .iter()
            .map(|d| [d.width, d.height])
            .collect();
        sizes.sort_unstable();
        assert_eq!(sizes, [[8, 16], [16, 8]]);
    }

    #[test]
    fn filtered_scene_moves_a_nested_plane_under_the_regular_binder() {
        use pixelflow_core::{Lattice, Uniform};
        let shift = Uniform::new(0.);
        let body = (0..28)
            .fold(Kernel::x().add(&Kernel::y()), |v, _| v.sin())
            .abs();
        let moving = body.at(Kernel::x().add(&shift.kernel()), Kernel::y());
        let ink = Rgba::new(moving, 0., 0., 1.);
        let lattice = Lattice::frame(17, 7);
        let contract = Reconstruction {
            grid: [17, 7],
            frames: 120.try_into().unwrap(),
        };
        let mut cached = lattice
            .compile_scene_with(&ink, [shift], Some(contract))
            .unwrap();
        let mut exact = lattice.compile_scene(&ink, [shift]).unwrap();
        let mut a = Frame::<PlatformPixel>::new(17, 7);
        let mut b = Frame::<PlatformPixel>::new(17, 7);
        for offset in [0., 1., 2.] {
            cached.bind([offset]).render(&mut a, 1);
            exact.bind([offset]).render(&mut b, 1);
            for (x, y) in a
                .as_bytes()
                .as_chunks::<68>()
                .0
                .iter()
                .zip(b.as_bytes().as_chunks::<68>().0.iter())
            {
                let valid = (17 - offset as usize) * 4;
                assert_eq!(&x[..valid], &y[..valid]);
            }
        }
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
        scene.render(&mut one, 1);
        for threads in [2usize, 3, 8, 16] {
            let mut many = Frame::<Rgba8>::new(w, h);
            scene.render(&mut many, threads);
            assert_eq!(
                one.data, many.data,
                "{threads} workers rendered different pixels than one"
            );
        }
    }

    /// A request past the machine's cores is honoured as the machine's cores,
    /// and a frame shorter than one stripe never spawns a worker with nothing
    /// to do.
    #[test]
    fn a_request_beyond_the_cores_is_clamped_to_them() {
        let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let plenty = usize::MAX;
        assert_eq!(super::worker_count(plenty, plenty), cores);
        assert_eq!(super::worker_count(1, plenty), 1);
        assert_eq!(super::worker_count(plenty, 1), 1);
        assert_eq!(super::worker_count(0, plenty), 1);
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
        Scene::CellGrid(frame_data).render(&mut frame, 1);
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
        scene.render(&mut frame, 2);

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
        Scene::Packed(points.frame()).render(&mut point_frame, 1);

        // ...and sampled on a 2x device grid: x_point = x_device / 2.
        let half = |v: &Kernel| v.mul(&k(0.5));
        let device = compile_packed_for::<Rgba8>(
            &Rgba::from(channels(red.at(half(&Kernel::x()), half(&Kernel::y())))),
            [32, 32],
        );
        let mut device_frame = Frame::<Rgba8>::new(32, 32);
        Scene::Packed(device.frame()).render(&mut device_frame, 1);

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
        let mut many = Frame::<Rgba8>::new(9, 8);
        scene.render(&mut one, 1);
        scene.render(&mut many, 4);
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
        let mut frame = Frame::from_memory(memory, w, h, pitch);
        scene.render(&mut frame, threads);
        frame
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
            scene.render(&mut dense, 1);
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
        Scene::CellGrid(frame_data).render(&mut frame, 1);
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
        Scene::CellGrid(rgba).render(&mut rf, 1);

        let bgra_program = compile_cell_grid_for::<Bgra8>(shape, [1.0, 0.0, 0.0, 1.0]);
        let bgra = bgra_program.frame(&bgra_program.params(&metrics), cells, atlas);
        let mut bf = Frame::<Bgra8>::new(8, 8);
        Scene::CellGrid(bgra).render(&mut bf, 1);

        // Same color through both formats: the raw words differ (byte order),
        // the decoded channels agree.
        assert_ne!(rf.data[0].0, bf.data[0].0, "byte orders must differ");
        assert_eq!((rf.data[0].r(), rf.data[0].b()), (255, 0));
        assert_eq!((bf.data[0].r(), bf.data[0].b()), (255, 0));
    }
}
