//! # A manifold is a kernel compiled at a lattice's shape
//!
//! Compilation links immutable discrete values once. Clones share code
//! and the table directory. Each collapse has its own origin and uniforms.
//!
//! ## Rank
//!
//! A manifold is compiled at a [`Lattice`](crate::Lattice)'s `[x, y]` extent,
//! which is exactly what a [`LatticeShape`] is:
//! the extents are the folds' trip counts, and the code is specialized to
//! them. A band of some other shape — a stripe of a frame, a cell grid's
//! claim on a wider band — is another shape and so other code: the manifold
//! keeps a table of the shapes it has been collapsed at and compiles a new
//! one on first use, through the same shape-keyed cache. A scalar the kernel
//! needs but the lattice does not vary is an argument ([`UniformBlock`]),
//! not a third axis of extent 1.
//!
//! This is the shape every frame path in the tree already had — the cell
//! grid's four channel programs and its packed sibling were two copies of it
//! — with nothing above it: no colour, no channels, no pixel format. Those
//! live a layer up, in `pixelflow-graphics`, which composes a packed-pixel
//! kernel and compiles it here.
//!
//! ## Output planes
//!
//! A band is written straight into the caller's plane, whose rows are however
//! many elements apart the caller says: the code's stores address
//! `row · pitch + col`, so a destination at any stride is filled in place —
//! without a staging plane — and exactly `width` samples per row
//! are written, a row's final partial batch through a masked or lane-wise
//! store. The SIMD width is nowhere in this module.
//!
//! The store is a raw vector store, type-blind bit movement, so a kernel
//! whose root is int-domain (a packed pixel, a mask) collapses through
//! [`Manifold::collapse_int_rows`] into a `u32` plane exactly: no float
//! operation touches the value between the root and memory.

// The compiled code is executable memory, which is `std`'s business already;
// the table of shapes it is kept in needs a lock, which is `std`'s too.
extern crate std;

mod cache;
pub use cache::producer_shapes;
pub mod archive;
pub mod image;
mod record;
mod schedule;
mod spans;
pub use spans::{PageGrid, SpanSource};
mod strip;
use strip::PixelStrip;
mod term;
use super::EXACT_F32_INDEX;
use super::uniform::Link;
pub use super::uniform::{ArityMismatch, OutOfRange, UniformBlock, UnknownUniform, WrongArguments};
use alloc::sync::Arc;
use alloc::vec::Vec;
pub use cache::PlaneCache;
pub(super) use cache::{ProgramLayout, Reuse, Source};
use pixelflow_search::egraph::decision::SearchModel;
pub use record::RecordManifold;
use std::collections::HashMap;
use std::sync::RwLock;

use pixelflow_codegen::{
    emit::{CallContext, CompiledKernel},
    jit_cache::{self, PixelTile},
};
use pixelflow_ir::LatticeShape;
use pixelflow_ir::arena::{BufferDecl, BufferIdentity, UniformDecl};
use pixelflow_ir::{Bindings, Kernel};

/// A discrete function parameter whose extent specializes the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscreteParam {
    id: BufferIdentity,
    extent: [u32; 2],
}

impl DiscreteParam {
    /// Retain the identity assigned to a new input by schedule extraction.
    pub(super) fn for_declaration(decl: BufferDecl) -> Self {
        let extent = [decl.width, decl.height];
        assert!(!extent.contains(&0), "empty discrete parameter");
        Self {
            id: decl.id,
            extent,
        }
    }

    /// Declare a distinct parameter on a nonempty lattice.
    #[must_use]
    pub fn new(extent: [u32; 2]) -> Self {
        assert!(!extent.contains(&0), "empty discrete parameter");
        Self {
            id: BufferIdentity::mint(),
            extent,
        }
    }
    /// The declared sampling grid, independent of its current snapshot.
    #[must_use]
    pub fn extent(self) -> [u32; 2] {
        self.extent
    }

    /// The binding identity and extent, independent of storage or device.
    #[must_use]
    pub(super) fn declaration(self) -> BufferDecl {
        let [width, height] = self.extent;
        BufferDecl {
            id: self.id,
            width,
            height,
        }
    }
    /// Whether a linked declaration describes this parameter.
    #[must_use]
    pub fn matches(self, decl: &BufferDecl) -> bool {
        *decl == self.declaration()
    }
    /// Close this argument over a fixed value before compilation.
    #[must_use]
    pub fn capture(self, kernel: Kernel, samples: Arc<[f32]>) -> Kernel {
        assert_eq!(
            samples.len() as u64,
            u64::from(self.extent[0]) * u64::from(self.extent[1]),
            "wrong discrete snapshot length"
        );
        kernel.with_buffer_data(self.id, samples)
    }
    /// Clamp to the domain and sample the containing cell.
    #[must_use]
    pub fn nearest(self) -> Kernel {
        super::DiscreteManifold::kernel_for(self.id, self.extent[0], self.extent[1])
    }
    /// Interpolate adjacent samples, clamping at the edges.
    #[must_use]
    pub fn bilinear(self) -> Kernel {
        super::BilinearSampler::kernel_for(self.id, self.extent[0], self.extent[1])
    }
    /// Supply a row-major snapshot. In-flight frames retain their own values.
    #[must_use]
    pub fn snapshot(self, samples: Arc<Vec<f32>>) -> DiscreteArgument {
        let [w, h] = self.extent;
        assert_eq!(
            samples.len() as u64,
            u64::from(w) * u64::from(h),
            "wrong discrete snapshot length"
        );
        DiscreteArgument {
            param: self,
            samples,
        }
    }
}

/// An immutable value of one [`DiscreteParam`].
#[derive(Clone)]
pub struct DiscreteArgument {
    param: DiscreteParam,
    samples: Arc<Vec<f32>>,
}

impl DiscreteArgument {
    /// Borrow this snapshot together with its full binding identity.
    #[must_use]
    pub fn binding(&self) -> (BufferDecl, &[f32]) {
        (self.param.declaration(), &self.samples)
    }

    pub(super) fn into_table(self) -> super::DiscreteManifold {
        let [width, height] = self.param.extent;
        let data = Arc::into_inner(self.samples).expect("root retained by another stage");
        super::DiscreteManifold::new(data, width as usize, height as usize)
    }
}

// The JIT reads native addresses. Codes retains captured tables. For
// changing inputs keep the owners alongside the bases, in link order.
// Two inline entries cover the cell grid without allocating on submission.
type Owner = Option<Arc<Vec<f32>>>;
#[derive(Clone)]
struct Tables {
    bases: Vec<usize>,
    owners: Vec<Owner>,
}

#[derive(Clone)]
enum Directory {
    Open,
    Inline {
        bases: [usize; 2],
        owners: [Owner; 2],
    },
    Shared(Arc<Tables>),
    /// Only a closed directory can share immutable tables and a plan whose
    /// snapshots depend exclusively on this binding's scalar arguments.
    Scheduled {
        tables: Arc<Tables>,
        plan: Arc<schedule::Schedule>,
    },
    /// A joined frame delegates every read to the owning page's directory.
    Pages(Arc<spans::Pages>),
}

impl Directory {
    fn bases(&self) -> *const *const f32 {
        let words: &[usize] = match self {
            Self::Open => panic!("missing discrete arguments"),
            Self::Pages(_) => panic!("joined frames have page-local arguments"),
            Self::Inline { bases, .. } => bases,
            Self::Shared(tables) | Self::Scheduled { tables, .. } => &tables.bases,
        };
        words.as_ptr().cast()
    }

    fn writable(&mut self, count: usize) -> (&mut [usize], &mut [Owner]) {
        if matches!(self, Self::Open) {
            *self = if count <= 2 {
                Self::Inline {
                    bases: [0; 2],
                    owners: [None, None],
                }
            } else {
                Self::Shared(Arc::new(Tables {
                    bases: alloc::vec![0;count],
                    owners: alloc::vec![None;count],
                }))
            };
        }
        match self {
            Self::Open => unreachable!("directory was initialized above"),
            Self::Pages(_) => panic!("bind discrete inputs before joining pages"),
            Self::Scheduled { .. } => panic!("a closed program has no discrete inputs"),
            Self::Inline { bases, owners } => (bases, owners),
            Self::Shared(tables) => {
                let t = Arc::make_mut(tables);
                (&mut t.bases, &mut t.owners)
            }
        }
    }
}

/// A horizontal band to collapse: `width` samples across, `rows` rows down,
/// starting at some coordinate of the kernel's two-dimensional domain.
///
/// A frame's timestamp used to enter a compiled kernel through here, as the
/// `(z, w)` plane the band lay in. It is a [`UniformBlock`] value now: the
/// program is still compiled once and still collapsed with a new time each
/// frame, but the time is an argument of the call rather than a coordinate no
/// sample varies along.
///
/// The band's own **origin** — the coordinate its first sample is taken at —
/// is what separates the conventions in the tree, and every one of them is
/// an *index*, never an arbitrary coordinate: a pixel band samples *centers*
/// (`i + ½`, `j + ½`), which is what [`PlaneRegion::rows`] builds; a
/// [`Lattice`](crate::Lattice) or an
/// [`IndexRange`](crate::IndexRange) samples the raw index, which is what
/// `PlaneRegion::at_index` builds. A single real-valued point
/// ([`Lattice::eval_at`](crate::Lattice::eval_at)) is the one place an
/// arbitrary coordinate legitimately appears, because there both axes are
/// fixed and there is no index to be one of. All three are the same band
/// mechanism with a different starting coordinate, which is why there is one
/// collapse and not three.
#[derive(Clone, Copy, Debug)]
pub struct PlaneRegion {
    /// Samples per row.
    pub width: usize,
    /// Number of rows.
    pub rows: usize,
    /// The coordinate the first sample is taken at: lane 0 of the first row.
    /// Private so a band is always somewhere — no axis can be set alone or
    /// left undefined — and because which of the sampling conventions
    /// applies is the constructor's to decide, not the caller's to patch
    /// afterwards.
    origin: [f32; crate::lattice::AXES],
    pixel_origin: Option<[usize; 2]>,
}

impl From<crate::IndexRange> for PlaneRegion {
    fn from(range: crate::IndexRange) -> Self {
        let (x, y, w, h) = (range.x0(), range.y0(), range.width(), range.rows());
        assert!(
            w <= EXACT_F32_INDEX
                && h <= EXACT_F32_INDEX
                && x <= EXACT_F32_INDEX - w
                && y <= EXACT_F32_INDEX - h,
            "region exceeds exact sample index range"
        );
        Self::at_index(w, h, x, y)
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod grid {
    use super::{Kernel, LatticeShape, PlaneRegion, jit_cache};
    use jit_cache::grid::{Grid, GridRows, compile_grid};

    impl PlaneRegion {
        /// Price the kernel on this region's sampling lattice. A general
        /// [super::Manifold] still accepts arbitrary origins at each collapse.
        ///
        /// # Errors
        /// Reports native search and emission errors.
        ///
        /// # Panics
        /// A zero or unrepresentable extent is a malformed grid.
        pub fn compile(
            self,
            kernel: &Kernel,
        ) -> Result<jit_cache::Linked<GridRows>, pixelflow_codegen::CompileError> {
            let extent =
                [self.width, self.rows].map(|n| u32::try_from(n).expect("grid extent exceeds u32"));
            compile_grid(
                kernel,
                Grid {
                    shape: LatticeShape::new(extent),
                    origin: self.origin,
                },
                pixelflow_codegen::platform_search_model(),
            )
        }
    }
}
impl PlaneRegion {
    pub(super) fn origin(self) -> [f32; 2] {
        self.origin
    }

    /// A band of pixel rows `y0 .. y0 + rows` on the origin plane, sampled at
    /// pixel centers: sample `(i, j)` is taken at `(i + ½, j + ½)`.
    #[must_use]
    pub fn rows(width: usize, y0: usize, rows: usize) -> Self {
        Self::pixels(0, y0, width, rows)
    }

    pub(crate) fn pixels(x: usize, y: usize, width: usize, rows: usize) -> Self {
        Self {
            width,
            rows,
            pixel_origin: Some([x, y]),
            origin: [x as f32 + PIXEL_CENTER, y as f32 + PIXEL_CENTER],
        }
    }

    /// A band of `rows` rows whose first sample is at raw index `(x0, y0)`,
    /// with each subsequent sample one unit further along X and each row one
    /// unit further along Y — no coordinate frame, just the index itself.
    /// What [`Lattice::collapse`](crate::Lattice::collapse) and
    /// [`IndexRange::bake`](crate::IndexRange::bake) sample.
    pub(crate) fn at_index(width: usize, rows: usize, x0: usize, y0: usize) -> Self {
        Self {
            width,
            rows,
            pixel_origin: None,
            origin: [x0 as f32, y0 as f32],
        }
    }

    pub(crate) fn ordinal(width: usize, rows: usize) -> Self {
        Self::at_index(width, rows, 0, 0)
    }

    fn ordinal_pixels(width: usize, rows: usize) -> Self {
        Self {
            origin: [0., PIXEL_CENTER],
            ..Self::ordinal(width, rows)
        }
    }

    /// A single sample at the literal coordinate `(x, y)` — not an index and
    /// not a pixel center, the one case where an arbitrary real-valued
    /// coordinate is legitimate: both axes are fixed, so there is no index
    /// left to restrict. What [`Lattice::eval_at`](crate::Lattice::eval_at)
    /// samples.
    pub(crate) fn at_point(x: f32, y: f32) -> Self {
        Self {
            width: 1,
            rows: 1,
            pixel_origin: None,
            origin: [x, y],
        }
    }
}

use super::PIXEL_CENTER;

/// **A manifold is a [`Kernel`] compiled at a lattice's shape** — the thing
/// you can sample over a domain, and the only compiled object a consumer
/// names.
///
/// Collapse directly or specialize execution arguments for a frame.
#[derive(Clone)]
pub struct Manifold {
    /// The resident traversal shapes and any additional shapes requested later.
    codes: Arc<Codes>,
    /// The lattice shape this manifold was compiled for, `[x, y]`: the shape
    /// [`Lattice::collapse`](crate::Lattice::collapse) fills.
    extent: [u32; crate::lattice::AXES],
    uniforms: Arc<Bindings>,
    directory: Directory,
    cache: Option<Arc<cache::Resident>>,
    cover: Option<spans::Cover>,
}

impl Manifold {
    /// JIT-compile `kernel` in collapse mode at a lattice of these extents.
    ///
    /// `extent` is a [`Lattice`](crate::Lattice)'s own `[x, y]` — the shape,
    /// and nothing else, because the shape is what specializes the code and
    /// where a collapse starts is a property of the collapse
    /// ([`PlaneRegion`]), not of the manifold. A frame is `[w, h]`.
    ///
    /// # Panics
    ///
    /// Panics on a degenerate extent, when a table is too large to index exactly in `f32`,
    /// or if compilation fails.
    #[must_use]
    pub fn compile(kernel: &Kernel, extent: [u32; crate::lattice::AXES]) -> Self {
        Self::compile_output(kernel, extent, "scalar").scheduled(kernel)
    }

    pub(crate) fn compile_output(kernel: &Kernel, extent: [u32; 2], output: &str) -> Self {
        assert!(
            extent.iter().all(|&e| e > 0),
            "Manifold::compile: degenerate extent {extent:?}"
        );
        // The cache keys on structure — buffers and uniforms by dense slot,
        // not identity — so two compositions of one shape share code, and
        // what comes back beside it is *this* composition's link: which
        // identity each slot binds, in the order the code was compiled
        // against. That order, not the arena's declaration order, is the
        // one used to lay out the directory.
        let shape = LatticeShape::new(extent);
        let linked = pixelflow_codegen::jit_cache::compile(kernel, shape).unwrap_or_else(|error| {
            panic!("Manifold: CPU output `{output}` failed to compile: {error:?}")
        });
        Self::from_link(kernel, shape, linked, None)
    }

    /// Compile a lattice and keep the listed subregion shapes resident.
    /// Matching collapses bypass the dynamic shape lock, including on first use.
    /// Other shapes retain the usual on-demand compilation behavior.
    #[must_use]
    pub fn compile_regions(
        kernel: &Kernel,
        extent: [u32; 2],
        regions: impl IntoIterator<Item = [u32; 2]>,
    ) -> Self {
        Self::regions_with(kernel, extent, regions, jit_cache::compile).scheduled(kernel)
    }

    pub(super) fn regions_with(
        kernel: &Kernel,
        extent: [u32; 2],
        regions: impl IntoIterator<Item = [u32; 2]>,
        compile: impl Fn(
            &Kernel,
            LatticeShape,
        ) -> Result<jit_cache::Linked, pixelflow_codegen::CompileError>,
    ) -> Self {
        assert!(!extent.contains(&0), "empty resident extent");
        let shape = LatticeShape::new(extent);
        let linked = compile(kernel, shape).expect("compile region");
        let mut program = Self::from_link(kernel, shape, linked, None);
        let codes = Arc::get_mut(&mut program.codes).expect("fresh region program");
        codes.make_resident();
        for size in regions {
            assert!(!size.contains(&0), "empty resident region");
            let shape = LatticeShape::new(size);
            if codes.resident.iter().any(|(s, _)| *s == shape) {
                continue;
            }
            let entry = compile(kernel, shape).expect("compile edge region");
            codes.check_link(&entry);
            codes.resident.push((shape, entry.kernel));
        }
        program
    }

    /// [`Self::compile_regions`] for a line pulled in blocks of any size: one
    /// term for every region. Searching per region would let the block size
    /// pick the form, and equal forms round differently. `x / d` is a division
    /// in a short block and a product with a reciprocal estimate in a long one.
    fn compile_blocks(
        field: &Kernel,
        extent: [u32; 2],
        regions: impl IntoIterator<Item = [u32; 2]>,
    ) -> Self {
        let (arena, root) = term::extract(field, extent);
        let term = term::capture(field, Kernel::from_parts(arena, root));
        Self::regions_with(&term, extent, regions, |k, s| {
            jit_cache::FrameImages::new(None).extracted(k, s)
        })
    }

    pub(super) fn compile_pixels(kernel: &Kernel, extent: [u32; 2]) -> Self {
        assert!(!extent.contains(&0), "empty pixel lattice");
        let shape = LatticeShape::new(extent);
        if let Some(program) = Self::joint_bands(
            kernel,
            Bands {
                extent,
                rows: Self::DEFAULT_BAND_ROWS,
            },
            None,
        ) {
            return program;
        }
        let (linked, tile) =
            jit_cache::compile_pixels(kernel, shape).expect("compile CPU pixel traversal");
        Self::from_link(kernel, shape, linked, tile).scheduled(kernel)
    }

    /// Default height of a worker claim when no tile wins.
    pub const DEFAULT_BAND_ROWS: u32 = jit_cache::DEFAULT_BAND_ROWS;

    /// Prepare the shapes a row scheduler will actually submit. The whole
    /// extent determines tile legality and sample coordinates. Complete
    /// tiles need no row entry. A final short band has its own traversal.
    ///
    /// # Panics
    /// Panics on an empty extent, zero band height or compilation failure.
    #[must_use]
    pub fn compile_pixel_bands(kernel: &Kernel, extent: [u32; 2], rows: u32) -> Self {
        Self::scheduled_bands(
            kernel,
            crate::lattice::manifold::Bands { extent, rows },
            None,
        )
    }

    /// Compile the tile, complete bands and tails with a frame's explicit
    /// policy. Later requests for a different shape retain that policy.
    ///
    /// # Panics
    /// Panics on an empty extent, zero band height or compilation failure.
    #[must_use]
    pub fn compile_pixel_bands_with_search(
        kernel: &Kernel,
        bands: Bands,
        model: &SearchModel,
    ) -> Self {
        Self::scheduled_bands(kernel, bands, Some(model))
    }

    fn scheduled_bands(
        kernel: &Kernel,
        Bands { extent, rows }: Bands,
        model: Option<&SearchModel>,
    ) -> Self {
        assert!(
            !extent.contains(&0) && rows > 0,
            "empty pixel band schedule"
        );
        let shape = LatticeShape::new(extent);
        if let Some(program) = Self::joint_bands(kernel, Bands { extent, rows }, model) {
            return program;
        }
        let images = jit_cache::FrameImages::new(model);
        let linked = images
            .pixels(kernel, shape)
            .expect("plan CPU pixel traversal");
        let mut prepared = None;
        let mut full = None;
        let mut band = rows;
        if linked.kernel.is_none()
            && let Some((short, long)) = images
                .band_cover(kernel, extent, rows)
                .expect("prepare band cover")
        {
            if long.is_none() {
                band = extent[1] % rows;
            }
            prepared = Some(short);
            full = long;
        }
        let mut program = Self::pixel_bands(kernel, extent, band, linked, |shape| {
            if shape.extent() == [extent[0], extent[1] % rows]
                && let Some(entry) = prepared.take()
            {
                return entry;
            }
            if shape.extent() == [extent[0], rows]
                && let Some(entry) = full.take()
            {
                return entry;
            }
            images.rows(kernel, shape).expect("compile pixel band")
        });
        assert!(prepared.is_none() && full.is_none(), "unused prepared band");
        Arc::get_mut(&mut program.codes)
            .expect("fresh band entries")
            .retain_policy(model.map(|m| Arc::new(m.clone())));
        program
    }

    fn pixel_bands(
        kernel: &Kernel,
        extent: [u32; 2],
        rows: u32,
        linked: jit_cache::Linked<Option<Arc<PixelTile>>>,
        mut compile: impl FnMut(LatticeShape) -> jit_cache::Linked,
    ) -> Self {
        let [width, height] = extent;
        let band = linked.kernel.as_ref().map_or(rows, |tile| {
            assert!(
                (width as usize).is_multiple_of(tile.extent[0]),
                "tile does not cover row"
            );
            tile.extent[1] as u32
        });
        let full = (linked.kernel.is_none() && height >= band).then_some([width, band]);
        let tail = (!height.is_multiple_of(band)).then_some([width, height % band]);
        let mut program = Self::from_entries(kernel, extent, linked, Vec::new());
        let codes = Arc::get_mut(&mut program.codes).expect("fresh pixel program");
        codes.band_rows = band as usize;
        let span = Self::SPAN_WORDS as u32;
        let spans = (height == 1 && width > span).then_some([span, 1]);
        let remainder = (spans.is_some() && width % span != 0).then_some([width % span, 1]);
        for region in full.into_iter().chain(tail).chain(spans).chain(remainder) {
            let shape = LatticeShape::new(region);
            let entry = compile(shape);
            codes.check_link(&entry);
            codes.resident.push((shape, entry.kernel));
        }
        program
    }

    fn from_link(
        kernel: &Kernel,
        shape: LatticeShape,
        linked: jit_cache::Linked,
        tile: Option<Arc<PixelTile>>,
    ) -> Self {
        let pixels = jit_cache::Linked {
            kernel: tile,
            buffers: linked.buffers,
            uniforms: linked.uniforms,
        };
        Self::from_entries(
            kernel,
            shape.extent(),
            pixels,
            alloc::vec![(shape, linked.kernel)],
        )
    }

    fn from_entries(
        kernel: &Kernel,
        extent: [u32; 2],
        linked: jit_cache::Linked<Option<Arc<PixelTile>>>,
        compiled: Vec<(LatticeShape, Arc<CompiledKernel>)>,
    ) -> Self {
        SourceProgram::Open(kernel.clone()).bind(extent, linked, compiled)
    }
}

impl SourceProgram {
    fn bind(
        self,
        extent: [u32; 2],
        linked: jit_cache::Linked<Option<Arc<PixelTile>>>,
        compiled: Vec<(LatticeShape, Arc<CompiledKernel>)>,
    ) -> Manifold {
        let source = self;
        let tile = linked.kernel;
        let band_rows = tile
            .as_ref()
            .map_or(jit_cache::DEFAULT_BAND_ROWS as usize, |t| t.extent[1]);

        let defaults = Bindings::new(&linked.uniforms);
        let values = source.captures();
        let mut captured = Vec::with_capacity(linked.buffers.len());
        for decl in &linked.buffers {
            assert!(decl.width > 0 && decl.height > 0, "empty discrete domain");
            assert!(
                buffer_len(decl) <= EXACT_F32_INDEX,
                "Manifold::compile: buffer of {} elements exceeds the \
                 exactly f32-indexable range (2^24); gathers would alias \
                 adjacent samples",
                buffer_len(decl)
            );
            if let Some(data) = values.get(&decl.id) {
                assert_eq!(
                    data.len(),
                    buffer_len(decl),
                    "invalid discrete table length"
                );
                captured.push(Some(data.as_ptr().expose_provenance()));
            } else {
                captured.push(None);
            }
        }
        let parameters = captured.iter().filter(|entry| entry.is_none()).count();
        let directory = if parameters == 0 {
            let bases = core::mem::take(&mut captured)
                .into_iter()
                .map(|p| p.expect("closed table"))
                .collect();
            Directory::Shared(Arc::new(Tables {
                bases,
                owners: Vec::new(),
            }))
        } else {
            Directory::Open
        };
        let slots: Arc<[BufferDecl]> = linked.buffers.into();
        let declared = match &source {
            SourceProgram::Open(kernel) => kernel.uniforms(),
            SourceProgram::Linked(_) => &linked.uniforms,
        };
        let link = Arc::new(Link::new(linked.uniforms.clone(), declared));
        Manifold {
            codes: Arc::new(Codes {
                strip: None,
                tile,
                band_rows,
                source,
                slots,
                captured,
                parameters,
                link,
                resident: Vec::new(),
                compiled: RwLock::new(ShapeCache {
                    schedule: None,
                    entries: compiled,
                }),
            }),
            extent,
            directory,
            cache: None,
            cover: None,
            uniforms: Arc::new(defaults),
        }
    }
}

impl Manifold {
    /// The lattice extents this manifold was compiled for, `[x, y]`.
    #[must_use]
    pub fn extent(&self) -> [u32; crate::lattice::AXES] {
        self.extent
    }

    /// The kernel's arguments, in the order the block holds them.
    #[must_use]
    pub fn uniforms(&self) -> &[UniformDecl] {
        &self.codes.link.decls
    }

    /// Prepare a reusable block initialized from this manifold. Allocate
    /// writable values here so the first frame can update them in place.
    #[must_use]
    pub fn block(&self) -> UniformBlock {
        UniformBlock {
            values: if self.uniforms.is_empty() {
                Arc::clone(&self.uniforms)
            } else {
                Arc::new(self.uniforms.as_ref().clone())
            },
            link: Arc::clone(&self.codes.link),
        }
    }

    /// Apply discrete arguments and keep this program available for other calls.
    #[must_use]
    pub fn with_inputs(&self, values: &[DiscreteArgument]) -> Self {
        let mut frame = self.clone();
        frame.set_inputs(values);
        frame
    }

    /// Replace the changing discrete values, reusing the directory when
    /// uniquely held. A previous frame keeps its snapshot via copy-on-write.
    ///
    /// # Panics
    /// Each open parameter must receive exactly one value of its declared shape.
    pub fn set_inputs(&mut self, values: &[DiscreteArgument]) {
        assert!(
            !matches!(self.directory, Directory::Pages(_)),
            "bind page inputs before joining"
        );
        let cached = self.cache.as_deref();
        let open = self.codes.parameters - cached.map_or(0, cache::Resident::count);
        if values.is_empty() {
            assert_eq!(open, 0, "missing discrete arguments");
            return;
        }
        assert_eq!(
            values.len(),
            open,
            "expected one value per discrete parameter"
        );
        let fixed = cached.map_or(&self.codes.captured[..], cache::Resident::fixed);
        // On a caught panic a partially updated directory must never be callable.
        let mut directory = core::mem::replace(&mut self.directory, Directory::Open);
        let (bases, owners) = directory.writable(self.codes.slots.len());
        for (slot, decl) in self.codes.slots.iter().enumerate() {
            if let Some(base) = fixed[slot] {
                bases[slot] = base;
                continue;
            }
            let arg = values
                .iter()
                .find(|v| v.param.matches(decl))
                .expect("missing discrete argument or wrong domain");
            assert_eq!(
                arg.samples.len(),
                buffer_len(decl),
                "invalid discrete argument length"
            );
            owners[slot] = Some(Arc::clone(&arg.samples));
            bases[slot] = arg.samples.as_ptr().expose_provenance();
        }
        self.directory = directory;
    }
}

/// Elements a declaration promises.
///
/// # Panics
///
/// Panics if the product overflows `usize`. A wrapped length would be SMALL,
/// so the linker would accept a correspondingly small buffer while the compiled
/// kernel still declared the true row width — and the gathers would read
/// billions of elements past the end through an entirely safe API.
fn buffer_len(decl: &BufferDecl) -> usize {
    (decl.width as usize)
        .checked_mul(decl.height as usize)
        .expect("Manifold: declared buffer length overflows usize")
}

/// The code a manifold's kernel compiles to, per shape it has been collapsed
/// at. The shape is what the code *is* — its loop bounds are the extent —
/// so a band of a new shape is a compile, through the global shape-keyed
/// cache, and a band of a shape seen before is a lookup that allocates
/// nothing. Shared between a [`Manifold`] and every [`Manifold`] made
/// from it, so a shape one frame compiled is the next frame's hit.
struct Codes {
    strip: Option<PixelStrip>,
    band_rows: usize,
    captured: Vec<Option<usize>>,
    parameters: usize,
    tile: Option<Arc<PixelTile>>,
    source: SourceProgram,
    /// The link every shape's code binds against — the same for all of
    /// them, since the link is a function of the kernel's structure alone,
    /// and checked to be when a new shape is compiled.
    slots: Arc<[BufferDecl]>,
    link: Arc<Link>,
    resident: Vec<(LatticeShape, Arc<CompiledKernel>)>,
    compiled: RwLock<ShapeCache>,
}

/// The full extent and preferred height of each worker's row range.
#[derive(Clone, Copy)]
pub struct Bands {
    /// Width and height of the output grid.
    pub extent: [u32; 2],
    /// Maximum rows per call.
    pub rows: u32,
}

// Linked entries own their immutable source tables. A closed plan has no
// fallback compiler and cannot turn a new extent into an implicit JIT.
enum SourceProgram {
    Open(Kernel),
    Linked(Vec<(BufferIdentity, Arc<[f32]>)>),
}
impl SourceProgram {
    fn kernel(&self) -> &Kernel {
        match self {
            Self::Open(k) => k,
            Self::Linked(_) => panic!("closed scene has no source for a new compilation"),
        }
    }
    fn captures(&self) -> HashMap<BufferIdentity, &Arc<[f32]>> {
        match self {
            Self::Open(k) => k.buffer_data().collect(),
            Self::Linked(tables) => tables.iter().map(|(id, t)| (*id, t)).collect(),
        }
    }
}
struct ShapeCache {
    // A new shape must use the same policy as the prepared bands. This
    // ownership also distinguishes producer caches across model fits.
    schedule: Option<Arc<SearchModel>>,
    entries: Vec<(LatticeShape, Arc<CompiledKernel>)>,
}

type RegionCompiler =
    fn(&Kernel, LatticeShape) -> Result<jit_cache::Linked, pixelflow_codegen::CompileError>;

impl Codes {
    fn check_link(&self, linked: &jit_cache::Linked) {
        assert!(
            linked.buffers[..] == self.slots[..] && linked.uniforms[..] == self.link.decls[..],
            "Manifold: a kernel's link changed with the shape it was compiled at"
        );
    }

    fn make_resident(&mut self) {
        let shapes = self.compiled.get_mut().expect("fresh shape cache poisoned");
        self.resident = core::mem::take(&mut shapes.entries);
    }

    fn retain_policy(&mut self, policy: Option<Arc<SearchModel>>) {
        let shapes = self.compiled.get_mut().expect("fresh shape cache poisoned");
        shapes.schedule = policy;
    }

    fn same_policy(&self, model: Option<&Arc<SearchModel>>) -> bool {
        let cache = self.compiled.read().expect("shape cache poisoned");
        match (&cache.schedule, model) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Run `f` on the code for `shape`, compiling it first on the first
    /// request for that shape.
    fn with<R>(&self, shape: LatticeShape, f: impl FnOnce(&Arc<CompiledKernel>) -> R) -> R {
        if let Some((_, code)) = self.resident.iter().find(|(s, _)| *s == shape) {
            return f(code);
        }
        let policy = {
            let table = self.compiled.read().expect("Manifold: code table poisoned");
            if let Some((_, code)) = table.entries.iter().find(|(s, _)| *s == shape) {
                return f(code);
            }
            table.schedule.clone()
        };
        let linked = jit_cache::FrameImages::new(policy.as_deref())
            .rows(self.source.kernel(), shape)
            .expect("Manifold: kernel failed to compile at a band's shape");
        self.check_link(&linked);
        let mut table = self
            .compiled
            .write()
            .expect("Manifold: code table poisoned");
        // A concurrent compiler can have published this shape under the
        // same policy. Keep a single entry in this manifold.
        if !table.entries.iter().any(|(s, _)| *s == shape) {
            table.entries.push((shape, Arc::clone(&linked.kernel)));
        }
        f(&linked.kernel)
    }
}

impl Manifold {
    /// Code for the shapes prepared up front. A second agent can link these
    /// entries before it takes ownership of a real-time device.
    pub fn resident_entries(&self) -> impl Iterator<Item = &CompiledKernel> {
        self.codes
            .tile
            .iter()
            .map(|tile| &tile.code)
            .chain(self.codes.resident.iter().map(|(_, code)| code.as_ref()))
    }

    /// Group multiple cache lines per ticket to amortize dispatch and kernel setup.
    pub const SPAN_WORDS: usize = 4096 / size_of::<u32>();

    /// Use a prepared row prefix when it can cover a short device pull.
    /// A resident singleton guarantees every remainder can be covered.
    pub(crate) fn row_prefix(&self, width: usize) -> usize {
        let mut best = 0;
        let mut singleton = false;
        for (shape, _) in &self.codes.resident {
            let [w, h] = shape.extent();
            if h == 1 && w as usize <= width {
                best = best.max(w as usize);
                singleton |= w == 1;
            }
        }
        if singleton {
            return best;
        }
        width
    }

    /// Height of a complete pixel band for the worker scheduler.
    #[must_use]
    pub fn preferred_band_rows(&self) -> usize {
        self.codes.band_rows
    }

    fn pixel_band(&self, region: PlaneRegion) -> Option<(&PixelTile, usize)> {
        let [0, y] = region.pixel_origin? else {
            return None;
        };
        let tile = self.codes.tile.as_deref()?;
        let [w, h] = tile.extent;
        (region.width <= self.extent[0] as usize
            && y.checked_add(region.rows)? <= self.extent[1] as usize
            && region.width.is_multiple_of(w)
            && region.rows.is_multiple_of(h)
            && y.is_multiple_of(h))
        .then_some((tile, y))
    }

    /// Take a snapshot of the scalar arguments for this frame.
    ///
    /// # Panics
    ///
    /// Panics if `block` was made by a different program: its offsets would
    /// be another kernel's, and the values would land in the wrong arguments
    /// with entirely plausible pixels. Panics if the block has an argument
    /// with no value ([`OpenArguments`](crate::OpenArguments)).
    #[must_use]
    pub fn with_uniforms(&self, block: &UniformBlock) -> Self {
        assert!(
            !matches!(self.directory, Directory::Pages(_)),
            "bind page arguments before joining"
        );
        assert!(
            Arc::ptr_eq(&block.link, &self.codes.link),
            "Manifold::with_uniforms: the block was laid out for a different program"
        );
        // Here rather than in the collapse that would find it, which may be
        // a worker's.
        if let Err(open) = block.values() {
            panic!("Manifold::with_uniforms: {open}");
        }
        let mut bound = Self {
            uniforms: Arc::clone(&block.values),
            ..self.clone()
        };
        if let Directory::Scheduled { plan, .. } = &mut bound.directory {
            *plan = plan.rebound();
        }
        bound
    }

    /// Evaluate this manifold at one literal coordinate — a single-sample
    /// collapse, and the mechanism behind
    /// [`Lattice::eval_at`](crate::Lattice::eval_at). Not a domain: a
    /// different operation from [`Self::collapse_rows`], answering one value
    /// instead of filling a buffer. Works at any compiled extent, since a
    /// `1×1` band lies inside every non-degenerate one — the common case is
    /// [`Lattice::eval_at`](crate::Lattice::eval_at), which compiles at
    /// `[1, 1]` so every coordinate this kernel is ever asked about shares
    /// one compiled program.
    ///
    /// # Panics
    /// A scheduled pixel program requires pixel centers. Use
    /// [`Self::collapse_rows`] with [`PlaneRegion::rows`] for that case.
    #[must_use]
    pub fn eval_at(&self, x: f32, y: f32) -> f32 {
        let mut out = [0.0f32];
        self.collapse_rows(PlaneRegion::at_point(x, y), &mut out, 1);
        out[0]
    }

    /// Collapse the region into `out`, whose rows are `stride` elements apart
    /// and whose first `region.width` elements each row are the samples. Where
    /// the samples are taken is the region's — pixel centers for
    /// [`PlaneRegion::rows`].
    ///
    /// The destination is written in place — the code's own stores land in
    /// it — so `stride` is whatever the caller's plane already is: a frame's
    /// packed row width, a padded scratch, a sub-rectangle of something
    /// larger. Exactly `width` samples per row are written and every other
    /// element of `out` is left as it was, so a caller writing one piece of
    /// a plane other pieces share writes only its own columns.
    ///
    /// The region's `width × rows` is a lattice shape, and the code that
    /// fills it is compiled the first time this manifold is collapsed at that
    /// shape (see [`Manifold`]); after that a band of the same shape is a
    /// cached call. A tiled band uses stack scratch for up to sixteen
    /// uniform slots including its indices and spills larger blocks once per band.
    ///
    /// # Panics
    ///
    /// Panics if the region's width or row count is zero, `stride` is less
    /// than the width, or `out` cannot hold the band. Scheduled pixel
    /// programs require pixel centers within the scheduled extent.
    pub fn collapse_rows(&self, region: PlaneRegion, out: &mut [f32], stride: usize) {
        self.check("collapse_rows", region, stride, out.len());
        // SAFETY: see `collapse`. `out` is an `f32` plane, which is what the
        // code writes, and `check` proved it holds the band.
        unsafe { self.collapse(region, out.as_mut_ptr(), stride) }
    }

    /// [`Manifold::collapse_rows`] for a kernel whose root is int-domain:
    /// each lane already holds a bit pattern (a packed pixel, a mask), and the
    /// store is a raw vector store — type-blind bit movement — so writing
    /// through the ABI's `*mut f32` into a `u32` plane is exact.
    ///
    /// # Panics
    ///
    /// Panics if the region's width or row count is zero, `stride` is less
    /// than the width, or `out` cannot hold the band. Scheduled pixel
    /// programs require pixel centers within the scheduled extent.
    pub fn collapse_int_rows(&self, region: PlaneRegion, out: &mut [u32], stride: usize) {
        self.check("collapse_int_rows", region, stride, out.len());
        // SAFETY: see `collapse`. `u32` and `f32` share size and alignment,
        // and the store moves the root's bit pattern without interpreting it.
        unsafe { self.collapse(region, out.as_mut_ptr().cast::<f32>(), stride) }
    }

    /// The guard that a destination of `out_len` elements at `stride` can
    /// hold the band.
    ///
    /// # Panics
    ///
    /// Panics if the region's width or row count is zero, `stride` is less
    /// than the width, or `out_len` cannot hold the band.
    fn check(&self, what: &str, region: PlaneRegion, stride: usize, out_len: usize) {
        let (width, rows) = (region.width, region.rows);
        assert!(width > 0 && rows > 0, "{what}: empty region {width}×{rows}");
        if self.cover.is_some() {
            let [x, y] = region
                .pixel_origin
                .expect("scheduled programs require pixel centers");
            assert!(
                x.checked_add(width)
                    .is_some_and(|right| right <= self.extent[0] as usize)
                    && y.checked_add(rows)
                        .is_some_and(|bottom| bottom <= self.extent[1] as usize),
                "{what}: outside scheduled frame"
            );
        }
        assert!(
            stride >= width,
            "{what}: stride {stride} is narrower than the {width} samples a row holds"
        );
        // Checked: the span wraps in release for a caller-supplied region
        // large enough, and a wrapped product would let an undersized `out`
        // pass this guard while the code still wrote the real (enormous)
        // band. The documented panic must fire before any unsafe call.
        let needed = (rows - 1)
            .checked_mul(stride)
            .and_then(|before_last| before_last.checked_add(width))
            .expect("collapse: band span overflows usize");
        assert!(
            out_len >= needed,
            "{what}: plane of {out_len} elements cannot hold {rows} rows at stride {stride}"
        );
    }

    /// # Safety
    ///
    /// `out` must be writable for `(rows - 1) * stride + width` 4-byte
    /// elements — which [`Manifold::check`] asserted for the slice it
    /// came from.
    unsafe fn collapse(&self, region: PlaneRegion, out: *mut f32, stride: usize) {
        if let Some(bound) = self.projected_on(region) {
            // SAFETY: the prepared residual fills this same checked region.
            unsafe { bound.collapse(region, out, stride) };
            return;
        }
        if let Directory::Pages(pages) = &self.directory {
            // SAFETY: every intersection is inside the checked output region.
            unsafe {
                pages.draw(
                    self.extent,
                    spans::Destination {
                        region,
                        out,
                        stride,
                    },
                )
            };
            return;
        }
        let uniforms = self
            .uniforms
            .values()
            .unwrap_or_else(|open| panic!("Manifold: {open}"));
        let tables = self.directory.bases();
        if let Some(cache) = &self.cache {
            cache.prepare(uniforms, region);
        }
        if let Some(cover) = self.cover {
            // SAFETY: check() proved the complete output span. The cover
            // validates each resident shape and stays inside that span.
            unsafe {
                cover.execute(
                    self,
                    spans::Destination {
                        region,
                        out,
                        stride,
                    },
                )
            };
            return;
        }
        if let Some(strip) = &self.codes.strip
            && let Some(rows) = strip.rows(region, self.extent)
        {
            for (y, row) in rows.enumerate() {
                // SAFETY: check() established the output span. The source
                // is held independently by this immutable program.
                unsafe {
                    out.add(y * stride)
                        .copy_from_nonoverlapping(row.as_ptr(), row.len())
                }
            }
            return;
        }
        if let Some((tile, y0)) = self.pixel_band(region) {
            let [w, h] = tile.extent;
            let prefix = tile.axes.len();
            let len = prefix + uniforms.len();
            // The common case has only the two private indices. Keep even
            // animated fields on the stack up to a cache line of arguments.
            const STACK_WORDS: usize = 16;
            let mut scratch = [0.; STACK_WORDS];
            let mut spill;
            let block = if len <= STACK_WORDS {
                &mut scratch[..len]
            } else {
                spill = alloc::vec![0.;len];
                &mut spill[..]
            };
            block[prefix..].copy_from_slice(uniforms);
            for row in (0..region.rows).step_by(h) {
                let y = y0 + row;
                for x in (0..region.width).step_by(w) {
                    let index = [x / w, y / h];
                    for (slot, &axis) in tile.axes.iter().enumerate() {
                        block[slot] = index[axis] as f32;
                    }
                    let origin = [x as f32 + PIXEL_CENTER, y as f32 + PIXEL_CENTER];

                    // SAFETY: pixel_band proves a partition of the checked
                    // destination. The tile ABI shares every buffer slot
                    // with the row entry and reads this private block.
                    unsafe {
                        tile.code.call_tables(
                            CallContext {
                                tables,
                                uniforms: block.as_ptr(),
                                origin: origin.as_ptr(),
                            },
                            out.add(row * stride + x),
                            stride,
                        )
                    }
                }
            }
            return;
        }
        // Where the band's first sample lies; the code steps X by one per
        // column and Y by one per row from here.
        let context = CallContext {
            tables,
            uniforms: uniforms.as_ptr(),
            origin: region.origin.as_ptr(),
        };

        let shape = LatticeShape::new([region.width as u32, region.rows as u32]);
        self.codes.with(shape, |code| {
            // SAFETY: the directory owners outlive the call. Each extent
            // matches the link and the caller checked output capacity.
            unsafe { code.call_tables(context, out, stride) }
        });
    }
}

/// Express X * numerator / denominator as two fields, an integer tap
/// and a fraction. Build the product one bit at a time so a fractional
/// tap never shares a float with a large integer, even at coprime rates.
fn sample_phase(numerator: usize, denominator: usize) -> (Kernel, Kernel) {
    let modulus = Kernel::constant(denominator as f32);
    let zero = Kernel::constant(0.);
    let one = Kernel::constant(1.);
    let add = |whole: Kernel, rem: &Kernel, rhs: &Kernel| {
        let gap = modulus.sub(rhs);
        let carry = rem.ge(&gap);
        (
            whole.add(&carry.select(&one, &zero)),
            carry.select(rem.sub(&gap), rem.add(rhs)),
        )
    };
    let x = Kernel::x();
    let (whole, rem) =
        (0..numerator.ilog2())
            .rev()
            .fold((zero.clone(), x.clone()), |(whole, rem), bit| {
                let (whole, rem) = add(whole.add(&whole), &rem, &rem);
                if numerator & (1 << bit) == 0 {
                    return (whole, rem);
                }
                add(whole, &rem, &x)
            });
    // The denominator is fixed at specialization. Round its reciprocal once
    // here instead of asking a target to approximate a varying division.
    (
        whole,
        rem.mul(&Kernel::constant((denominator as f32).recip())),
    )
}

impl crate::Lattice {
    /// Extract one continuous field for a family of index regions. The
    /// sampling clock and captured data are supplied when linking the image.
    pub fn export_x(field: &Kernel, width: u32, out: &mut Vec<u8>) {
        let cycle = field.x_cycle();
        let body = cycle.as_ref().map_or(field, |(_, b)| b);
        let slots = &body.link_signature().expanded;
        term::word(out, slots.key.len());
        out.extend_from_slice(&slots.key);
        let (arena, root) = term::extract(body, [width, 1]);
        term::write(out, &arena, root);
    }

    /// Bind an optional build image and specialize every resident region
    /// for this clock. A mismatched image is a build error. All regions share
    /// one extraction, so a sample does not depend on the block it is pulled in.
    pub fn compile_x(
        field: &Kernel,
        rate: core::num::NonZeroU32,
        width: u32,
        regions: impl IntoIterator<Item = [u32; 2]>,
        image: Option<&mut &[u8]>,
    ) -> (Manifold, Option<usize>) {
        let extent = [width, 1];
        if image.is_none() {
            let (sampled, period) = Self::sample_x(field, rate);
            return (Manifold::compile_blocks(&sampled, extent, regions), period);
        }
        let compile: RegionCompiler = |k, s| jit_cache::FrameImages::new(None).extracted(k, s);
        let (sampled, period) = Self::sample_with(field, rate, compile, image);
        (
            Manifold::regions_with(&sampled, extent, regions, compile),
            period,
        )
    }

    /// Resample a cyclic, row-major table to a different number of samples
    /// per row. The output uses the ordinary two-dimensional index lattice.
    /// Keep the integer tap and its fractional weight separate so the latter
    /// never loses precision to the magnitude of an absolute sample index.
    pub fn compile_resampled(
        samples: &crate::DiscreteManifold,
        density: core::num::NonZeroU32,
        block: u32,
        regions: impl IntoIterator<Item = [u32; 2]>,
        image: Option<&mut &[u8]>,
    ) -> (Manifold, crate::IndexRange) {
        let field = samples.kernel();
        let (width, rows) = (samples.width(), samples.height());
        let n = density.get() as usize;
        assert!(
            [width, rows, n]
                .into_iter()
                .all(|v| (1..=EXACT_F32_INDEX).contains(&v)),
            "inexact resampling extent"
        );
        let extracted = image.is_some();
        let source = match image {
            Some(bytes) => term::bind(&field, bytes),
            None => field,
        };
        let (x, f) = sample_phase(width, n);
        let y = Kernel::y();
        let one = Kernel::constant(1.);
        let zero = Kernel::constant(0.);
        let next = x.add(&one);
        let edge = next.ge(&Kernel::constant(width as f32));
        let row = y.add(&one);
        let wrap = row.ge(&Kernel::constant(rows as f32)).select(&zero, &row);
        let a = source.at(&x, &y);
        let b = source.at(edge.select(&zero, &next), edge.select(&wrap, &y));
        let sampled = a.add(&f.mul(&b.sub(&a))).linked();
        let extent = [block, 1];
        let program = if extracted {
            Manifold::regions_with(&sampled, extent, regions, |k, s| {
                jit_cache::FrameImages::new(None).extracted(k, s)
            })
        } else {
            Manifold::compile_blocks(&sampled, extent, regions)
        };
        (program, crate::IndexRange::new(0, 0, n, rows))
    }

    /// Sample a line at its exact period when available.
    #[must_use]
    pub fn sample_x(field: &Kernel, rate: core::num::NonZeroU32) -> (Kernel, Option<usize>) {
        Self::sample_with(field, rate, jit_cache::compile, None)
    }

    fn sample_with(
        field: &Kernel,
        rate: core::num::NonZeroU32,
        compile: RegionCompiler,
        image: Option<&mut &[u8]>,
    ) -> (Kernel, Option<usize>) {
        const TABLE_BYTES: usize = 4 * 1024 * 1024;
        let cycle = field.x_cycle();
        let period = cycle.as_ref().and_then(|(p, _)| Self::cycle_len(*p, rate));
        let body = cycle.as_ref().map_or(field, |(_, b)| b);
        // Keep the proof from the source even when extraction folds away X.
        let restored;
        let body = if let Some(input) = image {
            let linked = term::bind(body, input);
            restored = match (&cycle, period) {
                (Some((p, _)), None) => linked.periodic_x(*p),
                _ => linked,
            };
            &restored
        } else if period.is_some() {
            body
        } else {
            field
        };
        let x = Kernel::x().mul(&Kernel::constant(1. / rate.get() as f32));
        let sampled = body.at(x, Kernel::constant(0.));
        if let Some(n) = period.filter(|&n| n <= TABLE_BYTES / size_of::<f32>()) {
            let lattice = Self::index(n);
            let program = Manifold::regions_with(&sampled, lattice.extent, [], compile);
            return (lattice.collapse(&program).kernel(), period);
        }
        (sampled, period)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use pixelflow_ir::Uniform;

    /// `x * 100 + y` — every sample names the coordinate it was taken at, so a
    /// misplaced row or column is visible in the value rather than only in a
    /// difference.
    fn coordinate_kernel() -> Kernel {
        Kernel::x().mul(&Kernel::constant(100.0)).add(&Kernel::y())
    }

    #[test]
    fn explicit_bands_offer_the_original_call_and_preserve_its_argument_slots() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        let opens = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&opens);
        let model = SearchModel::default().observe(move |event| {
            if event.site.row() == "calls.open" {
                seen.fetch_add(1, Ordering::Relaxed);
            }
        });
        let scale = Uniform::new(3.);
        let add = Uniform::new(7.);
        let input = Kernel::x().mul(&scale.kernel()).add(&Kernel::y());
        let field = input
            .by_ref()
            .at(Kernel::y(), Kernel::x())
            .add(&add.kernel());
        // Tile planning can see the same names. Isolate the extra prices
        // charged by row extraction after deciding against a tile.
        let tile =
            jit_cache::plan_pixels_with_schedule(&field, LatticeShape::new([17, 13]), &model)
                .unwrap();
        assert!(tile.kernel.is_none());
        let tile_opens = opens.swap(0, Ordering::Relaxed);
        let program = Manifold::compile_pixel_bands_with_search(
            &field,
            crate::lattice::manifold::Bands {
                extent: [17, 13],
                rows: 5,
            },
            &model,
        );
        assert!(
            opens.load(Ordering::Relaxed) > tile_opens,
            "row search did not receive a named call"
        );
        let mut block = program.block();
        block.set(scale, 5.).unwrap();
        block.set(add, 11.).unwrap();
        let mut out = [0.; 17 * 3];
        program
            .with_uniforms(&block)
            .collapse_rows(PlaneRegion::rows(17, 10, 3), &mut out, 17);
        assert_eq!(out[16], 5. * 10.5 + 16.5 + 11.);
    }

    #[test]
    fn explicit_bands_keep_the_schedule_for_a_new_shape() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        let events = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&events);
        let model = SearchModel::default().observe(move |_| {
            seen.fetch_add(1, Ordering::Relaxed);
        });
        let field = coordinate_kernel();
        let program = Manifold::compile_pixel_bands_with_search(
            &field,
            crate::lattice::manifold::Bands {
                extent: [17, 13],
                rows: 5,
            },
            &model,
        );
        assert_eq!(program.resident_entries().count(), 2);
        assert!(events.swap(0, Ordering::Relaxed) > 0);
        let mut out = [0.; 5 * 17];
        program.collapse_rows(PlaneRegion::rows(17, 0, 5), &mut out, 17);
        assert_eq!(events.load(Ordering::Relaxed), 0);
        program.collapse_rows(PlaneRegion::rows(17, 0, 4), &mut out, 17);
        assert!(events.swap(0, Ordering::Relaxed) > 0);
        program.collapse_rows(PlaneRegion::rows(17, 0, 4), &mut out, 17);
        assert_eq!(events.load(Ordering::Relaxed), 0);
        assert_eq!(out[0], 50.5);
    }

    #[test]
    fn a_tail_can_cover_complete_bands_if_and_only_if_priced_to_win() {
        let mut model = SearchModel::default();
        let field = coordinate_kernel();
        for (bytes, expected) in [(0, 8), (1, 4)] {
            model.bands.cover.bytes = bytes;
            let p = Manifold::compile_pixel_bands_with_search(
                &field,
                crate::lattice::manifold::Bands {
                    extent: [17, 20],
                    rows: 8,
                },
                &model,
            );
            assert_eq!(p.preferred_band_rows(), expected);
            assert_eq!(p.resident_entries().count(), expected / 4);
            let mut got = [0.; 17 * 20];
            for y in (0..20).step_by(expected) {
                let n = expected.min(20 - y);
                p.collapse_rows(PlaneRegion::rows(17, y, n), &mut got[17 * y..], 17);
            }
            for (i, v) in got.iter().enumerate() {
                let (x, y) = (i % 17, i / 17);
                assert_eq!(*v, (x as f32 + 0.5) * 100. + (y as f32 + 0.5));
            }
        }
    }

    #[test]
    fn worker_shapes_are_resident_before_the_first_claim() {
        for (height, expected) in [(3, &[3][..]), (10, &[5][..]), (13, &[5, 3][..])] {
            let program = Manifold::compile_pixel_bands(&coordinate_kernel(), [17, height], 5);
            let shapes: Vec<_> = program
                .codes
                .resident
                .iter()
                .map(|(s, _)| s.extent())
                .collect();
            assert_eq!(
                shapes,
                expected.iter().map(|&h| [17, h]).collect::<Vec<_>>()
            );
            let bound = &program;
            assert_eq!(bound.extent(), [17, height]);
            let rows = bound.preferred_band_rows();
            assert_eq!(rows, 5);
            for y in (0..height as usize).step_by(rows) {
                let count = rows.min(height as usize - y);
                let mut out = [-1.; 5 * 19];
                bound.collapse_rows(PlaneRegion::rows(17, y, count), &mut out, 19);
                for (j, row) in out.as_chunks::<19>().0.iter().take(count).enumerate() {
                    for (x, &v) in row[..17].iter().enumerate() {
                        assert_eq!(v, (x as f32 + 0.5) * 100. + (y + j) as f32 + 0.5);
                    }
                    assert_eq!(&row[17..], &[-1.; 2]);
                }
            }
            assert!(program.codes.compiled.read().unwrap().entries.is_empty());
        }
    }

    #[test]
    fn resident_regions_use_the_common_collapse_without_dynamic_lookup() {
        use crate::{DiscreteManifold, IndexRange};
        let table = DiscreteManifold::new((0..64).map(|n| n as f32).collect(), 32, 2);
        let offset = Uniform::new(0.);
        let field = table.kernel().add(&offset.kernel());
        let program = Manifold::compile_regions(&field, [8, 2], [[1, 1], [19, 1], [7, 2]]);
        let mut block = program.block();
        block.set(offset, 0.5).unwrap();
        let bound = program.with_uniforms(&block);
        // Any fallback lookup must fail loudly rather than deadlock this test.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = program.codes.compiled.write().unwrap();
            panic!("poison dynamic shape cache");
        }))
        .expect_err("test requires a poisoned shape cache");
        for (start, width, rows) in [(12, 1, 1), (5, 19, 1), (2, 7, 2), (0, 8, 2)] {
            let mut samples = [-1.; 66];
            let region = IndexRange::new(start, 0, width, rows);
            bound.collapse_rows(region.into(), &mut samples[1..1 + width * rows], width);
            assert_eq!(samples[0], -1.);
            assert_eq!(samples[1 + width * rows], -1.);
            for y in 0..rows {
                for x in 0..width {
                    assert_eq!(
                        samples[1 + y * width + x],
                        (start + y * 32 + x) as f32 + 0.5
                    );
                }
            }
        }
    }

    #[test]
    fn only_exact_periods_can_use_a_discrete_manifold() {
        let ramp = Kernel::x().periodic_x(0.375);
        assert_eq!(ramp.x_period(), Some(0.375));
        let (_, body) = ramp.x_cycle().expect("known period");
        assert_eq!(body.x_period(), None);
        assert_eq!(crate::Lattice::index(2).bake(&body).buffer(), &[0., 1.]);
        assert_eq!(ramp.add(&Kernel::x()).x_period(), None);
        let (table, period) = crate::Lattice::sample_x(&ramp, 8.try_into().unwrap());
        assert_eq!(period, Some(3));
        assert_eq!(
            table.buffer_data().next().unwrap().1.as_ref(),
            &[0., 0.125, 0.25]
        );
        assert_eq!(
            crate::Lattice::sample_x(&ramp, 9.try_into().unwrap()).1,
            None
        );
        let (live, period) =
            crate::Lattice::sample_x(&Kernel::x().periodic_x(120.), 48_000.try_into().unwrap());
        assert_eq!(period, Some(5_760_000));
        assert!(live.buffer_data().next().is_none());
    }

    fn expected(col: usize, row: usize) -> f32 {
        (col as f32 + 0.5) * 100.0 + row as f32 + 0.5
    }

    /// Collapse a kernel of the coordinates themselves and read the plane back:
    /// the region's absolute rows, the sample-center convention, and a
    /// destination whose rows are exactly as wide as the samples, in one.
    #[test]
    fn pixel_tiles_rebind_tables_and_uniforms_without_moving_the_origin() {
        use crate::Lattice;
        let extent = [112, 24];
        let make = || {
            let id = DiscreteParam::new([16, 8]);
            let delta = Uniform::new(-1.);
            let cell = id.nearest();
            let field = cell
                .at(
                    Kernel::x().div(&Kernel::constant(7.)).floor(),
                    Kernel::y().div(&Kernel::constant(3.)).floor(),
                )
                .add(&delta.kernel());
            let program = Manifold::compile_pixel_bands(&field, extent, 8);
            assert!(program.codes.resident.is_empty());
            let frame = Lattice::new(extent).compile_pixels(&field);
            assert!(Arc::ptr_eq(
                frame.codes.tile.as_ref().unwrap(),
                program.codes.tile.as_ref().unwrap()
            ));
            assert_eq!(program.uniforms().len(), 1);
            assert!(id.matches(&program.codes.slots[0]));
            (program, id, delta)
        };
        let (first, _, _) = make();
        let (program, id, delta) = make();
        let tile = program.codes.tile.as_ref().expect("profitable lookup tile");
        assert_eq!(tile.extent, [7, 3]);
        assert!(Arc::ptr_eq(
            first.codes.tile.as_ref().expect("first tile"),
            tile
        ));
        for offset in [0., 100.] {
            let mut uniforms = program.block();
            uniforms.set(delta, offset).expect("bind offset");
            let data = Arc::new((0..128).map(|i| offset + i as f32).collect());
            let bound = program
                .with_inputs(&[id.snapshot(data)])
                .with_uniforms(&uniforms);
            for (w, y, h) in [(112, 0, 24), (105, 6, 9), (111, 4, 7), (112, 1, 6)] {
                let stride = w + 3;
                let mut pixels = vec![-1.; stride * h];
                let region = PlaneRegion::rows(w, y, h);
                bound.collapse_rows(region, &mut pixels, stride);
                for (row, line) in pixels.chunks_exact(stride).enumerate() {
                    for (x, &value) in line.iter().enumerate() {
                        let expected = if x < w {
                            offset * 2. + (x / 7 + 16 * ((y + row) / 3)) as f32
                        } else {
                            -1.
                        };
                        assert_eq!(value, expected, "pixel {x}, {row} of {region:?}");
                    }
                }
            }
            assert!(
                bound
                    .pixel_band(PlaneRegion::at_index(112, 3, 0, 0))
                    .is_none()
            );
            assert_eq!(bound.eval_at(8., 4.), 17. + 2. * offset);
        }
    }

    #[test]
    fn a_band_collapses_its_absolute_rows_at_sample_centers() {
        let program = Manifold::compile(&coordinate_kernel(), [8, 8]);
        let frame = &program;
        let (width, y0, rows) = (5, 4, 3);
        let mut out = vec![0.0f32; rows * width];
        frame.collapse_rows(PlaneRegion::rows(width, y0, rows), &mut out, width);
        for row in 0..rows {
            for col in 0..width {
                let want = expected(col, y0 + row);
                assert!(
                    (out[row * width + col] - want).abs() < 1e-3,
                    "row {row} col {col}: {} != {want}",
                    out[row * width + col]
                );
            }
        }
    }

    /// The destination's rows are `stride` apart because the caller said so,
    /// not because the batch width worked out that way: every row's samples
    /// name their own coordinates, so a band placed at the wrong pitch reads
    /// back the wrong values. The packed frame path is built on this.
    ///
    /// Everything but the samples stays pristine: the columns past `width`
    /// in every row, and the spare row past the band. The collapse writes
    /// exactly what it was given and no more.
    #[test]
    fn a_band_lands_at_the_stride_the_caller_asked_for() {
        let program = Manifold::compile(&coordinate_kernel(), [16, 8]);
        let frame = &program;
        let (width, stride, rows) = (9, 61, 4);
        const UNTOUCHED: f32 = -1.0;
        let mut out = vec![UNTOUCHED; (rows + 1) * stride];
        frame.collapse_rows(PlaneRegion::rows(width, 0, rows), &mut out, stride);
        for row in 0..rows {
            for col in 0..stride {
                let got = out[row * stride + col];
                if col < width {
                    let want = expected(col, row);
                    assert!(
                        (got - want).abs() < 1e-3,
                        "row {row} col {col}: {got} != {want}"
                    );
                } else {
                    assert_eq!(
                        got, UNTOUCHED,
                        "row {row} col {col}: past the width was written"
                    );
                }
            }
        }
        assert!(
            out[rows * stride..].iter().all(|&x| x == UNTOUCHED),
            "the collapse wrote past the {rows} rows it was given"
        );
    }

    #[test]
    fn independent_batches_keep_their_guards_and_never_write_padding() {
        let lanes = pixelflow_codegen::jit_vector_bytes() / size_of::<f32>();
        let x = Kernel::x();
        let positive = coordinate_kernel();
        let negative = Kernel::y().sub(&x.mul(&Kernel::constant(100.)));
        let field = x
            .gt(&Kernel::constant(lanes as f32))
            .select(&positive, &negative);
        let frame = Manifold::compile(&field, [(lanes * 5) as u32, 9]);
        for width in 1..=lanes * 5 {
            let pitch = width + 7;
            let mut out = vec![-999.; pitch * 3 + 2];
            frame.collapse_rows(PlaneRegion::rows(width, 3, 3), &mut out[1..], pitch);
            assert_eq!(out[0], -999.);
            assert_eq!(out[pitch * 3 + 1], -999.);
            for (row, line) in out[1..].chunks_exact(pitch).enumerate() {
                for (col, &value) in line.iter().enumerate() {
                    let want = if col >= width {
                        -999.
                    } else if col < lanes {
                        row as f32 + 3.5 - (col as f32 + 0.5) * 100.
                    } else {
                        expected(col, row + 3)
                    };
                    assert_eq!(value, want, "{width} columns, row {row} col {col}");
                }
            }
        }
    }

    /// Whatever the stride, the samples are the same: a row's final partial
    /// batch is stored lane by lane with the values it would have had from a
    /// whole-batch store into a padded row.
    #[test]
    fn a_partial_last_batch_collapses_the_same_samples_at_any_stride() {
        let program = Manifold::compile(&coordinate_kernel(), [32, 8]);
        let frame = &program;
        let (width, rows) = (31, 3);
        let padded = 32;
        let mut packed = vec![0.0f32; rows * width];
        let mut spread = vec![0.0f32; rows * padded];
        let region = PlaneRegion::rows(width, 1, rows);
        frame.collapse_rows(region, &mut packed, width);
        frame.collapse_rows(region, &mut spread, padded);
        for row in 0..rows {
            let a = &packed[row * width..(row + 1) * width];
            let b = &spread[row * padded..row * padded + width];
            assert_eq!(a, b, "row {row}: the stride changed the samples");
        }
    }

    /// A band of a shape the manifold was not compiled at is compiled on
    /// first use and reused after: the frame path collapses eight-row
    /// stripes of a frame compiled at its whole height.
    #[test]
    fn a_band_of_a_new_shape_compiles_once_and_is_reused() {
        let program = Manifold::compile(&coordinate_kernel(), [16, 24]);
        let frame = &program;
        let mut out = vec![0.0f32; 16 * 24];
        for stripe in 0..3 {
            frame.collapse_rows(
                PlaneRegion::rows(16, stripe * 8, 8),
                &mut out[stripe * 8 * 16..],
                16,
            );
        }
        for row in 0..24 {
            for col in 0..16 {
                let want = expected(col, row);
                assert!(
                    (out[row * 16 + col] - want).abs() < 1e-3,
                    "row {row} col {col}"
                );
            }
        }
        let shapes = program.codes.compiled.read().unwrap().entries.len();
        assert_eq!(
            shapes, 2,
            "the frame's shape and the stripe's, and nothing else"
        );
    }

    /// An int-domain root reaches memory as the bit pattern the kernel built,
    /// with no float operation in between — including through a row's final
    /// partial batch, which is why the width here is not a whole batch.
    #[test]
    fn an_int_domain_root_collapses_into_a_u32_plane_bit_exactly() {
        let kernel = Kernel::x()
            .trunc_to_int()
            .shl(8)
            .or(&Kernel::y().trunc_to_int())
            .into_kernel();
        let width = 17;
        let program = Manifold::compile(&kernel, [width as u32, 4]);
        let frame = &program;
        let mut out = vec![0u32; 2 * width];
        frame.collapse_int_rows(PlaneRegion::rows(width, 0, 2), &mut out, width);
        for row in 0..2u32 {
            for col in 0..width as u32 {
                assert_eq!(
                    out[row as usize * width + col as usize],
                    (col << 8) | row,
                    "row {row} col {col}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "narrower than")]
    fn a_stride_below_the_sampled_width_is_refused() {
        let program = Manifold::compile(&coordinate_kernel(), [8, 8]);
        let frame = &program;
        let mut out = vec![0.0f32; 32];
        frame.collapse_rows(PlaneRegion::rows(5, 0, 2), &mut out, 4);
    }

    /// The parameter's domain and the traversal extent are independent.
    #[test]
    fn a_discrete_argument_collapses_its_samples() {
        let buffer = DiscreteParam::new([4, 3]);
        let (bw, bh) = (4u32, 3u32);
        let data: Vec<f32> = (0..bw * bh).map(|i| i as f32 * 0.25).collect();
        let kernel = buffer.nearest().at(Kernel::x(), Kernel::y());
        let program = Manifold::compile(&kernel, [bw, bh]);
        assert_eq!(
            program.codes.slots.len(),
            1,
            "the sampler's slot must survive to the compiled program"
        );
        let frame = program.with_inputs(&[buffer.snapshot(Arc::new(data.clone()))]);
        let (width, rows) = (bw as usize, bh as usize);
        let mut out = vec![0.0f32; rows * width];
        frame.collapse_rows(PlaneRegion::rows(width, 0, rows), &mut out, width);
        assert_eq!(out, data, "the collapse did not read the bound buffer");
    }

    #[test]
    #[should_panic(expected = "missing discrete arguments")]
    fn a_declared_slot_with_no_buffer_is_refused() {
        let buffer = DiscreteParam::new([4, 4]);
        let kernel = buffer.nearest().at(Kernel::x(), Kernel::y());
        let program = Manifold::compile(&kernel, [4, 4]);
        let _refused = program.eval_at(0., 0.);
    }

    #[test]
    #[should_panic(expected = "wrong discrete snapshot length")]
    fn a_buffer_of_the_wrong_length_is_refused() {
        let buffer = DiscreteParam::new([4, 4]);
        let kernel = buffer.nearest().at(Kernel::x(), Kernel::y());
        let program = Manifold::compile(&kernel, [4, 4]);
        let _refused = program.with_inputs(&[buffer.snapshot(Arc::new(vec![0.0f32; 15]))]);
    }

    #[test]
    #[should_panic(expected = "missing discrete argument or wrong domain")]
    fn duplicate_inputs_cannot_replace_another_parameter() {
        let [a, b] = [(); 2].map(|_| DiscreteParam::new([1, 1]));
        let field = a.nearest().add(&b.nearest());
        let mut program = Manifold::compile(&field, [1, 1]);
        let input = a.snapshot(Arc::new(vec![1.]));
        program.set_inputs(&[input.clone(), input]);
    }

    #[test]
    #[should_panic(expected = "missing discrete arguments")]
    fn empty_update_cannot_replay_previous_values() {
        let a = DiscreteParam::new([1, 1]);
        let mut program = Manifold::compile(&a.nearest(), [1, 1]);
        program.set_inputs(&[a.snapshot(Arc::new(vec![1.]))]);
        program.set_inputs(&[]);
    }

    /// Nothing bounds a program's argument count, so a block past the 65,535
    /// slots `UniformId` used to stop at lays out, and fills, like any
    /// other. Laid out from its link directly — declared, never compiled at
    /// a lattice — so the pin is the width and the lookup, not the emitter.
    ///
    /// Every slot is set and read back, which is also what pins `set` being
    /// a lookup: a search over the link per `set` made a fill of `n`
    /// arguments `O(n²)`, and at this size that is billions of compares —
    /// the measured fill of a 2,000-argument block went from 651 µs to
    /// 32 µs (release, median of 31) when the index replaced it.
    #[test]
    fn a_block_past_the_old_u16_width_lays_out_and_fills() {
        const ARGUMENTS: usize = u16::MAX as usize + 1_000;
        let handles: Vec<Uniform> = (0..ARGUMENTS).map(|i| Uniform::new(i as f32)).collect();
        let decls: Vec<UniformDecl> = handles.iter().map(|u| u.decl()).collect();
        let link = Arc::new(Link::new(decls.clone(), &decls));
        let defaults = Bindings::new(&link.decls);
        let mut block = UniformBlock {
            values: Arc::new(defaults),
            link,
        };
        assert_eq!(block.values().expect("all set").len(), ARGUMENTS);
        assert_eq!(
            block.get(handles[ARGUMENTS - 1]),
            Ok(Some((ARGUMENTS - 1) as f32)),
            "the last argument sits at its own offset, at its default"
        );

        for (i, u) in handles.iter().enumerate() {
            block
                .set(*u, -(i as f32))
                .expect("every handle is an argument");
        }
        for (i, u) in handles.iter().enumerate() {
            assert_eq!(block.get(*u), Ok(Some(-(i as f32))), "argument {i}");
        }
        let stranger = Uniform::new(0.0);
        assert!(
            matches!(
                block.set(stranger, 1.0),
                Err(WrongArguments::Unknown(UnknownUniform(id))) if id == stranger.identity()
            ),
            "a handle that is not an argument is refused, not found by luck"
        );
    }

    /// A kernel whose arena declares `a, b, c` in that order and reads `c`
    /// and `a`: a program whose block holds only what it reads, in the
    /// order the link walked them.
    fn declared_three_read_two() -> Kernel {
        use pixelflow_ir::OpKind;
        use pixelflow_ir::arena::{ExprArena, UniformIdentity};
        let mut arena = ExprArena::new();
        let [a, _b, c] = [1.0, 2.0, 3.0].map(|default| {
            arena.declare_uniform(UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(default),
            })
        });
        let (a, c) = (arena.push_uniform(a), arena.push_uniform(c));
        let ten = arena.push_const(10.0);
        let tens = arena.push_binary(OpKind::Mul, c, ten);
        let root = arena.push_binary(OpKind::Add, tens, a);
        Kernel::from_parts(arena, root)
    }

    /// Values bound by declaration position land on the arguments they
    /// were declared as, whatever order the link reads them in, and an
    /// unread argument takes its value without shifting the rest.
    #[test]
    fn values_set_by_declaration_position_bind_the_declared_arguments() {
        let kernel = declared_three_read_two();
        let program = Manifold::compile(&kernel, [1, 1]);
        assert_eq!(kernel.uniforms().len(), 3);
        assert_eq!(program.uniforms().len(), 2, "the code reads a and c");
        let bound = &program;
        assert_eq!(bound.eval_at(0.5, 0.5), 31.0, "defaults: 3·10 + 1");
        let mut block = program.block();
        block.set_declared([4.0, 99.0, 7.0]).expect("three values");
        assert_eq!(
            bound.clone().with_uniforms(&block).eval_at(0.5, 0.5),
            74.0,
            "c = 7, a = 4, and b's 99 is read by nothing"
        );
        block
            .set_declared([0.5, 0.0, 2.0])
            .expect("the same block, again");
        assert_eq!(bound.with_uniforms(&block).eval_at(0.5, 0.5), 20.5);
    }

    /// Values that are not one per declared argument are refused, with both
    /// counts, and nothing is written: never truncated, never padded.
    #[test]
    fn the_wrong_number_of_values_is_refused_and_writes_nothing() {
        let program = Manifold::compile(&declared_three_read_two(), [1, 1]);
        let mut block = program.block();
        for supplied in [0, 2, 4] {
            let values = vec![5.0; supplied];
            let refusal = block.set_declared(values.iter().copied());
            assert!(
                matches!(
                    refusal,
                    Err(WrongArguments::Arity(ArityMismatch { declared: 3, supplied: got }))
                        if got == supplied
                ),
                "{refusal:?}"
            );
            assert_eq!(
                block.values(),
                program.block().values(),
                "{supplied} values"
            );
        }
    }

    /// An iterator that does not know its length is counted as it is
    /// walked: short or long, it is refused with the count it yielded.
    #[test]
    fn an_iterator_of_unknown_length_is_counted_as_it_is_walked() {
        let program = Manifold::compile(&declared_three_read_two(), [1, 1]);
        let mut block = program.block();
        for supplied in [2, 5] {
            let unknown = (0..supplied).filter(|_| true).map(|i| i as f32);
            assert_eq!(unknown.size_hint(), (0, Some(supplied)), "not known");
            let refusal = block.set_declared(unknown);
            assert!(
                matches!(
                    refusal,
                    Err(WrongArguments::Arity(ArityMismatch { declared: 3, supplied: got }))
                        if got == supplied
                ),
                "{refusal:?}"
            );
        }
        let unknown = (0..3).filter(|_| true).map(|i| i as f32);
        block.set_declared(unknown).expect("three values");
        assert_eq!(
            program.with_uniforms(&block).eval_at(0.5, 0.5),
            20.0,
            "a = 0, b = 1 unread, c = 2"
        );
    }

    /// The public path at a glyph's scale (a glyph of 189 pieces carries
    /// 1,894 arguments): a program of two thousand, compiled, its block
    /// filled through the handles, and the code reading what the block
    /// holds — so the offsets the index answers are the ones the code was
    /// compiled against.
    #[test]
    fn a_program_of_thousands_of_arguments_fills_its_block_through_the_handles() {
        const ARGUMENTS: usize = 2_000;
        let handles: Vec<Uniform> = (0..ARGUMENTS).map(|_| Uniform::new(0.0)).collect();
        // A balanced sum, so the kernel reads every argument.
        let mut terms: Vec<Kernel> = handles.iter().map(|u| u.kernel()).collect();
        while terms.len() > 1 {
            terms = terms
                .chunks(2)
                .map(|pair| match pair {
                    [a, b] => a.add(b),
                    [a] => a.clone(),
                    _ => unreachable!("chunks of two"),
                })
                .collect();
        }
        let program = Manifold::compile(&terms[0], [1, 1]);
        assert_eq!(program.uniforms().len(), ARGUMENTS);

        let mut block = program.block();
        for u in &handles {
            block.set(*u, 1.0).expect("declared");
        }
        let bound = &program;
        assert_eq!(
            bound.clone().with_uniforms(&block).eval_at(0.5, 0.5),
            ARGUMENTS as f32,
            "every argument read at the value its handle set"
        );
        // One argument moved through its handle moves the sum by exactly
        // that argument: the handle's offset is that argument's, not a
        // neighbour's.
        block.set(handles[ARGUMENTS - 1], 3.0).expect("declared");
        assert_eq!(
            bound.with_uniforms(&block).eval_at(0.5, 0.5),
            ARGUMENTS as f32 + 2.0
        );
    }
}
