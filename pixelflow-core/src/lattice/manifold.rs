//! # A manifold is a kernel compiled at a lattice's shape
//!
//! The middle object of `kernel ──compile(shape)──▶ manifold
//! ──bind(buffers)──▶ bound ──collapse(region)──▶ buffer`. A [`Kernel`] is the
//! description; compiling it at a lattice's extents gives a **manifold**
//! ([`Manifold`]); binding the memory it declared gives a [`BoundManifold`];
//! collapsing that over a band of rows gives numbers. The lattice's folds —
//! rows, columns, lanes — are wrapped around the kernel before it is
//! scheduled and emitted as the loops of the code, with everything invariant
//! in a loop computed outside it, so a band is one call, and whatever memory
//! the kernel declared is bound by identity once and stays bound for every
//! band collapsed from it.
//!
//! ## Rank
//!
//! A manifold is compiled at a [`Lattice`](crate::Lattice)'s `[x, y]` extent,
//! which is exactly what a [`LatticeShape`](pixelflow_ir::LatticeShape) is:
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
//! no staging plane, no per-row copy — and exactly `width` samples per row
//! are written, a row's final partial batch through a masked or lane-wise
//! store. The SIMD width is nowhere in this module.
//!
//! The store is a raw vector store, type-blind bit movement, so a kernel
//! whose root is int-domain (a packed pixel, a mask) collapses through
//! [`BoundManifold::collapse_int_rows`] into a `u32` plane exactly: no float
//! operation touches the value between the root and memory.

// The compiled code is executable memory, which is `std`'s business already;
// the table of shapes it is kept in needs a lock, which is `std`'s too.
extern crate std;

use alloc::sync::Arc;
use alloc::vec::Vec;
use std::collections::HashMap;
use std::sync::RwLock;

use pixelflow_codegen::{
    emit::CompiledKernel,
    jit_cache::{self, PixelTile},
};
use pixelflow_ir::LatticeShape;
use pixelflow_ir::arena::{BufferDecl, BufferIdentity, UniformDecl, UniformIdentity};
use pixelflow_ir::{Kernel, Uniform};

/// Buffer slots a [`BoundManifold`] can bind without allocating: binding builds
/// its base-pointer array on the stack, so the bound is what makes that array
/// a fixed size. A kernel declaring more is refused at compile time rather
/// than silently overflowing it.
pub const MAX_BOUND_BUFFERS: usize = 4;

/// Entries in the context a collapse call hands the kernel: one base pointer
/// per buffer slot, then the uniform block's in the entry after the kernel's
/// last buffer (read only when the kernel has an argument), then the origin
/// block's — where the band's first sample lies.
const CONTEXT_ENTRIES: usize = MAX_BOUND_BUFFERS + 2;

/// The values of a compiled kernel's arguments, laid out as its code reads
/// them: one `f32` per [`Uniform`] the kernel declares, at the offset the
/// link step assigned.
///
/// A block is an *argument of the collapse*, not state on the program: it is
/// built from a [`Manifold`] with every argument at its default
/// ([`Manifold::block`]), written through the handles the scene kept
/// ([`UniformBlock::set`]), and handed to
/// [`BoundManifold::with_uniforms`] — stripes on separate threads all read
/// one block immutably, and nothing is ambient. Setting a value touches no
/// arena, runs no saturation, and compiles nothing.
///
/// The values are shared with every bound manifold that took them, so
/// handing a block to a frame is a refcount and never an allocation.
/// [`UniformBlock::set`] writes in place while the block is the sole
/// holder, and copies the values first when a frame still holds the
/// previous ones — so a consumer that drops last frame's bound manifold
/// before setting next frame's values allocates nothing per frame.
#[derive(Clone, Debug)]
pub struct UniformBlock {
    values: Arc<Vec<f32>>,
    /// The link this block is laid out against, shared with the manifold
    /// that made it; a bound manifold checks it is the very same table.
    link: Arc<Link>,
}

/// A compiled kernel's arguments in the offset order its block is read in,
/// with each identity's offset indexed once, here, at compile time.
///
/// The index is what makes [`UniformBlock::set`] a lookup: a search over the
/// link per `set` made filling a block of `n` arguments `O(n²)`, and a
/// glyph's block is thousands (ten per piece, and the font decides the
/// piece count). Shared between the manifold, its blocks and its bound
/// manifolds, so "the same link" is pointer equality.
#[derive(Debug)]
struct Link {
    decls: Vec<UniformDecl>,
    offsets: HashMap<UniformIdentity, usize>,
    /// Where each argument the kernel *declared* sits in the block, in
    /// declaration order (`Kernel::uniforms`): its offset, or `None` for one
    /// the compiled code never reads. The permutation
    /// [`UniformBlock::set_declared`] applies, computed once, here, so that
    /// rebinding a program per call is a walk rather than a lookup per
    /// value.
    declared: Vec<Option<usize>>,
}

impl Link {
    /// The link of `decls`, the compiled code's arguments in block order,
    /// for a kernel that declared `declared`.
    fn new(decls: Vec<UniformDecl>, declared: &[UniformDecl]) -> Self {
        let offsets: HashMap<UniformIdentity, usize> = decls
            .iter()
            .enumerate()
            .map(|(offset, decl)| (decl.id, offset))
            .collect();
        // The link step numbers each instance once, so an identity that
        // appears twice is a corrupt link: refuse it rather than let one
        // handle silently write the other's offset.
        assert_eq!(
            offsets.len(),
            decls.len(),
            "Manifold: a link names an argument at two offsets"
        );
        let declared = declared
            .iter()
            .map(|decl| offsets.get(&decl.id).copied())
            .collect();
        Self {
            decls,
            offsets,
            declared,
        }
    }

    fn offset(&self, id: UniformIdentity) -> Result<usize, UnknownUniform> {
        self.offsets.get(&id).copied().ok_or(UnknownUniform(id))
    }
}

/// Values for a compiled kernel's arguments, by position, that are not one
/// per argument it declares.
///
/// An error rather than a truncation or a padding with defaults, because the
/// pixels would be plausible: values meant for one program, bound
/// positionally to another, shift every argument after the first
/// difference. It is a check of the count only. A kernel's declarations are
/// its own and then each composed operand's, each in its own order
/// (`Kernel::uniforms`), so an entry's `Args` rebinds a program the entry's
/// kernel was composed into beside argument-free kernels, and meets this
/// error beside any other arguments; but values of another program that
/// happens to declare as many arguments bind without a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArityMismatch {
    /// How many arguments the kernel declares (`Kernel::uniforms`).
    pub declared: usize,
    /// How many values were supplied.
    pub supplied: usize,
}

impl core::fmt::Display for ArityMismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} values supplied for a compiled kernel that declares {} arguments",
            self.supplied, self.declared
        )
    }
}

impl core::error::Error for ArityMismatch {}

/// A handle that is not one of the program's arguments.
///
/// An error rather than a silent no-op, because the pixels would be
/// plausible: a cursor that never moves looks like a cursor that has not
/// moved yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnknownUniform(pub UniformIdentity);

impl core::fmt::Display for UnknownUniform {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:?} is not an argument of this compiled kernel", self.0)
    }
}

impl core::error::Error for UnknownUniform {}

impl UniformBlock {
    fn offset(&self, u: Uniform) -> Result<usize, UnknownUniform> {
        self.link.offset(u.identity())
    }

    /// Bind `v` to the argument `u` names.
    ///
    /// # Errors
    ///
    /// [`UnknownUniform`] when `u` is not one of this program's arguments —
    /// a composition mistake, never ignored.
    pub fn set(&mut self, u: Uniform, v: f32) -> Result<(), UnknownUniform> {
        let i = self.offset(u)?;
        Arc::make_mut(&mut self.values)[i] = v;
        Ok(())
    }

    /// Bind every argument the compiled kernel declared from `values`, in
    /// its declaration order (`Kernel::uniforms`) — which is a `kernel!`
    /// entry's parameters in order, a record's fields in field order, and
    /// what its `Args` record writes
    /// (docs/language/2026-09-25-the-language-is-kernel.md §1.4).
    ///
    /// A program is compiled once and rebound per call this way, with no
    /// handles: the declaration order was matched to the block's once, when
    /// the manifold compiled, so this is a walk over `values` with no lookup.
    /// An argument the compiled code never reads takes its value and drops
    /// it, so a parameter a body leaves unread still holds its position; an
    /// argument the code reads that the kernel did not declare itself (a
    /// referenced kernel's) is not among `values`, and keeps what the block
    /// holds. Written in place while this block is the sole holder of its
    /// values, as [`UniformBlock::set`] is, so a block reused call after
    /// call allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ArityMismatch`] when `values` does not hold one value per declared
    /// argument. An iterator that knows its length — an array's, a slice's,
    /// a chain of them — is refused before anything is written; one that
    /// does not is found out as it is walked, and the block then holds the
    /// values up to that point.
    pub fn set_declared(
        &mut self,
        values: impl IntoIterator<Item = f32>,
    ) -> Result<(), ArityMismatch> {
        let declared = &self.link.declared;
        let mut values = values.into_iter();
        let mismatch = |supplied| ArityMismatch {
            declared: declared.len(),
            supplied,
        };
        match values.size_hint() {
            (known, Some(upper)) if known == upper && known != declared.len() => {
                return Err(mismatch(known));
            }
            _ => {}
        }
        let block = Arc::make_mut(&mut self.values);
        for (supplied, offset) in declared.iter().enumerate() {
            let value = values.next().ok_or_else(|| mismatch(supplied))?;
            if let Some(offset) = *offset {
                block[offset] = value;
            }
        }
        match values.count() {
            0 => Ok(()),
            beyond => Err(mismatch(declared.len() + beyond)),
        }
    }

    /// The value currently bound to the argument `u` names.
    ///
    /// # Errors
    ///
    /// [`UnknownUniform`] when `u` is not one of this program's arguments.
    pub fn get(&self, u: Uniform) -> Result<f32, UnknownUniform> {
        self.offset(u).map(|i| self.values[i])
    }

    /// The values in link order — what the kernel reads.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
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
    pixel_row: Option<usize>,
}

impl PlaneRegion {
    /// A band of pixel rows `y0 .. y0 + rows` on the origin plane, sampled at
    /// pixel centers: sample `(i, j)` is taken at `(i + ½, j + ½)`.
    #[must_use]
    pub fn rows(width: usize, y0: usize, rows: usize) -> Self {
        Self {
            width,
            rows,
            pixel_row: Some(y0),
            origin: [PIXEL_CENTER, y0 as f32 + PIXEL_CENTER],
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
            pixel_row: None,
            origin: [x0 as f32, y0 as f32],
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
            pixel_row: None,
            origin: [x, y],
        }
    }
}

use super::PIXEL_CENTER;

/// **A manifold is a [`Kernel`] compiled at a lattice's shape** — the thing
/// you can sample over a domain, and the only compiled object a consumer
/// names.
///
/// Compile once per shape; bind memory per frame ([`Manifold::bind`]). Its
/// size and compile time are independent of the lattice's.
///
/// It has no `eval`: the way a manifold becomes numbers is to bind its memory
/// and collapse it over a region — [`BoundManifold::collapse_rows`] for a band
/// in place, [`Lattice::collapse`](crate::Lattice::collapse) for a whole
/// domain into a buffer.
///
/// **This is also the only compiled object that can bind memory.** A kernel
/// composed over a buffer —
/// [`DiscreteManifold::kernel_for`](crate::DiscreteManifold::kernel_for)'s
/// gather, [`BilinearSampler::kernel_for`](crate::BilinearSampler::kernel_for)'s
/// 4-tap blend, or anything built on them — declares buffer slots, and every
/// slot must be bound before a collapse: the gathers load their base pointers
/// out of the bound context.
///
/// The colour-shaped things in the tree are all this object wearing different
/// numbers of channels: [`Lattice::bake`](crate::Lattice::bake) is the
/// one-channel, buffer-free instance; a field over bound memory is the
/// one-channel instance with its slots filled; and `pixelflow-graphics`'s
/// packed manifold is four channel kernels compiled through here with an
/// integer pack at the root. Not three paths — one, sampled three ways.
pub struct Manifold {
    /// The code at this manifold's own extent, compiled up front, and every
    /// other shape's, as they are asked for.
    codes: Arc<Codes>,
    /// The lattice shape this manifold was compiled for, `[x, y]`: the shape
    /// [`Lattice::collapse`](crate::Lattice::collapse) fills.
    extent: [u32; crate::lattice::AXES],
    /// The memory the kernel declared, in the slot order its ABI binds.
    /// Shared so a [`BoundManifold`] stays cheap to clone.
    slots: Arc<[BufferDecl]>,
    /// The kernel's arguments, in the offset order its block is read in —
    /// the link. Shared with every block and bound manifold made from here,
    /// so "the same link" is pointer equality.
    link: Arc<Link>,
    /// Every argument at its default, built once here so that `bind` — a
    /// per-frame call, four times a frame on the terminal path — is a
    /// refcount and never an allocation, uniforms or none.
    defaults: Arc<Vec<f32>>,
    /// Tabulations `kernel` itself carried at compile time
    /// (`Kernel::buffer_data`) — the data that travels with the kernel
    /// rather than being gathered by a caller and threaded to `bind`
    /// separately. A slot named here is already spoken for: `bind` fills it
    /// from this table before it looks at its own `buffers` argument, so a
    /// kernel built over bound memory
    /// (`DiscreteManifold::kernel`/`BilinearSampler::kernel`) binds with
    /// `bind(&[])`. A refcount clone out of the kernel, not a copy — the
    /// copy into `Arc<Vec<f32>>` `bind` needs happens there, once, only for
    /// a slot actually bound.
    carried: Arc<[(BufferIdentity, Arc<[f32]>)]>,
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
    /// Panics on a degenerate extent, when the kernel declares more buffers
    /// than [`MAX_BOUND_BUFFERS`] or one too large to index exactly in `f32`,
    /// or if compilation fails.
    #[must_use]
    pub fn compile(kernel: &Kernel, extent: [u32; crate::lattice::AXES]) -> Self {
        assert!(
            extent.iter().all(|&e| e > 0),
            "Manifold::compile: degenerate extent {extent:?}"
        );
        // The cache keys on structure — buffers and uniforms by dense slot,
        // not identity — so two compositions of one shape share code, and
        // what comes back beside it is *this* composition's link: which
        // identity each slot binds, in the order the code was compiled
        // against. That order, not the arena's declaration order, is the
        // one `bind` fills the context in.
        let shape = LatticeShape::new(extent);
        let linked = pixelflow_codegen::jit_cache::compile(kernel, shape)
            .expect("Manifold: kernel failed to compile");
        Self::from_link(kernel, shape, linked, None)
    }

    pub(super) fn compile_pixels(kernel: &Kernel, extent: [u32; 2]) -> Self {
        assert!(!extent.contains(&0), "empty pixel lattice");
        let shape = LatticeShape::new(extent);
        let (linked, tile) =
            jit_cache::compile_pixels(kernel, shape).expect("compile CPU pixel traversal");
        Self::from_link(kernel, shape, linked, tile)
    }

    fn from_link(
        kernel: &Kernel,
        shape: LatticeShape,
        linked: jit_cache::Linked,
        tile: Option<Arc<PixelTile>>,
    ) -> Self {
        let extent = shape.extent();
        assert!(
            linked.buffers.len() <= MAX_BOUND_BUFFERS,
            "Manifold::compile: kernel needs {} buffer slots, over the \
             {MAX_BOUND_BUFFERS} a frame can bind without allocating",
            linked.buffers.len()
        );
        let defaults: Vec<f32> = linked.uniforms.iter().map(|d| d.default).collect();
        let carried: Vec<(BufferIdentity, Arc<[f32]>)> = kernel
            .buffer_data()
            .map(|(id, data)| (id, Arc::clone(data)))
            .collect();
        for decl in &linked.buffers {
            assert!(
                buffer_len(decl) <= EXACT_F32_INDEX,
                "Manifold::compile: buffer of {} elements exceeds the \
                 exactly f32-indexable range (2^24); gathers would alias \
                 adjacent samples",
                buffer_len(decl)
            );
        }
        let slots: Arc<[BufferDecl]> = linked.buffers.into();
        let link = Arc::new(Link::new(linked.uniforms, kernel.uniforms()));
        Self {
            codes: Arc::new(Codes {
                tile,
                kernel: kernel.clone(),
                slots: Arc::clone(&slots),
                link: Arc::clone(&link),
                compiled: RwLock::new(alloc::vec![(shape, linked.kernel)]),
            }),
            extent,
            slots,
            link,
            defaults: Arc::new(defaults),
            carried: carried.into(),
        }
    }

    /// The lattice extents this manifold was compiled for, `[x, y]`.
    #[must_use]
    pub fn extent(&self) -> [u32; crate::lattice::AXES] {
        self.extent
    }

    /// The memory this manifold's kernel declared, in slot order. A caller that
    /// minted the identities can say which slot is which without inferring it
    /// from extents.
    #[must_use]
    pub fn buffers(&self) -> &[BufferDecl] {
        &self.slots
    }

    /// The kernel's arguments, in the order the block holds them.
    #[must_use]
    pub fn uniforms(&self) -> &[UniformDecl] {
        &self.link.decls
    }

    /// A block with every argument at its default, laid out per this
    /// manifold's link. Make one once, or once per frame; set what moved
    /// through the handles; hand it to [`BoundManifold::with_uniforms`].
    #[must_use]
    pub fn block(&self) -> UniformBlock {
        UniformBlock {
            values: Arc::clone(&self.defaults),
            link: Arc::clone(&self.link),
        }
    }

    /// Bind one frame's memory: each declared slot takes the buffer carrying
    /// its identity — first from what `kernel` itself carried into this
    /// [`Manifold`] at [`Manifold::compile`] (a kernel built over bound
    /// memory needs nothing here), then from `buffers` for anything still
    /// unfilled. `buffers` may be given in any order and may carry entries
    /// this kernel does not read. Buffers are `Arc`s so a frame in flight
    /// keeps its data alive while the caller prepares the next one.
    ///
    /// Every uniform argument is bound at its default; a frame that moves
    /// one applies a block with [`BoundManifold::with_uniforms`].
    ///
    /// # Panics
    ///
    /// Panics if a declared slot has no buffer bound to it (carried or
    /// supplied), or if one's length is not the `width × height` its
    /// declaration promised — the gathers address the declared shape, so a
    /// shorter buffer would be read past its end through an entirely safe
    /// API.
    #[must_use]
    pub fn bind(&self, buffers: &[(BufferIdentity, Arc<Vec<f32>>)]) -> BoundManifold {
        let mut bound: [Option<Arc<Vec<f32>>>; MAX_BOUND_BUFFERS] = Default::default();
        for (slot, decl) in bound.iter_mut().zip(self.slots.iter()) {
            let data: Arc<Vec<f32>> = match self.carried.iter().find(|(id, _)| *id == decl.id) {
                // The kernel's own tabulation: a refcount clone out of it,
                // copied into the `Vec` header `bind`'s ABI needs — once,
                // here, not once per composition the way a caller gathering
                // this by hand would have paid.
                Some((_, data)) => Arc::new(data.to_vec()),
                None => buffers
                    .iter()
                    .find(|(id, _)| *id == decl.id)
                    .map(|(_, data)| Arc::clone(data))
                    .unwrap_or_else(|| panic!("Manifold::bind: nothing bound to slot {decl:?}")),
            };
            assert_eq!(
                data.len(),
                buffer_len(decl),
                "Manifold::bind: buffer of {} floats bound to slot {decl:?}",
                data.len()
            );
            *slot = Some(data);
        }
        BoundManifold {
            codes: Arc::clone(&self.codes),
            extent: self.extent,
            bound,
            buffer_slots: self.slots.len(),
            link: Arc::clone(&self.link),
            // A refcount, not an allocation: `bind` is per frame, and the
            // invariant is pinned by `tests/bind_allocates_nothing.rs`.
            uniforms: Arc::clone(&self.defaults),
        }
    }
}

/// Gathers compute a row-major linear index in `f32`, which is exact only
/// below 2^24 — beyond that adjacent samples alias.
const EXACT_F32_INDEX: usize = 1 << 24;

/// Elements a declaration promises.
///
/// # Panics
///
/// Panics if the product overflows `usize`. A wrapped length would be SMALL,
/// so `bind` would accept a correspondingly small buffer while the compiled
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
/// nothing. Shared between a [`Manifold`] and every [`BoundManifold`] made
/// from it, so a shape one frame compiled is the next frame's hit.
struct Codes {
    tile: Option<Arc<PixelTile>>,
    kernel: Kernel,
    /// The link every shape's code binds against — the same for all of
    /// them, since the link is a function of the kernel's structure alone,
    /// and checked to be when a new shape is compiled.
    slots: Arc<[BufferDecl]>,
    link: Arc<Link>,
    compiled: RwLock<Vec<(LatticeShape, Arc<CompiledKernel>)>>,
}

impl Codes {
    /// Run `f` on the code for `shape`, compiling it first on the first
    /// request for that shape.
    fn with<R>(&self, shape: LatticeShape, f: impl FnOnce(&Arc<CompiledKernel>) -> R) -> R {
        {
            let table = self.compiled.read().expect("Manifold: code table poisoned");
            if let Some((_, code)) = table.iter().find(|(s, _)| *s == shape) {
                return f(code);
            }
        }
        let linked = pixelflow_codegen::jit_cache::compile(&self.kernel, shape)
            .expect("Manifold: kernel failed to compile at a band's shape");
        debug_assert!(
            linked.buffers[..] == self.slots[..] && linked.uniforms[..] == self.link.decls[..],
            "Manifold: a kernel's link changed with the shape it was compiled at"
        );
        let mut table = self
            .compiled
            .write()
            .expect("Manifold: code table poisoned");
        // Another thread may have compiled the same shape meanwhile; the
        // global cache handed both the same code, so keeping either is right.
        if !table.iter().any(|(s, _)| *s == shape) {
            table.push((shape, Arc::clone(&linked.kernel)));
        }
        f(&linked.kernel)
    }
}

/// A [`Manifold`] with its memory bound: the compiled code plus the buffers it
/// reads. Cheap to clone (one `Arc` for the code, one per bound buffer).
///
/// This is what a collapse takes. A kernel that reads nothing binds the empty
/// slice and is a bound manifold too — there is no second, buffer-free form.
#[derive(Clone)]
pub struct BoundManifold {
    codes: Arc<Codes>,
    extent: [u32; crate::lattice::AXES],
    /// Bound memory in slot order; entries past the declared slots stay
    /// `None` and are never addressed, because the kernel only reads slots it
    /// declared.
    bound: [Option<Arc<Vec<f32>>>; MAX_BOUND_BUFFERS],
    /// How many of `bound` the kernel declared — the context entry after
    /// them is the block's.
    buffer_slots: usize,
    /// The link the block below is laid out against.
    link: Arc<Link>,
    /// The argument values the kernel reads, in link order — the manifold's
    /// defaults or a block's values, shared rather than copied; empty when
    /// it has none, and then no block pointer is passed at all.
    uniforms: Arc<Vec<f32>>,
}

impl BoundManifold {
    /// Height of a complete pixel band for the worker scheduler.
    #[must_use]
    pub fn preferred_band_rows(&self) -> usize {
        self.codes
            .tile
            .as_ref()
            .map_or(jit_cache::DEFAULT_BAND_ROWS as usize, |t| t.extent[1])
    }

    fn pixel_band(&self, region: PlaneRegion) -> Option<(&PixelTile, usize)> {
        let y = region.pixel_row?;
        let tile = self.codes.tile.as_deref()?;
        let [w, h] = tile.extent;
        (region.width <= self.extent[0] as usize
            && y.checked_add(region.rows)? <= self.extent[1] as usize
            && region.width.is_multiple_of(w)
            && region.rows.is_multiple_of(h)
            && y.is_multiple_of(h))
        .then_some((tile, y))
    }

    /// The lattice extents the kernel was compiled for, `[x, y]`.
    #[must_use]
    pub fn extent(&self) -> [u32; crate::lattice::AXES] {
        self.extent
    }

    /// This bound memory with the kernel's arguments taken from `block` —
    /// the per-frame step for whatever moved. A refcount on the block's
    /// values, no copy and no allocation.
    ///
    /// # Panics
    ///
    /// Panics if `block` was made by a different program: its offsets would
    /// be another kernel's, and the values would land in the wrong arguments
    /// with entirely plausible pixels.
    #[must_use]
    pub fn with_uniforms(mut self, block: &UniformBlock) -> Self {
        assert!(
            Arc::ptr_eq(&block.link, &self.link),
            "BoundManifold::with_uniforms: the block was laid out for a different program"
        );
        self.uniforms = Arc::clone(&block.values);
        self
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
    /// than the width, or `out` cannot hold the band.
    pub fn collapse_rows(&self, region: PlaneRegion, out: &mut [f32], stride: usize) {
        self.check("collapse_rows", region, stride, out.len());
        // SAFETY: see `collapse`. `out` is an `f32` plane, which is what the
        // code writes, and `check` proved it holds the band.
        unsafe { self.collapse(region, out.as_mut_ptr(), stride) }
    }

    /// [`BoundManifold::collapse_rows`] for a kernel whose root is int-domain:
    /// each lane already holds a bit pattern (a packed pixel, a mask), and the
    /// store is a raw vector store — type-blind bit movement — so writing
    /// through the ABI's `*mut f32` into a `u32` plane is exact.
    ///
    /// # Panics
    ///
    /// Panics if the region's width or row count is zero, `stride` is less
    /// than the width, or `out` cannot hold the band.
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

    fn context(&self) -> [*const f32; CONTEXT_ENTRIES] {
        // One base pointer per declared slot, in slot order, then the block's
        // in the entry after them when the kernel has arguments, then the
        // origin's. Stack-allocated against the MAX_BOUND_BUFFERS bound
        // `compile` checked, so a band allocates nothing; entries between
        // stay null and are never read because the kernel only addresses
        // slots it declared.
        let mut ctx = [core::ptr::null::<f32>(); CONTEXT_ENTRIES];
        for (dst, src) in ctx.iter_mut().zip(self.bound.iter()) {
            if let Some(data) = src {
                *dst = data.as_ptr();
            }
        }
        if !self.uniforms.is_empty() {
            ctx[self.buffer_slots] = self.uniforms.as_ptr();
        }
        ctx
    }

    /// # Safety
    ///
    /// `out` must be writable for `(rows - 1) * stride + width` 4-byte
    /// elements — which [`BoundManifold::check`] asserted for the slice it
    /// came from.
    unsafe fn collapse(&self, region: PlaneRegion, out: *mut f32, stride: usize) {
        let mut ctx = self.context();
        if let Some((tile, y0)) = self.pixel_band(region) {
            let [w, h] = tile.extent;
            let prefix = tile.axes.len();
            let len = prefix + self.uniforms.len();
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
            block[prefix..].copy_from_slice(&self.uniforms);
            for row in (0..region.rows).step_by(h) {
                let y = y0 + row;
                for x in (0..region.width).step_by(w) {
                    let index = [x / w, y / h];
                    for (slot, &axis) in tile.axes.iter().enumerate() {
                        block[slot] = index[axis] as f32;
                    }
                    let origin = [x as f32 + PIXEL_CENTER, y as f32 + PIXEL_CENTER];
                    ctx[self.buffer_slots] = block.as_ptr();
                    ctx[self.buffer_slots + 1] = origin.as_ptr();
                    // SAFETY: pixel_band proves a partition of the checked
                    // destination. The tile ABI shares every buffer slot
                    // with the row entry and reads this private block.
                    unsafe {
                        tile.code
                            .call(ctx.as_ptr(), out.add(row * stride + x), stride)
                    }
                }
            }
            return;
        }
        // Where the band's first sample lies; the code steps X by one per
        // column and Y by one per row from here.
        let origin = region.origin;
        ctx[self.buffer_slots + 1] = origin.as_ptr();
        let shape = LatticeShape::new([region.width as u32, region.rows as u32]);
        self.codes.with(shape, |code| {
            // SAFETY: `compile` checked that every declared slot fits `ctx`;
            // the code's batch width is its own — it was compiled at the
            // shape it fills and writes a remainder lane-wise; `bind` bound a buffer
            // of the declared length to each of them and this frame holds
            // those `Arc`s alive for the duration of the call, as it does the
            // block the entry after them points into (one `f32` per argument,
            // in the link's order, which is the order the code was compiled
            // against) and the origin on this stack frame; the caller's
            // guard proved `out` holds `rows` rows of `width` at `stride`,
            // which is exactly what code compiled at `shape` writes.
            unsafe { code.call(ctx.as_ptr(), out, stride) }
        });
    }
}

/// A sampled scalar field. A proven period permits arbitrary u64 origins.
pub struct SampledLine {
    storage: LineStorage,
    period: Option<usize>,
}

enum LineStorage {
    Live {
        bound: BoundManifold,
        row: Arc<CompiledKernel>,
        point: Arc<CompiledKernel>,
    },
    Table(crate::DiscreteManifold),
}

impl crate::Lattice {
    /// Compile an immutable field in physical units on a one-dimensional lattice.
    /// Uniforms are frozen at their defaults and carried buffers remain immutable.
    /// Exact whole-sample cycles up to 4 MiB are tabulated once. Larger cycles
    /// use the same integer origin reduction with live evaluation.
    #[must_use]
    pub fn compile_signal(&self, field: &Kernel, rate: core::num::NonZeroU32) -> SampledLine {
        const TABLE_BYTES: usize = 4 * 1024 * 1024;
        let period = field.x_period().and_then(|p| {
            let n = f64::from(p) * f64::from(rate.get());
            (n >= 1. && n <= EXACT_F32_INDEX as f64 && n == n as usize as f64).then_some(n as usize)
        });
        let x = Kernel::x().mul(&Kernel::constant(1. / rate.get() as f32));
        assert_eq!(self.extent[1], 1, "expected a one-dimensional lattice");
        let sampled = field.at(x, Kernel::constant(0.));
        if let Some(n) = period.filter(|&n| n <= TABLE_BYTES / size_of::<f32>()) {
            let table = Self::index(n).bake(&sampled);
            return SampledLine {
                storage: LineStorage::Table(table),
                period,
            };
        }
        SampledLine::live(self.compile(&sampled).bind(&[]), period)
    }
}

impl SampledLine {
    fn live(bound: BoundManifold, period: Option<usize>) -> Self {
        let [width, rows] = bound.extent;
        assert!(width > 0 && rows == 1, "expected a nonempty line");
        let entry = |n| bound.codes.with(LatticeShape::new([n, 1]), Arc::clone);
        let storage = LineStorage::Live {
            row: entry(width),
            point: entry(1),
            bound,
        };
        Self { storage, period }
    }

    /// Exact cycle length in samples, if proven.
    #[must_use]
    pub fn period(&self) -> Option<usize> {
        self.period
    }

    /// Pull a region, reducing the absolute origin before conversion to f32.
    pub fn collapse_into(&self, start: u64, mut out: &mut [f32]) {
        let mut offset = match self.period {
            Some(n) => (start % n as u64) as usize,
            None => usize::try_from(start).expect("line origin exceeds index range"),
        };
        while !out.is_empty() {
            let count = self
                .period
                .map_or(out.len(), |n| (n - offset).min(out.len()));
            let (part, rest) = out.split_at_mut(count);
            match &self.storage {
                LineStorage::Live { bound, row, point } => {
                    bound.collapse_interval(offset, part, row, point)
                }
                LineStorage::Table(table) => {
                    part.copy_from_slice(&table.buffer()[offset..offset + count])
                }
            }
            offset = 0;
            out = rest;
        }
    }
}

impl BoundManifold {
    fn collapse_interval(
        &self,
        mut start: usize,
        mut out: &mut [f32],
        row: &CompiledKernel,
        point: &CompiledKernel,
    ) {
        assert!(
            start <= EXACT_F32_INDEX && out.len() <= EXACT_F32_INDEX - start,
            "line exceeds exact sample index range"
        );
        let mut ctx = self.context();
        let width = self.extent[0] as usize;
        while !out.is_empty() {
            let (n, code) = if out.len() >= width {
                (width, row)
            } else {
                (1, point)
            };
            let (dst, rest) = out.split_at_mut(n);
            let region = PlaneRegion::at_index(n, 1, start, 0);
            ctx[self.buffer_slots + 1] = region.origin.as_ptr();
            // SAFETY: SampledLine::live pins exactly [n, 1] for each choice.
            // The split proves the output span. The binding and origin live
            // through the call and both entries use the same checked link.
            unsafe { code.call(ctx.as_ptr(), dst.as_mut_ptr(), n) };
            start += n;
            out = rest;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// `x * 100 + y` — every sample names the coordinate it was taken at, so a
    /// misplaced row or column is visible in the value rather than only in a
    /// difference.
    fn coordinate_kernel() -> Kernel {
        Kernel::x().mul(&Kernel::constant(100.0)).add(&Kernel::y())
    }

    #[test]
    fn prepared_line_pulls_exact_subranges_without_the_shape_cache() {
        use crate::{DiscreteManifold, Lattice};
        let table = DiscreteManifold::new((0..64).map(|n| n as f32).collect(), 64, 1);
        let offset = Uniform::new(0.);
        let field = table.kernel().add(&offset.kernel());
        let program = Lattice::index(8).compile(&field);
        let mut block = program.block();
        block.set(offset, 0.5).unwrap();
        let line = SampledLine::live(program.bind(&[]).with_uniforms(&block), None);
        program.codes.compiled.write().unwrap().clear();
        for (start, len) in [(7, 0), (12, 1), (5, 19), (32, 32), (2, 7)] {
            let mut samples = [-1.; 34];
            line.collapse_into(start as u64, &mut samples[1..1 + len]);
            assert_eq!(samples[0], -1.);
            assert_eq!(samples[1 + len], -1.);
            for i in 0..len {
                assert_eq!(samples[i + 1], (start + i) as f32 + 0.5);
            }
        }
        assert!(program.codes.compiled.read().unwrap().is_empty());
    }

    #[test]
    fn repeated_discrete_manifold_wraps_before_float_conversion() {
        let ramp = Kernel::x().periodic_x(0.375);
        assert_eq!(ramp.x_period(), Some(0.375));
        assert_eq!(ramp.add(&Kernel::x()).x_period(), None);
        let line = crate::Lattice::index(8).compile_signal(&ramp, 8.try_into().unwrap());
        assert!(matches!(&line.storage, LineStorage::Table(table) if table.width()==3));
        let mut output = [0.; 7];
        line.collapse_into(1u64 << 40, &mut output);
        assert_eq!(output, [0.125, 0.25, 0., 0.125, 0.25, 0., 0.125]);
        let fractional = crate::Lattice::index(8).compile_signal(&ramp, 9.try_into().unwrap());
        assert_eq!(fractional.period(), None);
    }

    #[test]
    fn long_period_stays_live_across_a_cycle_boundary() {
        let field = Kernel::x().periodic_x(120.);
        let rate = 48_000;
        let n = 120 * rate;
        let line = crate::Lattice::index(32).compile_signal(&field, rate.try_into().unwrap());
        assert!(matches!(&line.storage, LineStorage::Live { .. }));
        let mut samples = [0.; 65];
        line.collapse_into(u64::from(n) * 1_000_000 - 32, &mut samples);
        assert!((samples[31] - 120.).abs() < 0.0001);
        assert_eq!(samples[32], 0.);
        assert!((samples[64] - 32. / rate as f32).abs() < 1e-8);
    }

    fn expected(col: usize, row: usize) -> f32 {
        (col as f32 + 0.5) * 100.0 + row as f32 + 0.5
    }

    /// Collapse a kernel of the coordinates themselves and read the plane back:
    /// the region's absolute rows, the sample-center convention, and a
    /// destination whose rows are exactly as wide as the samples, in one.
    #[test]
    fn pixel_tiles_rebind_tables_and_uniforms_without_moving_the_origin() {
        use crate::{DiscreteManifold, Lattice};
        let extent = [112, 24];
        let make = || {
            let id = BufferIdentity::mint();
            let delta = Uniform::new(-1.);
            let cell = DiscreteManifold::kernel_for(id, 16, 8);
            let field = cell
                .at(
                    Kernel::x().div(&Kernel::constant(7.)).floor(),
                    Kernel::y().div(&Kernel::constant(3.)).floor(),
                )
                .add(&delta.kernel());
            let program = Lattice::new(extent).compile_pixels(&field);
            assert_eq!(program.uniforms().len(), 1);
            assert_eq!(program.buffers()[0].id, id);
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
            let bound = program.bind(&[(id, data)]).with_uniforms(&uniforms);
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
        let frame = program.bind(&[]);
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
        let frame = program.bind(&[]);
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
        let frame = Manifold::compile(&field, [(lanes * 5) as u32, 9]).bind(&[]);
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
        let frame = program.bind(&[]);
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
        let frame = program.bind(&[]);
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
        let shapes = program.codes.compiled.read().unwrap().len();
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
        let frame = program.bind(&[]);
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
        let frame = program.bind(&[]);
        let mut out = vec![0.0f32; 32];
        frame.collapse_rows(PlaneRegion::rows(5, 0, 2), &mut out, 4);
    }

    /// The same object with one channel and no pack: a kernel whose root is a
    /// gather over a declared buffer, compiled at the buffer's shape, bound by
    /// identity, and collapsed into one `f32` field. `Lattice::bake` cannot do
    /// this — it binds nothing and refuses a kernel that declares slots — so
    /// this is how a buffer-backed sampler (a glyph's coverage, a texture)
    /// reaches numbers.
    #[test]
    fn a_kernel_over_bound_memory_collapses_its_samples() {
        let buffer = BufferIdentity::mint();
        let (bw, bh) = (4u32, 3u32);
        let data: Vec<f32> = (0..bw * bh).map(|i| i as f32 * 0.25).collect();
        let kernel = crate::lattice::DiscreteManifold::kernel_for(buffer, bw, bh)
            .at(Kernel::x(), Kernel::y());
        let program = Manifold::compile(&kernel, [bw, bh]);
        assert_eq!(
            program.buffers().len(),
            1,
            "the sampler's slot must survive to the compiled program"
        );
        let frame = program.bind(&[(buffer, Arc::new(data.clone()))]);
        let (width, rows) = (bw as usize, bh as usize);
        let mut out = vec![0.0f32; rows * width];
        frame.collapse_rows(PlaneRegion::rows(width, 0, rows), &mut out, width);
        assert_eq!(out, data, "the collapse did not read the bound buffer");
    }

    #[test]
    #[should_panic(expected = "nothing bound to slot")]
    fn a_declared_slot_with_no_buffer_is_refused() {
        let buffer = BufferIdentity::mint();
        let kernel =
            crate::lattice::DiscreteManifold::kernel_for(buffer, 4, 4).at(Kernel::x(), Kernel::y());
        let program = Manifold::compile(&kernel, [4, 4]);
        let _refused = program.bind(&[]);
    }

    #[test]
    #[should_panic(expected = "floats bound to slot")]
    fn a_buffer_of_the_wrong_length_is_refused() {
        let buffer = BufferIdentity::mint();
        let kernel =
            crate::lattice::DiscreteManifold::kernel_for(buffer, 4, 4).at(Kernel::x(), Kernel::y());
        let program = Manifold::compile(&kernel, [4, 4]);
        let _refused = program.bind(&[(buffer, Arc::new(vec![0.0f32; 15]))]);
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
        let defaults: Vec<f32> = link.decls.iter().map(|d| d.default).collect();
        let mut block = UniformBlock {
            values: Arc::new(defaults),
            link,
        };
        assert_eq!(block.values().len(), ARGUMENTS);
        assert_eq!(
            block.get(handles[ARGUMENTS - 1]),
            Ok((ARGUMENTS - 1) as f32),
            "the last argument sits at its own offset, at its default"
        );

        for (i, u) in handles.iter().enumerate() {
            block
                .set(*u, -(i as f32))
                .expect("every handle is an argument");
        }
        for (i, u) in handles.iter().enumerate() {
            assert_eq!(block.get(*u), Ok(-(i as f32)), "argument {i}");
        }
        let stranger = Uniform::new(0.0);
        assert_eq!(
            block.set(stranger, 1.0),
            Err(UnknownUniform(stranger.identity())),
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
                default,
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
        let bound = program.bind(&[]);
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
            assert_eq!(
                block.set_declared(values.iter().copied()),
                Err(ArityMismatch {
                    declared: 3,
                    supplied
                })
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
            assert_eq!(
                block.set_declared(unknown),
                Err(ArityMismatch {
                    declared: 3,
                    supplied
                })
            );
        }
        let unknown = (0..3).filter(|_| true).map(|i| i as f32);
        block.set_declared(unknown).expect("three values");
        assert_eq!(
            program.bind(&[]).with_uniforms(&block).eval_at(0.5, 0.5),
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
        let bound = program.bind(&[]);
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
