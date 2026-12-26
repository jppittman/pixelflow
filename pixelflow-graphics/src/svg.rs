//! An SVG document as a painting: ordered layers of exact-area coverage and
//! paint, in pixel space.
//!
//! **What a [`Drawing`] means.** A function from a point of the pixel plane
//! to a colour: the document's paint operations composited in painter's
//! order, premultiplied source-over, onto a background. Each operation is a
//! region and a paint — the region an [`Outline`] read under the operation's
//! [`FillRule`], whose coverage at a pixel is the exact area under ink
//! ([`loop_blinn`]); the paint a solid colour or a gradient, a field of
//! colour over the plane — scaled by the operation's opacity.
//!
//! Everything SVG says about *where* — CSS, `<use>`, the basic shapes, arcs,
//! cubic Béziers, strokes and dashes, nested transforms and the viewBox — is
//! resolved here, on the host, into control points in pixel space, because
//! the coverage kernel is exact only under translation (its ±½ pixel is
//! baked in the frame it was built in). What remains is a kernel with no
//! notion of SVG left in it.
//!
//! **Refused, never dropped.** A document using what this cannot represent
//! exactly — text, images, filters, masks, clip paths, blend modes, pattern
//! paints, a group's opacity over more than one painted layer, focal radial
//! gradients, repeating gradients — is an [`SvgError::Unsupported`] naming
//! the feature, not a picture with a piece missing.
//!
//! [`loop_blinn`]: crate::vector::loop_blinn

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, OnceLock};

use pixelflow_codegen::linker::{
    self, InliningLinker, StaticLinkScope, StaticLinker, StaticUnitDesc,
};
use pixelflow_core::Kernel;
use pixelflow_core::lattice::manifold::producer_shapes;
use pixelflow_core::lattice::materialize::producer;
use pixelflow_ir::arena::{BufferIdentity, ExprArena, ExprId};
use pixelflow_ir::{ExprData, OpKind};
use usvg::tiny_skia_path::{self, PathSegment, Transform};

use crate::colors::Rgba;
use crate::vector::loop_blinn::glyph;
use crate::vector::{FillRule, Outline};

pixelflow_compiler::kernel! {
    /// A gradient's frame: where a pixel lands in it, `(u, v) = M · (x, y, 1)`.
    pub struct GradientFrame { pub a: f32, pub b: f32, pub c: f32, pub d: f32, pub e: f32, pub f: f32 }

    /// A linear gradient's parameter: affine in the pixel, padded to `[0, 1]`.
    pub fn linear_ramp(m: GradientFrame) -> f32 {
        (m.a * X + m.c * Y + m.e).clamp(0.0, 1.0)
    }

    /// A radial gradient's parameter: the distance from the centre in a frame
    /// where the radius is one, padded to `[0, 1]`.
    pub fn radial_ramp(m: GradientFrame) -> f32 {
        let u = m.a * X + m.c * Y + m.e;
        let v = m.b * X + m.d * Y + m.f;
        u.hypot(v).min(1.0)
    }

    /// How far `t` has moved from one stop at `lo` toward the next at `hi`.
    pub fn stop_blend(t: impl Fn(f32, f32) -> f32, lo: f32, hi: f32) -> f32 {
        ((t(X, Y) - lo) / (hi - lo)).clamp(0.0, 1.0)
    }

    /// Two stops at one offset: a hard edge, the later colour from `at` on.
    pub fn stop_edge(t: impl Fn(f32, f32) -> f32, at: f32) -> f32 {
        if t(X, Y) >= at { 1.0 } else { 0.0 }
    }
}

/// Why a document is not a [`Drawing`].
#[derive(Debug)]
pub enum SvgError {
    /// Not an SVG document usvg can read.
    Parse(String),
    /// A feature with no exact representation here, named.
    Unsupported(String),
}

impl fmt::Display for SvgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(why) => write!(f, "not a readable SVG document: {why}"),
            Self::Unsupported(what) => write!(f, "unsupported SVG feature: {what}"),
        }
    }
}

impl std::error::Error for SvgError {}

fn unsupported(what: impl Into<String>) -> SvgError {
    SvgError::Unsupported(what.into())
}

/// A colour with straight alpha, each channel in `[0, 1]`.
pub type Color = [f32; 4];

/// One stop of a gradient: the colour at parameter `offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    /// Where on the gradient, in `[0, 1]`, non-decreasing along a ramp.
    pub offset: f32,
    /// The colour there.
    pub color: Color,
}

/// A paint: a field of colour over the pixel plane.
#[derive(Clone, Debug, PartialEq)]
pub enum Brush {
    /// One colour everywhere.
    Solid(Color),
    /// A linear gradient whose parameter is `t = a·x + c·y + e` of the frame
    /// `[a, b, c, d, e, f]`, padded to `[0, 1]`.
    Linear {
        /// Pixel to gradient parameter.
        frame: [f32; 6],
        /// The ramp.
        stops: Cow<'static, [Stop]>,
    },
    /// A radial gradient whose parameter is the length of `M · (x, y, 1)` for
    /// the frame `M = [a, b, c, d, e, f]`, a unit circle at the centre,
    /// padded to `[0, 1]`.
    Radial {
        /// Pixel to the gradient's unit-radius frame.
        frame: [f32; 6],
        /// The ramp.
        stops: Cow<'static, [Stop]>,
    },
}

/// One paint operation: a region and how it is painted.
#[derive(Clone, Debug)]
pub struct Layer {
    /// The region's boundary, in pixel space.
    pub outline: Outline,
    /// Which windings of the outline are inside.
    pub rule: FillRule,
    /// The paint.
    pub brush: Brush,
    /// The operation's opacity, in `[0, 1]`.
    pub opacity: f32,
}

/// Where a drawing's pixels are: `pixel = (user − origin) · scale`, over
/// `extent` pixels. User units are the root viewport's (its `viewBox`), as
/// in the SVG specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    /// The pixel box `[width, height]`.
    pub extent: [u32; 2],
    /// The user-space point at the box's top-left corner.
    pub origin: [f32; 2],
    /// Pixels per user unit.
    pub scale: f32,
}

/// Which part of a document to read, and how.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    /// Pixels per user unit.
    pub scale: f32,
    /// The `<g id>` to read alone, placed where the document places it; its
    /// box is its bounds plus a pixel. `None` reads the whole viewport.
    pub group: Option<&'a str>,
    /// The one other document `<use>` may reference by file name.
    pub library: Option<Library<'a>>,
}

/// A document `<use href="name#id">` references from outside.
#[derive(Clone, Copy, Debug)]
pub struct Library<'a> {
    /// The file name the references use, as written before the `#`.
    pub name: &'a str,
    /// Its contents.
    pub svg: &'a [u8],
}

/// An SVG document at one scale, resolved to ordered layers in pixel space.
/// See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct Drawing {
    frame: Frame,
    layers: Vec<Layer>,
}

impl Drawing {
    /// Read the whole of `svg` at `scale` pixels per user unit.
    ///
    /// # Errors
    ///
    /// As [`Self::read`].
    ///
    /// # Panics
    ///
    /// On a scale that is not finite and positive.
    pub fn parse(svg: &[u8], scale: f32) -> Result<Self, SvgError> {
        Self::read(
            svg,
            View {
                scale,
                group: None,
                library: None,
            },
        )
    }

    /// Read the part of `svg` that `view` names.
    ///
    /// # Errors
    ///
    /// [`SvgError::Parse`] for a document that does not parse, and
    /// [`SvgError::Unsupported`] for one that uses a feature this cannot
    /// paint exactly, references a document it was not given, or has no
    /// group by the name asked for.
    ///
    /// # Panics
    ///
    /// On a scale that is not finite and positive.
    pub fn read(svg: &[u8], view: View<'_>) -> Result<Self, SvgError> {
        let scale = view.scale;
        assert!(
            scale.is_finite() && scale > 0.0,
            "an SVG scale is finite and positive, not {scale}"
        );
        let text = std::str::from_utf8(svg)
            .map_err(|_| SvgError::Parse("not UTF-8 (compressed .svgz is not read)".into()))?;
        let text = match view.library {
            Some(library) => inline_library(text, library)?,
            None => text.to_owned(),
        };
        refuse_unrendered_elements(&text)?;
        let user = user_space(&text)?;
        let tree = usvg::Tree::from_str(
            &text,
            &usvg::Options::default(),
            &usvg::Resolvers::default(),
        )
        .map_err(|e| SvgError::Parse(e.to_string()))?;
        let to_user = user
            .invert()
            .ok_or_else(|| unsupported("a singular viewBox"))?;
        let (root, bounds) = match view.group {
            None => {
                let size = tree.size();
                let corner = mapped(to_user, [0.0, 0.0]);
                let far = mapped(to_user, [size.width(), size.height()]);
                (tree.root(), [corner, far])
            }
            Some(id) => {
                let g = selected(tree.root(), id)?;
                let b = g
                    .abs_stroke_bounding_box()
                    .ok_or_else(|| unsupported(format!("group `{id}`, which paints nothing")))?;
                let corner = mapped(to_user, [b.left(), b.top()]);
                let far = mapped(to_user, [b.right(), b.bottom()]);
                (g, [corner, far])
            }
        };
        let frame = match view.group {
            None => Frame {
                extent: [0, 1].map(|i| ((bounds[1][i] - bounds[0][i]) * scale).ceil() as u32),
                origin: bounds[0],
                scale,
            },
            // A pixel of margin each side, so the box holds every pixel
            // the group's ink touches.
            Some(_) => {
                let lo = bounds[0].map(|v| (v * scale).floor() - 1.0);
                let hi = bounds[1].map(|v| (v * scale).ceil() + 1.0);
                Frame {
                    extent: [0, 1].map(|i| (hi[i] - lo[i]) as u32),
                    origin: lo.map(|v| v / scale),
                    scale,
                }
            }
        };
        if frame.extent.contains(&0) {
            return Err(unsupported(format!(
                "a box of {:?} user units at scale {scale} has no pixel",
                [bounds[1][0] - bounds[0][0], bounds[1][1] - bounds[0][1]]
            )));
        }
        let to_pixels = to_user
            .post_translate(-frame.origin[0], -frame.origin[1])
            .post_scale(scale, scale);
        let mut layers = Vec::new();
        group(root, to_pixels, &mut layers)?;
        Ok(Self { frame, layers })
    }

    /// Where the drawing's pixels are.
    #[must_use]
    pub fn frame(&self) -> Frame {
        self.frame
    }

    /// The same drawing in a box grown to whole tiles of the scene cache,
    /// its origin kept: transparent margin on the right and bottom. A plane
    /// of whole tiles fills with one producer shape per channel instead of
    /// up to four, which is most of the code a linked drawing carries.
    ///
    /// # Panics
    ///
    /// If the grown box still has a partial tile.
    #[must_use]
    pub fn tiled(mut self) -> Self {
        let extent = self.frame.extent;
        let step = producer_shapes(extent)[0];
        self.frame.extent = [0, 1].map(|i| extent[i].div_ceil(step[i]) * step[i]);
        assert_eq!(
            producer_shapes(self.frame.extent).len(),
            1,
            "a box of whole tiles fills with one producer shape"
        );
        self
    }

    /// The pixel extent `[width, height]`.
    #[must_use]
    pub fn extent(&self) -> [u32; 2] {
        self.frame.extent
    }

    /// The paint operations, in painter's order.
    #[must_use]
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// The painting over `background`, as a field over the pixel plane, in
    /// the drawing's own pixel frame: `(0, 0)` is its top-left corner and the
    /// pixel whose corner is `(i, j)` is read at `(i + ½, j + ½)`.
    ///
    /// Compositing is premultiplied source-over, so over an opaque background
    /// the result is the familiar straight colour, and over [`Rgba::clear`]
    /// it is the drawing premultiplied.
    #[must_use]
    pub fn paint(&self, background: impl Into<Rgba>) -> Rgba {
        self.layers
            .iter()
            .fold(background.into(), |back, layer| layer.over(&back))
    }

    /// The painting over transparency, one kernel per premultiplied channel.
    #[must_use]
    pub fn channels(&self) -> [Kernel; 4] {
        self.paint(Rgba::clear()).fold(&|c| c.clone(), &|_, _, _| {
            unreachable!("a painting over transparency is four channels, not a choice")
        })
    }

    /// Each channel's plane producer at one sample per pixel — what a scene
    /// cache fills a plane of [`Self::extent`] with when the drawing is placed
    /// at its own density ([`producer`]).
    #[must_use]
    pub fn producers(&self) -> [Kernel; 4] {
        let extent = self.frame.extent;
        let span = extent.map(|n| n as f32);
        self.channels().map(|c| producer(&c, extent, span))
    }
}

/// An SVG document compiled into a program at build time: the value
/// `pixelflow_svg::include_svg!` expands to. See the [module
/// documentation](self).
///
/// **It is a kernel.** [`Svg::at`] is the drawing placed in a scene, a field
/// like any other; the scene's compile decides how to run it. At build time
/// the 4-channel painting is serialized as a `v1alpha2` `.pixelflow` payload
/// (`Contract` + `WireIr` + carried piece-row tables), and each channel's
/// plane producer is compiled for every tier at every tile shape into
/// `v1alpha2` linker descriptors + linked executable text. On first use
/// [`Svg::painting`] registers those units through
/// [`pixelflow_codegen::linker::register_static_units`] into
/// [`pixelflow_codegen::linker::LinkRegistry::global`] and decodes the
/// 4-channel painting directly from its `v1alpha2` wire IR, so a scene that
/// caches the drawing at its own density (`compile_scene_with` with
/// `Automatic`) fills its planes with code that was in the binary at load.
pub struct Svg {
    frame: Frame,
    painting: LinkedPainting,
    units: &'static [LinkedUnitDesc],
    channels: OnceLock<[Kernel; 4]>,
}

impl Svg {
    /// Assemble the build's output. Not public API: the expansion of
    /// `include_svg!` is the one caller.
    #[doc(hidden)]
    #[must_use]
    pub const fn __new(
        frame: Frame,
        painting: LinkedPainting,
        units: &'static [LinkedUnitDesc],
    ) -> Self {
        Self {
            frame,
            painting,
            units,
            channels: OnceLock::new(),
        }
    }

    /// The pixel extent `[width, height]`.
    #[must_use]
    pub const fn extent(&self) -> [u32; 2] {
        self.frame.extent
    }

    /// Where the drawing's pixels are.
    #[must_use]
    pub const fn frame(&self) -> Frame {
        self.frame
    }

    /// The linked `v1alpha2` producer units. Not public API: the macro's tests read it.
    #[doc(hidden)]
    #[must_use]
    pub const fn __units(&self) -> &'static [LinkedUnitDesc] {
        self.units
    }

    /// The `v1alpha2` serialized painting payload. Not public API: the macro's tests read it.
    #[doc(hidden)]
    #[must_use]
    pub const fn __painting(&self) -> LinkedPainting {
        self.painting
    }

    /// The painting over transparency, premultiplied, each channel a named
    /// kernel, in the drawing's pixel frame.
    ///
    /// The first call registers every build-time compiled producer unit through
    /// [`pixelflow_codegen::linker::register_static_units`] and decodes the
    /// 4-channel painting from its `v1alpha2` wire IR and carried piece-row
    /// tables.
    ///
    /// # Panics
    ///
    /// If the build-time `v1alpha2` metadata, wire IR, or linked native code
    /// fails validation or registration into
    /// [`pixelflow_codegen::linker::LinkRegistry::global`].
    #[must_use]
    pub fn painting(&self) -> Rgba {
        let channels = self.channels.get_or_init(|| {
            self.register_producers();
            decode_painting(self.painting)
        });
        Rgba::from(channels.each_ref().map(Kernel::by_ref))
    }

    fn register_producers(&self) {
        if self.units.is_empty() {
            return;
        }
        let units: Vec<StaticUnitDesc> = self.units.iter().map(|desc| desc.unit).collect();
        // SAFETY: `include_svg!` emits each `StaticUnitDesc` from a single
        // `aot::compile` + `encode_metadata` pair with `'static` 4 KiB-aligned
        // executable text from `__static_tiers!`.
        unsafe {
            linker::register_static_units(&units)
                .expect("include_svg! v1alpha2 units register into LinkRegistry::global()");
        }
    }

    /// The painting placed in a scene: the drawing's pixel `(u, v)` at each
    /// sample, and transparency outside its box.
    ///
    /// The box is what lets a scene's compile see how much of the drawing a
    /// frame reads, and so cache it at the density it is read at.
    #[must_use]
    pub fn at(&self, u: impl Into<Kernel>, v: impl Into<Kernel>) -> Rgba {
        let (u, v) = (u.into(), v.into());
        let [w, h] = self.frame.extent.map(|n| n as f32 / 2.0);
        let within = |c: &Kernel, half: f32| {
            c.sub(&Kernel::constant(half))
                .abs()
                .lt(&Kernel::constant(half))
        };
        let inside = within(&u, w).and(&within(&v, h));
        self.painting().at(&u, &v).select(&inside, &Rgba::clear())
    }
}

impl Svg {
    /// The painting placed in user space: the drawing read at the user-space
    /// point `(x, y)` at each sample, and transparency outside its box.
    /// [`Self::at`] after the frame's map from user units to pixels.
    #[must_use]
    pub fn place(&self, x: impl Into<Kernel>, y: impl Into<Kernel>) -> Rgba {
        let Frame { origin, scale, .. } = self.frame;
        let pixel = |c: Kernel, o: f32| c.sub(&Kernel::constant(o)).mul(&Kernel::constant(scale));
        self.at(pixel(x.into(), origin[0]), pixel(y.into(), origin[1]))
    }
}

impl fmt::Debug for Svg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Svg")
            .field("frame", &self.frame)
            .field("tables", &self.painting.tables.len())
            .field("units", &self.units.len())
            .finish_non_exhaustive()
    }
}

/// A build-time serialized 4-channel SVG painting in `v1alpha2` format:
/// `.pixelflow` metadata (`Contract` + `WireIr` for the `[R, G, B, A]` tuple)
/// paired with the little-endian `f32` bytes of each carried piece-row table.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct LinkedPainting {
    /// Serialized `v1alpha2` `.pixelflow` metadata (`Contract` + `WireIr`).
    pub metadata: &'static [u8],
    /// Raw little-endian `f32` bytes for each buffer slot declared in
    /// `metadata`, in dense slot order.
    pub tables: &'static [&'static [u8]],
}

/// Owned build-time output of [`encode_painting`], emitted into static bytes
/// by `include_svg!`.
#[doc(hidden)]
#[derive(Debug)]
pub struct EncodedPainting {
    /// Serialized `v1alpha2` `.pixelflow` metadata (`Contract` + `WireIr`).
    pub metadata: Vec<u8>,
    /// Raw little-endian `f32` bytes for each carried buffer slot, in dense
    /// slot order.
    pub tables: Vec<Vec<u8>>,
}

/// Serialize the four channel kernels (`[R, G, B, A]`) into one `v1alpha2`
/// metadata payload (`OpKind::Tuple` root so shared coverage DAGs, buffers,
/// and uniforms are deduplicated once) plus the carried table bytes in dense
/// buffer-slot order.
///
/// # Panics
///
/// Panics if a declared buffer has no carried table data or its element count
/// disagrees with `width * height`.
#[doc(hidden)]
#[must_use]
pub fn encode_painting(channels: &[Kernel; 4]) -> EncodedPainting {
    let mut arena = ExprArena::new();
    let roots: [ExprId; 4] = channels.each_ref().map(|c| arena.splice_term(c.term()));
    let tuple_root = arena.push_nary(OpKind::Tuple, &roots);
    let tuple_root = InliningLinker::new()
        .link(&mut arena, tuple_root, StaticLinkScope::All)
        .expect("SVG painting contains only inlineable references");
    let (arena, tuple_root) = arena.compact(tuple_root);
    let term = arena.term(tuple_root);
    let canonical = term.canonical_with_ref_ids(|r| {
        linker::Contract::from_kernel(r.kernel())
            .portable_key
            .bits()
    });
    let tables: Vec<Vec<u8>> = canonical
        .buffers
        .iter()
        .map(|decl| {
            let data = channels
                .iter()
                .find_map(|c| {
                    c.buffer_data()
                        .find(|(id, _)| *id == decl.id)
                        .map(|(_, data)| data)
                })
                .expect("every SVG buffer carries its piece-row table");
            assert_eq!(
                data.len(),
                decl.width as usize * decl.height as usize,
                "SVG buffer data length matches declared extent"
            );
            let mut bytes = Vec::with_capacity(data.len() * size_of::<f32>());
            for &v in data.iter() {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        })
        .collect();
    let contract = linker::Contract::from_term(term);
    let wire = linker::encode_term(term);
    let metadata = linker::encode_metadata(&linker::UnitMetadata {
        contract,
        export: linker::ExportBinding::anonymous(),
        body: Some(wire),
    });
    EncodedPainting { metadata, tables }
}

fn decode_painting(painting: LinkedPainting) -> [Kernel; 4] {
    let linker::UnitMetadata {
        contract,
        export: _,
        body: wire,
    } = linker::decode_metadata(painting.metadata)
        .expect("include_svg! emitted valid v1alpha2 painting metadata");
    let wire = wire.expect("include_svg! painting carries v1alpha2 WireIr");
    let (arena, tuple_root) =
        linker::decode_term(&wire, |pk| linker::LinkRegistry::global().resolve_ref(pk))
            .expect("include_svg! painting WireIr decodes");
    assert_eq!(
        arena.buffers().len(),
        painting.tables.len(),
        "include_svg! painting buffer count matches carried static tables"
    );
    assert_eq!(
        contract.signature.buffers.len(),
        painting.tables.len(),
        "include_svg! painting contract buffer count matches carried static tables"
    );

    let tables: Vec<(BufferIdentity, Arc<[f32]>)> = arena
        .buffers()
        .iter()
        .zip(painting.tables)
        .map(|(decl, &raw)| {
            let (chunks, remainder) = raw.as_chunks::<{ size_of::<f32>() }>();
            assert!(
                remainder.is_empty(),
                "include_svg! table byte length is a multiple of 4"
            );
            let data: Arc<[f32]> = chunks
                .iter()
                .map(|&chunk| f32::from_bits(u32::from_le_bytes(chunk)))
                .collect();
            assert_eq!(
                data.len(),
                decl.width as usize * decl.height as usize,
                "include_svg! table element count matches declared buffer extent"
            );
            (decl.id, data)
        })
        .collect();

    let node = arena.at(tuple_root);
    assert!(
        matches!(node.get(), ExprData::Op(OpKind::Tuple)),
        "include_svg! painting root is a 4-channel tuple"
    );
    let child_ids: [ExprId; 4] = node
        .children()
        .map(|child| arena.id_of(child))
        .collect::<Vec<_>>()
        .try_into()
        .expect("include_svg! painting tuple has 4 channels");

    child_ids.map(|child_id| {
        let canonical = arena.term(child_id).canonical();
        let (ch_arena, ch_root) = arena.relink(child_id, &canonical.buffers, &canonical.uniforms);
        let mut kernel = Kernel::from_parts(ch_arena, ch_root);
        for decl in &canonical.buffers {
            let data = tables
                .iter()
                .find_map(|(id, data)| (*id == decl.id).then(|| Arc::clone(data)))
                .expect("every decoded SVG buffer has static table data");
            kernel = kernel.with_buffer_data(decl.id, data);
        }
        kernel
    })
}

/// One channel's producer unit at one tile shape, compiled at build time into
/// `v1alpha2` linker metadata and static native code tiers.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct LinkedUnitDesc {
    /// Which of the four channels, red first.
    pub channel: usize,
    /// Portable `v1alpha2` static linker descriptor and native code tiers.
    pub unit: StaticUnitDesc,
}

/// What an `include_svg!` expansion names. Not public API.
#[doc(hidden)]
pub mod __macro {
    pub use super::{EncodedPainting, LinkedPainting, LinkedUnitDesc, Svg, encode_painting};
    pub use pixelflow_codegen::__static_tiers as static_tiers;
    pub use pixelflow_codegen::linker::StaticUnitDesc;
    pub use pixelflow_core::lattice::manifold::producer_shapes;
}

impl Layer {
    /// This layer composited over `back`.
    fn over(&self, back: &Rgba) -> Rgba {
        let coverage = glyph(&self.outline).kernel_for(self.rule);
        let [r, g, b, alpha] = self.brush.channels();
        let ink = coverage.mul(&alpha).mul(&Kernel::constant(self.opacity));
        Rgba::new(r, g, b, 1.0).mix(ink, back)
    }
}

impl Brush {
    /// Straight colour, channel by channel.
    fn channels(&self) -> [Kernel; 4] {
        match self {
            Self::Solid(color) => color.map(Kernel::constant),
            Self::Linear { frame, stops } => ramp(&linear_ramp(frame_of(*frame)), stops),
            Self::Radial { frame, stops } => ramp(&radial_ramp(frame_of(*frame)), stops),
        }
    }
}

fn frame_of([a, b, c, d, e, f]: [f32; 6]) -> GradientFrame {
    GradientFrame { a, b, c, d, e, f }
}

/// The colour at gradient parameter `t`, interpolated between consecutive
/// stops: the first stop's colour, carried toward each later one as `t`
/// passes its interval.
fn ramp(t: &Kernel, stops: &[Stop]) -> [Kernel; 4] {
    let first = stops[0].color.map(Kernel::constant);
    stops.windows(2).fold(first, |color, pair| {
        let (lo, hi) = (pair[0].offset, pair[1].offset);
        let w = if hi > lo {
            stop_blend(t, lo, hi)
        } else {
            stop_edge(t, hi)
        };
        std::array::from_fn(|i| {
            let toward = Kernel::constant(pair[1].color[i]);
            color[i].add(&toward.sub(&color[i]).mul(&w))
        })
    })
}

/// usvg skips what it does not render without saying so — text, without its
/// font machinery, and foreign content — so those are refused before it reads.
fn refuse_unrendered_elements(text: &str) -> Result<(), SvgError> {
    let doc = usvg::roxmltree::Document::parse(text).map_err(|e| SvgError::Parse(e.to_string()))?;
    let refused = ["text", "foreignObject"];
    if let Some(node) = doc
        .descendants()
        .find(|n| n.is_element() && refused.contains(&n.tag_name().name()))
    {
        return Err(unsupported(format!(
            "<{}> (convert text to paths first)",
            node.tag_name().name()
        )));
    }
    // usvg resolves `<use>` within the document and drops the rest without a
    // word: a piece of the picture missing. Refuse what is left after the
    // library was inlined.
    match doc.descendants().find_map(|n| {
        let href = href(&n)?;
        (n.tag_name().name() == "use" && !href.starts_with('#')).then_some(href)
    }) {
        Some(href) => Err(unsupported(format!(
            "<use href=\"{href}\">: a reference to another document (pass it as the library)"
        ))),
        None => Ok(()),
    }
}

/// `p` under `t`.
fn mapped(t: Transform, [x, y]: [f32; 2]) -> [f32; 2] {
    [t.sx * x + t.kx * y + t.tx, t.ky * x + t.sy * y + t.ty]
}

/// A node's `href` or `xlink:href`.
fn href<'a>(n: &usvg::roxmltree::Node<'a, '_>) -> Option<&'a str> {
    n.attributes()
        .find(|a| a.name() == "href")
        .map(|a| a.value())
}

/// The map from user space (the root `viewBox`) to the canvas usvg places
/// paths in. Uniform only: a stretched viewBox scales the two axes apart,
/// which no single pixel density can describe.
fn user_space(text: &str) -> Result<Transform, SvgError> {
    let doc = usvg::roxmltree::Document::parse(text).map_err(|e| SvgError::Parse(e.to_string()))?;
    let root = doc.root_element();
    let length = |name: &str| -> Option<f32> {
        let v = root.attribute(name)?;
        v.trim_end_matches("px").trim().parse().ok()
    };
    let Some(view_box) = root.attribute("viewBox") else {
        return Ok(Transform::identity());
    };
    let v: Vec<f32> = view_box
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| SvgError::Parse(format!("viewBox `{view_box}`")))?;
    let [x, y, w, h] = v[..] else {
        return Err(SvgError::Parse(format!("viewBox `{view_box}`")));
    };
    let (sx, sy) = match (length("width"), length("height")) {
        (Some(cw), Some(ch)) => (cw / w, ch / h),
        (Some(cw), None) => (cw / w, cw / w),
        (None, Some(ch)) => (ch / h, ch / h),
        (None, None) => (1.0, 1.0),
    };
    if (sx - sy).abs() > f32::EPSILON * sx.abs().max(1.0) * 4.0 {
        return Err(unsupported(format!(
            "a viewBox scaled {sx} by {sy}: user units are not square pixels"
        )));
    }
    Ok(Transform::from_row(sx, 0.0, 0.0, sx, -x * sx, -y * sx))
}

/// The group `id`, refusing one whose enclosing groups change how it looks:
/// read alone it is drawn as if they did not.
fn selected<'t>(root: &'t usvg::Group, id: &str) -> Result<&'t usvg::Group, SvgError> {
    fn path<'t>(g: &'t usvg::Group, id: &str, chain: &mut Vec<&'t usvg::Group>) -> bool {
        chain.push(g);
        if g.id() == id {
            return true;
        }
        for child in g.children() {
            if let usvg::Node::Group(child) = child
                && path(child, id, chain)
            {
                return true;
            }
        }
        chain.pop();
        false
    }
    let mut chain = Vec::new();
    if !path(root, id, &mut chain) {
        return Err(unsupported(format!("no group `{id}`")));
    }
    let (target, enclosing) = chain.split_last().expect("a found group is on its path");
    for g in enclosing {
        if g.opacity().get() < 1.0
            || g.clip_path().is_some()
            || g.mask().is_some()
            || !g.filters().is_empty()
            || g.blend_mode() != usvg::BlendMode::Normal
        {
            return Err(unsupported(format!(
                "group `{id}` read alone inside `{}`, whose opacity, clip, mask, filter or \
                 blend applies to it",
                g.id()
            )));
        }
    }
    Ok(target)
}

/// `text` with every element `library` is referenced for (`name#id`),
/// and everything those reference within the library, copied into a
/// `<defs>` of its own, and the references made local.
fn inline_library(text: &str, library: Library<'_>) -> Result<String, SvgError> {
    let doc = usvg::roxmltree::Document::parse(text).map_err(|e| SvgError::Parse(e.to_string()))?;
    let lib_text = std::str::from_utf8(library.svg)
        .map_err(|_| SvgError::Parse(format!("library `{}` is not UTF-8", library.name)))?;
    let lib = usvg::roxmltree::Document::parse(lib_text)
        .map_err(|e| SvgError::Parse(format!("library `{}`: {e}", library.name)))?;
    let prefix = format!("{}#", library.name);
    let mut wanted: Vec<String> = doc
        .descendants()
        .filter_map(|n| href(&n)?.strip_prefix(prefix.as_str()).map(str::to_owned))
        .collect();
    if wanted.is_empty() {
        return Ok(text.to_owned());
    }
    let mut copied = std::collections::BTreeSet::new();
    let mut defs = String::new();
    while let Some(id) = wanted.pop() {
        if !copied.insert(id.clone()) {
            continue;
        }
        if doc
            .descendants()
            .any(|n| n.attribute("id") == Some(id.as_str()))
        {
            return Err(unsupported(format!(
                "`{id}` is defined both here and in library `{}`",
                library.name
            )));
        }
        let node = lib
            .descendants()
            .find(|n| n.attribute("id") == Some(id.as_str()))
            .ok_or_else(|| unsupported(format!("library `{}` has no `{id}`", library.name)))?;
        // What the copy itself references within the library comes along.
        for inner in node.descendants() {
            if let Some(local) = href(&inner).and_then(|h| h.strip_prefix('#')) {
                wanted.push(local.to_owned());
            }
            for a in inner.attributes() {
                let mut rest = a.value();
                while let Some(at) = rest.find("url(#") {
                    let tail = &rest[at + 5..];
                    let end = tail.find(')').unwrap_or(tail.len());
                    wanted.push(tail[..end].to_owned());
                    rest = &tail[end..];
                }
            }
        }
        defs.push_str(&lib_text[node.range()]);
    }
    let root = doc.root_element();
    let open_end = root
        .first_child()
        .map(|c| c.range().start)
        .ok_or_else(|| SvgError::Parse("an empty <svg>".into()))?;
    let mut out = String::with_capacity(text.len() + defs.len() + 16);
    out.push_str(&text[..open_end]);
    out.push_str("<defs>");
    out.push_str(&defs);
    out.push_str("</defs>");
    out.push_str(&text[open_end..]);
    for quote in ['"', '\''] {
        out = out.replace(&format!("{quote}{prefix}"), &format!("{quote}#"));
    }
    Ok(out)
}

/// Every painted layer under `g`, in painter's order, appended to `layers`.
fn group(g: &usvg::Group, frame: Transform, layers: &mut Vec<Layer>) -> Result<(), SvgError> {
    if g.clip_path().is_some() {
        return Err(unsupported(format!("clip-path on group `{}`", g.id())));
    }
    if g.mask().is_some() {
        return Err(unsupported(format!("mask on group `{}`", g.id())));
    }
    if !g.filters().is_empty() {
        return Err(unsupported(format!("filter on group `{}`", g.id())));
    }
    if g.blend_mode() != usvg::BlendMode::Normal {
        return Err(unsupported(format!(
            "mix-blend-mode {:?} on group `{}`",
            g.blend_mode(),
            g.id()
        )));
    }
    let mut inner = Vec::new();
    for child in g.children() {
        match child {
            usvg::Node::Group(child) => group(child, frame, &mut inner)?,
            usvg::Node::Path(path) => painted(path, frame, &mut inner)?,
            usvg::Node::Image(image) => {
                return Err(unsupported(format!("<image> `{}`", image.id())));
            }
            usvg::Node::Text(text) => return Err(unsupported(format!("<text> `{}`", text.id()))),
        }
    }
    let opacity = g.opacity().get();
    if opacity < 1.0 {
        // A group's opacity applies to the group composited as one image.
        // That is each layer's opacity only when there is one layer.
        if inner.len() > 1 {
            return Err(unsupported(format!(
                "opacity {opacity} on group `{}`, which paints {} overlapping layers",
                g.id(),
                inner.len()
            )));
        }
        for layer in &mut inner {
            layer.opacity *= opacity;
        }
    }
    layers.append(&mut inner);
    Ok(())
}

/// The fill and stroke of `path`, in its paint order.
fn painted(path: &usvg::Path, frame: Transform, layers: &mut Vec<Layer>) -> Result<(), SvgError> {
    if !path.is_visible() {
        return Ok(());
    }
    let to_pixels = path.abs_transform().post_concat(frame);
    let fill = |layers: &mut Vec<Layer>| -> Result<(), SvgError> {
        let Some(fill) = path.fill() else {
            return Ok(());
        };
        let outline = outline(path.data().clone(), to_pixels, path.id())?;
        let rule = match fill.rule() {
            usvg::FillRule::NonZero => FillRule::NonZero,
            usvg::FillRule::EvenOdd => FillRule::EvenOdd,
        };
        let brush = brush(fill.paint(), to_pixels, path.id())?;
        push(layers, outline, rule, brush, fill.opacity().get());
        Ok(())
    };
    let stroke = |layers: &mut Vec<Layer>| -> Result<(), SvgError> {
        let Some(stroke) = path.stroke() else {
            return Ok(());
        };
        // Stroke in user space, where the width and dashes are measured, then
        // place the region it bounds; the resolution scale is how finely the
        // stroker flattens round joins and caps for the pixels they land on.
        let resolution = (to_pixels.sx * to_pixels.sy - to_pixels.kx * to_pixels.ky)
            .abs()
            .sqrt();
        let style = stroke.to_tiny_skia();
        let dashed = match &style.dash {
            Some(dash) => path.data().dash(dash, resolution),
            None => Some(path.data().clone()),
        };
        let Some(outlined) = dashed.and_then(|p| p.stroke(&style, resolution)) else {
            // A zero-width stroke or a dash pattern with nothing on: no ink.
            return Ok(());
        };
        let outline = outline(outlined, to_pixels, path.id())?;
        let brush = brush(stroke.paint(), to_pixels, path.id())?;
        // A stroke's outline is filled under the non-zero rule: where its own
        // edges overlap, at joins and self-crossings, is still the stroke.
        push(
            layers,
            outline,
            FillRule::NonZero,
            brush,
            stroke.opacity().get(),
        );
        Ok(())
    };
    match path.paint_order() {
        usvg::PaintOrder::FillAndStroke => {
            fill(layers)?;
            stroke(layers)
        }
        usvg::PaintOrder::StrokeAndFill => {
            stroke(layers)?;
            fill(layers)
        }
    }
}

fn push(layers: &mut Vec<Layer>, outline: Outline, rule: FillRule, brush: Brush, opacity: f32) {
    if outline.is_empty() {
        return;
    }
    layers.push(Layer {
        outline,
        rule,
        brush,
        opacity,
    });
}

fn brush(paint: &usvg::Paint, to_pixels: Transform, id: &str) -> Result<Brush, SvgError> {
    match paint {
        usvg::Paint::Color(c) => Ok(Brush::Solid(rgb(*c, 1.0))),
        usvg::Paint::LinearGradient(g) => {
            let stops = stops(g, id)?;
            let Some(to_gradient) = gradient_frame(g, to_pixels) else {
                return Err(unsupported(format!(
                    "a singular gradient transform on `{id}`"
                )));
            };
            let (dx, dy) = (g.x2() - g.x1(), g.y2() - g.y1());
            let length2 = dx * dx + dy * dy;
            if length2 == 0.0 {
                // SVG paints a zero-length gradient with its last stop.
                return Ok(Brush::Solid(stops[stops.len() - 1].color));
            }
            // t = ((u, v) − (x1, y1)) · d / |d|², with (u, v) the pixel in
            // the gradient's frame: still affine in the pixel.
            let Transform {
                sx,
                ky,
                kx,
                sy,
                tx,
                ty,
            } = to_gradient;
            let a = (dx * sx + dy * ky) / length2;
            let c = (dx * kx + dy * sy) / length2;
            let e = (dx * (tx - g.x1()) + dy * (ty - g.y1())) / length2;
            Ok(Brush::Linear {
                frame: [a, 0.0, c, 0.0, e, 0.0],
                stops: Cow::Owned(stops),
            })
        }
        usvg::Paint::RadialGradient(g) => {
            let stops = stops(g, id)?;
            if g.fx() != g.cx() || g.fy() != g.cy() || g.fr().get() != 0.0 {
                return Err(unsupported(format!(
                    "a focal radial gradient (fx, fy or fr) on `{id}`"
                )));
            }
            let Some(to_gradient) = gradient_frame(g, to_pixels) else {
                return Err(unsupported(format!(
                    "a singular gradient transform on `{id}`"
                )));
            };
            let r = g.r().get();
            if r == 0.0 {
                return Ok(Brush::Solid(stops[stops.len() - 1].color));
            }
            // (u, v) = ((pixel in the gradient's frame) − c) / r.
            let Transform {
                sx,
                ky,
                kx,
                sy,
                tx,
                ty,
            } = to_gradient;
            Ok(Brush::Radial {
                frame: [
                    sx / r,
                    ky / r,
                    kx / r,
                    sy / r,
                    (tx - g.cx()) / r,
                    (ty - g.cy()) / r,
                ],
                stops: Cow::Owned(stops),
            })
        }
        usvg::Paint::Pattern(p) => {
            Err(unsupported(format!("pattern paint `{}` on `{id}`", p.id())))
        }
    }
}

/// The map from a pixel to the gradient's own frame: the inverse of
/// gradient → user → pixel.
fn gradient_frame(g: &usvg::BaseGradient, to_pixels: Transform) -> Option<Transform> {
    to_pixels.pre_concat(g.transform()).invert()
}

fn stops(g: &usvg::BaseGradient, id: &str) -> Result<Vec<Stop>, SvgError> {
    if g.spread_method() != usvg::SpreadMethod::Pad {
        return Err(unsupported(format!(
            "spreadMethod {:?} on gradient `{}` of `{id}`",
            g.spread_method(),
            g.id()
        )));
    }
    if g.stops().is_empty() {
        return Err(unsupported(format!("gradient `{}` with no stops", g.id())));
    }
    Ok(g.stops()
        .iter()
        .map(|s| Stop {
            offset: s.offset().get(),
            color: rgb(s.color(), s.opacity().get()),
        })
        .collect())
}

fn rgb(c: usvg::Color, alpha: f32) -> Color {
    let [r, g, b] = [c.red, c.green, c.blue].map(|v| f32::from(v) / 255.0);
    [r, g, b, alpha]
}

/// `path` placed by `to_pixels`, as closed contours of lines and quadratics.
///
/// Every subpath is closed, as filling one closes it. Each segment starts at
/// the exact point the last one ended — one value, shared — so the contour
/// closes exactly ([`Contour::new`](crate::vector::Contour::new)'s condition); a cubic's pieces end at its
/// own end point, never at a recomputed one.
fn outline(
    path: tiny_skia_path::Path,
    to_pixels: Transform,
    id: &str,
) -> Result<Outline, SvgError> {
    let placed = path
        .transform(to_pixels)
        .ok_or_else(|| unsupported(format!("a non-finite placement of `{id}`")))?;
    let mut builder = Outline::builder();
    for segment in placed.segments() {
        match segment {
            PathSegment::MoveTo(p) => {
                builder.move_to([p.x, p.y]);
            }
            PathSegment::LineTo(p) => {
                builder.line_to([p.x, p.y]);
            }
            PathSegment::QuadTo(c, p) => {
                builder.quad_to([c.x, c.y], [p.x, p.y]);
            }
            PathSegment::CubicTo(c1, c2, p) => {
                builder.cubic_to([c1.x, c1.y], [c2.x, c2.y], [p.x, p.y]);
            }
            PathSegment::Close => {
                builder.close();
            }
        }
    }
    Ok(builder.build())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rgba8;
    use pixelflow_core::Lattice;

    const SAMPLE_SVG: &[u8] = br##"
<svg xmlns="http://www.w3.org/2000/svg" width="16" height="12" viewBox="0 0 16 12">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1d3557"/>
      <stop offset="1" stop-color="#e63946"/>
    </linearGradient>
  </defs>
  <rect x="1" y="1" width="14" height="10" rx="2" fill="url(#g)"/>
  <circle cx="8" cy="6" r="3" fill="#f1faee" opacity="0.8"/>
</svg>
"##;

    #[test]
    fn painting_v1alpha2_wire_round_trip_preserves_channels_tables_and_pixels() {
        let drawing = Drawing::parse(SAMPLE_SVG, 1.0).expect("parses").tiled();
        let original = drawing.channels();
        let encoded = encode_painting(&original);

        let metadata: &'static [u8] = Box::leak(encoded.metadata.into_boxed_slice());
        let tables: &'static [&'static [u8]] = Box::leak(
            encoded
                .tables
                .into_iter()
                .map(|t| -> &'static [u8] { Box::leak(t.into_boxed_slice()) })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        // Two layers share two distinct piece-row tables across all four channels.
        assert_eq!(tables.len(), drawing.layers().len());

        let decoded = decode_painting(LinkedPainting { metadata, tables });
        for (a, b) in original.iter().zip(&decoded) {
            assert_eq!(
                linker::Contract::from_kernel(&a.linked()).portable_key,
                linker::Contract::from_kernel(b).portable_key,
                "decoded channel preserves portable contract identity"
            );
            assert_eq!(
                a.link_signature().expanded.key,
                b.link_signature().expanded.key,
                "decoded channel preserves canonical key"
            );
        }

        // All four decoded channels share the exact same BufferIdentity per layer.
        assert_eq!(decoded[0].buffers(), decoded[3].buffers());

        let extent = drawing.extent();
        let orig_packed = Rgba::from(original)
            .over(&Rgba::clear())
            .packed_for::<Rgba8>();
        let dec_packed = Rgba::from(decoded)
            .over(&Rgba::clear())
            .packed_for::<Rgba8>();
        let orig_px = Lattice::new(extent).bake(&orig_packed);
        let dec_px = Lattice::new(extent).bake(&dec_packed);
        let orig_bits: Vec<u32> = orig_px.buffer().iter().map(|w| w.to_bits()).collect();
        let dec_bits: Vec<u32> = dec_px.buffer().iter().map(|w| w.to_bits()).collect();
        assert_eq!(orig_bits, dec_bits);
    }
}
