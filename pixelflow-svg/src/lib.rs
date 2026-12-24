//! `include_svg!`: an SVG document as a PixelFlow kernel whose compile was
//! done at build time and linked into the binary.
//!
//! ```
//! use pixelflow_core::{Kernel, Lattice};
//! use pixelflow_graphics::Rgba8;
//! use pixelflow_graphics::colors::Rgba;
//! use pixelflow_graphics::svg::Svg;
//! use pixelflow_svg::include_svg;
//!
//! static LOGO: Svg = include_svg!("tests/assets/square.svg", scale = 2.0);
//!
//! // A field like any other: place it, compose it, compile the scene.
//! let sprite = LOGO.at(Kernel::x(), Kernel::y()).over(&Rgba::rgb(0xffffff));
//! let pixels = Lattice::new(LOGO.extent()).bake(&sprite.packed_for::<Rgba8>());
//! # drop(pixels);
//! ```
//!
//! **What the expansion is.** A `pixelflow_graphics::svg::Svg`: the
//! document's painting, premultiplied, one named kernel per channel. It is a
//! kernel, and it is run the one way any kernel is run — a lattice compiles
//! and collapses it. What the build added is that compile. During expansion
//! each channel's plane producer (what a scene's write-through cache fills
//! the drawing's plane with) is saturated, extracted, scheduled and emitted
//! for every ISA tier at every tile shape the plane is filled at
//! (`pixelflow_codegen::aot`), and the bytes are placed in the executable's
//! text section. On first use they become those kernels' compile in the one
//! compile cache every lattice goes through, so the plane fills with code
//! that was there at load. Nothing reads them but the CPU, and no new way of
//! running a kernel exists for them.
//!
//! It is not a raster: the output of the build is a program.
//!
//! **Arguments**, after the path:
//! - `scale = <f32>`: pixels per user unit (default `1.0`). The drawing is
//!   placed at this scale *before* compiling, because its coverage is exact
//!   only under translation. User units are the root `viewBox`'s.
//! - `fit = <pixels>`: lower the scale until the box's longer side, measured
//!   in user units, is at most this many pixels.
//!
//! The box is then grown to whole scene-cache tiles (`Drawing::tiled`), so
//! each channel links one producer shape.
//! - `group = "<id>"`: read one `<g id>` alone, where the document places it,
//!   in a box of its bounds plus a pixel (default: the whole viewport).
//! - `library = "<path>"`: the document `<use href="<file name>#id">` may
//!   reference; its referenced elements are copied in. Any other external
//!   reference is a compile error.
//!
//! **Build it optimized.** The expansion runs the whole compiler. Cargo
//! builds proc macros unoptimized unless told otherwise, which makes every
//! expansion many times slower, so the workspace using this sets:
//!
//! ```toml
//! [profile.dev.build-override]
//! opt-level = 3
//! [profile.release.build-override]
//! opt-level = 3
//! ```
//!
//! and keeps its `include_svg!` statics in a crate of their own, so they
//! expand again only when the art changes.
//!
//! The path is relative to the invoking crate's `CARGO_MANIFEST_DIR`, and
//! editing the file rebuilds the expansion. A document using a feature that
//! cannot be painted exactly is a compile error naming the feature.

use std::path::PathBuf;

use proc_macro::TokenStream;
use proc_macro2::{Literal, Span, TokenStream as TokenStream2};
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::{Ident, LitFloat, LitStr, Token};

use pixelflow_codegen::aot;
use pixelflow_codegen::isa::Isa;
use pixelflow_graphics::svg::__macro::producer_shapes;
use pixelflow_graphics::svg::{Brush, Drawing, Layer, Library, Stop, View};
use pixelflow_graphics::vector::{FillRule, Segment};

/// Compile an SVG document into a `pixelflow_graphics::svg::Svg` whose
/// producers are linked code. See the [crate documentation](crate).
#[proc_macro]
pub fn include_svg(input: TokenStream) -> TokenStream {
    let request = syn::parse_macro_input!(input as Request);
    match expand(&request) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

struct Request {
    path: LitStr,
    scale: f32,
    fit: Option<u32>,
    group: Option<LitStr>,
    library: Option<LitStr>,
}

impl Parse for Request {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let path: LitStr = input.parse()?;
        let mut request = Request {
            path,
            scale: 1.0,
            fit: None,
            group: None,
            library: None,
        };
        while !input.is_empty() {
            input.parse::<Token![,]>()?;
            if input.is_empty() {
                break;
            }
            let key: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            match key.to_string().as_str() {
                "scale" => {
                    let lit: LitFloat = input.parse()?;
                    let scale: f32 = lit.base10_parse()?;
                    if !(scale.is_finite() && scale > 0.0) {
                        return Err(syn::Error::new(lit.span(), "scale is finite and positive"));
                    }
                    request.scale = scale;
                }
                "fit" => {
                    let lit: syn::LitInt = input.parse()?;
                    let fit: u32 = lit.base10_parse()?;
                    if fit == 0 {
                        return Err(syn::Error::new(lit.span(), "fit is a positive pixel count"));
                    }
                    request.fit = Some(fit);
                }
                "group" => request.group = Some(input.parse()?),
                "library" => request.library = Some(input.parse()?),
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!(
                            "unknown argument `{other}`: expected `scale`, `fit`, `group` or `library`"
                        ),
                    ));
                }
            }
        }
        Ok(request)
    }
}

fn expand(request: &Request) -> syn::Result<TokenStream2> {
    let span = request.path.span();
    let fail = |message: String| syn::Error::new(span, message);
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").ok_or_else(|| {
        fail("CARGO_MANIFEST_DIR is unset: include_svg! runs under Cargo".into())
    })?);
    let read = |relative: &LitStr| -> syn::Result<(PathBuf, Vec<u8>)> {
        let path = root.join(relative.value());
        let bytes = std::fs::read(&path).map_err(|e| {
            syn::Error::new(
                relative.span(),
                format!("cannot read {}: {e}", path.display()),
            )
        })?;
        Ok((path, bytes))
    };
    let tracked = |path: &PathBuf, at: Span| -> syn::Result<TokenStream2> {
        let source = path.to_str().ok_or_else(|| {
            syn::Error::new(
                at,
                format!(
                    "{} is not UTF-8, so it cannot be tracked for rebuilds",
                    path.display()
                ),
            )
        })?;
        // Editing a file rebuilds the expansion: rustc tracks the bytes an
        // `include_bytes!` names as an input of the invoking crate.
        Ok(quote! { const _: &[u8] = include_bytes!(#source); })
    };
    let (path, bytes) = read(&request.path)?;
    let mut tracking = vec![tracked(&path, span)?];
    let library = match &request.library {
        Some(lit) => {
            let (lib_path, lib_bytes) = read(lit)?;
            tracking.push(tracked(&lib_path, lit.span())?);
            let name = lib_path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| syn::Error::new(lit.span(), "a library is a UTF-8 file name"))?
                .to_owned();
            Some((name, lib_bytes))
        }
        None => None,
    };
    let group = request.group.as_ref().map(LitStr::value);
    let view = |scale| View {
        scale,
        group: group.as_deref(),
        library: library.as_ref().map(|(name, svg)| Library { name, svg }),
    };
    let read = |scale| {
        Drawing::read(&bytes, view(scale)).map_err(|e| fail(format!("{}: {e}", path.display())))
    };
    // `fit` lowers the scale until the longer side of the box, measured in
    // user units, is at most that many pixels.
    let scale = match request.fit {
        Some(fit) => {
            let longest = read(1.0)?
                .frame()
                .extent
                .into_iter()
                .max()
                .expect("two sides");
            request.scale.min(fit as f32 / longest as f32)
        }
        None => request.scale,
    };
    let drawing = read(scale)?.tiled();
    let frame = drawing.frame();
    let mut producers = Vec::new();
    for (channel, kernel) in drawing.producers().iter().enumerate() {
        for shape in producer_shapes(frame.extent) {
            let artifact = aot::compile(kernel, shape)
                .map_err(|e| fail(format!("{}: {e}", path.display())))?;
            producers.push(producer(channel, &artifact));
        }
    }
    let layers = drawing.layers().iter().map(layer);
    let [w, h] = frame.extent;
    let [ox, oy] = frame.origin.map(bits);
    let scale = bits(frame.scale);
    Ok(quote! {{
        #(#tracking)*
        static LAYERS: &[::pixelflow_graphics::svg::__macro::FrozenLayer] = &[#(#layers),*];
        static PRODUCERS: &[::pixelflow_graphics::svg::__macro::Producer] = &[#(#producers),*];
        ::pixelflow_graphics::svg::__macro::Svg::__new(
            ::pixelflow_graphics::svg::Frame {
                extent: [#w, #h],
                origin: [#ox, #oy],
                scale: #scale,
            },
            LAYERS,
            PRODUCERS,
        )
    }})
}

/// One channel's producer at one tile shape: its code for every tier, handed
/// to the target's tier seam, and the key it must be the compile of.
fn producer(channel: usize, artifact: &aot::Artifact) -> TokenStream2 {
    let code = |isa: Isa| -> Literal {
        let (_, bytes) = artifact
            .tiers
            .iter()
            .find(|(tier, _)| *tier == isa)
            .expect("aot::compile emits every tier");
        Literal::byte_string(bytes)
    };
    let (avx2, avx512, neon) = (code(Isa::Avx2), code(Isa::Avx512), code(Isa::Neon));
    let [w, h] = artifact.extent;
    let digest = artifact.digest;
    quote! {
        ::pixelflow_graphics::svg::__macro::Producer {
            channel: #channel,
            shape: [#w, #h],
            digest: #digest,
            tiers: ::pixelflow_graphics::svg::__macro::static_tiers!(
                avx2: #avx2, avx512: #avx512, neon: #neon
            ),
        }
    }
}

/// A layer as `static` data, every number bit for bit.
fn layer(layer: &Layer) -> TokenStream2 {
    let contours = layer.outline.contours.iter().map(|contour| {
        let segments = contour.segments().iter().map(|s| match *s {
            Segment::Line { from, to } => {
                let (from, to) = (point(from), point(to));
                quote! { ::pixelflow_graphics::vector::Segment::Line { from: #from, to: #to } }
            }
            Segment::Quad { from, control, to } => {
                let (from, control, to) = (point(from), point(control), point(to));
                quote! {
                    ::pixelflow_graphics::vector::Segment::Quad {
                        from: #from, control: #control, to: #to
                    }
                }
            }
        });
        quote! { &[#(#segments),*] }
    });
    let rule = match layer.rule {
        FillRule::NonZero => quote! { NonZero },
        FillRule::EvenOdd => quote! { EvenOdd },
    };
    let brush = brush(&layer.brush);
    let opacity = bits(layer.opacity);
    quote! {
        ::pixelflow_graphics::svg::__macro::FrozenLayer {
            contours: &[#(#contours),*],
            rule: ::pixelflow_graphics::vector::FillRule::#rule,
            brush: #brush,
            opacity: #opacity,
        }
    }
}

fn brush(brush: &Brush) -> TokenStream2 {
    let ramp = |frame: &[f32; 6], stops: &[Stop]| {
        let frame = frame.iter().map(|v| bits(*v));
        let stops = stops.iter().map(|stop| {
            let offset = bits(stop.offset);
            let color = stop.color.iter().map(|v| bits(*v));
            quote! { ::pixelflow_graphics::svg::Stop { offset: #offset, color: [#(#color),*] } }
        });
        quote! {
            frame: [#(#frame),*],
            stops: ::std::borrow::Cow::Borrowed(&[#(#stops),*]),
        }
    };
    match brush {
        Brush::Solid(color) => {
            let color = color.iter().map(|v| bits(*v));
            quote! { ::pixelflow_graphics::svg::Brush::Solid([#(#color),*]) }
        }
        Brush::Linear { frame, stops } => {
            let fields = ramp(frame, stops);
            quote! { ::pixelflow_graphics::svg::Brush::Linear { #fields } }
        }
        Brush::Radial { frame, stops } => {
            let fields = ramp(frame, stops);
            quote! { ::pixelflow_graphics::svg::Brush::Radial { #fields } }
        }
    }
}

fn point([x, y]: [f32; 2]) -> TokenStream2 {
    let (x, y) = (bits(x), bits(y));
    quote! { [#x, #y] }
}

/// `value`, bit for bit: a decimal literal would round-trip every finite
/// value, but not a NaN's payload, and the build's numbers are the program's.
fn bits(value: f32) -> TokenStream2 {
    let raw = Literal::u32_suffixed(value.to_bits());
    quote! { f32::from_bits(#raw) }
}
