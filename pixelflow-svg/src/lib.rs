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
//! let pixels = Lattice::new(LOGO.extent()).bake(&sprite.packed_for::<Rgba8>()).unwrap();
//! # drop(pixels);
//! ```
//!
//! **What the expansion is.** A `pixelflow_graphics::svg::Svg`: the
//! document's painting, premultiplied, one named kernel per channel. It is a
//! kernel, and it is run the one way any kernel is run — a lattice compiles
//! and collapses it. What the build added is that compile. During expansion
//! the 4-channel painting is serialized as `v1alpha4` `.pixelflow` metadata
//! (`Contract` + `WireIr` + carried piece-row tables), and each channel's
//! plane producer (what a scene's write-through cache fills the drawing's
//! plane with) is saturated, extracted, scheduled and emitted for every ISA
//! tier at every tile shape the plane is filled at, paired with its `v1alpha4`
//! linker metadata (`pixelflow::codegen::linker`) and placed in the
//! executable's text section. On first use those units register through
//! `pixelflow::linker::register_static_units` into
//! `LinkRegistry::global()`, so the plane fills with code that was there at
//! load. Nothing reads them but the CPU, and no new way of running a kernel
//! exists for them.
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

use pixelflow::__private::aot;
use pixelflow::__private::linker;
use pixelflow_graphics::svg::__macro::{encode_painting, producer_shapes};
use pixelflow_graphics::svg::{Drawing, Library, View};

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
    let encoded_painting = encode_painting(&drawing.channels());
    let painting_meta = Literal::byte_string(&encoded_painting.metadata);
    let painting_tables: Vec<Literal> = encoded_painting
        .tables
        .iter()
        .map(|bytes| Literal::byte_string(bytes))
        .collect();

    let mut units = Vec::new();
    for (channel, kernel) in drawing.producers().iter().enumerate() {
        for shape in producer_shapes(frame.extent) {
            let artifact = aot::compile(kernel, shape)
                .map_err(|e| fail(format!("{}: {e}", path.display())))?;
            let static_artifact = artifact.to_static_artifact(kernel);
            units.push(linked_unit(channel, &artifact, &static_artifact));
        }
    }
    let [w, h] = frame.extent;
    let [ox, oy] = frame.origin.map(bits);
    let scale = bits(frame.scale);
    Ok(quote! {{
        #(#tracking)*
        static PAINTING_META: &[u8] = #painting_meta;
        static PAINTING_TABLES: &[&[u8]] = &[#(#painting_tables),*];
        static UNITS: &[::pixelflow_graphics::svg::__macro::LinkedUnitDesc] = &[#(#units),*];
        ::pixelflow_graphics::svg::__macro::Svg::__new(
            ::pixelflow_graphics::svg::Frame {
                extent: [#w, #h],
                origin: [#ox, #oy],
                scale: #scale,
            },
            ::pixelflow_graphics::svg::__macro::LinkedPainting {
                metadata: PAINTING_META,
                tables: PAINTING_TABLES,
            },
            UNITS,
        )
    }})
}

/// One channel's producer at one tile shape in `v1alpha4` linker format:
/// `.pixelflow` metadata (`Contract` + `WireIr`), descriptor header fields,
/// and machine code for every tier handed to the target's tier seam.
fn linked_unit(
    channel: usize,
    artifact: &aot::Artifact,
    static_artifact: &linker::StaticArtifact,
) -> TokenStream2 {
    let contract = &static_artifact.contract;
    let meta_bytes = linker::encode_metadata(&linker::UnitMetadata {
        contract: contract.clone(),
        export: linker::ExportBinding::anonymous(),
        body: Some(static_artifact.body.clone()),
    });
    let metadata = Literal::byte_string(&meta_bytes);
    let mut flags = linker::FLAG_HAS_IR_BODY;
    if contract.cost_matrix.is_some() {
        flags |= linker::FLAG_HAS_COST_MATRIX;
    }
    if !contract.factorization.is_empty() {
        flags |= linker::FLAG_HAS_FACTORIZATION;
    }
    let portable_key = contract.portable_key.bits();
    let cache_digest = artifact.digest;
    let tables = u32::try_from(contract.signature.buffers.len())
        .expect("SVG producer buffer count fits u32");
    let uniforms = u32::try_from(contract.signature.uniforms.len())
        .expect("SVG producer uniform count fits u32");

    let code = |isa: linker::IsaTag| -> Literal {
        let bytes = artifact
            .tier_bytes(isa)
            .expect("aot::compile emits every tier");
        Literal::byte_string(bytes)
    };
    let (avx2, avx512, neon) = (
        code(linker::IsaTag::Avx2),
        code(linker::IsaTag::Avx512),
        code(linker::IsaTag::Neon),
    );
    let [w, h] = artifact.extent;
    quote! {
        ::pixelflow_graphics::svg::__macro::LinkedUnitDesc {
            channel: #channel,
            unit: ::pixelflow_graphics::svg::__macro::StaticUnitDesc {
                extent: [#w, #h],
                portable_key: #portable_key,
                cache_digest: #cache_digest,
                flags: #flags,
                tables: #tables,
                uniforms: #uniforms,
                metadata: #metadata,
                tiers: ::pixelflow_graphics::svg::__macro::static_tiers!(
                    avx2: #avx2, avx512: #avx512, neon: #neon
                ),
            },
        }
    }
}

/// `value`, bit for bit: a decimal literal would round-trip every finite
/// value, but not a NaN's payload, and the build's numbers are the program's.
fn bits(value: f32) -> TokenStream2 {
    let raw = Literal::u32_suffixed(value.to_bits());
    quote! { f32::from_bits(#raw) }
}
