//! Lexical ambient-coordinate scoping syntax: `with <coords> { <body> }`.
//!
//! Rust's `syn` parser does not have a `with` keyword, so before `syn::parse2`
//! runs we rewrite every `with <coords> { <body> }` expression into an internal
//! sentinel macro invocation `__pixelflow_with__!(<coords>, { <body> })`.
//!
//! Because a parenthesized macro invocation is a primary expression in Rust's
//! grammar, `syn` preserves every precedence rule and expression position
//! automatically: block tails (`{ with (u, v) { X } }`), binary ops
//! (`with (u, v) { X } + 1.0`), unary ops (`-with (u, v) { X }`), method and
//! field receivers (`with (u, v) { X }.clamp(0.0, 1.0)`), `if` conditions and
//! arms, `let` initializers, and fold bodies.
//!
//! Any occurrence of `__pixelflow_with__` in the user's raw input is rejected
//! before rewriting so user code cannot spoof the sentinel.

use super::block::convert_block;
use super::expr::{Nesting, convert_expr};
use crate::frontend::ast::{Expr, Name, WithCoords, WithExpr};
use proc_macro2::{Delimiter, Group, Spacing, Span, TokenStream, TokenTree};
use syn::Token;
use syn::parse::{Parse, ParseStream, Parser};

/// Internal sentinel macro name emitted by [`preprocess`] and recognized by
/// `expr.rs` / `block.rs`.
const SENTINEL: &str = "__pixelflow_with__";

mod kw {
    syn::custom_keyword!(with);
}

/// Reject sentinel spoofing and rewrite `with <coords> { <body> }` expressions
/// into `__pixelflow_with__!(<coords>, { <body> })` before `syn` parses the
/// `kernel!` input.
///
/// When the input contains no bare `with` identifier outside attributes, the
/// original `TokenStream` is returned untouched with zero rebuilding.
pub(super) fn preprocess(input: TokenStream) -> syn::Result<TokenStream> {
    if !scan_and_check_sentinel(&input)? {
        return Ok(input);
    }
    rewrite_stream(input)
}

/// Whether `mac` is the internal sentinel emitted by [`preprocess`].
pub(super) fn is_sentinel(mac: &syn::Macro) -> bool {
    mac.path.is_ident(SENTINEL)
}

/// Constant-time span of the original `with` keyword stored on the sentinel
/// macro's path.
pub(super) fn sentinel_span(mac: &syn::Macro) -> Span {
    mac.path
        .segments
        .first()
        .map_or_else(Span::call_site, |seg| seg.ident.span())
}

/// Convert a sentinel `__pixelflow_with__!(<coords>, { <body> })` macro
/// invocation into [`Expr::With`].
pub(super) fn convert_with(mac: syn::Macro, nesting: Nesting) -> syn::Result<Expr> {
    let span = sentinel_span(&mac);
    let WithArgs { coords, body } = syn::parse2(mac.tokens)?;
    let coords = convert_with_coords(coords, nesting)?;
    let body = convert_block(body, nesting)?;
    Ok(Expr::With(WithExpr { coords, body, span }))
}

/// Refusal when `with` appears at top-level item position in a `kernel!` block.
pub(super) fn refuse_item_with(span: Span) -> syn::Error {
    syn::Error::new(
        span,
        "`with` is an expression, not a top-level item of a `kernel!` block\n\
         \n\
         help: use `with (u, v) { ... }` inside a `fn` body or closure kernel",
    )
}

struct WithArgs {
    coords: syn::Expr,
    body: syn::Block,
}

impl Parse for WithArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let coords: syn::Expr = input.parse()?;
        input.parse::<Token![,]>()?;
        let body: syn::Block = input.parse()?;
        Ok(Self { coords, body })
    }
}

/// Iterative scan over every token in `input`:
/// - refuses any identifier naming [`SENTINEL`] (even inside attributes or raw idents);
/// - returns `true` iff any bare `with` identifier appears outside attributes.
fn scan_and_check_sentinel(input: &TokenStream) -> syn::Result<bool> {
    let mut saw_with = false;
    // `(stream, in_attribute)`
    let mut stack = vec![(input.clone(), false)];
    while let Some((stream, in_attr)) = stack.pop() {
        let mut after_hash = false;
        for tt in stream {
            match tt {
                TokenTree::Ident(id) => {
                    after_hash = false;
                    if Name::of(&id) == *SENTINEL {
                        return Err(syn::Error::new(
                            id.span(),
                            format!("identifier `{SENTINEL}` is reserved for internal use"),
                        ));
                    }
                    if !in_attr && id == "with" {
                        saw_with = true;
                    }
                }
                TokenTree::Punct(p) => {
                    if p.as_char() == '#' {
                        after_hash = true;
                    } else if p.as_char() == '!' && after_hash {
                        // `#![...]` inner attribute keeps `after_hash` armed.
                    } else {
                        after_hash = false;
                    }
                }
                TokenTree::Group(g) => {
                    let is_attr_bracket = g.delimiter() == Delimiter::Bracket && after_hash;
                    after_hash = false;
                    stack.push((g.stream(), in_attr || is_attr_bracket));
                }
                TokenTree::Literal(_) => {
                    after_hash = false;
                }
            }
        }
    }
    Ok(saw_with)
}

/// Bottom-up rewrite: first rewrite every non-attribute nested group, then
/// rewrite `with` expressions at this level so nested `with` inside
/// parenthesized or braced coordinate expressions is already valid Rust syntax
/// when `syn::Expr::parse_without_eager_brace` parses `<coords>`.
fn rewrite_stream(input: TokenStream) -> syn::Result<TokenStream> {
    let mut rebuilt = TokenStream::new();
    let mut after_hash = false;
    for tt in input {
        match tt {
            TokenTree::Punct(p) => {
                if p.as_char() == '#' {
                    after_hash = true;
                } else if p.as_char() == '!' && after_hash {
                    // `#![...]` inner attribute.
                } else {
                    after_hash = false;
                }
                rebuilt.extend([TokenTree::Punct(p)]);
            }
            TokenTree::Group(g) => {
                let is_attr_bracket = g.delimiter() == Delimiter::Bracket && after_hash;
                after_hash = false;
                if is_attr_bracket {
                    rebuilt.extend([TokenTree::Group(g)]);
                } else {
                    let inner = rewrite_stream(g.stream())?;
                    let mut new_group = Group::new(g.delimiter(), inner);
                    new_group.set_span(g.span());
                    rebuilt.extend([TokenTree::Group(new_group)]);
                }
            }
            other => {
                after_hash = false;
                rebuilt.extend([other]);
            }
        }
    }
    rewrite_level.parse2(rebuilt)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Prev {
    None,
    Dot,
    Colon1,
    Colon2,
    DeclKw,
    Other,
}

fn rewrite_level(input: ParseStream) -> syn::Result<TokenStream> {
    let mut out = TokenStream::new();
    let mut prev = Prev::None;

    while !input.is_empty() {
        if input.peek(kw::with) {
            // After `.` (e.g. `x.with()`) or `::` (e.g. `foo::with`), leave the
            // identifier alone so the normal method/field/path diagnostic fires.
            if matches!(prev, Prev::Dot | Prev::Colon2) {
                let tt: TokenTree = input.parse()?;
                out.extend([tt]);
                prev = Prev::Other;
                continue;
            }
            let with_kw: kw::with = input.parse()?;
            if prev == Prev::DeclKw
                || input.peek(Token![:])
                || input.peek(Token![=])
                || input.peek(Token![,])
                || input.peek(Token![;])
                || input.peek(Token![|])
            {
                return Err(refuse_reserved_with(with_kw.span));
            }
            if input.is_empty() {
                return Err(syn::Error::new(
                    with_kw.span,
                    "expected coordinates and a `{ ... }` block after `with`\n\
                     \n\
                     help: write `with (u, v) { ... }` or `with p { ... }`",
                ));
            }
            let rewritten = parse_with_after_kw(with_kw.span, input)?;
            out.extend(rewritten);
            prev = Prev::Other;
            continue;
        }

        let tt: TokenTree = input.parse()?;
        prev = match &tt {
            TokenTree::Punct(p) if p.as_char() == '.' => Prev::Dot,
            TokenTree::Punct(p) if p.as_char() == ':' && prev == Prev::Colon1 => Prev::Colon2,
            TokenTree::Punct(p) if p.as_char() == ':' && p.spacing() == Spacing::Joint => {
                Prev::Colon1
            }
            TokenTree::Ident(id)
                if id == "fn" || id == "struct" || id == "const" || id == "let" =>
            {
                Prev::DeclKw
            }
            _ => Prev::Other,
        };
        out.extend([tt]);
    }

    Ok(out)
}

fn parse_with_after_kw(with_span: Span, input: ParseStream) -> syn::Result<TokenStream> {
    let coords_tokens = if input.peek(kw::with) {
        let inner_kw: kw::with = input.parse()?;
        parse_with_after_kw(inner_kw.span, input)?
    } else {
        let coords: syn::Expr = syn::Expr::parse_without_eager_brace(input).map_err(|err| {
            syn::Error::new(
                err.span(),
                format!(
                    "expected coordinates after `with`: {err}\n\
                     \n\
                     help: write `with (u, v) {{ ... }}` or `with p {{ ... }}`"
                ),
            )
        })?;
        quote::quote!(#coords)
    };

    if !input.peek(syn::token::Brace) {
        let span = if input.is_empty() {
            with_span
        } else {
            input.span()
        };
        return Err(syn::Error::new(
            span,
            "expected a `{ ... }` block after `with` coordinates\n\
             \n\
             help: write `with (u, v) { ... }` or `with p { ... }`",
        ));
    }
    let body_tt: TokenTree = input.parse()?;
    let sentinel = syn::Ident::new(SENTINEL, with_span);
    Ok(quote::quote!(#sentinel!(#coords_tokens, #body_tt)))
}

fn refuse_reserved_with(span: Span) -> syn::Error {
    syn::Error::new(
        span,
        "`with` is a reserved keyword in `kernel!` blocks for coordinate scoping\n\
         \n\
         help: rename this identifier, or write `with (u, v) { ... }` / `with p { ... }`",
    )
}

fn is_parenthesized_tuple(expr: &syn::Expr) -> bool {
    match expr {
        syn::Expr::Tuple(_) => true,
        syn::Expr::Paren(p) => is_parenthesized_tuple(&p.expr),
        _ => false,
    }
}

fn peel_parens_around_tuple(mut expr: syn::Expr) -> syn::Expr {
    if !is_parenthesized_tuple(&expr) {
        return expr;
    }
    while let syn::Expr::Paren(p) = expr {
        expr = *p.expr;
    }
    expr
}

fn convert_with_coords(expr: syn::Expr, nesting: Nesting) -> syn::Result<WithCoords> {
    match peel_parens_around_tuple(expr) {
        syn::Expr::Tuple(tuple) => {
            let span = tuple.paren_token.span.join();
            match tuple.elems.len() {
                2 => {
                    let mut elems = tuple.elems.into_iter();
                    let u = convert_expr(elems.next().expect("tuple of 2"), nesting)?;
                    let v = convert_expr(elems.next().expect("tuple of 2"), nesting)?;
                    Ok(WithCoords::Pair(Box::new(u), Box::new(v)))
                }
                0 => Err(syn::Error::new(
                    span,
                    "empty coordinate tuple in `with ()`\n\
                     \n\
                     note: `with` binds both coordinates `(u, v)` or a 2-field record\n\
                     help: write `with (u, v) { ... }` or `with p { ... }`",
                )),
                n => Err(syn::Error::new(
                    span,
                    format!(
                        "`with` expects 2 coordinates `(u, v)`, found a {n}-element tuple\n\
                         \n\
                         help: pass two `f32` expressions, `with (u, v) {{ ... }}`, or a 2-field \
                         record"
                    ),
                )),
            }
        }
        other => Ok(WithCoords::Record(Box::new(convert_expr(other, nesting)?))),
    }
}
