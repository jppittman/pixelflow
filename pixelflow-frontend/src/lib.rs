//! # PixelFlow Language Frontend
//!
//! Standalone compiler frontend for the PixelFlow (`.pf`) DSL, usable both by
//! the `pixelflow-compiler` proc-macro crate and directly by AOT tools/CLIs
//! without the Rust proc-macro runtime.
//!
//! ## Architecture
//!
//! ```text
//! Source (.pf text or proc_macro2::TokenStream)
//!     │
//!     ▼ Parser (parser/)
//! AST (ast/)
//!     │
//!     ▼ Semantic Analysis (sema/)
//! Analyzed AST
//!     │
//!     ▼ Arena lowering (lower/)
//! ExprArena
//!     │
//!     ▼ `impl Optimize`  — `macro_tier()` saturates, `Identity` passes through
//! ExprArena
//!     ├──► AOT surface (aot.rs): `pixelflow_ir::Kernel`s + entry metadata in memory
//!     └──► Macro emission (emit/): Rust TokenStream that rebuilds a `Kernel` at load time
//! ```
//!
//! Two public surfaces live here:
//! - **Proc-macro expansion** ([`expand_kernel`], [`expand_kernel_raw`]):
//!   delegated to directly by the thin `pixelflow-compiler` `proc-macro` crate.
//! - **Direct `.pf` AOT compilation** ([`compile_pf_source`],
//!   [`compile_pf_tokens`]): lowers `.pf` source text directly into
//!   [`pixelflow_ir::Kernel`]s and entry metadata without Rust token emission.

mod aot;
mod ast;
mod emit;
mod lower;
mod parser;
mod sema;
#[cfg(test)]
mod tests;

pub use aot::{
    CompileError, CompiledConst, CompiledEntry, CompiledModule, ConstVal, EntryOutput,
    ParamDescriptor, ParamType, RecordSchema, UniformDescriptor, UniformKind, compile_pf_source,
    compile_pf_tokens,
};

use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_ir::optimize::{Identity, Optimize, Rewritten};
use pixelflow_ir::{ExprData, OpKind};
use pixelflow_search::Saturate;
use proc_macro2::TokenStream;

/// Expand a `kernel!` macro invocation with [`macro_tier()`] optimization.
///
/// Any refusal is returned as a `compile_error!` token stream at its span.
#[must_use]
pub fn expand_kernel(input: TokenStream) -> TokenStream {
    expand(input, &mut macro_tier())
}

/// Expand a `kernel_raw!` macro invocation with [`Identity`] (no optimization).
///
/// Any refusal is returned as a `compile_error!` token stream at its span.
#[must_use]
pub fn expand_kernel_raw(input: TokenStream) -> TokenStream {
    expand(input, &mut Identity)
}

/// The macro tier's optimizer: equality saturation over the template
/// vocabulary, under the same production policy the runtime tier uses.
///
/// It deliberately does **not** include `LowerDwrt`. A `Dwrt` node left
/// intact is what makes the chain rule work under composition — `Kernel::at`
/// warps by substituting into `Var` leaves, so the warp reaches a surviving
/// `Dwrt`'s operand and differentiates the warped function. Resolving
/// derivatives here would be a miscompilation under composition, and
/// `pixelflow-compiler/tests/derivative_under_warp.rs` pins that. The runtime
/// tier lowers them at bake time, after composition, in `legalize`'s order.
#[must_use]
pub fn macro_tier() -> impl Optimize {
    DwrtFree(Saturate::macro_tier())
}

/// Run `inner`, unless the term carries a `Dwrt`.
///
/// Saturation would resolve one — the chain rule is in the rule set, and a
/// `Dwrt` node is priced so the extractor never keeps it — which at expansion
/// time is the miscompilation `macro_tier` describes. It declines the *whole*
/// kernel rather than the `Dwrt` subterm, so a kernel carrying one reaches the
/// runtime tier unfused and is saturated once, there. Saturation with the
/// derivative rules withheld would fuse it without resolving anything; the
/// search crate exposes no such rule set.
struct DwrtFree<P>(P);

impl<P: Optimize> Optimize for DwrtFree<P> {
    fn optimize(&mut self, arena: &ExprArena, root: ExprId) -> Rewritten {
        // A derivative in a discarded field must not veto the selected program.
        let carries_dwrt = arena
            .at(root)
            .descendants()
            .any(|node| matches!(*node, ExprData::Op(OpKind::Dwrt)));
        if carries_dwrt {
            return Rewritten::Declined;
        }
        self.0.optimize(arena, root)
    }
}

/// Parse, analyze, lower, optimize, emit — the whole front end, over
/// `proc_macro2` tokens so that a test can run the pipeline the macros run.
/// The macros differ only in the optimizer they hand it.
///
/// A refusal is a span and a claim, whichever stage makes it.
pub(crate) fn front_end(
    input: TokenStream,
    optimizer: &mut dyn Optimize,
) -> syn::Result<TokenStream> {
    let analyzed = parser::parse(input).and_then(sema::analyze)?;
    emit::emit_kernel(&analyzed, optimizer)
}

/// [`front_end`] as a procedural macro expansion: a refusal is the
/// `compile_error!` at its span.
fn expand(input: TokenStream, optimizer: &mut dyn Optimize) -> TokenStream {
    front_end(input, optimizer).unwrap_or_else(syn::Error::into_compile_error)
}

/// Check a generated library's sibling file against its export-time digest.
/// Its existing `include_bytes!` also tracks the file as a Rust dependency.
#[doc(hidden)]
#[must_use]
pub fn verify_artifact(input: TokenStream, source: Option<&std::path::Path>) -> TokenStream {
    use syn::parse::Parser;

    let verify = |tokens: syn::parse::ParseStream<'_>| {
        let file: syn::LitStr = tokens.parse()?;
        tokens.parse::<syn::Token![,]>()?;
        let expected: syn::LitInt = tokens.parse()?;
        let path = source.ok_or_else(|| tokens.error("missing generated source path"))?;
        let name = file.value();
        let bytes = std::fs::read(path.with_file_name(&name))
            .map_err(|err| syn::Error::new(file.span(), format!("cannot read {name}: {err}")))?;
        if pixelflow_ir::key::fnv1a64(&bytes) != expected.base10_parse::<u64>()? {
            return Err(syn::Error::new(
                file.span(),
                format!("{name} does not match its generated Rust source"),
            ));
        }
        Ok(TokenStream::new())
    };
    verify
        .parse2(input)
        .unwrap_or_else(syn::Error::into_compile_error)
}
