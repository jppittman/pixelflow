//! An arena as the code that rebuilds it at load time, node by node, and
//! the snippets every emitted statement is spelled with.

use super::host::EntryContext;
use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::{Bound, ExprData, Fold, FoldHeader, Lit, Node, OpKind, SideTable};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::Ident;

/// `quote!` for the emission's own tokens: every identifier written in it is
/// at the macro's mixed-site span, so a local it binds (`__arena`, `__t3`,
/// `__lo`) is a different variable from a user's of the same spelling, which
/// keeps the call site's. A user's tokens interpolated into it keep theirs.
///
/// Mixed-site hygiene covers locals and labels only; an item or a path
/// resolves at the call site as ever. So a `const`
/// spelled like an emitted local (`const __lo: usize`) still meets it, and
/// rustc refuses that loudly (E0530, E0158, E0308 or E0005, by the type of
/// the `const`); the `__` prefix is what keeps an
/// unprefixed one from meeting a user's `lo`.
macro_rules! emitted {
    ($($tokens:tt)*) => {
        ::quote::quote_spanned!(::proc_macro2::Span::mixed_site()=> $($tokens)*)
    };
}
pub(super) use emitted;

/// A local of the emitted code, `prefix` then `n`.
pub(super) fn local(prefix: &str, n: u64) -> Ident {
    Ident::new(&format!("{prefix}{n}"), Span::mixed_site())
}

/// The statement declaring `slot`'s uniform in the arena being built, with
/// the call's `default`: an instance, minted per call, of the entry's
/// parameter at `position` of the list [`bind_parameters`] names, so an entry
/// expanded at compile time and one staged at run time declare an argument
/// alike.
pub(super) fn declare_uniform(slot: &Ident, position: usize, default: &TokenStream) -> TokenStream {
    emitted! {
        let #slot = __arena.declare_uniform(::pixelflow_core::__macro::ir::arena::UniformDecl {
            id: ::pixelflow_core::__macro::ir::arena::UniformIdentity::of(&__parameters[#position]),
            default: ::core::option::Option::Some(#default),
        });
    }
}

/// The statement naming the list `declare_uniform` indexes; nothing for an
/// entry with no uniforms, which indexes none.
pub(super) fn bind_parameters(parameters: Option<&TokenStream>) -> TokenStream {
    match parameters {
        Some(list) => emitted! { let __parameters = #list; },
        None => TokenStream::new(),
    }
}

/// Decode a fold's header bits. A zero literal range supplies the header's
/// bounds; the `Fold` itself carries only the monoid, binder and stride.
pub(super) fn fold_from_bits(fold: Fold) -> TokenStream {
    let bits = FoldHeader::new(fold, Bound::Lit(0), Bound::Lit(0)).to_bits();
    emitted! {
        ::pixelflow_core::__macro::ir::fold::FoldHeader::from_bits(#bits)
            .expect("kernel! emitted a well-formed fold header").fold()
    }
}

/// Emit the arena as code that rebuilds it at load time: every node the
/// root reaches, in the arena's order, children before parents.
///
/// `Dwrt` nodes are emitted as built: the macro tier never resolves one
/// (`macro_tier`), so a warp applied to the emitted kernel reaches the
/// `Dwrt`'s operand and the chain rule holds
/// (`tests/derivative_under_warp.rs`).
///
/// The arena's uniform table is declared first, one per argument of
/// `context`, in order: each with an identity minted per call and the
/// call's value as its default, so the kernel's arguments are that call's
/// and its program is every call's — every one declared, read or not, so a
/// positional binding cannot shift.
pub(super) fn arena_to_tokens(
    arena: &ExprArena,
    result: crate::frontend::lower::Value<ExprId>,
    context: &EntryContext,
) -> TokenStream {
    assert_eq!(
        arena.uniforms().len(),
        context.arguments.len(),
        "lowering declares one uniform per argument, and a relink restores the table"
    );
    let decls = context
        .arguments
        .iter()
        .enumerate()
        .skip(context.scheduled)
        .map(|(slot, value)| {
            declare_uniform(&uniform_var(slot as u64), slot - context.scheduled, value)
        });
    let parameters = bind_parameters(context.parameters.as_ref());
    let positions = positions(arena);
    let var_of = |n: Node<'_, ExprData>| node_var(positions[n]);
    let nodes = reached(arena, result.terms()).into_iter().map(|n| {
        let var = var_of(n);
        let expr = node(n, &var_of, context);
        emitted! {
            let #var = #expr;
        }
    });
    let kernel = super::host::kernel_from(
        result.map(|id| var_of(arena.at(id))),
        context.number.as_ref(),
    );
    emitted! {{
        let mut __arena = ::pixelflow_core::__macro::ir::arena::ExprArena::new();
        #parameters
        #(#decls)*
        #(#nodes)*
        #kernel
    }}
}

/// The variable holding a uniform slot's `UniformId` in the arena being
/// built.
fn uniform_var(slot: u64) -> Ident {
    local("__u", slot)
}

/// The variable holding the node at `position` in the arena being built.
fn node_var(position: u64) -> Ident {
    local("__e", position)
}

/// Where each node of `arena` sits in its order: the number its variable is
/// spelled with.
fn positions(arena: &ExprArena) -> SideTable<u64> {
    let mut positions = arena.dag().side_table(0);
    for (position, n) in arena.dag().iter().enumerate() {
        positions[n] = position as u64;
    }
    positions
}

/// The nodes `roots` reach, in the arena's order, children before parents:
/// what the emitted code builds. A node nothing reads — an unread
/// parameter's leaf — is not rebuilt; its uniform is still declared.
fn reached<'a>(arena: &'a ExprArena, roots: &[ExprId]) -> Vec<Node<'a, ExprData>> {
    let mut reached = arena.dag().side_table(false);
    let mut stack = roots.iter().map(|&id| arena.at(id)).collect::<Vec<_>>();
    while let Some(n) = stack.pop() {
        if std::mem::replace(&mut reached[n], true) {
            continue;
        }
        stack.extend(n.children());
    }
    arena.dag().iter().filter(|n| reached[*n]).collect()
}

pub(super) fn precision(
    proof: &crate::ir::requirement::Precision,
    kids: impl Iterator<Item = Ident>,
) -> TokenStream {
    let mut bytes = Vec::new();
    proof.write(&mut bytes);
    let record = proc_macro2::Literal::byte_string(&bytes);

    emitted! {{
        let mut __record=&#record[..];
        let __proof=::pixelflow_core::__macro::ir::requirement::Precision::read(&mut __record);
        ::core::assert!(__record.is_empty(),"trailing precision bytes");
        __arena.push_precision(__proof.into(),&[#(#kids),*])
    }}
}

/// One node, built in `__arena` from the nodes before it. `var_of` names the
/// variable holding a node.
fn node(
    n: Node<'_, ExprData>,
    var_of: &dyn Fn(Node<'_, ExprData>) -> Ident,
    context: &EntryContext,
) -> TokenStream {
    match (n.get(), &*n.kids()) {
        (ExprData::Precision(proof), children) => {
            precision(proof, children.iter().copied().map(var_of))
        }
        (ExprData::Var(i), _) => emitted! { __arena.push_var(#i) },
        (ExprData::Placeholder(identity), _) => {
            panic!("emit: fold index scope {identity} escaped without its binder")
        }
        // By bit pattern, not as a decimal literal: `quote`'s `f32`
        // impl goes through `Literal::f32_suffixed`, which asserts
        // `is_finite()` — and non-finite constants are ordinary here: a
        // `max_over`'s seed is `-inf`. Bits also roundtrip exactly, with
        // no decimal-formatting question to get wrong.
        (ExprData::Const(Lit::Real(v)), _) => {
            let bits = v.to_bits();
            emitted! { __arena.push_const(f32::from_bits(#bits)) }
        }
        (ExprData::Const(Lit::Int(value)), _) => {
            emitted! { __arena.push_lit(::pixelflow_core::__macro::ir::Lit::Int(#value)) }
        }
        (ExprData::Const(Lit::Mask(value)), _) => {
            emitted! { __arena.push_lit(::pixelflow_core::__macro::ir::Lit::Mask(#value)) }
        }
        (ExprData::Param(k), _) => panic!(
            "kernel! produced ExprData::Param({k}) in an expanded entry; the language has no parameter holes"
        ),
        // No body can spell a buffer: the language has none
        // (docs/DENOTATION.md §11), so one here is a front-end bug. Fail
        // loud rather than emit a node that references a buffer table the
        // emitted code never declares.
        (ExprData::Buffer(b), _) => {
            panic!(
                "kernel! produced ExprData::Buffer({}) — the language has no buffers \
                 (docs/DENOTATION.md §11)",
                b.0
            )
        }
        // An argument: the slot declared above for it.
        (ExprData::Uniform(u), _) if (u.0 as usize) < context.scheduled => {
            let value = &context.arguments[u.0 as usize];
            emitted! { __arena.push_const(#value) }
        }
        (ExprData::Uniform(u), _) => {
            let slot = uniform_var(u.0);
            emitted! { __arena.push_uniform(#slot) }
        }
        // And a reference is minted by `Kernel::by_ref` at composition
        // time — a runtime value, and the key it carries names a store
        // in the *build host's* process, which the compiled program is
        // not. Emitting one would name nothing.
        (ExprData::Ref(k) | ExprData::Apply(k), _) => {
            panic!(
                "kernel! produced a reference to {k:?} — a reference names a kernel \
                 interned in this process, which the emitted program does not share"
            )
        }
        (ExprData::Op(op), &[child]) => {
            let op_code = opkind_to_tokens(*op);
            let child = var_of(child);
            emitted! { __arena.push_unary(#op_code, #child) }
        }
        (ExprData::Op(op), &[a, b]) => {
            let op_code = opkind_to_tokens(*op);
            let (a, b) = (var_of(a), var_of(b));
            emitted! { __arena.push_binary(#op_code, #a, #b) }
        }
        (ExprData::Op(op), &[a, b, c]) => {
            let op_code = opkind_to_tokens(*op);
            let (a, b, c) = (var_of(a), var_of(b), var_of(c));
            emitted! { __arena.push_ternary(#op_code, #a, #b, #c) }
        }
        (ExprData::Op(op), kids @ ([] | [_, _, _, _, ..])) => {
            let op_code = opkind_to_tokens(*op);
            let children: Vec<Ident> = kids.iter().map(|k| var_of(*k)).collect();
            emitted! { __arena.push_nary(#op_code, &[#(#children),*]) }
        }
        // A fold's metadata is a `Fold`, whose fields are private
        // precisely so no caller can assemble one that means nothing —
        // so it travels the way the two cache keys carry it, as bits
        // with a total inverse on the far side.
        (ExprData::Fold(header), &[init, step, ref values @ ..]) => {
            let init = var_of(init);
            let step = var_of(step);
            let decoded = fold_from_bits(header.fold());
            let bound = |bound| match bound {
                Bound::Lit(count) => emitted!(::pixelflow_core::__macro::ir::Bound::Lit(#count)),
                Bound::Value(term) => {
                    let term = var_of(term);
                    emitted!(::pixelflow_core::__macro::ir::Bound::Value(#term))
                }
            };
            let (lo, hi) = header.attach(values.iter().copied());
            let (lo, hi) = (bound(lo), bound(hi));
            emitted! { __arena.push_fold(#decoded, [#lo, #hi], [#init, #step]) }
        }
        (ExprData::Fold(_), kids) => panic!(
            "emit: {:?} has {} children, which no node of its kind has",
            *n,
            kids.len()
        ),
    }
}

/// The path naming `kind` in generated code.
///
/// [`OpKind::variant_name`] is generated by `op_table!`, so the identifier
/// cannot drift from the enum and a newly added op needs no edit here.
pub(super) fn opkind_to_tokens(kind: OpKind) -> TokenStream {
    let variant = format_ident!("{}", kind.variant_name());
    quote! { ::pixelflow_core::__macro::ir::OpKind::#variant }
}
