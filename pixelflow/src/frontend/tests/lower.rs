//! Lowering's contract (`lower/mod.rs`): `Expansion::lower` over what `parse`
//! then `analyze` give, asserting the `Lowered` term or the refusal text.

use crate::frontend::ast::Role;
use crate::frontend::lower::{Expansion, Lowered};
use crate::frontend::parser::parse;
use crate::ir::ExprData;
use crate::ir::arena::KERNEL_BINDER_CAPACITY;
use quote::quote;

/// `sema` counts the folds one body nests; a helper's fold inlined into
/// them nests deeper than any body shows, and lowering refuses that one,
/// where collapse would run out of binders.
#[test]
fn a_helper_fold_nests_inside_the_callers_and_is_refused_past_collapse_capacity() {
    use proc_macro2::TokenStream;
    let fold = |body: TokenStream| quote! { (0..1).map(|i| #body).sum::<f32>() };
    let nest =
        |depth: usize, innermost: TokenStream| (0..depth).fold(innermost, |body, _| fold(body));
    let program = |depth: usize| {
        let nested = nest(depth, quote! { deepest() });
        quote! {
            fn deepest() -> f32 { (0..1).map(|i| 1.0).sum::<f32>() }
            pub fn f() -> f32 { #nested }
        }
    };
    let through_sema = |input| {
        let analyzed =
            crate::frontend::sema::analyze(parse(input).expect("parses")).expect("analyzes");
        let entry = analyzed.def.fns().iter().find(|f| f.role() == Role::Entry);
        Expansion::lower(entry.expect("one entry").callable(), &analyzed)
    };
    let Ok(Lowered { arena, root, .. }) = through_sema(program(KERNEL_BINDER_CAPACITY - 1)) else {
        panic!("as deep as collapse has binders lowers");
    };
    let ExprData::Fold(header) = *arena.at(root.term()) else {
        panic!("expected a fold");
    };
    let outer = header.fold();
    assert_eq!(
        usize::from(outer.binder().slot()),
        2 * (KERNEL_BINDER_CAPACITY - 1)
    );
    let Err(err) = through_sema(program(KERNEL_BINDER_CAPACITY)) else {
        panic!("one binder deeper than collapse admits");
    };
    let err = err.to_string();
    assert!(err.contains("collapse reserves 3"), "got: {err}");
}

/// `with` lowers directly to term substitution at coordinate resolution (zero
/// new IR nodes): outer `let`s stay bound to the outer coordinates, inner `X`/`Y`
/// resolve to the `with` coordinates, and coordinates restore after the block.
#[test]
fn with_lowers_lexically_and_restores_outer_coordinates() {
    let lower_closure = |input| {
        let analyzed =
            crate::frontend::sema::analyze(parse(input).expect("parses")).expect("analyzes");
        let crate::frontend::ast::KernelDef::Closure(entry) = &analyzed.def else {
            panic!("expected closure");
        };
        Expansion::lower(entry.callable(), &analyzed).expect("lowers")
    };

    let with_form = lower_closure(quote! {
        || {
            let orig = X;
            let inner = with (X + 1.0, Y) { orig + X };
            inner + X
        }
    });
    let direct_form = lower_closure(quote! {
        || {
            let orig = X;
            let inner = orig + (X + 1.0);
            inner + X
        }
    });
    assert_eq!(
        with_form.arena.term(with_form.root.term()).canonical().key,
        direct_form
            .arena
            .term(direct_form.root.term())
            .canonical()
            .key,
        "`with` must lower to the exact same IR term as lexical substitution"
    );
}
