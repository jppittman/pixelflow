//! The second [`Site`]: lowering's steps as the statements that take them,
//! run when an entry that takes a kernel has its host function called.

use super::arena::{bind_parameters, declare_uniform, emitted, local, opkind_to_tokens};
use super::host::{argument, kernel_from, parameter_list};
use crate::frontend::ast::Callable;
use crate::frontend::lower::{FoldBound, Site, lower_entry};
use crate::frontend::sema::{AnalyzedKernel, Scalar};
use crate::ir::Monoid;
use crate::ir::arena::Axis;
use proc_macro2::TokenStream;
use syn::Ident;

/// The site an entry that takes a kernel is lowered at: the Rust statements
/// that build its arena when its host function is called (plan Phase D-a).
///
/// Each of lowering's steps becomes the statement that takes it, naming a
/// term by the variable that holds its node: the same IR call
/// [`Expansion`](crate::frontend::lower::Expansion) makes at expansion — a push, a
/// [`library`](crate::ir::library) definition, [`ExprArena::open_fold`]
/// and [`ExprArena::close_fold`] — in the same order, so a program built at
/// load time is the one lowering would have built at expansion. The steps
/// only `Staged` has are an argument's: [`ExprArena::admit`] when the host
/// function is called, after the entry's own uniforms, and
/// [`ExprArena::apply`] at each `k(x, y)`.
///
/// What is left is finished by [`Kernel::from_parts`]: a node a
/// substitution replaced or nothing read is dropped, as emission drops one
/// from an arena built at expansion, so the kernel holds the program alone.
///
/// A fold staged here closes when the host function runs, and panics then
/// if its body — an argument's folds among them — binds every binder, as
/// `Kernel::over` panics.
///
/// [`ExprArena::open_fold`]: crate::ir::arena::ExprArena::open_fold
/// [`ExprArena::close_fold`]: crate::ir::arena::ExprArena::close_fold
/// [`ExprArena::admit`]: crate::ir::arena::ExprArena::admit
/// [`ExprArena::apply`]: crate::ir::arena::ExprArena::apply
/// [`Kernel::from_parts`]: crate::ir::Kernel::from_parts
#[derive(Default)]
pub(super) struct Staged {
    statements: Vec<TokenStream>,
    /// Fresh host locals carrying a library value instead of an arena id.
    fields: std::collections::HashMap<Ident, Ident>,
    inputs: Vec<Ident>,
    /// The entry's uniforms, in declaration order.
    scalars: Vec<Scalar>,
    /// How many variables have been named: every one is fresh.
    named: u64,
    /// The folds open, innermost last: the variable holding each, and the
    /// closure that makes its `Fold` once its binder is chosen.
    open: Vec<(Ident, TokenStream)>,
}

impl Staged {
    /// Build the arena once when the caller supplies the kernel arguments.
    pub(super) fn lower(
        name: &Ident,
        entry: Callable<'_>,
        analyzed: &AnalyzedKernel,
    ) -> syn::Result<TokenStream> {
        let mut site = Staged::default();
        let root = lower_entry(entry, analyzed, &mut site)?;
        let result = kernel_from(
            root,
            super::host::number_result(entry, analyzed, &site.scalars).as_ref(),
        );
        let statements = site.statements;
        let parameters = bind_parameters(parameter_list(name, &site.scalars).as_ref());
        Ok(emitted! {
            let mut __arena = ::pixelflow_core::__macro::ir::arena::ExprArena::new();
            #parameters
            #(#statements)*
            #result
        })
    }

    /// Rust owns the representation of a library field. Scalar operations
    /// still lower through the ordinary arena, including the mask of a choice.
    pub(super) fn field(
        entry: &crate::frontend::ast::FnItem,
        result: &Ident,
        analyzed: &AnalyzedKernel,
    ) -> syn::Result<TokenStream> {
        let mut site = Staged::default();
        let mut params = Vec::new();
        let mut bindings = std::collections::HashMap::new();
        for param in &entry.params {
            let name = &param.name;
            let value = if crate::frontend::ast::is_f32(&param.ty) {
                params.push(emitted!(#name: impl ::core::convert::Into<::pixelflow_core::Kernel>));
                let input = site
                    .step(emitted!(::core::convert::Into::<::pixelflow_core::Kernel>::into(#name)));
                site.inputs.push(input.clone());
                site.step(emitted!(__arena.splice_term(#input.term())))
            } else {
                let ty =
                    crate::frontend::ast::bare_name(&param.ty).expect("checked field parameter");
                params.push(emitted!(#name: impl ::core::convert::Into<#ty>));
                site.field_step(ty, emitted!(::core::convert::Into::<#ty>::into(#name)))
            };
            bindings.insert(name, value);
        }
        let root = crate::frontend::lower::lower_with(
            entry.callable(),
            analyzed,
            &mut site,
            |_, name, _| bindings[name].clone(),
        )?
        .term();
        let statements = site.statements;
        let attrs = &entry.attrs;
        let vis = &entry.vis;
        let name = &entry.name;
        Ok(emitted! {
            #(#attrs)*
            #[must_use]
            #vis fn #name(#(#params),*) -> #result {
                let mut __arena=::pixelflow_core::__macro::ir::arena::ExprArena::new();
                #(#statements)*
                #root
            }
        })
    }

    /// Reify a coordinate or mask for a library operation, retaining
    /// captured tables from the scalar arguments in this scope.
    fn scalar_field(&self, root: &Ident) -> TokenStream {
        let inputs = &self.inputs;
        emitted!({
            let mut __field = ::pixelflow_core::Kernel::from_parts(
                ::core::clone::Clone::clone(&__arena), #root);
            #(for (__id, __data) in #inputs.buffer_data() {
                __field = __field.with_buffer_data(__id, ::core::clone::Clone::clone(__data));
            })*
            __field
        })
    }

    fn field_step(&mut self, ty: &Ident, code: TokenStream) -> Ident {
        let value = self.step(code);
        self.fields.insert(value.clone(), ty.clone());
        value
    }

    /// A word entry binds its scalar names to grafted expressions.
    pub(super) fn word(
        entry: &crate::frontend::ast::FnItem,
        analyzed: &AnalyzedKernel,
    ) -> syn::Result<TokenStream> {
        let mut site = Staged::default();
        let root = crate::frontend::lower::lower_with(
            entry.callable(),
            analyzed,
            &mut site,
            |_, name, _| name.clone(),
        )?
        .term();
        let statements = site.statements;
        let names: Vec<_> = entry.params.iter().map(|p| &p.name).collect();
        let n = names.len();
        let attrs = &entry.attrs;
        let vis = &entry.vis;
        let name = &entry.name;
        Ok(emitted! {
            #(#attrs)*
            #[derive(Clone, Copy)]
            #[allow(non_camel_case_types, reason = "a function item is named as a function")]
            #vis struct #name;
            impl #name {
                /// Apply the word kernel to scalar fields in the caller's scope.
                #[must_use]
                #vis fn at(self, #(#names: impl ::core::convert::Into<::pixelflow_core::Kernel>),*) -> ::pixelflow_core::Kernel<::pixelflow_core::Word> {
                    ::pixelflow_core::Kernel::<::pixelflow_core::Word>::build_word(
                        [#(&::core::convert::Into::<::pixelflow_core::Kernel>::into(#names)),*],
                        |mut __arena, [#(#names),*]| {
                            #(#statements)*
                            (__arena, #root)
                        })
                }

                /// The same entry as a composable N-ary function.
                #vis fn kernel(self) -> ::pixelflow_core::KernelFn<#n, impl Fn([::pixelflow_core::Kernel; #n]) -> ::pixelflow_core::Kernel<::pixelflow_core::Word>> {
                    ::pixelflow_core::KernelFn::new(move |[#(#names),*]| self.at(#(#names),*))
                }
            }
        })
    }

    /// A fresh variable, `prefix` then a number.
    fn fresh(&mut self, prefix: &str) -> Ident {
        let name = local(prefix, self.named);
        self.named += 1;
        name
    }

    /// The statement binding `step`'s node to a fresh variable, which names
    /// it.
    fn step(&mut self, step: TokenStream) -> Ident {
        let term = self.fresh("__t");
        self.statements.push(emitted! { let #term = #step; });
        term
    }

    /// The closure an open fold closes into: its monoid, carried as a
    /// fold's bits (as `arena::node` carries a `Fold`), its binder the one
    /// `close_fold` chooses, and its known or value bounds.
    fn fold_at(monoid: Monoid, bounds: [FoldBound<Ident>; 2]) -> TokenStream {
        let monoid_tokens = match monoid {
            Monoid::SUM => emitted!(::pixelflow_core::__macro::ir::Monoid::SUM),
            Monoid::PRODUCT => emitted!(::pixelflow_core::__macro::ir::Monoid::PRODUCT),
            Monoid::MAX => emitted!(::pixelflow_core::__macro::ir::Monoid::MAX),
            Monoid::MIN => emitted!(::pixelflow_core::__macro::ir::Monoid::MIN),
            Monoid::ANY => emitted!(::pixelflow_core::__macro::ir::Monoid::ANY),
            Monoid::ALL => emitted!(::pixelflow_core::__macro::ir::Monoid::ALL),
            other => panic!("staged fold_at: unsupported monoid {other:?}"),
        };
        let bound = |bound| match bound {
            FoldBound::Known(count) => emitted!(::pixelflow_core::__macro::ir::Bound::Lit(#count)),
            FoldBound::Value(term) => emitted!(::pixelflow_core::__macro::ir::Bound::Value(#term)),
        };
        let [lo, hi] = bounds;
        let (lo, hi) = (bound(lo), bound(hi));
        emitted! {{
            ::pixelflow_core::__macro::ir::arena::FoldTerms {
                monoid: #monoid_tokens,
                lo: #lo,
                hi: #hi,
            }
        }}
    }
}

impl Site for Staged {
    type Term = Ident;
    type Argument = Ident;

    fn field_literal(
        &mut self,
        ty: &Ident,
        lit: &crate::frontend::ast::LiteralExpr,
    ) -> syn::Result<Ident> {
        let code = match lit.value {
            crate::frontend::ast::Literal::Int(n) => {
                let value = u32::try_from(n)
                    .map_err(|_| syn::Error::new(lit.span, "field integer literal exceeds u32"))?;
                emitted!(<#ty as ::core::convert::From<u32>>::from(#value))
            }
            crate::frontend::ast::Literal::F32(v) => {
                emitted!(<#ty as ::core::convert::From<f32>>::from(#v))
            }
        };
        Ok(self.field_step(ty, code))
    }

    fn constant(&mut self, value: f32) -> Ident {
        // By bit pattern, for `node`'s reason.
        let bits = value.to_bits();
        self.step(emitted!(__arena.push_const(f32::from_bits(#bits))))
    }

    fn coordinate(&mut self, axis: Axis) -> Ident {
        let var = axis.var();
        self.step(emitted!(__arena.push_var(#var)))
    }

    fn unary(&mut self, op: crate::ir::OpKind, a: Ident) -> Ident {
        let op = opkind_to_tokens(op);
        self.step(emitted!(__arena.push_unary(#op, #a)))
    }

    fn binary(&mut self, op: crate::ir::OpKind, [a, b]: [Ident; 2]) -> Ident {
        let op = opkind_to_tokens(op);
        self.step(emitted!(__arena.push_binary(#op, #a, #b)))
    }

    fn ternary(&mut self, op: crate::ir::OpKind, [a, b, c]: [Ident; 3]) -> Ident {
        if let Some(ty) = self.fields.get(&b).cloned() {
            assert_eq!(op, crate::ir::OpKind::If, "field values require a choice");
            let mask = self.scalar_field(&a);
            let code = emitted!(#ty::select(&#b, &#mask, &#c));
            return self.field_step(&ty, code);
        }
        let op = opkind_to_tokens(op);
        self.step(emitted!(__arena.push_ternary(#op, #a, #b, #c)))
    }

    fn fract(&mut self, x: Ident) -> Ident {
        self.step(emitted!(::pixelflow_core::__macro::ir::library::fract(&mut __arena, #x)))
    }

    fn hypot(&mut self, [a, b]: [Ident; 2]) -> Ident {
        self.step(emitted!(::pixelflow_core::__macro::ir::library::hypot(&mut __arena, [#a, #b])))
    }

    fn clamp(&mut self, x: Ident, [lo, hi]: [Ident; 2]) -> Ident {
        self.step(emitted!(
            ::pixelflow_core::__macro::ir::library::clamp(&mut __arena, #x, [#lo, #hi])
        ))
    }

    fn derivative(&mut self, e: Ident, axis: Axis) -> Ident {
        let axis = match axis {
            Axis::X => emitted!(::pixelflow_core::__macro::ir::arena::Axis::X),
            Axis::Y => emitted!(::pixelflow_core::__macro::ir::arena::Axis::Y),
        };
        self.step(emitted!(
            ::pixelflow_core::__macro::ir::library::derivative(&mut __arena, #e, #axis)
        ))
    }

    /// Declared with the call's value as its default, as
    /// [`arena_to_tokens`](super::arena::arena_to_tokens) declares an expanded
    /// entry's, so baking the kernel draws the call.
    fn uniform(&mut self, scalar: Scalar) -> Ident {
        let slot = self.fresh("__u");
        self.statements.push(declare_uniform(
            &slot,
            self.scalars.len(),
            &argument(&scalar, &TokenStream::new()),
        ));
        self.scalars.push(scalar);
        self.step(emitted!(__arena.push_uniform(#slot)))
    }

    fn kernel_parameter(&mut self, name: &Ident) -> syn::Result<Ident> {
        let argument = self.fresh("__k");
        let input =
            self.step(emitted!(::core::convert::Into::<::pixelflow_core::Kernel>::into(#name)));
        self.statements
            .push(emitted! { let #argument = __arena.admit(&#input); });
        Ok(argument)
    }

    fn open_fold(&mut self, depth: usize, monoid: Monoid, bounds: [FoldBound<Ident>; 2]) -> Ident {
        let fold = self.fresh("__f");
        let depth = proc_macro2::Literal::usize_unsuffixed(depth);
        self.statements.push(emitted! {
            let #fold = __arena
                .open_fold(#depth)
                .expect("kernel! refused a fold nested past the binders at expansion");
        });
        self.open
            .push((fold.clone(), Self::fold_at(monoid, bounds)));
        self.step(emitted!(#fold.index()))
    }

    fn close_fold(&mut self, body: Ident) -> Ident {
        let (fold, fold_at) = self
            .open
            .pop()
            .expect("lowering closes only the folds it opened");
        self.step(emitted! {
            __arena.close_fold(#fold, #body, #fold_at).expect(
                "kernel!: a fold around a kernel's application has no binder left: its body, \
                 the argument's folds among them, binds every one of the IR's indices \
                 (`Binder::COUNT`)"
            )
        })
    }

    fn apply(&mut self, kernel: Ident, [x, y]: [Ident; 2]) -> Ident {
        self.step(emitted!(__arena.apply(&#kernel, [#x, #y])))
    }

    fn warp(&mut self, field: Ident, [x, y]: [Ident; 2]) -> Ident {
        if let Some(ty) = self.fields.get(&field).cloned() {
            let x = self.scalar_field(&x);
            let y = self.scalar_field(&y);
            return self.field_step(&ty, emitted!(#ty::at(&#field, &#x, &#y)));
        }
        self.step(emitted!(__arena.warp(#field, [#x, #y])))
    }
}
