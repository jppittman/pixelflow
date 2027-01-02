//! The host items: the one function of the stage, and what each spelling
//! of a block becomes in the host crate — an expression, or a `fn`, a
//! record and an `Args` record per entry.

use super::arena::{arena_to_tokens, emitted};
use super::staged::Staged;
use crate::frontend::ast::{
    Callable, ClosureEntry, ConstItem, EnumItem, FnItem, KernelDef, Name, NumberItem, RecordItem,
    RefinementItem, Role,
};
use crate::frontend::lower::{Expansion, Value};
use crate::frontend::sema::{AnalyzedKernel, ConstValue, Scalar};
use crate::ir::arena::Admits;
use crate::ir::optimize::Optimize;
use proc_macro2::{Span, TokenStream};
use quote::quote;
use std::sync::atomic::{AtomicUsize, Ordering};
use syn::Ident;
use syn::ext::IdentExt;

/// Emit arena-backend code for an analyzed kernel.
///
/// For the closure form, a token stream evaluating to:
/// - zero params — a `pixelflow_core::Kernel` value, built at load
///   time from the arena this expansion computed.
/// - N params — a closure `move |p0: f32, ...| -> Kernel` whose kernel
///   declares one uniform per parameter, its default the call's argument.
///   The closure sugar has no `Args` record: a program compiled from it is
///   rebound by position, with `UniformBlock::set_declared`.
///
/// For the items form: one struct per record, one `const` per `pub const`,
/// and for each entry its host `fn`, taking its parameters by their declared
/// types (`impl Into<Kernel>` for a kernel parameter) and its `Args` record. An entry with kernel parameters is
/// [`Staged`]: lowered when its host function is called.
///
/// `optimizer` rewrites each lowered arena before it is emitted. It is a
/// parameter rather than a branch because "do not optimize" is a value:
/// `kernel_raw!` passes [`Identity`](crate::ir::optimize::Identity), and
/// that is the entire difference between the two macros.
///
/// # Errors
///
/// When lowering refuses what `sema` accepted: folds nested past
/// `KERNEL_BINDER_CAPACITY` after a helper is inlined.
pub(crate) fn emit_kernel(
    analyzed: &AnalyzedKernel,
    optimizer: &mut dyn Optimize,
) -> syn::Result<TokenStream> {
    match &analyzed.def {
        KernelDef::Closure(entry) => {
            // A closure has no `Args` record to supply the scalars to.
            let (arena_code, _) = entry_arena(entry.callable(), analyzed, optimizer, |scalars| {
                parameter_list(&Ident::new("kernel", Span::call_site()), scalars)
            })?;
            Ok(emit_closure(entry, &arena_code))
        }
        KernelDef::Items {
            refinements,
            numbers,
            enums,
            records,
            consts,
            fns,
        } => {
            let mut items = TokenStream::new();
            for item in refinements {
                items.extend(emit_refinement(item));
            }
            for number in numbers {
                let range = analyzed.ranges.get(&Name::of(&number.name)).copied();
                items.extend(emit_number(number, range));
            }
            for item in enums {
                items.extend(emit_enum(item));
            }
            for record in records {
                items.extend(emit_record(record, &analyzed.def));
                let id = analyzed.def.record_id(&record.name);
                if fns
                    .iter()
                    .any(|f| f.role() == Role::Entry && analyzed.def.record_named(&f.ret) == id)
                {
                    items.extend(emit_selectors(record)?);
                }
            }
            for c in consts.iter().filter(|c| is_pub(&c.vis)) {
                items.extend(emit_const(c, analyzed.consts[&Name::of(&c.name)]));
            }
            for entry in fns.iter().filter(|f| f.role() == Role::Entry) {
                if let Some(req) = &entry.requirement {
                    items.extend(contracted(entry, analyzed, req)?);
                    continue;
                }
                if let Some(field) = entry.field_result(&analyzed.def) {
                    items.extend(Staged::field(entry, field, analyzed)?);
                    continue;
                }
                if entry.returns_word() {
                    items.extend(Staged::word(entry, analyzed)?);
                    continue;
                }
                if entry.takes_a_kernel() {
                    let body = Staged::lower(&entry.name, entry.callable(), analyzed)?;
                    items.extend(emit_entry(entry, &body, analyzed));
                    continue;
                }
                let has_args = entry.has_args_record(&analyzed.def);
                let (body, scalars) =
                    entry_arena(entry.callable(), analyzed, optimizer, |scalars| {
                        let args = entry.args_record();
                        match has_args {
                            true => Some(emitted!(#args::__parameters())),
                            false => parameter_list(&entry.name, scalars),
                        }
                    })?;
                items.extend(emit_entry(entry, &body, analyzed));
                if has_args {
                    items.extend(emit_args(entry, &scalars));
                }
            }
            Ok(items)
        }
    }
}

/// A ranged f32 newtype is checked by semantic analysis. Its body
/// already denotes f32 operations and permits no additional error.
pub(super) fn number_result(
    entry: Callable<'_>,
    analyzed: &AnalyzedKernel,
    scalars: &[Scalar],
) -> Option<crate::ir::requirement::Precision> {
    use crate::ir::requirement::{Certificate, Domain, Encoding, Precision};
    let name = entry.name?;
    let f = analyzed.def.fns().iter().find(|f| f.name == *name)?;
    let ty = analyzed.def.number(analyzed.def.number_named(&f.ret)?);
    let range = *analyzed.ranges.get(&Name::of(&ty.name))?;
    let inputs = scalars
        .iter()
        .map(|s| {
            match s {
                Scalar::Count(_) => Domain::Count([0, crate::ir::Fold::EXACT_BOUND as u32]),
                Scalar::Param(_, a) | Scalar::Field(_, _, a) => match *a {
                    Admits::Finite => Domain::Real([f32::MIN, f32::MAX]),
                    Admits::Within(bounds) => Domain::Real(bounds),
                    Admits::Count(bounds) => Domain::Count(bounds),
                    Admits::Whole(last) => Domain::Count([0, last]),
                },
            }
            .into()
        })
        .collect();
    Some(Precision {
        inputs,
        scheduled: 0,
        output: Some(Domain::Real(range).into()),
        abs_error: (0, core::num::NonZeroU64::MIN),
        alternatives: vec![Certificate {
            encoding: Encoding::Binary32,
            error: (0, 1),
        }],
    })
}

/// Finish both emission sites with the same result handles.
pub(super) fn kernel_from(
    result: Value<Ident>,
    number: Option<&crate::ir::requirement::Precision>,
) -> TokenStream {
    match result {
        Value::Term(root) => {
            let Some(proof) = number else {
                return emitted!(::pixelflow_core::Kernel::from_parts(__arena,#root));
            };
            let checked = super::arena::precision(proof, [root.clone(), root].into_iter());
            emitted! {{
                let __result = #checked;
                ::pixelflow_core::Kernel::certified(::pixelflow_core::Kernel::from_parts(__arena,__result))
            }}
        }

        Value::Record(_, fields) => {
            let roots = fields.iter();
            emitted!(::pixelflow_core::RecordKernel::from_record(__arena, &[#(#roots),*]))
        }
    }
}

fn is_pub(vis: &syn::Visibility) -> bool {
    !matches!(vis, syn::Visibility::Inherited)
}

/// Lower an entry and emit the code that rebuilds the arena and the
/// scalars the lowering declared its uniforms for, which the host function
/// and its `Args` record supply by position.
///
/// Only entries whose IR is fully available at expansion reach this optimizer.
fn entry_arena(
    entry: Callable<'_>,
    analyzed: &AnalyzedKernel,
    optimizer: &mut dyn Optimize,
    parameters: impl FnOnce(&[Scalar]) -> Option<TokenStream>,
) -> syn::Result<(TokenStream, Vec<Scalar>)> {
    let lowered = Expansion::lower(entry, analyzed)?;
    let context = EntryContext {
        number: number_result(entry, analyzed, &lowered.scalars),
        scheduled: 0,
        arguments: lowered
            .scalars
            .iter()
            .map(|scalar| argument(scalar, &TokenStream::new()))
            .collect(),
        parameters: parameters(&lowered.scalars),
    };

    // The runtime will optimize just the demanded fields. Rebuild the
    // union of these roots once, preserving aliases and declaration order.
    let Value::Term(root) = lowered.root else {
        return Ok((
            arena_to_tokens(&lowered.arena, lowered.root, &context),
            lowered.scalars,
        ));
    };

    // Declining is ordinary and needs no arm: the lowered term stands, and a
    // kernel that reaches the runtime tier unoptimized is optimized there.
    let rewritten = match optimizer.optimize(&lowered.arena, root).into_changed() {
        // Extraction declares the uniforms it reaches in its own walk order
        // and drops the ones it does not; relinking puts back the entry's
        // declaration order, every scalar in it, which is the order a
        // positional binding supplies them in.
        Some((optimized, optimized_root)) if !lowered.arena.uniforms().is_empty() => {
            Some(optimized.relink(
                optimized_root,
                lowered.arena.buffers(),
                lowered.arena.uniforms(),
            ))
        }
        changed => changed,
    };
    let (arena, root) = rewritten
        .as_ref()
        .map_or((&lowered.arena, root), |(arena, root)| (arena, *root));
    let tokens = arena_to_tokens(arena, Value::Term(root), &context);
    Ok((tokens, lowered.scalars))
}

/// What a scalar argument is in the host function: `param`, or
/// `param.field` for a record parameter's field, each read through `of`
/// (`self.` in an `Args` record). A number type gives the `f32` it holds, and an
/// enum the place of its variant.
pub(super) fn argument(scalar: &Scalar, of: &TokenStream) -> TokenStream {
    match scalar {
        Scalar::Param(param, Admits::Whole(_)) => quote!(#of #param.__place()),
        Scalar::Field(param, field, Admits::Whole(_)) => quote!(#of #param.#field.__place()),
        Scalar::Param(param, _) => emitted!(::pixelflow_core::__macro::number(#of #param)),
        Scalar::Count(param) => quote!(#of #param as f32),
        Scalar::Field(param, field, _) => {
            emitted!(::pixelflow_core::__macro::number(#of #param.#field))
        }
    }
}

/// The parameters `scalars` are, of the kernel `of`, as one `static`: what
/// makes them this entry's and no other's. None when there are none.
pub(super) fn parameter_list(of: &Ident, scalars: &[Scalar]) -> Option<TokenStream> {
    if scalars.is_empty() {
        return None;
    }
    let of = of.unraw().to_string();
    let count = scalars.len();
    let names = scalars.iter().map(|scalar| match scalar {
        Scalar::Param(param, _) | Scalar::Count(param) => param.unraw().to_string(),
        Scalar::Field(param, field, _) => format!("{}.{}", param.unraw(), field.unraw()),
    });
    let admits = scalars.iter().map(|scalar| {
        let admits = match scalar {
            Scalar::Param(_, admits) | Scalar::Field(_, _, admits) => *admits,
            // A raw write of no count is the fold's NaN (docs/language/
            // 2026-10-20-a-bound-is-a-value.md §1.4).
            Scalar::Count(_) => Admits::Finite,
        };
        match admits {
            Admits::Finite => emitted!(::pixelflow_core::__macro::ir::arena::Admits::Finite),
            Admits::Within(ends) => {
                let ends = ends.map(f32::to_bits);
                emitted!(::pixelflow_core::__macro::ir::arena::Admits::Within(
                    [ #(f32::from_bits(#ends)),* ]
                ))
            }
            Admits::Count([lo, hi]) => {
                emitted!(::pixelflow_core::__macro::ir::arena::Admits::Count([#lo,#hi]))
            }
            Admits::Whole(greatest) => {
                emitted!(::pixelflow_core::__macro::ir::arena::Admits::Whole(#greatest))
            }
        }
    });
    let stages = scalars.iter().map(|scalar| match scalar {
        Scalar::Count(_) => {
            emitted!(::pixelflow_core::__macro::ir::arena::BindingStage::Schedule)
        }
        Scalar::Param(_, _) | Scalar::Field(_, _, _) => {
            emitted!(::pixelflow_core::__macro::ir::arena::BindingStage::Frame)
        }
    });
    Some(emitted! {{
        static PARAMETERS: [::pixelflow_core::__macro::ir::arena::Parameter; #count] = [
            #(::pixelflow_core::__macro::ir::arena::Parameter { of: #of, name: #names, admits: #admits, stage: #stages }),*
        ];
        &PARAMETERS
    }})
}

/// What an entry's arena is emitted against: the argument each declared
/// uniform defaults to, in declaration order.
pub(super) struct EntryContext {
    pub(super) number: Option<crate::ir::requirement::Precision>,
    pub(super) scheduled: usize,
    pub(super) arguments: Vec<TokenStream>,
    /// The `&'static` list of the parameters they are, one each.
    pub(super) parameters: Option<TokenStream>,
}

/// The closure form's expansion: a `Kernel`, or a closure over `f32`s.
fn emit_closure(entry: &ClosureEntry, body: &TokenStream) -> TokenStream {
    if entry.params.is_empty() {
        return quote! {{ #body }};
    }
    let params = entry.params.iter().map(|p| {
        let (name, ty) = (&p.name, &p.ty);
        quote!(#name: #ty)
    });
    quote! {
        move | #( #params ),* | -> ::pixelflow_core::Kernel { #body }
    }
}

/// Preserve the entry's visibility and docs on the host function. The
/// declared return type selects `Kernel` or `RecordKernel<R>`. Kernel
/// parameters accept owned and borrowed handles through `Into<Kernel>`.
fn emit_entry(entry: &FnItem, body: &TokenStream, analyzed: &AnalyzedKernel) -> TokenStream {
    let attrs = &entry.attrs;
    let vis = &entry.vis;
    let name = &entry.name;
    let params = entry.params.iter().map(|p| {
        let (name, ty) = (&p.name, &p.ty);
        match p.is_kernel() {
            true => quote!(#name: impl ::core::convert::Into<::pixelflow_core::Kernel>),
            false => quote!(#name: #ty),
        }
    });
    let result = match analyzed.def.record_named(&entry.ret) {
        Some(id) => {
            let name = &analyzed.def.record(id).name;
            quote!(::pixelflow_core::RecordKernel<#name>)
        }
        None if analyzed.def.number_named(&entry.ret).is_some_and(|id| {
            analyzed
                .ranges
                .contains_key(&Name::of(&analyzed.def.number(id).name))
        }) =>
        {
            let ty = &entry.ret;
            quote!(::pixelflow_core::Kernel<#ty>)
        }
        None => quote!(::pixelflow_core::Kernel),
    };
    let guards = analyzed
        .parameters(&entry.params)
        .into_iter()
        .filter_map(|parameter| {
            let crate::frontend::sema::Parameter::Count(count) = parameter else {
                return None;
            };
            let message = count_refusal(entry, count);
            Some(quote! {
                ::core::assert!(#count as u64 <= ::pixelflow_core::__macro::ir::Fold::EXACT_BOUND,
                    #message, #count);
            })
        });
    quote! {
        #(#attrs)*
        #[must_use]
        #vis fn #name ( #(#params),* ) -> #result {
            #(#guards)*
            #body
        }
    }
}

/// An entry's `Args` record (plan §1.4): its parameters as fields, by their
/// declared types; and
/// `write_into`, which writes them — a record's fields in field order —
/// into a block whose arguments are this entry's parameters, listed by
/// `__parameters`, and into no other (`UniformBlock::set_parameters`). An entry with no parameters has none, and neither has one that
/// takes a kernel ([`FnItem::has_args_record`]).
fn emit_args(entry: &FnItem, scalars: &[Scalar]) -> TokenStream {
    let vis = &entry.vis;
    let args = entry.args_record();
    let entry_name = entry.name.to_string();
    let record_doc = format!(
        "The arguments of `{entry_name}`: a program compiled from its kernel is rebound per \
         call from one of these, with [`{args}::write_into`]."
    );
    let fields = entry.params.iter().map(|p| {
        let (name, ty) = (&p.name, &p.ty);
        let doc = format!("The argument `{name}` of `{entry_name}`.");
        quote! {
            #[doc = #doc]
            #vis #name: #ty,
        }
    });
    let values = scalars
        .iter()
        .map(|scalar| argument(scalar, &quote!(self.)));
    let count = scalars.len();
    // `has_args_record` promises a parameter, but a record of no fields is one
    // that declares nothing.
    let parameters = parameter_list(&entry.name, scalars).unwrap_or_else(|| emitted!(&[]));
    let guards = scalars.iter().filter_map(|scalar| {
        let Scalar::Count(count) = scalar else {
            return None;
        };
        let message = count_refusal(entry, count);
        Some(quote! {
            ::core::assert!(self.#count as u64 <= ::pixelflow_core::__macro::ir::Fold::EXACT_BOUND,
                #message, self.#count);
        })
    });
    quote! {
        #[doc = #record_doc]
        #[derive(Clone, Copy, Debug, PartialEq)]
        #vis struct #args {
            #(#fields)*
        }

        impl #args {
            /// This call's values, written into `block` — one made by a
            /// program compiled from this entry's kernel
            /// (`Manifold::block`), kept and rewritten call after call:
            /// every uniform scalar in declaration order, a record's fields
            /// in field order.
            ///
            /// # Errors
            ///
            /// When `block`'s program declares any other arguments: it was
            /// compiled from some other kernel, or from this one composed
            /// beside one that has its own; or when a value is not one its
            /// parameter takes, NaN and the infinities among them. Nothing is
            /// written.
            #vis fn write_into(
                &self,
                block: &mut ::pixelflow_core::UniformBlock,
            ) -> ::core::result::Result<(), ::pixelflow_core::WrongArguments> {
                #(#guards)*
                block.set_parameters(Self::__parameters(), [ #(#values),* ])
            }

            #[doc(hidden)]
            fn __parameters() -> &'static [::pixelflow_core::__macro::ir::arena::Parameter; #count] {
                #parameters
            }
        }
    }
}

fn count_refusal(entry: &FnItem, count: &Ident) -> String {
    let bound = crate::ir::Fold::EXACT_BOUND;
    format!(
        "kernel!: `{}`'s count `{count}` is {{}}, past {bound} (2^24)",
        entry.name
    )
}

/// A record's host twin (§1.3): a `#[repr(C)]` struct of the same name,
/// fields and visibility, with its attributes and its fields' — the type an
/// entry's parameter and its `Args` record name.
fn emit_record(record: &RecordItem, def: &KernelDef) -> TokenStream {
    let attrs = &record.attrs;
    let vis = &record.vis;
    let name = &record.name;
    let fields = record.fields.iter().map(|field| {
        let (attrs, vis, name, ty) = (&field.attrs, &field.vis, &field.name, &field.ty);
        quote! {
            #(#attrs)*
            #vis #name: #ty,
        }
    });
    // Zero need not be in a number type's range, and no variant of an enum is
    // the usual one, so neither has a default.
    let default = record
        .fields
        .iter()
        .all(|field| {
            def.number_named(&field.ty).is_none()
                && def.refinement_named(&field.ty).is_none()
                && def.enum_named(&field.ty).is_none()
        })
        .then(|| quote!(#[derive(Default)]));
    quote! {
        #(#attrs)*
        #[repr(C)]
        #default
        #[derive(Clone, Copy, Debug, PartialEq)]
        #vis struct #name {
            #(#fields)*
        }
    }
}

/// An enum's host twin (§1.3): the same names, visibility and attributes.
///
/// `__place` is what its lane holds. It is private to the block's module, so
/// that the only way to a kernel is the enum itself.
fn emit_enum(item: &EnumItem) -> TokenStream {
    let attrs = &item.attrs;
    let vis = &item.vis;
    let name = &item.name;
    let variants = item.variants.iter().map(|variant| {
        let (attrs, name) = (&variant.attrs, &variant.name);
        quote!(#(#attrs)* #name)
    });
    let places = item.variants.iter().enumerate().map(|(place, variant)| {
        let (variant, bits) = (&variant.name, (place as f32).to_bits());
        quote!(Self::#variant => f32::from_bits(#bits))
    });
    quote! {
        #(#attrs)*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[allow(dead_code, reason = "a variant may be named only in a body, which rustc does not see")]
        #vis enum #name {
            #(#variants),*
        }

        #[allow(deprecated, reason = "a variant's own attribute is for those who use it")]
        impl #name {
            #[allow(dead_code, reason = "read only when an entry takes the enum")]
            const fn __place(self) -> f32 {
                match self { #(#places),* }
            }
        }
    }
}

/// A number type's host twin (§1.3): a struct that holds one `f32` its type
/// admits, and no other.
///
/// It is declared in a module of its own because privacy in Rust is by module:
/// beside it, `Pulse(9.0)` would make one no check has seen.
fn emit_number(number: &NumberItem, range: Option<[f32; 2]>) -> TokenStream {
    let attrs = &number.attrs;
    let vis = &number.vis;
    let name = &number.name;
    let label = name.unraw().to_string();
    // Numbered, not named: two blocks may each have a `Pulse`, and one may see
    // the other's module through a glob import.
    static MODULES: AtomicUsize = AtomicUsize::new(0);
    let module = MODULES.fetch_add(1, Ordering::Relaxed);
    let module = Ident::new(&format!("__kernel_number_{module}"), name.span());
    let [admits, which, bounds] = match range {
        Some([lo, hi]) => {
            let which = format!("in {lo}..={hi}");
            let refusal = format!("NaN is not a `{label}`, and nothing is nearest to it");
            let least = format!("The least `{label}`: {lo}.");
            let greatest = format!("The greatest `{label}`: {hi}.");
            let [lo, hi] = [lo, hi].map(f32::to_bits);
            [
                quote!(__value >= Self::MIN && __value <= Self::MAX),
                quote!(#which),
                quote! {
                    #[doc = #least]
                    pub const MIN: f32 = f32::from_bits(#lo);
                    #[doc = #greatest]
                    pub const MAX: f32 = f32::from_bits(#hi);

                    /// The nearest one to `value`.
                    ///
                    /// # Panics
                    ///
                    /// On NaN.
                    #[must_use]
                    #[track_caller]
                    pub const fn clamp(__value: f32) -> Self {
                        ::core::assert!(!__value.is_nan(), #refusal);
                        Self(__value.clamp(Self::MIN, Self::MAX))
                    }
                },
            ]
        }
        None => [
            quote!(__value.is_finite()),
            quote!("a finite number"),
            TokenStream::new(),
        ],
    };
    let refusal = match range {
        Some([lo, hi]) => format!("not a `{label}`, which is in {lo}..={hi}"),
        None => format!("not a `{label}`, which is a finite number"),
    };
    let summary = match range {
        Some([lo, hi]) => format!("A number in {lo}..={hi}."),
        None => "A finite number.".to_string(),
    };
    let refinement = range.map(|[lo, hi]| {
        let [lo, hi] = [lo, hi].map(f32::to_bits);
        quote! {
            impl ::pixelflow_core::Refinement for #name {
                const DOMAIN: ::pixelflow_core::__macro::ir::requirement::Interval =
                    ::pixelflow_core::__macro::ir::requirement::Interval::Real([#lo,#hi]);
            }
        }
    });
    quote! {
        mod #module {
            #refinement
            #[doc = #summary]
            #[repr(transparent)]
            #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
            pub struct #name(f32);

            #[allow(dead_code, reason = "a caller uses the constructors it needs")]
            impl #name {
                #bounds

                const fn admits(__value: f32) -> bool {
                    #admits
                }

                /// `value` as one. For a value found at run time, `try_from`
                /// gives an error instead.
                ///
                /// # Panics
                ///
                /// When it is not one: in a `const`, that is a compile error.
                #[must_use]
                #[track_caller]
                pub const fn of(__value: f32) -> Self {
                    ::core::assert!(Self::admits(__value), #refusal);
                    Self(__value)
                }

                /// The number it holds.
                #[must_use]
                pub const fn get(self) -> f32 {
                    self.0
                }
            }

            impl ::core::convert::TryFrom<f32> for #name {
                type Error = ::pixelflow_core::OutOfRange;

                fn try_from(__value: f32) -> ::core::result::Result<Self, Self::Error> {
                    if Self::admits(__value) {
                        return ::core::result::Result::Ok(Self(__value));
                    }
                    ::core::result::Result::Err(::pixelflow_core::OutOfRange {
                        value: __value,
                        number: #label,
                        which: #which,
                    })
                }
            }

            impl ::core::convert::From<#name> for f32 {
                fn from(__number: #name) -> f32 {
                    __number.0
                }
            }
        }
        // The docs are here, where the names they link to are in scope.
        #(#attrs)*
        #[allow(unused_imports, reason = "the type may be named only in a body")]
        #vis use #module::#name;
    }
}

/// A named refinement type's host twin: a `#[repr(transparent)]` newtype whose
/// backing storage is chosen automatically from its domain (`u8` for `0..=255`,
/// `i8` for `-128..=127`, `u16`/`i16`/`u32`/`i32` for wider counts, `f32` for
/// reals).
fn emit_refinement(item: &RefinementItem) -> TokenStream {
    use crate::ir::requirement::Domain;
    let attrs = &item.attrs;
    let vis = &item.vis;
    let name = &item.name;
    let label = name.unraw().to_string();
    static MODULES: AtomicUsize = AtomicUsize::new(0);
    let module = MODULES.fetch_add(1, Ordering::Relaxed);
    let module = Ident::new(&format!("__kernel_refinement_{module}"), name.span());
    match item.domain {
        Domain::Count([lo, hi]) => {
            let (repr, min_tok, max_tok) = if hi <= u32::from(u8::MAX) {
                let (lo, hi) = (lo as u8, hi as u8);
                (quote!(u8), quote!(#lo), quote!(#hi))
            } else if hi <= u32::from(u16::MAX) {
                let (lo, hi) = (lo as u16, hi as u16);
                (quote!(u16), quote!(#lo), quote!(#hi))
            } else {
                (quote!(u32), quote!(#lo), quote!(#hi))
            };
            let which = format!("in {lo}..={hi}");
            let refusal = format!("not a `{label}`, which is in {lo}..={hi}");
            let summary = format!("A refined count in {lo}..={hi}.");
            quote! {
                mod #module {
                    #[doc = #summary]
                    #[repr(transparent)]
                    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
                    pub struct #name(#repr);

                    #[allow(dead_code, reason = "a caller uses the constructors it needs")]
                    impl #name {
                        pub const MIN: #repr = #min_tok;
                        pub const MAX: #repr = #max_tok;

                        const fn admits(__value: #repr) -> bool {
                            __value >= Self::MIN && __value <= Self::MAX
                        }

                        #[must_use]
                        #[track_caller]
                        pub const fn of(__value: #repr) -> Self {
                            ::core::assert!(Self::admits(__value), #refusal);
                            Self(__value)
                        }

                        #[must_use]
                        pub const fn clamp(__value: #repr) -> Self {
                            if __value < Self::MIN {
                                Self(Self::MIN)
                            } else if __value > Self::MAX {
                                Self(Self::MAX)
                            } else {
                                Self(__value)
                            }
                        }

                        #[must_use]
                        pub const fn get(self) -> #repr {
                            self.0
                        }
                    }

                    impl ::core::convert::TryFrom<#repr> for #name {
                        type Error = ::pixelflow_core::OutOfRange;

                        fn try_from(__value: #repr) -> ::core::result::Result<Self, Self::Error> {
                            if Self::admits(__value) {
                                return ::core::result::Result::Ok(Self(__value));
                            }
                            ::core::result::Result::Err(::pixelflow_core::OutOfRange {
                                value: __value as f32,
                                number: #label,
                                which: #which,
                            })
                        }
                    }

                    impl ::pixelflow_core::Refinement for #name {
                        const DOMAIN: ::pixelflow_core::__macro::ir::requirement::Interval =
                            ::pixelflow_core::__macro::ir::requirement::Interval::Count([#lo, #hi]);
                    }

                    impl ::core::convert::From<#name> for f32 {
                        fn from(__value: #name) -> f32 {
                            __value.0 as f32
                        }
                    }
                }
                #(#attrs)*
                #[allow(unused_imports, reason = "the type may be named only in a signature")]
                #vis use #module::#name;
            }
        }
        Domain::Real([lo, hi]) => {
            let which = format!("in {lo}..={hi}");
            let refusal = format!("not a `{label}`, which is in {lo}..={hi}");
            let nan_refusal = format!("NaN is not a `{label}`, and nothing is nearest to it");
            let summary = format!("A refined real in {lo}..={hi}.");
            let [lo_bits, hi_bits] = [lo, hi].map(f32::to_bits);
            quote! {
                mod #module {
                    #[doc = #summary]
                    #[repr(transparent)]
                    #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
                    pub struct #name(f32);

                    #[allow(dead_code, reason = "a caller uses the constructors it needs")]
                    impl #name {
                        pub const MIN: f32 = f32::from_bits(#lo_bits);
                        pub const MAX: f32 = f32::from_bits(#hi_bits);

                        const fn admits(__value: f32) -> bool {
                            __value >= Self::MIN && __value <= Self::MAX
                        }

                        #[must_use]
                        #[track_caller]
                        pub const fn of(__value: f32) -> Self {
                            ::core::assert!(Self::admits(__value), #refusal);
                            Self(__value)
                        }

                        #[must_use]
                        #[track_caller]
                        pub const fn clamp(__value: f32) -> Self {
                            ::core::assert!(!__value.is_nan(), #nan_refusal);
                            Self(__value.clamp(Self::MIN, Self::MAX))
                        }

                        #[must_use]
                        pub const fn get(self) -> f32 {
                            self.0
                        }
                    }

                    impl ::core::convert::TryFrom<f32> for #name {
                        type Error = ::pixelflow_core::OutOfRange;

                        fn try_from(__value: f32) -> ::core::result::Result<Self, Self::Error> {
                            if Self::admits(__value) {
                                return ::core::result::Result::Ok(Self(__value));
                            }
                            ::core::result::Result::Err(::pixelflow_core::OutOfRange {
                                value: __value,
                                number: #label,
                                which: #which,
                            })
                        }
                    }

                    impl ::pixelflow_core::Refinement for #name {
                        const DOMAIN: ::pixelflow_core::__macro::ir::requirement::Interval =
                            ::pixelflow_core::__macro::ir::requirement::Interval::Real([#lo_bits, #hi_bits]);
                    }

                    impl ::core::convert::From<#name> for f32 {
                        fn from(__value: #name) -> f32 {
                            __value.0
                        }
                    }
                }
                #(#attrs)*
                #[allow(unused_imports, reason = "the type may be named only in a signature")]
                #vis use #module::#name;
            }
        }
    }
}

/// Emit selectors only for records that cross an entry's result boundary.
fn emit_selectors(record: &RecordItem) -> syn::Result<TokenStream> {
    let name = &record.name;
    let mut selectors = TokenStream::new();
    let mut names = std::collections::HashSet::new();
    let mut fields = Vec::new();
    for (index, field) in record.fields.iter().enumerate() {
        let vis = &field.vis;
        let label = field.name.unraw().to_string();
        let upper = label.to_uppercase();
        if !names.insert(upper.clone()) {
            return Err(syn::Error::new(
                field.name.span(),
                format!("duplicate result selector `{upper}`"),
            ));
        }
        let selector = syn::parse_str::<Ident>(&upper)
            .map_err(|_| syn::Error::new(field.name.span(), "invalid result selector"))?;
        let doc = format!("Select the `{label}` plane of `{name}`.");
        selectors.extend(quote! {
            #[doc = #doc]
            #vis const #selector: ::pixelflow_core::RecordField<Self> =
                ::pixelflow_core::RecordField::new(#index);
        });
        fields.push(label);
    }
    Ok(quote! {
        impl ::pixelflow_core::Record for #name {
            const FIELDS: &'static [&'static str] = &[#(#fields),*];
        }
        impl #name { #selectors }
    })
}

/// A `pub const`'s host twin, holding the value `sema` evaluated. An `f32`
/// by bit pattern, for the reason [`arena_to_tokens`] gives: it is exact,
/// and a const may be non-finite (`1.0 / 0.0`), which a decimal literal
/// cannot spell. A `usize` as the integer it is.
fn emit_const(item: &ConstItem, value: ConstValue) -> TokenStream {
    let attrs = &item.attrs;
    let vis = &item.vis;
    let name = &item.name;
    match value {
        ConstValue::F32(value) => {
            let bits = value.to_bits();
            quote! {
                #(#attrs)*
                #vis const #name: f32 = f32::from_bits(#bits);
            }
        }
        ConstValue::Usize(count) => {
            let count = proc_macro2::Literal::u64_unsuffixed(count);
            quote! {
                #(#attrs)*
                #vis const #name: usize = #count;
            }
        }
    }
}

/// Certify before ordinary float rewrites. Defer the choice to extraction. The template's first slots become
/// constants at outer application, so rebinding a frame cannot change them.
fn contracted(
    entry: &FnItem,
    analyzed: &AnalyzedKernel,
    req: &crate::ir::requirement::Requirement,
) -> syn::Result<TokenStream> {
    use crate::ir::requirement::Domain;
    let lowered = Expansion::lower(entry.callable(), analyzed)?;
    let Value::Term(root) = lowered.root else {
        return Err(syn::Error::new(entry.name.span(), "expected a Real result"));
    };
    let (options, choice) = crate::search::representation::defer(&lowered.arena, root, req)
        .map_err(|why| {
            syn::Error::new(
                entry.name.span(),
                format!("cannot certify the requested abs_error: {why}"),
            )
        })?;
    let mut outer_checks = Vec::new();
    let mut checks = Vec::new();
    let mut args = Vec::new();
    let mut frame = Vec::new();
    for (i, (param, domain)) in entry.params.iter().zip(&req.inputs).enumerate() {
        let x = &param.name;
        let is_named_refinement = analyzed.def.refinement_named(&param.ty).is_some();
        let target_checks = if i < req.scheduled {
            &mut outer_checks
        } else {
            &mut checks
        };
        let (value, admits) = match *domain {
            Domain::Real([lo, hi]) => {
                if is_named_refinement {
                    (quote!(f32::from(#x)), Admits::Within([lo, hi]))
                } else {
                    target_checks.push(quote!(
                        ::core::assert!(
                            (#lo..=#hi).contains(&#x),
                            concat!("outside input domain: ", stringify!(#x))
                        );
                    ));
                    (quote!(#x), Admits::Within([lo, hi]))
                }
            }
            Domain::Count([lo, hi]) => {
                if is_named_refinement {
                    (quote!(f32::from(#x)), Admits::Count([lo, hi]))
                } else {
                    target_checks.push(quote!(
                        ::core::assert!(
                            (#lo as usize..=#hi as usize).contains(&#x),
                            concat!("outside input domain: ", stringify!(#x))
                        );
                    ));
                    (quote!(#x as f32), Admits::Count([lo, hi]))
                }
            }
        };
        args.push(value);
        if i >= req.scheduled {
            frame.push(Scalar::Param(x.clone(), admits));
        }
    }
    let context = EntryContext {
        number: None,
        scheduled: req.scheduled,
        arguments: args,
        parameters: parameter_list(&entry.name, &frame),
    };
    let body = arena_to_tokens(&options, Value::Term(choice), &context);
    let attrs = &entry.attrs;
    let vis = &entry.vis;
    let name = &entry.name;
    let params: Vec<_> = entry
        .params
        .iter()
        .map(|p| {
            let x = &p.name;
            let t = &p.ty;
            quote!(#x:#t)
        })
        .collect();
    let (outer, inner) = params.split_at(req.scheduled);
    let types = entry.params[req.scheduled..].iter().map(|p| &p.ty);
    let (result, body) = if req.output.is_some() {
        let ty = &entry.ret;
        (
            quote!(::pixelflow_core::Kernel<#ty>),
            quote!(::pixelflow_core::Kernel::<#ty>::certified({ #body })),
        )
    } else {
        (quote!(::pixelflow_core::Kernel), body)
    };
    let (ret, params, body) = if outer.is_empty() {
        (result, inner, quote!(#(#checks)* #body))
    } else {
        (
            quote!(impl ::core::ops::Fn(#(#types),*)->#result),
            outer,
            quote!(#(#outer_checks)* move |#(#inner),*|{#(#checks)* #body}),
        )
    };
    Ok(quote!(#(#attrs)* #[must_use] #vis fn #name(#(#params),*)->#ret { #body }))
}
