//! The whole pipeline's contract, `front_end` (`lib.rs`): what every stage
//! together accepts and refuses, under both macros' optimizers — and
//! emission's (`emit/mod.rs`), whose one output is the tokens `front_end`
//! returns.

use crate::frontend::{Identity, Optimize, front_end};
use crate::ir::arena::{ExprArena, ExprId};
use quote::quote;

/// Every method name the front end advertises must survive both macros.
///
/// `Method::resolve` settles a method's name and arity once, in the parser,
/// and every later stage matches the resulting value exhaustively. What
/// still has to be shown is that every `Method` the parser resolves survives
/// `sema` typing, lowering and emission, which no test of a single stage can
/// see: the stage under test is the one that is right. Nor can sampling: a
/// method is exercised only if some test happens to write a kernel calling it.
/// So run the real pipeline, both macros' versions of it, over the whole
/// advertised surface. Adding an op to `OpKind::is_dsl_method` or a
/// `LibraryMethod` without a path through every stage fails here, for whoever
/// adds it.
mod every_advertised_method_compiles {
    use crate::frontend::ast::Method;
    use crate::frontend::{Identity, Optimize, front_end, macro_tier};
    use proc_macro2::Span;
    use quote::quote;
    use syn::Ident;

    /// Which macro's pipeline to run. `kernel!` saturates the e-graph between
    /// sema and lowering; `kernel_raw!` goes straight across. The difference
    /// between them is where the `hypot`/`fract` asymmetry lived, so both are
    /// swept.
    #[derive(Clone, Copy, Debug)]
    enum Macro {
        Kernel,
        KernelRaw,
    }

    /// Expand a call of `method` through `which` macro's own pipeline — the
    /// [`front_end`] `kernel!` and `kernel_raw!` run — and report whether it
    /// yields code.
    ///
    /// Word methods need word arguments. For scalar and mask methods try both
    /// receivers and report the scalar refusal if neither is accepted.
    fn expand(which: Macro, method: &str, arg_count: usize) -> Result<(), String> {
        let name = Ident::new(method, Span::call_site());
        let args = vec![quote!(X); arg_count];
        let on = |receiver: proc_macro2::TokenStream| {
            let body = match method {
                "trunc_to_int" => quote! { pub fn Word() -> u32 { #receiver.#name(#(#args),*) } },
                "int_to_float" => quote! { || #receiver.trunc_to_int().#name() },
                "wrapping_add" | "wrapping_mul" => quote! {
                    pub fn Word() -> u32 { #receiver.trunc_to_int().#name(Y.trunc_to_int()) }
                },
                _ => quote! { || #receiver.#name(#(#args),*) },
            };
            let mut kernel_optimizer;
            let mut raw_optimizer;
            let optimizer: &mut dyn Optimize = match which {
                Macro::Kernel => {
                    kernel_optimizer = macro_tier();
                    &mut kernel_optimizer
                }
                Macro::KernelRaw => {
                    raw_optimizer = Identity;
                    &mut raw_optimizer
                }
            };
            front_end(body, optimizer)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        let as_a_number = on(quote!(X));
        if as_a_number.is_ok() {
            return Ok(());
        }
        on(quote!(X.lt(X))).or(as_a_number)
    }

    #[test]
    fn through_the_kernel_macros_pipeline() {
        for (method, arg_count) in Method::advertised() {
            assert_eq!(
                expand(Macro::Kernel, method, arg_count),
                Ok(()),
                "`kernel!(|| X.{method}(..))` is advertised but does not compile"
            );
        }
    }

    #[test]
    fn through_the_kernel_raw_macros_pipeline() {
        for (method, arg_count) in Method::advertised() {
            assert_eq!(
                expand(Macro::KernelRaw, method, arg_count),
                Ok(()),
                "`kernel_raw!(|| X.{method}(..))` is advertised but does not compile"
            );
        }
    }

    /// The converse guard: a name nothing advertises must still be refused,
    /// so the sweeps above cannot be satisfied by accepting everything.
    #[test]
    fn a_name_the_front_end_does_not_advertise_is_still_refused() {
        assert!(expand(Macro::Kernel, "not_a_real_method", 0).is_err());
        // A real op at the wrong arity is just as unadvertised.
        assert!(expand(Macro::Kernel, "sqrt", 2).is_err());
    }

    /// A recognized name at the wrong arity must say so. Refusing it is not
    /// enough: `.sqrt(1.0)` is a hard error, and the refusal must
    /// report the arity rather than fall into the typo-suggestion search, which
    /// would answer `unknown method 'sqrt'; did you mean 'sqrt'?`.
    #[test]
    fn a_known_name_at_the_wrong_arity_reports_the_arity() {
        let err = expand(Macro::Kernel, "sqrt", 2).expect_err("wrong arity must fail");
        assert!(
            err.contains("takes 0 arguments"),
            "expected an arity diagnostic, got: {err}"
        );
        assert!(
            !err.contains("did you mean"),
            "a recognized name must not be sent to the typo search: {err}"
        );
    }
}

/// The expansion of `input`, unoptimized, as text.
fn expansion(input: proc_macro2::TokenStream) -> String {
    front_end(input, &mut Identity)
        .expect("expands")
        .to_string()
}

/// An optimizer that folds every term to one word.
struct ToWord(i32);

impl Optimize for ToWord {
    fn optimize(&mut self, arena: &ExprArena, _root: ExprId) -> crate::ir::Rewritten {
        let mut folded = arena.clone();
        let root = folded.push_lit(crate::ir::Lit::Int(self.0));
        crate::ir::Rewritten::Changed(folded, root)
    }
}

/// A word the optimizer folded to is emitted as a word. A real of the same
/// bits is another literal: the word ops do not fold over it.
#[test]
fn a_folded_word_is_emitted_as_a_word() {
    const ONE_AS_A_REAL: i32 = 0x3f80_0000;
    let expanded = front_end(quote! { || X }, &mut ToWord(ONE_AS_A_REAL))
        .expect("expands")
        .to_string();
    let word = format!("Lit :: Int ({ONE_AS_A_REAL}i32)");
    assert!(expanded.contains(&word), "no {word} in {expanded}");
}

/// A record is a host `#[repr(C)]` struct, and no path the expansion
/// names is `::std`: a `no_std` crate expands any block. One block
/// exercises every emission path (a record, a `pub const`, a helper, a
/// fold over `N`, an entry taking a kernel).
#[test]
fn a_record_is_repr_c_and_the_expansion_names_no_std_path() {
    let code = expansion(quote! {
        pub struct Bounds { pub x0: f32, pub x1: f32 }
        pub const TWO: f32 = 2.0;
        fn sq(x: f32) -> f32 { x * x }
        pub fn inside(n: usize, b: Bounds, r: f32) -> f32 {
            sq(r) + (0..n).map(|i| X * (i as f32)).sum::<f32>() + b.x0
        }
        pub fn glyph(ink: impl Fn(f32, f32) -> f32, b: Bounds) -> f32 {
            if (X > b.x0) & (X < b.x1) { ink(X + 0.5, Y) } else { 0.0 }
        }
    });
    assert!(code.contains("# [repr (C)]"), "{code}");
    // Spelled as `to_string` spaces a path: `"::std"` matches nothing.
    // `items_block.rs`'s `#[no_implicit_prelude]` module still resolves
    // `::std`, so this grep is the only check that a `no_std` crate can
    // expand any block.
    assert!(
        !code.contains(":: std ::"),
        "no `::std` path, so a `no_std` crate expands it: {code}"
    );
}

/// A per-call count is checked when the host entry is called.
#[test]
fn a_count_parameter_is_guarded_at_the_host_entry() {
    let code = expansion(quote! {
        pub fn mean(n: usize) -> f32 {
            (0..n).map(|i| X * (i as f32)).sum::<f32>() / (n as f32)
        }
    });
    assert!(code.contains("n as u64 <="), "{code}");
    assert!(code.contains("EXACT_BOUND"), "{code}");
}

/// An optimizer that counts the arenas it is offered, and declines each.
struct Offered(usize);

impl Optimize for Offered {
    fn optimize(&mut self, _arena: &ExprArena, _root: ExprId) -> crate::ir::Rewritten {
        self.0 += 1;
        crate::ir::Rewritten::Declined
    }
}

#[test]
fn a_record_defers_optimization_until_the_requested_fields_are_known() {
    let mut offered = Offered(0);
    front_end(
        quote! {
            pub struct Sample { pub value: f32, pub slope: f32 }
            pub fn field() -> Sample { Sample { value: X, slope: Y } }
        },
        &mut offered,
    )
    .expect("record entry expands");
    assert_eq!(offered.0, 0);
}

#[test]
fn a_result_refuses_ambiguous_host_selectors() {
    let err = front_end(
        quote! {
            pub struct Sample { pub x: f32, pub X: f32 }
            pub fn field(p: Sample) -> Sample { p }
        },
        &mut Identity,
    )
    .expect_err("the selectors would have the same name");
    assert!(
        err.to_string().contains("duplicate result selector"),
        "{err}"
    );
}

#[test]
fn only_a_reachable_derivative_defers_optimization() {
    for (field, expected) in [(quote!(value), 1), (quote!(slope), 0)] {
        let mut optimizer = crate::frontend::DwrtFree(Offered(0));
        front_end(
            quote! {
                struct Sample { value: f32, slope: f32 }
                pub fn projected() -> f32 {
                    Sample { value: X * X, slope: DX(X * X) }.#field
                }
            },
            &mut optimizer,
        )
        .expect("record projection expands");
        let crate::frontend::DwrtFree(Offered(calls)) = optimizer;
        assert_eq!(calls, expected);
    }
}

/// An optimizer sees an entry with a per-call count because its bound is
/// represented as a value child; a kernel argument is staged until the
/// host call. A plain entry is offered too.
#[test]
fn an_optimizer_is_offered_only_entries_it_can_read() {
    let mut offered = Offered(0);
    front_end(
        quote! {
            pub struct Bounds { pub x0: f32, pub x1: f32 }
            pub fn counted(n: usize, r: f32) -> f32 {
                r + (0..n).map(|i| (i as f32) * X).sum::<f32>()
            }
            pub fn glyph(ink: impl Fn(f32, f32) -> f32, b: Bounds) -> f32 {
                if (X > b.x0) & (X < b.x1) { ink(X + 0.5, Y) } else { 0.0 }
            }
            pub fn sum2(a: impl Fn(f32, f32) -> f32, b: impl Fn(f32, f32) -> f32) -> f32 {
                a(X, Y) + b(X, Y)
            }
            pub fn plain(r: f32) -> f32 { r + X }
        },
        &mut offered,
    )
    .expect("expands");
    assert_eq!(offered.0, 2, "`plain` and `counted`");
}

#[test]
fn contracted_entries_fail_closed() {
    for (tokens, why) in [
        (
            quote!(pub fn bad() -> Real where abs_error <= 1 / 255 { X * Y }),
            "unbounded coordinate",
        ),
        (
            quote!(pub fn bad() -> Real where abs_error <= 0 {
                let t = X.clamp(0,1);
                t * t * (3 - 2 * t)
            }),
            "cannot certify",
        ),
        (
            quote!(pub fn bad(x:{v in Real | 2 <= v and v <= 1})->Real where abs_error <= 1 {x}),
            "empty input",
        ),
        (
            quote!(pub fn bad(x:{v in Real | 0 <= u and v <= 1})->Real where abs_error <= 1 {x}),
            "local domain binder",
        ),
        (
            quote!(pub fn bad(x:{v in Real | 0 <= v and v <= 1})->Real where abs_error <= 1/0 {x}),
            "denominator",
        ),
        (
            quote!(pub fn bad(x:{v in Real | 0 <= v and v <= 1})->Real where abs_error <= 0 {x*x}),
            "cannot certify",
        ),
        (
            quote!(pub fn bad(x:{v in Real | 0 <= v and v <= 1})->Real where abs_error <= 1 {x.sin()}),
            "unsupported operation",
        ),
        (
            quote!(pub fn bad(n:{v in Count | v <= 10})->Real where abs_error <= 0 {(0..n).map(|i| i as f32).sum()}),
            "frame argument",
        ),
        (
            quote!(pub fn bad(x:{v in Real | 0 <= v and v <= 1})->Real where abs_error <= 1 {X*x}),
            "unbounded coordinate",
        ),
        (
            quote!(pub fn bad(n:{v in Count | v <= 100000})->Real where abs_error <= 0 {(n as f32)*(n as f32)}),
            "cannot certify",
        ),
    ] {
        let message = front_end(tokens, &mut Identity).unwrap_err().to_string();
        assert!(message.contains(why), "expected {why}, got {message}");
    }
}

#[test]
fn named_refinement_types_certify_packed_and_fixed_representations() {
    let tokens = quote! {
        type Nibble = {v in Count | 0 <= v and v <= 5};
        type Byte = {v in Count | 0 <= v and v <= 120};
        type Reading = {v in Real | -1000 <= v and v <= 1000};

        pub fn add_nibbles(a: Nibble, b: Nibble) -> Real where abs_error <= 0 {
            (a as f32) + (b as f32)
        }
        pub fn add_bytes(r: Byte, g: Byte) -> Real where abs_error <= 1 {
            (r as f32) + (g as f32)
        }
        pub fn scanner(x: Reading) -> Real where abs_error <= 1 / 100000 {
            x
        }
    };
    let emitted = front_end(tokens, &mut Identity).expect("named refinements compile");
    let rendered = emitted.to_string();
    assert!(rendered.contains("fn add_nibbles (a : Nibble , b : Nibble)"));
    assert!(rendered.contains("fn add_bytes (r : Byte , g : Byte)"));
    assert!(rendered.contains("fn scanner (x : Reading)"));
}

#[test]
fn generated_library_rejects_same_length_payloads_from_another_build() {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("pixelflow-image-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let source = dir.join("scene.rs");
    for name in ["scene.bin", "scene.text"] {
        let payload = dir.join(name);
        let expected = crate::ir::key::fnv1a64(b"first");
        let check = || crate::frontend::verify_artifact(quote!(#name, #expected), Some(&source));
        fs::write(&payload, b"first").unwrap();
        assert!(check().is_empty());
        fs::write(&payload, b"other").unwrap();
        let error = check().to_string();
        assert!(
            error.contains("compile_error") && error.contains(name),
            "{error}"
        );
        fs::remove_file(&payload).unwrap();
    }
    fs::remove_dir(dir).unwrap();
}
