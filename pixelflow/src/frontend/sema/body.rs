//! Check bindings, expression types and kernel moves along each path through a body.

use crate::frontend::ast::{
    Arity, BinaryExpr, BinaryOp, BlockExpr, CallExpr, Callable, CastExpr, ClampExpr, EnumId, Expr,
    FieldExpr, FoldExpr, FunctionType, IfExpr, LetStmt, MatchExpr, Method, MethodCallExpr, Name,
    NumberId, PLAN, Param, Pattern, ProjectExpr, Projection, RecordExpr, Role, Scopes, Stmt,
    UnaryOp, VariantExpr, WithCoords, WithExpr, arity_mismatch, refuse_a_foreign_path,
};
use crate::ir::OpKind;
use crate::ir::arena::KERNEL_BINDER_CAPACITY;
use proc_macro2::Span;
use std::collections::HashMap;
use syn::Ident;

use super::analyze::{
    ConstValue, Items, Known, MethodTyping, RETIRED_COORDINATES, RETIRED_PROJECTION, Signature, Ty,
    method_typing, term_type,
};
use super::consts::{RangeScope, bound_names, folds_nested_too_deep, range_bounds};

/// The ruling that a user fold's iteration space is rectangular.
const RECTANGULAR_FOLDS: &str = "docs/language/2026-10-25-kernel-staging-and-rectangular-folds.md";

/// The binding class of a symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SymbolKind {
    /// Intrinsic coordinate variable (X, Y).
    /// Bound at collapse time, as a `Var` node.
    Intrinsic,

    /// A declared parameter (e.g., `r: f32`): an entry's is bound when its
    /// host function runs, a helper's where the helper is inlined.
    Parameter,

    /// A `const` item, evaluated at expansion.
    Const,

    /// Local variable introduced by `let`.
    /// Scoped to the containing block.
    Local,
    /// Unannotated literal, constrained by its first use.
    Literal(usize),

    /// A fold's index, the closure's parameter: a `usize`, scoped to the
    /// fold's body.
    Index,
}

/// A name's binding, as the body's analysis sees it.
#[derive(Debug, Clone, Copy)]
struct Symbol {
    /// What kind of symbol this is.
    kind: SymbolKind,
    /// The symbol's type.
    ty: Ty,
}

/// The type an expression is to have, and why: the note of a refusal.
type Wanted<'a> = (Ty, &'a str);

/// The analysis of one `fn` body: its symbols, and the block's items.
pub(super) struct FnAnalyzer<'a> {
    items: &'a Items<'a>,
    known: Known<'a>,
    role: Role,
    frame_params: Option<&'a [Param]>,
    /// What the body is checked against: the `fn`'s name and declared return
    /// type, or nothing for the closure form, whose type is inferred.
    declared: Option<(&'a Ident, Ty)>,
    body: &'a Expr,
    symbols: Scopes<Symbol>,
    literals: Vec<(
        crate::frontend::ast::LiteralExpr,
        std::cell::Cell<Option<Ty>>,
    )>,
    /// How many folds' bodies the walk is inside: a fold's body is a Rust
    /// closure, and a closure `.map` calls again cannot move what it
    /// captured.
    folds_open: usize,
    /// Each kernel-typed parameter passed on to a helper on the path the
    /// walk is on, by name, where: rustc moves an `impl Fn` it passes, so
    /// nothing after it on that path uses it (E0382). Per path, as rustc's
    /// check is: an `if`'s arms are two paths, and after the `if` a kernel
    /// either one moved is moved ([`FnAnalyzer::type_of_if`]).
    moved: HashMap<Name, Span>,
}

impl<'a> FnAnalyzer<'a> {
    /// The scope a body opens in: the coordinates, the block's `const`s, and
    /// the `fn`'s own parameters.
    pub(super) fn new(
        f: Callable<'a>,
        items: &'a Items<'a>,
        known: Known<'a>,
    ) -> syn::Result<Self> {
        let mut analyzer = FnAnalyzer {
            items,
            known,
            role: f.role,
            frame_params: f.requirement.map(|req| &f.params[req.scheduled..]),
            declared: f.name.map(|name| (name, items.fns[&Name::of(name)].ret)),
            body: f.body,
            symbols: Scopes::default(),
            literals: Vec::new(),
            folds_open: 0,
            moved: HashMap::new(),
        };
        for (name, _) in Name::coordinates() {
            analyzer.symbols.bind(
                name,
                Symbol {
                    kind: SymbolKind::Intrinsic,
                    ty: Ty::F32,
                },
            );
        }
        for (name, &ty) in &items.consts {
            analyzer.symbols.bind(
                name.clone(),
                Symbol {
                    kind: SymbolKind::Const,
                    ty,
                },
            );
        }
        for param in f.params {
            let ty = items.param_type(param, f.role)?;
            analyzer.register_parameter(param, ty)?;
        }
        Ok(analyzer)
    }

    /// Type the body, and check it against the declared return type if it
    /// has one.
    pub(super) fn check(mut self) -> syn::Result<()> {
        let body = self.body;
        match self.declared {
            None => match self.type_of(body)? {
                Ty::U32 => Err(syn::Error::new(
                    body.span(),
                    "declare a packed entry with pub fn ... -> u32",
                )),
                _ => Ok(()),
            },
            Some((name, want)) => self
                .expect(
                    body,
                    want,
                    &format!(
                        "`{name}` declares that it returns `{}`",
                        self.items.name_of(want)
                    ),
                )
                .map(drop),
        }?;
        for index in 0..self.literals.len() {
            self.constrain_literal(index, Ty::F32)?;
        }
        Ok(())
    }

    fn constrain_literal(&self, index: usize, want: Ty) -> syn::Result<Ty> {
        let (lit, resolved) = &self.literals[index];
        if let Some(ty) = resolved.get() {
            return Ok(ty);
        }
        let ty = self.lift_literal(lit, want)?;
        resolved.set(Some(ty));
        Ok(ty)
    }

    fn lift_literal(&self, lit: &crate::frontend::ast::LiteralExpr, want: Ty) -> syn::Result<Ty> {
        use crate::frontend::ast::{Literal, LiteralLift};
        let lift = match want {
            Ty::Field(i) => LiteralLift::Field(
                self.items.def.fns()[i]
                    .field_result(self.items.def)
                    .expect("registered field")
                    .clone(),
            ),
            Ty::U32 => {
                let Literal::Int(n) = lit.value else {
                    return Err(syn::Error::new(lit.span, "expected an integer word"));
                };
                LiteralLift::Word(
                    u32::try_from(n).map_err(|_| syn::Error::new(lit.span, "word exceeds u32"))?,
                )
            }
            _ => {
                lit.f32_value()?;
                return Ok(Ty::F32);
            }
        };
        lit.lift.set(lift).expect("one type per literal");
        Ok(want)
    }

    /// Bind a parameter in the function's scope.
    fn register_parameter(&mut self, param: &Param, ty: Ty) -> syn::Result<()> {
        let name = Name::of(&param.name);
        self.refuse_shadowing_an_item(&param.name, "parameter")?;
        if self.symbols.lookup(&name).is_some() {
            return Err(syn::Error::new(
                param.name.span(),
                format!(
                    "duplicate parameter '{}'\n\
                     help: each parameter must have a unique name",
                    name
                ),
            ));
        }
        self.symbols.bind(
            name,
            Symbol {
                kind: SymbolKind::Parameter,
                ty,
            },
        );
        Ok(())
    }

    /// A parameter or a `let` may not take the name of a coordinate, a
    /// projection, a `const` or a `fn`. A `let` may
    /// shadow a parameter or another `let`, as Rust's does.
    ///
    /// A projection because a call is resolved by its name: a kernel named
    /// `DX` would make `DX(x, y)` an application here and a derivative to a
    /// stage that looked the projection up first.
    fn refuse_shadowing_an_item(&self, name: &Ident, binder: &str) -> syn::Result<()> {
        let text = name.to_string();
        let key = Name::of(name);
        if Projection::from_name(&key).is_some() {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "{binder} `{text}` is named after the projection `{text}(e)`\n\
                     help: rename this {binder} to something else"
                ),
            ));
        }
        // A `let X` would make `X` mean the local below it while a stage that
        // matched the coordinate names first still read the coordinate
        // (`{ let X = Y; X }`): refusing the binding keeps every `X` the
        // coordinate.
        let is_intrinsic = self
            .symbols
            .lookup(&key)
            .is_some_and(|s| s.kind == SymbolKind::Intrinsic);
        if is_intrinsic {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "{binder} `{text}` shadows the intrinsic coordinate variable `{key}`\n\
                     note: intrinsics are: X, Y (coordinate variables), and every use of one \
                     in a kernel body means the coordinate\n\
                     help: rename this {binder} to something else"
                ),
            ));
        }
        let shadowed = match self.symbols.lookup(&key).map(|s| s.kind) {
            Some(SymbolKind::Const) => Some(format!("the `const {text}` of this block")),
            _ => None,
        };
        if let Some(shadowed) = shadowed {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "{binder} `{text}` shadows {shadowed}\n\
                     help: rename this {binder} to something else"
                ),
            ));
        }
        if self.items.fns.contains_key(&key) {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "{binder} `{text}` shadows the `fn {text}` of this block\n\
                     help: rename this {binder} to something else"
                ),
            ));
        }
        Ok(())
    }

    /// Resolve names and check the type of every expression, including unprojected fields.
    fn type_of(&mut self, expr: &Expr) -> syn::Result<Ty> {
        match expr {
            Expr::Ident(name) => self.resolve_ident(name),

            Expr::Literal(literal) => {
                literal.f32_value()?;
                Ok(Ty::F32)
            }

            Expr::Binary(binary) => self.type_of_binary(binary),

            Expr::Unary(unary) => match unary.op {
                UnaryOp::Neg => self.expect(&unary.operand, Ty::F32, "`-` negates an `f32`"),
            },

            Expr::MethodCall(call) => self.type_of_method_call(call),

            Expr::Project(project) => self.type_of_projection(project),

            Expr::Call(call) => self.type_of_call(call),

            Expr::If(choice) => self.type_of_if(choice, None),

            Expr::Variant(variant) => self.resolve_variant(variant).map(|(id, _)| Ty::Enum(id)),

            Expr::Match(choice) => self.type_of_match(choice, None),

            Expr::Fold(fold) => self.type_of_fold(fold),

            Expr::Cast(cast) => self.type_of_cast(cast),

            Expr::Clamp(clamp) => self.type_of_clamp(clamp),

            Expr::Record(record) => self.type_of_record(record),

            Expr::Field(field) => self.type_of_field(field),

            Expr::Block(block) => self.type_of_block(block, None),

            Expr::With(with_expr) => self.type_of_with(with_expr, None),

            Expr::Paren(inner) => self.type_of(inner),
        }
    }

    fn type_of_record(&mut self, literal: &RecordExpr) -> syn::Result<Ty> {
        let name = &literal.name;
        let id = self.items.def.record_id(name).ok_or_else(|| {
            syn::Error::new(
                name.span(),
                format!("unknown record `{name}` in this kernel block"),
            )
        })?;
        let record = self.items.def.record(id);
        let mut seen = vec![false; record.fields.len()];
        for (member, value) in &literal.fields {
            let index = record.field_index(member).ok_or_else(|| {
                syn::Error::new(
                    member.span(),
                    format!("no field `{member}` on the record `{name}`"),
                )
            })?;
            if seen[index] {
                return Err(syn::Error::new(
                    member.span(),
                    format!("field `{member}` specified twice"),
                ));
            }
            seen[index] = true;
            let want = self.field_type(&record.fields[index]);
            let what = format!(
                "field `{name}.{member}` is a `{}`",
                self.items.name_of(want)
            );
            self.expect(value, want, &what)?;
        }
        if let Some(index) = seen.iter().position(|present| !present) {
            let missing = &record.fields[index].name;
            return Err(syn::Error::new(
                name.span(),
                format!("missing field `{missing}` in `{name}`"),
            ));
        }
        Ok(Ty::Record(id))
    }

    /// What a record's field is: an `f32`, or one of the block's number types
    /// or enums.
    fn field_type(&self, field: &crate::frontend::ast::RecordField) -> Ty {
        self.items
            .declared(&field.ty)
            .expect("`check_fields` admits only types of the block and `f32`")
    }

    /// `Element::Fire`: which enum it is of, and its place there.
    fn resolve_variant(&self, path: &VariantExpr) -> syn::Result<(EnumId, usize)> {
        let VariantExpr { of, variant } = path;
        let Some(id) = self.items.def.enum_id(of) else {
            return Err(refuse_a_foreign_path(quote::quote!(#of::#variant)));
        };
        let item = self.items.def.enumeration(id);
        if let Some(index) = item.variant_index(variant) {
            return Ok((id, index));
        }
        let variants: Vec<String> = item
            .variants
            .iter()
            .map(|v| format!("`{}`", v.name))
            .collect();
        Err(syn::Error::new(
            variant.span(),
            format!(
                "no variant `{variant}` in the enum `{of}`\n\
                 \n\
                 note: its variants are {}",
                variants.join(", ")
            ),
        ))
    }

    /// `match e { … }`: `e` is an enum, each variant has one arm, and the arms
    /// agree.
    ///
    /// Each arm is a path of its own, as an `if`'s two are
    /// ([`Self::type_of_if`]): after the `match`, a kernel any arm moved is
    /// moved.
    fn type_of_match(
        &mut self,
        choice: &MatchExpr,
        expected: Option<Wanted<'_>>,
    ) -> syn::Result<Ty> {
        let id = match self.type_of(&choice.scrutinee)? {
            Ty::Enum(id) => id,
            Ty::Kernel => {
                return Err(Self::kernel_is_not_a_value(
                    choice.scrutinee.span(),
                    "a `match` chooses by an `enum`",
                ));
            }
            other => {
                return Err(syn::Error::new(
                    choice.scrutinee.span(),
                    format!(
                        "a `match` on a `{}`\n\
                         \n\
                         note: a `match` chooses by an `enum` declared in this `kernel!` block\n\
                         help: choose by a number or a `bool` with `if`",
                        self.items.name_of(other)
                    ),
                ));
            }
        };
        self.cover(choice, id)?;
        let before_the_arms = self.moved.clone();
        let mut after = HashMap::new();
        let mut agreed = expected;
        for arm in &choice.arms {
            self.moved = before_the_arms.clone();
            let ty = match agreed {
                Some((want, what)) => self.expect(&arm.body, want, what)?,
                None => self.type_of(&arm.body)?,
            };
            if ty == Ty::Kernel {
                return Err(Self::kernel_is_not_a_value(
                    arm.body.span(),
                    "an arm of a `match`",
                ));
            }
            agreed.get_or_insert((ty, "every arm of a `match` has the same type"));
            for (name, span) in std::mem::take(&mut self.moved) {
                after.entry(name).or_insert(span);
            }
        }
        self.moved = after;
        let (ty, _) = agreed.expect("a `match` that covers an enum has an arm");
        Ok(ty)
    }

    /// Refuse a `match` on the enum `id` unless each variant has one arm: one
    /// with none has no value, and an arm that is never chosen is a mistake.
    fn cover(&self, choice: &MatchExpr, id: EnumId) -> syn::Result<()> {
        let item = self.items.def.enumeration(id);
        let mut covered = vec![false; item.variants.len()];
        let mut rest = false;
        for arm in &choice.arms {
            let named = match &arm.pattern {
                Pattern::Variants(named) => named,
                Pattern::Rest(span) if rest => {
                    return Err(syn::Error::new(
                        *span,
                        "a second `_`: the first covers every variant left, so this one is never \
                         chosen",
                    ));
                }
                Pattern::Rest(span) => {
                    if covered.iter().all(|&covered| covered) {
                        return Err(syn::Error::new(
                            *span,
                            format!(
                                "`_` covers nothing: every variant of `{}` has an arm\n\
                                 \n\
                                 help: remove it, and a variant added later is refused until \
                                 it has an arm",
                                item.name
                            ),
                        ));
                    }
                    rest = true;
                    covered.fill(true);
                    continue;
                }
            };
            for path in named {
                let (of, index) = self.resolve_variant(path)?;
                let VariantExpr {
                    of: written,
                    variant,
                } = path;
                if of != id {
                    return Err(syn::Error::new(
                        written.span(),
                        format!(
                            "mismatched types: `{written}::{variant}` in a `match` on a `{}`",
                            item.name
                        ),
                    ));
                }
                if std::mem::replace(&mut covered[index], true) {
                    return Err(syn::Error::new(
                        variant.span(),
                        format!(
                            "`{written}::{variant}` already has an arm, so this one is never chosen"
                        ),
                    ));
                }
            }
        }
        let missing: Vec<String> = item
            .variants
            .iter()
            .zip(covered)
            .filter(|(_, covered)| !covered)
            .map(|(variant, _)| format!("`{}::{}`", item.name, variant.name))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        Err(syn::Error::new(
            choice.span,
            format!(
                "a `match` with no arm for {}\n\
                 \n\
                 note: every variant has one, so that each choice has a value\n\
                 help: add an arm for each, or `_` for every one left",
                missing.join(", ")
            ),
        ))
    }

    /// `Pulse::clamp(e)`: an `f32` held to `Pulse`'s range, which makes it one.
    fn type_of_clamp(&mut self, clamp: &ClampExpr) -> syn::Result<Ty> {
        let name = &clamp.number;
        let Some(id) = self.items.def.number_id(name) else {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "`{name}` is not a number type of this `kernel!` block\n\
                     help: a value is held to two bounds by a method, `x.clamp(lo, hi)`"
                ),
            ));
        };
        if !self.known.ranges.contains_key(&Name::of(name)) {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "`{name}` has no range to clamp to\n\
                     help: make one with `{name}(e)`"
                ),
            ));
        }
        if self.known_value(&clamp.operand)?.is_some_and(f32::is_nan) {
            return Err(syn::Error::new(
                clamp.operand.span(),
                format!("NaN is not a `{name}`, and nothing is nearest to it"),
            ));
        }
        self.expect(&clamp.operand, Ty::F32, "a clamp takes an `f32`")?;
        Ok(Ty::Number(id))
    }

    /// `Height(e)`: an `f32` named a `Height`. A type with a range is not made
    /// this way, because nothing would hold `e` to it.
    fn type_of_naming(&mut self, call: &CallExpr, id: NumberId) -> syn::Result<Ty> {
        let name = &call.func;
        if let Some([lo, hi]) = self.known.ranges.get(&Name::of(name)) {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "`{name}(…)` does not check the value, and a `{name}` is in {lo}..={hi}\n\
                     help: `{name}::clamp(…)` holds it to the range"
                ),
            ));
        }
        let [value] = call.args.as_slice() else {
            let arity = Arity {
                want: 1,
                got: call.args.len(),
            };
            return Err(arity_mismatch(name.span(), Name::of(name), arity));
        };
        let what = format!("a `{name}` is made from an `f32`");
        if let Some(known) = self.known_number(value, id, &what)? {
            return Ok(known);
        }
        self.expect(value, Ty::F32, &what)?;
        Ok(Ty::Number(id))
    }

    /// The value of an expression that names one number: a literal, an `f32`
    /// `const`, or either negated.
    fn known_value(&self, expr: &Expr) -> syn::Result<Option<f32>> {
        match expr {
            Expr::Literal(literal) => literal.f32_value().map(Some),
            Expr::Paren(inner) => self.known_value(inner),
            Expr::Unary(unary) => match unary.op {
                UnaryOp::Neg => Ok(self.known_value(&unary.operand)?.map(|v| -v)),
            },
            Expr::Ident(name) => {
                let name = Name::of(name);
                let is_const = self
                    .symbols
                    .lookup(&name)
                    .is_some_and(|symbol| symbol.kind == SymbolKind::Const);
                match self.known.consts.get(&name) {
                    Some(ConstValue::F32(value)) if is_const => Ok(Some(*value)),
                    _ => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    /// `expr` as the number type `id` when its value is known here, and so is
    /// checked here. `what` says who needed it.
    fn known_number(&self, expr: &Expr, id: NumberId, what: &str) -> syn::Result<Option<Ty>> {
        let Some(value) = self.known_value(expr)? else {
            return Ok(None);
        };
        let name = &self.items.def.number(id).name;
        let range = self.known.ranges.get(&Name::of(name));
        let (inside, which) = match range {
            Some([lo, hi]) => ((*lo..=*hi).contains(&value), format!("in {lo}..={hi}")),
            None => (value.is_finite(), "a finite number".to_string()),
        };
        if inside {
            return Ok(Some(Ty::Number(id)));
        }
        Err(syn::Error::new(
            expr.span(),
            format!(
                "{value} is not a `{name}`, which is {which}\n\
                 \n\
                 note: {what}"
            ),
        ))
    }

    fn type_of_field(&mut self, field: &FieldExpr) -> syn::Result<Ty> {
        let found = self.type_of(&field.base)?;
        let Ty::Record(record) = found else {
            return Err(syn::Error::new(
                field.base.span(),
                format!(
                    "a field of a `{}`\n\
                     note: only a record declared in this block has named fields",
                    self.items.name_of(found)
                ),
            ));
        };
        let def = self.items.def.record(record);
        if let Some(index) = def.field_index(&field.member) {
            return Ok(self.field_type(&def.fields[index]));
        }
        let fields: Vec<String> = def.fields.iter().map(|f| format!("`{}`", f.name)).collect();
        Err(syn::Error::new(
            field.member.span(),
            format!(
                "no field `{}` on the record `{}`\n\
                 \n\
                 note: its fields are {}",
                field.member,
                def.name,
                fields.join(", ")
            ),
        ))
    }

    /// The bounds a fold's range may name: the block's `usize` consts and
    /// entry count parameters. An enclosing fold's index is refused before
    /// this scope is asked, by [`Self::type_of_fold`].
    fn range_scope(&self) -> RangeScope<'a> {
        RangeScope {
            consts: self.known.consts,
        }
    }

    /// Calling a counted entry inside a fold must not turn its bounds
    /// into a function of the enclosing index.
    fn check_count_names(&self, expr: &Expr) -> syn::Result<()> {
        for name in bound_names(expr) {
            let Some(symbol) = self.symbols.lookup(&Name::of(name)) else {
                return Err(syn::Error::new(
                    name.span(),
                    format!("`{name}` is not in scope as a range bound"),
                ));
            };
            if let Some(frame) = self.frame_params
                && let Some(param) = frame.iter().find(|p| p.name == *name)
            {
                let mut err = syn::Error::new(
                    name.span(),
                    format!("frame argument `{name}` arrives too late for a range bound"),
                );
                err.combine(syn::Error::new(
                    param.name.span(),
                    "move this count to the outer group",
                ));
                return Err(err);
            }
            if symbol.kind == SymbolKind::Index {
                return Err(syn::Error::new(
                    name.span(),
                    format!(
                        "`{name}` is a fold index used as a range bound\n\
                         \n\
                         note: a user fold's bound is a constant or an unchanged uniform count; \
                         an enclosing index would make the iteration space non-rectangular (§4 of \
                         {RECTANGULAR_FOLDS})"
                    ),
                ));
            }
            if symbol.ty != Ty::Usize {
                return Err(syn::Error::new(
                    name.span(),
                    format!(
                        "`{name}` is a `{}`, where a range bound is a `usize` count",
                        self.items.name_of(symbol.ty)
                    ),
                ));
            }
        }
        Ok(())
    }

    /// `(a..b).map(|i| e).sum()` and its siblings: the bounds are constant
    /// and run forwards, and the body is a term of the fold's monoid, typed
    /// in a scope of its own where the closure's parameter is the index. No
    /// bound is an enclosing fold's index: a user fold is rectangular. The
    /// body sees every enclosing binding, an enclosing fold's index among
    /// them, as a Rust closure does.
    fn type_of_fold(&mut self, fold: &FoldExpr) -> syn::Result<Ty> {
        self.check_count_names(&fold.range.lo)?;
        self.check_count_names(&fold.range.hi)?;
        let bounds = range_bounds(&fold.range, self.range_scope())?;
        if matches!(
            fold.reduction,
            crate::frontend::ast::Reduction::Any | crate::frontend::ast::Reduction::All
        ) && let Some(name) = bounds.iter().find_map(super::consts::Count::name)
        {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "`{}` over a range bounded by `{name}`, a value: `any` and `all` require bounds known at expansion",
                    if fold.reduction == crate::frontend::ast::Reduction::Any {
                        "any"
                    } else {
                        "all"
                    }
                ),
            ));
        }
        if self.folds_open >= KERNEL_BINDER_CAPACITY {
            return Err(folds_nested_too_deep(fold.span));
        }
        self.refuse_shadowing_an_item(&fold.binder, "a fold's index")?;
        let (term, what) = term_type(fold.reduction);
        self.symbols.push_scope();
        // The fold's index is a `usize` in the scope its body is typed in.
        self.symbols.bind(
            Name::of(&fold.binder),
            Symbol {
                kind: SymbolKind::Index,
                ty: Ty::Usize,
            },
        );
        self.folds_open += 1;
        let typed = self.expect(&fold.body, term, what);
        self.folds_open -= 1;
        self.symbols.pop_scope();
        typed
    }

    /// `i as f32`: a `usize`, named, as a value. Nothing else converts —
    /// an `f32` needs no conversion, a `bool` is a mask and becomes a number
    /// by a choice, and no expression computes a `usize` to convert. The
    /// target is `f32` by construction: the parser refuses any other.
    fn type_of_cast(&mut self, cast: &CastExpr) -> syn::Result<Ty> {
        if cast.to_real && self.frame_params.is_none() {
            return Err(syn::Error::new(
                cast.span,
                "as Real requires a precision-constrained entry",
            ));
        }
        let names_a_count = cast.named().is_some_and(|name| {
            self.symbols
                .lookup(&Name::of(name))
                .is_some_and(|symbol| symbol.ty == Ty::Usize)
        });
        if names_a_count {
            return Ok(Ty::F32);
        }
        let found = self.type_of(&cast.operand)?;
        let why = match found {
            Ty::Bool => {
                "a `bool` is a mask; it becomes a number by a choice, `if m { 1.0 } else { 0.0 }`"
            }
            Ty::Field(_) => "a field cannot be converted to a scalar",
            Ty::Number(_) => "it is read as an `f32` already",
            Ty::Enum(_) => "an `enum` is not a number; a `match` gives each variant its own",
            Ty::Record(_) => "a record is its fields; each is an `f32` already, `p.x0`",
            Ty::Kernel => {
                return Err(Self::kernel_is_not_a_value(
                    cast.operand.span(),
                    "the operand of `as f32`, which converts a `usize`",
                ));
            }
            Ty::F32 | Ty::U32 | Ty::Usize => "it is a value already, and needs no conversion",
        };
        Err(syn::Error::new(
            cast.operand.span(),
            format!(
                "`as f32` converts a `usize`, and this expression's type is `{}`\n\
                 \n\
                 note: {why}\n\
                 note: a `usize` is a fold's index, a `usize` const or an entry count parameter, \
                 converted by name: `i as f32`",
                self.items.name_of(found)
            ),
        ))
    }

    fn type_of_binary(&mut self, binary: &BinaryExpr) -> syn::Result<Ty> {
        let (want, gives, what) = match binary.op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                (Ty::F32, Ty::F32, "arithmetic takes `f32`s")
            }
            BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Ne => (Ty::F32, Ty::Bool, "a comparison takes `f32`s"),
            BinaryOp::Shl => {
                self.expect(&binary.lhs, Ty::U32, "shift a u32 word")?;
                if let Expr::Literal(lit) = &*binary.rhs
                    && lit.usize_value()? < 32
                {
                    return Ok(Ty::U32);
                }
                return Err(syn::Error::new(
                    binary.rhs.span(),
                    "a shift requires an integer literal in 0..32",
                ));
            }
            BinaryOp::BitAnd | BinaryOp::BitOr => {
                let ty = self.type_of(&binary.lhs)?;
                if !matches!(ty, Ty::Bool | Ty::U32) {
                    return Err(syn::Error::new(
                        binary.lhs.span(),
                        "`&` and `|` combine `bool`s or `u32`s",
                    ));
                }
                return self.expect(&binary.rhs, ty, "combine two masks or two words");
            }
        };
        self.expect(&binary.lhs, want, what)?;
        self.expect(&binary.rhs, want, what)?;
        Ok(gives)
    }

    /// `if c { a } else { b }`: the condition is a `bool`, the arms agree,
    /// and the value has the arms' type.
    ///
    /// The arms are two paths, and a kernel one passes on is moved on that
    /// path only: the other arm may use it, as rustc's move check, which
    /// follows the flow, lets it. After the `if`, a kernel either arm moved
    /// is moved — rustc's "maybe moved", which it refuses to use (E0382).
    /// The language has no loop, so that join is the whole of the rule.
    fn type_of_if(&mut self, choice: &IfExpr, expected: Option<Wanted<'_>>) -> syn::Result<Ty> {
        self.expect(
            &choice.cond,
            Ty::Bool,
            "the condition of an `if` is a `bool`; a comparison gives one",
        )?;
        let before_the_arms = self.moved.clone();
        let then = self.type_of_block(&choice.then_branch, expected)?;
        if then == Ty::Kernel {
            return Err(Self::kernel_is_not_a_value(
                choice.then_branch.span,
                "an arm of an `if`",
            ));
        }
        let moved_by_then = core::mem::replace(&mut self.moved, before_the_arms);
        let ty = self.expect(
            &choice.else_branch,
            then,
            "both arms of an `if` have the same type",
        )?;
        for (name, span) in moved_by_then {
            self.moved.entry(name).or_insert(span);
        }
        Ok(ty)
    }

    /// Resolve an identifier reference to the innermost binding of its name
    /// in scope, or refuse it.
    ///
    /// A name nothing here binds is refused here, with a span, rather than
    /// accepted as a capture from the caller's scope for lowering to refuse
    /// as `Unknown identifier` without one. That includes a local whose block
    /// has ended: `{ { let a = X; a }; a }`.
    fn resolve_ident(&self, ident: &Ident) -> syn::Result<Ty> {
        let name = Name::of(ident);
        if let Some(symbol) = self.symbols.lookup(&name) {
            if symbol.kind == SymbolKind::Intrinsic && self.role == Role::Helper {
                return Err(syn::Error::new(
                    ident.span(),
                    format!(
                        "`{name}` in a helper\n\
                         \n\
                         note: a coordinate appears only in an entry (a `pub fn`); a helper is \
                         a function of its arguments, so that applying it to a shifted \
                         coordinate warps it\n\
                         help: take the coordinate as a parameter, and pass `{name}` at the call"
                    ),
                ));
            }
            if symbol.ty == Ty::Usize {
                return Err(a_count_is_not_a_value(ident));
            }
            if let SymbolKind::Literal(i) = symbol.kind {
                return self.constrain_literal(i, Ty::F32);
            }
            return Ok(symbol.ty);
        }
        if self.items.fns.contains_key(&name) {
            return Err(syn::Error::new(
                ident.span(),
                format!(
                    "`{name}` is a function, not a value\n\
                     help: call it: `{name}(…)`"
                ),
            ));
        }
        // A lattice has two axes: say that `Z` and `W` are not coordinates,
        // rather than that the name is missing.
        if let Some(axis) = RETIRED_COORDINATES.into_iter().find(|axis| name == **axis) {
            return Err(syn::Error::new(
                ident.span(),
                format!(
                    "`{axis}` is no longer a coordinate: a lattice has two axes, X and Y\n\
                     note: a scalar that is the same at every sample is a uniform, not an axis\n\
                     help: declare it as a parameter of this kernel: every parameter is a \
                     uniform, bound per call"
                ),
            ));
        }
        Err(syn::Error::new(
            ident.span(),
            format!(
                "cannot find `{name}` in this kernel body\n\
                 note: a kernel body sees X, Y (in an entry), its parameters, the block's \
                 `const`s, and the `let` bindings in scope; a `let` inside a block goes out \
                 of scope where the block ends\n\
                 note: a value from the enclosing Rust scope is not captured\n\
                 help: to use an outside value, declare it as a parameter of this kernel \
                 and pass it at the call site"
            ),
        ))
    }

    /// Type a method call: the method the parser resolved, then its operands
    /// against what it takes.
    fn type_of_method_call(&mut self, call: &MethodCallExpr) -> syn::Result<Ty> {
        match call.method {
            Method::Clone => self.type_of(&call.receiver),
            Method::At => self.type_of_at(call),
            Method::Op(op) => self.check_op_method(op, call),
            Method::Library(_) => self.all_f32(call, &format!("`.{}` takes `f32`s", call.name)),
        }
    }

    /// A field observed at another point keeps its receiver's type.
    fn type_of_at(&mut self, call: &MethodCallExpr) -> syn::Result<Ty> {
        let [x, y] = call.args.as_slice() else {
            unreachable!("Method::At resolves only at two arguments")
        };
        let field = self.type_of(&call.receiver)?;
        match field {
            Ty::F32
            | Ty::U32
            | Ty::Bool
            | Ty::Number(_)
            | Ty::Enum(_)
            | Ty::Record(_)
            | Ty::Field(_) => {}
            Ty::Usize => unreachable!("a count is refused when named in a value position"),
            Ty::Kernel => {
                return Err(syn::Error::new(
                    call.name.span(),
                    "a kernel is observed by applying it: `k(x, y)` is `k` at `(x, y)`, which is what `k.at(x, y)` would mean",
                ));
            }
        }
        let what = "`.at` observes a field at two `f32` coordinates";
        self.expect(x, Ty::F32, what)?;
        self.expect(y, Ty::F32, what)?;
        Ok(field)
    }

    /// The operands of an `OpKind` method against its typing.
    fn check_op_method(&mut self, op: OpKind, call: &MethodCallExpr) -> syn::Result<Ty> {
        let method_name = &call.name;
        match method_typing(op) {
            MethodTyping::Truncate => {
                self.expect(&call.receiver, Ty::F32, "trunc_to_int takes an f32")?;
                Ok(Ty::U32)
            }
            MethodTyping::SignedValue => {
                self.expect(&call.receiver, Ty::U32, "int_to_float reads a signed word")?;
                Ok(Ty::F32)
            }
            MethodTyping::Wrapping => {
                let what = format!("`.{method_name}` takes two words");
                self.expect(&call.receiver, Ty::U32, &what)?;
                self.expect(&call.args[0], Ty::U32, &what)
            }
            MethodTyping::Arithmetic => {
                self.all_f32(call, &format!("`.{method_name}` takes `f32`s"))
            }
            MethodTyping::Comparison => {
                self.all_f32(call, &format!("`.{method_name}` compares `f32`s"))?;
                Ok(Ty::Bool)
            }
            MethodTyping::Choice => {
                self.expect(
                    &call.receiver,
                    Ty::Bool,
                    &format!(
                        "the receiver of `.{method_name}` is the mask, a `bool`; a \
                         comparison gives one"
                    ),
                )?;
                let [then, otherwise] = call.args.as_slice() else {
                    unreachable!("OpKind::from_method_call resolves a choice at two arguments")
                };
                let arm = self.type_of(then)?;
                self.expect(
                    otherwise,
                    arm,
                    &format!("both arms of `.{method_name}` have the same type"),
                )
            }
        }
    }

    /// Every operand of the call an `f32`, and an `f32` out.
    fn all_f32(&mut self, call: &MethodCallExpr, what: &str) -> syn::Result<Ty> {
        self.expect(&call.receiver, Ty::F32, what)?;
        for arg in &call.args {
            self.expect(arg, Ty::F32, what)?;
        }
        Ok(Ty::F32)
    }

    /// `DX(e)`: a projection of an `f32`.
    fn type_of_projection(&mut self, project: &ProjectExpr) -> syn::Result<Ty> {
        self.expect(&project.arg, Ty::F32, "a projection takes an `f32`")
    }

    /// A free function call: a kernel applied, a function inlined by
    /// lowering, or a projection. A name in scope is resolved first, as
    /// lowering resolves it: a kernel-typed parameter is applied, and any
    /// other binding is not a function.
    fn type_of_call(&mut self, call: &CallExpr) -> syn::Result<Ty> {
        let name = Name::of(&call.func);
        if let Some(symbol) = self.symbols.lookup(&name).copied() {
            if symbol.ty == Ty::Kernel {
                return self.type_of_application(call);
            }
            return Err(syn::Error::new(
                call.func.span(),
                format!(
                    "`{name}` is a `{}`, and only a kernel is applied\n\
                     \n\
                     note: a kernel is a parameter typed `impl Fn(f32, f32) -> f32`, applied \
                     at two coordinates, `{name}(x, y)` (Phase D-a of {PLAN})",
                    self.items.name_of(symbol.ty)
                ),
            ));
        }
        let items = self.items;
        if let Some(signature) = items.fns.get(&name) {
            if signature.contracted {
                return Err(syn::Error::new(
                    call.func.span(),
                    "a contracted entry must be applied at its host boundary",
                ));
            }
            return self.type_of_item_call(call, signature);
        }
        if let Some(number) = items.def.number_id(&call.func) {
            return self.type_of_naming(call, number);
        }
        if name == *RETIRED_PROJECTION {
            return Err(syn::Error::new(
                call.func.span(),
                "`DZ` is no longer a coordinate: a lattice has two axes, X and Y",
            ));
        }
        if Projection::from_name(&name).is_some() {
            // The parser keeps a projection's name a call at any arity but one.
            let arity = Arity {
                want: 1,
                got: call.args.len(),
            };
            return Err(arity_mismatch(call.func.span(), &name, arity));
        }
        Err(syn::Error::new(
            call.func.span(),
            format!(
                "cannot find a function `{name}` in this `kernel!` block\n\
                 note: a body calls the block's functions and the projections \
                 V, DX, DY, DXX, DXY, DYY\n\
                 note: a function from the enclosing Rust scope is not captured"
            ),
        ))
    }

    /// `k(x, y)`: a kernel applied at two `f32` coordinates, which is the
    /// kernel's value there, an `f32` — contramap (§1.2), `k.at(x, y)`.
    ///
    /// Applying a kernel borrows it (`Fn::call` takes `&self`), so a body
    /// applies one as often as it likes — but not once it has passed it on,
    /// which moved it (E0382), nor while an argument passes it on, which
    /// rustc refuses as a move out of the borrowed callee.
    fn type_of_application(&mut self, call: &CallExpr) -> syn::Result<Ty> {
        let name = Name::of(&call.func);
        self.refuse_a_moved_kernel(&call.func, "applied")?;
        let [x, y] = call.args.as_slice() else {
            let arity = Arity {
                want: 2,
                got: call.args.len(),
            };
            return Err(syn::Error::new(
                call.func.span(),
                format!(
                    "the kernel `{name}` is applied at the two coordinates, `{name}(x, y)`, and \
                     {} {} supplied",
                    arity.got,
                    arity.supplied_verb(),
                ),
            ));
        };
        let what = "a kernel is applied at two `f32` coordinates";
        self.expect(x, Ty::F32, what)?;
        self.expect(y, Ty::F32, what)?;
        self.refuse_a_moved_kernel(&call.func, "applied")?;
        Ok(Ty::F32)
    }

    /// A kernel passed on to a helper's kernel-typed parameter: by name, and
    /// moved, as rustc moves an `impl Fn` it passes — so at most once on a
    /// path, not after it was moved on that path, and not from inside a
    /// fold's body, a closure `.map` calls again (E0507).
    fn pass_a_kernel(&mut self, arg: &Expr, what: &str) -> syn::Result<()> {
        if let Expr::Literal(lit) = arg {
            lit.f32_value()?;
            return Ok(());
        }
        let found = self.type_of(arg)?;
        if found != Ty::Kernel {
            return Err(syn::Error::new(
                arg.span(),
                format!(
                    "mismatched types: expected `{}`, found `{}`\n\
                     \n\
                     note: {what}",
                    Ty::Kernel.name(),
                    self.items.name_of(found)
                ),
            ));
        }
        let Some(name) = arg.named() else {
            return Err(syn::Error::new(
                arg.span(),
                format!(
                    "a kernel computed by an expression, where a kernel is passed by name\n\
                     \n\
                     note: a kernel is a parameter, passed on by its name (Phase D-a of {PLAN})"
                ),
            ));
        };
        self.refuse_a_moved_kernel(name, "passed on")?;
        if self.folds_open > 0 {
            return Err(syn::Error::new(
                name.span(),
                format!(
                    "the kernel `{name}` passed on inside a fold's body\n\
                     \n\
                     note: passing an `impl Fn` moves it, and a fold's body is a closure `.map` \
                     calls once per index, which cannot move what it captured (rustc's E0507)\n\
                     help: apply it in the fold's body, `{name}(x, y)`, or pass it to a helper \
                     whose fold applies it"
                ),
            ));
        }
        self.moved.insert(Name::of(name), name.span());
        Ok(())
    }

    /// Refuse a use of the kernel `name` after it was passed on: rustc's
    /// E0382, which a block of the language is held to because it is Rust.
    fn refuse_a_moved_kernel(&self, name: &Ident, use_: &str) -> syn::Result<()> {
        let Some(moved) = self.moved.get(&Name::of(name)) else {
            return Ok(());
        };
        let mut err = syn::Error::new(
            name.span(),
            format!(
                "the kernel `{name}` {use_} after it was passed on\n\
                 \n\
                 note: a kernel-typed parameter is an `impl Fn`, which moves when it is passed, \
                 so nothing uses it after (rustc's E0382)\n\
                 help: pass it to one helper, and apply it there as often as it is needed"
            ),
        );
        err.combine(syn::Error::new(
            *moved,
            format!("`{name}` was passed on here"),
        ));
        Err(err)
    }

    /// All calls within the block use the declared signature. Visibility
    /// controls which bodies can name coordinates and get host wrappers.
    fn type_of_item_call(&mut self, call: &CallExpr, signature: &Signature) -> syn::Result<Ty> {
        let name = Name::of(&call.func);
        if call.args.len() != signature.params.len() {
            let arity = Arity {
                want: signature.params.len(),
                got: call.args.len(),
            };
            return Err(arity_mismatch(call.func.span(), &name, arity));
        }
        for (position, (arg, &want)) in call.args.iter().zip(&signature.params).enumerate() {
            let what = format!(
                "parameter {} of `{name}` is a `{}`",
                position + 1,
                self.items.name_of(want)
            );
            if want == Ty::Usize {
                self.check_count_names(arg)?;
                self.range_scope().argument(arg)?;
                continue;
            }
            if want == Ty::Kernel {
                self.pass_a_kernel(arg, &what)?;
                continue;
            }
            self.expect(arg, want, &what)?;
        }
        Ok(signature.ret)
    }

    /// Analyze a block expression in a scope of its own.
    fn type_of_block(
        &mut self,
        block: &BlockExpr,
        expected: Option<Wanted<'_>>,
    ) -> syn::Result<Ty> {
        self.symbols.push_scope();
        let analyzed = self.type_of_block_contents(block, expected);
        self.symbols.pop_scope();
        analyzed
    }

    /// `with (u, v) { body }` or `with p { body }`: lexical ambient-coordinate
    /// scoping over `(X, Y)`.
    ///
    /// Coordinates are checked in the enclosing scope (requiring either two
    /// `f32`s or a 2-`f32`-field record declared in this block), then `body` is
    /// checked as a block returning its value type. Kernel move tracking
    /// (`self.moved`) flows sequentially from `coords` into `body` and out.
    ///
    /// Refused in `Role::Helper` to preserve the language invariant that
    /// ambient coordinates `X` and `Y` belong only to entries (`pub fn`).
    fn type_of_with(
        &mut self,
        with_expr: &WithExpr,
        expected: Option<Wanted<'_>>,
    ) -> syn::Result<Ty> {
        if self.role == Role::Helper {
            return Err(syn::Error::new(
                with_expr.span,
                "`with` in a helper\n\
                 \n\
                 note: ambient coordinates `X` and `Y` appear only in an entry (a `pub fn`); \
                 a helper is a function of its arguments\n\
                 help: move `with` into an entry, or make this function a `pub fn` entry",
            ));
        }
        match &with_expr.coords {
            WithCoords::Pair(u, v) => {
                let what = "`with` coordinates must be `f32`s";
                self.expect(u, Ty::F32, what)?;
                self.expect(v, Ty::F32, what)?;
            }
            WithCoords::Record(expr) => {
                let found = self.type_of(expr)?;
                match found {
                    Ty::Record(id) => {
                        let record = self.items.def.record(id);
                        if record.fields.len() != 2 {
                            return Err(syn::Error::new(
                                expr.span(),
                                format!(
                                    "`with` expects a 2-field record, but `{}` has {} field{}\n\
                                     \n\
                                     note: field 0 binds `X` and field 1 binds `Y`",
                                    record.name,
                                    record.fields.len(),
                                    if record.fields.len() == 1 { "" } else { "s" },
                                ),
                            ));
                        }
                        for field in &record.fields {
                            if let ty @ Ty::Enum(_) = self.field_type(field) {
                                return Err(syn::Error::new(
                                    expr.span(),
                                    format!(
                                        "`with` binds a coordinate to each field, and `{}.{}` is \
                                         a `{}`",
                                        record.name,
                                        field.name,
                                        self.items.name_of(ty)
                                    ),
                                ));
                            }
                        }
                    }
                    Ty::Kernel => {
                        return Err(Self::kernel_is_not_a_value(
                            expr.span(),
                            "`with` expects a coordinate pair `(u, v)` or a 2-field record",
                        ));
                    }
                    other => {
                        return Err(syn::Error::new(
                            expr.span(),
                            format!(
                                "mismatched types: `with` expects a coordinate pair `(u, v)` or a \
                                 2-field record, found `{}`\n\
                                 \n\
                                 help: pass two `f32` coordinates as `with (u, v) {{ ... }}`, or a \
                                 2-field record declared in this `kernel!` block",
                                self.items.name_of(other),
                            ),
                        ));
                    }
                }
            }
        }
        let ty = self.type_of_block(&with_expr.body, expected)?;
        if ty == Ty::Kernel {
            return Err(Self::kernel_is_not_a_value(
                with_expr.body.span,
                "the body of `with`",
            ));
        }
        Ok(ty)
    }

    /// A block's statements in order, then its value, in the scope
    /// [`Self::type_of_block`] opened.
    fn type_of_block_contents(
        &mut self,
        block: &BlockExpr,
        expected: Option<Wanted<'_>>,
    ) -> syn::Result<Ty> {
        for stmt in &block.stmts {
            match stmt {
                Stmt::Let(lets) => self.analyze_let(lets)?,
                Stmt::Expr(expr) => match self.type_of(expr)? {
                    Ty::Kernel => {
                        return Err(Self::kernel_is_not_a_value(expr.span(), "a statement"));
                    }
                    Ty::Record(_)
                    | Ty::Number(_)
                    | Ty::Enum(_)
                    | Ty::Field(_)
                    | Ty::F32
                    | Ty::U32
                    | Ty::Bool
                    | Ty::Usize => {}
                },
            }
        }
        match &block.expr {
            Some(expr) => match expected {
                Some((ty, what)) => self.expect(expr, ty, what),
                None => self.type_of(expr),
            },
            None => Err(syn::Error::new(
                block.span,
                "a block with no final expression has no value\n\
                 \n\
                 note: a kernel body is an expression; the last statement of a block, \
                 without its `;`, is the block's value",
            )),
        }
    }

    /// `let a = e;` or `let (a, b) = (e1, e2);`: every expression is typed
    /// where the statement stands, before any of its names binds — `let (a,
    /// b) = (b, a);` swaps, as it does in Rust, and `let a = a + 1.0;` sees
    /// the old `a` — and then each name is bound to its expression's type.
    fn analyze_let(&mut self, lets: &[LetStmt]) -> syn::Result<()> {
        let mut found = Vec::with_capacity(lets.len());
        for let_stmt in lets {
            if let (None, Expr::Literal(lit), Some((_, Ty::Field(_) | Ty::U32))) =
                (&let_stmt.ty, &let_stmt.init, self.declared)
            {
                let index = self.literals.len();
                self.refuse_shadowing_an_item(&let_stmt.name, "`let`")?;
                self.literals.push((lit.clone(), Default::default()));
                found.push(Symbol {
                    kind: SymbolKind::Literal(index),
                    ty: Ty::F32,
                });
                continue;
            }
            found.push(Symbol {
                kind: SymbolKind::Local,
                ty: self.let_type(let_stmt)?,
            });
        }
        for (let_stmt, symbol) in lets.iter().zip(found) {
            self.symbols.bind(Name::of(&let_stmt.name), symbol);
        }
        Ok(())
    }

    /// The type a `let` binds its name to, its initializer checked against
    /// its annotation if it has one.
    fn let_type(&mut self, let_stmt: &LetStmt) -> syn::Result<Ty> {
        self.refuse_shadowing_an_item(&let_stmt.name, "`let`")?;

        // The initializer is analyzed before the binding exists, so it sees
        // whatever the name meant before: `let a = a + 1.0;`.
        let found = match &let_stmt.ty {
            None => match self.type_of(&let_stmt.init)? {
                Ty::Kernel => {
                    return Err(Self::kernel_is_not_a_value(let_stmt.init.span(), "a `let`"));
                }
                value => value,
            },
            Some(annotation) if FunctionType::of(annotation) != FunctionType::NotOne => {
                return Err(syn::Error::new_spanned(
                    annotation,
                    format!(
                        "a `let` of a function\n\
                         \n\
                         note: a kernel is a parameter, applied by name, `k(x, y)`; a `let` binds \
                         an `f32`, a `bool` or a record (Phase D-a of {PLAN})"
                    ),
                ));
            }
            Some(annotation) => {
                let want = match self.items.declared(annotation) {
                    Some(named @ (Ty::Record(_) | Ty::Number(_) | Ty::Enum(_) | Ty::Field(_))) => {
                        named
                    }
                    _ => Ty::of_a_value(annotation, "a `let` in a kernel body is")?,
                };
                self.expect(
                    &let_stmt.init,
                    want,
                    &format!(
                        "`{}` is declared as a `{}`",
                        let_stmt.name,
                        self.items.name_of(want)
                    ),
                )?
            }
        };
        Ok(found)
    }

    /// Type `expr`, and refuse it unless it is `want`, saying what `what`
    /// needed. Every position of the language that needs one type goes
    /// through here, so a type error reads the same everywhere.
    fn expect(&mut self, expr: &Expr, want: Ty, what: &str) -> syn::Result<Ty> {
        if let Ty::Number(id) = want
            && let Some(known) = self.known_number(expr, id, what)?
        {
            return Ok(known);
        }
        if matches!(want, Ty::F32 | Ty::Field(_) | Ty::U32 | Ty::Number(_)) {
            match expr {
                Expr::Ident(name) => {
                    if let Some(Symbol {
                        kind: SymbolKind::Literal(i),
                        ..
                    }) = self.symbols.lookup(&Name::of(name))
                    {
                        self.constrain_literal(*i, want)?;
                    }
                }
                Expr::Literal(lit) => return self.lift_literal(lit, want),
                Expr::Binary(b)
                    if want == Ty::U32 && matches!(b.op, BinaryOp::BitOr | BinaryOp::BitAnd) =>
                {
                    self.expect(&b.lhs, want, what)?;
                    return self.expect(&b.rhs, want, what);
                }
                Expr::Paren(inner) => return self.expect(inner, want, what),
                Expr::Block(block) => return self.type_of_block(block, Some((want, what))),
                Expr::With(with_expr) => return self.type_of_with(with_expr, Some((want, what))),
                Expr::If(choice) => return self.type_of_if(choice, Some((want, what))),
                Expr::Match(choice) => return self.type_of_match(choice, Some((want, what))),
                Expr::MethodCall(call) if call.method == Method::Op(OpKind::If) => {
                    self.expect(&call.receiver, Ty::Bool, "selection requires a mask")?;
                    for arg in &call.args {
                        self.expect(arg, want, what)?;
                    }
                    return Ok(want);
                }
                _ => {}
            }
        }
        let found = self.type_of(expr)?;
        // A number type reads as the `f32` it is. The other way is a choice the
        // program makes: `Pulse::clamp(e)`, or `Height(e)`.
        if found == want || (want == Ty::F32 && matches!(found, Ty::Number(_))) {
            return Ok(want);
        }
        if found == Ty::Kernel {
            return Err(Self::kernel_is_not_a_value(expr.span(), what));
        }
        let want_name = self.items.name_of(want);
        let help = match want {
            _ if matches!(found, Ty::Enum(_)) => {
                "\nhelp: a `match` gives each variant its value".to_string()
            }
            Ty::Enum(id) => {
                let first = &self.items.def.enumeration(id).variants[0].name;
                format!("\nhelp: name one of its variants, as in `{want_name}::{first}`")
            }
            Ty::Number(_) if found != Ty::F32 && !matches!(found, Ty::Number(_)) => String::new(),
            Ty::Number(id)
                if self
                    .known
                    .ranges
                    .contains_key(&Name::of(&self.items.def.number(id).name)) =>
            {
                format!("\nhelp: `{want_name}::clamp(…)` holds an `f32` to its range")
            }
            Ty::Number(_) => format!("\nhelp: `{want_name}(…)` makes one from an `f32`"),
            _ => String::new(),
        };
        Err(syn::Error::new(
            expr.span(),
            format!(
                "mismatched types: expected `{want_name}`, found `{}`\n\
                 \n\
                 note: {what}{help}",
                self.items.name_of(found)
            ),
        ))
    }

    /// A kernel where a value is expected — in arithmetic, a comparison, a
    /// method's operand, a fold's body, a `let`, an `if`'s arm, a return, a
    /// statement: `where_` says which. A kernel is applied, or passed on.
    fn kernel_is_not_a_value(span: Span, where_: &str) -> syn::Error {
        syn::Error::new(
            span,
            format!(
                "a kernel where a value is expected\n\
                 \n\
                 note: {where_}\n\
                 note: a kernel is a function of the two coordinates, and is not a value: a \
                 body applies it, `k(x, y)` — its value at `(x, y)`, an `f32` — or passes it by \
                 name to a helper's kernel-typed parameter (Phase D-a of {PLAN})\n\
                 help: `k(X, Y)` is its value at the sample"
            ),
        )
    }
}

/// A `usize` where a value is expected. A `usize` — a fold's index, a
/// `usize` const or an entry count parameter — is a value only as `i as f32`:
/// nothing in the language computes with one, because there is nothing to
/// index (plan §1.6).
pub(super) fn a_count_is_not_a_value(name: &Ident) -> syn::Error {
    syn::Error::new(
        name.span(),
        format!(
            "mismatched types: `{name}` is a `usize`, where a value is expected\n\
             \n\
             note: a `usize` (a fold's index, a `usize` const or an entry count parameter) \
             becomes a value by an explicit conversion, `{name} as f32`, and by nothing else: \
             there is no arithmetic on a `usize`, no comparison of one, and no table to index \
             (§1.6 of {PLAN})\n\
             help: write `{name} as f32`"
        ),
    )
}
