//! The one walk from an entry's AST to a term at a [`Site`]: bindings in
//! scope, calls inlined, `const`s folded, each fold one `Reduce`.

use super::{FoldBound, Site};
use crate::frontend::ast::{
    BinaryOp, BlockExpr, Callable, CastExpr, Expr, FieldExpr, FnItem, FoldExpr, LibraryMethod,
    MatchExpr, Method, MethodCallExpr, Name, Pattern, ProjectExpr, Projection, RecordExpr,
    RecordId, Reduction, Role, Scopes, Stmt, UnaryOp, VariantExpr, WithCoords, WithExpr, same_name,
};
use crate::frontend::sema::{
    AnalyzedKernel, ConstValue, Count, Parameter, RangeScope, Scalar, folds_nested_too_deep,
    range_bounds,
};
use crate::ir::arena::{Admits, Axis, KERNEL_BINDER_CAPACITY};
use crate::ir::{Monoid, OpKind};
use std::collections::HashMap;
use std::rc::Rc;
use syn::Ident;

/// Why a method's operands are all there: [`Method::resolve`] admits a name
/// only at the arity it takes.
const RESOLVED_AT_ITS_ARITY: &str = "`Method::resolve` admits a method only at its arity";

impl Projection {
    /// The axes the projection differentiates along, innermost first: `DXY`
    /// is `∂/∂Y` of `∂e/∂X`, as `Kernel`'s `e.dx().dy()` is.
    fn axes(self) -> &'static [Axis] {
        match self {
            Self::Value => &[],
            Self::Dx => &[Axis::X],
            Self::Dy => &[Axis::Y],
            Self::Dxx => &[Axis::X, Axis::X],
            Self::Dxy => &[Axis::X, Axis::Y],
            Self::Dyy => &[Axis::Y, Axis::Y],
        }
    }
}

/// A name in scope while a body is lowered.
#[derive(Debug, Clone)]
enum Binding<T, A> {
    Value(Value<T>),
    /// A fold's index, a `usize`: its placeholder `Var` while the fold's
    /// body is built. A body reads it only as `i as f32`.
    Count(T),
    /// A kernel: an entry's kernel-typed parameter, admitted, or a helper's
    /// bound to the one passed to it. It has no node of its own either; each
    /// application builds one.
    Kernel(A),
}

/// A product is an ordered set of handles into the same site.
#[derive(Debug, Clone)]
pub(crate) enum Value<T> {
    Term(T),
    Record(RecordId, Rc<[T]>),
}

impl<T: Clone> Value<T> {
    pub(crate) fn term(self) -> T {
        let Self::Term(term) = self else {
            unreachable!("sema requires one term in a scalar position");
        };
        term
    }

    pub(crate) fn terms(&self) -> &[T] {
        match self {
            Self::Term(term) => core::slice::from_ref(term),
            Self::Record(_, fields) => fields,
        }
    }

    pub(crate) fn map<U>(self, mut f: impl FnMut(T) -> U) -> Value<U> {
        match self {
            Self::Term(term) => Value::Term(f(term)),
            Self::Record(id, fields) => Value::Record(id, fields.iter().cloned().map(f).collect()),
        }
    }

    fn zip(self, other: Self, mut f: impl FnMut(T, T) -> T) -> Self {
        match (self, other) {
            (Self::Term(a), Self::Term(b)) => Self::Term(f(a, b)),
            (Self::Record(id, a), Self::Record(other_id, b)) => {
                assert_eq!(id, other_id, "sema checks the nominal type of each arm");
                assert_eq!(a.len(), b.len(), "each record supplies every field");
                let fields = a
                    .iter()
                    .cloned()
                    .zip(b.iter().cloned())
                    .map(|(a, b)| f(a, b));
                Self::Record(id, fields.collect())
            }
            _ => unreachable!("sema requires both arms to have the same type"),
        }
    }
}

/// The monoid a fold's spelling names.
fn monoid(reduction: Reduction) -> Monoid {
    match reduction {
        Reduction::Sum => Monoid::SUM,
        Reduction::Product => Monoid::PRODUCT,
        Reduction::Min => Monoid::MIN,
        Reduction::Max => Monoid::MAX,
        Reduction::Any => Monoid::ANY,
        Reduction::All => Monoid::ALL,
    }
}

/// Lower an entry's body at `site`, inlining the block's calls and folding
/// its `const`s. Its uniform parameters are declared first, in
/// [`AnalyzedKernel::parameters`]' order, then its kernel-typed parameters
/// are admitted, in [`Callable::kernel_parameters`]' — each
/// argument's uniforms after the entry's own, in the argument's order.
/// Children are lowered first so that a parent's operands always exist.
///
/// # Errors
///
/// When the body has a construct lowering cannot express there.
pub(crate) fn lower_entry<S: Site>(
    entry: Callable<'_>,
    analyzed: &AnalyzedKernel,
    site: &mut S,
) -> syn::Result<Value<S::Term>> {
    lower_with(entry, analyzed, site, |site, name, admits| {
        site.uniform(Scalar::Param(name.clone(), admits))
    })
}

/// Choose how scalar formals are bound before walking the same typed body.
pub(crate) fn lower_with<S: Site>(
    entry: Callable<'_>,
    analyzed: &AnalyzedKernel,
    site: &mut S,
    scalar: impl Fn(&mut S, &Ident, Admits) -> S::Term,
) -> syn::Result<Value<S::Term>> {
    let functions = analyzed
        .def
        .fns()
        .iter()
        .map(|f| (Name::of(&f.name), f))
        .collect();
    let mut locals = Scopes::default();
    for parameter in analyzed.parameters(entry.params) {
        let (name, binding) = match parameter {
            Parameter::Scalar(name, admits) => (
                name,
                Binding::Value(Value::Term(scalar(site, name, admits))),
            ),
            Parameter::Count(name) => (
                name,
                Binding::Count(site.uniform(Scalar::Count(name.clone()))),
            ),
            Parameter::Record { name, id, fields } => {
                let uniforms = fields
                    .iter()
                    .map(|field| {
                        let admits = analyzed.admits(&field.ty);
                        site.uniform(Scalar::Field(name.clone(), field.name.clone(), admits))
                    })
                    .collect();
                (name, Binding::Value(Value::Record(id, uniforms)))
            }
        };
        locals.bind(Name::of(name), binding);
    }
    for name in entry.kernel_parameters() {
        let argument = site.kernel_parameter(name)?;
        locals.bind(Name::of(name), Binding::Kernel(argument));
    }
    let mut lowering = Lowering {
        program: Program {
            analyzed,
            functions,
        },
        frame: Frame {
            role: entry.role,
            locals,
        },
        site,
        open_folds: 0,
        coords: None,
    };
    lowering.value(entry.body)
}

/// The block's items: what every body can name besides its own scope.
struct Program<'a> {
    /// The block, analyzed: its records and its `const`s' values.
    analyzed: &'a AnalyzedKernel,
    functions: HashMap<Name, &'a FnItem>,
}

/// The function being lowered: the bindings
/// in scope — its parameters in the function's own scope, then the
/// `let`-bound locals and fold indices of the blocks being walked (one scope
/// per block, and one per fold body, with Rust's lexical scoping). An
/// entry's parameters are bound to their uniforms and admitted arguments; an
/// inlined helper's, to its argument nodes and the kernels passed to it.
struct Frame<S: Site> {
    role: Role,
    locals: Scopes<Binding<S::Term, S::Argument>>,
}

/// State threaded through the AST → term walk.
struct Lowering<'a, S: Site> {
    program: Program<'a>,
    frame: Frame<S>,
    site: &'a mut S,
    /// How many folds' bodies are being built, across inlined helpers too:
    /// the depth that picks the next one's placeholder.
    open_folds: usize,
    /// Lexical ambient coordinates bound by an enclosing `with` expression.
    /// `None` resolves `X`/`Y` via `site.coordinate(axis)`. Lives on `Lowering`
    /// rather than `Frame` so calling another `pub fn` entry inside `with`
    /// inherits the active coordinates.
    coords: Option<[S::Term; 2]>,
}

impl<S: Site> Lowering<'_, S> {
    fn lower(&mut self, expr: &Expr) -> syn::Result<S::Term> {
        Ok(self.value(expr)?.term())
    }

    fn value(&mut self, expr: &Expr) -> syn::Result<Value<S::Term>> {
        match expr {
            Expr::Ident(name) => self.resolve(name),

            Expr::Literal(lit) => {
                use crate::frontend::ast::LiteralLift;
                if let Some(lift) = lit.lift.get() {
                    let word = match lift {
                        LiteralLift::Field(ty) => {
                            return self.site.field_literal(ty, lit).map(Value::Term);
                        }
                        LiteralLift::Word(word) => *word,
                    };
                    // Each half is exactly representable by a scalar literal.
                    let lo = self.site.constant((word & 0xffff) as f32);
                    let low = self.site.unary(OpKind::TruncToInt, lo);
                    if word <= 0xffff {
                        return Ok(Value::Term(low));
                    }
                    let hi = self.site.constant((word >> 16) as f32);
                    let high = self.site.unary(OpKind::TruncToInt, hi);
                    let shift = self.site.constant(16.);
                    let shifted = self.site.binary(OpKind::Shl, [high, shift]);
                    return Ok(Value::Term(self.site.binary(OpKind::BitOr, [shifted, low])));
                }
                let value = lit
                    .f32_value()
                    .expect("sema refuses a literal that is no `f32`");
                Ok(Value::Term(self.site.constant(value)))
            }

            Expr::Binary(binary) => {
                let lhs = self.lower(&binary.lhs)?;
                let rhs = self.lower(&binary.rhs)?;

                let op = match binary.op {
                    BinaryOp::Add => OpKind::Add,
                    BinaryOp::Sub => OpKind::Sub,
                    BinaryOp::Mul => OpKind::Mul,
                    BinaryOp::Div => OpKind::Div,
                    BinaryOp::Lt => OpKind::Lt,
                    BinaryOp::Le => OpKind::Le,
                    BinaryOp::Gt => OpKind::Gt,
                    BinaryOp::Ge => OpKind::Ge,
                    BinaryOp::Eq => OpKind::Eq,
                    BinaryOp::Ne => OpKind::Ne,
                    // A `bool` is a canonical mask lane — all-ones or all-zero
                    // — so bitwise AND/OR is logical AND/OR exactly. `sema`
                    // requires a pair of masks or a pair of words.
                    BinaryOp::BitAnd => OpKind::BitAnd,
                    BinaryOp::BitOr => OpKind::BitOr,
                    BinaryOp::Shl => OpKind::Shl,
                };

                Ok(Value::Term(self.site.binary(op, [lhs, rhs])))
            }

            Expr::Unary(unary) => {
                let operand = self.lower(&unary.operand)?;
                let op = match unary.op {
                    UnaryOp::Neg => OpKind::Neg,
                };
                Ok(Value::Term(self.site.unary(op, operand)))
            }

            Expr::MethodCall(call) => self.lower_method_call(call),

            Expr::Project(project) => self.lower_projection(project).map(Value::Term),

            // A name in scope is resolved first, as `sema` resolves it: a
            // kernel is applied, and any other binding is not a function.
            // Then a helper is inlined.
            Expr::Call(call) => {
                let func = Name::of(&call.func);
                if let Some(binding) = self.frame.locals.lookup(&func) {
                    // A literal lifted into a function ignores both coordinates.
                    if let Binding::Value(constant) = binding {
                        return Ok(constant.clone());
                    }
                    let Binding::Kernel(kernel) = binding else {
                        unreachable!("sema refuses applying a name that is not a kernel");
                    };
                    let kernel = kernel.clone();
                    return self.apply(kernel, &call.args).map(Value::Term);
                }
                // A number type's name is not on the value it names.
                if self.program.analyzed.def.number_id(&call.func).is_some() {
                    return self.lower(&call.args[0]).map(Value::Term);
                }
                let callee = self.program.functions.get(&func).copied().expect(
                    "`sema` refuses a call to anything but a kernel, a block function or a projection",
                );
                self.inline(callee, &call.args)
            }

            Expr::If(choice) => {
                let cond = self.lower(&choice.cond)?;
                let then = self.lower_block(&choice.then_branch)?;
                let otherwise = self.value(&choice.else_branch)?;
                Ok(self.select(cond, then, otherwise))
            }

            Expr::Variant(variant) => {
                let index = self.variant_index(variant);
                Ok(Value::Term(self.site.constant(index)))
            }

            Expr::Match(choice) => self.lower_match(choice),

            Expr::Fold(fold) => self.lower_fold(fold).map(Value::Term),

            Expr::Cast(cast) => self.lower_cast(cast).map(Value::Term),

            Expr::Clamp(clamp) => {
                let x = self.lower(&clamp.operand)?;
                let bounds = self.program.analyzed.ranges[&Name::of(&clamp.number)];
                let bounds = bounds.map(|bound| self.site.constant(bound));
                Ok(Value::Term(self.site.clamp(x, bounds)))
            }

            Expr::Record(record) => self.lower_record(record),

            Expr::Field(field) => self.lower_field(field).map(Value::Term),

            Expr::Paren(inner) => self.value(inner),

            Expr::Block(block) => self.lower_block(block),

            Expr::With(with_expr) => self.lower_with_expr(with_expr),
        }
    }

    /// What a variant's lane holds: its place in its enum's declaration.
    fn variant_index(&self, path: &VariantExpr) -> f32 {
        let def = &self.program.analyzed.def;
        let id = def.enum_id(&path.of).expect("sema resolves every variant");
        let index = def.enumeration(id).variant_index(&path.variant);
        let index = index.expect("sema resolves every variant");
        // Exact: the parser bounds how many an enum has.
        index as f32
    }

    /// A `match` is a chain of choices, one for each arm but the last: `sema`
    /// checked that the arms cover the enum, so the last is what is left.
    fn lower_match(&mut self, choice: &MatchExpr) -> syn::Result<Value<S::Term>> {
        let which = self.lower(&choice.scrutinee)?;
        let mut arms = Vec::with_capacity(choice.arms.len());
        for arm in &choice.arms {
            arms.push((&arm.pattern, self.value(&arm.body)?));
        }
        let (_, mut chosen) = arms.pop().expect("sema refuses a `match` with no arms");
        for (pattern, value) in arms.into_iter().rev() {
            let Pattern::Variants(named) = pattern else {
                unreachable!("sema refuses an arm after `_`");
            };
            let mut mask = None;
            for path in named {
                let index = self.variant_index(path);
                let index = self.site.constant(index);
                let is_it = self.site.binary(OpKind::Eq, [which.clone(), index]);
                mask = Some(match mask {
                    None => is_it,
                    Some(others) => self.site.binary(OpKind::BitOr, [others, is_it]),
                });
            }
            let mask = mask.expect("a pattern names a variant");
            chosen = self.select(mask, value, chosen);
        }
        Ok(chosen)
    }

    /// `k(x, y)`: the kernel `k` applied at the coordinates, which are
    /// lowered first, in order — contramap (§1.2).
    fn apply(&mut self, kernel: S::Argument, args: &[Expr]) -> syn::Result<S::Term> {
        let [x, y] = args else {
            unreachable!("sema refuses a kernel applied at other than two coordinates");
        };
        let x = self.lower(x)?;
        let y = self.lower(y)?;
        Ok(self.site.apply(kernel, [x, y]))
    }

    /// `⊕_{i ∈ [lo, hi)} body` as one `Reduce` over its [`crate::ir::Fold`]: a
    /// known range, or one whose ends are value counts.
    ///
    /// The body is built against the fold's index, a placeholder, and the
    /// fold is closed after it, by the IR's one definition of how a binder
    /// is chosen and a placeholder renamed ([`crate::ir::arena::ExprArena::close_over`]),
    /// which `Kernel`'s folds are built through too.
    fn lower_fold(&mut self, fold: &FoldExpr) -> syn::Result<S::Term> {
        let scope = RangeScope {
            consts: &self.program.analyzed.consts,
        };
        let counts = range_bounds(&fold.range, scope)?;
        let bound = |count: Count| -> syn::Result<FoldBound<S::Term>> {
            match count {
                Count::Known(value) => Ok(FoldBound::Known(value)),
                Count::Name(name) => self.count_term(&name).map(FoldBound::Value),
            }
        };
        let [lo, hi] = counts;
        let bounds = [bound(lo)?, bound(hi)?];
        // One placeholder per fold open at once, the `n`th for `n` open, so a
        // nested fold's rename never reaches its enclosing fold's index. No
        // more open than a collapsed kernel has binders: the refusal names the depth,
        // where running out of placeholders would name nothing the author
        // wrote.
        if self.open_folds >= KERNEL_BINDER_CAPACITY {
            return Err(folds_nested_too_deep(fold.span));
        }
        let index = self
            .site
            .open_fold(self.open_folds, monoid(fold.reduction), bounds);
        self.frame.locals.push_scope();
        self.frame
            .locals
            .bind(Name::of(&fold.binder), Binding::Count(index));
        self.open_folds += 1;
        let body = self.lower(&fold.body);
        self.open_folds -= 1;
        self.frame.locals.pop_scope();
        Ok(self.site.close_fold(body?))
    }

    fn count_term(&self, name: &Ident) -> syn::Result<S::Term> {
        match self.frame.locals.lookup(&Name::of(name)) {
            Some(Binding::Count(term)) => Ok(term.clone()),
            _ => Err(syn::Error::new(
                name.span(),
                format!("`{name}` is not bound as a count"),
            )),
        }
    }

    /// `i as f32`. A fold's index is an `f32` lane already, so its
    /// conversion is its binder's `Var`; a `usize` const is its value's
    /// `f32`, rounded as Rust's `as` rounds it.
    fn lower_cast(&mut self, cast: &CastExpr) -> syn::Result<S::Term> {
        let name = cast
            .named()
            .expect("sema refuses an `as f32` of anything but a name");
        if let Some(binding) = self.frame.locals.lookup(&Name::of(name)) {
            let Binding::Count(index) = binding else {
                unreachable!("sema refuses `{name} as f32` where `{name}` is no `usize`");
            };
            return Ok(index.clone());
        }
        let Some(&ConstValue::Usize(count)) = self.program.analyzed.consts.get(&Name::of(name))
        else {
            unreachable!("sema refuses `{name} as f32` where `{name}` is no `usize`");
        };
        Ok(self.site.constant(count as f32))
    }

    fn lower_record(&mut self, literal: &RecordExpr) -> syn::Result<Value<S::Term>> {
        let def = &self.program.analyzed.def;
        let id = def
            .record_id(&literal.name)
            .expect("sema resolves every record");
        let fields = def
            .record(id)
            .fields
            .iter()
            .map(|field| {
                let (_, init) = literal
                    .fields
                    .iter()
                    .find(|(name, _)| same_name(name, &field.name))
                    .expect("sema checks every field is initialized once");
                self.lower(init)
            })
            .collect::<syn::Result<_>>()?;
        Ok(Value::Record(id, fields))
    }

    fn lower_field(&mut self, field: &FieldExpr) -> syn::Result<S::Term> {
        let Value::Record(id, fields) = self.value(&field.base)? else {
            unreachable!("sema checks the base of every field projection");
        };
        let index = self
            .program
            .analyzed
            .def
            .record(id)
            .field_index(&field.member)
            .expect("sema checks that the record has this field");
        Ok(fields[index].clone())
    }

    /// Both `if` and `.select` distribute the same mask over the chosen fields.
    fn select(&mut self, mask: S::Term, yes: Value<S::Term>, no: Value<S::Term>) -> Value<S::Term> {
        yes.zip(no, |a, b| {
            self.site.ternary(OpKind::If, [mask.clone(), a, b])
        })
    }

    /// The kernel binding `expr` names, if it names one: a kernel is only
    /// ever passed by name (`sema` refuses anything else).
    fn kernel_named(&self, expr: &Expr) -> Option<S::Argument> {
        match self.frame.locals.lookup(&Name::of(expr.named()?))? {
            Binding::Kernel(kernel) => Some(kernel.clone()),
            Binding::Value(_) | Binding::Count(_) => None,
        }
    }

    fn lower_method_call(&mut self, call: &MethodCallExpr) -> syn::Result<Value<S::Term>> {
        let receiver = self.value(&call.receiver)?;
        let mut args = call.args.iter();
        let mut operand = || args.next().expect(RESOLVED_AT_ITS_ARITY);
        Ok(match call.method {
            Method::Clone => receiver,
            Method::At => {
                let at = [self.lower(operand())?, self.lower(operand())?];
                receiver.map(|field| self.site.warp(field, at.clone()))
            }
            Method::Op(OpKind::If) => {
                let yes = self.value(operand())?;
                let no = self.value(operand())?;
                self.select(receiver.term(), yes, no)
            }
            // Primitive ops: one `OpKind` per (name, arity), read from the
            // single table `OpKind::from_method_call` resolves against.
            Method::Op(op) => {
                let a = receiver.term();
                Value::Term(match call.args.len() {
                    0 => self.site.unary(op, a),
                    1 => {
                        let b = self.lower(operand())?;
                        self.site.binary(op, [a, b])
                    }
                    2 => {
                        let b = self.lower(operand())?;
                        let c = self.lower(operand())?;
                        self.site.ternary(op, [a, b, c])
                    }
                    _ => unreachable!("OpKind::from_method_call only resolves ops of arity 1..=3"),
                })
            }
            Method::Library(LibraryMethod::Fract) => Value::Term(self.site.fract(receiver.term())),
            Method::Library(LibraryMethod::Hypot) => {
                let other = self.lower(operand())?;
                Value::Term(self.site.hypot([receiver.term(), other]))
            }
            Method::Library(LibraryMethod::Clamp) => {
                let bounds = [self.lower(operand())?, self.lower(operand())?];
                Value::Term(self.site.clamp(receiver.term(), bounds))
            }
        })
    }

    /// Derivative projections (V/DX/DY and the Hessian family) map to
    /// [`crate::ir::library::derivative`]s, one per axis, as `Kernel::dx`/`dy` build
    /// them: the runtime `lower_dwrt` pass (pixelflow-ir) rewrites them into
    /// chain-rule arithmetic before codegen.
    fn lower_projection(&mut self, project: &ProjectExpr) -> syn::Result<S::Term> {
        let mut e = self.lower(&project.arg)?;
        for &axis in project.projection.axes() {
            e = self.site.derivative(e, axis);
        }
        Ok(e)
    }

    /// Bind arguments in the caller, then lower the body in its own frame.
    /// An entry called here contributes its axes, but no fresh uniforms.
    fn inline(&mut self, function: &FnItem, args: &[Expr]) -> syn::Result<Value<S::Term>> {
        assert_eq!(args.len(), function.params.len(), "sema checks call arity");
        let mut locals = Scopes::default();
        for (param, arg) in function.params.iter().zip(args) {
            let binding =
                if crate::frontend::ast::bare_name(&param.ty).is_some_and(|ty| ty == "usize") {
                    let scope = RangeScope {
                        consts: &self.program.analyzed.consts,
                    };
                    let count = match scope.argument(arg)? {
                        Count::Known(n) => self.site.constant(n as f32),
                        Count::Name(name) => self.count_term(&name)?,
                    };
                    Binding::Count(count)
                } else if let Some(kernel) = self.kernel_named(arg) {
                    Binding::Kernel(kernel)
                } else {
                    Binding::Value(self.value(arg)?)
                };
            locals.bind(Name::of(&param.name), binding);
        }
        let callee = Frame {
            role: function.role(),
            locals,
        };
        // The frame is swapped and the fold depth is not: a helper's fold
        // inlined inside a fold is nested in it, and its placeholder must
        // not be the caller's, or its rename would reach the caller's index
        // through the argument (pinned against rustc and the builder).
        let caller = std::mem::replace(&mut self.frame, callee);
        let body = self.value(&function.body);
        self.frame = caller;
        body
    }

    /// The node a name refers to: the innermost binding of it in scope — a
    /// `let`, a fold's index, a parameter — else a `const`, else a
    /// coordinate.
    ///
    /// Bindings come first because that is what lexical scoping means. `sema`
    /// refuses a `let` named X or Y, so today the order only decides a
    /// local against a parameter it shadows; but matching `"X"` before the
    /// locals would let `{ let X = Y; X }` read the coordinate, and a
    /// lowering that is right only because an earlier stage refused its
    /// input is one refactor away from that bug. For the same reason a
    /// coordinate in a helper is refused here too, not only in `sema`.
    fn resolve(&mut self, ident: &Ident) -> syn::Result<Value<S::Term>> {
        let name = &Name::of(ident);
        if let Some(binding) = self.frame.locals.lookup(name) {
            let Binding::Value(id) = binding else {
                unreachable!("sema refuses `{name}` read as a value");
            };
            return Ok(id.clone());
        }
        // The same order sema documents: a binding, then a const, then
        // the coordinates. Sema refuses a
        // parameter named X or Y, so the two stages agree without one
        // relying on the other's refusal.
        match self.program.analyzed.consts.get(name) {
            Some(&ConstValue::F32(value)) => return Ok(Value::Term(self.site.constant(value))),
            Some(ConstValue::Usize(_)) => {
                unreachable!("sema refuses the `usize` const `{name}` read as a value")
            }
            None => {}
        }
        let axis = name
            .coordinate()
            .unwrap_or_else(|| unreachable!("sema refuses the unknown name `{name}`"));
        match self.frame.role {
            Role::Entry => Ok(Value::Term(match &self.coords {
                Some([x, y]) => match axis {
                    Axis::X => x.clone(),
                    Axis::Y => y.clone(),
                },
                None => self.site.coordinate(axis),
            })),
            Role::Helper => Err(syn::Error::new(
                ident.span(),
                format!("`{name}` in a helper: a helper takes its coordinates as arguments"),
            )),
        }
    }

    /// `with (u, v) { body }` or `with p { body }`: lower coordinates in the
    /// outer scope, bind them as ambient `(X, Y)` for `body`, and always
    /// restore the outer coordinates on exit (including on `Err`).
    fn lower_with_expr(&mut self, with_expr: &WithExpr) -> syn::Result<Value<S::Term>> {
        let pair = match &with_expr.coords {
            WithCoords::Pair(u, v) => [self.lower(u)?, self.lower(v)?],
            WithCoords::Record(expr) => {
                let Value::Record(_, fields) = self.value(expr)? else {
                    unreachable!("sema requires a 2-field record in `with`");
                };
                assert_eq!(fields.len(), 2, "sema requires a 2-field record in `with`");
                [fields[0].clone(), fields[1].clone()]
            }
        };
        let outer_coords = self.coords.replace(pair);
        let value = self.lower_block(&with_expr.body);
        self.coords = outer_coords;
        value
    }

    /// A block's `let`s live in a scope of their own, which ends with it.
    fn lower_block(&mut self, block: &BlockExpr) -> syn::Result<Value<S::Term>> {
        self.frame.locals.push_scope();
        let value = self.lower_block_contents(block);
        self.frame.locals.pop_scope();
        value
    }

    fn lower_block_contents(&mut self, block: &BlockExpr) -> syn::Result<Value<S::Term>> {
        for stmt in &block.stmts {
            match stmt {
                // Every initializer before any name: `let (a, b) = (b, a);`
                // swaps, as Rust's does, and `let a = a + 1.0;` sees whatever
                // the name meant before.
                Stmt::Let(lets) => {
                    let mut bindings = Vec::with_capacity(lets.len());
                    for let_stmt in lets {
                        bindings.push(Binding::Value(self.value(&let_stmt.init)?));
                    }
                    for (let_stmt, binding) in lets.iter().zip(bindings) {
                        self.frame.locals.bind(Name::of(&let_stmt.name), binding);
                    }
                }
                // A non-binding statement has no value to thread; lower it so
                // any nested error surfaces, then discard the id.
                Stmt::Expr(e) => {
                    self.value(e)?;
                }
            }
        }
        let value = block
            .expr
            .as_ref()
            .expect("sema refuses a block with no final expression");
        self.value(value)
    }
}
