//! Application search. Every call has a named composite. Only selected calls
//! also have an expansion. Only the extractor sees tile-local facts and prices.
use crate::ir::Traversal as _;
use super::super::{Callees, Job, OptimizationError};
use super::cache_cost::{CacheModel, Inputs};
use super::{Frozen, TilePlan, TileProgram, Tiling, runtime_optimizer};
use crate::ir::{
    ExprArena, ExprData, ExprId, Kernel, KernelKey, KernelRef, KernelStore, bounds, Lit,
    Node, OpKind, Term, Variance,
    arena::{UniformDecl, UniformIdentity},
    variance,
};
use crate::search::egraph::{
    CostModel,
    decision::SearchModel,
    extract::{Pricing, extract_dag_over},
};
use std::collections::{BTreeMap, BTreeSet};

/// A candidate and the decisions that survived parent extraction.
pub struct ApplicationPlan {
    // Selected call sites beside the expanded work quote.
    residual: Option<(ExprArena, ExprId)>,
    /// Fully linked code ready for emission.
    pub plan: TilePlan,
    /// Distinct call sites before optimization.
    pub calls: usize,
    /// Named sites still reachable at link time.
    pub held: usize,
    /// Referent of each retained application, once per call site.
    pub retained_callees: Vec<KernelKey>,
    /// Applications linked to sampled storage, once per surviving site.
    pub sampled: Vec<KernelKey>,
    #[cfg(test)]
    saturation: Option<std::sync::Arc<super::super::Saturated>>,
}

impl ApplicationPlan {
    /// Finish the extracted expression with just its reachable captures.
    #[must_use]
    pub fn into_kernel(self, field: &Kernel) -> Kernel {
        let (a, r) = self.residual.unwrap_or((self.plan.arena, self.plan.root));
        Kernel::from_parts(a, r).with_reachable_buffers_from(field)
    }
}

use crate::search::egraph::extract::storage::Prices;

// Check actual argument values, independent of the syntax extraction might
// later select. Unknown operations give no proof and remain in the expression.
fn sample(n: Node<'_, ExprData>, axis: u8, x: f32) -> Option<Lit> {
    let at = |n| sample(n, axis, x);
    let mut operands = n.children();
    match (n.get(), n.child_count()) {
        (ExprData::Var(v), _) if *v == axis => Some(Lit::Real(x)),
        (ExprData::Const(v), _) => Some(*v),
        (ExprData::Op(op @ OpKind::Floor), 1) => op.eval_unary(at(operands.next()?)?),
        (ExprData::Op(op @ (OpKind::Mul | OpKind::Div | OpKind::Add | OpKind::Sub)), 2) => {
            let (u, v) = (operands.next()?, operands.next()?);
            op.eval_binary(at(u)?, at(v)?)
        }
        _ => None,
    }
}
/// A coordinate argument whose dependence on its sole coordinate axis factors
/// through one or more exact quotient subnodes of the same `(axis, step)`.
pub(super) struct Partition<'a> {
    pub(super) axis: usize,
    pub(super) step: u32,
    cuts: Vec<Node<'a, ExprData>>,
}

fn exact_quotient(n: Node<'_, ExprData>, axis: usize, extent: [u32; 2]) -> Option<u32> {
    let len = extent[axis];
    let at = |i: u32| {
        sample(n, axis as u8, i as f32 + 0.5)?
            .real()
            .map(f32::to_bits)
    };
    if len < 2 || at(0) != Some(0f32.to_bits()) || at(1) != Some(0f32.to_bits()) {
        return None;
    }
    let step = (2..len).find(|&i| at(i) != Some(0f32.to_bits()))?;
    if !len.is_multiple_of(step) {
        return None;
    }
    (step..len)
        .all(|i| at(i) == Some(((i / step) as f32).to_bits()))
        .then_some(step)
}

fn no_partition<'a>(_: Node<'a, ExprData>, _: Variance, _: [u32; 2]) -> Option<Partition<'a>> {
    None
}

pub(super) fn partition<'a>(
    n: Node<'a, ExprData>,
    v: Variance,
    extent: [u32; 2],
) -> Option<Partition<'a>> {
    let axis = if v == Variance::X {
        0
    } else if v == Variance::Y {
        1
    } else {
        return None;
    };
    if let Some(step) = exact_quotient(n, axis, extent) {
        return Some(Partition {
            axis,
            step,
            cuts: vec![n],
        });
    }
    if !n
        .descendants()
        .any(|d| matches!(*d.get(), ExprData::Op(OpKind::Floor)))
    {
        return None;
    }
    let mut seen = n.dag().side_table(false);
    let mut step = None;
    let mut cuts = Vec::new();
    let mut stack = vec![n];
    while let Some(cur) = stack.pop() {
        if seen[cur] {
            continue;
        }
        seen[cur] = true;
        match *cur.get() {
            ExprData::Const(_) | ExprData::Uniform(_) | ExprData::Param(_) => continue,
            ExprData::Var(var) => {
                if var == axis as u8 {
                    return None;
                }
                continue;
            }
            ExprData::Ref(_)
            | ExprData::Apply(_)
            | ExprData::Fold(_)
            | ExprData::Op(OpKind::Dwrt) => return None,
            _ => {}
        }
        if let Some(s) = exact_quotient(cur, axis, extent) {
            if step.replace(s).is_some_and(|old| old != s) {
                return None;
            }
            cuts.push(cur);
            continue;
        }
        if cur.child_count() == 0 {
            return None;
        }
        stack.extend(cur.children());
    }
    step.map(|step| Partition { axis, step, cuts })
}

struct Call {
    leaf: ExprId,
    callee: KernelRef,
    local: Option<Kernel>,
    contract: Option<super::invocation::RefContract>,
    args: [ExprId; 2],
}

/// An application k ∘ g. The local body k can be shared by every use of
/// this definition. Each argument of g is a term in the caller's domain.
#[derive(Clone, Copy)]
pub struct Application<'a> {
    call: &'a Call,
    local: &'a Kernel,
    caller: &'a ExprArena,
    args: [ExprId; 2],
}

impl<'a> Application<'a> {
    /// Axes of the result in the definition's own domain.
    #[must_use]
    pub fn local_variance(self) -> Variance {
        self.call.callee.variance()
    }

    /// Each boundary expression in its original environment, paired with
    /// just the caller coordinates it needs. Identical projected arguments
    /// to the same piece can share one producer even across different calls.
    pub fn factors(self) -> impl ExactSizeIterator<Item = (Term<'a>, [Option<Term<'a>>; 2])> {
        let args = self.arguments().map(Some);
        self.call
            .callee
            .factors()
            .map(move |(term, v)| (term, v.project_coordinates(args, None)))
    }

    /// Identity of the original definition, including its bindings.
    #[must_use]
    pub fn key(self) -> KernelKey {
        self.call.callee.key()
    }

    /// The definition with its internal names resolved, before substitution.
    #[must_use]
    pub fn local(self) -> &'a Kernel {
        self.local
    }

    /// Actual coordinates with the environment that declares their leaves.
    #[must_use]
    pub fn arguments(self) -> [Term<'a>; 2] {
        self.args.map(|arg| self.caller.term(arg))
    }
}

/// The price of an implementation at its actual arguments. Interning
/// before measurement gives a shared argument and body operation one ID.
/// Walking from the result also excludes unused arguments and the copy
/// of the unwarped body still in the arena.
fn measured(
    arena: &ExprArena,
    root: ExprId,
    shape: bounds::Axes,
    costs: &CostModel,
) -> (u128, Variance) {
    let work = super::work::Work::new(arena, shape, costs);
    let root = arena.at(root);
    (work.total(root), work.scope(root))
}

impl Prices<'_> {
    fn shared_quotes(
        &self,
        caller: Term<'_>,
        links: &BTreeMap<KernelKey, (ExprArena, ExprId)>,
        shape: bounds::Axes,
    ) -> Vec<(KernelKey, u64)> {
        let mut pool = ExprArena::new();
        let roots: Vec<_> = caller
            .node()
            .descendants()
            .filter_map(|n| {
                let ExprData::Ref(k) = n.get() else {
                    return None;
                };
                let (a, id) = links.get(&k.key())?;
                Some((k.key(), pool.splice(a, *id)))
            })
            .collect();
        if roots.len() < 2 {
            return Vec::new();
        }
        let mut source = pool.dag().side_table(false);
        for &(_, r) in &roots {
            source[pool.at(r)] = true;
        }
        let measured = super::work::Work::new(&pool, shape, &self.base);
        let mut marked = pool.dag().side_table(0usize);
        let mut updates = Vec::new();
        for (idx, &(key, id)) in roots.iter().enumerate() {
            let root = pool.at(id);
            let mut todo = vec![root];
            let mut price = 0u128;
            let mut shared = false;
            while let Some(n) = todo.pop() {
                if marked[n] == idx + 1 {
                    continue;
                }
                marked[n] = idx + 1;
                if n != root && source[n] {
                    shared = true;
                    continue;
                }
                price = price
                    .checked_add(measured.price(n))
                    .expect("nested call price overflow");
                todo.extend(n.children());
            }
            if shared {
                price = price.div_ceil(u128::from(shape.evals(measured.scope(root))));
                updates.push((key, u64::try_from(price).unwrap_or(u64::MAX)));
            }
        }
        updates
    }
}

/// Compare early expansion with late linking in the same e-class.
/// Caller and child may capture uniforms and tables. Nested calls in
/// arguments have their own e-classes. Each child is priced at
/// its projected argument domain. Only complete pointwise tiles are legal.
#[must_use]
pub fn applications(a: &ExprArena, root: ExprId, extent: [u32; 2]) -> Vec<ApplicationPlan> {
    applications_with_search(a, root, extent, SearchModel::production())
}

/// Compare call and tile alternatives under one search policy.
///
/// # Panics
/// Requires exact pixel centers and a legal, admitted application.
#[must_use]
pub fn applications_with_search(
    a: &ExprArena,
    root: ExprId,
    extent: [u32; 2],
    model: &SearchModel,
) -> Vec<ApplicationPlan> {
    ApplicationSearch::new(a, root, extent)
        .model(model)
        .search()
        .expect("application search admission")
}

/// Application search over one rooted expression `(arena, root)` at `extent`,
/// parameterized by a [`SearchModel`] and an optional
/// [`LinkOracle`](super::invocation::LinkOracle) for O(1) contracted reference
/// pricing and opaque-unit inlineability gating.
pub struct ApplicationSearch<'a> {
    arena: &'a ExprArena,
    root: ExprId,
    extent: [u32; 2],
    model: &'a SearchModel,
    oracle: Option<&'a dyn super::invocation::LinkOracle>,
}

impl<'a> ApplicationSearch<'a> {
    /// Start an application search for `(arena, root)` over `extent` under the
    /// production [`SearchModel`].
    #[must_use]
    pub fn new(arena: &'a ExprArena, root: ExprId, extent: [u32; 2]) -> Self {
        Self {
            arena,
            root,
            extent,
            model: SearchModel::production(),
            oracle: None,
        }
    }

    /// Override the [`SearchModel`] governing extraction and call pricing.
    #[must_use]
    pub fn model(mut self, model: &'a SearchModel) -> Self {
        self.model = model;
        self
    }

    /// Supply a [`LinkOracle`](super::invocation::LinkOracle) for ABI contracts
    /// and call protocols.
    #[must_use]
    pub fn with_oracle(mut self, oracle: &'a dyn super::invocation::LinkOracle) -> Self {
        self.oracle = Some(oracle);
        self
    }

    /// Compare call and tile alternatives for this search.
    ///
    /// # Errors
    /// Returns [`OptimizationError::OpaqueRef`] if `Dwrt` crosses an opaque
    /// reference, or [`OptimizationError::Admission`] if a term is declined.
    ///
    /// # Panics
    /// Requires exact pixel centers (`1..=2²³`).
    pub fn search(self) -> Result<Vec<ApplicationPlan>, OptimizationError> {
        let Self {
            arena,
            root,
            extent,
            model,
            oracle,
        } = self;
        assert!(
            extent.iter().all(|n| (1..=1 << 23).contains(n)),
            "pixel centers must be exact"
        );
        let term = arena.term(root);
        if !term.node().names_a_kernel() {
            return Ok(super::discover_with_search(arena, root, extent, model)
                .into_iter()
                .map(|plan| ApplicationPlan {
                    residual: None,
                    plan,
                    calls: 0,
                    held: 0,
                    retained_callees: Vec::new(),
                    sampled: vec![],
                    #[cfg(test)]
                    saturation: None,
                })
                .collect());
        }
        Callees::new(model)
            .with_oracle(oracle)
            .search_applications(term, extent, partition)
    }
}

// The renderer supplies one physical traversal. Tile-local substitutions
// require an outer driver and must never leak into that program.
pub(in crate::search::runtime) fn frame(
    term: Term<'_>,
    shape: bounds::Axes,
    callees: &mut Callees<'_>,
) -> Option<Result<(ExprArena, ExprId), OptimizationError>> {
    if !term.node().names_a_kernel() {
        return None;
    }
    if let Err(err) = super::super::check_no_differentiated_opaque(term, callees.oracle) {
        return Some(Err(err));
    }
    if !closed_calls(term) {
        return None;
    }
    let sites = match Sites::nested_with_oracle(term, callees.oracle) {
        Ok(sites) => sites,
        Err(error) => return Some(Err(error)),
    };
    // Price one caller at a time. The linker visits retained definitions.
    Some(
        exact(
            sites,
            shape.extent(),
            |_, _, _| None,
            callees,
        )
        .map(|mut plans| {
            assert_eq!(plans.len(), 1);
            let result = plans.pop().expect("frame traversal");
            result
                .residual
                .unwrap_or((result.plan.arena, result.plan.root))
        }),
    )
}

fn closed_calls(term: Term<'_>) -> bool {
    !term
        .node()
        .descendants()
        .any(|n| matches!(*n, ExprData::Apply(_)) && n.free_index().is_some())
}

#[cfg(test)]
fn search(
    term: Term<'_>,
    extent: [u32; 2],
    factor: impl for<'a> Fn(Node<'a, ExprData>, Variance, [u32; 2]) -> Option<Partition<'a>>,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    Callees::new(SearchModel::production()).search_applications(term, extent, factor)
}

impl Callees<'_> {
    fn search_applications(
        &mut self,
        term: Term<'_>,
        extent: [u32; 2],
        factor: impl for<'a> Fn(Node<'a, ExprData>, Variance, [u32; 2]) -> Option<Partition<'a>>,
    ) -> Result<Vec<ApplicationPlan>, OptimizationError> {
        super::super::check_no_differentiated_opaque(term, self.oracle)?;
        exact(
            Sites::for_placement_with_callees(term, extent, self)?,
            extent,
            factor,
            self,
        )
    }
}

fn exact(
    sites: Sites,
    extent: [u32; 2],
    factor: impl for<'a> Fn(Node<'a, ExprData>, Variance, [u32; 2]) -> Option<Partition<'a>>,
    callees: &mut Callees<'_>,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    search_with(
        sites,
        extent,
        Hooks {
            factor,
            offer: |_: Application<'_>| None,
            model: callees.model,
            oracle: callees.oracle,
            opening: Opening::Selective,
        },
    )
}

/// Which calls a search opens into the caller's graph, beside their opaque
/// leaf.
enum Opening {
    /// Exact e-class alternatives, including a priced opaque body.
    Selective,
    /// Discover authorized filtered reads before exact search.
    Storage,
}

/// Why this body might be useful in the caller. A parent may also take
/// a named coordinate. Account for its expansion exactly once.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Crossing {
    Ordinary,
    Parent,
    Coordinate,
}

struct Expansion<'a> {
    body: &'a Kernel,
    literal: bool,
    shared: usize,
    crossing: Crossing,
}

/// Unsupported operations never enter the saturation graph, even with
/// an unlimited search allowance.
fn prices_expansion(
    Expansion {
        body,
        literal,
        shared,
        crossing,
    }: Expansion<'_>,
    costs: &CostModel,
    model: &CacheModel,
) -> bool {
    let mut inputs = Inputs {
        shared_factors: shared as u128,
        calls: 1,
        literals: u128::from(literal),
        ..Inputs::default()
    };
    // Opening lets a consumer absorb a result conversion. Include
    // its price before prefix pruning, or raising the conversion price
    // could hide the very alternative that would eliminate it.
    if crossing == Crossing::Ordinary {
        let root = body.root();
        let converts = |n: Node<'_, ExprData>| n.op() == Some(OpKind::IntToFloat);
        let scaled = root.op() == Some(OpKind::Mul)
            && root.children().any(converts)
            && root.children().any(|n| n.as_f32().is_some());
        if converts(root) || scaled {
            inputs.result_conversion = costs.cost(OpKind::IntToFloat) as u128;
            if scaled {
                inputs.result_conversion += costs.cost(OpKind::Mul) as u128;
            }
        }
    }
    let evaluator = &costs.extraction.evaluator;
    let can_prune = crossing == Crossing::Ordinary
        && !evaluator.enabled()
        && model.open.body_work >= model.hold.body_work;
    let mut has_fold = false;
    for node in body.root().descendants() {
        has_fold |= matches!(*node, ExprData::Fold(_));
        if let ExprData::Op(op) = *node
            && !crate::search::egraph::Vocabulary::Runtime.admits(op)
        {
            return false;
        }
        inputs.body_work = inputs
            .body_work
            .checked_add(costs.cost(node.kind()) as u128)
            .expect("callee work exceeds u128");
        // Prior to entering a binder, the visited work is a lower bound.
        // In an ordinary call with these slopes, a loss stays a loss. An
        // observer gets one complete comparison, never a row per prefix.
        if can_prune && !has_fold && !model.opens(inputs) {
            return false;
        }
    }
    if has_fold {
        let matrix = super::operation_matrix(body, costs);
        inputs.body_work = super::Frequencies::rows(bounds::POINT).price(&matrix, costs);
    }
    match crossing {
        Crossing::Ordinary => {}
        Crossing::Parent => inputs.parent_work = inputs.body_work,
        Crossing::Coordinate => inputs.coordinate_work = inputs.body_work,
    }
    model.opens_with(inputs, evaluator)
}

/// What varies between the searches over one term: how a coordinate
/// factors, what a site may be replaced by, and which calls are opened.
struct Hooks<'s, F, O> {
    factor: F,
    offer: O,
    opening: Opening,
    model: &'s SearchModel,
    oracle: Option<&'s dyn super::invocation::LinkOracle>,
}

/// An authorized implementation of a named call in its local coordinates.
pub struct Bake {
    /// Filtered read from a prospective plane.
    pub read: Kernel,
    /// Amortized setup cost per frame.
    pub setup: u128,
}

/// Select authorized reads before the residual enters exact saturation.
/// The callback sees each site's actual arguments in frame coordinates.
///
/// # Errors
/// Returns the same admission errors as exact application search.
pub fn repeated(
    term: Term<'_>,
    extent: [u32; 2],
    mut offer: impl FnMut(&KernelRef, &ExprArena, [ExprId; 2]) -> Option<Bake>,
) -> Result<ApplicationPlan, OptimizationError> {
    repeated_sites(term, extent, |site| {
        offer(&site.call.callee, site.caller, site.args)
    })
}

/// Offer implementations for applications before exact saturation. All
/// sites of one definition share its linked local body within this search.
///
/// # Errors
/// Propagates the admission errors of the parent search.
///
/// # Panics
/// Requires closed calls after differentiation.
pub fn repeated_sites(
    term: Term<'_>,
    extent: [u32; 2],
    offer: impl FnMut(Application<'_>) -> Option<Bake>,
) -> Result<ApplicationPlan, OptimizationError> {
    assert!(
        closed_calls(term),
        "reconstruction requires closed calls after differentiation"
    );
    let model = SearchModel::production();
    Sites::for_placement(term, extent, model)?.with_search(extent, model, offer)
}

/// Use a custom decision matrix to price repeated applications.
///
/// # Errors
/// Propagates admission and differentiation errors from the parent search.
///
/// # Panics
/// Requires closed calls after differentiation.
pub fn repeated_with_model(
    term: Term<'_>,
    extent: [u32; 2],
    model: CacheModel,
    offer: impl FnMut(&KernelRef, &ExprArena, [ExprId; 2]) -> Option<Bake>,
) -> Result<ApplicationPlan, OptimizationError> {
    repeated_with_search(
        term,
        extent,
        &SearchModel {
            calls: model,
            ..SearchModel::default()
        },
        offer,
    )
}

/// Price repeated applications with explicit search and call policies.
///
/// # Errors
/// Propagates admission and differentiation errors from the parent search.
///
/// # Panics
/// Requires closed calls after differentiation.
pub fn repeated_with_search(
    term: Term<'_>,
    extent: [u32; 2],
    model: &SearchModel,
    mut offer: impl FnMut(&KernelRef, &ExprArena, [ExprId; 2]) -> Option<Bake>,
) -> Result<ApplicationPlan, OptimizationError> {
    assert!(
        closed_calls(term),
        "reconstruction requires closed calls after differentiation"
    );
    Sites::for_placement(term, extent, model)?.with_search(extent, model, |site| {
        offer(&site.call.callee, site.caller, site.args)
    })
}

// Keep nested applications in caller coordinates. The fully opened
// discovery graph never enters saturation.
pub(super) struct Sites {
    source: ExprArena,
    root: ExprId,
    exposed: BTreeSet<ExprId>,
}

impl Sites {
    // Public placement queries can receive a constrained call or argument.
    // Resolve the complete caller before inspecting any body or exposing
    // nested sites. Ordinary row extraction already made this choice.
    fn for_placement(
        term: Term<'_>,
        extent: [u32; 2],
        model: &SearchModel,
    ) -> Result<Self, OptimizationError> {
        Self::for_placement_with_callees(term, extent, &Callees::new(model))
    }

    fn for_placement_with_callees(
        term: Term<'_>,
        extent: [u32; 2],
        callees: &Callees<'_>,
    ) -> Result<Self, OptimizationError> {
        let oracle = callees.oracle;
        let has_precision = if let Some(oracle) = oracle {
            term.node().descendants().any(|n| match n.get() {
                ExprData::Precision(_) => true,
                ExprData::Ref(k) | ExprData::Apply(k) => {
                    oracle.contract(k.key()).is_none_or(|c| c.inlineable) && k.has_precision()
                }
                _ => false,
            })
        } else {
            term.has_precision()
        };
        if !has_precision {
            return Self::nested_with_oracle(term, oracle);
        }
        let selected = crate::search::runtime::precision::resolve_term(
            term,
            bounds::fixed(extent),
            callees.model,
        )?;
        Self::nested_with_oracle(selected.term(), oracle)
    }

    fn nested_with_oracle(
        term: Term<'_>,
        oracle: Option<&dyn super::invocation::LinkOracle>,
    ) -> Result<Self, OptimizationError> {
        // Give discovery only the live residual. The differentiation arena
        // also contains the original calls, which must not become candidates.
        let mut work;
        let term = if term.has_dwrt() {
            work = ExprArena::new();
            let root = work.splice_term(term);
            let value = crate::ir::passes::lower_dwrt(&mut work, root)
                .map_err(OptimizationError::Derivative)?;
            work.term(value)
        } else {
            term
        };
        let mut source = ExprArena::new();
        let root = source.splice_term(term);
        // Calls this search exposed from inside another call's body.
        let mut exposed = std::collections::BTreeSet::new();
        // A parent expansion can expose another call. Give that subexpression
        // its own exact alternative in caller coordinates, even under a Ref.
        // Never inspect or open opaque units (`!contract.inlineable`).
        let is_opaque = |r: &KernelRef| {
            r.body().is_none()
                || oracle
                    .and_then(|o| o.contract(r.key()))
                    .is_some_and(|c| !c.inlineable)
        };
        let has_nested_inlineable = source.dag().iter().any(|n| match n.get() {
            ExprData::Apply(r) | ExprData::Ref(r) => {
                !is_opaque(r) && oracle.and_then(|o| o.selected(r.key())).is_none()
                    && r.kernel().root().names_a_kernel()
            }
            _ => false,
        });
        if has_nested_inlineable
            && !source.dag().iter().any(|n| match n.get() {
                ExprData::Apply(r) | ExprData::Ref(r) => is_opaque(r),
                _ => false,
            })
        {
            use crate::ir::passes::{expand_refs_many, open_calls};
            let mut opened = source.clone();
            let mut r = open_calls(&mut opened, root, |_, _, _| {});
            while opened.at(r).names_a_kernel() {
                let mut inner = vec![];
                r = open_calls(&mut opened, r, |callee, args, _| {
                    inner.push((callee.clone(), args))
                });
                inner.retain(|(_, args)| args.iter().all(|&arg| opened.free_index(arg).is_none()));
                let mut coordinates = inner.iter().flat_map(|(_, args)| *args).collect::<Vec<_>>();
                expand_refs_many(&mut opened, &mut coordinates);
                let (pairs, tail) = coordinates.as_chunks::<2>();
                assert!(tail.is_empty(), "unpaired call coordinate");
                assert_eq!(
                    inner.len(),
                    pairs.len(),
                    "lost an application while linking"
                );
                for ((callee, _), pair) in inner.into_iter().zip(pairs) {
                    let [x, y] = pair.map(|arg| source.splice(&opened, arg));
                    exposed.insert(source.push_apply(callee, x, y));
                }
            }
        }
        Ok(Self {
            source,
            root,
            exposed,
        })
    }

    pub(super) fn with_search(
        self,
        extent: [u32; 2],
        model: &SearchModel,
        offer: impl FnMut(Application<'_>) -> Option<Bake>,
    ) -> Result<ApplicationPlan, OptimizationError> {
        let mut plans = search_with(
            self,
            extent,
            Hooks {
                factor: no_partition,
                offer,
                opening: Opening::Storage,
                model,
                oracle: None,
            },
        )?;
        Ok(plans.pop().expect("frame traversal"))
    }
}

/// Expand only inlineable references inside `roots`, leaving any opaque
/// reference (`!contract.inlineable`) untouched.
fn expand_inlineable_refs(
    arena: &mut ExprArena,
    roots: &mut [ExprId],
    oracle: Option<&dyn super::invocation::LinkOracle>,
) {
    let Some(oracle) = oracle else {
        crate::ir::passes::expand_refs_many(arena, roots);
        return;
    };
    let mut bodies = BTreeMap::new();
    let mut pending: Vec<KernelRef> = roots
        .iter()
        .flat_map(|&r| {
            arena.at(r).descendants().filter_map(|n| match n.get() {
                ExprData::Ref(k) | ExprData::Apply(k) => Some(k.clone()),
                _ => None,
            })
        })
        .collect();
    while let Some(k) = pending.pop() {
        let key = k.key();
        if bodies.contains_key(&key) {
            continue;
        }
        if k.body().is_none() || oracle.selected(key).is_some() || oracle.contract(key).is_some_and(|c| !c.inlineable) {
            continue;
        }
        let mut sub = ExprArena::new();
        let sub_root = sub.splice_term(k.kernel().term());
        for n in sub.at(sub_root).descendants() {
            if let ExprData::Ref(child) | ExprData::Apply(child) = n.get() {
                pending.push(child.clone());
            }
        }
        bodies.insert(key, (sub, sub_root));
    }
    if bodies.is_empty() {
        return;
    }
    for root in roots.iter_mut() {
        *root = crate::ir::passes::link(arena, *root, &bodies);
    }
}

impl Prices<'_> {
    /// Add operations from a non-leaf caller warp argument expression into `dst`,
    /// never touching the callee's IR body.
    fn add_argument_ops(
        &self,
        dst: &mut crate::ir::operations::OperationMatrix,
        arena: &ExprArena,
        arg: ExprId,
    ) {
        if arena.at(arg).is_leaf() {
            return;
        }
        let work = super::work::Inventory::new(&self.base, |k| {
            self.oracle
                .and_then(|o| o.contract(k))
                .map(|c| c.operations)
        })
        .tile_work(arena, arg);
        for axes in crate::ir::operations::ROWS {
            for (op, &count) in work.counts().row(axes).iter() {
                if count != 0 {
                    dst.record(axes, op, count)
                        .expect("warped argument operation count exceeds u128");
                }
            }
        }
    }
}

fn search_with(
    sites: Sites,
    extent: [u32; 2],
    hooks: Hooks<
        '_,
        impl for<'a> Fn(Node<'a, ExprData>, Variance, [u32; 2]) -> Option<Partition<'a>>,
        impl FnMut(Application<'_>) -> Option<Bake>,
    >,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    let Hooks {
        factor,
        mut offer,
        opening,
        model,
        oracle,
    } = hooks;
    let search = model;
    let mut optimizer = runtime_optimizer(bounds::fixed(extent)).model(search);
    let costs = &search.costs;
    let model = search.calls;
    let Sites {
        mut source,
        root,
        exposed,
    } = sites;
    super::super::check_no_differentiated_opaque(source.term(root), oracle)?;
    // A Ref applies a definition to the current coordinates. Keep the
    // actual coordinate nodes for costing and for local extraction.
    let identity = [source.push_var(0), source.push_var(1)];
    let a = &source;
    let var = variance::table(a.dag());
    let is_opaque_ref = |r: &KernelRef| {
        r.body().is_none()
            || oracle
                .and_then(|o| o.contract(r.key()))
                .is_some_and(|c| !c.inlineable)
    };
    // Suppress even this census when its coefficient cancels. Pricing
    // the emitted DAG always counts shared arithmetic exactly once.
    let sharing = (search.evaluator().enabled()
        || search.has_focus()
        || model.hold.shared_factors != model.open.shared_factors)
        .then(|| {
            let ids = a
                .dag()
                .iter()
                .filter(|n| match n.get() {
                    ExprData::Apply(r) | ExprData::Ref(r) => !is_opaque_ref(r),
                    _ => false,
                })
                .map(|n| a.id_of(n));
            super::frontier::shared_factors(a, ids, identity, &var)
        });
    let mut calls = BTreeMap::new();
    let mut caller = ExprArena::new();
    let mut cuts = vec![];
    let mut leaves = BTreeMap::new();
    let mut alternatives = vec![];
    let mut deferred = BTreeSet::new();
    let mut inline_names = BTreeMap::new();
    let selected = |k: &KernelRef| oracle.and_then(|o| o.selected(k.key()));
    let mut decisions = BTreeMap::new();
    let mut boundaries = BTreeMap::new();
    // Cache only unwarped bodies. Argument maps and demand depend on the site. A concrete reference
    // identifies both the code and its captured bindings.
    let mut definitions = BTreeMap::new();
    let mut validated = BTreeSet::new();
    let mut resolve = |k: &KernelRef| {
        definitions
            .entry(k.key())
            .or_insert_with(|| {
                if let Some(body) = selected(k) {
                    return (body.clone(), false);
                }
                let parent = k.kernel().root().descendants().any(|n| {
                    matches!(*n, ExprData::Apply(_))
                        && n.kids().iter().all(|arg| arg.free_index().is_none())
                });
                (k.kernel().linked(), parent)
            })
            .clone()
    };
    for n in a.dag().iter() {
        let id = a.id_of(n);
        if let ExprData::Ref(k) | ExprData::Apply(k) = n.get()
            && !is_opaque_ref(k)
            && selected(k).is_none()
            && validated.insert(k.key())
        {
            crate::search::egraph::insert::validate_runtime_body(resolve(k).0.term()).map_err(
                |reason| OptimizationError::Admission {
                    unit: Some(k.key()),
                    reason,
                },
            )?;
        }
        let (callee, [x, y]) = match (n.get(), &*n.kids()) {
            (ExprData::Apply(k), &[x, y]) => (k, [a.id_of(x), a.id_of(y)]),
            (ExprData::Ref(k), _)
                if is_opaque_ref(k)
                    || !k.kernel().root().names_a_kernel()
                    || matches!(opening, Opening::Selective) =>
            {
                (k, identity)
            }
            (ExprData::Ref(k), _) => {
                // Expose any inner call at the original coordinates. Its
                // expansion is cut back to the priced leaf below.
                cuts.push((id, caller.splice_term(resolve(k).0.term())));
                continue;
            }
            _ => continue,
        };
        let contract = oracle.and_then(|o| o.contract(callee.key()));
        let inlineable = contract.as_ref().is_none_or(|c| c.inlineable);
        let leaf_ref = if matches!(*n, ExprData::Ref(_)) {
            callee.clone()
        } else {
            let mut unit = ExprArena::new();
            let entry = unit.splice(a, id);
            KernelStore::intern(&Kernel::from_parts(unit, entry))
        };
        let key = leaf_ref.key();
        let leaf_variance = match &contract {
            Some(c) if matches!(*n, ExprData::Ref(_)) => c.variance,
            Some(c) => c.variance.pullback([var[a.at(x)], var[a.at(y)]]),
            None => var[a.at(id)],
        };
        leaves.insert(key, (leaf_ref.clone(), leaf_variance));
        let leaf = caller.push_ref(leaf_ref);

        if !inlineable {
            // Opaque `.o`/`.so` unit: refuse to open any inline alternative in
            // the e-graph and never touch `callee.kernel()`.
            cuts.push((id, leaf));
            calls.insert(
                key,
                Call {
                    leaf,
                    callee: callee.clone(),
                    local: None,
                    contract,
                    args: [x, y],
                },
            );
            continue;
        }

        // Expose parent structure to reach nested sites. For an expensive
        // terminal body, use its interned expansion only to locate the
        // boundary in that structure, never to seed the e-graph.
        let (local, parent) = resolve(callee);
        let nested = exposed.contains(&id);
        if matches!(opening, Opening::Storage) && (nested || parent) {
            // Placement needs inner sampled sites, not speculative arithmetic
            // rewrites. The residual retains all terminal names.
            let args = [x, y].map(|arg| caller.splice_replacing(a, arg, &cuts));
            let r = caller.splice_term(local.term());
            let expansion = caller.warp(r, args);
            if parent {
                cuts.push((id, expansion));
                continue;
            }
            boundaries.entry(expansion).or_insert(leaf);
        }
        if matches!(opening, Opening::Selective) {
            let literal = [x, y]
                .iter()
                .any(|&arg| matches!(a.at(arg).get(), ExprData::Const(_)));
            // A named input also crosses a boundary. Expose the composition
            // in exact search so shared coordinate arithmetic (e.g. cell
            // metrics feeding an atlas lookup) can fold in the caller.
            let composed = matches!(opening, Opening::Selective)
                && [x, y].iter().any(|&arg| a.at(arg).names_a_kernel());
            let shared = sharing.as_ref().map_or(0, |counts| counts[n]);
            let crossing = if parent {
                Crossing::Parent
            } else if composed {
                Crossing::Coordinate
            } else {
                Crossing::Ordinary
            };
            let exposure = (shared, crossing);
            let open = *decisions
                .entry((
                    callee.key(),
                    literal,
                    exposure,
                    search.has_focus().then_some(id),
                ))
                .or_insert_with(|| {
                    let local_model = search.focused("placement", a.term(id));
                    if local.root().names_a_kernel() {
                        let body_work = match &contract {
                            Some(c) => c.factored_work([Variance::X, Variance::Y], bounds::POINT, costs),
                            None => super::Frequencies::rows(bounds::POINT)
                                .price(&super::operation_matrix(&local, costs), costs),
                        };
                        return local_model.calls.opens_with(Inputs {
                            calls: 1,
                            body_work,
                            shared_factors: shared as u128,
                            literals: u128::from(literal),
                            coordinate_work: if composed { body_work } else { 0 },
                            ..Inputs::default()
                        }, &costs.extraction.evaluator);
                    }
                    prices_expansion(
                        Expansion {
                            body: &local,
                            literal,
                            shared,
                            crossing,
                        },
                        costs,
                        &local_model.calls,
                    )
                });
            let has_call_abi = oracle.and_then(|o| o.protocol(callee.key())).is_some();
            // Bodies were already validated. Price affects priority
            // under the graph budget, never the equality of a legal pair.
            if !open && has_call_abi {
                deferred.insert(key);
            }
            let offer_body = has_call_abi || open;
            if selected(callee).is_some() && local.root().names_a_kernel() {
                // A linked body can still be spliced here, but its private
                // children already have implementations. Quote that exact
                // body with the same alias mechanism used by shared templates.
                if open {
                    let name = &leaves[&key].0;
                    let alias = KernelStore::intern(&name.kernel().by_ref());
                    assert!(inline_names.insert(alias.key(), key).is_none());
                    leaves.insert(alias.key(), (alias.clone(), leaf_variance));
                    alternatives.push((leaf, caller.push_ref(alias)));
                }
            } else if offer_body || nested {
                let args = [x, y].map(|arg| caller.splice_replacing(a, arg, &cuts));
                let r = caller.splice_term(local.term());
                let expansion = caller.warp(r, args);
                if offer_body {
                    alternatives.push((leaf, expansion));
                } else {
                    boundaries.entry(expansion).or_insert(leaf);
                }
            }
        }
        cuts.push((id, leaf));
        calls.insert(
            key,
            Call {
                leaf,
                callee: callee.clone(),
                local: Some(local),
                contract,
                args: [x, y],
            },
        );
    }
    let mut outer = caller.splice_replacing(a, root, &cuts);
    if !boundaries.is_empty() {
        // Hash-consing gives identical expanded sites the same ID. Cut
        // both Ref bodies in the root and Apply bodies in alternatives.
        let source = caller.clone();
        let cuts: Vec<_> = boundaries.into_iter().collect();
        outer = caller.splice_replacing(&source, outer, &cuts);
        for (_, expansion) in &mut alternatives {
            *expansion = caller.splice_replacing(&source, *expansion, &cuts);
        }
    }
    // The family rows can share one optimization root per canonical body. A mixture
    // of open bodies and closed templates can introduce references back into
    // a definition. Only a closed family is eligible for this representation.
    //
    // Both alternatives remain in the caller e-class. One name stands for
    // calling the selected implementation, the other for splicing that
    // very same implementation, with the site's own capture map.
    let mut templates = BTreeMap::<Vec<u8>, Vec<KernelKey>>::new();
    let mut reserved = 0usize;
    if matches!(opening, Opening::Selective)
        && calls.len() > 1
        && calls.values().all(|call| selected(&call.callee).is_none())
        && calls
            .values()
            .all(|c| oracle.and_then(|o| o.protocol(c.callee.key())).is_some())
        && calls
            .iter()
            .all(|(key, c)| c.callee.key() == *key && c.local.is_some())
    {
        let mut groups = BTreeMap::<Vec<u8>, Vec<KernelKey>>::new();
        for (&key, c) in &calls {
            let local = c.local.as_ref().expect("inlineable template body");
            groups
                .entry(local.term().canonical().key)
                .or_default()
                .push(key);
        }
        let nodes = groups
            .values()
            .map(|keys| {
                calls[&keys[0]]
                    .local
                    .as_ref()
                    .expect("inlineable template body")
                    .root()
                    .descendants()
                    .count()
            })
            .sum::<usize>();
        let base = caller.at(outer).descendants().count();
        let bound = base
            .checked_add(nodes)
            .and_then(|n| n.checked_add(calls.len()))
            .expect("family budget overflow");
        let cap = optimizer
            .limits_for(crate::search::egraph::InputSize { classes: base })
            .minted;
        if groups.values().all(|keys| keys.len() > 1)
            && bound <= cap
            && search
                .focused("placement", caller.term(outer))
                .share_definitions(super::invocation::family::Inputs {
                    expanded: groups
                        .values()
                        .map(|keys| {
                            keys.len() as u128
                                * calls[&keys[0]]
                                    .local
                                    .as_ref()
                                    .expect("inlineable template body")
                                    .root()
                                    .descendants()
                                    .count() as u128
                        })
                        .sum(),
                    unique: nodes as u128,
                    sites: calls.len() as u128,
                    preferred: (calls.len() - deferred.len()) as u128,
                })
        {
            for (leaf, expansion) in &mut alternatives {
                let ExprData::Ref(name) = caller.at(*leaf).get() else {
                    panic!("unnamed template")
                };
                let key = name.key();
                let alias = KernelStore::intern(&name.kernel().by_ref());
                assert!(
                    !leaves.contains_key(&alias.key()),
                    "template name collision"
                );
                assert!(inline_names.insert(alias.key(), key).is_none());
                leaves.insert(alias.key(), (alias.clone(), leaves[&key].1));
                *expansion = caller.push_ref(alias);
            }
            reserved = nodes;
            templates = groups;
        }
    }
    let mut alternatives: Vec<_> = alternatives
        .into_iter()
        .map(|(leaf, expansion)| (caller.at(leaf), caller.at(expansion)))
        .collect();
    let reached = crate::search::egraph::insert::Expansions {
        term: caller.term(outer),
        choices: &mut alternatives,
    }
    .rank(
        search,
        |leaf| {
            let ExprData::Ref(k) = leaf.get() else {
                panic!("missing name on call alternative")
            };
            deferred.contains(&k.key())
        },
        |classes| {
            optimizer
                .limits_for(crate::search::egraph::InputSize { classes })
                .minted
                .checked_sub(reserved)
                .expect("template exceeds caller budget")
        },
    );
    // A child exposed while considering a parent is not necessarily in
    // the admitted graph. An opaque cache entry can be shared with a job
    // that never discovered that child. Only project and price live sites.
    let discovered = calls.len();
    calls.retain(|_, call| reached[caller.at(call.leaf)]);
    inline_names.retain(|_, key| calls.contains_key(key));
    leaves.retain(|key, _| calls.contains_key(key) || inline_names.contains_key(key));
    let job = Job {
        input: crate::search::runtime::Prepared::new(caller.term(outer)),
        leaves: &leaves,
        alternatives: &alternatives,
    };
    let canon = job.input.canonical();
    // A family of independent, held identity calls can share the
    // implementation of one canonical definition. Keep its root separate
    // from the caller: each binding has distinct input identities. An
    // expansion can introduce back-edges to named leaves, which forbids
    // reusing its result as a closed implementation.
    let mut groups = templates;
    if matches!(opening, Opening::Selective) && alternatives.is_empty() {
        for (key, call) in &calls {
            if call.callee.key() == *key
                && selected(&call.callee).is_none()
                && let Some(local) = &call.local
            {
                groups
                    .entry(local.term().canonical().key)
                    .or_default()
                    .push(*key);
            }
        }
    }
    let mut size = if groups.is_empty() {
        0
    } else {
        job.input.term().node().descendants().count()
    };
    let groups: Vec<_> = groups
        .into_values()
        .filter(|keys| {
            if keys.len() < 2 {
                return false;
            }
            let nodes = calls[&keys[0]]
                .local
                .as_ref()
                .expect("inlineable group body")
                .root()
                .descendants()
                .count();
            let classes = size.checked_add(nodes).expect("definition size overflow");
            let limit = optimizer
                .limits_for(crate::search::egraph::InputSize { classes })
                .minted;
            if classes > limit {
                return false;
            }
            size = classes;
            true
        })
        .collect();
    let definitions: Vec<_> = groups
        .iter()
        .map(|keys| {
            (
                keys[0],
                calls[&keys[0]]
                    .local
                    .as_ref()
                    .expect("inlineable definition body")
                    .term(),
            )
        })
        .collect();
    let obtained = match opening {
        Opening::Storage => {
            assert!(
                alternatives.is_empty() && definitions.is_empty(),
                "placement must not perform saturation"
            );
            None
        }
        Opening::Selective => Some(
            job.saturated_with_definitions(&mut optimizer, &definitions)
                .map_err(|reason| OptimizationError::Admission { unit: None, reason })?,
        ),
    };
    // Several sites can share a coordinate. Expand it once across all
    // schedules, even when the coordinate itself contains applications, then
    // recognize quotient partitions directly in the expanded coordinate arena.
    let mut expanded = a.clone();
    let raw_args: Vec<_> = calls
        .values()
        .flat_map(|c| c.args)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut args = raw_args.clone();
    expand_inlineable_refs(&mut expanded, &mut args, oracle);
    let coordinates: BTreeMap<_, _> = raw_args.iter().copied().zip(args).collect();
    let expanded_var = variance::table(expanded.dag());
    let mut partitions = BTreeMap::new();
    let mut widths = [vec![extent[0]], vec![extent[1]]];
    for &arg in &raw_args {
        let coord = coordinates[&arg];
        let proof = factor(expanded.at(coord), expanded_var[expanded.at(coord)], extent).map(|p| {
            let cuts: Vec<_> = p.cuts.into_iter().map(|n| expanded.id_of(n)).collect();
            (p.axis, p.step, cuts)
        });
        if let Some((axis, d, _)) = &proof
            && !widths[*axis].contains(d)
        {
            widths[*axis].push(*d);
        }
        partitions.insert(arg, proof);
    }
    let mut plans = vec![];
    for &w in &widths[0] {
        for &h in &widths[1] {
            let tile = [w, h];
            let shape = bounds::fixed(tile);
            let mut prices = Prices {
                base: costs
                    .focused_demand(&|path| {
                        crate::search::egraph::decision::focus::token(caller.term(outer), path)
                    })
                    .into_owned(),
                calls: BTreeMap::new(),
                oracle,
            };
            let mut implementations = BTreeMap::new();
            if let Some(obtained) = &obtained {
                let frozen = &obtained.saturated;
                let graph = frozen.frozen.problem().egraph();
                assert_eq!(groups.len(), frozen.definitions.len());
                for (keys, &root) in groups.iter().zip(&frozen.definitions) {
                    let problem = Frozen::new(graph, root);
                    let per_definition = costs.focused_demand(&|path| {
                        crate::search::egraph::decision::focus::class(graph, root, path)
                    });
                    let costs = per_definition.as_ref();
                    let dag = extract_dag_over(problem.problem(), &Pricing { costs, shape });
                    let (arena, r) = dag.to_arena(graph);
                    let source = calls[&keys[0]]
                        .local
                        .as_ref()
                        .expect("inlineable template body")
                        .term()
                        .canonical();
                    let (template, r) = arena.relink(r, &source.buffers, &source.uniforms);
                    for key in keys {
                        let slots = calls[key]
                            .local
                            .as_ref()
                            .expect("inlineable template body")
                            .term()
                            .canonical();
                        assert_eq!(slots.key, source.key, "nonmatching definition");
                        let implementation =
                            template.clone().with_tables(slots.buffers, slots.uniforms);
                        assert!(implementations.insert(*key, (implementation, r)).is_none());
                    }
                }
            }
            let mut facts = vec![];
            let mut blocks = BTreeMap::new();
            let mut recipes = BTreeMap::new();
            let mut links = BTreeMap::new();
            let mut contract_profiles = BTreeMap::new();
            let mut contracted_keys = BTreeSet::new();
            let inline_template_targets: BTreeSet<KernelKey> =
                inline_names.values().copied().collect();
            let materialize_link = |key: KernelKey,
                                    call: &Call,
                                    blocks: &mut BTreeMap<usize, UniformDecl>|
             -> Option<(ExprArena, ExprId, [ExprId; 2])> {
                let local = call.local.as_ref()?;
                let mut body = ExprArena::new();
                let args = call.args.map(|arg| {
                    if let Some((axis, step, cuts)) = &partitions[&arg]
                        && tile[*axis] == *step
                    {
                        let decl = *blocks.entry(*axis).or_insert_with(|| UniformDecl {
                            id: UniformIdentity::mint(),
                            default: Some(0.),
                        });
                        let slot = body.declare_uniform(decl);
                        let block = body.push_uniform(slot);
                        let replacements: Vec<_> = cuts.iter().map(|&cut| (cut, block)).collect();
                        return body.splice_replacing(&expanded, coordinates[&arg], &replacements);
                    }
                    body.splice(&expanded, coordinates[&arg])
                });
                let term = match implementations.get(&key) {
                    Some((arena, root)) => arena.term(*root),
                    None => local.term(),
                };
                let r = body.splice_term(term);
                let result = body.warp(r, args);
                Some((body, result, args))
            };

            for (&key, call) in &calls {
                if let Some(contract) = &call.contract {
                    // O(1) pullback pricing directly from the ABI `RefContract`
                    // without walking or splicing the referent's IR body.
                    let arguments = call.args.map(|id| match &partitions[&id] {
                        Some((axis, step, _)) if tile[*axis] == *step => None,
                        _ => Some(id),
                    });
                    let actual =
                        arguments.map(|arg| arg.map_or(Variance::CONST, |id| var[a.at(id)]));
                    let mut profile = contract.profile(actual);
                    let scope = profile.scope();
                    let mut arg_ops = crate::ir::operations::OperationMatrix::default();
                    if call.callee.key() != key {
                        let [x, y] = contract.variance.project_coordinates(arguments, None);
                        for arg in [x, y.filter(|id| Some(*id) != x)].into_iter().flatten() {
                            prices.add_argument_ops(&mut arg_ops, &expanded, coordinates[&arg]);
                        }
                        for axes in crate::ir::operations::ROWS {
                            for (op, &count) in arg_ops.row(axes).iter() {
                                if count != 0 {
                                    profile
                                        .operations
                                        .record(axes, op, count)
                                        .expect("warped argument operation count exceeds u128");
                                }
                            }
                        }
                    }
                    facts.push((key, scope));
                    let arg_work =
                        super::work::Frequencies::rows(shape).price(&arg_ops, &prices.base);
                    let work = contract
                        .factored_work(actual, shape, &prices.base)
                        .saturating_add(arg_work);
                    let body_per_visit = work.div_ceil(u128::from(shape.evals(scope)));
                    let per_visit =
                        body_per_visit.saturating_add(u128::from(contract.call_overhead));
                    prices
                        .calls
                        .insert(key, u64::try_from(per_visit).unwrap_or(u64::MAX));
                    contract_profiles.insert(
                        key,
                        (
                            profile,
                            contract.call_overhead,
                            (!contract.factorization.is_empty()).then_some((actual, arg_ops)),
                        ),
                    );
                    contracted_keys.insert(key);
                    if (matches!(opening, Opening::Storage)
                        || inline_template_targets.contains(&key))
                        && let Some((mut body, result, args)) =
                            materialize_link(key, call, &mut blocks)
                    {
                        if matches!(opening, Opening::Storage)
                            && let Some(local) = call.local.as_ref()
                            && let Some(mut bake) = offer(Application {
                                call,
                                local,
                                caller: &body,
                                args,
                            })
                        {
                            bake.read = crate::search::runtime::resolve_precision(
                                &bake.read,
                                shape.extent(),
                                search,
                            )?
                            .linked();
                            let r = body.splice_term(bake.read.term());
                            let read = body.warp(r, args);
                            if body.at(read).variance() == scope {
                                assert!(recipes.insert(key, (read, bake)).is_none());
                            }
                        }
                        links.insert(key, (body, result));
                    }
                    continue;
                }

                // Uncontracted site: legacy body-walk measurement.
                let (mut body, result, args) =
                    materialize_link(key, call, &mut blocks).expect("uncontracted call has body");
                // A tile replaces a partition coordinate by a uniform.
                // Other arguments keep the caller's already known scopes.

                // A late link executes this body as quoted. Never run a second
                // extractor over it behind the caller's back.
                let (work, scope) = measured(&body, result, shape, &prices.base);
                facts.push((key, scope));
                if let Some(local) = call.local.as_ref()
                    && let Some(mut bake) = offer(Application {
                        call,
                        local,
                        caller: &body,
                        args,
                    })
                {
                    // The callback can introduce a new constrained lookup
                    // after the caller was resolved. Price only its selected,
                    // linked implementation on this traversal.
                    bake.read = crate::search::runtime::resolve_precision(
                        &bake.read,
                        shape.extent(),
                        search,
                    )?
                    .linked();
                    let r = body.splice_term(bake.read.term());
                    let read = body.warp(r, args);
                    assert!(matches!(opening, Opening::Storage));
                    if body.at(read).variance() == scope {
                        assert!(recipes.insert(key, (read, bake)).is_none());
                    }
                }
                // Like CostModel::fold_cost, keep the maximum price for
                // a nest whose projected work exceeds the model's range.
                // The DP multiplies a leaf's unit cost by its frequency.
                let price = work.div_ceil(u128::from(shape.evals(scope)));
                prices
                    .calls
                    .insert(key, u64::try_from(price).unwrap_or(u64::MAX));
                links.insert(key, (body, result));
            }
            let (mut out, r) = if let Some(obtained) = &obtained {
                // Price a held application over the caller's actual DAG.
                // A source sibling can already demand an entire nested
                // result. Never charge its body to both names. Speculative
                // calls in an expansion are not source siblings.
                for (&alias, &key) in &inline_names {
                    // The ordinary price of the already selected definition,
                    // before any invocation overhead. No second saturation.
                    let unit = prices.calls[&key];
                    assert!(prices.calls.insert(alias, unit).is_none());
                    let scope = if let Some((profile, _, _)) = contract_profiles.get(&key) {
                        profile.scope()
                    } else {
                        let (body, root) = &links[&key];
                        body.at(*root).variance()
                    };
                    facts.push((alias, scope));
                }
                let mut any_protocol = false;
                for (&key, call) in &calls {
                    let abi = oracle.and_then(|o| o.protocol(call.callee.key()));
                    if let Some(abi) = abi {
                        any_protocol = true;
                        if let Some((profile, call_overhead, factored)) =
                            contract_profiles.get(&key)
                        {
                            let local = search.focused("placement", caller.term(call.leaf));
                            let price = if let (Some((actual, arg_ops)), Some(contract)) =
                                (factored, &call.contract)
                            {
                                let arg_work = super::work::Frequencies::rows(shape)
                                    .price(arg_ops, &local.costs);
                                let work = contract
                                    .factored_work(*actual, shape, &local.costs)
                                    .saturating_add(arg_work);
                                let body = work.div_ceil(u128::from(shape.evals(profile.scope())));
                                abi.price_body(profile.scope(), body, &local)
                                    .saturating_add(u64::from(*call_overhead))
                            } else {
                                profile.price_with_overhead(abi, *call_overhead, &local)
                            };
                            *prices.calls.get_mut(&key).expect("unpriced application") = price;
                        } else if let Some((body, root)) = links.get(&key) {
                            let profile = super::invocation::Profile::at(body, *root, costs);
                            let local = search.focused("placement", body.term(*root));
                            let price = profile.price(abi, &local);
                            *prices.calls.get_mut(&key).expect("unpriced application") = price;
                        }
                    }
                }
                if !any_protocol {
                    for (key, price) in prices.shared_quotes(job.input.term(), &links, shape) {
                        if !contracted_keys.contains(&key) {
                            prices.calls.insert(key, price);
                        }
                    }
                }
                let frozen = &obtained.saturated;
                let original = frozen.frozen.problem();
                let view = original.egraph().projected(facts);
                let problem = Frozen::new(&view, original.root());
                let dag = extract_dag_over(
                    problem.problem(),
                    &Pricing {
                        costs: &prices,
                        shape,
                    },
                );
                let (out, r) = dag.to_arena_with_refs(&view, |key| leaves[&key].0.clone());
                let result = if frozen.uniforms == canon.uniforms && frozen.buffers == canon.buffers
                {
                    (out, r)
                } else {
                    job.restore_names(frozen, out, r)
                };
                let result = if inline_names.is_empty() {
                    result
                } else {
                    let (source, root) = result;
                    let mut arena = ExprArena::new();
                    let mut cuts = Vec::new();
                    for n in source.at(root).descendants() {
                        let ExprData::Ref(name) = n.get() else {
                            continue;
                        };
                        if let Some(key) = inline_names.get(&name.key()) {
                            let (body, id) = &links[key];
                            cuts.push((source.id_of(n), arena.splice_term(body.term(*id))));
                        }
                    }
                    let r = arena.splice_replacing(&source, root, &cuts);
                    (arena, r)
                };
                #[cfg(feature = "saturation-telemetry")]
                if tile == extent {
                    obtained.record(dag.report, &result.0, result.1);
                }
                result
            } else {
                assert_eq!(tile, extent, "placement cannot introduce a traversal");
                (caller.clone(), outer)
            };
            let live: Vec<_> = out
                .at(r)
                .descendants()
                .filter_map(|n| match n.get() {
                    ExprData::Ref(r) => Some(r.key()),
                    _ => None,
                })
                .collect();
            // Lazily materialize inlineable contracted bodies only if the
            // extractor retained their `Ref` and a downstream flat/native
            // lowering needs the warped body. Opaque refs (`local: None`) are
            // never materialized and stay intact as `Ref`.
            for &key in &live {
                if !links.contains_key(&key)
                    && let Some(call) = calls.get(&key)
                    && let Some((body, result, _)) = materialize_link(key, call, &mut blocks)
                {
                    links.insert(key, (body, result));
                }
            }
            let selected = if recipes.is_empty() {
                BTreeSet::new()
            } else {
                let selected = crate::search::egraph::extract::storage::Applications {
                    live: &live,
                    links: &links,
                    recipes: &recipes,
                }
                .select(out.term(r), shape, search)
                .map_err(|reason| OptimizationError::Admission { unit: None, reason })?;
                // Only selected, authorized recipes replace a named call.
                for key in &selected {
                    links.get_mut(key).expect("missing cache site").1 = recipes[key].0;
                }
                selected
            };
            let (sampled, retained): (Vec<_>, Vec<_>) =
                live.into_iter().partition(|k| selected.contains(k));
            let callee = |key| calls[&key].callee.key();
            let residual = if matches!(opening, Opening::Selective) && oracle.is_some() {
                // Keep site identities until the linker binds their operands.
                // Quotes and precision extraction both operate on these names.
                let mut named = ExprArena::new();
                let mut cuts = Vec::new();
                for n in out.at(r).descendants() {
                    let ExprData::Ref(name) = n.get() else {
                        continue;
                    };
                    let site = &calls[&name.key()];
                    if site.local.is_some()
                        && oracle.and_then(|o| o.protocol(site.callee.key())).is_none()
                    {
                        let (body, root) = &links[&name.key()];
                        cuts.push((out.id_of(n), named.splice_term(body.term(*root))));
                    }
                }
                let entry = named.splice_replacing(&out, r, &cuts);
                Some((named, entry))
            } else if matches!(opening, Opening::Selective) || obtained.is_some() {
                None
            } else {
                let mut named = ExprArena::new();
                // Keep every discovered leaf even when no filtered read
                // won. Reverting to the source would hide nested sites.
                let id = {
                    // Preserve exact composites. Replace only reads for which
                    // this caller granted reconstruction permission.
                    let mut cuts = Vec::new();
                    for node in out.at(r).descendants() {
                        if let ExprData::Ref(k) = node.get() {
                            let id = if selected.contains(&k.key()) {
                                let (read, value) = &links[&k.key()];
                                named.splice(read, *value)
                            } else if k.key() == callee(k.key()) {
                                named.push_ref(k.clone())
                            } else {
                                named.splice_term(k.kernel().term())
                            };
                            cuts.push((out.id_of(node), id));
                        }
                    }
                    named.splice_replacing(&out, r, &cuts)
                };
                Some((named, id))
            };
            let retained_callees: Vec<_> = retained.into_iter().map(callee).collect();
            let linked = crate::ir::passes::link(&mut out, r, &links);
            let mut clean = ExprArena::new();
            let root = clean.splice(&out, linked);
            let mut axes = Vec::new();
            let mut uniforms = Vec::new();
            for (&axis, block) in &blocks {
                if clean.uniforms().iter().any(|u| u.id == block.id) {
                    axes.push(axis);
                    uniforms.push(*block);
                }
            }
            uniforms.extend_from_slice(a.uniforms());
            for &decl in clean.uniforms() {
                if !uniforms.iter().any(|u| u.id == decl.id) {
                    uniforms.push(decl);
                }
            }
            let (clean, root) = clean.relink(root, clean.buffers(), &uniforms);
            plans.push(ApplicationPlan {
                residual,
                plan: TileProgram {
                    arena: clean,
                    root,
                    axes,
                }
                .score_with_ref_ops(Tiling { extent, tile }, &prices.base, |k| {
                    contract_profiles
                        .get(&k)
                        .map(|(p, _, _)| p.operations.clone())
                        .or_else(|| oracle.and_then(|o| o.contract(k)).map(|c| c.operations))
                }),
                calls: discovered,
                held: retained_callees.len(),
                retained_callees,
                sampled: sampled.into_iter().map(callee).collect(),
                #[cfg(test)]
                saturation: obtained.as_ref().map(|o| o.saturated.clone()),
            });
        }
    }
    Ok(plans)
}

// The child DP needs a rectangle. Independent axes can be permuted
// directly. For coupled arguments preserve the number of joint visits
// and the outer argument's frequency. Never take a Cartesian product
// of two projections of the same traversal. Individual nodes are priced
// with their exact pulled-back dependencies above.
#[cfg(test)]
fn child_shape(parent: bounds::Axes, [a, b]: [Variance; 2]) -> bounds::Axes {
    let [w, h] = parent.extent();
    let independent = |v| match v {
        Variance::CONST => Some(1),
        Variance::X => Some(w),
        Variance::Y => Some(h),
        _ => None,
    };
    if a.intersection(b) == Variance::CONST
        && let (Some(x), Some(y)) = (independent(a), independent(b))
    {
        return bounds::fixed([x, y]);
    }
    let visits = parent.evals(a.union(b));
    let outer = parent.evals(b);
    // A large two-dimensional frame may not fit on a single u32 axis.
    // Its original factorization still preserves the joint visit count.
    match (u32::try_from(visits / outer), u32::try_from(outer)) {
        (Ok(x), Ok(y)) => bounds::fixed([x, y]),
        _ => parent,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::arena::{BufferDecl, BufferIdentity};
    use crate::search::runtime::{Program, Run, optimize_runtime, saturated_for};

    #[test]
    fn public_placement_and_tabulation_select_a_certified_named_term() {
        use crate::ir::{
            Uniform,
            requirement::{Domain, Requirement},
        };
        use crate::search::egraph::decision::Site;
        use crate::search::runtime::{resolve_precision, tiles};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let input = Uniform::new(7.);
        let mut source = ExprArena::new();
        let slot = source.declare_uniform(input.decl());
        let x = source.push_uniform(slot);
        let sum = source.push_binary(OpKind::Add, x, x);
        let req = Requirement {
            output: None,
            inputs: vec![Domain::Count([0, 255])],
            scheduled: 0,
            abs_error: (0, 1.try_into().unwrap()),
        };
        let (a, r) = crate::search::representation::defer(&source, sum, &req).unwrap();
        let constrained = Kernel::from_parts(a, r).by_ref();
        // The other call still gets its own placement decision.
        let field = Kernel::x()
            .sin()
            .by_ref()
            .at([Kernel::from(&constrained), Kernel::from(Kernel::y())]);
        assert!(field.term().has_precision());
        let extent = [32, 8];
        let trials = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&trials);
        let model = SearchModel::default().observe(move |event| {
            if matches!(event.site, Site::Precision { .. }) {
                seen.fetch_add(1, Ordering::Relaxed);
            }
        });
        let mut a = ExprArena::new();
        let r = a.splice_term(field.term());
        let plans = applications_with_search(&a, r, extent, &model);
        assert!(!plans.is_empty());
        let alternatives = trials.swap(0, Ordering::Relaxed);
        assert!(alternatives >= 2);
        let check = |plan: ApplicationPlan| {
            let actual = plan.into_kernel(&field);
            assert!(!actual.term().has_precision());
            assert_eq!(actual.link_signature().expanded.uniforms, [input.decl()]);
        };
        for plan in plans {
            check(plan);
        }
        let mut offers = 0;
        let repeated = repeated_with_search(field.term(), extent, &model, |_, source, inputs| {
            offers += 1;
            assert!(inputs.iter().all(|&arg| !source.term(arg).has_precision()));
            None
        })
        .unwrap();
        check(repeated);
        assert!(offers > 0);
        assert_eq!(trials.swap(0, Ordering::Relaxed), alternatives);
        check(
            repeated_sites(field.term(), extent, |_| {
                Some(Bake {
                    read: constrained.sin(),
                    setup: 1,
                })
            })
            .unwrap(),
        );
        let selected = resolve_precision(&field, extent, &model).unwrap();
        let point = resolve_precision(&field, bounds::POINT.extent(), &model).unwrap();
        trials.store(0, Ordering::Relaxed);
        assert_eq!(
            tiles::tabulation_cost_with_search(&field, extent, &model),
            tiles::tabulation_cost_with_search(&selected, extent, &model)
        );
        assert_eq!(trials.swap(0, Ordering::Relaxed), alternatives);
        assert_eq!(
            tiles::operation_matrix(&field, &model.costs),
            tiles::operation_matrix(&point, &model.costs)
        );
    }

    #[test]
    fn the_caller_prices_two_warps_and_a_transpose_in_their_actual_coordinates() {
        let x = Kernel::x();
        let y = Kernel::y();
        let name = x.by_ref();
        let mut callees = Callees::default();
        let wide = bounds::fixed([17, 3]);
        for (u, v) in [
            (x.abs(), y.clone()),
            (x.floor(), y.clone()),
            (y.clone(), x.clone()),
        ] {
            let field = name.at([u, v]);
            let (a, root) = callees.optimize(field.term(), wide).expect("extract warp");
            assert!(!a.at(root).names_a_kernel());
            assert_eq!(a.term(root).canonical(), field.linked().term().canonical());
            // No per-callee extraction table. The caller owns the warp.
            let plan = search(field.term(), wide.extent(), |_, _, _| None)
                .unwrap()
                .pop()
                .unwrap();
            assert!(plan.saturation.is_some());
        }
    }

    #[test]
    fn nested_parents_keep_the_shared_definition_and_distinct_input_identities() {
        use crate::ir::Uniform;
        let x = Kernel::x();
        let y = Kernel::y();
        let inputs = [Uniform::new(1.), Uniform::new(1.)];
        let shape = bounds::fixed([17, 3]);
        let mut callees = Callees::default();
        for input in inputs {
            let child = x.add(&input.kernel());
            let named = child.by_ref();
            let left = named.at([Kernel::from(x.abs()), Kernel::from(&y)]);
            let right = named.at([Kernel::from(x.floor()), Kernel::from(&y)]);
            let read = |k: &Kernel| k.by_ref().at([&y, &x]);
            let root = read(&left).add(&read(&right));
            let (a, r) = callees.optimize(root.term(), shape).expect("nested calls");
            assert!(!a.at(r).names_a_kernel());
            assert_eq!(a.term(r).canonical().uniforms, vec![input.decl()]);
            // A reassociated sum can have a different syntax. Both coordinate
            // operations and the current captured input must remain live.
            for kind in [OpKind::Floor, OpKind::Abs] {
                assert!(a.at(r).descendants().any(|n| n.kind() == kind));
            }
        }
    }

    #[test]
    fn nested_shared_warps_project_only_admitted_calls() {
        let x = Kernel::x();
        let y = Kernel::y();
        let next = x.add(&Kernel::constant(1.));
        let mut p = x.mul(&x).by_ref();
        for _ in 0..2 {
            let shared = p.at([&next, &y]);
            let a = shared.add(&x).by_ref();
            let b = shared.mul(&y).by_ref();
            p = a.add(&b).by_ref();
        }
        let field = p.at([&next, &y]);
        let mut offered = vec![];
        let plan = repeated_sites(field.term(), [8, 2], |site| {
            offered.push(site.key());
            None
        })
        .expect("opaque parent");
        assert!(plan.calls > 1, "the candidate set must include nested uses");
        assert_eq!(offered.len(), 1, "only the outer use reached insertion");
        assert_eq!(offered, plan.retained_callees);
        let shape = bounds::fixed([8, 2]);
        for _ in 0..2 {
            let result = optimize_runtime(field.term(), shape).expect("nested shift");
            assert!(!result.0.at(result.1).names_a_kernel());
        }
    }

    #[test]
    fn a_warp_charges_only_the_actual_shared_dependencies() {
        let shape = bounds::fixed([32, 8]);
        let costs = CostModel::latency_prior();
        let mut body = ExprArena::new();
        let x = body.push_var(0);
        let y = body.push_var(1);
        let arg = body.push_unary(OpKind::Sin, x);
        let unused = body.push_unary(OpKind::Cos, y);
        // f(x,y) = x + sin(y). At (sin(x),x), both arguments of
        // the add refer to a single sine, even after substitution.
        let sine = body.push_unary(OpKind::Sin, y);
        let sum = body.push_binary(OpKind::Add, x, sine);
        let r = body.warp(sum, [arg, x]);
        let expected = (costs.cost(OpKind::Sin) + costs.cost(OpKind::Add)) as u128 * 32 * 8;
        assert_eq!(measured(&body, r, shape, &costs), (expected, Variance::X));
        let r = body.warp(x, [arg, unused]);
        assert_eq!(
            measured(&body, r, shape, &costs).0,
            costs.cost(OpKind::Sin) as u128 * 32 * 8
        );
    }

    #[test]
    fn sampling_must_eliminate_work_still_used_by_a_sibling() {
        let x = Kernel::x();
        let y = Kernel::y();
        let heavy = (0..12).fold(x.clone(), |a, _| a.sin());
        let plus = heavy.add(&Kernel::constant(2.));
        let other = heavy.mul(&Kernel::constant(3.));
        let left = plus.at([y.clone(), x.clone()]);
        let right = other.at([y, x.clone()]);
        let pair = left.add(&right);
        let unit = 32 * CostModel::latency_prior().cost(OpKind::Sin) as u128;
        let price = |k: &Kernel, both: bool, setup: u128| {
            repeated(k.term(), [32, 32], |callee, _, _| {
                (both || callee.key() == plus.term().key()).then(|| Bake {
                    read: x.clone(),
                    setup,
                })
            })
            .unwrap()
        };
        // A read is cheap on its own. One sibling left direct pins the
        // whole sine chain. Both reads together would pay setup twice.
        assert_eq!(price(&left, false, 8 * unit).sampled.len(), 1);
        assert!(price(&pair, false, 8 * unit).sampled.is_empty());
        assert!(price(&pair, true, 8 * unit).sampled.is_empty());
        // The same pair wins jointly once two setups cost less than the chain.
        assert_eq!(price(&pair, true, 4 * unit).sampled.len(), 2);
    }

    #[test]
    fn two_warps_can_share_one_setup_but_distinct_planes_cannot() {
        let y = Kernel::y();
        let body = (0..12).fold(Kernel::x(), |v, _| v.sin());
        let pair = body
            .at([Kernel::from(y.clone()), Kernel::from(0.)])
            .add(&body.at([Kernel::from(y.add(&Kernel::constant(2.))), Kernel::from(0.)]));
        let make_read = || {
            let mut a = ExprArena::new();
            let slot = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 48,
                height: 1,
            });
            let x = a.push_var(0);
            let zero = a.push_const(0.);
            let r = a.push_gather(slot, x, zero);
            Kernel::from_parts(a, r)
        };
        let setup = 16 * 32 * CostModel::latency_prior().cost(OpKind::Sin) as u128;
        let price = |read: &dyn Fn() -> Kernel| {
            repeated(pair.term(), [32; 2], |_, _, _| {
                Some(Bake {
                    read: read(),
                    setup,
                })
            })
            .unwrap()
        };
        let one = make_read();
        let shared = price(&|| one.clone());
        assert_eq!(shared.sampled.len(), 2);
        assert_eq!(shared.plan.arena.buffers().len(), 1);
        assert!(price(&make_read).sampled.is_empty());
    }

    #[test]
    fn a_changed_y_map_preserves_the_x_factor_of_an_xy_call() {
        let x = Kernel::x();
        let y = Kernel::y();
        let base = x.sin().mul(&y.cos());
        let first = base.at([Kernel::from(&x), Kernel::from(y.add(&Kernel::constant(1.)))]);
        let second = base.at([Kernel::from(&x), Kernel::from(y.add(&Kernel::constant(2.)))]);
        let field = first.add(&second);
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        repeated_sites(field.term(), [32, 16], |site| {
            if site.key() == base.term().key() {
                assert_eq!(site.local_variance(), Variance::COORDS);
                for (term, coords) in site.factors() {
                    match coords {
                        [Some(x), None] => xs.push((term.key(), x.key())),
                        [None, Some(y)] => ys.push((term.key(), y.key())),
                        _ => panic!("expected two independent projections"),
                    }
                }
            }
            None
        })
        .expect("admit the two pullbacks");
        assert_eq!(xs.len(), 2);
        assert_eq!(ys.len(), 2);
        assert_eq!(xs[0], xs[1]);
        assert_ne!(ys[0], ys[1]);
    }

    #[test]
    fn one_local_definition_keeps_two_distinct_coordinate_maps() {
        let x = Kernel::x();
        let y = Kernel::y();
        let leaf = x.sin().by_ref();
        let k = leaf.add(&y);
        let first = k.at([y.clone(), x.clone()]);
        let second = k.at([x.add(&Kernel::constant(2.)), y]);
        let both = first.add(&second);
        let mut sites = BTreeMap::new();
        repeated_sites(both.term(), [32, 16], |site| {
            sites
                .entry(site.key())
                .or_insert_with(Vec::new)
                .push((site.local().clone(), site.arguments().map(|t| t.key())));
            None
        })
        .unwrap();
        // Search can also expose sites inside the named definition.
        let sites = &sites[&k.term().key()];
        assert_eq!(sites.len(), 2);
        assert_eq!(
            sites[0].0.root(),
            sites[1].0.root(),
            "expected a shared DAG"
        );
        assert_ne!(sites[0].1, sites[1].1);
    }

    #[test]
    fn named_inputs_and_nested_parents_compete_by_price() {
        use crate::search::egraph::decision::Site;
        use std::sync::{Arc, Mutex};
        let log = Arc::new(Mutex::new(Vec::new()));
        let out = log.clone();
        let mut model = SearchModel::default().observe(move |obs| {
            if let Site::Call(name @ ("open" | "hold")) = obs.site {
                let get = |field| obs.inputs[obs.columns.iter().position(|&n| n == field).unwrap()];
                out.lock().unwrap().push((
                    name,
                    get("body_work"),
                    get("parent_work"),
                    get("coordinate_work"),
                ));
            }
        });
        let large = (0..12).fold(Kernel::x(), |a, _| a.sin());
        let full = 12 * model.costs.cost(OpKind::Sin) as u128;
        let open = |m: &SearchModel, why| {
            prices_expansion(
                Expansion {
                    body: &large,
                    literal: false,
                    shared: 0,
                    crossing: why,
                },
                &m.costs,
                &m.calls,
            )
        };
        assert!(!open(&model, Crossing::Ordinary));
        assert!(open(&model, Crossing::Parent));
        assert!(open(&model, Crossing::Coordinate));
        assert_eq!(
            *log.lock().unwrap(),
            [
                ("open", full, 0, 0),
                ("hold", full, 0, 0),
                ("open", full, full, 0),
                ("hold", full, full, 0),
                ("open", full, 0, full),
                ("hold", full, 0, full)
            ]
        );
        model.calls.hold.parent_work = 0;
        assert!(!open(&model, Crossing::Parent));
        assert!(open(&model, Crossing::Coordinate));
        model.calls.hold.coordinate_work = 0;
        assert!(!open(&model, Crossing::Coordinate));
    }

    #[test]
    fn pricing_real_parent_and_coordinate_calls_partitions_only_the_changed_graph() {
        let x = Kernel::x();
        let y = Kernel::y();
        let costly = |seed| (0..6).fold(seed, |v: Kernel, _| v.sin());
        let child = x.add(&y).at([&y, &x]);
        let parent = costly(child).at([&y, &x]);
        let composed = costly(x.clone()).at([Kernel::from(y.abs().by_ref()), Kernel::from(&x)]);
        let mut hold_parent = SearchModel::default();
        hold_parent.calls.hold.parent_work = 0;
        let mut hold_coordinate = SearchModel::default();
        hold_coordinate.calls.hold.coordinate_work = 0;
        for (field, changed, unrelated) in [
            (parent, &hold_parent, &hold_coordinate),
            (composed, &hold_coordinate, &hold_parent),
        ] {
            let graph = |model: &SearchModel| {
                let plan = Callees::new(model)
                    .search_applications(field.term(), [13, 7], |_, _, _| None)
                    .expect("legal nested application")
                    .pop()
                    .expect("frame plan");
                assert!(!plan.plan.arena.at(plan.plan.root).names_a_kernel());
                plan.saturation.expect("graph for named calls")
            };
            let open = graph(SearchModel::production());
            let hold = graph(changed);
            assert!(
                open.frozen.problem().egraph().num_classes()
                    > hold.frozen.problem().egraph().num_classes(),
                "the costly body entered only the open graph"
            );
            assert!(std::sync::Arc::ptr_eq(&open, &graph(unrelated)));
        }
    }

    #[test]
    fn opening_prices_the_body_before_saturation() {
        let costs = CostModel::latency_prior();
        let worth_opening = |body: &Kernel, literal, model: &CacheModel| {
            prices_expansion(
                Expansion {
                    body,
                    literal,
                    shared: 0,
                    crossing: Crossing::Ordinary,
                },
                &costs,
                model,
            )
        };
        let small = Kernel::x().add(&Kernel::y());
        assert!(worth_opening(&small, false, &CacheModel::default()));
        let mut model = CacheModel::default();
        model.hold.calls = 0;
        assert!(!worth_opening(&small, false, &model));
        let large = (0..12).fold(small, |v, _| v.sin());
        model.hold.shared_factors = 1_000_000;
        assert!(prices_expansion(
            Expansion {
                body: &large,
                literal: false,
                shared: 2,
                crossing: Crossing::Ordinary
            },
            &costs,
            &model
        ));
        assert!(!prices_expansion(
            Expansion {
                body: &large,
                literal: false,
                shared: 0,
                crossing: Crossing::Ordinary
            },
            &costs,
            &model
        ));
        model.hold.literals = 1_000_000;
        assert!(worth_opening(&large, true, &model));
        assert!(!worth_opening(&large, true, &CacheModel::default()));
        let loop_body = |i: &Kernel| Kernel::x().mul(i);
        assert!(worth_opening(
            &Kernel::sum_over(2, loop_body),
            false,
            &CacheModel::default()
        ));
        assert!(!worth_opening(
            &Kernel::sum_over(64, loop_body),
            true,
            &CacheModel::default()
        ));
        let call = large.at([Kernel::y(), Kernel::x()]);
        let plan = search(call.term(), [32; 2], |_, _, _| None)
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(plan.held, 1);
        assert!(!plan.plan.arena.at(plan.plan.root).names_a_kernel());
    }

    #[test]
    fn repricing_an_identity_call_changes_admission_without_poisoning_the_cache() {
        let body = Kernel::x().add(&Kernel::y());
        let call = body.by_ref().sub(&body);
        let shape = bounds::fixed([31, 7]);
        let evaluate = |model| {
            let term =
                crate::search::runtime::optimize_runtime_with_model(call.term(), shape, model)
                    .expect("legal caller");
            let (arena, root) = &*term;
            assert!(!arena.at(*root).names_a_kernel());
            matches!(*arena.at(*root), ExprData::Const(_))
        };
        let mut model = CacheModel::default();
        assert!(evaluate(model), "the exposed body cancels");
        model.hold.calls = 0;
        assert!(
            !evaluate(model),
            "the opaque call links after simplification"
        );
        assert!(
            evaluate(CacheModel::default()),
            "restore the original prices"
        );
    }

    #[test]
    fn a_named_body_at_the_identity_is_a_call_with_a_price() {
        let x = Kernel::x();
        let y = Kernel::y();
        let small = x.add(&y);
        let cheap = small.by_ref().sub(&small);
        let (arena, r) = frame(
            cheap.term(),
            bounds::fixed([31, 7]),
            &mut Callees::default(),
        )
        .expect("a direct reference can simplify in its caller")
        .expect("the direct reference is closed");
        assert!(matches!(*arena.at(r), ExprData::Const(_)));
        let plan = search(cheap.term(), [31, 7], |_, _, _| None)
            .expect("a cheap unwarped call")
            .pop()
            .unwrap();
        assert_eq!(plan.calls, 1);
        assert_eq!(plan.held, 0);
        assert!(matches!(
            *plan.plan.arena.at(plan.plan.root),
            ExprData::Const(_)
        ));

        let large = (0..64).fold(x.clone(), |k, _| k.sin());
        let mixed = large
            .by_ref()
            .add(&small.at([Kernel::from(y), Kernel::from(0.)]));
        let plan = search(mixed.term(), [31, 7], |_, _, _| None)
            .expect("two calls on one traversal")
            .pop()
            .unwrap();
        assert_eq!(plan.calls, 2);
        assert!(plan.retained_callees.contains(&large.term().key()));
        let graph = plan.saturation.as_ref().unwrap().frozen.problem().egraph();
        assert!(
            !(0..graph.num_classes())
                .flat_map(|i| graph.nodes(crate::search::egraph::EClassId::from_index(i)))
                .any(|node| node.op() == Some(OpKind::Sin))
        );
        assert_eq!(
            plan.plan
                .arena
                .at(plan.plan.root)
                .descendants()
                .filter(|n| n.kind() == OpKind::Sin)
                .count(),
            64
        );
    }

    /// A name inside a name is no barrier: the caller cancels through both.
    /// Where opening them costs more, the units stay apart.
    #[test]
    fn a_small_name_that_holds_another_opens_only_when_it_pays() {
        let shape = bounds::fixed([64, 48]);
        let x = Kernel::x();
        let inner = x.add(&Kernel::y()).by_ref();
        let outer = inner.mul(&Kernel::constant(3.)).by_ref();

        let cancels = outer.sub(&outer.linked());
        let (arena, root) = crate::search::runtime::optimize_runtime(cancels.term(), shape)
            .map(|p| (*p).clone())
            .expect("two closed names");
        assert!(matches!(*arena.at(root), ExprData::Const(_)));

        let costs = &SearchModel::production().costs;
        let work = |(arena, root): &(ExprArena, ExprId)| measured(arena, *root, shape, costs).0;
        for around in [
            Kernel::sum_over(8, |i| outer.mul(i).add(&inner)),
            outer.mul(&x).add(&inner),
            outer.add(&inner),
        ] {
            let run = Run::new(shape, saturated_for);
            let apart = Program::of(around.term()).optimize(run).unwrap();
            let chosen = crate::search::runtime::optimize_runtime(around.term(), shape).unwrap();
            assert!(!chosen.0.at(chosen.1).names_a_kernel());
            assert!(
                work(&chosen) <= work(&apart),
                "chosen {} {:?} apart {} {:?}",
                work(&chosen),
                chosen
                    .0
                    .at(chosen.1)
                    .descendants()
                    .map(|n| n.kind())
                    .collect::<Vec<_>>(),
                work(&apart),
                apart
                    .0
                    .at(apart.1)
                    .descendants()
                    .map(|n| n.kind())
                    .collect::<Vec<_>>()
            );
        }

        // A large name stays opaque within the same caller search.
        let large = (0..64).fold(inner, |k, _| k.sin()).by_ref();
        let plan = search(large.add(&x).term(), shape.extent(), |_, _, _| None)
            .unwrap()
            .pop()
            .unwrap();
        assert!(plan.saturation.is_some());
        assert!(plan.held > 0);
    }

    #[test]
    fn opaque_calls_reusing_a_saturation_keep_the_current_callers_bindings() {
        use crate::ir::Uniform;
        let body = (0..12).fold(Kernel::x(), |k, _| k.sin());
        let call = body.at([Kernel::from(Kernel::y()), Kernel::from(0.)]);
        let plan = |bias: Uniform, input: BufferDecl| {
            let mut a = ExprArena::new();
            let slot = a.declare_buffer(input);
            let x = a.push_var(0);
            let y = a.push_var(1);
            let r = a.push_gather(slot, x, y);
            let caller = call.add(&bias.kernel()).add(&Kernel::from_parts(a, r));
            let p = search(caller.term(), [13, 9], |_, _, _| None)
                .unwrap()
                .pop()
                .unwrap();
            assert_eq!(p.plan.arena.uniforms(), &[bias.decl()]);
            assert_eq!(p.plan.arena.buffers(), &[input]);
            p.saturation.unwrap()
        };
        let plane = || BufferDecl {
            id: BufferIdentity::mint(),
            width: 13,
            height: 9,
        };
        let one = plan(Uniform::new(2.5), plane());
        let two = plan(Uniform::new(7.5), plane());
        assert!(std::sync::Arc::ptr_eq(&one, &two));
    }

    #[test]
    fn a_reference_does_not_reopen_an_expensive_nested_site() {
        let body = (0..64).fold(Kernel::x(), |v, _| v.sin());
        let call = body.at([Kernel::y(), Kernel::x()]);
        let field = call.by_ref();
        let plan = repeated(field.term(), [32; 2], |_, _, _| None).unwrap();
        assert_eq!(plan.held, 1);
        assert!(plan.saturation.is_none(), "placement built a second graph");
        assert!(
            plan.residual
                .as_ref()
                .is_some_and(|(a, r)| a.at(*r).names_a_kernel())
        );
        assert_eq!(
            plan.plan
                .arena
                .at(plan.plan.root)
                .descendants()
                .filter(|n| n.kind() == OpKind::Sin)
                .count(),
            64
        );
    }

    #[test]
    fn a_read_must_save_more_than_setup_over_the_actual_loop_domain() {
        let art = Kernel::sum_over(8, |i| Kernel::x().add(i).abs());
        let field = art.by_ref().at([Kernel::y(), Kernel::x()]);
        // One precomputed entry for each row, shared by all 32 columns.
        let mut plane = ExprArena::new();
        let slot = plane.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 8,
            height: 1,
        });
        let x = plane.push_var(0);
        let zero = plane.push_const(0.);
        let entry = plane.push_gather(slot, x, zero);
        let read = Kernel::from_parts(plane, entry);
        let c = CostModel::latency_prior();
        let body = (2 * c.cost(OpKind::Add) + c.cost(OpKind::Abs)) as u64;
        let direct = c.fold_cost(art.root().fold_header().fold(), 8, body);
        let saving = 8 * u128::from(direct - c.cost(OpKind::Gather) as u64);
        let sampled = |setup| {
            repeated(field.term(), [32, 8], |_, _, _| {
                Some(Bake {
                    read: read.clone(),
                    setup,
                })
            })
            .expect("closed call with a row lookup")
            .sampled
            .len()
        };
        assert_eq!(sampled(saving - 1), 1);
        assert_eq!(sampled(saving), 0);
    }

    #[test]
    fn only_exact_residuals_run_saturation() {
        let x = Kernel::x();
        let y = Kernel::y();
        let art = Kernel::sum_over(3, |i| (0..12).fold(x.mul(&y).add(i), |v, _| v.sin()));
        let moving = art.at([x.add(&crate::ir::Uniform::new(0.).kernel()), y]);
        let mut a = ExprArena::new();
        let slot = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 32,
            height: 32,
        });
        let x = a.push_var(0);
        let y = a.push_var(1);
        let r = a.push_gather(slot, x, y);
        let read = Kernel::from_parts(a, r);
        let priced = |setup| {
            repeated(moving.term(), [32; 2], |_, _, _| {
                Some(Bake {
                    read: read.clone(),
                    setup,
                })
            })
            .unwrap()
        };
        let cheap = priced(1);
        let exact = search(moving.term(), [32; 2], |_, _, _| None)
            .unwrap()
            .pop()
            .unwrap();
        let costly = priced(1_000_000_000);
        assert_eq!(cheap.sampled.len(), 1);
        assert_eq!(cheap.plan.arena.buffers().len(), 1);
        // Filtered reads have a distinct sampling contract. Only the exact
        // residual enters expression search.
        assert!(cheap.saturation.is_none() && costly.saturation.is_none());
        assert!(exact.saturation.is_some());
        for plan in [exact, costly] {
            assert!(plan.sampled.is_empty());
            assert!(plan.plan.arena.buffers().is_empty());
        }
    }

    #[test]
    fn pricing_a_warp_ignores_the_names_left_behind_by_linking() {
        let x = Kernel::x();
        let mask = x.lt(&Kernel::constant(3.)).by_ref();
        let field = mask
            .select(&x, 0.)
            .at([Kernel::from(x.add(&Kernel::constant(1.))), Kernel::from(0.)]);
        let plan = frame(
            field.term(),
            bounds::fixed([19, 1]),
            &mut Callees::default(),
        )
        .expect("a closed application")
        .expect("linked predicate has a price");
        assert!(!plan.0.at(plan.1).names_a_kernel());
    }

    #[test]
    fn nested_warps_share_their_callers_domain() {
        let xy = Variance::COORDS;
        for extent in [[1920, 1080], [100_000, 100_000]] {
            let frame = bounds::fixed(extent);
            let mut domain = frame;
            for _ in 0..4 {
                domain = child_shape(domain, [xy, xy]);
                assert_eq!(domain.evals(xy), frame.evals(xy));
            }
        }
        let frame = bounds::fixed([1920, 1080]);
        assert_eq!(child_shape(frame, [xy, Variance::Y]), frame);
        assert_eq!(
            child_shape(frame, [Variance::Y, Variance::Y]).extent(),
            [1, 1080]
        );
        assert_eq!(
            child_shape(frame, [Variance::Y, Variance::X]).extent(),
            [1080, 1920]
        );
    }

    #[test]
    fn application_survives_only_where_its_coordinates_repeat() {
        let mut a = ExprArena::new();
        let slot = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 8,
        });
        let x = a.push_var(0);
        let y = a.push_var(1);
        let r = a.push_gather(slot, x, y);
        let lookup = Kernel::from_parts(a, r);
        let bucket = |k: Kernel, n| k.div(&Kernel::constant(n)).floor();
        let call = lookup.at([bucket(Kernel::x(), 7.), bucket(Kernel::y(), 3.)]);
        let call = crate::ir::Uniform::new(3.).kernel().add(&call);
        let mut arena = ExprArena::new();
        let root = arena.splice_term(call.term());
        let plans = applications(&arena, root, [112, 24]);
        let cell = plans
            .iter()
            .find(|p| p.plan.tile == [7, 3])
            .expect("coordinate partition");
        assert_eq!(cell.held, 1);
        assert_eq!(cell.plan.arena.buffers().len(), 1);
        assert_eq!(cell.plan.axes.len(), 2);
        assert_eq!(&cell.plan.arena.uniforms()[2..], arena.uniforms());
        assert!(cell.plan.cost < plans[0].plan.cost);
        assert!(!cell.plan.arena.names_a_kernel());
    }

    #[test]
    fn composed_cell_grid_warp_still_exposes_coordinate_quotient() {
        let mut a = ExprArena::new();
        let slot = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 160,
            height: 8,
        });
        let x = a.push_var(0);
        let y = a.push_var(1);
        let r = a.push_gather(slot, x, y);
        let cells = Kernel::from_parts(a, r);
        let bucket = |k: Kernel, n| k.div(&Kernel::constant(n)).floor();
        // Cell-grid shape: inner affine stride/offset composed with outer
        // quantized cell coordinates (`cells.at(x * 10 + 3, y).at(col, row)`).
        let stride = Kernel::x()
            .mul(&Kernel::constant(10.))
            .add(&Kernel::constant(3.));
        let call = cells
            .at([Kernel::from(&stride), Kernel::from(Kernel::y())])
            .at([bucket(Kernel::x(), 7.), bucket(Kernel::y(), 3.)]);
        let call = crate::ir::Uniform::new(3.).kernel().add(&call);
        let mut arena = ExprArena::new();
        let root = arena.splice_term(call.term());
        let plans = applications(&arena, root, [112, 24]);
        let cell = plans
            .iter()
            .find(|p| p.plan.tile == [7, 3])
            .expect("composed cell-grid coordinate partition");
        assert_eq!(cell.held, 1);
        assert_eq!(cell.plan.arena.buffers().len(), 1);
        assert_eq!(cell.plan.axes.len(), 2);
        assert_eq!(&cell.plan.arena.uniforms()[2..], arena.uniforms());
        assert!(cell.plan.cost < plans[0].plan.cost);
        assert!(!cell.plan.arena.names_a_kernel());

        // Un-quotiented dependence on the same axis (`floor(x / 7) + x`) must
        // NOT falsely partition on X.
        let mixed = cells.at([
            bucket(Kernel::x(), 7.).add(&Kernel::x()),
            bucket(Kernel::y(), 3.),
        ]);
        let mut mixed_arena = ExprArena::new();
        let mixed_root = mixed_arena.splice_term(mixed.term());
        let mixed_plans = applications(&mixed_arena, mixed_root, [112, 24]);
        assert!(
            mixed_plans.iter().all(|p| p.plan.tile[0] == 112),
            "mixed floor(x/7) + x must not partition along X"
        );
        assert!(
            mixed_plans.iter().any(|p| p.plan.tile == [112, 3]),
            "Y axis should still partition independently"
        );
    }

    #[test]
    fn application_search_prices_factored_contract_and_reacts_to_perturbations() {
        use super::super::invocation::{
            LinkOracle, Protocol, RefContract, RefCut, RefFactorization,
        };
        use crate::ir::kind::OpMap;
        use crate::ir::operations::OperationMatrix;

        struct StaticOracle {
            key: KernelKey,
            contract: RefContract,
        }
        impl LinkOracle for StaticOracle {
            fn contract(&self, key: KernelKey) -> Option<RefContract> {
                (key == self.key).then(|| self.contract.clone())
            }
            fn protocol(&self, _key: KernelKey) -> Option<Protocol> {
                None
            }
        }

        // Callee over (x, y) with heavy X-only work (`sin(sin(sin(sin(x)))) + y`).
        let callee = Kernel::x().sin().sin().sin().sin().add(&Kernel::y());
        let callee_ref = KernelStore::intern(&callee);
        let callee_key = callee_ref.key();
        let extent = [32u32, 16u32];

        let mut ops = OperationMatrix::default();
        ops.record(Variance::X, OpKind::Sin, 4).unwrap();
        ops.record(Variance::COORDS, OpKind::Add, 1).unwrap();
        let mut cut_ops = OpMap::default();
        cut_ops[OpKind::Sin] = 4;

        let base_contract = RefContract {
            variance: Variance::COORDS,
            operations: ops,
            call_overhead: 10,
            inlineable: true,
            factorization: RefFactorization::empty(),
        };
        let factored_contract = RefContract {
            factorization: RefFactorization {
                cuts: vec![RefCut {
                    bound_set: Variance::X,
                    wire_width: 1,
                    ops: cut_ops,
                }],
            },
            ..base_contract.clone()
        };

        // Caller invokes callee at identity warp (x, y): `callee(x, y) * 2.0`.
        let mut caller_arena = ExprArena::new();
        let r = caller_arena.push_ref(callee_ref.clone());
        let two = caller_arena.push_const(2.0);
        let root = caller_arena.push_binary(OpKind::Mul, r, two);

        // Allow opening the callee body so the extractor competes the inline
        // arm against the contracted call price (`factored_work`).
        let mut model = SearchModel::default();
        model.calls.open.body_work = 0;
        model.calls.hold.body_work = 1;

        // Unfactored contract pays full W*H for all 4 Sin ops + call_overhead=10,
        // so the inline arm wins (held == 0).
        let unfactored_oracle = StaticOracle {
            key: callee_key,
            contract: base_contract,
        };
        let unfactored_plans = ApplicationSearch::new(&caller_arena, root, extent)
            .model(&model)
            .with_oracle(&unfactored_oracle)
            .search()
            .expect("unfactored ApplicationSearch");
        assert_eq!(
            unfactored_plans[0].held, 0,
            "unfactored contract with call_overhead should inline"
        );

        // Factored contract hoists the 4 X-only Sin ops from W*H down to W,
        // making the call strictly cheaper than inlining (held == 1).
        let factored_oracle = StaticOracle {
            key: callee_key,
            contract: factored_contract.clone(),
        };
        let factored_plans = ApplicationSearch::new(&caller_arena, root, extent)
            .model(&model)
            .with_oracle(&factored_oracle)
            .search()
            .expect("factored ApplicationSearch");
        assert_eq!(
            factored_plans[0].held, 1,
            "factored contract hoisting X-only Sin ops should hold the call"
        );

        // Perturb wire_width: excessive wire transfer swamps hoisting savings -> inlines again.
        let mut wide_wire_contract = factored_contract.clone();
        wide_wire_contract.factorization.cuts[0].wire_width = 10_000;
        let wide_oracle = StaticOracle {
            key: callee_key,
            contract: wide_wire_contract,
        };
        let wide_plans = ApplicationSearch::new(&caller_arena, root, extent)
            .model(&model)
            .with_oracle(&wide_oracle)
            .search()
            .expect("wide-wire ApplicationSearch");
        assert_eq!(
            wide_plans[0].held, 0,
            "large wire_width must erase hoisting benefit and revert to inlining"
        );

        // Perturb warp to coupled `(x + y, y)`: X cut collapses into residual -> inlines again.
        let mut coupled_arena = ExprArena::new();
        let x = coupled_arena.push_var(0);
        let y = coupled_arena.push_var(1);
        let x_plus_y = coupled_arena.push_binary(OpKind::Add, x, y);
        let app = coupled_arena.push_apply(callee_ref, x_plus_y, y);
        let two_c = coupled_arena.push_const(2.0);
        let coupled_root = coupled_arena.push_binary(OpKind::Mul, app, two_c);
        let coupled_plans = ApplicationSearch::new(&coupled_arena, coupled_root, extent)
            .model(&model)
            .with_oracle(&factored_oracle)
            .search()
            .expect("coupled ApplicationSearch");
        assert_eq!(
            coupled_plans[0].held, 0,
            "coupled warp (x + y, y) must collapse the X cut and revert to inlining"
        );
    }
}
