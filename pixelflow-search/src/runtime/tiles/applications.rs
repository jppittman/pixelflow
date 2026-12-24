//! Application search. Every call has a named composite. Only selected calls
//! also have an expansion. Only the extractor sees tile-local facts and prices.
use super::super::{Callees, Job, OptimizationError, Program, Run, saturated_for};
use super::cache_cost::{CacheModel, Inputs};
use super::{Frozen, TilePlan, TileProgram, Tiling, runtime_optimizer};
use crate::egraph::{
    CostFunction, CostModel, ENode,
    decision::{Extraction, SearchModel},
    extract::{Pricing, extract_dag_over},
};
use pixelflow_ir::{
    ExprArena, ExprData, ExprId, Kernel, KernelKey, KernelRef, KernelStore, LatticeShape, Lit,
    Node, OpKind, Term, Variance,
    arena::{UniformDecl, UniformIdentity},
    variance,
};
use std::collections::{BTreeMap, BTreeSet};

/// A candidate and the decisions that survived parent extraction.
pub struct ApplicationPlan {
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
        Kernel::from_parts(self.plan.arena, self.plan.root).with_reachable_buffers_from(field)
    }
}

struct Prices {
    base: CostModel,
    model: CacheModel,
    calls: BTreeMap<KernelKey, usize>,
}
impl CostFunction for Prices {
    fn trips(&self, header: pixelflow_ir::FoldHeader) -> u64 {
        self.base.trips(header)
    }

    fn extraction(&self) -> &Extraction {
        self.base.extraction()
    }

    fn node_cost(&self, node: &ENode, parent: Option<OpKind>) -> usize {
        match node {
            ENode::Ref { key } => self.calls[key],
            _ => self.base.node_cost(node, parent),
        }
    }
}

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
pub(super) fn partition(
    n: Node<'_, ExprData>,
    v: Variance,
    extent: [u32; 2],
) -> Option<(usize, u32)> {
    let axis = if v == Variance::X {
        0
    } else if v == Variance::Y {
        1
    } else {
        return None;
    };
    let len = extent[axis];
    let at = |i: u32| {
        sample(n, axis as u8, i as f32 + 0.5)?
            .real()
            .map(f32::to_bits)
    };
    let step = (1..len).find(|&i| at(i) != Some(0f32.to_bits()))?;
    if step < 2 || !len.is_multiple_of(step) {
        return None;
    }
    (0..len)
        .all(|i| at(i) == Some(((i / step) as f32).to_bits()))
        .then_some((axis, step))
}

struct Call {
    leaf: ExprId,
    callee: KernelRef,
    local: Kernel,
    args: [ExprId; 2],
}

/// An application k ∘ g. The local body k can be shared by every use of
/// this definition. Each argument of g is a term in the caller's domain.
#[derive(Clone, Copy)]
pub struct Application<'a> {
    call: &'a Call,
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
        &self.call.local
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
    shape: LatticeShape,
    costs: &CostModel,
) -> (u128, Variance) {
    let work = super::work::Work::new(arena, shape, costs);
    let root = arena.at(root);
    (work.total(root), work.scope(root))
}

// The parent extractor prices an opaque leaf on its own. Before linking,
// compare the live choices together. An operation disappears only when
// its last user leaves. Neither a rejected leaf nor a dead site is a user.
fn shared_reads(
    caller: Term<'_>,
    live: &[KernelKey],
    links: &mut BTreeMap<KernelKey, (ExprArena, ExprId)>,
    direct: &BTreeMap<KernelKey, (ExprId, Bake)>,
    Pricing { shape, costs }: Pricing<'_, Prices>,
) -> BTreeSet<KernelKey> {
    let Prices {
        base: costs, model, ..
    } = costs;
    if direct.is_empty() {
        return BTreeSet::new();
    }
    struct Site {
        key: KernelKey,
        body: ExprId,
        read: ExprId,
        setup: u128,
        producer: usize,
    }
    // Two warps can demand the same physical plane. A shared charge
    // requires both the same binding identity and the same amortization.
    // Keep independent charges where the offer names no single plane.
    let mut planes = BTreeMap::new();
    let mut pool = ExprArena::new();
    let mut fixed = Vec::new();
    let mut sites = Vec::new();
    for &key in live {
        let (arena, result) = &links[&key];
        let root = pool.splice(arena, *result);
        if let Some((body, bake)) = direct.get(&key) {
            let index = sites.len();
            let producer = match bake.read.buffers() {
                [plane] => *planes.entry((plane.id, bake.setup)).or_insert(index),
                _ => index,
            };
            sites.push(Site {
                key,
                body: pool.splice(arena, *body),
                read: root,
                setup: model.materialize_traced(
                    Inputs {
                        setup: bake.setup,
                        ..Inputs::default()
                    },
                    &costs.extraction.trace,
                ),
                producer,
            });
        } else {
            fixed.push(root);
        }
    }
    if sites.is_empty() {
        return BTreeSet::new();
    }
    // Price only implementations. The caller still has opaque leaves and
    // pins the operations it already performs outside those leaves.
    let work = super::work::Work::new(&pool, shape, costs);
    fixed.push(pool.splice_term(caller));
    // Keep the price of an operation fixed while ownership changes.
    // Arithmetic shared with the original program belongs to that program.
    // Only work introduced exclusively by lookups uses the read coefficient.
    let mut original = pool.dag().side_table(false);
    let mut scratch = pool.dag().scratch();
    for site in &sites {
        for n in pool.at(site.body).descendants_in(&mut scratch) {
            original[n] = true;
        }
    }
    let cost = |n| {
        let units = work.price(n);
        let trace = &costs.extraction.trace;
        if original[n] {
            model.direct_traced(
                Inputs {
                    residual: units,
                    ..Inputs::default()
                },
                trace,
            )
        } else {
            model.materialize_traced(
                Inputs {
                    read: units,
                    ..Inputs::default()
                },
                trace,
            )
        }
    };
    // Try both starting points. Two reads can pay for themselves together
    // even when neither can eliminate a shared operation on its own.
    let sweep = |start_sampled: bool| {
        let mut users = pool.dag().side_table(0usize);
        let mut scratch = pool.dag().scratch();
        for &root in &fixed {
            for n in pool.at(root).descendants_in(&mut scratch) {
                users[n] += 1;
            }
        }
        let mut price = 0u128;
        let mut readers = vec![0usize; sites.len()];
        for s in &sites {
            let root = if start_sampled {
                if readers[s.producer] == 0 {
                    price = price
                        .checked_add(s.setup)
                        .expect("plane setup exceeds u128");
                }
                readers[s.producer] += 1;
                s.read
            } else {
                s.body
            };
            for n in pool.at(root).descendants_in(&mut scratch) {
                if users[n] == 0 {
                    price = price
                        .checked_add(cost(n))
                        .expect("application work exceeds u128");
                }
                users[n] += 1;
            }
        }
        let mut reads = BTreeSet::new();
        for s in &sites {
            let old = if start_sampled {
                readers[s.producer] = readers[s.producer]
                    .checked_sub(1)
                    .expect("missing plane reader");
                s.read
            } else {
                s.body
            };
            for n in pool.at(old).descendants_in(&mut scratch) {
                users[n] = users[n].checked_sub(1).expect("missing application user");
            }
            let mut extra = |root| {
                pool.at(root)
                    .descendants_in(&mut scratch)
                    .filter(|&n| users[n] == 0)
                    .map(cost)
                    .try_fold(0u128, u128::checked_add)
                    .expect("marginal work exceeds u128")
            };
            let body = extra(s.body);
            let read = extra(s.read)
                .checked_add(if readers[s.producer] == 0 { s.setup } else { 0 })
                .expect("read and setup exceed u128");
            price = price
                .checked_sub(if start_sampled { read } else { body })
                .expect("marginal cost exceeded the current plan")
                .checked_add(read.min(body))
                .expect("selected work exceeds u128");
            let chosen = if read < body {
                reads.insert(s.key);
                readers[s.producer] += 1;
                s.read
            } else {
                s.body
            };
            for n in pool.at(chosen).descendants_in(&mut scratch) {
                users[n] += 1;
            }
        }
        (price, reads.len(), reads)
    };
    let (_, _, selected) = sweep(false).min(sweep(true));
    for s in sites {
        if !selected.contains(&s.key) {
            links.get_mut(&s.key).expect("missing direct call").1 = direct[&s.key].0;
        }
    }
    selected
}

/// Compare early expansion with late linking in the same e-class.
/// Caller and child may capture uniforms and tables. Nested calls in
/// arguments have their own e-classes. Each child is also extracted for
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
    assert!(
        extent.iter().all(|n| (1..=1 << 23).contains(n)),
        "pixel centers must be exact"
    );
    if !a.term(root).node().names_a_kernel() {
        return super::discover_with_search(a, root, extent, model)
            .into_iter()
            .map(|plan| ApplicationPlan {
                plan,
                calls: 0,
                held: 0,
                retained_callees: Vec::new(),
                sampled: vec![],
                #[cfg(test)]
                saturation: None,
            })
            .collect();
    }
    search_with_model(a.term(root), extent, partition, model).expect("application search admission")
}

// The renderer supplies one physical traversal. Tile-local substitutions
// require an outer driver and must never leak into that program.
pub(in crate::runtime) fn frame(
    term: Term<'_>,
    shape: LatticeShape,
    callees: &mut Callees<'_>,
) -> Option<Result<(ExprArena, ExprId), OptimizationError>> {
    // Direct references have the identity coordinate map. Where none
    // merits opening, keep the parallel unit walk. It also owns nested
    // units, whose individual saturation budgets must be preserved.
    let costs = &callees.model.costs;
    let calls = &callees.model.calls;
    let has_warp = term
        .node()
        .descendants()
        .any(|n| matches!(*n, ExprData::Apply(_)));
    let mut nested = false;
    if !has_warp {
        if matches!(*term.node(), ExprData::Ref(_)) {
            return None;
        }
        let mut choice = false;
        for node in term.node().descendants() {
            if let ExprData::Ref(k) = node.get() {
                let body = k.kernel().root();
                if body.free_index().is_some() {
                    return None;
                }
                // The search opens a name that holds another to reach the
                // inner one. A large one keeps its own saturation budget.
                if body.names_a_kernel() {
                    if !CallSite::OPAQUE.worth_opening(&k.kernel().linked(), costs, calls) {
                        return None;
                    }
                    nested = true;
                    continue;
                }
                // With a positive sharing incentive only the whole caller
                // can decide. Do not reject a site before that census.
                choice |= calls.hold.shared_factors > calls.open.shared_factors
                    || CallSite::OPAQUE.worth_opening(k.kernel(), costs, calls);
            }
        }
        if !choice && !nested {
            return None;
        }
    }
    // Closed reductions can move as a unit. Never lift a call out of a
    // binder it reads, or substitute before symbolic differentiation.
    if !closed_calls(term) {
        return None;
    }
    let opened = exact(term, shape.extent(), |_, _, _| None, callees).map(|plans| {
        let p = plans.into_iter().next().expect("frame traversal").plan;
        (p.arena, p.root)
    });
    if !nested {
        return Some(opened);
    }
    Some(opened.and_then(|opened| {
        let run = Run::new(shape, saturated_for).with_search(callees.model);
        let apart = Program::of(term).optimize(run)?;
        Ok(cheaper(apart, opened, |(arena, root)| {
            measured(arena, *root, shape, &callees.model.costs).0
        }))
    }))
}

/// Of two implementations of one program, the one that does less `work`, and
/// `first` when neither does.
///
/// A name that holds another name is opened to reach the inner one, so the
/// caller's graph has no leaf for it and extraction cannot choose to keep it.
/// The choice is made here instead, between whole programs.
fn cheaper(
    first: (ExprArena, ExprId),
    second: (ExprArena, ExprId),
    work: impl Fn(&(ExprArena, ExprId)) -> u128,
) -> (ExprArena, ExprId) {
    if work(&second) < work(&first) {
        second
    } else {
        first
    }
}

fn closed_calls(term: Term<'_>) -> bool {
    !term
        .node()
        .descendants()
        .any(|n| matches!(*n, ExprData::Apply(_)) && n.free_index().is_some())
        && super::linked_all(term, |n| !matches!(*n, ExprData::Op(OpKind::Dwrt)))
}

#[cfg(test)]
fn search(
    term: Term<'_>,
    extent: [u32; 2],
    factor: impl Fn(Node<'_, ExprData>, Variance, [u32; 2]) -> Option<(usize, u32)>,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    search_with_model(term, extent, factor, SearchModel::production())
}

pub(super) fn search_with_model(
    term: Term<'_>,
    extent: [u32; 2],
    factor: impl Fn(Node<'_, ExprData>, Variance, [u32; 2]) -> Option<(usize, u32)>,
    model: &SearchModel,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    exact(term, extent, factor, &mut Callees::new(model))
}

fn exact(
    term: Term<'_>,
    extent: [u32; 2],
    factor: impl Fn(Node<'_, ExprData>, Variance, [u32; 2]) -> Option<(usize, u32)>,
    callees: &mut Callees<'_>,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    search_with(
        Sites::nested(term),
        extent,
        Hooks {
            factor,
            offer: |_: Application<'_>| None,
            model: callees.model,
            opening: Opening::Selective(callees),
        },
    )
}

/// Which calls a search opens into the caller's graph, beside their opaque
/// leaf.
enum Opening<'a, 's> {
    /// Offer small bodies to the caller for cross-boundary simplification.
    Selective(&'a mut Callees<'s>),
    /// Only a call whose expansion reaches another call. The planner prices
    /// the linked expression or an offered read. Compilation optimizes
    /// the selected residual. Opening a terminal body here explores the
    /// whole callee in the caller's graph — for a drawing, thousands of
    /// classes, capped inside the first round (O1 of
    /// docs/language/2026-09-09-composition-is-linking.md).
    Reachable,
}

/// Only the economic decision is tunable. Unsupported operations never
/// enter the saturation graph, even with an unlimited search allowance.
/// What the caller knows about one call that could be opened.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CallSite {
    arguments: Arguments,
    /// Factors the body shares with the rest of the caller.
    shared: usize,
    crossing: Crossing,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Arguments {
    Computed,
    /// At least one is a literal, which the body could fold.
    Literal,
}

/// Why this body might be useful in the caller. A parent may also take
/// a named coordinate. Account for its expansion exactly once.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Crossing {
    Ordinary,
    Parent,
    Coordinate,
}

impl CallSite {
    /// A call about which nothing favourable is known.
    const OPAQUE: Self = Self {
        arguments: Arguments::Computed,
        shared: 0,
        crossing: Crossing::Ordinary,
    };

    fn worth_opening(self, body: &Kernel, costs: &CostModel, model: &CacheModel) -> bool {
        let Self {
            arguments,
            shared,
            crossing,
        } = self;
        let mut inputs = Inputs {
            shared_factors: shared as u128,
            calls: 1,
            literals: u128::from(arguments == Arguments::Literal),
            ..Inputs::default()
        };
        let trace = &costs.extraction.trace;
        let can_prune = crossing == Crossing::Ordinary
            && !trace.enabled()
            && model.open.body_work >= model.hold.body_work;
        let mut has_fold = false;
        for node in body.root().descendants() {
            has_fold |= matches!(*node, ExprData::Reduce(_));
            if let ExprData::Op(op) = *node
                && !crate::egraph::Vocabulary::Runtime.admits(op)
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
            inputs.body_work = super::Frequencies::rows(LatticeShape::POINT).price(&matrix, costs);
        }
        match crossing {
            Crossing::Ordinary => {}
            Crossing::Parent => inputs.parent_work = inputs.body_work,
            Crossing::Coordinate => inputs.coordinate_work = inputs.body_work,
        }
        model.opens_traced(inputs, trace)
    }
}

/// What varies between the searches over one term: how a coordinate
/// factors, what a site may be replaced by, and which calls are opened.
struct Hooks<'a, 's, F, O> {
    factor: F,
    offer: O,
    opening: Opening<'a, 's>,
    model: &'s SearchModel,
}

/// An authorized implementation of a named call in its local coordinates.
pub struct Bake {
    /// Filtered read from a prospective plane.
    pub read: Kernel,
    /// Amortized setup cost per frame.
    pub setup: u128,
}

/// Offer filtered implementations only after exact saturation.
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

/// Offer implementations for applications after exact saturation. All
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
    Sites::nested(term).repeated(extent, offer)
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
    Sites::nested(term).with_search(extent, model, |site| {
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
    fn nested(term: Term<'_>) -> Self {
        let mut source = ExprArena::new();
        let root = source.splice_term(term);
        // Calls this search exposed from inside another call's body.
        let mut exposed = std::collections::BTreeSet::new();
        // A parent expansion can expose another call. Give that subexpression
        // its own exact alternative in caller coordinates, even under a Ref.
        if source.dag().iter().any(|n| match n.get() {
            ExprData::Apply(r) | ExprData::Ref(r) => r.kernel().root().names_a_kernel(),
            _ => false,
        }) {
            use pixelflow_ir::passes::{expand_refs_many, open_calls};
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
        Self {
            source,
            root,
            exposed,
        }
    }

    pub(super) fn repeated(
        self,
        extent: [u32; 2],
        offer: impl FnMut(Application<'_>) -> Option<Bake>,
    ) -> Result<ApplicationPlan, OptimizationError> {
        self.with_model(extent, CacheModel::default(), offer)
    }

    pub(super) fn with_model(
        self,
        extent: [u32; 2],
        model: CacheModel,
        offer: impl FnMut(Application<'_>) -> Option<Bake>,
    ) -> Result<ApplicationPlan, OptimizationError> {
        self.with_search(
            extent,
            &SearchModel {
                calls: model,
                ..SearchModel::default()
            },
            offer,
        )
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
                factor: |_: Node<'_, ExprData>, _: Variance, _: [u32; 2]| None,
                offer,
                opening: Opening::Reachable,
                model,
            },
        )?;
        Ok(plans.pop().expect("frame traversal"))
    }
}

fn search_with(
    sites: Sites,
    extent: [u32; 2],
    hooks: Hooks<
        '_,
        '_,
        impl Fn(Node<'_, ExprData>, Variance, [u32; 2]) -> Option<(usize, u32)>,
        impl FnMut(Application<'_>) -> Option<Bake>,
    >,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    let Hooks {
        factor,
        mut offer,
        mut opening,
        model,
    } = hooks;
    let search = model;
    let mut optimizer = runtime_optimizer(LatticeShape::new(extent)).model(search);
    let costs = &search.costs;
    let model = search.calls;
    let Sites {
        mut source,
        root,
        exposed,
    } = sites;
    // A Ref applies a definition to the current coordinates. Keep the
    // actual coordinate nodes for costing and for local extraction.
    let identity = [source.push_var(0), source.push_var(1)];
    let a = &source;
    let var = variance::table(a.dag());
    // Suppress even this census when its coefficient cancels. Pricing
    // the emitted DAG always counts shared arithmetic exactly once.
    let sharing = (search.trace().enabled()
        || model.hold.shared_factors != model.open.shared_factors)
        .then(|| {
            let ids = a
                .dag()
                .iter()
                .filter(|n| matches!(n.get(), ExprData::Apply(_) | ExprData::Ref(_)))
                .map(|n| a.id_of(n));
            super::frontier::shared_factors(a, ids, identity, &var)
        });
    let mut calls = BTreeMap::new();
    let mut caller = ExprArena::new();
    let mut cuts = vec![];
    let mut leaves = BTreeMap::new();
    let mut alternatives = vec![];
    let mut decisions = BTreeMap::new();
    let mut boundaries = BTreeMap::new();
    // Cache only unwarped bodies. Argument maps, demand and child
    // extraction depend on the site or traversal. A concrete reference
    // identifies both the code and its captured bindings.
    let mut definitions = BTreeMap::new();
    let mut resolve = |k: &KernelRef| {
        definitions
            .entry(k.key())
            .or_insert_with(|| {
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
        let (callee, [x, y]) = match (n.get(), &*n.kids()) {
            (ExprData::Apply(k), &[x, y]) => (k, [a.id_of(x), a.id_of(y)]),
            (ExprData::Ref(k), _) if !k.kernel().root().names_a_kernel() => (k, identity),
            (ExprData::Ref(k), _) => {
                // Expose any inner call at the original coordinates. Its
                // expansion is cut back to the priced leaf below.
                cuts.push((id, caller.splice_term(resolve(k).0.term())));
                continue;
            }
            _ => continue,
        };
        let leaf_ref = if matches!(*n, ExprData::Ref(_)) {
            callee.clone()
        } else {
            let mut unit = ExprArena::new();
            let entry = unit.splice(a, id);
            KernelStore::intern(&Kernel::from_parts(unit, entry))
        };
        let key = leaf_ref.key();
        leaves.insert(key, (leaf_ref.clone(), var[a.at(id)]));
        let leaf = caller.push_ref(leaf_ref);
        // Expose parent structure to reach nested sites. For an expensive
        // terminal body, use its interned expansion only to locate the
        // boundary in that structure, never to seed the e-graph.
        let (local, parent) = resolve(callee);
        let nested = exposed.contains(&id);
        if parent || nested || matches!(opening, Opening::Selective(_)) {
            let arguments = if [x, y]
                .iter()
                .any(|&arg| matches!(a.at(arg).get(), ExprData::Const(_)))
            {
                Arguments::Literal
            } else {
                Arguments::Computed
            };
            // A named input also crosses a boundary. Expose the composition
            // in exact search so shared coordinate arithmetic (e.g. cell
            // metrics feeding an atlas lookup) can fold in the caller.
            let composed = matches!(opening, Opening::Selective(_))
                && [x, y].iter().any(|&arg| a.at(arg).names_a_kernel());
            let shared = sharing.as_ref().map_or(0, |counts| counts[n]);
            let crossing = if parent {
                Crossing::Parent
            } else if composed {
                Crossing::Coordinate
            } else {
                Crossing::Ordinary
            };
            let site = CallSite {
                arguments,
                shared,
                crossing,
            };
            let open = *decisions
                .entry((callee.key(), site))
                .or_insert_with(|| site.worth_opening(&local, costs, &model));
            if open || nested {
                let args = [x, y].map(|arg| caller.splice_replacing(a, arg, &cuts));
                let r = caller.splice_term(local.term());
                let expansion = caller.warp(r, args);
                if open {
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
                local,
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
    let mut alternatives: Vec<_> = alternatives
        .into_iter()
        .map(|(leaf, expansion)| (caller.at(leaf), caller.at(expansion)))
        .collect();
    let reached = crate::egraph::budget_expansions(
        caller.term(outer),
        &mut alternatives,
        search,
        |classes| {
            optimizer
                .limits_for(crate::egraph::InputSize { classes })
                .minted
        },
    );
    // A child exposed while considering a parent is not necessarily in
    // the admitted graph. An opaque cache entry can be shared with a job
    // that never discovered that child. Only project and price live sites.
    let discovered = calls.len();
    calls.retain(|_, call| reached[caller.at(call.leaf)]);
    leaves.retain(|key, _| calls.contains_key(key));
    let job = Job {
        term: caller.term(outer),
        leaves: &leaves,
        alternatives: &alternatives,
    };
    let canon = job.term.canonical();
    let obtained = saturated_for(&job, &canon, &mut optimizer)
        .map_err(|reason| OptimizationError::Admission { unit: None, reason })?;
    let frozen = obtained.saturated.frozen.problem();
    let graph = frozen.egraph();
    let class = frozen.root();
    // Several sites can share a coordinate. Expand it once across all
    // schedules, even when the coordinate itself contains applications.
    let mut expanded = a.clone();
    let mut partitions = BTreeMap::new();
    let mut widths = [vec![extent[0]], vec![extent[1]]];
    for arg in calls.values().flat_map(|c| c.args).collect::<BTreeSet<_>>() {
        let proof = factor(a.at(arg), var[a.at(arg)], extent);
        if let Some((axis, d)) = proof
            && !widths[axis].contains(&d)
        {
            widths[axis].push(d);
        }
        partitions.insert(arg, proof);
    }
    let mut args: Vec<_> = partitions.keys().copied().collect();
    pixelflow_ir::passes::expand_refs_many(&mut expanded, &mut args);
    let coordinates: BTreeMap<_, _> = partitions.keys().copied().zip(args).collect();
    let mut plans = vec![];
    for &w in &widths[0] {
        for &h in &widths[1] {
            let tile = [w, h];
            let shape = LatticeShape::new(tile);
            let mut prices = Prices {
                base: costs.clone(),
                model,
                calls: BTreeMap::new(),
            };
            let mut facts = vec![];
            let mut blocks = BTreeMap::new();
            let mut direct = BTreeMap::new();
            let mut links = BTreeMap::new();
            for (&key, call) in &calls {
                let mut body = ExprArena::new();
                let args = call.args.map(|arg| {
                    if let Some((axis, step)) = partitions[&arg]
                        && tile[axis] == step
                    {
                        let decl = *blocks.entry(axis).or_insert_with(|| UniformDecl {
                            id: UniformIdentity::mint(),
                            default: Some(0.),
                        });
                        let slot = body.declare_uniform(decl);
                        return body.push_uniform(slot);
                    }
                    body.splice(&expanded, coordinates[&arg])
                });
                // A tile replaces a partition coordinate by a uniform.
                // Other arguments keep the caller's already known scopes.
                let actual = call.args.map(|arg| match partitions[&arg] {
                    Some((axis, step)) if tile[axis] == step => Variance::CONST,
                    _ => var[a.at(arg)],
                });
                // Repeated-frame planning has already exposed the nested
                // sites in the caller. Recursively searching those sites
                // here would saturate alternatives even for bodies later
                // replaced by a table. Exact compilation still extracts
                // each child on the traversal of its surviving axes.
                let r = match &mut opening {
                    Opening::Reachable => body.splice_term(call.local.term()),
                    Opening::Selective(callees) => {
                        // Only the child's own traversal is reusable. Keep
                        // this caller's argument substitution and price local.
                        let child = callees.extract(&call.callee, child_shape(shape, actual))?;
                        body.splice(&child.0, child.1)
                    }
                };
                let mut result = body.warp(r, args);
                let (mut work, scope) = measured(&body, result, shape, &prices.base);
                facts.push((key, scope));
                if let Some(bake) = offer(Application {
                    call,
                    caller: &body,
                    args,
                }) {
                    let r = body.splice_term(bake.read.term());
                    let read = body.warp(r, args);
                    let (lookup, variance) = measured(&body, read, shape, &prices.base);
                    let prices = model.score_traced(
                        Inputs {
                            removed: work,
                            read: lookup,
                            setup: bake.setup,
                            ..Inputs::default()
                        },
                        search.trace(),
                    );
                    let cost = prices.materialize;
                    // Both implementations occupy the same opaque leaf.
                    // Never assert filtered equality.
                    if variance == scope {
                        // The independent minimum is a quote to the caller.
                        // The joint decision happens after extraction.
                        direct.insert(key, (result, bake));
                        work = prices.direct.min(cost);
                        result = read;
                    }
                }
                // Like CostModel::fold_cost, keep the maximum price for
                // a nest whose projected work exceeds the model's range.
                // The DP multiplies a leaf's unit cost by its frequency.
                let price = work.div_ceil(u128::from(shape.evals(scope)));
                prices.calls.insert(
                    key,
                    usize::try_from(price.min(usize::MAX as u128)).expect("bounded call price"),
                );
                links.insert(key, (body, result));
            }
            let view = graph.projected(facts);
            let problem = Frozen::new(&view, class);
            let dag = extract_dag_over(
                problem.problem(),
                &Pricing {
                    costs: &prices,
                    shape,
                },
            );
            let (out, r) = dag.to_arena_with_refs(&view, |key| leaves[&key].0.clone());
            // A frozen graph with opaque calls can be shared by callers
            // with different uniform and buffer identities. Restore the
            // current names before measuring sharing or linking any body.
            let frozen = &obtained.saturated;
            let (mut out, r) =
                if frozen.uniforms == canon.uniforms && frozen.buffers == canon.buffers {
                    (out, r)
                } else {
                    job.restore_names(frozen, &canon, out, r)
                };
            #[cfg(feature = "saturation-telemetry")]
            if tile == extent {
                obtained.record(dag.report, &out, r);
            }
            let live: Vec<_> = out
                .at(r)
                .descendants()
                .filter_map(|n| match n.get() {
                    ExprData::Ref(r) => Some(r.key()),
                    _ => None,
                })
                .collect();
            let selected = shared_reads(
                out.term(r),
                &live,
                &mut links,
                &direct,
                Pricing {
                    shape,
                    costs: &prices,
                },
            );
            let (sampled, retained): (Vec<_>, Vec<_>) =
                live.into_iter().partition(|k| selected.contains(k));
            let callee = |key| calls[&key].callee.key();
            let retained_callees: Vec<_> = retained.into_iter().map(callee).collect();
            let linked = pixelflow_ir::passes::link(&mut out, r, &links);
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
                plan: TileProgram {
                    arena: clean,
                    root,
                    axes,
                }
                .score(Tiling { extent, tile }, &prices.base),
                calls: discovered,
                held: retained_callees.len(),
                retained_callees,
                sampled: sampled.into_iter().map(callee).collect(),
                #[cfg(test)]
                saturation: Some(obtained.saturated.clone()),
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
fn child_shape(parent: LatticeShape, [a, b]: [Variance; 2]) -> LatticeShape {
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
        return LatticeShape::new([x, y]);
    }
    let visits = parent.evals(a.union(b));
    let outer = parent.evals(b);
    // A large two-dimensional frame may not fit on a single u32 axis.
    // Its original factorization still preserves the joint visit count.
    match (u32::try_from(visits / outer), u32::try_from(outer)) {
        (Ok(x), Ok(y)) => LatticeShape::new([x, y]),
        _ => parent,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::optimize_runtime;
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};

    #[test]
    fn two_warps_can_share_the_child_but_a_transpose_needs_the_other_shape() {
        let x = Kernel::x();
        let y = Kernel::y();
        let name = x.by_ref();
        let key = x.term().key();
        let mut callees = Callees::default();
        let wide = LatticeShape::new([17, 3]);
        let tall = LatticeShape::new([3, 17]);
        // Both parents read the same child at full rate, with different
        // coordinates. A parent may also transpose the traversal.
        for (u, v, extent) in [
            (x.abs(), y.clone(), wide.extent()),
            (x.floor(), y.clone(), wide.extent()),
            (y.clone(), x.clone(), tall.extent()),
        ] {
            let field = name.at(u, v);
            let (a, root) = callees.optimize(field.term(), wide).expect("extract warp");
            assert!(!a.at(root).names_a_kernel());
            assert_eq!(a.term(root).canonical(), field.linked().term().canonical());
            assert!(
                callees.bodies.contains_key(&(key, extent)),
                "missing {key:?} at {extent:?} in {:?}",
                callees.bodies.keys()
            );
        }
        assert_eq!(callees.bodies.len(), 2);
    }

    #[test]
    fn nested_parents_keep_the_shared_definition_and_distinct_input_identities() {
        use pixelflow_ir::Uniform;
        let x = Kernel::x();
        let y = Kernel::y();
        let inputs = [Uniform::new(1.), Uniform::new(1.)];
        let shape = LatticeShape::new([17, 3]);
        let mut callees = Callees::default();
        for input in inputs {
            let child = x.add(&input.kernel());
            let named = child.by_ref();
            let left = named.at(x.abs(), &y);
            let right = named.at(x.floor(), &y);
            let read = |k: &Kernel| k.by_ref().at(&y, &x);
            let root = read(&left).add(&read(&right));
            let (a, r) = callees.optimize(root.term(), shape).expect("nested calls");
            assert!(!a.at(r).names_a_kernel());
            assert_eq!(a.term(r).canonical().uniforms, vec![input.decl()]);
            for unit in [&left, &right, &child] {
                assert!(
                    callees.bodies.contains_key(&(unit.term().key(), [3, 17])),
                    "missing nested extraction for {:?} in {:?}",
                    unit.term().key(),
                    callees.bodies.keys()
                );
            }
        }
        assert_eq!(callees.bodies.len(), 6);
    }

    #[test]
    fn nested_shared_warps_project_only_admitted_calls() {
        let x = Kernel::x();
        let y = Kernel::y();
        let next = x.add(&Kernel::constant(1.));
        let mut p = x.mul(&x).by_ref();
        for _ in 0..2 {
            let shared = p.at(&next, &y);
            let a = shared.add(&x).by_ref();
            let b = shared.mul(&y).by_ref();
            p = a.add(&b).by_ref();
        }
        let field = p.at(&next, &y);
        let mut offered = vec![];
        let plan = repeated_sites(field.term(), [8, 2], |site| {
            offered.push(site.key());
            None
        })
        .expect("opaque parent");
        assert!(plan.calls > 1, "the candidate set must include nested uses");
        assert_eq!(offered.len(), 1, "only the outer use reached insertion");
        assert_eq!(offered, plan.retained_callees);
        let shape = LatticeShape::new([8, 2]);
        for _ in 0..2 {
            let result = optimize_runtime(field.term(), shape).expect("nested shift");
            assert!(!result.0.at(result.1).names_a_kernel());
        }
    }

    #[test]
    fn a_warp_charges_only_the_actual_shared_dependencies() {
        let shape = LatticeShape::new([32, 8]);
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
        let left = plus.at(y.clone(), x.clone());
        let right = other.at(y, x.clone());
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
            .at(y.clone(), 0.)
            .add(&body.at(y.add(&Kernel::constant(2.)), 0.));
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
        let first = base.at(&x, y.add(&Kernel::constant(1.)));
        let second = base.at(&x, y.add(&Kernel::constant(2.)));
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
        let first = k.at(y.clone(), x.clone());
        let second = k.at(x.add(&Kernel::constant(2.)), y);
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
        use crate::egraph::decision::Site;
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
        let open = |m: &SearchModel, crossing| {
            CallSite {
                crossing,
                ..CallSite::OPAQUE
            }
            .worth_opening(&large, &m.costs, &m.calls)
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
        let child = x.add(&y).at(&y, &x);
        let parent = costly(child).at(&y, &x);
        let composed = costly(x.clone()).at(y.abs().by_ref(), &x);
        let mut hold_parent = SearchModel::default();
        hold_parent.calls.hold.parent_work = 0;
        let mut hold_coordinate = SearchModel::default();
        hold_coordinate.calls.hold.coordinate_work = 0;
        for (field, changed, unrelated) in [
            (parent, &hold_parent, &hold_coordinate),
            (composed, &hold_coordinate, &hold_parent),
        ] {
            let graph = |model: &SearchModel| {
                let plan = search_with_model(field.term(), [13, 7], |_, _, _| None, model)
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
        let small = Kernel::x().add(&Kernel::y());
        let computed = CallSite::OPAQUE;
        let literal = CallSite {
            arguments: Arguments::Literal,
            ..computed
        };
        assert!(computed.worth_opening(&small, &costs, &CacheModel::default()));
        let mut model = CacheModel::default();
        model.hold.calls = 0;
        assert!(!computed.worth_opening(&small, &costs, &model));
        let large = (0..12).fold(small, |v, _| v.sin());
        model.hold.shared_factors = 1_000_000;
        assert!(
            CallSite {
                shared: 2,
                ..computed
            }
            .worth_opening(&large, &costs, &model)
        );
        assert!(!computed.worth_opening(&large, &costs, &model));
        model.hold.literals = 1_000_000;
        assert!(literal.worth_opening(&large, &costs, &model));
        assert!(!literal.worth_opening(&large, &costs, &CacheModel::default()));
        let loop_body = |i: &Kernel| Kernel::x().mul(i);
        assert!(computed.worth_opening(
            &Kernel::sum_over(2, loop_body),
            &costs,
            &CacheModel::default()
        ));
        assert!(!literal.worth_opening(
            &Kernel::sum_over(64, loop_body),
            &costs,
            &CacheModel::default()
        ));
        let call = large.at(Kernel::y(), Kernel::x());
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
        let shape = LatticeShape::new([31, 7]);
        let evaluate = |model| {
            let term = crate::runtime::optimize_runtime_with_model(call.term(), shape, model)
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
            LatticeShape::new([31, 7]),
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
        let mixed = large.by_ref().add(&small.at(y, 0.));
        let plan = search(mixed.term(), [31, 7], |_, _, _| None)
            .expect("two calls on one traversal")
            .pop()
            .unwrap();
        assert_eq!(plan.calls, 2);
        assert!(plan.retained_callees.contains(&large.term().key()));
        let graph = plan.saturation.as_ref().unwrap().frozen.problem().egraph();
        assert!(
            !(0..graph.num_classes())
                .flat_map(|i| graph.nodes(crate::egraph::EClassId::from_index(i)))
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
        let shape = LatticeShape::new([64, 48]);
        let x = Kernel::x();
        let inner = x.add(&Kernel::y()).by_ref();
        let outer = inner.mul(&Kernel::constant(3.)).by_ref();

        let cancels = outer.sub(&outer.linked());
        let (arena, root) = crate::runtime::optimize_runtime(cancels.term(), shape)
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
            let chosen = crate::runtime::optimize_runtime(around.term(), shape).unwrap();
            assert!(!chosen.0.at(chosen.1).names_a_kernel());
            assert!(work(&chosen) <= work(&apart));
        }

        // A large body keeps the budget its name reserves for it.
        let large = (0..64).fold(inner, |k, _| k.sin()).by_ref();
        assert!(frame(large.add(&x).term(), shape, &mut Callees::default()).is_none());
    }

    #[test]
    fn opaque_calls_reusing_a_saturation_keep_the_current_callers_bindings() {
        use pixelflow_ir::Uniform;
        let body = (0..12).fold(Kernel::x(), |k, _| k.sin());
        let call = body.at(Kernel::y(), 0.);
        let plan = |bias: Uniform, input: BufferDecl| {
            let mut a = ExprArena::new();
            let slot = a.declare_buffer(input);
            let x = a.push_var(0);
            let y = a.push_var(1);
            let r = a.push_gather(slot, x, y);
            let caller = call.add(&bias.kernel()).add(&Kernel::from_parts(a, r));
            let p = repeated(caller.term(), [13, 9], |_, _, _| None).unwrap();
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
        let call = body.at(Kernel::y(), Kernel::x());
        let field = call.by_ref();
        let plan = repeated(field.term(), [32; 2], |_, _, _| None).unwrap();
        assert_eq!(plan.held, 1);
        let graph = &plan.saturation.as_ref().unwrap().frozen;
        assert!(graph.problem().egraph().num_classes() < 64);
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
        let field = art.by_ref().at(Kernel::y(), Kernel::x());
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
        let body = c.cost(OpKind::Add) + c.cost(OpKind::Abs);
        let direct = c.fold_cost(art.root().fold_header().fold(), 8, body);
        let saving = 8 * (direct - c.cost(OpKind::Gather)) as u128;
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
    fn one_planner_saturation_with_and_without_reconstruction() {
        let x = Kernel::x();
        let y = Kernel::y();
        let art = Kernel::sum_over(3, |i| (0..12).fold(x.mul(&y).add(i), |v, _| v.sin()));
        let moving = art.at(x.add(&pixelflow_ir::Uniform::new(0.).kernel()), y);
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
        // Whether the read is taken is extraction's choice, never
        // saturation's: both planner runs share one graph.
        assert!(std::sync::Arc::ptr_eq(
            costly.saturation.as_ref().unwrap(),
            cheap.saturation.as_ref().unwrap()
        ));
        for plan in [exact, costly] {
            assert!(plan.sampled.is_empty());
            assert!(plan.plan.arena.buffers().is_empty());
        }
    }

    #[test]
    fn pricing_a_warp_ignores_the_names_left_behind_by_linking() {
        let x = Kernel::x();
        let mask = x.lt(&Kernel::constant(3.)).by_ref();
        let field = mask.select(&x, 0.).at(x.add(&Kernel::constant(1.)), 0.);
        let plan = frame(
            field.term(),
            LatticeShape::new([19, 1]),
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
            let frame = LatticeShape::new(extent);
            let mut domain = frame;
            for _ in 0..4 {
                domain = child_shape(domain, [xy, xy]);
                assert_eq!(domain.evals(xy), frame.evals(xy));
            }
        }
        let frame = LatticeShape::new([1920, 1080]);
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
        let call = lookup.at(bucket(Kernel::x(), 7.), bucket(Kernel::y(), 3.));
        let call = pixelflow_ir::Uniform::new(3.).kernel().add(&call);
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
}
