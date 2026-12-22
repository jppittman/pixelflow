//! Application search. Each call class contains a named composite and
//! its expansion. Only the extractor sees tile-local facts and prices.
use super::super::{Job, OptimizationError, optimize_runtime, saturated_for};
use super::{Frozen, TilePlan, runtime_optimizer, score};
use crate::egraph::{
    CostFunction, CostModel, ENode,
    extract::{Pricing, extract_dag_over},
};
use pixelflow_ir::{
    ExprArena, ExprData, ExprId, Kernel, KernelKey, KernelRef, KernelStore, LatticeShape, Lit,
    Node, OpKind, Term, Variance,
    arena::{UniformDecl, UniformIdentity},
    variance,
};
use std::collections::BTreeMap;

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

struct Prices {
    base: CostModel,
    calls: BTreeMap<KernelKey, usize>,
}
impl CostFunction for Prices {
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
    callee: KernelRef,
    args: [ExprId; 2],
}
struct Body {
    arena: ExprArena,
    root: ExprId,
    work: u128,
    variance: Variance,
}

/// Compare early expansion with late linking in the same e-class.
/// Caller and child may capture uniforms and tables. Nested calls in
/// arguments have their own e-classes. Each child is also extracted for
/// its projected argument domain. Only complete pointwise tiles are legal.
pub fn applications(a: &ExprArena, root: ExprId, extent: [u32; 2]) -> Vec<ApplicationPlan> {
    assert!(extent.iter().all(|n| (1..=1 << 23).contains(n)));
    if !a.term(root).node().names_a_kernel() {
        return super::discover(a, root, extent)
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
    search(a.term(root), extent, partition).expect("application search admission")
}

// The renderer supplies one physical traversal. Tile-local substitutions
// require an outer driver and must never leak into that program.
pub(in crate::runtime) fn frame(
    term: Term<'_>,
    shape: LatticeShape,
) -> Option<Result<(ExprArena, ExprId), OptimizationError>> {
    if !term
        .node()
        .descendants()
        .any(|n| matches!(*n.get(), ExprData::Apply(_)))
    {
        return None;
    }
    // Closed reductions can move as a unit. Never lift a call out of a
    // binder it reads, or substitute before symbolic differentiation.
    if !closed_calls(term) {
        return None;
    }
    Some(search(term, shape.extent(), |_, _, _| None).map(|plans| {
        let p = plans.into_iter().next().expect("frame traversal").plan;
        (p.arena, p.root)
    }))
}

fn closed_calls(term: Term<'_>) -> bool {
    !term
        .node()
        .descendants()
        .any(|n| matches!(*n, ExprData::Apply(_)) && n.free_index().is_some())
        && super::linked_all(term, |n| !matches!(*n, ExprData::Op(OpKind::Dwrt)))
}

pub(super) fn search(
    term: Term<'_>,
    extent: [u32; 2],
    factor: impl Fn(Node<'_, ExprData>, Variance, [u32; 2]) -> Option<(usize, u32)>,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    search_with(
        term,
        extent,
        Hooks {
            factor,
            offer: |_: &KernelRef, _: &ExprArena, _: [ExprId; 2]| None,
            opening: Opening::Every,
        },
    )
}

/// Which calls a search opens into the caller's graph, beside their opaque
/// leaf.
#[derive(Clone, Copy)]
enum Opening {
    /// Every call. The exact search compiles what it extracts, so a constant
    /// argument folding through a callee is found here or nowhere.
    Every,
    /// Only a call whose expansion reaches another call. The planner prices
    /// a call as its own optimized body or an offered read, and links that
    /// body back into the residual it hands the compile, which then sees
    /// through it. Opening a body with no call to reach only explores the
    /// whole callee in the caller's graph — for a drawing, thousands of
    /// classes, capped inside the first round (O1 of
    /// docs/language/2026-09-09-composition-is-linking.md).
    Reachable,
}

/// What varies between the searches over one term: how a coordinate
/// factors, what a site may be replaced by, and which calls are opened.
struct Hooks<F, O> {
    factor: F,
    offer: O,
    opening: Opening,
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
    offer: impl FnMut(&KernelRef, &ExprArena, [ExprId; 2]) -> Option<Bake>,
) -> Result<ApplicationPlan, OptimizationError> {
    assert!(
        closed_calls(term),
        "reconstruction requires closed calls after differentiation"
    );
    let mut plans = search_with(
        term,
        extent,
        Hooks {
            factor: |_: Node<'_, ExprData>, _: Variance, _: [u32; 2]| None,
            offer,
            opening: Opening::Reachable,
        },
    )?;
    Ok(plans.pop().expect("frame traversal"))
}

fn search_with(
    term: Term<'_>,
    extent: [u32; 2],
    hooks: Hooks<
        impl Fn(Node<'_, ExprData>, Variance, [u32; 2]) -> Option<(usize, u32)>,
        impl FnMut(&KernelRef, &ExprArena, [ExprId; 2]) -> Option<Bake>,
    >,
) -> Result<Vec<ApplicationPlan>, OptimizationError> {
    let Hooks {
        factor,
        mut offer,
        opening,
    } = hooks;
    let mut optimizer = runtime_optimizer(LatticeShape::new(extent));
    // The search builds, so it builds in an arena of its own: the term, and
    // what it reaches, spliced once.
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
        use pixelflow_ir::passes::{expand_refs, open_calls};
        let mut opened = source.clone();
        let mut r = open_calls(&mut opened, root, |_, _, _| {});
        while opened.at(r).names_a_kernel() {
            let mut inner = vec![];
            r = open_calls(&mut opened, r, |callee, args, _| {
                inner.push((callee.clone(), args))
            });
            for (callee, args) in inner {
                if args.iter().any(|&arg| opened.free_index(arg).is_some()) {
                    continue;
                }
                let [x, y] = args.map(|arg| {
                    let arg = expand_refs(&mut opened, arg);
                    source.splice(&opened, arg)
                });
                exposed.insert(source.push_apply(callee, x, y));
            }
        }
    }
    let a = &source;
    let var = variance::table(a.dag());
    let mut calls = BTreeMap::new();
    let mut partitions = BTreeMap::new();
    let mut widths = [vec![extent[0]], vec![extent[1]]];
    let mut caller = ExprArena::new();
    let mut cuts = vec![];
    let mut leaves = BTreeMap::new();
    let mut alternatives = vec![];
    for n in a.dag().iter() {
        let id = a.id_of(n);
        if let ExprData::Ref(referent) = n.get() {
            cuts.push((id, caller.splice_term(referent.kernel().linked().term())));
            continue;
        }
        let (ExprData::Apply(callee), &[x, y]) = (n.get(), &*n.kids()) else {
            continue;
        };
        let [x, y] = [x, y].map(|arg| a.id_of(arg));
        for arg in [x, y] {
            let proof = partitions
                .entry(arg)
                .or_insert_with(|| factor(a.at(arg), var[a.at(arg)], extent));
            if let Some((axis, d)) = *proof
                && !widths[axis].contains(&d)
            {
                widths[axis].push(d);
            }
        }
        let mut unit = ExprArena::new();
        let entry = unit.splice(a, id);
        let leaf_ref = KernelStore::intern(&Kernel::from_parts(unit, entry));
        let key = leaf_ref.key();
        leaves.insert(key, (leaf_ref.clone(), var[a.at(id)]));
        let leaf = caller.push_ref(leaf_ref);
        // A call is an optimization unit, an opaque leaf; which calls are
        // also opened is the search's `Opening`. A call indexed by a fold's
        // binder is never a site (see the exposure above), so only a closed
        // one is something to reach; and a call exposed inside another's
        // body needs its expansion, since the union is what connects its
        // leaf to the linked expansion around it.
        let holds_a_call = callee.kernel().root().descendants().any(|n| {
            matches!(*n, ExprData::Apply(_))
                && n.kids().iter().all(|arg| arg.free_index().is_none())
        });
        let opened = match opening {
            Opening::Every => true,
            Opening::Reachable => holds_a_call || exposed.contains(&id),
        };
        if opened {
            let args = [x, y].map(|arg| caller.splice_replacing(a, arg, &cuts));
            let r = caller.splice_term(callee.kernel().linked().term());
            let expansion = caller.warp(r, args);
            alternatives.push((leaf, expansion));
        }
        cuts.push((id, leaf));
        calls.insert(
            key,
            Call {
                callee: callee.clone(),
                args: [x, y],
            },
        );
    }
    let outer = caller.splice_replacing(a, root, &cuts);
    let alternatives: Vec<_> = alternatives
        .into_iter()
        .map(|(leaf, expansion)| (caller.at(leaf), caller.at(expansion)))
        .collect();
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
    // Key the child selection by the surviving formal axes and the caller's
    // traversal. Equal extents alone cannot distinguish a transpose.
    // Several sites can share a coordinate. Expand it once across all
    // schedules, even when the coordinate itself contains applications.
    let mut expanded = a.clone();
    let coordinates: BTreeMap<_, _> = partitions
        .keys()
        .map(|&arg| (arg, pixelflow_ir::passes::expand_refs(&mut expanded, arg)))
        .collect();
    let mut bodies = BTreeMap::new();
    let mut plans = vec![];
    for &w in &widths[0] {
        for &h in &widths[1] {
            let tile = [w, h];
            let shape = LatticeShape::new(tile);
            let mut prices = Prices {
                base: CostModel::latency_prior(),
                calls: BTreeMap::new(),
            };
            let mut facts = vec![];
            let mut blocks = BTreeMap::new();
            let mut sampled = std::collections::BTreeSet::new();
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
                let deps = variance::table(body.dag());
                let actual = args.map(|arg| deps[body.at(arg)]);
                let pullback = |formal: Variance| {
                    let [x, y] = formal.project_coordinates(actual, Variance::CONST);
                    x.union(y)
                };
                let measure = |arena: &ExprArena, root: ExprId| {
                    let formal = variance::table(arena.dag());
                    // Linking leaves the old Ref nodes in the arena. Only
                    // the extracted root's descendants execute or have a cost.
                    let work = arena
                        .at(root)
                        .descendants()
                        .map(|node| {
                            let scope = pullback(formal[node]);
                            prices.base.cost(node.kind()) as u128 * u128::from(shape.evals(scope))
                        })
                        .sum::<u128>();
                    (work, pullback(formal[arena.at(root)]))
                };
                let child = bodies
                    .entry((call.callee.key(), tile, actual.map(Variance::bits)))
                    .or_insert_with(|| -> Result<Body, OptimizationError> {
                        let k = call.callee.kernel();
                        let optimized = optimize_runtime(k.term(), child_shape(shape, actual))?;
                        let (arena, root) = &*optimized;
                        let (work, variance) = measure(arena, *root);
                        Ok(Body {
                            arena: arena.clone(),
                            root: *root,
                            work,
                            variance,
                        })
                    })
                    .as_ref()
                    .map_err(|e| *e)?;
                facts.push((key, child.variance));
                let arguments: u128 = body
                    .dag()
                    .iter()
                    .map(|n| prices.base.cost(n.kind()) as u128 * u128::from(shape.evals(deps[n])))
                    .sum();
                // The DP multiplies a leaf's unit cost by its frequency.
                let mut work = child.work;
                let mut implementation = None;
                if let Some(bake) = offer(&call.callee, &body, args) {
                    let mut read = ExprArena::new();
                    let r = read.splice_term(bake.read.term());
                    let (lookup, variance) = measure(&read, r);
                    let cost = lookup + bake.setup;
                    // Both implementations occupy the same opaque leaf.
                    // Keep only the cheaper price for the DAG competition
                    // with expansion. Never assert filtered equality.
                    if cost < work && variance == child.variance {
                        sampled.insert(key);
                        work = cost;
                        implementation = Some(bake.read);
                    }
                }
                let price = (work + arguments).div_ceil(u128::from(shape.evals(child.variance)));
                prices
                    .calls
                    .insert(key, usize::try_from(price).expect("call price overflow"));
                let r = match implementation {
                    Some(read) => body.splice_term(read.term()),
                    None => body.splice(&child.arena, child.root),
                };
                let result = body.warp(r, args);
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
            let (mut out, r) = dag.to_arena_with_refs(&view, |key| leaves[&key].0.clone());
            #[cfg(feature = "saturation-telemetry")]
            if tile == extent {
                obtained.record(dag.report, &out, r);
            }
            let (sampled, retained): (Vec<_>, Vec<_>) = out
                .dag()
                .iter()
                .filter_map(|n| match n.get() {
                    ExprData::Ref(r) => Some(r.key()),
                    _ => None,
                })
                .partition(|k| sampled.contains(k));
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
                plan: score(clean, root, extent, tile, axes),
                calls: calls.len(),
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
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};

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
        // saturation's: both planner runs share one graph. The exact search
        // opens every call (`Opening::Every`), so its graph is its own.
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
        let plan = frame(field.term(), LatticeShape::new([19, 1]))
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
