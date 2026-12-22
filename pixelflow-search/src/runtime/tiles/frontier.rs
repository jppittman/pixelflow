//! Static spatial frontiers, reference preservation and exact specialization.
//! The caller supplies how to read a selected plane. The compiler alone
//! chooses the cuts and constructs the residual.
use super::cache_cost::{CacheModel, Inputs, Scores};
use crate::egraph::decision::{SearchModel, Site};
use crate::runtime::temporal::{self, priority};
use core::num::NonZeroU32;
use pixelflow_ir::{ExprArena, ExprData, ExprId, Kernel, OpKind, Variance};
use std::sync::Arc;

/// A static spatial expression read by the frame program.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    /// Node in the linked arena.
    id: ExprId,
    spatial: Variance,
    /// Outermost operation.
    pub op: OpKind,
    /// Distinct work up to other independently cacheable frontier nodes.
    pub cost: usize,
    /// Priority for exploring this candidate. Final ranking prices the entire plan.
    pub priority: u128,
    /// Incoming operand edges in the shared graph.
    pub readers: usize,
}

impl Candidate {
    /// Number of samples along each axis of the producer, before tiling.
    #[must_use]
    pub fn grid(&self, extent: [u32; 2]) -> [u32; 2] {
        self.spatial.project_coordinates(extent, 1)
    }
}

/// A binding equality required by a temporal alternative. Keep the exact
/// sample with the program to distinguish both signed zeros and NaN payloads.
#[derive(Clone, Copy, Debug)]
pub struct BindingGuard {
    slot: usize,
    sample: u32,
}

impl BindingGuard {
    /// The parameter removed from the specialized program.
    #[must_use]
    pub fn slot(self) -> usize {
        self.slot
    }

    /// Whether this invocation satisfies the specialization.
    #[must_use]
    pub fn matches(self, values: &[f32]) -> bool {
        values[self.slot].to_bits() == self.sample
    }
}

/// Shared expression graph after coordinate substitution.
pub struct Frontier<'a> {
    field: &'a Kernel,
    arena: ExprArena,
    root: ExprId,
    candidates: Vec<Candidate>,
    frontiers: Vec<(Order, Vec<Candidate>)>,
    applications: Option<Applications>,
    model: Arc<SearchModel>,
    frames: NonZeroU32,
}

/// The caller as written and the image of each reachable call in the
/// compact linked DAG. The first preimage in caller order owns a shared site.
struct Applications {
    shared_factors: usize,
    source: ExprArena,
    sites: Vec<(ExprId, ExprId)>,
}

// Count each use whose exact projected arguments match another site.
// Terms are borrowed from interned definitions. No caller walks their
// bodies, inserts algebra into the e-graph or assigns meaning to a hash.
// This count can affect a price. The linked DAG still decides equality.
pub(super) fn shared_factors(
    arena: &ExprArena,
    calls: impl IntoIterator<Item = ExprId>,
    identity: [ExprId; 2],
    scopes: &pixelflow_ir::SideTable<Variance>,
) -> pixelflow_ir::SideTable<usize> {
    use std::collections::btree_map::{BTreeMap, Entry};
    let mut readers = BTreeMap::new();
    let mut shared = arena.dag().side_table(0usize);
    for site in calls {
        let node = arena.at(site);
        let (callee, args) = match (node.get(), &*node.kids()) {
            (ExprData::Ref(k), _) => (k, identity),
            (ExprData::Apply(k), &[x, y]) => (k, [arena.id_of(x), arena.id_of(y)]),
            _ => panic!("projection of a non-call"),
        };
        let actual = args.map(|id| scopes[arena.at(id)]);
        // Ordinals are private to a single immutable definition.
        let pieces = callee.factors().map(|(_, v)| v).chain([callee.variance()]);
        for (piece, v) in pieces.enumerate() {
            // An XY mapping of a local X strip is no longer a strip.
            if !matches!(v, Variance::X | Variance::Y)
                || !matches!(v.pullback(actual), Variance::X | Variance::Y)
            {
                continue;
            }
            let used = v.project_coordinates(args.map(Some), None);
            let key = (callee.key(), piece, used);
            match readers.entry(key) {
                Entry::Vacant(e) => {
                    e.insert(Some(site));
                }
                Entry::Occupied(mut e) => {
                    if let Some(first) = e.get_mut().take() {
                        shared[arena.at(first)] += 1;
                    }
                    shared[node] += 1;
                }
            }
        }
    }
    shared
}

impl Applications {
    fn link(field: &Kernel) -> (ExprArena, ExprId, Option<Self>) {
        let mut source = ExprArena::new();
        let root = source.splice_term(field.term());
        if !field.root().names_a_kernel() {
            return (source, root, None);
        }
        let calls = source
            .dag()
            .iter()
            .filter(|n| matches!(n.get(), ExprData::Apply(_) | ExprData::Ref(_)))
            .map(|n| source.id_of(n))
            .collect::<Vec<_>>();
        let mut expanded = source.clone();
        let mut roots = vec![root];
        roots.extend_from_slice(&calls);
        pixelflow_ir::passes::expand_refs_many(&mut expanded, &mut roots);
        let (arena, root, mapping) = expanded.compact_tracked(roots[0]);
        let sites: Vec<_> = calls
            .into_iter()
            .zip(&roots[1..])
            .filter_map(|(original, &id)| {
                // Warping can drop a coordinate that the callee never reads.
                mapping[expanded.at(id)].map(|linked| (linked, original))
            })
            .collect();
        let shared_factors = if sites.len() < 2 {
            0
        } else {
            let identity = [source.push_var(0), source.push_var(1)];
            let vars = pixelflow_ir::variance::table(source.dag());
            let counts = shared_factors(&source, sites.iter().map(|&(_, id)| id), identity, &vars);
            sites.iter().map(|&(_, id)| counts[source.at(id)]).sum()
        };
        (
            arena,
            root,
            Some(Self {
                source,
                sites,
                shared_factors,
            }),
        )
    }
}

/// Measured work and alternative costs of one prefix of candidate cuts.
#[derive(Debug, Clone, Copy)]
pub struct Quote {
    /// Order in which this prefix was considered.
    pub order: Order,
    /// Number of cuts in this prefix.
    pub count: usize,
    /// Cumulative measurements before weighting.
    pub inputs: Inputs,
    /// Cumulative implementation costs.
    pub scores: Scores,
}

/// The traversal whose legal cuts are being considered. A large mixed
/// plane must not hide cheaper one-dimensional alternatives.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Order {
    /// Outermost eligible cuts, whatever their projection.
    Cost,
    /// Only X-varying expressions.
    Columns,
    /// Only Y-varying expressions.
    Rows,
    /// Either one-dimensional projection.
    Strips,
    /// Only full planes.
    Planes,
}

impl Order {
    fn admits(self, v: Variance) -> bool {
        match self {
            Self::Cost => true,
            Self::Columns => v == Variance::X,
            Self::Rows => v == Variance::Y,
            Self::Strips => v != Variance::COORDS,
            Self::Planes => v == Variance::COORDS,
        }
    }
}

/// A cost for the whole expression, comparable across equivalent DAGs.
/// The direct case keeps the entire consumer and has no cuts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Estimate {
    /// Traversal of the winning cuts, or direct evaluation.
    pub order: Option<Order>,
    /// Distinct producers in the selected prefix.
    pub count: usize,
    /// Unweighted measurements for the winning implementation.
    pub inputs: Inputs,
    /// Predicted cost over the requested horizon.
    pub cost: u128,
}

// Find the live outer boundary of each projection in a single reverse
// traversal. A prefix of a live frontier is also live. In particular, a cut
// hiding another producer must not pay for a table that has no readers.
fn frontiers(
    arena: &ExprArena,
    root: ExprId,
    eligible: &pixelflow_ir::SideTable<bool>,
    candidates: &[Candidate],
    work: &super::work::Work<'_>,
) -> Vec<(Order, Vec<Candidate>)> {
    const ORDERS: [Order; 5] = [
        Order::Cost,
        Order::Columns,
        Order::Rows,
        Order::Strips,
        Order::Planes,
    ];
    let dag = arena.dag();
    let mut live = dag.side_table(0u8);
    live[arena.at(root)] = (1 << ORDERS.len()) - 1;
    for n in dag.iter().rev() {
        let mut through = live[n];
        if eligible[n] {
            for (i, order) in ORDERS.iter().enumerate() {
                if order.admits(work.scope(n)) {
                    through &= !(1 << i);
                }
            }
        }
        for child in n.children() {
            live[child] |= through;
        }
    }
    let mut result: Vec<(Order, Vec<Candidate>)> = Vec::new();
    for (i, order) in ORDERS.into_iter().enumerate() {
        let cuts: Vec<_> = candidates
            .iter()
            .copied()
            .filter(|c| {
                let n = arena.at(c.id);
                eligible[n] && order.admits(c.spatial) && live[n] & (1 << i) != 0
            })
            .collect();
        if !cuts.is_empty()
            && !result
                .iter()
                .any(|(_, old)| old.iter().map(|c| c.id).eq(cuts.iter().map(|c| c.id)))
        {
            result.push((order, cuts));
        }
    }
    result
}

impl<'a> Frontier<'a> {
    /// Inputs for keeping surviving calls or submitting the linked residual.
    /// No choice is offered when the input carries no named applications.
    #[must_use]
    pub fn boundary_inputs(&self) -> Option<Inputs> {
        let calls = self.applications.as_ref()?;
        let linked_nodes = self.arena.len() as u128;
        Some(Inputs {
            programs: 1,
            calls: calls.sites.len() as u128,
            shared_factors: calls.shared_factors as u128,
            linked_nodes,
            repeated_nodes: linked_nodes * u128::from(self.frames.get() - 1),
            ..Inputs::default()
        })
    }

    /// Share the exact policy with guarded variants and physical storage.
    #[must_use]
    pub fn search(&self) -> &Arc<SearchModel> {
        &self.model
    }

    /// The same model prices reuse when physical storage is prepared.
    #[must_use]
    pub fn model(&self) -> CacheModel {
        self.model.calls
    }

    /// Reuse horizon for derived schedules.
    #[must_use]
    pub fn frames(&self) -> NonZeroU32 {
        self.frames
    }

    /// Static frontier, most expensive first.
    #[must_use]
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// Analyze the linked graph, counting shared work once.
    #[must_use]
    pub fn discover(field: &'a Kernel) -> Self {
        Self::for_frames(field, NonZeroU32::MAX, CacheModel::default())
    }

    /// Price the immutable graph for the caller's stated reuse horizon.
    #[must_use]
    pub fn for_frames(field: &'a Kernel, frames: NonZeroU32, model: CacheModel) -> Self {
        Self::build(
            field,
            frames,
            Arc::new(SearchModel {
                calls: model,
                ..SearchModel::default()
            }),
        )
    }

    /// Use one search policy for cuts, temporal extraction, binding
    /// specialization and admission. Share it across all child plans.
    #[must_use]
    pub fn with_search(field: &'a Kernel, frames: NonZeroU32, model: &SearchModel) -> Self {
        Self::build(field, frames, Arc::new(model.clone()))
    }

    fn build(field: &'a Kernel, frames: NonZeroU32, model: Arc<SearchModel>) -> Self {
        let (arena, root, applications) = Applications::link(field);
        // Derivatives must see the continuous expression before sampling.
        if arena.dag().iter().any(|n| n.kind() == OpKind::Dwrt) {
            return Self {
                field,
                arena,
                root,
                candidates: Vec::new(),
                frontiers: Vec::new(),
                applications,
                frames,
                model,
            };
        }
        let unit = super::work::Work::new(&arena, pixelflow_ir::LatticeShape::POINT, &model.costs);
        let mut dynamic = arena.dag().side_table(false);
        let mut readers = arena.dag().side_table(0_usize);
        let mut boundary = arena.dag().side_table(false);
        boundary[arena.at(root)] = true;
        for node in arena.dag().iter() {
            let varying = match *node {
                ExprData::Uniform(_) | ExprData::Param(_) | ExprData::Placeholder(_) => true,
                ExprData::Buffer(b) => !field
                    .buffer_data()
                    .any(|(key, _)| key == arena.buffer_decl(b).id),
                _ => node.children().any(|c| dynamic[c]),
            };
            dynamic[node] = varying;
            for c in node.children() {
                readers[c] += 1;
                // A scalar can vary less than its consumer. Its last real
                // value before integer conversion is also a possible cut.
                // A branch alone does not create a new dependency.
                boundary[c] |= varying
                    || unit.scope(c) != unit.scope(node)
                    || node.kind() == OpKind::TruncToInt;
            }
        }
        let mut candidates = Vec::new();
        // Mark cuts permanently and visits for just one candidate. Each
        // price counts shared dependencies once and stops at earlier cuts.
        let mut frontier = arena.dag().side_table(false);
        let mut visited = arena.dag().side_table(None);
        let mut pending = Vec::new();
        for node in arena.dag().iter() {
            let v = unit.scope(node);
            if dynamic[node]
                || !boundary[node]
                || !matches!(v, Variance::X | Variance::Y | Variance::COORDS)
            {
                continue;
            }
            let op = node.kind();
            if op.is_bitwise_domain() {
                continue;
            }
            let id = arena.id_of(node);
            // A blend can read both b and (a - b). Once b qualifies on its
            // own, the difference saves only the subtraction. Walk in DAG
            // order so a shared input is offered before its consumers.
            let mut cost = 0usize;
            let mut nodes = 0u128;
            pending.push(node);
            while let Some(n) = pending.pop() {
                if frontier[n] || visited[n] == Some(id) {
                    continue;
                }
                visited[n] = Some(id);
                nodes += 1;
                cost = cost
                    .checked_add(usize::try_from(unit.price(n)).expect("unit cost exceeds usize"))
                    .expect("candidate unit cost exceeds usize");
                pending.extend(n.children());
            }
            let mut upper = Inputs {
                removed: cost as u128,
                ..Inputs::default()
            };
            upper.add_reads(v, 1);
            let price = model.calls.score_traced(upper, model.trace());
            let priority = model.trace().price(
                Site::Cut(op, v),
                priority::COLUMNS,
                priority::Inputs {
                    work: cost as u128,
                    nodes,
                    readers: readers[node] as u128,
                }
                .row(),
                model.temporal.cut.row(),
            );
            frontier[node] = price.direct > price.materialize;
            candidates.push(Candidate {
                id,
                spatial: v,
                op,
                cost,
                priority,
                readers: readers[node],
            });
        }
        candidates.sort_by_key(|c| core::cmp::Reverse(c.priority));
        let frontiers = frontiers(&arena, root, &frontier, &candidates, &unit);
        Self {
            field,
            arena,
            root,
            candidates,
            frontiers,
            applications,
            frames,
            model,
        }
    }
}

impl Frontier<'_> {
    /// Selected producers in the order used for pricing.
    #[must_use]
    pub fn selected(&self, extent: [u32; 2]) -> &[Candidate] {
        self.price(extent, |_| {}).0
    }

    /// Cost of the entire expression, including residual arithmetic.
    #[must_use]
    pub fn estimate(&self, extent: [u32; 2]) -> Estimate {
        self.price(extent, |_| {}).1
    }

    /// Candidate observations, including losing prefixes. A physical reuse
    /// price is actionable only once binding equality has been established.
    #[must_use]
    pub fn quotes(&self, extent: [u32; 2]) -> Vec<Quote> {
        let mut result = Vec::new();
        self.price(extent, |q| result.push(q));
        result
    }

    fn price(&self, extent: [u32; 2], mut record: impl FnMut(Quote)) -> (&[Candidate], Estimate) {
        use pixelflow_ir::LatticeShape;
        // Linear indices must be exactly representable on this path.
        const EXACT_INDICES: u64 = 1 << 24;
        let mut best = &self.candidates[..0];
        let mut winner = Estimate {
            order: None,
            count: 0,
            inputs: Inputs::default(),
            cost: 0,
        };
        if extent.contains(&0) {
            return (best, winner);
        }
        let shape = LatticeShape::new(extent);
        let frames = u128::from(self.frames.get());
        let work = super::work::Work::new(&self.arena, shape, &self.model.costs);
        let dag = self.arena.dag();
        let root = self.arena.at(self.root);
        let mut initial = dag.side_table(0usize);
        initial[root] = 1;
        for n in root.descendants() {
            let charge = work
                .price(n)
                .checked_mul(frames)
                .expect("node work exceeds u128");
            winner.inputs.residual = winner
                .inputs
                .residual
                .checked_add(charge)
                .expect("DAG work exceeds u128");
            for child in n.children() {
                initial[child] += 1;
            }
        }
        winner.cost = self
            .model
            .calls
            .direct_traced(winner.inputs, self.model.trace());
        let baseline = winner.inputs;
        if self.frontiers.is_empty() {
            return (best, winner);
        }
        let mut scratch = dag.scratch();
        let mut producer = dag.side_table(None);
        let mut pending = Vec::new();
        let mut readers = dag.side_table(0usize);
        for (order, cuts) in &self.frontiers {
            for n in dag.iter() {
                readers[n] = initial[n];
            }
            let mut inputs = baseline;
            for (index, c) in cuts.iter().enumerate() {
                let grid = c.grid(extent);
                let samples = u64::from(grid[0]) * u64::from(grid[1]);
                // All later prefixes include this same unrepresentable plane.
                if samples > EXACT_INDICES {
                    break;
                }
                let node = self.arena.at(c.id);
                let small = LatticeShape::new(grid);
                let build = *producer[node].get_or_insert_with(|| {
                    node.descendants_in(&mut scratch)
                        .try_fold(0u128, |sum, n| sum.checked_add(work.on(small, n)))
                        .expect("producer exceeds u128")
                });
                assert_ne!(readers[node], 0, "dead cut in a live frontier");
                readers[node] = 0;
                pending.push(node);
                let mut moved = 0u128;
                while let Some(n) = pending.pop() {
                    let charge = work
                        .price(n)
                        .checked_mul(frames)
                        .expect("node work exceeds u128");
                    inputs.residual = inputs
                        .residual
                        .checked_sub(charge)
                        .expect("released more than the whole consumer");
                    inputs.removed += charge;
                    moved = moved
                        .checked_add(work.on(small, n))
                        .expect("moved work exceeds u128");
                    for child in n.children() {
                        // A previously selected cut has already released its operands.
                        if readers[child] != 0 {
                            readers[child] -= 1;
                            if readers[child] == 0 {
                                pending.push(child);
                            }
                        }
                    }
                }
                inputs.producer = inputs
                    .producer
                    .checked_add(moved)
                    .expect("producer work exceeds u128");
                let extra = build
                    .checked_sub(moved)
                    .expect("released work outside producer");
                inputs.duplicated = inputs
                    .duplicated
                    .checked_add(extra)
                    .expect("duplication exceeds u128");
                inputs.add_reads(c.spatial, u128::from(shape.evals(c.spatial)) * frames);
                inputs.stores += u128::from(samples);
                inputs.bytes += u128::from(samples) * size_of::<f32>() as u128;
                inputs.planes += 1;
                let scores = self.model.calls.score_traced(inputs, self.model.trace());
                record(Quote {
                    order: *order,
                    count: index + 1,
                    inputs,
                    scores,
                });
                if scores.materialize < winner.cost {
                    best = &cuts[..=index];
                    winner = Estimate {
                        order: Some(*order),
                        count: index + 1,
                        inputs,
                        cost: scores.materialize,
                    };
                }
            }
        }
        (best, winner)
    }

    /// Choose a specialization but leave its cached dependencies unpopulated.
    /// The caller must check the returned guard before using the field.
    ///
    /// # Errors
    /// Propagates an admission failure from the runtime e-graph.
    pub fn temporal_field(
        &self,
        extent: [u32; 2],
        params: &[pixelflow_ir::Uniform],
    ) -> Result<Option<(BindingGuard, Kernel)>, crate::runtime::OptimizationError> {
        // With only one frame input, repeats are whole frames. Let the
        // producer skip the submission instead of baking the entire image.
        if params.len() < 2
            || extent.contains(&0)
            || self
                .arena
                .dag()
                .iter()
                .any(|n| matches!(n.kind(), OpKind::Dwrt | OpKind::Reduce | OpKind::RawGather))
        {
            return Ok(None);
        }
        let (body, root) =
            temporal::extract_with_search(&self.arena, self.root, extent, &self.model)?;
        // Compare to the same extracted algebra without fixing any bindings.
        // A cheaper reassociation alone cannot justify a second atlas.
        let extracted = Kernel::from_parts(body, root).with_reachable_buffers_from(self.field);
        let ordinary = Frontier::build(&extracted, self.frames, Arc::clone(&self.model));
        let mut best = ordinary.estimate(extent).cost;
        let (body, root) = (&ordinary.arena, ordinary.root);
        let mut winner = None;
        // Ambiguous slots and missing defaults cannot be guarded. They
        // should never consume a place in the exploration budget.
        let candidates: Vec<_> = temporal::keys_with_search(body, &self.model)
            .into_iter()
            .filter_map(|key| {
                let mut slots = params
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.identity() == key);
                let (position, param) = slots.next()?;
                if slots.next().is_some() {
                    return None;
                }
                Some((key, position, param.default_value()?))
            })
            .collect();
        let inputs = temporal::budget::Inputs {
            requests: 1,
            bindings: candidates.len() as u128,
            nodes: body.len() as u128,
        };
        let limit = self.model.trace().price(
            Site::BindingBudget,
            temporal::budget::COLUMNS,
            inputs.row(),
            self.model.temporal.budget.row(),
        );
        let count = limit.min(inputs.bindings) as usize;
        for (key, position, resting) in candidates.into_iter().take(count) {
            let mut arena = ExprArena::new();
            for &decl in self.arena.uniforms() {
                if decl.id != key {
                    arena.declare_uniform(decl);
                }
            }
            let value = arena.push_const(resting);
            let replacements: Vec<_> = body
                .dag()
                .iter()
                .filter_map(|n| match *n {
                    ExprData::Uniform(slot) if body.uniform_decl(slot).id == key => {
                        Some((body.id_of(n), value))
                    }
                    _ => None,
                })
                .collect();
            let result = arena.splice_replacing(body, root, &replacements);
            let specialized =
                Kernel::from_parts(arena, result).with_reachable_buffers_from(self.field);
            let plan = Frontier::build(&specialized, self.frames, Arc::clone(&self.model));
            let Estimate {
                count,
                cost: residual,
                ..
            } = plan.estimate(extent);
            if residual >= best || count == 0 {
                continue;
            }
            best = residual;
            let guard = BindingGuard {
                slot: position,
                sample: resting.to_bits(),
            };
            winner = Some((guard, specialized));
        }
        Ok(winner)
    }

    fn fragment(&self, candidate: &Candidate) -> Kernel {
        let mut fragment = ExprArena::new();
        let root = fragment.splice_term(self.arena.term(candidate.id));
        assert!(
            !fragment
                .term(root)
                .node()
                .descendants()
                .any(|n| matches!(*n, ExprData::Uniform(_))),
            "a cached field reads a uniform"
        );
        Kernel::from_parts(fragment, root).with_reachable_buffers_from(self.field)
    }

    /// Bind the selected functions to reads supplied by the lattice and
    /// specialize all uniforms outside the varying set to their defaults.
    /// When names are retained, restore only the calls that cross no
    /// substitution. Both choices use the same already-linked DAG.
    #[must_use]
    pub fn residual(
        &self,
        extent: [u32; 2],
        varies: impl Fn(&pixelflow_ir::arena::UniformDecl) -> bool,
        mut read: impl FnMut(Kernel, [u32; 2]) -> Kernel,
    ) -> Kernel {
        let chosen = self.selected(extent);
        // A declaration without a default must stay open. The caller's
        // argument check will report any unbound slot before execution.
        let keep = |decl: &pixelflow_ir::arena::UniformDecl| decl.default.is_none() || varies(decl);
        let specialize = !self.arena.uniforms().iter().all(keep);
        let restore = self
            .boundary_inputs()
            .is_none_or(|i| self.model.calls.restores_traced(i, self.model.trace()));
        if chosen.is_empty() && !specialize {
            if !restore {
                return Kernel::from_parts(self.arena.clone(), self.root)
                    .with_reachable_buffers_from(self.field);
            }
            return self.field.clone();
        }
        let mut out = ExprArena::new();
        for &decl in self.arena.uniforms() {
            if keep(&decl) {
                out.declare_uniform(decl);
            }
        }
        let mut replacements = Vec::new();
        if specialize {
            for n in self.arena.dag().iter() {
                if let ExprData::Uniform(id) = *n {
                    let decl = self.arena.uniform_decl(id);
                    if !keep(decl) {
                        replacements.push((
                            self.arena.id_of(n),
                            out.push_const(decl.default.expect("a fixed input has a value")),
                        ));
                    }
                }
            }
        }
        for candidate in chosen {
            let grid = candidate.grid(extent);
            let plane = read(self.fragment(candidate), grid);
            let [x, y] = candidate
                .spatial
                .project_coordinates([Kernel::x(), Kernel::y()], Kernel::constant(0.));
            let read = plane.at(x, y).linked();
            replacements.push((candidate.id, out.splice_term(read.term())));
        }
        if restore {
            self.keep_applications(&mut out, &mut replacements);
        }
        let root = out.splice_replacing(&self.arena, self.root, &replacements);
        let (out, root) = if specialize {
            // Drop dead arms before the residual is admitted to search.
            // Keep the scalar ABI even for a newly unused frame argument.
            let root = crate::math::algebra::ConstantFold::specialize(&mut out, root);
            let mut live = ExprArena::new();
            for &decl in out.uniforms() {
                live.declare_uniform(decl);
            }
            let r = live.splice(&out, root);
            (live, r)
        } else {
            (out, root)
        };
        Kernel::from_parts(out, root).with_reachable_buffers_from(self.field)
    }
    // Discovery sees through applications. Restore the original call wherever
    // doing so cannot reintroduce a subtree replaced by a plane read.
    fn keep_applications(&self, out: &mut ExprArena, cuts: &mut Vec<(ExprId, ExprId)>) {
        let Some(applications) = &self.applications else {
            return;
        };
        let mut crossing = self.arena.dag().side_table(false);
        for &(id, _) in cuts.iter() {
            crossing[self.arena.at(id)] = true;
        }
        for n in self.arena.dag().iter() {
            let crosses = n.children().any(|c| crossing[c]);
            crossing[n] |= crosses;
        }
        for &(linked, original) in &applications.sites {
            let node = self.arena.at(linked);
            if !crossing[node] {
                cuts.push((linked, out.splice(&applications.source, original)));
                crossing[node] = true;
            }
        }
    }
}
