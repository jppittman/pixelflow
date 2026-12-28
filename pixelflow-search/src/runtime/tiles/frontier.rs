//! Static spatial frontiers, reference preservation and exact specialization.
//! The caller supplies how to read a selected plane. The compiler alone
//! chooses the cuts and constructs the residual.
use super::cache_cost::{CacheModel, Inputs, Scores};
use super::coordinates::Coordinates;
use crate::egraph::decision::{SearchModel, Site};
use crate::egraph::extract::storage::{Edges, Winner, ticks};
use crate::runtime::temporal::{self, priority};
use core::num::NonZeroU32;
use pixelflow_ir::{ExprArena, ExprData, ExprId, Kernel, OpKind, Variance};
use std::{borrow::Cow, sync::Arc};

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
    /// Exact slot and bit pattern for ahead-of-time specialization.
    #[must_use]
    pub fn parts(self) -> (usize, u32) {
        (self.slot, self.sample)
    }
    /// Recover the same comparison in the receiving process.
    #[must_use]
    pub fn from_parts(slot: usize, sample: u32) -> Self {
        Self { slot, sample }
    }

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
    field: Cow<'a, Kernel>,
    edges: Edges,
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
    // Surviving operators whose chosen children changed. Restoring their
    // original callee would undo the frame selection.
    rebound: BTreeSet<ExprId>,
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

/// One fully substituted call and the coordinates at its use.
pub struct LinkedCall {
    pub callee: pixelflow_ir::KernelRef,
    pub args: [ExprId; 2],
    pub result: ExprId,
}

/// Named projections in the same frame as their readers. A projection
/// may be filtered only if every live reader under this root permits it.
#[derive(Clone, Copy)]
pub struct LinkedFrame<'a> {
    pub arena: &'a ExprArena,
    pub root: ExprId,
    pub calls: &'a [LinkedCall],
}

/// The extraction result. Each specialization has its own distinct rooted
/// expression and may be evaluated under the same policy as the general one.
pub struct FramePlacement {
    /// Live tables with fixed, bounded support and changing scalar inputs.
    pub updates: BTreeMap<pixelflow_ir::arena::BufferIdentity, super::CellUpdate>,
    /// Immutable inputs to evaluate during preparation and carry in the scene.
    pub baked: Vec<super::BakedCells>,
    /// Discrete inputs consumed by selected index projections.
    pub indices: Vec<(pixelflow_ir::arena::BufferDecl, Kernel)>,
    /// Selected absolute-label tables, indexed by their residual binding.
    /// The ordinary zero-based producer remains in `indices` for each entry.
    pub persistent: BTreeMap<pixelflow_ir::arena::BufferIdentity, super::Persistent>,
    pub residual: Kernel,
    pub calls: usize,
    pub filtered: usize,
    pub rank: u128,
    pub guards: Vec<(BindingGuard, Kernel)>,
}

use super::Bake;
use std::collections::{BTreeMap, BTreeSet};
type Offers = BTreeMap<ExprId, Option<FrameRead>>;

/// A filtered frame alternative. A named plane allows setup and taps to
/// participate in sharing. An arbitrary application bake stays opaque.
pub struct FrameRead {
    pub(crate) read: Kernel,
    pub(crate) setup: u128,
    pub(crate) table: Option<pixelflow_ir::arena::BufferDecl>,
    pub(crate) guard: Option<(Kernel, super::Arm)>,
}

impl From<Bake> for FrameRead {
    fn from(bake: Bake) -> Self {
        Self {
            read: bake.read,
            setup: bake.setup,
            table: None,
            guard: None,
        }
    }
}

impl FrameRead {
    /// Authorize sharing for a reconstruction that samples this plane.
    /// A mismatched declaration cannot claim setup for an unrelated read.
    #[must_use]
    pub fn plane(
        table: pixelflow_ir::arena::BufferDecl,
        read: Kernel,
        setup: u128,
    ) -> Option<Self> {
        let samples_table = read.root().descendants().any(|node| {
            node.kind() == OpKind::Gather
                && matches!(*node.kids()[0], ExprData::Buffer(slot)
                    if read.buffers()[usize::from(slot.0)] == table)
        });
        samples_table.then_some(Self {
            read,
            setup,
            table: Some(table),
            guard: None,
        })
    }

    /// Permit the sample on one side of a selection and the bound site on the other.
    ///
    /// # Panics
    /// Only a validated plane can be guarded. Replacing its guard would discard a permission.
    #[must_use]
    pub fn guarded(mut self, mask: Kernel, sample_on: super::Arm) -> Self {
        assert!(
            self.table.is_some(),
            "a guarded sample needs a declared plane"
        );
        assert!(self.guard.is_none(), "filtered sample already guarded");
        self.guard = Some((mask, sample_on));
        self
    }
}

#[cfg(test)]
#[test]
fn sharing_requires_a_live_tap_of_the_declared_table() {
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
    let table = || BufferDecl {
        id: BufferIdentity::mint(),
        width: 8,
        height: 8,
    };
    let mut arena = ExprArena::new();
    let plane = table();
    let unused = table();
    let _unused_slot = arena.declare_buffer(unused);
    let buffer = arena.declare_buffer(plane);
    let x = arena.push_var(0);
    let y = arena.push_var(1);
    let tap = arena.push_gather(buffer, x, y);
    let blend = arena.push_ternary(OpKind::MulAdd, tap, x, y);
    let sample = Kernel::from_parts(arena, blend);
    assert!(FrameRead::plane(table(), sample.clone(), 1).is_none());
    assert!(FrameRead::plane(unused, sample.clone(), 1).is_none());
    assert!(FrameRead::plane(plane, sample, 1).is_some());
}

/// The lattice and prices used for every storage alternative in a frame.
#[derive(Clone, Copy)]
pub struct FramePrices<'a> {
    pub extent: [u32; 2],
    pub frames: NonZeroU32,
    pub model: &'a SearchModel,
}

/// The field and its admissible storage operations for one frame.
pub struct FrameInput<'a> {
    pub field: &'a Kernel,
    /// Varying uniforms eligible for binding guards.
    pub params: &'a [pixelflow_ir::Uniform],
    /// Authorize filtered alternatives for callers with a sampling contract.
    pub collect: Option<&'a mut Collect<'a>>,
    pub exact_enabled: bool,
    pub domains: super::Domains,
    pub varies: &'a dyn Fn(&pixelflow_ir::arena::UniformDecl) -> bool,
}

struct Cuts<'a> {
    domains: super::Domains,
    extent: [u32; 2],
    chosen: &'a [(ExprId, Variance)],
    filtered: Vec<(ExprId, Kernel)>,
    source_unchanged: bool,
}

type Collect<'a> = dyn FnMut(&ExprArena, ExprId, &[LinkedCall]) -> Vec<(ExprId, FrameRead)> + 'a;

impl Applications {
    fn link(
        field: &Kernel,
        collect: Option<&mut Collect<'_>>,
        specialize: impl Fn(&mut ExprArena, &mut [ExprId]),
    ) -> (ExprArena, ExprId, Option<Self>, Offers) {
        let mut offers = Offers::new();
        let mut source = ExprArena::new();
        let root = source.splice_term(field.term());
        if !field.root().names_a_kernel() {
            let mut entry = root;
            specialize(&mut source, core::slice::from_mut(&mut entry));
            if entry == root {
                return (source, root, None, offers);
            }
            let (source, entry) = source.compact(entry);
            return (source, entry, None, offers);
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
        // Collect lexical demand before expansion erases call boundaries.
        // One substitution memo covers the field, all named sites, and all
        // coordinates, including applications exposed by another caller.
        let mut observed = Vec::new();
        let offset = roots.len();
        if collect.is_some() {
            let mut r = root;
            while expanded.at(r).names_a_kernel() {
                r = pixelflow_ir::passes::open_calls(&mut expanded, r, |callee, [x, y], out| {
                    observed.push(callee.clone());
                    roots.extend([out, x, y]);
                });
            }
        }
        pixelflow_ir::passes::expand_refs_many(&mut expanded, &mut roots);
        specialize(&mut expanded, &mut roots);
        let (arena, root, mapping) = expanded.compact_tracked(roots[0]);
        if let Some(collect) = collect {
            let (rows, tail) = roots[offset..].as_chunks::<3>();
            assert!(
                tail.is_empty() && rows.len() == observed.len(),
                "missing linked call coordinates"
            );
            let images: Vec<_> = observed
                .into_iter()
                .zip(rows)
                .filter_map(|(callee, row)| {
                    let result = row[0];
                    if mapping[expanded.at(result)].is_none()
                        || expanded.free_index(result).is_some()
                        || row[1..].iter().any(|&v| expanded.free_index(v).is_some())
                    {
                        return None;
                    }
                    Some(LinkedCall {
                        callee,
                        result,
                        args: [row[1], row[2]],
                    })
                })
                .collect();
            for (out, bake) in collect(&expanded, roots[0], &images) {
                let id = mapping[expanded.at(out)].expect("unreachable sampling contract");
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!("BODY_MAP {out:?} {id:?} {:?}", bake.read.root().kind());
                }
                assert!(
                    offers.insert(id, Some(bake)).is_none(),
                    "duplicate filtered site"
                );
            }
        }
        let sites: Vec<_> = calls
            .into_iter()
            .zip(&roots[1..offset])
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
                rebound: BTreeSet::new(),
            }),
            offers,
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
    /// Materialized score including operand prices, in extraction ticks.
    pub signed_ticks: i128,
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
    /// Unsigned operation and storage prior over the requested horizon.
    pub cost: u128,
    /// Full score in extraction ticks, including signed operand prices.
    pub signed_ticks: i128,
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
        // Static discovery has no target extent. Price the entire consumer
        // at the same point lattice as the cuts below. Keep the resolved
        // field so restoring an uncut name cannot reintroduce an obligation.
        // Frame placement instead knows the full extent before discovery.
        let point = pixelflow_ir::LatticeShape::POINT;
        let field = if field.term().has_precision() {
            Cow::Owned(
                crate::runtime::resolve_precision(field, point.extent(), &model)
                    .expect("precision selection failed during static discovery"),
            )
        } else {
            Cow::Borrowed(field)
        };
        let (arena, root, applications, _) = Applications::link(&field, None, |_, _| {});
        let edges = Edges::new(&arena, &model);
        // Derivatives must see the continuous expression before sampling.
        if arena.dag().iter().any(|n| n.kind() == OpKind::Dwrt) {
            return Self {
                field,
                edges,
                arena,
                root,
                candidates: Vec::new(),
                frontiers: Vec::new(),
                applications,
                frames,
                model,
            };
        }
        let unit = super::work::Work::new(&arena, point, &model.costs);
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
        let mut rows = Vec::new();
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
            let mut correction = 0i128;
            pending.push(node);
            while let Some(n) = pending.pop() {
                if frontier[n] || visited[n] == Some(id) {
                    continue;
                }
                visited[n] = Some(id);
                nodes += 1;
                correction = correction
                    .checked_add(edges.on(pixelflow_ir::LatticeShape::POINT, n))
                    .expect("cache admission correction overflow");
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
            let local = model.focused("placement", arena.term(id));
            let price = local.calls.score_with(upper, local.evaluator());
            rows.push((
                Site::Cut(op, v),
                priority::Inputs {
                    work: cost as u128,
                    nodes,
                    readers: readers[node] as u128,
                }
                .row(),
                local.temporal.cut.row(),
            ));
            frontier[node] = ticks(price.direct)
                .checked_add(correction)
                .expect("cache admission price overflow")
                > ticks(price.materialize);
            candidates.push((id, v, op, cost, readers[node]));
        }
        let scores = model.evaluator().schedule(priority::COLUMNS, &rows);
        let mut candidates: Vec<_> = candidates
            .into_iter()
            .zip(scores)
            .map(|((id, spatial, op, cost, readers), priority)| Candidate {
                id,
                spatial,
                op,
                cost,
                readers,
                priority,
            })
            .collect();
        candidates.sort_by_key(|c| core::cmp::Reverse(c.priority));
        let frontiers = frontiers(&arena, root, &frontier, &candidates, &unit);
        Self {
            field,
            edges,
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

        let best = &self.candidates[..0];
        let mut winner = Estimate {
            order: None,
            count: 0,
            inputs: Inputs::default(),
            cost: 0,
            signed_ticks: 0,
        };
        if extent.contains(&0) {
            return (best, winner);
        }
        let shape = LatticeShape::new(extent);
        let frames = u128::from(self.frames.get());
        let work = super::work::Work::new(&self.arena, shape, &self.model.costs);
        let dag = self.arena.dag();
        let root = self.arena.at(self.root);
        let edges = &self.edges;
        let mut initial = dag.side_table(0usize);
        initial[root] = 1;
        for n in root.descendants() {
            let correction = edges
                .on(shape, n)
                .checked_mul(i128::from(self.frames.get()))
                .expect("direct operand work overflow");
            winner.signed_ticks = winner
                .signed_ticks
                .checked_add(correction)
                .expect("direct operand score overflow");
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
            .direct_with(winner.inputs, self.model.evaluator());
        let direct_edges = winner.signed_ticks;
        winner.signed_ticks = ticks(winner.cost)
            .checked_add(direct_edges)
            .expect("direct schedule price overflow");
        let baseline = winner.inputs;
        if self.frontiers.is_empty() {
            return (best, winner);
        }
        // Each prefix is a complete exact implementation of the root.
        // Give it the same signed, whole-schedule comparison as filtered reads.
        let mut selected = Winner::direct((best, winner), winner.signed_ticks);
        let mut scratch = dag.scratch();
        let mut producer = dag.side_table(None);
        let mut pending = Vec::new();
        let mut readers = dag.side_table(0usize);
        for (order, cuts) in &self.frontiers {
            for n in dag.iter() {
                readers[n] = initial[n];
            }
            let mut inputs = baseline;
            let mut delta = direct_edges;
            for (index, c) in cuts.iter().enumerate() {
                let grid = c.grid(extent);
                let samples = u64::from(grid[0]) * u64::from(grid[1]);
                // All later prefixes include this same unrepresentable plane.
                if samples > EXACT_INDICES {
                    break;
                }
                let node = self.arena.at(c.id);
                let small = LatticeShape::new(grid);
                let (build, added) = *producer[node].get_or_insert_with(|| {
                    node.descendants_in(&mut scratch)
                        .try_fold((0u128, 0i128), |(sum, adj), n| {
                            Some((
                                sum.checked_add(work.on(small, n))?,
                                adj.checked_add(edges.on(small, n))?,
                            ))
                        })
                        .expect("producer price overflow")
                });
                delta = delta
                    .checked_add(added)
                    .expect("producer correction overflow");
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
                    let saved = edges
                        .on(shape, n)
                        .checked_mul(i128::from(self.frames.get()))
                        .expect("edge savings overflow");
                    delta = delta
                        .checked_sub(saved)
                        .expect("consumer correction overflow");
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
                let local = self.model.focused("placement", self.arena.term(c.id));
                let scores = local.calls.score_with(inputs, local.evaluator());
                let price = ticks(scores.materialize)
                    .checked_add(delta)
                    .expect("spatial storage score overflow");
                record(Quote {
                    signed_ticks: price,
                    order: *order,
                    count: index + 1,
                    inputs,
                    scores,
                });
                let entry = Estimate {
                    order: Some(*order),
                    count: index + 1,
                    inputs,
                    cost: scores.materialize,
                    signed_ticks: price,
                };

                selected.offer((&cuts[..=index], entry), price);
            }
        }
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "STORAGE_EXACT {} {} {} {} {}",
                self.candidates.len(),
                selected.value.1.count,
                winner.signed_ticks,
                selected.cost,
                self.model.interaction_count()
            );
        }
        selected.value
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
        if !self.may_specialize(extent, params) {
            return Ok(None);
        }
        // Explicit temporal queries compare to the same extracted algebra
        // without fixing any bindings. The packed frame path supplies its own
        // exact alternatives and calls guards directly on the linked frame.
        let (body, root) =
            temporal::extract_with_search(&self.arena, self.root, extent, &self.model)?;
        let extracted = Kernel::from_parts(body, root).with_reachable_buffers_from(&self.field);
        let ordinary = Frontier::build(&extracted, self.frames, Arc::clone(&self.model));
        let mut best = ordinary.estimate(extent).signed_ticks;
        let mut winner = None;
        for (guard, specialized) in ordinary.guards(extent, params) {
            let plan = Frontier::build(&specialized, self.frames, Arc::clone(&self.model));
            let residual = plan.estimate(extent).signed_ticks;
            if residual >= best {
                continue;
            }
            best = residual;
            winner = Some((guard, specialized));
        }
        Ok(winner)
    }

    fn may_specialize(&self, extent: [u32; 2], params: &[pixelflow_ir::Uniform]) -> bool {
        // With only one frame input repeats are whole frames.
        params.len() >= 2
            && !extent.contains(&0)
            && !self
                .arena
                .dag()
                .iter()
                .any(|n| matches!(n.kind(), OpKind::Dwrt | OpKind::Reduce | OpKind::RawGather))
    }

    fn guards(
        &self,
        extent: [u32; 2],
        params: &[pixelflow_ir::Uniform],
    ) -> Vec<(BindingGuard, Kernel)> {
        if !self.may_specialize(extent, params) {
            return Vec::new();
        }
        let (body, root) = (&self.arena, self.root);
        let mut out = Vec::new();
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
        let local = self.model.focused("placement", body.term(root));
        let limit = local.evaluator().price(
            Site::BindingBudget,
            temporal::budget::COLUMNS,
            inputs.row(),
            local.temporal.budget.row(),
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
                Kernel::from_parts(arena, result).with_reachable_buffers_from(&self.field);
            out.push((
                BindingGuard {
                    slot: position,
                    sample: resting.to_bits(),
                },
                specialized,
            ));
        }
        out
    }

    fn fragment(&self, id: ExprId, domains: super::Domains) -> Kernel {
        let mut fragment = ExprArena::new();
        let root = fragment.splice_term(self.arena.term(id));
        assert!(
            !fragment
                .term(root)
                .node()
                .descendants()
                .any(|n| matches!(*n, ExprData::Uniform(u) if !domains.scheduled(fragment.uniform_decl(u).id))),
            "a cached field reads a frame input"
        );
        Kernel::from_parts(fragment, root).with_reachable_buffers_from(&self.field)
    }

    /// Bind the selected functions to reads supplied by the lattice and
    /// specialize all uniforms outside the varying set to their defaults.
    /// Preserve original names when valid and intern the new composite
    /// when fixing inputs has changed the meaning of a closed call.
    #[must_use]
    pub fn residual(
        &self,
        extent: [u32; 2],
        varies: impl Fn(&pixelflow_ir::arena::UniformDecl) -> bool,
        read: impl FnMut(Kernel, [u32; 2]) -> Kernel,
    ) -> Kernel {
        let chosen = self.selected(extent);
        let sites: Vec<_> = chosen.iter().map(|c| (c.id, c.spatial)).collect();
        self.lower(
            Cuts {
                domains: super::Domains::Spatial,
                extent,
                chosen: &sites,
                filtered: Vec::new(),
                source_unchanged: true,
            },
            varies,
            read,
        )
    }

    /// Keep a caller only when its original operator was selected. An
    /// algebraic equality to one of its operands does not convey ownership.
    fn install(&mut self, choice: crate::egraph::extract::storage::FrameChoice) {
        if let Some(applications) = self.applications.as_mut() {
            applications.sites.retain_mut(|(linked, _)| {
                let Some(&winner) = choice.owners.get(linked) else {
                    return false;
                };
                *linked = winner;
                true
            });
            applications.rebound = choice.changed;
        }
        self.arena = choice.arena;
        self.root = choice.root;
    }

    fn lower(
        &self,
        Cuts {
            domains,
            extent,
            chosen,
            filtered,
            source_unchanged,
        }: Cuts<'_>,
        varies: impl Fn(&pixelflow_ir::arena::UniformDecl) -> bool,
        mut read: impl FnMut(Kernel, [u32; 2]) -> Kernel,
    ) -> Kernel {
        // A declaration without a default must stay open. The caller's
        // argument check will report any unbound slot before execution.
        let keep = |decl: &pixelflow_ir::arena::UniformDecl| decl.default.is_none() || varies(decl);
        let specialize = !self.arena.uniforms().iter().all(keep);
        let local = self.model.focused("placement", self.arena.term(self.root));
        let restore = self
            .boundary_inputs()
            .is_none_or(|i| local.calls.restores_with(i, local.evaluator()));
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "FRONTIER {} {} {} {} {} {}",
                extent[0],
                extent[1],
                self.arena.len(),
                self.applications.as_ref().map_or(0, |a| a.sites.len()),
                chosen.len(),
                restore
            );
        }
        if source_unchanged && chosen.is_empty() && filtered.is_empty() && !specialize {
            if !restore {
                return Kernel::from_parts(self.arena.clone(), self.root)
                    .with_reachable_buffers_from(&self.field);
            }
            return self.field.as_ref().clone();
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
        for &(id, spatial) in chosen {
            let grid = spatial.project_coordinates(extent, 1);
            let plane = read(self.fragment(id, domains), grid);
            let [x, y] =
                spatial.project_coordinates([Kernel::x(), Kernel::y()], Kernel::constant(0.));
            let read = plane.at(x, y).linked();
            replacements.push((id, out.splice_term(read.term())));
        }
        // Only opaque leaves require binding. Concrete gathers and guards
        // already have the operands chosen by the extractor.
        if !filtered.is_empty() {
            let mut source = self.arena.clone();
            let mut readers = filtered;
            readers.sort_unstable_by_key(|(id, _)| *id);
            for (id, lookup) in readers {
                let key = source.splice_term(lookup.term());
                let read = out.splice_replacing(&source, key, &replacements);
                replacements.push((id, read));
            }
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
        Kernel::from_parts(out, root).with_reachable_buffers_from(&self.field)
    }
    // A name is usable verbatim only if no input or plane beneath it
    // changed. A changed application gets a new key for the residual,
    // never the original identity with stale captures.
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
        let mut replaced = self.arena.dag().side_table(false);
        for &(id, _) in cuts.iter() {
            replaced[self.arena.at(id)] = true;
        }
        let mut rebound = 0;
        for &(linked, original) in &applications.sites {
            let node = self.arena.at(linked);
            // A constant can be shared by unrelated callers. Restoring a
            // call at the literal would send all of them through its body.
            if replaced[node] || matches!(*node, ExprData::Const(_)) {
                continue;
            }
            let id = if !crossing[node] && !applications.rebound.contains(&linked) {
                out.splice(&applications.source, original)
            } else if node.free_index().is_none() {
                let r = out.splice_replacing(&self.arena, linked, cuts);
                let r = crate::math::algebra::ConstantFold::specialize(out, r);
                let mut body = ExprArena::new();
                let entry = body.splice(out, r);
                let bound =
                    Kernel::from_parts(body, entry).with_reachable_buffers_from(&self.field);
                rebound += 1;
                out.push_ref(pixelflow_ir::KernelStore::intern(&bound))
            } else {
                // An index-dependent call must stay in its binder.
                continue;
            };
            cuts.push((linked, id));
            replaced[node] = true;
        }
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!("REBOUND {} {}", applications.sites.len(), rebound);
        }
    }
}

impl<'a> Frontier<'a> {
    /// Price all eligible exact and contract-authorized reads together.
    /// Read allocation only happens for reachable winners.
    pub fn frame(
        input: FrameInput<'a>,
        prices: FramePrices<'_>,
        read: impl FnMut(Kernel, [u32; 2]) -> Kernel,
    ) -> Result<FramePlacement, crate::runtime::OptimizationError> {
        let mode = match std::env::var("PF_COORDINATE_CLASSES") {
            Err(std::env::VarError::NotPresent) => Coordinates::Off,
            Ok(s) if s == "off" => Coordinates::Off,
            Ok(s) if s == "on" => Coordinates::On,
            Ok(s) if s == "persistent" => Coordinates::Persistent,
            Ok(s) if s == "bake" => Coordinates::Bake,
            Ok(s) if s == "update" => Coordinates::Update,
            value => {
                panic!(
                    "PF_COORDINATE_CLASSES must be off, on, persistent, bake or update, got {value:?}"
                )
            }
        };
        input.place(prices, read, mode)
    }
}

impl FrameInput<'_> {
    fn place(
        self,
        prices: FramePrices<'_>,
        read: impl FnMut(Kernel, [u32; 2]) -> Kernel,
        mode: Coordinates,
    ) -> Result<FramePlacement, crate::runtime::OptimizationError> {
        let FrameInput {
            field,
            params,
            collect,
            exact_enabled,
            domains,
            varies,
        } = self;
        let FramePrices {
            extent,
            frames,
            model,
        } = prices;
        assert!(!extent.contains(&0), "empty placement domain");
        let (arena, root, applications, mut offers) =
            Applications::link(field, collect, |a, roots| {
                super::indices::close_bounds(a, roots, varies);
            });
        let scopes = pixelflow_ir::variance::table(arena.dag());
        let mut dynamic = arena.dag().side_table(false);
        for n in arena.dag().iter() {
            dynamic[n] = match *n {
                ExprData::Uniform(u) => !domains.scheduled(arena.uniform_decl(u).id),
                ExprData::Param(_) | ExprData::Placeholder(_) => true,
                ExprData::Buffer(b) => !field
                    .buffer_data()
                    .any(|(key, _)| key == arena.buffer_decl(b).id),
                _ => n.children().any(|child| dynamic[child]),
            };
            let v = scopes[n];
            if !exact_enabled
                || dynamic[n]
                || !matches!(v, Variance::X | Variance::Y | Variance::COORDS)
                || !matches!(n.get(), ExprData::Op(_) | ExprData::Reduce(_))
                || n.kind().is_bitwise_domain()
                || n.free_index().is_some()
            {
                continue;
            }
            let [w, h] = v.project_coordinates(extent, 1);
            // A flat floating-point address must represent every sample exactly.
            if u64::from(w) * u64::from(h) <= 1 << 24 {
                offers.entry(arena.id_of(n)).or_insert(None);
            }
        }
        // Storage alternatives compete under one shared price vector. Query
        // the linked frame once so every marginal price has the same units.
        let placement = model.focused("placement", arena.term(root));
        let demand = placement.focused_demand(arena.term(root));
        let model = demand.as_ref();
        let prices = FramePrices {
            extent,
            frames,
            model,
        };
        let edges = Edges::new(&arena, model);
        use crate::egraph::extract::storage::{FrameOffers, LinkedFrame, Storage};
        let mut projected = domains.offers(&arena, &scopes, varies);
        let trace = std::env::var_os("PF_PATH_AUDIT").is_some()
            || std::env::var_os("PF_COORDINATE_TRACE").is_some_and(|v| v == "1");
        let started = trace.then(std::time::Instant::now);
        let domain = super::coordinates::Domain {
            extent,
            varies,
            filtered: &|id| offers.get(&id).is_some_and(Option::is_some),
        };
        let (mut cells, captures, updates) = match (mode, exact_enabled, domains) {
            (Coordinates::Off, _, _) => Default::default(),
            (_, true, super::Domains::WithIndices | super::Domains::Paged(_)) => {
                domain.options(&arena, root, mode)
            }
            _ => {
                if trace {
                    eprintln!("COORDINATE_DECLINED requires exact frame and table bindings");
                }
                Default::default()
            }
        };
        // Joint cuts use ordinary CPU captures or per-binding tables.
        // Their proofs are independent of moving-label schedules.
        let mut captures: Vec<_> = captures.into_iter().collect();
        if exact_enabled && domains != super::Domains::Spatial {
            let (joint, refreshed) = domain.joint(&arena, root);
            if trace {
                eprintln!(
                    "STORAGE_JOINT offers={} closed={} changing={}",
                    joint.len() + refreshed.len(),
                    joint.len(),
                    refreshed.len()
                );
            }
            captures.extend(joint);
            captures.extend(domain.bounded(&arena, root));
            // A rectangular table requires separate per-axis floors.
            // Those cannot also prove a single, exact mixed-axis strip.
            for (id, projection) in refreshed {
                assert!(
                    cells.insert(id, projection).is_none(),
                    "two refresh recipes at joint site {id:?}"
                );
            }
        }
        let bake_proposals = captures.len();
        let mut retained = if matches!(
            mode,
            Coordinates::Persistent | Coordinates::Bake | Coordinates::Update
        ) {
            persistent_choices(&cells)
        } else {
            BTreeMap::new()
        };
        let alternatives = retained.len();
        let proof_us = started.map(|t| t.elapsed().as_micros());
        let proposals = cells.len();
        let choice = crate::egraph::extract::storage::frame(
            LinkedFrame {
                arena: &arena,
                root,
                edges: &edges,
            },
            prices,
            FrameOffers {
                offers: &offers,
                projections: &projected,
                cells: &cells,
                persistent: &retained,
                baked: &captures,
                updates: &updates,
            },
        )
        .map_err(|reason| crate::runtime::OptimizationError::Admission { unit: None, reason })?;
        let mut exact = Vec::new();
        let mut filtered = Vec::new();
        let mut indices = BTreeMap::new();
        let mut indexed = Vec::new();
        let mut winners = 0usize;
        let mut count = 0usize;
        let mut tables = std::collections::BTreeSet::new();
        let mut persistent = BTreeMap::new();
        let mut baked = BTreeMap::new();
        let update_proposals = updates.len();
        let mut updates: Vec<_> = updates.into_iter().map(Some).collect();
        let mut changing = BTreeMap::new();
        let mut active = 0usize;
        let mut captures: Vec<_> = captures.into_iter().map(Some).collect();
        let mut baked_wins = 0usize;
        for &site in &choice.selected {
            let id = match site {
                Storage::Plane(id) => id,
                Storage::Update(slot) => {
                    let offer = updates[slot].take().expect("duplicate update selection");
                    let d = offer.decl;
                    assert!(
                        indices.insert(d.id, (d, offer.producer)).is_none(),
                        "update binding reused"
                    );
                    assert!(
                        changing.insert(d.id, offer.update).is_none(),
                        "duplicate update binding"
                    );
                    continue;
                }
                Storage::Baked(slot) => {
                    baked_wins += 1;
                    let (id, offer) = captures[slot].take().expect("duplicate AOT cell selection");
                    let (_, recipe) = offer.split();
                    if trace {
                        eprintln!(
                            "STORAGE_BAKED {id:?} {:?} samples={}",
                            recipe.decl.id,
                            recipe.samples()
                        );
                    }
                    baked.entry(recipe.decl.id).or_insert(recipe);
                    continue;
                }
                Storage::Cells(id) | Storage::Persistent(id) => {
                    let p = match site {
                        Storage::Persistent(_) => {
                            active += 1;
                            let p = retained.remove(&id).expect("missing persistent table");
                            let decl = p.producers[0].0;
                            let cue = p
                                .persistent
                                .as_ref()
                                .expect("missing absolute label program");
                            let shared = persistent.entry(decl.id).or_insert_with(|| cue.clone());
                            assert_eq!(
                                shared.body.term().canonical(),
                                cue.body.term().canonical(),
                                "shared persistent table has two absolute label programs"
                            );
                            for (bound, expected) in shared.origins.iter().zip(&cue.origins) {
                                assert_eq!(
                                    bound.term().canonical(),
                                    expected.term().canonical(),
                                    "shared persistent table has different origins"
                                );
                            }
                            if trace {
                                eprintln!(
                                    "STORAGE_PERSIST {id:?} {:?} {} {} {}",
                                    decl.id,
                                    decl.width,
                                    decl.height,
                                    cue.body.uniforms().len()
                                );
                            }
                            p
                        }
                        Storage::Cells(_) => {
                            cells.remove(&id).expect("coordinate choice without recipe")
                        }
                        _ => unreachable!("unrecognized table choice"),
                    };
                    for (decl, body) in p.producers {
                        if trace {
                            eprintln!(
                                "STORAGE_CELL {id:?} {:?} {} {} {}",
                                decl.id,
                                decl.width,
                                decl.height,
                                body.uniforms().len()
                            );
                        }
                        tables.insert(decl);
                        let (prev, prior) = indices
                            .entry(decl.id)
                            .or_insert_with(|| (decl, body.clone()));
                        assert_eq!(*prev, decl, "shared table extent changed");
                        assert_eq!(
                            prior.term().canonical(),
                            body.term().canonical(),
                            "shared coordinate table has two producers"
                        );
                    }
                    winners += 1;
                    continue;
                }
                Storage::Index(id) => {
                    let p = projected.remove(&id).expect("index choice without recipe");
                    for (decl, body) in p.producers {
                        indices.entry(decl.id).or_insert((decl, body));
                    }
                    indexed.push((choice.slots[&id], p.residual));
                    continue;
                }
            };
            if let Some(bake) = offers.remove(&id).expect("lost recipe") {
                count += 1;
                if let Some(&slot) = choice.slots.get(&id) {
                    filtered.push((slot, bake.read));
                }
            } else {
                let n = arena.at(id);
                exact.push((choice.slots[&id], scopes[n]));
            }
        }
        let calls = applications.as_ref().map_or(0, |a| a.sites.len());
        let mut view = Frontier {
            field: Cow::Borrowed(field),
            edges,
            arena,
            root,
            applications,
            candidates: Vec::new(),
            frontiers: Vec::new(),
            model: Arc::new(model.clone()),
            frames,
        };
        // Guard specialization is a separate root of the original program,
        // not of a physical reader whose declaration is local to this plan.
        let guards = view.guards(extent, params);
        let rank = choice.rank;
        let source_unchanged = choice.source_unchanged;
        view.install(choice);
        filtered.extend(indexed);
        let residual = view.lower(
            Cuts {
                domains,
                extent,
                chosen: &exact,
                filtered,
                source_unchanged,
            },
            varies,
            read,
        );
        let live = &residual.link_signature().expanded.buffers;
        indices.retain(|_, (decl, _)| live.contains(decl));
        persistent.retain(|id, _| indices.contains_key(id));
        changing.retain(|id, _| indices.contains_key(id));
        if trace && matches!(mode, Coordinates::Update) {
            eprintln!(
                "STORAGE_UPDATE offers={update_proposals} live={} samples={} captures={}",
                changing.len(),
                changing
                    .values()
                    .map(|u| u64::from(u.spans.samples()))
                    .sum::<u64>(),
                changing.values().map(|u| u.captures.len()).sum::<usize>()
            );
        }
        baked.retain(|_, recipe| live.contains(&recipe.decl));
        if trace && (bake_proposals > 0 || matches!(mode, Coordinates::Bake | Coordinates::Update))
        {
            eprintln!(
                "STORAGE_BAKE offers={bake_proposals} wins={baked_wins} live={} samples={}",
                baked.len(),
                baked.values().map(|r| u64::from(r.samples())).sum::<u64>()
            );
        }
        if let Some(proof_us) = proof_us {
            tables.retain(|d| live.contains(d));
            let samples: u128 = tables
                .iter()
                .map(|d| u128::from(d.width) * u128::from(d.height))
                .sum();
            let bytes = samples * size_of::<f32>() as u128;
            eprintln!(
                "STORAGE_CELLS {proposals} {winners} {} {bytes} {samples} {proof_us}",
                tables.len(),
            );
            if matches!(
                mode,
                Coordinates::Persistent | Coordinates::Bake | Coordinates::Update
            ) {
                let retained_cells = tables
                    .iter()
                    .filter(|d| persistent.contains_key(&d.id))
                    .map(|d| u128::from(d.width) * u128::from(d.height))
                    .sum::<u128>();
                eprintln!(
                    "STORAGE_PERSIST_TOTAL {alternatives} {active} {} {retained_cells}",
                    persistent.len()
                );
            }
        }
        Ok(FramePlacement {
            updates: changing,
            baked: baked.into_values().collect(),
            indices: indices.into_values().collect(),
            persistent,
            residual,
            calls,
            filtered: count,
            rank,
            guards,
        })
    }
}

/// Each storage protocol has its own binding identity even if its address
/// expression is identical. A physical table shared by multiple readers
/// keeps a single identity within that protocol.
fn persistent_choices(
    cells: &BTreeMap<ExprId, super::indices::Projection>,
) -> BTreeMap<ExprId, super::indices::Projection> {
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
    let mut inputs = BTreeMap::new();
    let mut proposals = BTreeMap::new();
    for (&id, p) in cells {
        let Some(cue) = &p.persistent else { continue };
        let [(old, fallback)] = p.producers.as_slice() else {
            panic!("a coordinate projection requires exactly one table");
        };
        let key = (
            old.id,
            cue.body.term().key(),
            cue.origins.each_ref().map(|k| k.term().key()),
        );
        let decl = *inputs.entry(key).or_insert_with(|| BufferDecl {
            id: BufferIdentity::mint(),
            ..*old
        });
        let mut source = ExprArena::new();
        let root = source.splice_term(p.residual.term());
        let old_slot = source.declare_buffer(*old);
        let old_leaf = source.push_buffer(old_slot);
        let mut read = ExprArena::new();
        let slot = read.declare_buffer(decl);
        let leaf = read.push_buffer(slot);
        let root = read.splice_replacing(&source, root, &[(old_leaf, leaf)]);
        assert!(
            proposals
                .insert(
                    id,
                    super::indices::Projection {
                        residual: Kernel::from_parts(read, root),
                        producers: vec![(decl, fallback.clone())],
                        persistent: Some(cue.clone()),
                    }
                )
                .is_none()
        );
    }
    proposals
}

#[test]
fn static_discovery_prices_nested_precision_and_keeps_the_resolved_field() {
    use pixelflow_ir::{
        Uniform,
        requirement::{Domain, Requirement},
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    let input = Uniform::new(7.);
    let mut a = ExprArena::new();
    let slot = a.declare_uniform(input.decl());
    let x = a.push_uniform(slot);
    let sum = a.push_binary(OpKind::Add, x, x);
    let req = Requirement {
        inputs: vec![Domain::Count([0, 255])],
        scheduled: 0,
        abs_error: (0, 1.try_into().unwrap()),
    };
    let (a, r) = crate::representation::defer(&a, sum, &req).unwrap();
    let field = Kernel::from_parts(a, r).by_ref().mul(&Kernel::constant(3.));
    assert!(field.term().has_precision());
    let count = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&count);
    let policy = SearchModel::default().observe(move |row| {
        if matches!(row.site, Site::Precision { .. }) {
            seen.fetch_add(1, Ordering::Relaxed);
        }
    });
    let plan = Frontier::with_search(&field, NonZeroU32::MAX, &policy);
    let trials = count.load(Ordering::Relaxed);
    assert!(
        trials >= 2,
        "the caller must price both certified alternatives"
    );
    // No spatial cut is eligible. Returning the unresolved source here
    // would discard the selection and force a second precision search.
    assert!(plan.selected([32, 8]).is_empty());
    let residual = plan.residual([32, 8], |_| true, |_, _| panic!("unexpected spatial cut"));
    assert!(!residual.term().has_precision());
    assert_eq!(residual.link_signature().expanded.uniforms, [input.decl()]);
    assert_eq!(count.load(Ordering::Relaxed), trials);
}

#[cfg(test)]
mod coordinate_tests {
    use super::*;
    use crate::runtime::tiles::Domains;
    use pixelflow_ir::Uniform;

    fn selected(field: &Kernel) -> Frontier<'_> {
        use crate::egraph::extract::storage::{self, FrameOffers, LinkedFrame};
        let (arena, root, applications, offers) = Applications::link(field, None, |_, _| {});
        let model = Arc::new(SearchModel::default());
        let edges = Edges::new(&arena, &model);
        let frames = NonZeroU32::MIN;
        let choice = storage::frame(
            LinkedFrame {
                arena: &arena,
                root,
                edges: &edges,
            },
            crate::runtime::tiles::FramePrices {
                extent: [64, 64],
                frames,
                model: &model,
            },
            FrameOffers {
                offers: &offers,
                projections: &BTreeMap::new(),
                cells: &BTreeMap::new(),
                persistent: &BTreeMap::new(),
                baked: &[],
                updates: &[],
            },
        )
        .expect("admit linked expression");
        let mut view = Frontier {
            field: Cow::Borrowed(field),
            edges,
            arena,
            root,
            applications,
            candidates: Vec::new(),
            frontiers: Vec::new(),
            model,
            frames,
        };
        view.install(choice);
        view
    }

    #[test]
    fn a_named_constant_does_not_restore_its_body_at_other_uses_of_one() {
        let k = Kernel::constant;
        let x = Kernel::x();
        let noise = x.sin().mul(&Kernel::y().cos());
        let opaque = noise.add(&k(1.).sub(&noise)).by_ref();
        let field = x.min(&k(1.)).add(&opaque);
        let view = selected(&field);
        let root = view.root;
        let sites = &view.applications.as_ref().expect("named site").sites;
        assert!(sites.is_empty(), "the folded constant has no named owner");
        assert!(
            view.arena
                .at(root)
                .descendants()
                .any(|n| matches!(*n, ExprData::Const(pixelflow_ir::Lit::Real(1.))))
        );
        let mut out = ExprArena::new();
        let mut cuts = Vec::new();
        view.keep_applications(&mut out, &mut cuts);
        let id = out.splice_replacing(&view.arena, view.root, &cuts);
        let result = Kernel::from_parts(out, id).linked();
        assert!(
            !result
                .root()
                .descendants()
                .any(|n| matches!(n.kind(), OpKind::Sin | OpKind::Cos))
        );
        assert!(result.root().descendants().any(|n| n.kind() == OpKind::Min));
    }

    #[test]
    fn folded_calls_do_not_claim_their_operands_but_surviving_parents_keep_their_names() {
        let x = Kernel::x();
        let y = Kernel::y();
        let xy = x.add(&y);
        let identity = x.mul(&Kernel::constant(1.));
        // Both the cancelled root and the surviving operand are additions.
        let cancelled = y.sin().add(&xy.sub(&y.sin())).by_ref();
        let field = x
            .min(&identity.by_ref())
            .add(&xy.min(&cancelled))
            .add(&identity.cos().by_ref());
        let view = selected(&field);
        let arena = &view.arena;
        let calls = view.applications.expect("three names");
        assert_eq!(
            calls
                .source
                .dag()
                .iter()
                .filter(|n| matches!(n.get(), ExprData::Ref(_)))
                .count(),
            3
        );
        let restored: Vec<_> = calls
            .sites
            .iter()
            .map(|&(id, _)| arena.at(id).kind())
            .collect();
        assert_eq!(restored, [OpKind::Cos]);
    }

    #[test]
    fn equal_endpoints_remove_the_weight_but_a_changing_endpoint_keeps_it() {
        let k = Kernel::constant;
        let t = Uniform::new(1.).kernel();
        let w = Kernel::x().sin();
        let mix = |to: &Kernel| k(1.).add(&to.sub(&k(1.)).mul(&w));
        let fixed = mix(&k(1.));
        let changing = mix(&t);
        let a = selected(&fixed);
        let b = selected(&changing);
        assert!(matches!(
            *a.arena.at(a.root),
            ExprData::Const(pixelflow_ir::Lit::Real(1.))
        ));
        assert!(
            b.arena
                .at(b.root)
                .descendants()
                .any(|n| n.kind() == OpKind::Sin)
        );
    }

    #[test]
    fn tables_of_three_consumers_can_share_one_bounded_producer() {
        let clock = Uniform::new(0.);
        let t = clock.kernel();
        let k = Kernel::constant;
        let row = Kernel::y().add(&t).sin().floor();
        let cell = Kernel::x().add(&row).cos().floor();
        let source = row.mul(&k(2.3)).add(&cell.mul(&k(3.4))).sin().cos().sin();
        let a = source.mul(&k(1.2)).add(&t);
        let b = source.mul(&k(0.5)).sub(&t);
        let c = source.add(&k(0.25)).max(&k(0.)).mul(&t);
        let field = a.mul(&b).add(&c);
        let model = SearchModel::default();
        let choice = FrameInput {
            field: &field,
            params: &[clock],
            collect: None,
            exact_enabled: true,
            domains: Domains::WithIndices,
            varies: &|_| true,
        }
        .place(
            FramePrices {
                extent: [64, 32],
                frames: NonZeroU32::new(8).unwrap(),
                model: &model,
            },
            |_, _| panic!("unexpected spatial plane"),
            Coordinates::Off,
        )
        .unwrap();
        assert_eq!(choice.baked.len(), 1);
        assert_eq!(choice.baked[0].producer.root().kind(), OpKind::Sin);
        assert_eq!(
            choice
                .residual
                .root()
                .descendants()
                .filter(|x| x.kind() == OpKind::Gather)
                .count(),
            1
        );
    }

    #[test]
    fn repeated_consumers_under_two_warps_share_one_producer_at_distinct_addresses() {
        let clock = Uniform::new(0.);
        let t = clock.kernel();
        let k = Kernel::constant;
        let view = |v: Kernel| {
            let row = v.sin().floor();
            let cell = Kernel::x().add(&row).cos().floor();
            let source = row.mul(&k(2.3)).add(&cell.mul(&k(3.4))).sin().cos().sin();
            let a = source.mul(&k(1.2)).add(&t);
            let b = source.mul(&k(0.5)).sub(&t);
            let c = source.add(&k(0.25)).max(&k(0.)).mul(&t);
            a.mul(&b).add(&c)
        };
        let field = view(Kernel::y().add(&t)).add(&view(Kernel::y().sub(&t)));
        let place = |read| {
            let model = SearchModel::default()
                .reweighted([(("calls.materialize", "read"), read)])
                .unwrap();
            FrameInput {
                field: &field,
                params: &[clock],
                collect: None,
                exact_enabled: true,
                domains: Domains::WithIndices,
                varies: &|_| true,
            }
            .place(
                FramePrices {
                    extent: [64, 32],
                    frames: NonZeroU32::new(8).unwrap(),
                    model: &model,
                },
                |_, _| panic!("unexpected spatial plane"),
                Coordinates::Off,
            )
            .unwrap()
        };
        let choice = place(1);
        assert_eq!(choice.baked.len(), 1);
        assert_eq!(choice.baked[0].producer.root().kind(), OpKind::Sin);
        assert_eq!(
            choice
                .residual
                .root()
                .descendants()
                .filter(|x| x.kind() == OpKind::Gather)
                .count(),
            2
        );
        assert!(place(1_000_000).baked.is_empty());
    }

    #[test]
    fn nonlinear_labels_are_priced_in_default_frame_storage() {
        let clock = Uniform::new(0.);
        let t = clock.kernel();
        let row = Kernel::y().add(&t).sin().floor();
        let cell = Kernel::x().add(&row).cos().floor();
        let field = row.add(&cell).sin().cos().sin().cos().sin();
        let plan = |domains, read| {
            let model = SearchModel::default()
                .reweighted([(("calls.materialize", "read"), read)])
                .unwrap();
            FrameInput {
                field: &field,
                params: &[clock],
                collect: None,
                exact_enabled: true,
                domains,
                varies: &|_| true,
            }
            .place(
                FramePrices {
                    extent: [64, 32],
                    frames: NonZeroU32::new(8).unwrap(),
                    model: &model,
                },
                |_, _| panic!("unexpected spatial plane"),
                Coordinates::Off,
            )
            .unwrap()
        };
        let cheap = plan(Domains::WithIndices, 1);
        assert_eq!(cheap.baked.len(), 1);
        assert_eq!(cheap.baked[0].samples(), 9);
        assert_eq!(cheap.residual.root().kind(), OpKind::Gather);
        assert_eq!(cheap.residual.uniforms(), t.uniforms());
        let expensive = plan(Domains::WithIndices, 1_000_000);
        assert!(expensive.baked.is_empty());
        assert_eq!(expensive.residual.root().kind(), OpKind::Sin);
        assert_eq!(expensive.rank, plan(Domains::Spatial, 1).rank);
        assert!(cheap.rank < expensive.rank);
    }

    #[test]
    fn joint_reads_preserve_word_and_mask_types_in_the_selected_graph() {
        let clock = Uniform::new(0.);
        let t = clock.kernel();
        let value = Kernel::x()
            .add(&Kernel::y().mul(&Kernel::constant(3.)))
            .sin()
            .cos()
            .sin();
        let model = SearchModel::default();
        let word = value.bits().xor(&t.bits()).into_kernel();
        let mask = value.gt(&Kernel::constant(0.)).select(t, 0.);
        for (field, decoder) in [(word, OpKind::Bits), (mask, OpKind::Gt)] {
            let choice = FrameInput {
                field: &field,
                params: &[clock],
                collect: None,
                exact_enabled: true,
                domains: Domains::WithIndices,
                varies: &|_| true,
            }
            .place(
                FramePrices {
                    extent: [64, 32],
                    frames: NonZeroU32::new(8).unwrap(),
                    model: &model,
                },
                |_, _| panic!("joint key should be cheaper than a spatial plane"),
                Coordinates::Off,
            )
            .unwrap();
            assert_eq!(choice.baked.len(), 1);
            let producer = &choice.baked[0];
            assert_eq!(producer.samples(), 64 + 3 * 31);
            assert!(producer.producer.uniforms().is_empty());
            assert_eq!(choice.residual.buffers(), &[producer.decl]);
            assert!(
                choice
                    .residual
                    .root()
                    .descendants()
                    .any(|n| n.kind() == decoder && n.kids()[0].kind() == OpKind::Gather)
            );
        }
    }

    #[test]
    fn coordinate_read_competes_with_direct_in_the_frame_extractor() {
        let offset = Uniform::new(0.);
        let label = |axis: Kernel| {
            axis.sub(&offset.kernel())
                .mul(&Kernel::constant(0.125))
                .floor()
        };
        let field = label(Kernel::x())
            .add(&label(Kernel::y()))
            .sin()
            .sin()
            .sin();
        let plan = |mode, domains, read| {
            let model = SearchModel::default()
                .reweighted([(("calls.materialize", "read"), read)])
                .unwrap();
            FrameInput {
                field: &field,
                params: &[offset],
                collect: None,
                exact_enabled: true,
                domains,
                varies: &|_| true,
            }
            .place(
                FramePrices {
                    extent: [64, 32],
                    frames: NonZeroU32::new(8).unwrap(),
                    model: &model,
                },
                |_, _| panic!("a moving origin cannot be stored as a spatial plane"),
                mode,
            )
            .unwrap()
        };
        let direct = plan(Coordinates::Off, Domains::WithIndices, 1);
        assert!(direct.indices.is_empty());
        let blocked = plan(Coordinates::On, Domains::Spatial, 1);
        assert!(blocked.indices.is_empty());
        assert_eq!(blocked.rank, direct.rank);
        let dear = plan(Coordinates::On, Domains::WithIndices, 1_000_000);
        assert!(dear.indices.is_empty());
        assert_eq!(dear.rank, direct.rank);
        let cheap = plan(Coordinates::On, Domains::WithIndices, 1);
        assert!(cheap.persistent.is_empty());
        assert!(cheap.rank < direct.rank);
        let [(decl, producer)] = cheap.indices.as_slice() else {
            panic!("expected a single two-dimensional table");
        };
        assert_eq!([decl.width, decl.height], [9, 5]);
        assert_eq!(producer.uniforms().len(), 1);
        assert_eq!(cheap.residual.buffers(), &[*decl]);
        assert_eq!(cheap.residual.root().kind(), OpKind::Gather);
        assert_eq!(producer.root().kind(), OpKind::Sin);
        assert!(
            cheap
                .residual
                .root()
                .descendants()
                .any(|n| n.kind() == OpKind::Floor)
        );
        let retained = plan(Coordinates::Persistent, Domains::WithIndices, 1);
        assert!(retained.rank < cheap.rank);
        let [(input, fallback)] = retained.indices.as_slice() else {
            panic!("expected the persistent table's fallback producer");
        };
        assert_eq!(retained.residual.buffers(), &[*input]);
        assert_eq!(retained.persistent.len(), 1);
        let cue = &retained.persistent[&input.id];
        assert!(cue.body.uniforms().is_empty());
        assert!(cue.origins.iter().all(|k| k.uniforms().len() == 1));
        assert_eq!(fallback.uniforms().len(), 1);
    }
}

#[cfg(test)]
#[test]
fn build_work_price_alone_reverses_immutable_storage() {
    use super::Domains;
    use pixelflow_ir::Uniform;
    let offset = Uniform::new(0.);
    let k = Kernel::constant;
    // A translating, one-label-per-pixel lattice. Evaluating the entire
    // window is expensive, but the exact footprint has only 21 cells.
    let x = Kernel::x().sub(&offset.kernel()).floor();
    let y = Kernel::y().sub(&offset.kernel()).floor();
    let d = x.mul(&k(8.)).hypot(&y.mul(&k(8.)));
    let h = x.add(&y).sin().sin().sin();
    let field = k(20.).sub(&d.div(&k(1.))).gt(&k(0.)).select(&h, 0.);
    let plan = |price| {
        let model = SearchModel::default()
            .reweighted([(("calls.materialize", "body_work"), price)])
            .unwrap();
        FrameInput {
            field: &field,
            params: &[offset],
            collect: None,
            exact_enabled: true,
            domains: Domains::WithIndices,
            varies: &|_| true,
        }
        .place(
            FramePrices {
                extent: [128, 128],
                frames: NonZeroU32::new(4).unwrap(),
                model: &model,
            },
            |_, _| panic!("unexpected plane"),
            Coordinates::Bake,
        )
        .unwrap()
    };
    let cheap = plan(0);
    assert_eq!(cheap.baked.len(), 1);
    assert_eq!(cheap.baked[0].samples(), 21);
    // The guard can still have a live, moving table of its own.
    let capture = cheap.baked[0].decl;
    assert!(
        cheap
            .residual
            .link_signature()
            .expanded
            .buffers
            .contains(&capture)
    );
    assert!(cheap.indices.iter().all(|(d, _)| d.id != capture.id));
    let expensive = plan(1_000_000);
    assert!(expensive.baked.is_empty());
    assert!(cheap.rank < expensive.rank);
}

#[cfg(test)]
#[test]
fn guarded_value_and_test_are_one_priced_choice() {
    use super::Domains;
    use pixelflow_ir::Uniform;
    let [motion, g] = [Uniform::new(0.), Uniform::new(0.)];
    let k = Kernel::constant;
    let label = |a: Kernel| a.sub(&motion.kernel()).div(&k(8.)).floor();
    let x = label(Kernel::x());
    let y = label(Kernel::y());
    let dist = x.mul(&k(8.)).hypot(&y.mul(&k(8.)));
    let amount = g
        .kernel()
        .min(&k(1.))
        .mul(&k(20.))
        .sub(&dist.div(&k(1.)))
        .max(&k(0.));
    let scale = x
        .add(&y)
        .sin()
        .sin()
        .sin()
        .add(&k(2.))
        .mul(&amount)
        .max(&k(0.5));
    let field = amount
        .gt(&k(0.))
        .select(Kernel::x().div(&scale).add(&scale), 0.);
    let plan = |build, refresh| {
        let model = SearchModel::default().with_fixed_focus(move |scope, _| match scope {
            "cell.update" => vec![(("calls.materialize", "producer"), refresh)],
            "cell.bake" => vec![(("calls.materialize", "body_work"), build)],
            _ => Vec::new(),
        });
        FrameInput {
            field: &field,
            params: &[motion, g],
            collect: None,
            exact_enabled: true,
            domains: Domains::WithIndices,
            varies: &|_| true,
        }
        .place(
            FramePrices {
                extent: [128, 128],
                frames: NonZeroU32::new(30).unwrap(),
                model: &model,
            },
            |_, _| panic!("unexpected plane"),
            Coordinates::Update,
        )
        .unwrap()
    };
    let cheap = plan(0, 1);
    assert_eq!(cheap.updates.len(), 1);
    let update = cheap.updates.values().next().unwrap();
    assert_eq!(update.spans.samples(), 21);
    assert!(!update.captures.is_empty());
    let [(decl, producer)] = cheap.indices.as_slice() else {
        panic!("expected one scalar table")
    };
    assert_eq!(producer.uniforms(), &[g.decl()]);
    assert_eq!([decl.width, decl.height], [7, 7]);
    assert_eq!(cheap.residual.root().kind(), OpKind::If);
    assert_eq!(cheap.residual.root().kids()[0].kind(), OpKind::Gt);
    let direct = plan(1_000_000, 1);
    assert_eq!(direct.updates.len(), 1);
    assert!(direct.updates.values().next().unwrap().captures.is_empty());
    assert!(plan(0, 1_000_000).updates.is_empty());
}
